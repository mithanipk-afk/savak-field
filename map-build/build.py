"""Build the Savak offline satellite map for Mirpur Khas + Umerkot.

Source: Copernicus Sentinel-2 L2A true-colour (TCI, 10 m) via Element 84 Earth Search
(AWS Open Data). Copernicus data is free and open for any use, including commercial,
with attribution. Output: Web-Mercator tiles z8-z14 (WebP), grouped into packs
(one per zoom-10 tile) so phones download ~20 files instead of thousands.

Pack format: 4-byte little-endian header length N, then N bytes of JSON
{"tiles": {"z/x/y": [offset, length], ...}}, then tile bytes (offsets from end of header).
"""
import io, json, math, os, sys, time, traceback, struct
from concurrent.futures import ThreadPoolExecutor

OUT = sys.argv[1] if len(sys.argv) > 1 else "tiles"
os.makedirs(OUT, exist_ok=True)
LOG = open(os.path.join(OUT, "build_log.txt"), "w")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()


try:
    import numpy as np
    import rasterio
    from rasterio.vrt import WarpedVRT
    from rasterio.enums import Resampling
    from rasterio.transform import from_bounds
    from PIL import Image
    from shapely.geometry import shape, box, mapping
    from pystac_client import Client

    os.environ.update(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
        GDAL_HTTP_MULTIRANGE="YES",
        GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
        GDAL_HTTP_MAX_RETRY="6",
        GDAL_HTTP_RETRY_DELAY="2",
        VSI_CACHE="TRUE",
        GDAL_CACHEMAX="1024",
        AWS_NO_SIGN_REQUEST="YES",
    )

    HERE = os.path.dirname(os.path.abspath(__file__))
    AOIF = json.load(open(os.path.join(HERE, "aoi.geojson")))
    aoi = shape(AOIF["geometry"])
    AREA_NAME = AOIF.get("properties", {}).get("name", "Savak districts")
    W, S, E, N = aoi.bounds
    log("AOI bounds", aoi.bounds)

    R = 6378137.0
    ORIGIN = math.pi * R

    def lon2x(l, z): return (l + 180) / 360 * 2 ** z
    def lat2y(la, z):
        r = math.radians(la)
        return (1 - math.log(math.tan(r) + 1 / math.cos(r)) / math.pi) / 2 * 2 ** z
    def x2lon(x, z): return x / 2 ** z * 360 - 180
    def y2lat(y, z): return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / 2 ** z))))
    def tile_box(z, x, y): return box(x2lon(x, z), y2lat(y + 1, z), x2lon(x + 1, z), y2lat(y, z))
    def tile_merc(z, x, y):
        size = 2 * ORIGIN / 2 ** z
        return (-ORIGIN + x * size, ORIGIN - (y + 1) * size, -ORIGIN + (x + 1) * size, ORIGIN - y * size)

    def tiles_at(z):
        out = []
        for x in range(int(lon2x(W, z)), int(lon2x(E, z)) + 1):
            for y in range(int(lat2y(N, z)), int(lat2y(S, z)) + 1):
                if aoi.intersects(tile_box(z, x, y)):
                    out.append((x, y))
        return out

    keep = {z: set(tiles_at(z)) for z in range(8, 15)}
    for z in keep:
        log("zoom", z, "tiles", len(keep[z]))
    blocks = sorted(keep[10])

    # ---------- scenes ----------
    cat = Client.open("https://earth-search.aws.element84.com/v1")
    DATES = os.environ.get("S2_DATES", "2026-10-01/2026-12-03")
    PER_TILE = int(os.environ.get("S2_PER_TILE", "5"))
    search = cat.search(collections=["sentinel-2-l2a"], intersects=mapping(aoi), datetime=DATES,
                        query={"eo:cloud_cover": {"lt": 3}}, max_items=3000)
    items = list(search.items())
    log("scenes found", len(items))
    groups = {}
    for it in items:
        p = it.properties
        if p.get("s2:nodata_pixel_percentage", 0) > 30:
            continue
        code = p.get("grid:code") or p.get("s2:mgrs_tile") or it.id.split("_")[1]
        groups.setdefault(code, []).append(it)
    chosen, spare = [], []
    for code, its in sorted(groups.items()):
        its.sort(key=lambda i: i.datetime, reverse=True)
        pick = its[:PER_TILE]
        chosen += pick
        spare += its[PER_TILE:PER_TILE + 12]
        log("grid", code, "available", len(its), "using", [f"{i.datetime:%Y-%m-%d} cc={i.properties['eo:cloud_cover']:.2f}" for i in pick])
    scenes = []
    for it in chosen:
        a = it.assets.get("visual")
        if not a:
            continue
        scenes.append({"id": it.id, "date": f"{it.datetime:%Y-%m-%d}", "href": a.href,
                       "bbox": it.bbox, "cc": it.properties["eo:cloud_cover"]})
    def as_scene(it):
        a = it.assets.get("visual")
        return a and {"id": it.id, "date": f"{it.datetime:%Y-%m-%d}", "href": a.href, "bbox": it.bbox, "cc": it.properties["eo:cloud_cover"]}
    fillers = [x for x in (as_scene(i) for i in sorted(spare, key=lambda i: i.datetime, reverse=True)) if x]
    log("scenes used", len(scenes), "gap fillers available", len(fillers))
    if not scenes:
        raise SystemExit("no scenes")

    # ---------- pass 1: median composite per zoom-10 block at z14 resolution ----------
    BS = 4096  # 16 tiles x 256 px
    tmp = os.path.join(os.environ.get("RUNNER_TEMP", "/tmp"), "blocks")
    os.makedirs(tmp, exist_ok=True)
    hist = np.zeros((3, 256), np.int64)

    def read_scene(sc, bounds):
        w, s, e, n = bounds
        tr = from_bounds(w, s, e, n, BS, BS)
        for attempt in range(4):
            try:
                with rasterio.open(sc["href"]) as src:
                    with WarpedVRT(src, crs="EPSG:3857", transform=tr, width=BS, height=BS,
                                   resampling=Resampling.cubic, src_nodata=0, nodata=0) as vrt:
                        return vrt.read()
            except Exception as ex:
                log("  retry", sc["id"], attempt, ex)
                time.sleep(5 * (attempt + 1))
        return None

    t0 = time.time()
    for bi, (bx, by) in enumerate(blocks):
        bb = tile_box(10, bx, by)
        mine = [sc for sc in scenes if box(*sc["bbox"]).intersects(bb)]
        bounds = tile_merc(10, bx, by)
        with ThreadPoolExecutor(4) as ex:
            arrs = [a for a in ex.map(lambda sc: read_scene(sc, bounds), mine) if a is not None]
        if not arrs:
            log("block", bx, by, "no data")
            continue
        out = np.zeros((3, BS, BS), np.uint8)
        valid_any = np.zeros((BS, BS), bool)
        for b in range(3):
            st = np.stack([a[b] for a in arrs]).astype(np.float32)
            valid = np.stack([(a > 0).all(axis=0) for a in arrs])
            st[~valid] = np.nan
            for r0 in range(0, BS, 512):  # chunk to limit memory
                with np.errstate(all="ignore"):
                    m = np.nanmedian(st[:, r0:r0 + 512], axis=0)
                out[b, r0:r0 + 512] = np.nan_to_num(m, nan=0).round().clip(0, 255).astype(np.uint8)
            if b == 0:
                valid_any = valid.any(axis=0)
        del arrs
        # fill gaps (edges of satellite passes) from extra scenes, newest first
        holes = ~valid_any
        if holes.mean() > 0.0002:
            used = tried = 0
            for sc in fillers:
                if tried >= 4 or used >= 10 or holes.mean() <= 0.0002:
                    break
                if not box(*sc["bbox"]).intersects(bb):
                    continue
                tried += 1
                a = read_scene(sc, bounds)
                if a is None:
                    continue
                ok = holes & (a > 0).all(axis=0)
                if ok.any():
                    out[:, ok] = a[:, ok]
                    holes &= ~ok
                    used += 1
                    if sc not in scenes:
                        scenes.append(sc)
            valid_any = ~holes
            log(f"  gap fill: {used} extra scenes, remaining gap {holes.mean():.4f}")
        for b in range(3):
            hist[b] += np.bincount(out[b][valid_any], minlength=256)
        np.save(os.path.join(tmp, f"{bx}_{by}.npy"), out)
        log(f"block {bi + 1}/{len(blocks)} ({bx},{by}) scenes={len(mine)} valid={valid_any.mean():.3f} t={time.time() - t0:.0f}s")

    # ---------- stretch ----------
    def pct(h, p):
        c = np.cumsum(h) / h.sum()
        return int(np.searchsorted(c, p))
    lo = [pct(hist[b], 0.005) for b in range(3)]
    hi = max(pct(hist[b], 0.997) for b in range(3))
    GAMMA = float(os.environ.get("S2_GAMMA", "0.85"))
    SAT = float(os.environ.get("S2_SAT", "1.18"))
    log("stretch lo", lo, "hi", hi, "gamma", GAMMA, "sat", SAT)
    luts = []
    for b in range(3):
        v = (np.arange(256, dtype=np.float32) - lo[b]) / max(1, hi - lo[b])
        v = np.clip(v, 0, 1) ** GAMMA * 255
        luts.append(v.astype(np.float32))

    def enhance(arr):
        f = np.stack([luts[b][arr[b]] for b in range(3)])
        g = f.mean(axis=0, keepdims=True)
        f = g + (f - g) * SAT
        f[:, (arr == 0).all(axis=0)] = 0
        return np.clip(f, 0, 255).astype(np.uint8).transpose(1, 2, 0)

    def webp(img, q=80):
        bio = io.BytesIO()
        img.save(bio, "WEBP", quality=q, method=6)
        return bio.getvalue()

    def write_pack(name, tiles):
        hdr, off, chunks = {}, 0, []
        for k, data in tiles:
            hdr[k] = [off, len(data)]
            off += len(data)
            chunks.append(data)
        hj = json.dumps({"tiles": hdr}, separators=(",", ":")).encode()
        path = os.path.join(OUT, name)
        with open(path, "wb") as f:
            f.write(struct.pack("<I", len(hj)))
            f.write(hj)
            for c in chunks:
                f.write(c)
        return os.path.getsize(path)

    # ---------- pass 2: tiles + packs ----------
    packs = []
    z10imgs = {}
    overview = {}
    total_tiles = 0
    for bx, by in blocks:
        p = os.path.join(tmp, f"{bx}_{by}.npy")
        if not os.path.exists(p):
            continue
        img = Image.fromarray(enhance(np.load(p)))
        tiles = []
        for z in range(14, 9, -1):
            n = 2 ** (z - 10)
            size = 256 * n
            im = img if size == BS else img.resize((size, size), Image.LANCZOS)
            if z == 11:
                overview[(bx, by)] = im.resize((256, 256), Image.LANCZOS)
            if z == 10:
                z10imgs[(bx, by)] = im
            for i in range(n):
                for j in range(n):
                    x, y = bx * n + i, by * n + j
                    if (x, y) in keep[z]:
                        tiles.append((f"{z}/{x}/{y}", webp(im.crop((i * 256, j * 256, i * 256 + 256, j * 256 + 256)))))
        name = f"p10_{bx}_{by}.bin"
        sz = write_pack(name, tiles)
        total_tiles += len(tiles)
        tb = tile_box(10, bx, by).bounds
        packs.append({"file": name, "z10": [bx, by], "bounds": [round(v, 5) for v in tb], "bytes": sz, "tiles": len(tiles)})
        log("pack", name, len(tiles), "tiles", round(sz / 1048576, 2), "MB")
        # detail preview around Mirpur Khas city
        if tile_box(10, bx, by).contains(box(69.0, 25.51, 69.02, 25.53)):
            mx = (lon2x(69.012, 14) - bx * 16) * 256
            my = (lat2y(25.527, 14) - by * 16) * 256
            img.crop((int(mx) - 700, int(my) - 450, int(mx) + 700, int(my) + 450)).save(os.path.join(OUT, "preview_detail.jpg"), quality=88)
    low = []
    child = z10imgs
    for z in (9, 8):
        made = {}
        for (x, y) in sorted(keep[z]):
            canvas = Image.new("RGB", (512, 512))
            for i in range(2):
                for j in range(2):
                    c = child.get((x * 2 + i, y * 2 + j))
                    if c is not None:
                        canvas.paste(c, (i * 256, j * 256))
            t = canvas.resize((256, 256), Image.LANCZOS)
            made[(x, y)] = t
            low.append((f"{z}/{x}/{y}", webp(t)))
        child = made
    sz = write_pack("p_low.bin", low)
    packs.append({"file": "p_low.bin", "low": True, "bytes": sz, "tiles": len(low)})
    total_tiles += len(low)

    # overview preview at z11
    xs = [k[0] for k in overview]; ys = [k[1] for k in overview]
    ov = Image.new("RGB", ((max(xs) - min(xs) + 1) * 256, (max(ys) - min(ys) + 1) * 256))
    for (bx, by), im in overview.items():
        ov.paste(im, ((bx - min(xs)) * 256, (by - min(ys)) * 256))
    ov.save(os.path.join(OUT, "preview_overview.jpg"), quality=85)

    total = sum(p["bytes"] for p in packs)
    dates = sorted(s["date"] for s in scenes)
    manifest = {
        "version": time.strftime("%Y%m%d%H%M"),
        "name": AREA_NAME,
        "source": "Copernicus Sentinel-2 L2A true colour, median of the clearest recent scenes",
        "attribution": "Contains modified Copernicus Sentinel data " + (dates[0][:4] if dates[0][:4] == dates[-1][:4] else f"{dates[0][:4]}–{dates[-1][:4]}"),
        "imagery_from": dates[0], "imagery_to": dates[-1],
        "minzoom": 8, "maxzoom": 14, "bounds": [round(v, 5) for v in (W, S, E, N)],
        "total_bytes": total, "total_tiles": total_tiles, "packs": packs,
        "aoi": mapping(aoi.simplify(0.01)),
        "scenes": [{"id": s["id"], "date": s["date"], "cloud": s["cc"]} for s in scenes],
    }
    for p in manifest["packs"]:
        p["v"] = manifest["version"]
    manifest["base_version"] = manifest["version"]
    try:  # keep an existing AI-sharpened layer
        om = json.load(open(os.path.join(OUT, "manifest.json")))
        sharp = [p for p in om.get("packs", []) if p.get("sharp") and os.path.exists(os.path.join(OUT, p["file"]))]
        if sharp:
            manifest["packs"] += sharp
            manifest["sharp"] = om.get("sharp")
            manifest["maxzoom"] = 16
            manifest["total_bytes"] = sum(p["bytes"] for p in manifest["packs"])
    except Exception:
        pass
    json.dump(manifest, open(os.path.join(OUT, "manifest.json"), "w"))
    log("DONE total", round(total / 1048576, 1), "MB", total_tiles, "tiles", "time", round(time.time() - t0), "s")
except SystemExit:
    raise
except Exception:
    log(traceback.format_exc())
    sys.exit(1)
