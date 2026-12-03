"""AI-sharpened layer (about 2.5 m) for Mirpur Khas district.

Sentinel-2 L2A 10 m bands (red, green, blue, NIR) are upscaled x4 with the open-source
SEN2SR model (ESA OpenSR / tacofoundation, SEN2SRLite RGBN x4). Detail is partly estimated by
the model, so this layer is for orientation, not for measuring boundaries.

Output: zoom 15-16 tiles packed per zoom-12 tile (s12_X_Y.bin), merged into tiles/manifest.json.
"""
import io, json, math, os, sys, time, traceback, struct

OUT = sys.argv[1] if len(sys.argv) > 1 else "tiles"
os.makedirs(OUT, exist_ok=True)
LOG = open(os.path.join(OUT, "build_sr_log.txt"), "w")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n")
    LOG.flush()


try:
    import numpy as np
    import torch
    import rasterio
    from rasterio.windows import from_bounds as win_from_bounds
    from rasterio.warp import transform_bounds, reproject
    from rasterio.enums import Resampling
    from rasterio.transform import from_bounds, Affine
    from PIL import Image
    from shapely.geometry import shape, box
    from pystac_client import Client
    import mlstac
    from sen2sr import predict_large

    os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
                      GDAL_HTTP_MULTIRANGE="YES", GDAL_HTTP_MAX_RETRY="6", GDAL_HTTP_RETRY_DELAY="2",
                      VSI_CACHE="TRUE", AWS_NO_SIGN_REQUEST="YES")
    torch.set_num_threads(os.cpu_count() or 4)

    HERE = os.path.dirname(os.path.abspath(__file__))
    AOIF = json.load(open(os.path.join(HERE, "aoi_sharp.geojson")))
    aoi = shape(AOIF["geometry"])
    NAME = AOIF["properties"].get("name", "Sharp area")
    W, S, E, N = aoi.bounds
    ORIGIN = math.pi * 6378137.0

    def lon2x(l, z): return (l + 180) / 360 * 2 ** z
    def lat2y(la, z):
        r = math.radians(la)
        return (1 - math.log(math.tan(r) + 1 / math.cos(r)) / math.pi) / 2 * 2 ** z
    def x2lon(x, z): return x / 2 ** z * 360 - 180
    def y2lat(y, z): return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / 2 ** z))))
    def tile_box(z, x, y): return box(x2lon(x, z), y2lat(y + 1, z), x2lon(x + 1, z), y2lat(y, z))
    def tile_merc(z, x, y):
        s = 2 * ORIGIN / 2 ** z
        return (-ORIGIN + x * s, ORIGIN - (y + 1) * s, -ORIGIN + (x + 1) * s, ORIGIN - y * s)
    def tiles_at(z):
        return {(x, y) for x in range(int(lon2x(W, z)), int(lon2x(E, z)) + 1)
                for y in range(int(lat2y(N, z)), int(lat2y(S, z)) + 1) if aoi.intersects(tile_box(z, x, y))}

    keep = {z: tiles_at(z) for z in (12, 15, 16)}
    blocks = sorted(keep[12])
    MAXB = int(os.environ.get("SR_MAX_BLOCKS", "0") or 0)
    if MAXB:
        blocks = blocks[:MAXB]
    log("area", NAME, "blocks", len(blocks), "z16 tiles", len(keep[16]))

    # ---------- model ----------
    URLS = ["https://huggingface.co/tacofoundation/sen2sr/resolve/main/SEN2SRLite/NonReference_RGBN_x4/mlm.json",
            "https://huggingface.co/tacofoundation/SEN2SR/resolve/main/SEN2SRLite/NonReference_RGBN_x4/mlm.json"]
    model = None
    for u in URLS:
        try:
            mlstac.download(file=u, output_dir="model_sr")
            ld = mlstac.load("model_sr")
            try:
                model = ld.compiled_model(device="cpu")
            except TypeError:
                model = ld.compiled_model()
            log("model loaded from", u)
            break
        except Exception as ex:
            log("model load failed", u, repr(ex))
    if model is None:
        raise SystemExit("no model")
    try:
        model.eval()
    except Exception:
        pass

    # ---------- scenes: newest clear ones ----------
    cat = Client.open("https://earth-search.aws.element84.com/v1")
    items = list(cat.search(collections=["sentinel-2-l2a"], bbox=[W, S, E, N],
                            datetime=os.environ.get("SR_DATES", "2026-10-15/2026-12-03"),
                            query={"eo:cloud_cover": {"lt": 1}}, max_items=400).items())
    items = [i for i in items if all(k in i.assets for k in ("red", "green", "blue", "nir"))]
    items.sort(key=lambda i: (i.properties.get("s2:nodata_pixel_percentage", 0) > 5, -i.datetime.timestamp()))
    log("candidate scenes", len(items), [f"{i.id}" for i in items[:8]])

    # same colour treatment as the base map (see build_log.txt)
    LO = [30, 42, 12]; HI = 255; GAMMA = 0.85; SAT = 1.18
    luts = [(np.clip((np.arange(256, dtype=np.float32) - LO[b]) / max(1, HI - LO[b]), 0, 1) ** GAMMA * 255) for b in range(3)]

    def to_rgb(refl):  # refl: (3,H,W) float reflectance, nan = no data
        nod = np.isnan(refl).any(axis=0)
        t = np.clip(np.nan_to_num(refl) * 1275.0, 0, 255).astype(np.uint8)
        f = np.stack([luts[b][t[b]] for b in range(3)])
        g = f.mean(axis=0, keepdims=True)
        f = g + (f - g) * SAT
        f[:, nod] = 0
        return np.clip(f, 0, 255).astype(np.uint8).transpose(1, 2, 0), nod

    def read_scene(it, mb):
        a0 = it.assets["red"]
        with rasterio.open(a0.href) as src:
            crs = src.crs
            l, b, r, t = transform_bounds("EPSG:3857", crs, *mb, densify_pts=21)
            m = 250
            l, b, r, t = l - m, b - m, r + m, t + m
            side = max(r - l, t - b)
            cx, cy = (l + r) / 2, (b + t) / 2
            l, r, b, t = cx - side / 2, cx + side / 2, cy - side / 2, cy + side / 2
            win = win_from_bounds(l, b, r, t, src.transform).round_offsets().round_lengths()
            n = max(int(win.width), int(win.height), 128)
            win = rasterio.windows.Window(win.col_off, win.row_off, n, n)
            wtr = src.window_transform(win)
        bands = []
        for k in ("red", "green", "blue", "nir"):
            with rasterio.open(it.assets[k].href) as s2:
                bands.append(s2.read(1, window=win, boundless=True, fill_value=0).astype(np.float32))
        arr = np.stack(bands)
        if (arr[:3] == 0).any(axis=0).mean() > 0.002:
            return None
        if it.properties.get("earthsearch:boa_offset_applied") is False and str(it.properties.get("s2:processing_baseline", "0")) >= "04.00":
            arr = arr - 1000
        return np.clip(arr / 10000.0, 0, 1), wtr, crs

    def webp(img):
        bio = io.BytesIO()
        img.save(bio, "WEBP", quality=80, method=6)
        return bio.getvalue()

    def write_pack(name, tiles):
        hdr, off, chunks = {}, 0, []
        for k, d in tiles:
            hdr[k] = [off, len(d)]; off += len(d); chunks.append(d)
        hj = json.dumps({"tiles": hdr}, separators=(",", ":")).encode()
        p = os.path.join(OUT, name)
        with open(p, "wb") as f:
            f.write(struct.pack("<I", len(hj))); f.write(hj)
            for c in chunks:
                f.write(c)
        return os.path.getsize(p)

    BS = 4096
    packs, used_dates = [], set()
    t0 = time.time()
    for bi, (bx, by) in enumerate(blocks):
        mb = tile_merc(12, bx, by)
        bb = tile_box(12, bx, by)
        got = None
        for it in [i for i in items if box(*i.bbox).contains(bb)][:4]:
            try:
                got = read_scene(it, mb)
            except Exception as ex:
                log("  read failed", it.id, repr(ex)); got = None
            if got is not None:
                used_dates.add(f"{it.datetime:%Y-%m-%d}")
                break
        if got is None:
            log(f"block {bi + 1}/{len(blocks)} ({bx},{by}) no clean scene, skipped")
            continue
        X, wtr, crs = got
        with torch.no_grad():
            sr = predict_large(X=torch.from_numpy(X).float(), model=model, overlap=32).numpy()
        srtr = wtr * Affine.scale(X.shape[2] / sr.shape[2], X.shape[1] / sr.shape[1])
        dst = np.full((3, BS, BS), np.nan, np.float32)
        reproject(source=sr[:3].astype(np.float32), destination=dst, src_transform=srtr, src_crs=crs,
                  dst_transform=from_bounds(*mb, BS, BS), dst_crs="EPSG:3857", resampling=Resampling.bilinear,
                  src_nodata=None, dst_nodata=np.nan)
        rgb, nod = to_rgb(dst)
        img = Image.fromarray(rgb)
        tiles = []
        for z, n in ((16, 16), (15, 8)):
            im = img if n == 16 else img.resize((2048, 2048), Image.LANCZOS)
            for i in range(n):
                for j in range(n):
                    x, y = bx * n + i, by * n + j
                    if (x, y) in keep[z]:
                        tiles.append((f"{z}/{x}/{y}", webp(im.crop((i * 256, j * 256, i * 256 + 256, j * 256 + 256)))))
        name = f"s12_{bx}_{by}.bin"
        sz = write_pack(name, tiles)
        packs.append({"file": name, "z12": [bx, by], "bytes": sz, "tiles": len(tiles), "sharp": True})
        if bb.contains(box(69.005, 25.52, 69.02, 25.535)) or (bi == len(blocks) // 2 and not os.path.exists(os.path.join(OUT, "preview_sharp.jpg"))):
            img.crop((1000, 1000, 2400, 1900)).save(os.path.join(OUT, "preview_sharp.jpg"), quality=88)
        log(f"block {bi + 1}/{len(blocks)} ({bx},{by}) tiles={len(tiles)} {sz / 1048576:.1f}MB nodata={nod.mean():.3f} t={time.time() - t0:.0f}s")

    # ---------- merge into the main manifest ----------
    mp = os.path.join(OUT, "manifest.json")
    man = json.load(open(mp))
    base_v = man.get("base_version", man["version"])
    base = [p for p in man["packs"] if not p.get("sharp")]
    for p in base:
        p.setdefault("v", base_v)
    ver = time.strftime("%Y%m%d%H%M")
    for p in packs:
        p["v"] = ver
    man["base_version"] = base_v
    man["version"] = ver
    man["packs"] = base + packs
    man["maxzoom"] = 16 if packs else 14
    man["total_bytes"] = sum(p["bytes"] for p in man["packs"])
    d = sorted(used_dates)
    man["sharp"] = {"name": NAME, "note": "AI-sharpened to about 2.5 m (SEN2SR); some detail is estimated",
                    "from": d[0] if d else "", "to": d[-1] if d else "", "packs": len(packs)}
    json.dump(man, open(mp, "w"))
    log("DONE sharp packs", len(packs), "MB", round(sum(p["bytes"] for p in packs) / 1048576, 1), "total MB", round(man["total_bytes"] / 1048576, 1), "time", round(time.time() - t0), "s")
except SystemExit:
    raise
except Exception:
    log(traceback.format_exc())
    sys.exit(1)
