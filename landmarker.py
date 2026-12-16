"""Ctenophore landmarker: learns landmark placement from ImageJ-labelled TIFFs, then places landmarks on raw images.

  python landmarker.py train  <folder of labelled images> [more folders]     train on everything
  python landmarker.py test   <folder of labelled images> [more folders]     measure accuracy on animals it never saw
  python landmarker.py place  <folder of raw images>                         place landmarks

Two steps per image: (1) find the animal and which way it points, (2) rotate it upright, zoom in, place each landmark.
Images are never mirrored in training: the protocol labels the LEFT side, so a mirrored picture would teach the wrong side.
"""
import argparse, csv, hashlib, json, math, re, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np
import tifffile
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from roifile import ROI_TYPE, ImagejRoi
from torchvision.models import ResNet18_Weights, resnet18

HERE = Path(__file__).resolve().parent
DEV = "cuda" if torch.cuda.is_available() else "cpu"
SIDE = 1536  # working size of the long image edge

# top/bottom: landmarks (1-based) whose averages define the body axis. crop: crop width in axis lengths.
PLANES = {
    "TA": dict(n=12, top=[1, 2], bottom=[4], crop=2.6),
    "PA": dict(n=8, top=[3], bottom=[7], crop=5.0),
    "OA": dict(n=8, top=[8], bottom=[1], crop=8.0),
}
# distances from the lab protocol; "M" is the midpoint of landmarks 1 and 2
MEASURES = {"TA": {"BL": ("M", 4), "PL": ("M", 3), "LTM": ("M", 6), "LL": (6, 7), "TABW": (8, 9), "TATB": (5, 10), "AECL": (11, 12)}}


# ---------- data ----------
def load_rgb(path):
    with tifffile.TiffFile(path) as t:
        a = t.pages[0].asarray()
    if a.ndim == 2:
        a = np.stack([a] * 3, -1)
    if a.shape[0] == 3 and a.shape[-1] != 3:
        a = np.moveaxis(a, 0, -1)
    if a.dtype != np.uint8:
        a = (a.astype(np.float32) / max(1, a.max()) * 255).astype(np.uint8)
    return a[..., :3]


def shrink(a):
    """Long edge -> SIDE, padded to a square. Returns uint8 tensor (3,SIDE,SIDE) and the scale used."""
    s = SIDE / max(a.shape[:2])
    im = Image.fromarray(a).resize((round(a.shape[1] * s), round(a.shape[0] * s)), Image.BOX if s < 1 else Image.BILINEAR)
    im = np.asarray(im)
    out = np.empty((SIDE, SIDE, 3), np.uint8)
    out[:] = np.median(im[:: max(1, im.shape[0] // 64), :: max(1, im.shape[1] // 64)].reshape(-1, 3), 0)
    out[: im.shape[0], : im.shape[1]] = im
    return torch.from_numpy(out).permute(2, 0, 1), s


def embedded_points(path):
    with tifffile.TiffFile(path) as t:
        m = t.imagej_metadata or {}
    if not m.get("ROI"):
        return None
    return np.asarray(ImagejRoi.frombytes(m["ROI"]).coordinates(), np.float32).reshape(-1, 2)


def animal_id(path):
    """Keeps every photo of one animal together, so test animals are truly unseen."""
    name, folder = Path(path).stem.lower(), Path(path).parent.name.lower()
    treat = re.sub(r"^done\s*", "", folder)
    treat = "control" if "control" in treat else "dated" if re.fullmatch(r"\d{4}", treat) else treat
    m = re.search(r"20\d{6}[-_ ]+0*(\d+)", name) or re.search(r"0*(\d+)", name)
    return f"{treat}/{m.group(1) if m else name}"


def find_labelled(folders, plane):
    n, by_pixels, odd = PLANES[plane]["n"], defaultdict(list), []
    for p in sorted({p for f in folders for p in Path(f).rglob("*.tif*")}):
        try:
            pts = embedded_points(p)
        except Exception:
            continue
        if pts is None or len(pts) != n:
            continue
        if p.name.startswith("AI_dots") and p.name not in reviewed_names(p.parent):
            continue  # AI points nobody has checked are not training data
        other = re.search(r"(?<![A-Z])(TA|PA|OA)(?![A-Z])", p.stem.upper())
        if other and other.group(1) != plane:
            continue
        if plane == "TA" and not sides_ok(pts):
            odd.append(p)
            continue
        a = load_rgb(p)
        same = by_pixels[hashlib.md5(np.ascontiguousarray(a)).hexdigest()]
        same.append((p, pts, None if same else shrink(a)))
    items = []
    for v in by_pixels.values():  # same photo labelled twice -> average the labels
        img, s = v[0][2]
        items.append(dict(path=str(v[0][0]), img=img, pts=torch.tensor(np.mean([q[1] for q in v], 0) * s), scale=s, animal=animal_id(v[0][0])))
    print(f"{len(items)} unique labelled {plane} images from {len({i['animal'] for i in items})} animals; skipped {len(odd)} with landmarks on the wrong side", flush=True)
    for p in odd:
        print("  check:", p)
    return items


def sides_ok(p):
    top, bot = (p[0] + p[1]) / 2, p[3]
    u = top - bot
    lat = lambda q: (q[0] - bot[0]) * u[1] - (q[1] - bot[1]) * u[0]
    return lat(p[7]) > 0 and lat(p[9]) > 0 and lat(p[10]) > 0 and lat(p[8]) < 0


# ---------- geometry: a view is (centre, side, angle) of a square window on the working image ----------
def axis(pts, plane):
    c = PLANES[plane]
    top = pts[..., [i - 1 for i in c["top"]], :].mean(-2)
    bot = pts[..., [i - 1 for i in c["bottom"]], :].mean(-2)
    v = top - bot
    ln = v.norm(dim=-1).clamp(min=8)
    return (top + bot) / 2, ln * c["crop"], torch.atan2(v[..., 0], -v[..., 1])


def rot(a):
    c, s = torch.cos(a), torch.sin(a)
    return torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)


def look(imgs, view, size):
    c, side, ang = view
    th = torch.cat([rot(ang) * (side / SIDE)[:, None, None], (2 * c / SIDE - 1)[:, :, None]], 2)
    g = F.affine_grid(th, (len(imgs), 3, size * 2, size * 2), align_corners=False)
    return F.avg_pool2d(F.grid_sample(imgs, g, padding_mode="border", align_corners=False), 2)


def to_view(p, view):
    c, side, ang = view
    return (p - c[:, None]) @ rot(ang) / side[:, None, None] + 0.5


def from_view(u, view):
    c, side, ang = view
    return (u - 0.5) * side[:, None, None] @ rot(ang).transpose(1, 2) + c[:, None]


# ---------- model ----------
class Net(nn.Module):
    def __init__(self, n, pretrained=True):
        super().__init__()
        r = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.stem, self.pool = nn.Sequential(r.conv1, r.bn1, r.relu), r.maxpool
        self.enc = nn.ModuleList([r.layer1, r.layer2, r.layer3, r.layer4])
        blk = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True), nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))
        self.dec = nn.ModuleList([blk(512 + 256, 256), blk(256 + 128, 128), blk(128 + 64, 96), blk(96 + 64, 64)])
        self.out = nn.Conv2d(64, n, 1)

    def forward(self, x):
        x = (x - x.mean((2, 3), keepdim=True)) / (x.std((2, 3), keepdim=True) + 0.02)
        f = [self.stem(x)]
        y = self.pool(f[0])
        for e in self.enc:
            y = e(y)
            f.append(y)
        for d, s in zip(self.dec, f[-2::-1]):
            y = d(torch.cat([F.interpolate(y, size=s.shape[-2:], mode="bilinear", align_corners=False), s], 1))
        return self.out(y)


def grid(h, dev):
    return (torch.arange(h, device=dev) + 0.5) / h


def decode(logit, radius=0.03):
    """Peak of each heat map, refined by the local centre of mass.
    Returns points in 0..1, peak mass (confidence), and the error the heat map itself expects."""
    b, n, h, _ = logit.shape
    p = logit.float().flatten(2).softmax(-1).view(b, n, h, h)
    s = F.avg_pool2d(p, 5, 1, 2).flatten(2).argmax(-1)
    g = grid(h, logit.device)
    cy, cx = g[s // h], g[s % h]
    w = p * ((g[None, None, :, None] - cy[..., None, None]) ** 2 + (g[None, None, None] - cx[..., None, None]) ** 2 < radius**2)
    m = w.sum((2, 3)).clamp(min=1e-9)
    x, y = (w * g[None, None, None]).sum((2, 3)) / m, (w * g[None, None, :, None]).sum((2, 3)) / m
    far = ((g[None, None, None] - x[..., None, None]) ** 2 + (g[None, None, :, None] - y[..., None, None]) ** 2).sqrt()
    return torch.stack([x, y], -1), m, (p * far).sum((2, 3))


def loss_fn(logit, u, sigma):
    b, n, h, _ = logit.shape
    g = grid(h, logit.device)
    t = torch.exp(-((g[None, None, None] - u[..., 0, None, None]) ** 2 + (g[None, None, :, None] - u[..., 1, None, None]) ** 2) / (2 * sigma**2)).flatten(2)
    ok = ((u > 0) & (u < 1)).all(-1)
    t = t / t.sum(-1, keepdim=True).clamp(min=1e-9)
    return (-(t * logit.float().flatten(2).log_softmax(-1)).sum(-1) * ok).sum() / ok.sum().clamp(min=1)


def colour(x):
    b = len(x)
    r = lambda lo, hi: torch.empty(b, 1, 1, 1, device=x.device).uniform_(lo, hi)
    x = torch.where(torch.rand(b, 1, 1, 1, device=x.device) < 0.3, 1 - x, x)  # dark field <-> bright field
    x = torch.where(torch.rand(b, 1, 1, 1, device=x.device) < 0.3, x.mean(1, keepdim=True).expand_as(x), x)
    x = x * torch.empty(b, 3, 1, 1, device=x.device).uniform_(0.8, 1.2)
    return x.clamp(0.001, 1) ** r(0.6, 1.6) + torch.randn_like(x) * r(0, 0.03)


SIZES = {"find": 320, "place": 448}


def fit(items, plane, stage, epochs, bs=8):
    net = Net(PLANES[plane]["n"]).to(DEV).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3)
    steps = epochs * max(1, len(items) // bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=0.1)
    sc = torch.amp.GradScaler(DEV, enabled=DEV == "cuda")
    U = lambda lo, hi, *s: torch.empty(*s, device=DEV).uniform_(lo, hi)
    t0, run, k = time.time(), 0.0, 0
    for ep in range(epochs):
        order = torch.randperm(len(items)).tolist()
        for i in range(0, max(1, len(items) // bs) * bs, bs):
            b = [items[j] for j in order[i : i + bs]]
            m = len(b)
            x = torch.stack([q["img"] for q in b]).to(DEV).float() / 255
            p = torch.stack([q["pts"] for q in b]).to(DEV).float()
            if stage == "find":
                view = (SIDE / 2 + U(-0.12, 0.12, m, 2) * SIDE, SIDE * U(0.7, 1.35, m), U(-math.pi, math.pi, m))
            else:
                c, s, a = axis(p, plane)
                view = (c + U(-0.06, 0.06, m, 2) * s[:, None], s * U(0.85, 1.18, m), a + U(-0.3, 0.3, m))
            with torch.no_grad():
                v = colour(look(x, view, SIZES[stage]))
            with torch.autocast(DEV, enabled=DEV == "cuda"):
                o = net(v.to(memory_format=torch.channels_last))
            l = loss_fn(o, to_view(p, view), 0.012 if stage == "find" else 0.008)
            opt.zero_grad()
            sc.scale(l).backward()
            sc.step(opt)
            sc.update()
            sch.step()
            run, k = run + l.item(), k + 1
        if (ep + 1) % 20 == 0 or ep + 1 == epochs:
            print(f"  {stage} epoch {ep + 1}/{epochs} loss {run / k:.3f} {time.time() - t0:.0f}s", flush=True)
            run, k = 0.0, 0
    return net.eval()


@torch.no_grad()
def predict(nets, img, plane):
    """Returns points on the working image and the expected error of each one (fraction of body length)."""
    x = img[None].to(DEV).float() / 255
    k = 8
    view = (torch.full((k, 2), SIDE / 2, device=DEV), torch.full((k,), SIDE * 1.05, device=DEV), torch.arange(k, device=DEV) * 2 * math.pi / k)
    u, conf, _ = decode(nets["find"](look(x.expand(k, -1, -1, -1), view, SIZES["find"])))
    cand = from_view(u, view)
    w = conf.mean(1)
    best = cand[w.argsort(descending=True)[: k // 2 + 1]].median(0).values[None]
    for it in range(2):  # zoom in, then repeat from the better estimate
        c, s, a = axis(best, plane)
        d = torch.tensor([[0, 0, 0, 1], [0.03, 0, 0.12, 1.06], [-0.03, 0.02, -0.12, 0.95], [0, -0.03, 0.06, 1.1], [0, 0.03, -0.06, 0.9]], device=DEV)
        v = (c + d[:, :2] * s, s * d[:, 3], a + d[:, 2])
        u, _, exp = decode(nets["place"](look(x.expand(len(d), -1, -1, -1), v, SIZES["place"])))
        q = from_view(u, v)
        best = q.median(0).values[None]
    ln = (axis(best, plane)[1] / PLANES[plane]["crop"]).item()
    p = best[0]
    spread = (exp * v[1][:, None]).mean(0) / ln + (q - p).norm(dim=-1).mean(0) / ln
    if plane == "TA" and (p[5] - p[6]).norm() < 0.03 * ln:  # protocol: no lobe -> 6 and 7 share one point
        p[5] = p[6] = (p[5] + p[6]) / 2
    return p.cpu(), spread.cpu()


# ---------- commands ----------
def distances(p, plane):
    g = lambda k: (p[0] + p[1]) / 2 if k == "M" else p[k - 1]
    return {n: float(np.linalg.norm(g(a) - g(b))) for n, (a, b) in MEASURES.get(plane, {}).items()}


def parse_name(path):
    """Read date, container, animal-in-container and photo number from the lab's file names.
    20260101-1.3-2.tif -> date 2026-01-01, container 1, animal 3, photo 2.  Dated folders (0731/1-TA-2) use the folder as MMDD."""
    p = Path(path)
    stem = re.sub(r"^(ai_dots|dots|results)", "", p.stem, flags=re.I)
    stem = re.sub(r"results$", "", stem, flags=re.I)
    tag = re.search(r"(?<![A-Z])(TA|PA|OA)(?![A-Z])", stem.upper())
    plane = tag.group(1) if tag else ""
    rest = re.sub(r"[-_ ]?(TA|PA|OA)(?![A-Za-z])", "", stem, flags=re.I)
    m = re.match(r"^(20\d{6})[-_ ]+0*(\d+)(?:\.0*(\d+))?(?:[-_ ]+0*(\d+))?", rest)
    if m:
        d = m.group(1)
        return dict(date=f"{d[:4]}-{d[4:6]}-{d[6:]}", container=m.group(2), animal=m.group(3) or "", photo=m.group(4) or "1", plane=plane)
    m = re.match(r"^0*(\d+)(?:\.0*(\d+))?(?:[-_ ]+0*(\d+))?", rest)
    folder = re.sub(r"^done\s*", "", p.parent.name, flags=re.I)
    date = f"2026-{folder[:2]}-{folder[2:]}" if re.fullmatch(r"\d{4}", folder) else ""
    if m:
        return dict(date=date, container=m.group(1), animal=m.group(2) or "", photo=m.group(3) or "1", plane=plane)
    return dict(date=date, container="", animal="", photo="", plane=plane)


def results_points(path):
    """Points from an ImageJ Results CSV (columns X and Y)."""
    with open(path, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    if not rows or "X" not in rows[0]:
        return None
    return np.array([[float(r["X"]), float(r["Y"])] for r in rows], np.float32)


def cmd_export(a):
    """One table of every landmark set (hand, AI or reviewed) for analysis in R."""
    n = PLANES[a.plane]["n"]
    if a.design:
        with open(a.design, newline="", encoding="utf-8-sig") as fh:
            wanted = [r["folder"] for r in csv.DictReader(fh) if r.get("include", "").strip().lower() == "yes"]
        found = [Path(a.root) / f for f in wanted if (Path(a.root) / f).is_dir()]
        missing = [f for f in wanted if not (Path(a.root) / f).is_dir()]
        if missing:
            print("  not found yet (skipped):", ", ".join(missing))
        a.folders = list(a.folders) + [str(p) for p in found]
    if not a.folders:
        sys.exit("No folders given.")
    rows, skipped = [], defaultdict(int)
    files = sorted({p for f in a.folders for p in Path(f).rglob("*") if p.suffix.lower() in (".tif", ".tiff", ".csv")})
    for p in files:
        info = parse_name(p)
        if info["plane"] and info["plane"] != a.plane:
            continue
        if p.suffix.lower() == ".csv":
            if not re.search(r"results", p.name, re.I) or p.name.lower().startswith("ai_results"):
                continue
            pts, source, digest = results_points(p), "hand (Results csv)", ""
        else:
            try:
                pts = embedded_points(p)
            except Exception:
                skipped["unreadable"] += 1
                continue
            if pts is None:
                continue
            reviewed = p.name in reviewed_names(p.parent)
            source = ("AI, reviewed" if reviewed else "AI, not reviewed") if p.name.startswith("AI_dots") else "hand"
            digest = "" if a.no_hash else hashlib.md5(np.ascontiguousarray(load_rgb(p))).hexdigest()[:12]
        if pts is None or len(pts) != n:
            skipped[f"not {n} points"] += 1
            continue
        ok = sides_ok(pts) if a.plane == "TA" else True
        row = dict(folder=p.parent.name, file=p.name, source=source, **{k: info[k] for k in ("date", "container", "animal", "photo")},
                   pixel_id=digest, sides_ok=ok, **{k: round(v, 3) for k, v in distances(pts, a.plane).items()})
        for i, (x, y) in enumerate(pts):
            row[f"x{i + 1}"], row[f"y{i + 1}"] = round(float(x), 3), round(float(y), 3)
        rows.append(row)
        if len(rows) % 50 == 0:
            print(f"  {len(rows)} read", flush=True)
    if not rows:
        sys.exit("No landmark sets found.")
    # a Results CSV saved from a labelled TIFF repeats the same points: keep only the TIFF
    pts_of = lambda r: np.array([[r[f"x{i + 1}"], r[f"y{i + 1}"]] for i in range(n)])
    tifs = defaultdict(list)
    for r in rows:
        if not r["source"].endswith("csv)"):
            tifs[r["folder"]].append(pts_of(r))
    before = len(rows)
    rows = [r for r in rows if not (r["source"].endswith("csv)") and any(np.abs(pts_of(r) - t).max() < 1 for t in tifs[r["folder"]]))]
    if before > len(rows):
        print(f"  dropped {before - len(rows)} Results CSVs that repeat a labelled TIFF")
    seen = defaultdict(set)
    for r in rows:
        if r["pixel_id"]:
            seen[r["pixel_id"]].add(r["folder"])
    for r in rows:
        r["same_photo_in_folders"] = " | ".join(sorted(seen[r["pixel_id"]])) if len(seen.get(r["pixel_id"], ())) > 1 else ""
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} {a.plane} landmark sets written to {out}")
    print(f"  wrong side: {sum(not r['sides_ok'] for r in rows)} | same photo in more than one folder: {sum(bool(r['same_photo_in_folders']) for r in rows)}")
    for k, v in skipped.items():
        print(f"  skipped ({k}): {v}")


def cmd_review(a):
    """A local web page for checking and correcting AI landmarks: drag points, Enter = save and next."""
    import io, os, threading, webbrowser
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    folder = Path(a.folder)
    files = sorted(folder.glob("AI_dots*.tif"))
    if not files:
        sys.exit(f"No AI_dots files in {folder}. Drag the '... - AI landmarks' folder, not the raw photos.")
    n = PLANES[a.plane]["n"]
    mfile, rfile = folder / "measurements.csv", folder / "reviewed.csv"
    flags = {}
    if mfile.exists():
        with open(mfile, newline="", encoding="utf-8") as fh:
            flags = {"AI_dots" + Path(r["image"]).stem + ".tif": r["check_landmarks"] for r in csv.DictReader(fh)}
    cache, lock, busy = {}, threading.Lock(), threading.Lock()

    def prepare(i):
        with lock:
            if i in cache:
                return cache[i]
        p = files[i]
        img, pts = load_rgb(p), embedded_points(p)
        if pts is None or len(pts) != n:
            info = dict(index=i, total=len(files), name=p.name, error=f"This file has {0 if pts is None else len(pts)} points, not {n}. Fix it in ImageJ.")
            return b"", info
        lo, hi = pts.min(0), pts.max(0)
        m = float(max(hi - lo)) * 0.45 + 80
        x0, y0 = int(max(0, lo[0] - m)), int(max(0, lo[1] - m))
        x1, y1 = int(min(img.shape[1], hi[0] + m)), int(min(img.shape[0], hi[1] + m))
        crop = Image.fromarray(img[y0:y1, x0:x1])
        s = min(1.0, 1800 / max(crop.size))
        crop = crop.resize((round(crop.width * s), round(crop.height * s)), Image.LANCZOS)
        buf = io.BytesIO()
        crop.save(buf, "JPEG", quality=92)
        info = dict(index=i, total=len(files), name=p.name, crop=[x0, y0], scale=s, points=pts.tolist(), flags=flags.get(p.name, ""),
                    reviewed=p.name in reviewed_names(folder))
        with lock:
            cache[i] = (buf.getvalue(), info)
            for k in [k for k in cache if abs(k - i) > 2]:
                del cache[k]
        return cache[i]

    def save(i, pts):
        p = files[i]
        pts = np.asarray(pts, np.float32)
        if pts.shape != (n, 2) or not np.isfinite(pts).all():
            return dict(ok=False, error="Wrong number of points.")
        with busy:
            img, old = load_rgb(p), embedded_points(p)
            moved = int((np.linalg.norm(pts - old, axis=1) > 0.5).sum()) if old is not None and len(old) == n else n
            tmp = p.with_name(p.stem + ".saving.tif")
            write_points_tif(tmp, img, pts)
            try:
                os.replace(tmp, p)
            except PermissionError:
                tmp.unlink(missing_ok=True)
                return dict(ok=False, error="Couldn't save: the photo is open in another program (ImageJ?). Close it and press Enter again.")
            stem = p.stem[len("AI_dots"):]
            write_results_csv(folder / f"AI_Results{stem}.csv", img, pts)
            done = {}
            if rfile.exists():
                with open(rfile, newline="", encoding="utf-8") as fh:
                    done = {r["image"]: r for r in csv.DictReader(fh)}
            done[p.name] = dict(image=p.name, reviewed_at=time.strftime("%Y-%m-%d %H:%M"), landmarks_moved=moved)
            with open(rfile, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, ["image", "reviewed_at", "landmarks_moved"])
                w.writeheader()
                w.writerows(done.values())
            if mfile.exists():
                with open(mfile, newline="", encoding="utf-8") as fh:
                    rows = list(csv.DictReader(fh))
                for r in rows:
                    if Path(r["image"]).stem == stem:
                        r["check_landmarks"] = "reviewed"
                        r.update({k: round(v * a.scale, 3) for k, v in distances(pts, a.plane).items()})
                if rows:
                    with open(mfile, "w", newline="", encoding="utf-8") as fh:
                        w = csv.DictWriter(fh, rows[0].keys())
                        w.writeheader()
                        w.writerows(rows)
            with lock:
                cache.pop(i, None)
        warn = "" if a.plane != "TA" or sides_ok(pts) else "These points look like they're on the right side of the animal. The protocol uses the left side."
        return dict(ok=True, moved=moved, reviewed=len(done), warning=warn)

    page = (HERE / "review.html").read_bytes()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, body, kind="application/json", code=200):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            try:
                if path == "/":
                    return self.send(page, "text/html; charset=utf-8")
                if path == "/api/list":
                    done = reviewed_names(folder)
                    return self.send(json.dumps([dict(name=f.name, reviewed=f.name in done, flags=flags.get(f.name, "")) for f in files]).encode())
                kind, _, num = path.rpartition("/")
                i = int(num)
                if not 0 <= i < len(files):
                    return self.send(b'{"error":"no such photo"}', code=404)
                jpg, info = prepare(i)
                if kind == "/api/photo":
                    if i + 1 < len(files):
                        threading.Thread(target=prepare, args=(i + 1,), daemon=True).start()
                    return self.send(json.dumps(info).encode())
                if kind == "/api/img":
                    return self.send(jpg, "image/jpeg")
            except (ValueError, OSError) as e:
                return self.send(json.dumps(dict(error=str(e))).encode(), code=500)
            self.send(b'{"error":"not found"}', code=404)

        def do_POST(self):
            try:
                i = int(self.path.rpartition("/")[2])
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                self.send(json.dumps(save(i, body["points"])).encode())
            except Exception as e:
                self.send(json.dumps(dict(ok=False, error=f"Save failed: {e}")).encode(), code=500)

    for port in range(8771, 8800):
        try:
            srv = ThreadingHTTPServer(("127.0.0.1", port), H)
            break
        except OSError:
            continue
    else:
        sys.exit("No free port between 8771 and 8799.")
    url = f"http://127.0.0.1:{port}/"
    print(f"Reviewing {len(files)} photos in {folder}\nOpen {url} (this window must stay open; close it when you're done).", flush=True)
    if not a.no_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


def train_pair(items, a):
    return {s: fit(items, a.plane, s, a.epochs) for s in ("find", "place")}


def cmd_train(a):
    items = find_labelled(a.folders, a.plane)
    if len(items) < a.min_images:
        sys.exit(f"Only {len(items)} labelled {a.plane} images. Label at least {a.min_images} first.")
    nets = train_pair(items, a)
    torch.save({s: n.state_dict() for s, n in nets.items()}, HERE / f"model_{a.plane}.pt")
    print("saved", HERE / f"model_{a.plane}.pt")


def cmd_test(a):
    items = find_labelled(a.folders, a.plane)
    groups = defaultdict(list)
    for i, it in enumerate(items):
        groups[it["animal"]].append(i)
    folds = [[] for _ in range(a.folds)]
    for g in sorted(groups.values(), key=len, reverse=True):
        min(folds, key=len).extend(g)
    rows = []
    for k, te in enumerate(folds[: a.only or a.folds]):
        print(f"round {k + 1}: train on {len(items) - len(te)}, test on {len(te)} unseen", flush=True)
        nets = train_pair([it for i, it in enumerate(items) if i not in set(te)], a)
        torch.save({s: n.state_dict() for s, n in nets.items()}, HERE / f"test_{a.plane}_round{k + 1}.pt")
        for i in te:
            it = items[i]
            p, sp = predict(nets, it["img"], a.plane)
            t = it["pts"].float()
            ln = (axis(t[None], a.plane)[1] / PLANES[a.plane]["crop"]).item()
            dt, dp = distances(t.numpy(), a.plane), distances(p.numpy(), a.plane)
            rows.append(dict(path=it["path"], animal=it["animal"], err=(100 * (p - t).norm(dim=1) / ln).tolist(), spread=sp.tolist(), px=ln / it["scale"], true=dt, pred=dp, pts=(p / it["scale"]).tolist()))
        e = np.array([r["err"] for r in rows[-len(te) :]])
        print(f"  median error {np.median(e):.2f}% of body length, 90th percentile {np.percentile(e, 90):.1f}%", flush=True)
        json.dump(rows, open(HERE / f"test_{a.plane}.json", "w"))
    del nets
    e = np.array([r["err"] for r in rows])
    print("\nimages tested", len(rows), "| median error per landmark, % of body length:", np.median(e, 0).round(1).tolist())
    print("overall median", np.median(e).round(2), "| 90th percentile", np.percentile(e, 90).round(1))
    for n in MEASURES.get(a.plane, {}):
        t, q = (np.array([r[x][n] / r["px"] for r in rows]) for x in ("true", "pred"))
        ok = t > 0.05 * np.median(t[t > 0])
        print(f"  {n:5} median difference {np.median(100 * abs(q - t)[ok] / t[ok]):.1f}%  correlation {np.corrcoef(t, q)[0, 1]:.3f}")


def write_points_tif(path, img, pts):
    roi = ImagejRoi.frompoints(np.asarray(pts, np.float32))
    roi.roitype = ROI_TYPE.POINT
    tifffile.imwrite(path, img, imagej=True, photometric="rgb", metadata={"ROI": roi.tobytes()})


def write_results_csv(path, img, pts):
    """Same columns as ImageJ's Measure on a multi-point selection."""
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([" ", "Area", "Mean", "Min", "Max", "X", "Y"])
        for i, (x, y) in enumerate(pts):
            v = round(float(img[min(max(int(y), 0), img.shape[0] - 1), min(max(int(x), 0), img.shape[1] - 1)].mean()), 3)
            w.writerow([i + 1, 0, v, v, v, round(float(x), 3), round(float(y), 3)])


def reviewed_names(folder):
    f = Path(folder) / "reviewed.csv"
    if not f.exists():
        return set()
    with open(f, newline="", encoding="utf-8") as fh:
        return {r["image"] for r in csv.DictReader(fh)}


def cmd_place(a):
    f = HERE / f"model_{a.plane}.pt"
    if not f.exists():
        sys.exit(f"No trained {a.plane} model yet.")
    nets = {}
    for s, sd in torch.load(f, map_location=DEV, weights_only=True).items():
        nets[s] = Net(PLANES[a.plane]["n"], pretrained=False).to(DEV)
        nets[s].load_state_dict(sd)
        nets[s].eval()
    src = Path(a.folder)
    out = src.parent / f"{src.name} - AI landmarks"
    (out / "previews").mkdir(parents=True, exist_ok=True)
    rows, skipped = [], []
    for p in sorted(q for q in src.iterdir() if q.suffix.lower() in (".tif", ".tiff")):
        tag = re.search(r"(?<![A-Z])(TA|PA|OA)(?![A-Z])", p.stem.upper())
        if tag and tag.group(1) != a.plane:
            skipped.append(p.name)
            continue
        a_img = load_rgb(p)
        img, s = shrink(a_img)
        pt, spread = predict(nets, img, a.plane)
        pt = (pt / s).numpy()
        dst, moved = out / f"AI_dots{p.stem}.tif", np.zeros(len(pt), bool)
        if dst.exists():  # keep points a person has corrected in ImageJ
            saved = embedded_points(dst)
            if saved is None or len(saved) != len(pt):
                print(p.name, f"| SKIPPED: saved copy has {0 if saved is None else len(saved)} points, needs {len(pt)}", flush=True)
                continue
            moved = np.linalg.norm(saved - pt, axis=1) > 2
            pt = saved
        flags = [str(i + 1) for i, v in enumerate(spread.tolist()) if v > a.flag and not moved[i]]
        if a.plane == "TA" and not sides_ok(pt):
            flags.append("wrong side?")
        if dst.name in reviewed_names(out):
            flags = ["reviewed"]
        if not dst.exists():
            write_points_tif(dst, a_img, pt)
        write_results_csv(out / f"AI_Results{p.stem}.csv", a_img, pt)
        im = Image.fromarray(a_img)
        im.thumbnail((1400, 1400))
        k, d = im.width / a_img.shape[1], ImageDraw.Draw(im)
        for i, (x, y) in enumerate(pt * k):
            c = "red" if str(i + 1) in flags else "yellow"
            d.ellipse([x - 4, y - 4, x + 4, y + 4], outline=c, width=2)
            d.text((x + 6, y - 6), str(i + 1), fill=c, font_size=20)
        im.save(out / "previews" / f"{p.stem}.jpg", quality=88)
        rows.append({"image": p.name, "check_landmarks": " ".join(flags), **{n: round(v * a.scale, 3) for n, v in distances(pt, a.plane).items()}})
        print(p.name, "| check: " + " ".join(flags) if flags else "", f"| {moved.sum()} corrected by hand" if moved.any() else "", flush=True)
    if skipped:
        print(f"\nSkipped {len(skipped)} files because their names say another plane. If any are really {a.plane}, rename a copy and run again:\n  " + "\n  ".join(skipped))
    if not rows:
        sys.exit(f"No {a.plane} .tif images found in {src}")
    with open(out / "measurements.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"\n{len(rows)} images done, {sum(bool(r['check_landmarks']) for r in rows)} flagged for checking.\n{out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("train", "test"):
        q = sub.add_parser(c)
        q.add_argument("folders", nargs="+")
        q.add_argument("--plane", default="TA", choices=PLANES)
        q.add_argument("--epochs", type=int, default=100)
        q.add_argument("--min-images", type=int, default=80)
        q.add_argument("--folds", type=int, default=5)
        q.add_argument("--only", type=int, default=0, help="run only the first N rounds")
    q = sub.add_parser("place")
    q.add_argument("folder")
    q.add_argument("--plane", default="TA", choices=PLANES)
    q.add_argument("--flag", type=float, default=0.05, help="flag landmarks whose expected error is above this fraction of body length")
    q.add_argument("--scale", type=float, default=1.0, help="multiply distances by this, e.g. mm per pixel")
    q = sub.add_parser("export")
    q.add_argument("folders", nargs="*")
    q.add_argument("--design", help="read folder names from this design.csv (rows with include = yes)")
    q.add_argument("--root", default=str(Path.home() / "Downloads"), help="where the --design folders are")
    q.add_argument("--plane", default="TA", choices=PLANES)
    q.add_argument("--out", default=str(HERE / "analysis" / "landmarks.csv"))
    q.add_argument("--no-hash", action="store_true", help="skip the duplicate-photo check (faster)")
    q = sub.add_parser("review")
    q.add_argument("folder")
    q.add_argument("--plane", default="TA", choices=PLANES)
    q.add_argument("--scale", type=float, default=1.0, help="same as for place: multiply distances by this")
    q.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    {"train": cmd_train, "test": cmd_test, "place": cmd_place, "export": cmd_export, "review": cmd_review}[a.cmd](a)
