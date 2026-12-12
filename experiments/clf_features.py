"""
experiments/clf_features.py — atributos por superpixel para o classificador.

Para cada tile e cada método: segmenta (k superpixels), calcula um vetor de
atributos por superpixel e as contagens do gabarito dentro dele. Com as
contagens dá para (a) gerar o rótulo de treino (cobertura >= tau) e (b) medir
o IoU em pixels de qualquer predição por superpixel, sem guardar a segmentação:
todos os pixels de um superpixel recebem a mesma predição.

Saída: um .npz por bloco de tiles (resumível). Uso:
    python -m experiments.clf_features --root DATASET --split train \
        --ids ids_train.txt --out feats/train --methods SLIC GRID ... \
        --k 500 --workers 4 [--budget 160]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.dataset import CLASSES  # noqa: E402

N_CLS = len(CLASSES)
BASE = ["R", "G", "B", "N", "NDVI", "GRAD"]
FEATURE_NAMES = (
    [f"mean_{c}" for c in BASE] + [f"std_{c}" for c in BASE]
    + [f"dtile_{c}" for c in BASE]          # média do SP − média do tile
    + [f"nbr_{c}" for c in BASE]            # média dos vizinhos
    + [f"dnbr_{c}" for c in BASE]           # média do SP − média dos vizinhos
    + [f"tile_{c}" for c in BASE]           # contexto global do tile
    + ["log_area", "valid_frac", "compact", "n_nbrs"]
)
N_FEAT = len(FEATURE_NAMES)


# ───────────────────────── leitura ─────────────────────────
def _read(p: Path, gray: bool) -> np.ndarray:
    im = Image.open(p)
    return np.asarray(im.convert("L" if gray else "RGB"))


def load_tile(root: Path, split: str, tid: str) -> dict:
    d = root / split
    rgb = _read(d / "images" / "rgb" / f"{tid}.jpg", False)
    nir = _read(d / "images" / "nir" / f"{tid}.jpg", True)
    valid = _read(d / "masks" / f"{tid}.png", True) > 0
    bnd = d / "boundaries" / f"{tid}.png"
    if bnd.exists():
        valid &= _read(bnd, True) > 0
    labels = np.zeros((N_CLS,) + valid.shape, bool)
    for i, c in enumerate(CLASSES):
        p = d / "labels" / c / f"{tid}.png"
        if p.exists():
            labels[i] = (_read(p, True) > 0) & valid
    return {"img": np.dstack([rgb, nir]), "valid": valid, "labels": labels}


# ───────────────────────── atributos ─────────────────────────
def channels(img: np.ndarray) -> np.ndarray:
    f = img.astype(np.float32) / 255.0
    r, g, b, n = f[..., 0], f[..., 1], f[..., 2], f[..., 3]
    ndvi = (n - r) / (n + r + 1e-6)
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    grad = np.hypot(ndimage.sobel(gray, 0), ndimage.sobel(gray, 1))
    return np.stack([r, g, b, n, ndvi, grad], -1)  # H×W×6


def sp_features(ch: np.ndarray, seg: np.ndarray, valid: np.ndarray,
                labels: np.ndarray):
    n = int(seg.max()) + 1
    s = seg.ravel()
    v = valid.ravel()
    sv = s[v]
    area = np.bincount(s, minlength=n).astype(np.float32)
    vc = np.bincount(sv, minlength=n).astype(np.float32)
    keep = vc > 0
    den = np.maximum(vc, 1)[:, None]

    X = ch.reshape(-1, ch.shape[-1])[v]
    sums = np.stack([np.bincount(sv, X[:, j], n) for j in range(X.shape[1])], 1)
    sq = np.stack([np.bincount(sv, X[:, j] ** 2, n) for j in range(X.shape[1])], 1)
    mean = sums / den
    std = np.sqrt(np.maximum(sq / den - mean ** 2, 0))
    tile = X.mean(0) if len(X) else np.zeros(X.shape[1], np.float32)

    # adjacência 4-vizinhos e perímetro
    a = np.concatenate([seg[:, :-1].ravel(), seg[:-1, :].ravel()])
    b = np.concatenate([seg[:, 1:].ravel(), seg[1:, :].ravel()])
    m = a != b
    a, b = a[m], b[m]
    per = np.bincount(a, minlength=n) + np.bincount(b, minlength=n)
    pairs = np.unique(np.stack([np.minimum(a, b), np.maximum(a, b)], 1), axis=0)
    i, j = pairs[:, 0], pairs[:, 1]
    w = keep[i] & keep[j]
    i, j = i[w], j[w]
    nb_sum = np.zeros_like(mean)
    np.add.at(nb_sum, i, mean[j])
    np.add.at(nb_sum, j, mean[i])
    deg = np.bincount(i, minlength=n) + np.bincount(j, minlength=n)
    nbr = np.where(deg[:, None] > 0, nb_sum / np.maximum(deg, 1)[:, None], mean)
    compact = 4 * np.pi * area / np.maximum(per.astype(np.float32), 1) ** 2

    F = np.concatenate([
        mean, std, mean - tile, nbr, mean - nbr,
        np.broadcast_to(tile, mean.shape),
        np.log1p(area)[:, None], (vc / np.maximum(area, 1))[:, None],
        np.minimum(compact, 1.5)[:, None], deg[:, None].astype(np.float32),
    ], 1).astype(np.float32)

    gtc = np.stack([np.bincount(s[labels[c].ravel()], minlength=n)
                    for c in range(N_CLS)], 1)
    bg = np.bincount(s[v & ~labels.any(0).ravel()], minlength=n)
    return (F[keep], vc[keep].astype(np.int32), gtc[keep].astype(np.int32),
            bg[keep].astype(np.int32))


# ───────────────────────── worker ─────────────────────────
_G: dict = {}


def _init(root, split, methods, k, params, bench):
    from methods import get_method
    from methods import tier3_imscience
    if bench:
        tier3_imscience.set_benchmark_root(bench)
    _G.update(root=Path(root), split=split, methods=methods, k=k,
              params=params, get_method=get_method)
    try:
        os.nice(5)
    except OSError:
        pass


def _work(tid: str):
    t = load_tile(_G["root"], _G["split"], tid)
    ch = channels(t["img"])
    out = {}
    for m in _G["methods"]:
        t0 = time.perf_counter()
        try:
            seg = _G["get_method"](m, _G["k"], _G["params"].get(m, {})).segment(t["img"])
        except Exception as e:  # registra e segue
            out[m] = ("err", repr(e)[:200])
            continue
        dt = time.perf_counter() - t0
        out[m] = sp_features(ch, seg.astype(np.int64), t["valid"], t["labels"]) + (dt,)
    return tid, out


def run(args):
    import multiprocessing as mp
    cfg = yaml.safe_load(open(ROOT / "config.yaml"))
    params = cfg.get("method_params", {})
    ids = [l.strip() for l in open(args.ids) if l.strip()]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    shards = [ids[i:i + args.shard] for i in range(0, len(ids), args.shard)]
    todo = [(si, sh) for si, sh in enumerate(shards)
            if not (out / f"shard_{si:04d}.npz").exists()]
    t_start = time.perf_counter()
    if not todo:
        print("COMPLETO", len(shards), "blocos")
        return
    ctx = mp.get_context("fork")
    flat = [(si, tid) for si, sh in todo for tid in sh]
    with ctx.Pool(args.workers, _init, (args.root, args.split, args.methods,
                                         args.k, params, args.bench)) as pool:
        # imap contínuo: os workers não ficam ociosos na fronteira entre blocos
        buf: dict = {}
        for (si, _), r in zip(flat, pool.imap(_work, [t for _, t in flat], chunksize=1)):
            buf.setdefault(si, []).append(r)
            if len(buf[si]) < len(shards[si]):
                continue
            res = buf.pop(si)
            pack = {"tile_ids": np.array([r[0] for r in res])}
            errs = []
            for m in args.methods:
                Fs, vcs, gts, bgs, tix, times = [], [], [], [], [], []
                for ti, (tid, o) in enumerate(res):
                    r_ = o[m]
                    if isinstance(r_[0], str):
                        errs.append(f"{m} {tid} {r_[1]}")
                        continue
                    F, vc, gt, bg, dt = r_
                    Fs.append(F.astype(np.float16)); vcs.append(vc); gts.append(gt)
                    bgs.append(bg); tix.append(np.full(len(vc), ti, np.int32))
                    times.append(dt)
                if not Fs:
                    continue
                pack[f"{m}__X"] = np.concatenate(Fs)
                pack[f"{m}__vc"] = np.concatenate(vcs)
                pack[f"{m}__gt"] = np.concatenate(gts)
                pack[f"{m}__bg"] = np.concatenate(bgs)
                pack[f"{m}__tile"] = np.concatenate(tix)
                pack[f"{m}__time"] = np.array(times, np.float32)
            tmp = out / f"shard_{si:04d}.tmp.npz"
            np.savez_compressed(tmp, **pack)
            tmp.rename(out / f"shard_{si:04d}.npz")
            if errs:
                with open(out / "errors.log", "a") as f:
                    f.write("\n".join(errs) + "\n")
            print(f"bloco {si + 1}/{len(shards)}  {time.perf_counter() - t_start:.0f}s",
                  flush=True)
            if args.budget and time.perf_counter() - t_start > args.budget:
                break
    done = len(list(out.glob("shard_*[0-9].npz")))
    print(("COMPLETO" if done == len(shards) else "PARCIAL"), done, "/", len(shards))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--ids", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--methods", nargs="+", required=True)
    p.add_argument("--k", type=int, default=500)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--shard", type=int, default=8)
    p.add_argument("--budget", type=float, default=0)
    p.add_argument("--bench", default="")
    run(p.parse_args())
