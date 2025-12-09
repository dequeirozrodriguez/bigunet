#!/usr/bin/env python3
import argparse, torch, matplotlib.pyplot as plt, numpy as np
from pathlib import Path

def to_img(t):
    if t.ndim == 3 and t.shape[0] == 1:
        t = t[0]
    return t.detach().cpu().numpy()

def im(ax, arr, title, log1p=False):
    a = np.log1p(arr) if log1p else arr
    ax.imshow(a, cmap="viridis")
    ax.set_title(title + (" [log1p]" if log1p else ""))
    ax.axis("off")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt", required=True, help="path to sample .pt (with x/baseline/y/optional coarse)")
    ap.add_argument("--out", default="sample_vis.png")
    ap.add_argument("--xch", type=int, default=4, help="how many x channels to show")
    ap.add_argument("--log1p", action="store_true", help="add a second row with log1p views")
    args = ap.parse_args()

    d = torch.load(args.pt, map_location="cpu")
    x = d["x"]; baseline = d["baseline"]; y = d["y"]

    rows = 2 if args.log1p else 1
    cols = 3 + min(args.xch, x.shape[0])
    fig, axes = plt.subplots(rows, cols, figsize=(3.0*cols, 3.0*rows))
    if rows == 1: axes = np.expand_dims(axes, 0)

    im(axes[0,0], to_img(y),        "y (truth)")
    im(axes[0,1], to_img(baseline), "baseline")
    im(axes[0,2], to_img(to_img(y) - to_img(baseline)), "residual")
    for i in range(min(args.xch, x.shape[0])):
        im(axes[0, 3+i], to_img(x[i]), f"x[{i}]")

    if args.log1p:
        im(axes[1,0], to_img(y),        "y",        log1p=True)
        im(axes[1,1], to_img(baseline), "baseline", log1p=True)
        im(axes[1,2], to_img(to_img(y) - to_img(baseline)), "residual", log1p=True)
        for i in range(min(args.xch, x.shape[0])):
            im(axes[1, 3+i], to_img(x[i]), f"x[{i}]", log1p=True)

    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"saved -> {args.out}")

if __name__ == "__main__":
    main()

