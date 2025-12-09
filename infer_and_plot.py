#!/usr/bin/env python3
import argparse, torch, matplotlib.pyplot as plt, numpy as np
from pathlib import Path

def to_img(t):
    if t.ndim == 3 and t.shape[0] == 1: t = t[0]
    return t.detach().cpu().numpy()

def im(ax, arr, title, log1p=False):
    a = np.log1p(arr) if log1p else arr
    ax.imshow(a, cmap="viridis"); ax.set_title(title + (" [log1p]" if log1p else "")); ax.axis("off")

def build_model_from_ckpt(ckpt_dict):
    from unet_modular import UNet
    cfg = ckpt_dict.get("cfg", {})
    in_ch = int(cfg.get("in_channels", 12))
    attention = cfg.get("attention", "gate")
    upsample = cfg.get("upsample", "pixelshuffle")
    center_type = cfg.get("center_type", "conv_aspp")
    center_args = cfg.get("center_args", {"deformable": False})
    head = {"type":"censored_lognormal","args":{"min_sigma":1e-3}}
    return UNet(n_channels=in_ch, n_classes=1,
                attention=attention, upsample=upsample,
                center={"type": center_type, "args": center_args},
                head=head)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="best_precip_unet.pt")
    ap.add_argument("--sample", required=True, help="sample .pt (with x/baseline/y)")
    ap.add_argument("--out", default="pred_vis.png")
    args = ap.parse_args()

    device = torch.device("cpu")  # force CPU
    ckpt = torch.load(args.ckpt, map_location="cpu")
    model = build_model_from_ckpt(ckpt).to(device).eval()
    model.load_state_dict(ckpt["model_state"], strict=True)

    data = torch.load(args.sample, map_location="cpu")
    x = data["x"].unsqueeze(0).to(device)        # [1,C,H,W]
    baseline = data["baseline"].to(device)       # [1,H,W] or [1,1,H,W] in some datasets
    if baseline.ndim == 3: baseline = baseline
    elif baseline.ndim == 4: baseline = baseline[0]
    y = data["y"]

    with torch.no_grad():
        out = model(x)
        if isinstance(out, tuple) and isinstance(out[0], tuple):
            (mu, sigma, p0) = out[0]
        elif isinstance(out, tuple):
            (mu, sigma, p0) = out
        else:
            raise RuntimeError("Unexpected model output; expected (mu,sigma,p0).")
        # E[Y] for censored lognormal, then add baseline (residual learning)
        mean = (1.0 - p0) * torch.exp(mu + 0.5 * sigma * sigma)   # [1,1,H,W]
        pred = baseline + mean[0]                                  # [1,H,W]

    # Plot (linear and log1p rows)
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    im(axes[0,0], to_img(y),        "y")
    im(axes[0,1], to_img(baseline), "baseline")
    im(axes[0,2], to_img(pred),     "pred")
    im(axes[1,0], to_img(y),        "y",        log1p=True)
    im(axes[1,1], to_img(baseline), "baseline", log1p=True)
    im(axes[1,2], to_img(pred),     "pred",     log1p=True)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"saved -> {args.out}")

if __name__ == "__main__":
    main()

