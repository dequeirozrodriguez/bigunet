#!/usr/bin/env python3
import argparse, math, csv, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt

# ---------- utils ----------
def to_img(t):
    if t.ndim == 3 and t.shape[0] == 1: t = t[0]
    return t.detach().cpu().numpy()

def im(ax, arr, title, log1p=False):
    a = np.log1p(arr) if log1p else arr
    ax.imshow(a, cmap="viridis"); ax.set_title(title + (" [log1p]" if log1p else "")); ax.axis("off")

def fss(pred_bin, obs_bin, k=9):
    c = 1
    w = torch.ones(c, 1, k, k, device=pred_bin.device, dtype=pred_bin.dtype) / (k*k)
    p = F.conv2d(pred_bin, w, padding=k//2, groups=c)
    o = F.conv2d(obs_bin,  w, padding=k//2, groups=c)
    mse = ((p - o)**2).mean()
    denom = (p**2).mean() + (o**2).mean()
    return 1.0 - mse / (denom + 1e-8)

def csi_ets(pred_bin, obs_bin):
    hits = (pred_bin & obs_bin).float().sum()
    fa   = (pred_bin & (~obs_bin)).float().sum()
    miss = ((~pred_bin) & obs_bin).float().sum()
    csi = hits / (hits + miss + fa + 1e-8)
    n = pred_bin.numel()
    hits_rand = ((hits + miss) * (hits + fa)) / max(1.0, n)
    ets = (hits - hits_rand) / (hits + miss + fa - hits_rand + 1e-8)
    return csi, ets

def exceed_prob_fullfield(mu, sigma, p0, baseline, thresh):
    """
    P(Y > thresh) where Y = baseline + R, and R ~ zero-censored LogNormal(mu, sigma).
    => P(R > max(0, thresh - baseline)).
    """
    t_res = (thresh - baseline).clamp_min(0.0)  # [1,H,W]
    if (t_res <= 0).all():
        return (1.0 - p0)  # always above threshold if residual threshold <= 0
    # For pixels where t_res>0:
    z = (t_res.clamp_min(1e-12).log() - mu) / (sigma + 1e-8)
    tail = 0.5 * (1 - torch.erf(z / math.sqrt(2.0)))   # 1 - Phi(z)
    return (1.0 - p0) * tail

def sample_crps_censored_lognormal(mu, sigma, p0, y, nsamples=32):
    B, C, H, W = mu.shape
    u = torch.rand(B, 1, H, W, nsamples, device=mu.device, dtype=mu.dtype)
    is_zero = (u < p0.unsqueeze(-1)).float()
    eps = torch.randn(B, 1, H, W, nsamples, device=mu.device, dtype=mu.dtype)
    x_pos = torch.exp(mu.unsqueeze(-1) + sigma.unsqueeze(-1) * eps)
    X = (1.0 - is_zero) * x_pos
    y_exp = y.unsqueeze(-1)
    term1 = (X - y_exp).abs().mean(dim=-1)
    Xp = X.unsqueeze(-1); Xq = X.unsqueeze(-2)
    term2 = 0.5 * (Xp - Xq).abs().mean(dim=(-1, -2))
    return (term1 - term2).mean()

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

# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="path to best_precip_unet.pt")
    ap.add_argument("--data", required=True, help="folder with .pt samples (search is recursive)")
    ap.add_argument("--out",  default="./eval_out", help="output dir for PNGs and CSV")
    ap.add_argument("--log1p", action="store_true", help="add log1p row to PNGs")
    ap.add_argument("--limit", type=int, default=0, help="limit #samples (0 = all)")
    ap.add_argument("--thresholds", type=float, nargs="+", default=[1,5,10,20])
    args = ap.parse_args()

    ckpt_path = Path(args.ckpt)
    data_dir  = Path(args.data)
    out_dir   = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not ckpt_path.exists():
        print(f"[ERR] checkpoint not found: {ckpt_path}", file=sys.stderr); sys.exit(1)
    if not data_dir.exists():
        print(f"[ERR] data folder not found: {data_dir}", file=sys.stderr); sys.exit(1)

    pt_files = sorted(data_dir.rglob("*.pt"))
    if not pt_files:
        print(f"[ERR] no .pt files under: {data_dir} (recursive search).", file=sys.stderr); sys.exit(1)

    if args.limit > 0:
        pt_files = pt_files[:args.limit]

    print(f"[OK] Using CPU. Found {len(pt_files)} samples under {data_dir}")
    print(f"[OK] Will save PNGs + CSV to {out_dir}")

    device = torch.device("cpu")
    print(f"[..] Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model = build_model_from_ckpt(ckpt).to(device).eval()
    model.load_state_dict(ckpt["model_state"], strict=True)
    print("[OK] Model built & state loaded")

    csv_path = out_dir / "metrics.csv"
    fails_path = out_dir / "failures.txt"
    n_fail = 0

    with open(csv_path, "w", newline="") as fcsv:
        writer = csv.writer(fcsv)
        header = ["file", "CRPS", "L1log1p"] + sum(([f"FSS@{t}", f"CSI@{t}", f"ETS@{t}", f"Brier@{t}"] for t in args.thresholds), [])
        writer.writerow(header)

        for i, p in enumerate(pt_files, 1):
            p = Path(p)
            print(f"[{i}/{len(pt_files)}] {p.name} ...", flush=True)
            try:
                d = torch.load(p, map_location="cpu")
                x = d["x"].unsqueeze(0).to(device)        # [1,C,H,W]
                baseline = d["baseline"].to(device)       # [1,H,W]
                y = d["y"].to(device)                     # [1,H,W]

                with torch.no_grad():
                    out = model(x)
                    if isinstance(out, tuple) and isinstance(out[0], tuple):
                        (mu, sigma, p0) = out[0]
                    elif isinstance(out, tuple):
                        (mu, sigma, p0) = out
                    else:
                        raise RuntimeError("Model must return (mu,sigma,p0).")

                    # clamps for stability (rare synthetic extremes)
                    mu = mu.clamp_min(-12)
                    sigma = sigma.clamp_max(4.0)

                    mean = (1.0 - p0) * torch.exp(mu + 0.5 * sigma * sigma)   # [1,1,H,W]
                    pred = baseline + mean[0]                                 # [1,H,W]

                    # metrics
                    crps = sample_crps_censored_lognormal(mu, sigma, p0, (y - baseline).clamp_min(0.0)).item()
                    l1lp = F.l1_loss(torch.log1p(pred.clamp_min(0)), torch.log1p(y)).item()

                    row = [p.name, crps, l1lp]
                    for t in args.thresholds:
                        pb = (pred > t)
                        ob = (y > t)
                        f = fss(pb.float(), ob.float(), k=9).item()
                        csi, ets = csi_ets(pb, ob); c, e = float(csi), float(ets)
                        # proper exceedance on FULL field using mixture & baseline
                        prob = exceed_prob_fullfield(mu, sigma, p0, baseline, t)
                        brier = ((prob - ob.float())**2).mean().item()
                        row += [f, c, e, brier]
                    writer.writerow(row)

                # save PNG
                rows = 2 if args.log1p else 1
                fig, axes = plt.subplots(rows, 3, figsize=(12, 4*rows))
                if rows == 1:
                    axes = np.expand_dims(axes,0)
                im(axes[0,0], to_img(y),        "y")
                im(axes[0,1], to_img(baseline), "baseline")
                im(axes[0,2], to_img(pred),     "pred")
                if args.log1p:
                    im(axes[1,0], to_img(y),        "y",        log1p=True)
                    im(axes[1,1], to_img(baseline), "baseline", log1p=True)
                    im(axes[1,2], to_img(pred),     "pred",     log1p=True)
                fig.tight_layout()
                out_png = out_dir / f"{p.stem}.png"
                fig.savefig(out_png, dpi=150); plt.close(fig)
                print(f"    -> saved {out_png}")

            except Exception as e:
                n_fail += 1
                print(f"    !! failed: {e}", file=sys.stderr)
                with open(fails_path, "a") as ff:
                    ff.write(f"{p}\n{e}\n\n")

    print(f"[DONE] CSV -> {csv_path}")
    if n_fail:
        print(f"[WARN] {n_fail} sample(s) failed. See {fails_path}")
    print(f"[OK] PNGs in -> {out_dir}")
if __name__ == "__main__":
    main()

