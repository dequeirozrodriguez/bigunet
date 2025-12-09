
import math
import time
from dataclasses import dataclass
from typing import Tuple, Optional, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pathlib import Path

from unet_modular import (
    UNet,
    sample_crps_censored_lognormal,
    sobel_gradient_loss,
    enforce_block_sum,
)

# ============================== Dataset =======================================
class PrecipPatchDataset(Dataset):
    """
    Expects directory of .pt dicts with:
      - 'x':        [C_in, H, W]  (inputs on HR grid)
      - 'baseline': [1, H, W]     (conservative upsample baseline)
      - 'coarse':   [1, Hc, Wc]   (optional; for conservation penalty/hard layer)
      - 'y':        [1, H, W]     (HR ground truth)
    """
    def __init__(self, folder: str):
        super().__init__()
        p = Path(folder)
        self.files = sorted([str(f) for f in p.glob("*.pt")])
        if not self.files:
            raise FileNotFoundError(f"No .pt files found in {folder}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        d = torch.load(self.files[idx], map_location="cpu")
        x = d["x"].float()
        baseline = d["baseline"].float()
        y = d["y"].float()
        coarse = d.get("coarse")
        if coarse is not None: coarse = coarse.float()
        return {"x": x, "baseline": baseline, "y": y, "coarse": coarse}


# ============================== Metrics =======================================
def _box_filter2d(x: torch.Tensor, k: int) -> torch.Tensor:
    c = x.size(1)
    w = torch.ones(c, 1, k, k, device=x.device, dtype=x.dtype) / (k * k)
    return F.conv2d(x, w, padding=k // 2, groups=c)

def fss(pred: torch.Tensor, target: torch.Tensor, k: int = 9) -> torch.Tensor:
    p = _box_filter2d(pred, k); o = _box_filter2d(target, k)
    mse = ((p - o) ** 2).mean()
    denom = (p ** 2).mean() + (o ** 2).mean()
    return 1.0 - mse / (denom + 1e-8)

def csi_ets(pred_bin: torch.Tensor, obs_bin: torch.Tensor):
    hits = (pred_bin & obs_bin).float().sum()
    fa   = (pred_bin & (~obs_bin)).float().sum()
    miss = ((~pred_bin) & obs_bin).float().sum()
    csi = hits / (hits + miss + fa + 1e-8)
    n = pred_bin.numel()
    hits_rand = ((hits + miss) * (hits + fa)) / max(1.0, n)
    ets = (hits - hits_rand) / (hits + miss + fa - hits_rand + 1e-8)
    return csi, ets

def exceedance_prob(mu: torch.Tensor, sigma: torch.Tensor, p0: torch.Tensor, thresh_mm: float) -> torch.Tensor:
    if thresh_mm <= 0.0: return 1.0 - p0
    z = (math.log(thresh_mm) - mu) / (sigma + 1e-8)
    tail = 0.5 * (1 - torch.erf(z / math.sqrt(2.0)))
    return (1.0 - p0) * tail

def brier_score(prob: torch.Tensor, event: torch.Tensor) -> torch.Tensor:
    return ((prob - event) ** 2).mean()


# ============================== Trainer =======================================
@dataclass
class TrainConfig:
    train_dir: str
    val_dir: str
    epochs: int = 20
    batch_size: int = 4
    num_workers: int = 4
    lr: float = 2e-4
    weight_decay: float = 1e-2
    amp: bool = True
    compile: bool = False

    in_channels: int = 12
    attention: str = "gate"
    upsample: str = "pixelshuffle"
    center_type: str = "conv_aspp"
    center_args: dict = None

    w_crps: float = 0.7
    w_l1_log1p: float = 0.2
    w_sobel: float = 0.1
    w_cons: float = 0.0

    block: Optional[Tuple[int, int]] = None
    thresholds: Tuple[float, ...] = (1.0, 5.0, 10.0, 20.0)

def make_model(cfg: TrainConfig) -> UNet:
    head_cfg = {"type": "censored_lognormal", "args": {"min_sigma": 1e-3}}
    model = UNet(
        n_channels=cfg.in_channels,
        n_classes=1,
        attention=cfg.attention,
        center={"type": cfg.center_type, "args": (cfg.center_args or {"deformable": False})},
        upsample=cfg.upsample,
        head=head_cfg,
    )
    return model

def train_one_epoch(model, opt, loader, device, scaler, cfg: TrainConfig):
    model.train()
    loss_meter = 0.0
    for batch in loader:
        x = batch["x"].to(device)
        baseline = batch["baseline"].to(device)
        y = batch["y"].to(device)
        coarse = batch["coarse"]
        if coarse is not None: coarse = coarse.to(device)

        opt.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=cfg.amp):
            out = model(x)
            if isinstance(out, tuple) and isinstance(out[0], tuple): (mu, sigma, p0) = out[0]
            elif isinstance(out, tuple): (mu, sigma, p0) = out
            else: raise RuntimeError("Unexpected model output. Expected (mu,sigma,p0).")

            mean = (1.0 - p0) * torch.exp(mu + 0.5 * sigma * sigma)
            pred_det = baseline + mean

            crps = sample_crps_censored_lognormal(mu, sigma, p0, (y - baseline).clamp_min_(0.0))
            l1   = F.l1_loss(torch.log1p(pred_det), torch.log1p(y))
            sob  = sobel_gradient_loss(pred_det, y)

            total = cfg.w_crps * crps + cfg.w_l1_log1p * l1 + cfg.w_sobel * sob

            if cfg.w_cons > 0.0 and (cfg.block is not None) and (coarse is not None):
                ky, kx = cfg.block
                pooled = F.avg_pool2d(pred_det, kernel_size=(ky, kx), stride=(ky, kx)) * (ky * kx)
                cons = F.mse_loss(pooled, coarse); total = total + cfg.w_cons * cons

        if scaler is not None:
            scaler.scale(total).backward()
            scaler.step(opt); scaler.update()
        else:
            total.backward(); opt.step()

        loss_meter += float(total.detach().cpu())

    return loss_meter / max(1, len(loader))

@torch.no_grad()
def validate(model, loader, device, cfg: TrainConfig) -> Dict[str, float]:
    model.eval()
    out_metrics = {"CRPS": 0.0, "L1log1p": 0.0, "Sobel": 0.0}
    counts = 0
    for batch in loader:
        x = batch["x"].to(device)
        baseline = batch["baseline"].to(device)
        y = batch["y"].to(device)

        out = model(x)
        if isinstance(out, tuple) and isinstance(out[0], tuple): (mu, sigma, p0) = out[0]
        elif isinstance(out, tuple): (mu, sigma, p0) = out
        else: raise RuntimeError("Unexpected model output. Expected (mu,sigma,p0).")

        mean = (1.0 - p0) * torch.exp(mu + 0.5 * sigma * sigma)
        pred_det = baseline + mean

        crps = sample_crps_censored_lognormal(mu, sigma, p0, (y - baseline).clamp_min_(0.0))
        l1   = F.l1_loss(torch.log1p(pred_det), torch.log1p(y))
        sob  = sobel_gradient_loss(pred_det, y)

        out_metrics["CRPS"] += float(crps.cpu())
        out_metrics["L1log1p"] += float(l1.cpu())
        out_metrics["Sobel"] += float(sob.cpu())

        for t in cfg.thresholds:
            pred_bin = (pred_det > t); obs_bin = (y > t)
            from_prob = (1.0 - p0) * 0.5 * (1 - torch.erf((math.log(t) - mu) / ((sigma + 1e-8) * math.sqrt(2.0)))) if t > 0 else (1 - p0)
            # Brier score for event Y>t
            bs = ((from_prob - obs_bin.float())**2).mean().item()
            f = fss(pred_bin.float(), obs_bin.float(), k=9).item()
            csi, ets = csi_ets(pred_bin, obs_bin); c, e = float(csi.cpu()), float(ets.cpu())

            out_metrics[f"Brier@{t}"] = out_metrics.get(f"Brier@{t}", 0.0) + bs
            out_metrics[f"FSS@{t}"]   = out_metrics.get(f"FSS@{t}", 0.0) + f
            out_metrics[f"CSI@{t}"]   = out_metrics.get(f"CSI@{t}", 0.0) + c
            out_metrics[f"ETS@{t}"]   = out_metrics.get(f"ETS@{t}", 0.0) + e
        counts += 1

    for k in list(out_metrics.keys()):
        out_metrics[k] /= max(1, counts)
    return out_metrics

def run(cfg: TrainConfig):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds = PrecipPatchDataset(cfg.train_dir)
    val_ds = PrecipPatchDataset(cfg.val_dir)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=max(1, cfg.batch_size // 2), shuffle=False, num_workers=cfg.num_workers, pin_memory=True)

    model = make_model(cfg).to(device)
    if cfg.compile and hasattr(torch, "compile"):
        model = torch.compile(model)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.amp)

    best = float("inf")
    for epoch in range(1, cfg.epochs + 1):
        tr_loss = train_one_epoch(model, opt, train_loader, device, scaler, cfg)
        val_metrics = validate(model, val_loader, device, cfg)
        print(f"[{epoch:03d}/{cfg.epochs}] train_loss={tr_loss:.4f}  val_CRPS={val_metrics['CRPS']:.4f} "
              + " ".join([f"FSS@{t}={val_metrics[f'FSS@{t}']:.3f}" for t in cfg.thresholds]))

        if val_metrics["CRPS"] < best:
            best = val_metrics["CRPS"]
            torch.save({
                "model_state": model.state_dict(),
                "cfg": cfg.__dict__,
                "epoch": epoch,
                "val_metrics": val_metrics,
            }, "best_precip_unet.pt")
            print("  -> saved best_precip_unet.pt")
    print("Done. Best CRPS:", best)

if __name__ == "__main__":
    # Inline quick config for smoke runs; replace with YAML loader in practice.
    cfg = TrainConfig(
        train_dir="./data/train",
        val_dir="./data/val",
        epochs=2,
        batch_size=2,
        num_workers=0,
        in_channels=12,
        attention="gate",
        upsample="pixelshuffle",
        center_type="conv_aspp",
        center_args={"deformable": False},
        block=None,
        thresholds=(1.0, 5.0, 10.0, 20.0),
    )
    run(cfg)

