
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint_sequential

# ============================= utils =========================================
def _make_norm(norm: str, c: int) -> nn.Module:
    norm = (norm or "bn").lower()
    if norm == "bn": return nn.BatchNorm2d(c)
    if norm == "gn": return nn.GroupNorm(max(1, min(32, c)), c)
    if norm == "in": return nn.InstanceNorm2d(c, affine=True, track_running_stats=False)
    raise ValueError(f"norm must be 'bn'|'gn'|'in', got {norm}")

def _make_act(act: str) -> nn.Module:
    act = (act or "relu").lower()
    if act == "relu": return nn.ReLU(inplace=True)
    if act == "silu": return nn.SiLU(inplace=True)
    if act == "leaky": return nn.LeakyReLU(0.01, inplace=True)
    raise ValueError(f"act must be 'relu'|'silu'|'leaky', got {act}")

# ============================= attention =====================================
class SqueezeExcite(nn.Module):
    def __init__(self, c: int, reduction: int = 16):
        super().__init__()
        h = max(8, c // reduction)
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(c, h, 1, bias=True), nn.ReLU(inplace=True),
            nn.Conv2d(h, c, 1, bias=True), nn.Sigmoid(),
        )
    def forward(self, x):
        return x * self.fc(self.avg(x))

class AttentionGate(nn.Module):
    def __init__(self, F_l: int, F_g: int, F_int: int):
        super().__init__()
        self.Wg = nn.Sequential(nn.Conv2d(F_g, F_int, 1, bias=True), nn.BatchNorm2d(F_int))
        self.Wx = nn.Sequential(nn.Conv2d(F_l, F_int, 1, bias=True), nn.BatchNorm2d(F_int))
        self.psi = nn.Sequential(nn.Conv2d(F_int, 1, 1, bias=True), nn.Sigmoid())
        self.act = nn.ReLU(inplace=True)
    def forward(self, x_l, g):
        a = self.act(self.Wg(g) + self.Wx(x_l))
        alpha = self.psi(a)
        return x_l * alpha

# ============================= core blocks ===================================
class DoubleConv(nn.Module):
    def __init__(self, ci: int, co: int, mid: int | None = None, norm="bn", act="relu"):
        super().__init__()
        mid = mid or co
        self.double_conv = nn.Sequential(
            nn.Conv2d(ci, mid, 3, padding=1, bias=False),
            _make_norm(norm, mid),
            _make_act(act),
            nn.Conv2d(mid, co, 3, padding=1, bias=False),
            _make_norm(norm, co),
            _make_act(act),
        )
    def forward(self, x): return self.double_conv(x)

class Down(nn.Module):
    def __init__(self, ci, co, norm="bn", act="relu"):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(ci, co, norm=norm, act=act),
        )
    def forward(self, x): return self.maxpool_conv(x)

class Up(nn.Module):
    def __init__(self, in_ch, out_ch, *, bilinear=True, norm="bn", act="relu", attention="none"):
        super().__init__()
        self.bilinear = bilinear
        att = (attention or "none").lower()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
            self.conv = DoubleConv(in_ch, out_ch, mid=in_ch // 2, norm=norm, act=act)
            gate_in = in_ch // 2
        else:
            self.up = nn.ConvTranspose2d(in_ch // 2, in_ch // 2, 2, stride=2)
            self.conv = DoubleConv(in_ch, out_ch, norm=norm, act=act)
            gate_in = in_ch // 2
        if att == "gate":
            self.gate = AttentionGate(gate_in, gate_in, max(8, gate_in // 2)); self.se_after = nn.Identity()
        elif att == "se":
            self.gate = nn.Identity(); self.se_after = SqueezeExcite(in_ch)
        elif att == "none":
            self.gate = nn.Identity(); self.se_after = nn.Identity()
        else:
            raise ValueError("attention must be 'none'|'se'|'gate'")
    def forward(self, x_dec, x_skip):
        x_dec = self.up(x_dec)
        dy = x_skip.size(2) - x_dec.size(2)
        dx = x_skip.size(3) - x_dec.size(3)
        x_dec = F.pad(x_dec, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2])
        if isinstance(self.gate, AttentionGate): x_skip = self.gate(x_skip, x_dec)
        x = torch.cat([x_skip, x_dec], dim=1); x = self.se_after(x)
        return self.conv(x)

class OutConv(nn.Module):
    def __init__(self, ci, co):
        super().__init__(); self.conv = nn.Conv2d(ci, co, 1)
    def forward(self, x): return self.conv(x)

# ============================= encoder/decoder ================================
class Encoder(nn.Module):
    def __init__(self, n_channels, *, norm="bn", act="relu", bilinear=False):
        super().__init__()
        factor = 2 if bilinear else 1
        self.inc   = DoubleConv(n_channels, 64, norm=norm, act=act)
        self.down1 = Down(64, 128, norm=norm, act=act)
        self.down2 = Down(128, 256, norm=norm, act=act)
        self.down3 = Down(256, 512, norm=norm, act=act)
        self.down4 = Down(512, 1024 // factor, norm=norm, act=act)
    def forward(self, x):
        x1 = self.inc(x); x2 = self.down1(x1); x3 = self.down2(x2); x4 = self.down3(x3); x5 = self.down4(x4)
        return x1, x2, x3, x4, x5

# PixelShuffle upsampler
class UpPS(nn.Module):
    def __init__(self, dec_in_ch: int, skip_in_ch: int, out_ch: int, *, norm="bn", act="relu", attention="gate"):
        super().__init__()
        self.pre = nn.Conv2d(dec_in_ch, 4 * dec_in_ch, kernel_size=1, bias=False)
        self.ps  = nn.PixelShuffle(2)
        att = (attention or "none").lower()
        if att == "gate":
            self.gate = AttentionGate(F_l=skip_in_ch, F_g=dec_in_ch, F_int=max(8, dec_in_ch // 2)); self.se_after = nn.Identity()
        elif att == "se":
            self.gate = nn.Identity(); self.se_after = SqueezeExcite(skip_in_ch + dec_in_ch)
        else:
            self.gate = nn.Identity(); self.se_after = nn.Identity()
        self.conv = DoubleConv(skip_in_ch + dec_in_ch, out_ch, norm=norm, act=act)
    def forward(self, x_dec, x_skip):
        x_dec = self.ps(self.pre(x_dec))
        dy = x_skip.size(2) - x_dec.size(2); dx = x_skip.size(3) - x_dec.size(3)
        x_dec = F.pad(x_dec, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2])
        if isinstance(self.gate, AttentionGate): x_skip = self.gate(x_skip, x_dec)
        x = torch.cat([x_skip, x_dec], 1); x = self.se_after(x)
        return self.conv(x)

class DecoderFlex(nn.Module):
    def __init__(self, n_classes, *, bilinear=False, norm="bn", act="relu",
                 attention="none", deep_supervision=False, ds_levels=(2,3),
                 upsample="default", return_features=False):
        super().__init__()
        factor = 2 if bilinear else 1
        self.return_features = bool(return_features)
        self.deep_supervision = bool(deep_supervision)
        self.ds_levels = tuple(sorted(ds_levels))
        self.upsample = (upsample or "default").lower()
        if self.upsample == "pixelshuffle":
            self.up1 = UpPS(1024 // factor, 512, 512 // factor, norm=norm, act=act, attention=attention)
            self.up2 = UpPS(512 // factor,  256, 256 // factor, norm=norm, act=act, attention=attention)
            self.up3 = UpPS(256 // factor,  128, 128 // factor, norm=norm, act=act, attention=attention)
            self.up4 = UpPS(128 // factor,   64,  64,           norm=norm, act=act, attention=attention)
        else:
            self.up1 = Up(1024, 512 // factor, bilinear=bilinear, norm=norm, act=act, attention=attention)
            self.up2 = Up(512,  256 // factor, bilinear=bilinear, norm=norm, act=act, attention=attention)
            self.up3 = Up(256,  128 // factor, bilinear=bilinear, norm=norm, act=act, attention=attention)
            self.up4 = Up(128,  64,            bilinear=bilinear, norm=norm, act=act, attention=attention)
        self.outc = OutConv(64, n_classes)
        if self.deep_supervision:
            if 2 in self.ds_levels: self.aux_up2 = OutConv(256 // factor, n_classes)
            if 3 in self.ds_levels: self.aux_up3 = OutConv(128 // factor, n_classes)
    def forward(self, x1, x2, x3, x4, x5):
        x = self.up1(x5, x4)
        x = self.up2(x,  x3); x_up2 = x
        x = self.up3(x,  x2); x_up3 = x
        x = self.up4(x,  x1)
        if self.return_features:
            feats = x; aux = []
            if self.deep_supervision:
                size = x1.shape[2:]
                if hasattr(self, "aux_up2"):
                    a2 = F.interpolate(self.aux_up2(x_up2), size=size, mode="bilinear", align_corners=False); aux.append(a2)
                if hasattr(self, "aux_up3"):
                    a3 = F.interpolate(self.aux_up3(x_up3), size=size, mode="bilinear", align_corners=False); aux.append(a3)
            return (feats, aux) if aux else feats
        main = self.outc(x)
        if not self.deep_supervision: return main
        size = x1.shape[2:]; aux = []
        if hasattr(self, "aux_up2"):
            a2 = F.interpolate(self.aux_up2(x_up2), size=size, mode="bilinear", align_corners=False); aux.append(a2)
        if hasattr(self, "aux_up3"):
            a3 = F.interpolate(self.aux_up3(x_up3), size=size, mode="bilinear", align_corners=False); aux.append(a3)
        return main, aux

# ============================= centers =======================================
class CenterBase(nn.Module):
    def forward(self, x): raise NotImplementedError

class CenterConv(CenterBase):
    def __init__(self, c, *, norm="bn", act="relu"):
        super().__init__()
        self.body = DoubleConv(c, c, norm=norm, act=act)
    def forward(self, x): 
        return self.body(x), {}

class CenterVAE(CenterBase):
    def __init__(self, c, *, norm="bn", act="relu"):
        super().__init__()
        self.pre = DoubleConv(c, c, norm=norm, act=act)
        self.mu = nn.Conv2d(c, c, 1); self.logvar = nn.Conv2d(c, c, 1)
    def forward(self, x):
        h = self.pre(x); mu = self.mu(h); logv = self.logvar(h).clamp(-20,20)
        std = (0.5*logv).exp(); z = mu + std * torch.randn_like(std)
        kl = 0.5 * (mu.pow(2) + logv.exp() - 1.0 - logv); kl = kl.sum(dim=(1,2,3)).mean()
        return z, {"kl": kl}

class CenterGlobalVAE(CenterBase):
    def __init__(self, c, *, norm="bn", act="relu"):
        super().__init__()
        self.pre = DoubleConv(c, c, norm=norm, act=act); self.pool = nn.AdaptiveAvgPool2d(1)
        self.mu = nn.Conv2d(c, c, 1); self.logvar = nn.Conv2d(c, c, 1)
    def forward(self, x):
        h = self.pre(x); p = self.pool(h); mu = self.mu(p); logv = self.logvar(p).clamp(-20,20)
        std = (0.5*logv).exp(); z = mu + std * torch.randn_like(std)
        kl = 0.5 * (mu.pow(2) + logv.exp() - 1.0 - logv); kl = kl.sum(dim=(1,2,3)).mean()
        return z.expand_as(h), {"kl": kl}

def _pairwise_sq_dists(x, y):
    x2 = (x*x).sum(dim=1, keepdim=True); y2 = (y*y).sum(dim=1, keepdim=True).T; xy = x @ y.T; return x2 + y2 - 2*xy
def _rbf_kernel(x, y, sigma=1.0):
    return torch.exp(-_pairwise_sq_dists(x,y) / (2*sigma**2))
def _imq_kernel(x, y, c=1.0, beta=0.5):
    return c / (c + _pairwise_sq_dists(x,y))**beta
def _mmd(x, y, kernel="imq"):
    if kernel == "rbf":
        k_xx = _rbf_kernel(x, x).fill_diagonal_(0); k_yy = _rbf_kernel(y, y).fill_diagonal_(0); k_xy = _rbf_kernel(x, y)
    else:
        k_xx = _imq_kernel(x, x).fill_diagonal_(0); k_yy = _imq_kernel(y, y).fill_diagonal_(0); k_xy = _imq_kernel(x, y)
    n = x.size(0); m = y.size(0)
    return k_xx.sum()/(n*(n-1)) + k_yy.sum()/(m*(m-1)) - 2*k_xy.mean()

class CenterWAE_MMD(CenterBase):
    def __init__(self, c, *, norm="bn", act="relu", kernel="imq"):
        super().__init__()
        self.pre  = DoubleConv(c, c, norm=norm, act=act); self.pool = nn.AdaptiveAvgPool2d(1)
        self.mu   = nn.Conv2d(c, c, 1); self.logvar = nn.Conv2d(c, c, 1); self.kernel = kernel
    def forward(self, x):
        h = self.pre(x); p = self.pool(h); mu = self.mu(p); logv = self.logvar(p).clamp(-20,20)
        std = (0.5*logv).exp(); z = mu + std * torch.randn_like(std); z_vec = z.flatten(1); prior = torch.randn_like(z_vec)
        mmd = _mmd(z_vec, prior, kernel=self.kernel); return z.expand_as(h), {"mmd": mmd}

class CenterSWAE(CenterBase):
    def __init__(self, c, *, norm="bn", act="relu", num_projections=64):
        super().__init__()
        self.pre = DoubleConv(c, c, norm=norm, act=act); self.pool = nn.AdaptiveAvgPool2d(1)
        self.mu = nn.Conv2d(c, c, 1); self.logvar = nn.Conv2d(c, c, 1); self.num_projections = int(num_projections)
    def forward(self, x):
        h = self.pre(x); p = self.pool(h); mu = self.mu(p); logv = self.logvar(p).clamp(-20,20)
        std = (0.5*logv).exp(); z = mu + std * torch.randn_like(std); z_vec = z.flatten(1); prior = torch.randn_like(z_vec)
        B, D = z_vec.shape; theta = torch.randn(B, self.num_projections, D, device=z_vec.device); theta = theta / (theta.norm(dim=2, keepdim=True) + 1e-8)
        z_proj = (z_vec.unsqueeze(1) * theta).sum(dim=2); prior_proj = (prior.unsqueeze(1) * theta).sum(dim=2)
        z_sorted, _ = torch.sort(z_proj, dim=0); p_sorted, _ = torch.sort(prior_proj, dim=0); sw = (z_sorted - p_sorted).abs().mean()
        return z.expand_as(h), {"swd": sw}

class CenterCategorical(CenterBase):
    def __init__(self, c, *, n_cat=32, tau=1.0, norm="bn", act="relu"):
        super().__init__()
        self.pre = DoubleConv(c, c, norm=norm, act=act); self.pool = nn.AdaptiveAvgPool2d(1)
        self.logits = nn.Conv2d(c, n_cat, 1); self.proj = nn.Conv2d(n_cat, c, 1)
        self.tau = float(tau); self.n_cat = int(n_cat)
    def _gumbel_softmax(self, logit):
        g = -torch.log(-torch.log(torch.rand_like(logit) + 1e-9) + 1e-9)
        return F.softmax((logit + g) / self.tau, dim=1)
    def forward(self, x):
        h = self.pre(x); l = self.logits(self.pool(h)); y = self._gumbel_softmax(l)
        z = self.proj(y).expand_as(h); q = F.softmax(l, dim=1); kl_cat = (q * (torch.log(q + 1e-9) - math.log(1.0/self.n_cat))).sum(dim=1).mean()
        return z, {"kl_cat": kl_cat}

class CenterJoint(CenterBase):
    def __init__(self, c, *, n_cat=16, tau=1.0, norm="bn", act="relu"):
        super().__init__(); self.cont = CenterGlobalVAE(c, norm=norm, act=act); self.cat = CenterCategorical(c, n_cat=n_cat, tau=tau, norm=norm, act=act); self.proj = nn.Conv2d(c*2, c, 1)
    def forward(self, x):
        zc, lc = self.cont(x); zy, ly = self.cat(x); z = self.proj(torch.cat([zc, zy], 1)); losses = {}; losses.update(lc); losses.update(ly); return z, losses

class CenterVQ(CenterBase):
    def __init__(self, c, *, num_codes=256, commitment=0.25, norm="bn", act="relu"):
        super().__init__(); self.pre = DoubleConv(c, c, norm=norm, act=act); self.codebook = nn.Parameter(torch.randn(num_codes, c)); nn.init.normal_(self.codebook, std=0.02); self.beta = float(commitment)
    def forward(self, x):
        h = self.pre(x); B,C,H,W = h.shape; flat = h.permute(0,2,3,1).reshape(-1, C); cb = self.codebook; x2 = (flat*flat).sum(dim=1, keepdim=True); e2 = (cb*cb).sum(dim=1).unsqueeze(0); xe = flat @ cb.t(); idx = torch.argmax(- (x2 + e2 - 2*xe), dim=1); z_q = cb[idx].view(B, H, W, C).permute(0,3,1,2).contiguous()
        codebook_loss = F.mse_loss(z_q.detach(), h); commit_loss = F.mse_loss(z_q, h.detach()); loss = codebook_loss + self.beta * commit_loss; z = h + (z_q - h).detach(); return z, {"vq": loss}

# ASPP center (with optional deformable conv fallback)
def _maybe_deform_conv(ci: int, co: int, kernel_size=3, padding=1, bias=False):
    try:
        from torchvision.ops import DeformConv2d
        class DeformPack(nn.Module):
            def __init__(self): super().__init__(); self.offset = nn.Conv2d(ci, 2 * kernel_size * kernel_size, kernel_size=kernel_size, padding=padding); self.conv = DeformConv2d(ci, co, kernel_size=kernel_size, padding=padding, bias=bias)
            def forward(self, x): off = self.offset(x); return self.conv(x, off)
        return DeformPack()
    except Exception:
        return nn.Conv2d(ci, co, kernel_size=kernel_size, padding=padding, bias=bias)

class ASPP(nn.Module):
    def __init__(self, c: int, rates=(1,2,4,6), norm="gn", act="silu"):
        super().__init__()
        def branch(d): return nn.Sequential(nn.Conv2d(c, c//2, 3, padding=d, dilation=d, bias=False), _make_norm(norm, c//2), _make_act(act))
        self.branches = nn.ModuleList([branch(r) for r in rates])
        self.proj = nn.Sequential(nn.Conv2d(len(rates)*(c//2), c, 1, bias=False), _make_norm(norm, c), _make_act(act))
    def forward(self, x): return self.proj(torch.cat([b(x) for b in self.branches], 1))

class CenterConvASPP(CenterBase):
    def __init__(self, c, *, norm="gn", act="silu", aspp_rates=(1,2,4,6), deformable=False):
        super().__init__()
        self.pre = DoubleConv(c, c, norm=norm, act=act)
        self.aspp = ASPP(c, rates=aspp_rates, norm=norm, act=act)
        self.deform = _maybe_deform_conv(c, c) if deformable else nn.Identity()
    def forward(self, x): 
        h = self.pre(x)
        h = self.aspp(h)
        h = self.deform(h)
        return h, {}

# ============================= factory =======================================
def make_center(kind: str, c: int, **kwargs) -> CenterBase:  # noqa: C901
    kind = (kind or "conv").lower()
    if kind == "conv":       return CenterConv(c, **kwargs)
    if kind == "vae":        return CenterVAE(c, **kwargs)
    if kind == "gvae":       return CenterGlobalVAE(c, **kwargs)
    if kind == "wae_mmd":    return CenterWAE_MMD(c, **kwargs)
    if kind == "swae":       return CenterSWAE(c, **kwargs)
    if kind == "categorical":return CenterCategorical(c, **kwargs)
    if kind == "joint":      return CenterJoint(c, **kwargs)
    if kind == "vq":         return CenterVQ(c, **kwargs)
    if kind == "conv_aspp":  return CenterConvASPP(c, **kwargs)
    raise ValueError(f"Unknown center kind '{kind}'")

# ============================= probabilistic head & physics ===================
class CensoredLogNormalHead(nn.Module):
    def __init__(self, c_in: int, min_sigma: float = 1e-3):
        super().__init__(); self.proj = nn.Conv2d(c_in, 3, 1); self.min_sigma = float(min_sigma)
    def forward(self, x):
        mu, log_s, logit_p0 = torch.chunk(self.proj(x), 3, dim=1)
        sigma = F.softplus(log_s) + self.min_sigma; p0 = torch.sigmoid(logit_p0)
        return mu, sigma, p0

def sample_crps_censored_lognormal(mu: torch.Tensor, sigma: torch.Tensor, p0: torch.Tensor,
                                   y: torch.Tensor, *, nsamples: int = 32) -> torch.Tensor:
    B, C, H, W = mu.shape; device, dtype = mu.device, mu.dtype
    u = torch.rand(B, 1, H, W, nsamples, device=device, dtype=dtype); is_zero = (u < p0.unsqueeze(-1)).float()
    eps = torch.randn(B, 1, H, W, nsamples, device=device, dtype=dtype); x_pos = torch.exp(mu.unsqueeze(-1) + sigma.unsqueeze(-1) * eps)
    X = (1.0 - is_zero) * x_pos; y_exp = y.unsqueeze(-1)
    term1 = (X - y_exp).abs().mean(dim=-1); Xp = X.unsqueeze(-1); Xq = X.unsqueeze(-2); term2 = 0.5 * (Xp - Xq).abs().mean(dim=(-1, -2))
    return (term1 - term2).mean()

def enforce_block_sum(hr: torch.Tensor, coarse: torch.Tensor, block: tuple[int,int]) -> torch.Tensor:
    ky, kx = block; pooled = F.avg_pool2d(hr, kernel_size=(ky, kx), stride=(ky, kx)) * (ky * kx)
    scale = (coarse + 1e-6) / (pooled + 1e-6); scale_up = F.interpolate(scale, size=hr.shape[-2:], mode="nearest"); return hr * scale_up

def conservation_soft_penalty(hr: torch.Tensor, coarse: torch.Tensor, block: tuple[int,int]) -> torch.Tensor:
    ky, kx = block; pooled = F.avg_pool2d(hr, kernel_size=(ky, kx), stride=(ky, kx)) * (ky * kx); return F.mse_loss(pooled, coarse)

def sobel_gradient_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    kx = torch.tensor([[1,0,-1],[2,0,-2],[1,0,-1]], device=pred.device, dtype=pred.dtype).view(1,1,3,3); ky = kx.transpose(2,3)
    def grad(t): gx = F.conv2d(t, kx, padding=1); gy = F.conv2d(t, ky, padding=1); return gx.abs() + gy.abs()
    return F.l1_loss(grad(pred), grad(target))

# ============================= training helpers ===============================
def normalize_decoder_output(decoder_out):
    if isinstance(decoder_out, tuple):
        main = decoder_out[0]; aux  = list(decoder_out[1]) if len(decoder_out) > 1 else []; return main, aux
    return decoder_out, []

def split_outputs(outputs):
    losses = {}; decoder_out = outputs
    if isinstance(outputs, tuple) and outputs and isinstance(outputs[-1], dict):
        losses = outputs[-1]; decoder_out = outputs[0]
    return decoder_out, losses

def kl_anneal_linear(step: int, *, start: float = 0.0, stop: float = 1.0, warmup: int = 1000) -> float:
    if warmup <= 0: return float(stop)
    t = max(0, min(step, warmup)); return float(start + (stop - start) * (t / warmup))

def loss_aggregator(outputs, target, criterion,
                    *, aux_weights=(0.4, 0.2),
                    extra_weights=None,
                    anneal_factors=None):
    DEFAULT_EXTRA_WEIGHTS = {'kl': 5e-5, 'mmd': 1e-2, 'swd': 1e-2, 'kl_cat': 1e-4, 'vq': 1e-2}
    decoder_out, extra = split_outputs(outputs); main, aux_list = normalize_decoder_output(decoder_out)
    L_main = criterion(main, target)
    aux_losses = []; 
    for i, aux in enumerate(aux_list):
        if i < len(aux_weights):
            w = float(aux_weights[i]); Li = criterion(aux, target); aux_losses.append(w * Li)
        else: break
    L_aux_total = sum(aux_losses) if aux_losses else main.detach() * 0.0
    weights = dict(DEFAULT_EXTRA_WEIGHTS); 
    if extra_weights: weights.update({k: float(v) for k, v in extra_weights.items()})
    if anneal_factors:
        for k, f in anneal_factors.items(): weights[k] = weights.get(k, 0.0) * float(f)
    extra_terms = {}; L_extra_total = main.detach() * 0.0
    if isinstance(extra, dict) and extra:
        for k, v in extra.items():
            w = weights.get(k, 0.0); 
            if w != 0.0 and v is not None: L_extra_total = L_extra_total + w * v
            extra_terms[k] = v
    total = L_main + L_aux_total + L_extra_total
    breakdown = {
        'main': L_main.detach(),
        'aux': [ (li / float(aux_weights[i])).detach() if aux_weights and i < len(aux_weights) and aux_weights[i] != 0 else li.detach()
                 for i, li in enumerate(aux_losses) ],
        'extra': {k: (extra_terms[k].detach() if extra_terms[k] is not None else None) for k in extra_terms}
    }
    return total, breakdown

# ============================= full UNet ======================================
class UNet(nn.Module):  # noqa: C901
    def __init__(self, n_channels, n_classes, *, bilinear=False,
                 norm="bn", act="relu",
                 attention="none",
                 deep_supervision=False, ds_levels=(2,3),
                 center={"type":"conv","args":{}},
                 upsample: str = "default",
                 head: dict | None = None,
                 return_features: bool = False):
        super().__init__()
        self.n_channels = n_channels; self.n_classes = n_classes; self.bilinear = bilinear
        factor = 2 if bilinear else 1; bottleneck_c = 1024 // factor
        self.encoder = Encoder(n_channels, norm=norm, act=act, bilinear=bilinear)
        ctype = center.get("type", "conv"); cargs = dict(center.get("args", {}))
        self.center = make_center(ctype, bottleneck_c, **cargs)
        self.decoder = DecoderFlex(n_classes, bilinear=bilinear, norm=norm, act=act,
                                   attention=attention, deep_supervision=deep_supervision, ds_levels=ds_levels,
                                   upsample=upsample, return_features=(head is not None) or return_features)
        self.prob_head = None
        if head:
            htype = (head.get('type') or '').lower(); hargs = dict(head.get('args', {}))
            if htype == 'censored_lognormal': self.prob_head = CensoredLogNormalHead(64, **hargs)
            else: raise ValueError("Unsupported head type: " + str(htype))
        for m in self.modules():
            if isinstance(m, nn.Conv2d): nn.init.kaiming_normal_(m.weight, nonlinearity="relu")

    def forward(self, x):
        x1, x2, x3, x4, x5 = self.encoder(x)
        z, losses = self.center(x5)
        out = self.decoder(x1, x2, x3, x4, z)
        if self.prob_head is not None:
            aux = []
            feats = out
            if isinstance(out, tuple): feats, aux = out
            mu, sigma, p0 = self.prob_head(feats)
            pred = (mu, sigma, p0)
            if not losses: return (pred, aux) if aux else pred
            return ((pred, aux), losses) if aux else (pred, losses)
        if not losses: return out
        return out, losses

    def use_checkpointing(self, segments=2):
        self.encoder.inc.double_conv    = checkpoint_sequential(self.encoder.inc.double_conv, segments)
        self.encoder.down1.maxpool_conv = checkpoint_sequential(self.encoder.down1.maxpool_conv, segments)
        self.encoder.down2.maxpool_conv = checkpoint_sequential(self.encoder.down2.maxpool_conv, segments)
        self.encoder.down3.maxpool_conv = checkpoint_sequential(self.encoder.down3.maxpool_conv, segments)
        self.encoder.down4.maxpool_conv = checkpoint_sequential(self.encoder.down4.maxpool_conv, segments)
        if isinstance(self.center, CenterConv):
            self.center.body.double_conv = checkpoint_sequential(self.center.double.double_conv, segments)
        elif isinstance(self.center, CenterConvASPP):
            self.center.pre.double_conv = checkpoint_sequential(self.center.pre.double_conv, segments)
        elif isinstance(self.center, (CenterVAE, CenterGlobalVAE, CenterWAE_MMD, CenterSWAE)):
            self.center.pre.double_conv = checkpoint_sequential(self.center.pre.double_conv, segments)
        elif isinstance(self.center, CenterJoint):
            self.center.cont.pre.double_conv = checkpoint_sequential(self.center.cont.pre.double_conv, segments)
        self.decoder.up1.conv.double_conv = checkpoint_sequential(self.decoder.up1.conv.double_conv, segments)
        self.decoder.up2.conv.double_conv = checkpoint_sequential(self.decoder.up2.conv.double_conv, segments)
        self.decoder.up3.conv.double_conv = checkpoint_sequential(self.decoder.up3.conv.double_conv, segments)
        self.decoder.up4.conv.double_conv = checkpoint_sequential(self.decoder.up4.conv.double_conv, segments)

__all__ = [
    "UNet",
    "Encoder", "DecoderFlex",
    "CenterBase",
    "CenterConv", "CenterVAE", "CenterGlobalVAE",
    "CenterWAE_MMD", "CenterSWAE", "CenterCategorical",
    "CenterJoint", "CenterVQ", "CenterConvASPP",
    "AttentionGate", "SqueezeExcite",
    "ASPP", "UpPS",
    "make_center",
    "CensoredLogNormalHead", "sample_crps_censored_lognormal",
    "enforce_block_sum", "conservation_soft_penalty", "sobel_gradient_loss",
    "normalize_decoder_output", "split_outputs", "kl_anneal_linear", "loss_aggregator",
]

