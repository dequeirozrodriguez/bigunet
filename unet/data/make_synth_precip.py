import math, random
from pathlib import Path
import torch
import torch.nn.functional as F

def gaussian_kernel2d(ks, sigma, device=None, dtype=None):
    ax = torch.arange(ks, device=device, dtype=dtype) - (ks-1)/2
    xx, yy = torch.meshgrid(ax, ax, indexing="xy")
    k = torch.exp(-(xx**2 + yy**2) / (2*sigma*sigma))
    return k / k.sum()

def gauss_blur(x, sigma, ks=None):
    ks = ks or max(3, int(6*sigma) | 1)
    k = gaussian_kernel2d(ks, sigma, x.device, x.dtype).view(1,1,ks,ks)
    return F.conv2d(x, k.repeat(x.size(1),1,1,1), padding=ks//2, groups=x.size(1))

def oriented_ridge(h,w,angle_deg,width,device="cpu",dtype=torch.float32):
    yy, xx = torch.meshgrid(torch.linspace(-1,1,h,device=device,dtype=dtype),
                            torch.linspace(-1,1,w,device=device,dtype=dtype), indexing="ij")
    ang = math.radians(angle_deg)
    xr =  xx*math.cos(ang) + yy*math.sin(ang)
    yr = -xx*math.sin(ang) + yy*math.cos(ang)
    ridge = torch.exp(- (xr / (width/(w/2)))**2) * (0.6 + 0.4*torch.cos(yr*math.pi))
    return ridge.unsqueeze(0).unsqueeze(0)

def random_cells(h,w,k=25, device="cpu", dtype=torch.float32):
    yy, xx = torch.meshgrid(torch.linspace(0,1,h,device=device,dtype=dtype),
                            torch.linspace(0,1,w,device=device,dtype=dtype), indexing="ij")
    acc = torch.zeros(1,1,h,w,device=device,dtype=dtype)
    for _ in range(k):
        cx, cy = random.random(), random.random()
        s  = random.uniform(1.5,6.0)/(w/64)
        amp = random.uniform(0.5,1.5)
        g = torch.exp(-((xx-cx)**2 + (yy-cy)**2)/(2*s*s))
        acc += amp*g.unsqueeze(0).unsqueeze(0)
    return acc

def make_orography(h,w):
    o = 0.6*gauss_blur(torch.randn(1,1,h,w),6.0)+0.3*gauss_blur(torch.randn(1,1,h,w),12.0)+0.1*gauss_blur(torch.randn(1,1,h,w),24.0)
    o = (o-o.min())/(o.max()-o.min()+1e-8)
    return o

def make_coast_distance(h,w):
    y = torch.linspace(0,1,h).view(h,1).repeat(1,w)
    x = torch.linspace(0,1,w).view(1,w).repeat(h,1)
    x0, A, f = random.uniform(0.25,0.75), random.uniform(0.05,0.12), random.choice([1.0,1.5,2.0])
    coast_x = x0 + A*torch.sin(2*math.pi*f*y)
    dist = (x - coast_x).abs()
    dist = dist/(dist.max()+1e-8)
    return dist.unsqueeze(0).unsqueeze(0)

def conservative_tile(coarse, block):
    ky,kx = block
    return coarse.repeat_interleave(ky,2).repeat_interleave(kx,3)/(ky*kx)

def block_sum(hr, block):
    ky,kx = block
    return F.avg_pool2d(hr, (ky,kx), stride=(ky,kx))*(ky*kx)

def to_sincos(lat, lon):
    lat_s, lat_c = torch.sin(math.pi*lat), torch.cos(math.pi*lat)
    lon_s, lon_c = torch.sin(math.pi*lon), torch.cos(math.pi*lon)
    return lat_s, lat_c, lon_s, lon_c

def generate_split(outdir, nsamples, H=128, W=128, block=(4,4)):
    outdir.mkdir(parents=True, exist_ok=True)
    for i in range(nsamples):
        orog   = make_orography(H,W)
        coastd = make_coast_distance(H,W)
        ridge  = oriented_ridge(H,W, angle_deg=random.uniform(-60,60), width=random.uniform(4,10))
        cells  = random_cells(H,W, k=random.randint(15,30))
        base   = (0.5*gauss_blur(torch.randn(1,1,H,W),8.0) + 0.6*ridge + 0.9*cells
                  + 0.7*(1.0-coastd) + 0.8*orog)
        base   = (base-base.min())/(base.max()-base.min()+1e-8)

        p      = torch.sigmoid(2.0*(base-0.6)+0.5*gauss_blur(torch.randn_like(base),10.0))
        mu     = torch.log(0.1 + 10.0*base)
        sigma  = 0.4 + 0.3*torch.sigmoid(3.0*(0.5-base))
        is_rain= (torch.rand_like(base) < p).float()
        y_pos  = torch.exp(mu + sigma*torch.randn_like(base))
        y      = is_rain * y_pos                                  # [1,1,H,W]

        coarse = block_sum(y, block)                               # [1,1,Hc,Wc]
        bias   = (1.0 + 0.15*torch.randn_like(coarse)).clamp_min(0.1)
        coarse_fcst = (coarse*bias + torch.randn_like(coarse)*0.1*coarse.mean())
        baseline = conservative_tile(coarse_fcst, block)           # [1,1,H,W]

        means, spreads = [], []
        for lag in range(3):
            noise = gauss_blur(torch.randn_like(coarse_fcst), 2.0+1.5*lag)
            mean_l = (coarse_fcst*(1+0.05*noise)).clamp_min(0.0)
            spr_l  = (0.2+0.2*torch.rand_like(coarse_fcst))*(1+0.5*noise.abs())
            means.append(conservative_tile(mean_l, block))
            spreads.append(conservative_tile(spr_l, block))

        lat = torch.linspace(-0.5,0.5,H).view(H,1).repeat(1,W)
        lon = torch.linspace(-0.5,0.5,W).view(1,W).repeat(H,1)
        lat_s, _, _, lon_c = to_sincos(lat, lon)
        lat_s, lon_c = lat_s[None,None], lon_c[None,None]

        m = random.randint(1,12)
        t_s = torch.tensor(math.sin(2*math.pi*m/12.0)).view(1,1,1,1).repeat(1,1,H,W)
        t_c = torch.tensor(math.cos(2*math.pi*m/12.0)).view(1,1,1,1).repeat(1,1,H,W)

        x = torch.cat([*means, *spreads, orog, coastd, lat_s, lon_c, t_s, t_c], dim=1)

        torch.save({
            "x": x[0],                  # [12,H,W]
            "baseline": baseline[0],    # [1,H,W]
            "coarse": coarse[0],        # [1,Hc,Wc]
            "y": y[0],                  # [1,H,W]
        }, outdir / f"sample_{i:04d}.pt")

if __name__ == "__main__":
    random.seed(0); torch.manual_seed(0)
    root = Path("./data")
    generate_split(root/"train", nsamples=64, H=128, W=128, block=(4,4))
    generate_split(root/"val",   nsamples=16, H=128, W=128, block=(4,4))
    print("done -> ./data/{train,val}/*.pt")

