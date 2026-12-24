"""Native-resolution, display-referred RGB. Motion is current -> previous, in pixels."""
from dataclasses import dataclass
import torch
import torch.nn.functional as F


def _axis(p):
    base = p.floor()
    t = p - base
    a = -0.5 * t * (1-t).square()
    d = -0.5 * t.square() * (1-t)
    c = t * (0.5 + t*(2 - 1.5*t))
    mid = 1 - a - d
    return base-1, base+c/mid, base+2, a, mid, d


def sample(history, xy):
    """Five taps: merge the two middle Catmull-Rom weights per axis."""
    h, w = history.shape[-2:]
    x0, x1, x2, ax, bx, cx = _axis(xy[..., 0])
    y0, y1, y2, ay, by, cy = _axis(xy[..., 1])

    def at(x, y):
        grid = torch.stack(((x+.5)*(2/w)-1, (y+.5)*(2/h)-1), -1)
        return F.grid_sample(history, grid[None], padding_mode="border", align_corners=False)

    val = (at(x1,y1)*bx*by + (at(x0,y1)*ax + at(x2,y1)*cx)*by
           + (at(x1,y0)*ay + at(x1,y2)*cy)*bx)
    return (val / (bx + by - bx*by)).clamp(0,1)


def truncate_half(x):
    """Round nonnegative [0,1] values down, without rounding up on ties."""
    rounded = x.half()
    return torch.where(rounded.float() > x, torch.nextafter(rounded, torch.zeros_like(rounded)),
                       rounded).float()


@dataclass
class History:
    image: torch.Tensor
    scene: torch.Tensor

    def warp(self, scene, motion, confidence=None):
        h, w = scene.shape[-2:]
        if motion.shape != (h,w,2) or self.scene.shape != scene.shape:
            raise ValueError("invalid history or motion dimensions")
        y, x = torch.meshgrid(torch.arange(h, device=scene.device),
                              torch.arange(w, device=scene.device), indexing="ij")
        xy = torch.stack((x,y), -1).float() + motion
        u, v = xy.unbind(-1)
        visible = (u>=0) & (u<=w-1) & (v>=0) & (v<=h-1)
        old = sample(torch.cat([self.image, self.scene], 1), xy)
        prior, expected = old.chunk(2,1)
        # Reject incompatible surfaces and rapidly moving speculars before the learned gate.
        err = (scene-expected).abs().amax(1,keepdim=True)
        trust = ((.16 - err)/.13).clamp(0,1)*visible
        if confidence is not None:
            trust = trust*confidence
        return torch.lerp(scene, prior, trust), prior, trust
