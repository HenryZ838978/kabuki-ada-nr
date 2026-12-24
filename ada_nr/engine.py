"""HT network and a stateful, single-shot CUDA session. No NGX calls."""
import contextlib
import hashlib
import os
from pathlib import Path
import tempfile

os.environ.setdefault("DLSSNR_TRITON", "0")
os.environ.setdefault("DLSSNR_COMPILE", "0")
import numpy as np
import torch
import torch.nn.functional as F
from dlssnr.extract import extract
from dlssnr.io import Controls
from dlssnr.layers.pre_post import PreBlock, PostBlock, _centred_colour, swin_core
from dlssnr.model import NRNet, _registry
from dlssnr.weights import Weights
from .temporal import History, truncate_half

DLL_SHA = "2bc19bc09a7b89dd44f73e2ac0108fcc586e2154bdd0830f242f4f040e28789f"


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(path):
    path = Path(path)
    if path.suffix.lower() == ".safetensors":
        weights = Weights.load(str(path))
    else:
        if path.suffix.lower() != ".dll" or sha(path) != DLL_SHA:
            raise ValueError("expected the exact, unmodified 310.9.16.0 library")
        with tempfile.TemporaryDirectory() as scratch:
            with open(os.devnull, "w") as log, contextlib.redirect_stderr(log):
                weights = extract(str(path), str(Path(scratch)/"ht.safetensors"), variant="ht")
    if weights.metadata.get("dll_sha256") != DLL_SHA or weights.metadata.get("network") != "ht":
        raise ValueError("unexpected model provenance")
    return weights


class Input(PreBlock):
    prior = None

    def features(self, image):
        planes = super().features(image)
        if self.prior is not None:
            planes[:, 7:10] = _centred_colour(self.prior)
        return planes


class Output(PostBlock):
    def __init__(self, spec, weights):
        super().__init__(spec, weights)
        self.project = weights.f16(spec.block, spec.layer, "out_project", 16, 32)[:4].contiguous()
        self.scale = float(weights.f16(spec.block, spec.layer, "blend_scale", 1).item())
        if not 0 < self.scale <= 1 or not self.project[3].any():
            raise ValueError("temporal head unavailable")

    def forward(self, x, skip, frame):
        wide = swin_core(self.params, self.blend(x,skip), self.spec.shift_x, self.spec.shift_y)
        return torch.einsum("rc,bchw->brhw", self.project, wide)


class Renderer:
    def __init__(self, weights, width, height):
        if torch.version.cuda is None or not torch.cuda.is_available():
            raise RuntimeError("NVIDIA CUDA required; no CPU fallback")
        if torch.cuda.get_device_capability() < (8,9):
            raise RuntimeError("target is Ada sm_89 or newer")
        if width < 192 or height < 192 or width*height > 4096*2160:
            raise ValueError("unsupported frame size")
        plan = dict(_registry(), PreBlock=Input, PostBlock=Output)
        self.net = NRNet(weights,width,height,builders=plan).eval().to("cuda")
        if len(self.net.layers) != 152 or self.net.skip:
            raise ValueError("full HT network required")
        self.width, self.height = width, height
        self.reset()

    def reset(self):
        self.history = None
        self.net.layers[0].prior = None

    def pad(self, image):
        return F.pad(image,(0,self.net.padding.width-self.width,0,self.net.padding.height-self.height),
                     mode="reflect")

    @torch.inference_mode()
    def render(self, rgb, controls: Controls, motion=None, confidence=None):
        h, w = self.height, self.width
        if rgb.shape != (h,w,3) or rgb.dtype not in (np.uint8,np.uint16):
            raise ValueError("expected RGB8 or RGB16")
        if not 0 <= controls.intensity <= 1:
            raise ValueError("only intensity 0..1 calibrated")
        if (self.history is None) != (motion is None):
            raise ValueError("first frame must have no motion; later frames require motion or reset")
        scene = torch.from_numpy(rgb.astype("f") / np.iinfo(rgb.dtype).max).to("cuda").permute(2,0,1)[None]
        if motion is not None:
            if motion.shape != (h,w,2) or not np.isfinite(motion).all():
                raise ValueError("invalid motion")
            if confidence is not None:
                if (confidence.shape != (h,w) or not np.isfinite(confidence).all() or
                        confidence.min() < 0 or confidence.max() > 1):
                    raise ValueError("invalid confidence")
                confidence = torch.as_tensor(confidence, device="cuda", dtype=torch.float32)
            prior, warped, trust = self.history.warp(scene, torch.as_tensor(
                motion, device="cuda", dtype=torch.float32), confidence)
            self.net.layers[0].prior = self.pad(prior)
        else:
            self.net.layers[0].prior = None
        head = self.net.run(self.pad(scene).contiguous(), controls)[151][:,:,:h,:w]
        nr = (scene + head[:,:3]*.25).clamp(0,1)
        mean_weight = 0.
        if motion is not None:
            gate = (head[:,3:].sigmoid()*self.net.layers[-1].scale).clamp(0,1)*trust
            nr = torch.lerp(nr, warped, gate)
            mean_weight = gate.mean().item()
        result = scene + controls.intensity*(nr-scene)
        if not torch.isfinite(head).all() or not torch.isfinite(result).all():
            raise ValueError("nonfinite network output")
        self.history = History(truncate_half(nr), scene)
        return result[0].permute(1,2,0).cpu().numpy(), mean_weight
