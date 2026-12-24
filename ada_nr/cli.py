"""Render lossless PNG sequences; encode only after validating the output."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time
from importlib.metadata import version

import cv2
import numpy as np
import torch
from .engine import Controls, Renderer, load, sha, DLL_SHA

PROFILES = {
    "neutral": (.15,.08,.12,1),
    "balanced": (.30,.18,.22,1),
    "strong": (.50,.25,.35,1),
    "natural": (.8,.6,.85,0),
    "full": (1.,1.,1.,0),
}


def settings(name):
    strength, tone, detail, style = PROFILES[name]
    return Controls(intensity=strength, style=style, local_tone=tone, local_structure=detail,
                    skin_structure=0., auto_mask=False)


def png(path):
    a = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if a is None or a.ndim != 3 or a.shape[2] != 3 or a.dtype not in (np.uint8, np.uint16):
        raise ValueError(f"expected a 3-channel PNG: {path}")
    return a[:,:,::-1].copy()


def flow(now, prev):
    def gray(a):
        y = cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
        return y if y.dtype == np.uint8 else (y>>8).astype(np.uint8)
    return cv2.calcOpticalFlowFarneback(gray(now),gray(prev),None,.5,4,17,3,5,1.2,0)


def digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def record(engine, source, destination, files, profile, mode, vectors):
    engine.reset()
    cfg = settings(profile)
    destination.mkdir(parents=True, exist_ok=False)
    report = dict(backend="dlssnr-pytorch+kabuki-ht", ngx=False, sr=False,
                  version=version("kabuki-ada-nr"), upstream=version("dlssnr-pytorch"),
                  network="ht", layers=len(engine.net.layers), dll_sha256=DLL_SHA,
                  blend_scale=engine.net.layers[-1].scale, torch=str(torch.__version__),
                  cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                  sm=list(torch.cuda.get_device_capability()), shot=source.name, mode=mode,
                  profile=profile, controls=asdict(cfg), width=engine.width, height=engine.height,
                  frames=[], status="partial")
    previous = None
    last_delta = None
    seen = set()
    try:
        for i, file in enumerate(files):
            rgb = png(file)
            motion = confidence = None
            if previous is not None:
                if rgb.shape != previous.shape or rgb.dtype != previous.dtype:
                    raise ValueError("size or bit depth changed")
                if vectors:
                    with np.load(vectors/(file.stem+".npz"), allow_pickle=False) as vec:
                        motion = vec["motion"]
                        if "confidence" in vec:
                            confidence = vec["confidence"]
                else:
                    motion = flow(rgb,previous)
            if mode == "single":
                engine.reset()
            then = time.perf_counter()
            enhanced, weight = engine.render(rgb,cfg,motion if mode=="temporal" else None,confidence)
            elapsed = 1000*(time.perf_counter()-then)
            original = rgb.astype("f")/np.iinfo(rgb.dtype).max
            delta = enhanced-original
            mae = float(np.abs(delta).mean())
            if mae < 1e-5 or np.abs(enhanced-original[:,:,::-1]).mean() < 1e-5 or enhanced.std()<1e-4:
                raise ValueError(f"unusable or pass-through output {file.name}")
            dst = destination/file.name
            if not cv2.imwrite(str(dst), np.rint(enhanced[:,:,::-1]*65535).astype("uint16"),
                               [cv2.IMWRITE_PNG_COMPRESSION,1]):
                raise OSError(dst)
            rec = dict(index=i, file=file.name, input_bits=8*rgb.itemsize, input_sha256=sha(file),
                       png_sha256=sha(dst), fp32_sha256=digest(enhanced), history_weight=weight,
                       reset=(i==0 or mode=="single"), delta_mae=mae, render_ms=round(elapsed,3))
            if rec["png_sha256"] in seen:
                raise ValueError("duplicate output on motion test")
            seen.add(rec["png_sha256"])
            if motion is not None:
                y,x = np.indices(motion.shape[:2],dtype="f")
                prev_delta = cv2.remap(last_delta,x+motion[...,0],y+motion[...,1],
                                       cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
                rec["edit_warp_mae_8bit"] = float(np.abs(prev_delta-delta).mean()*255)
                rec["motion_sha256"] = digest(motion)
                if confidence is not None:
                    rec["confidence_sha256"] = digest(confidence)
            report["frames"].append(rec)
            previous, last_delta = rgb, delta
            if (i+1)%12 == 0:
                print(source.name,profile,mode,i+1,"/",len(files),flush=True)
        report.update(status="complete", peak_mib=round(torch.cuda.max_memory_allocated()/2**20,1),
                      median_render_ms=float(np.median([r["render_ms"] for r in report["frames"][1:] or report["frames"]])))
    finally:
        (destination/"run.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(source.name,profile,mode,report["median_render_ms"],"ms",report["peak_mib"],"MiB", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path,help="User-provided HT safetensors or the pinned library")
    p.add_argument("source",type=Path,help="RGB8/RGB16 PNG directory")
    p.add_argument("out",type=Path)
    p.add_argument("--profile",nargs="+",choices=list(PROFILES),default=["natural"])
    p.add_argument("--mode",nargs="+",choices=["temporal","single"],default=["temporal"])
    p.add_argument("--shots",nargs="+",help="Separate folders under source; reset history per shot")
    p.add_argument("--vectors",type=Path,help="Corresponding NPZs with motion and optional confidence")
    p.add_argument("--start",type=int,default=0)
    p.add_argument("--count",type=int)
    a = p.parse_args()
    if a.start<0 or (a.count is not None and a.count<1):
        p.error("invalid start/count")
    if a.shots and any(not s or Path(s).name!=s or s==".." for s in a.shots):
        p.error("expect simple shot names")
    cv2.setNumThreads(2)
    torch.set_num_threads(3)
    net = None
    for shot in a.shots or [""]:
        root = a.source/shot
        files = sorted(root.glob("*.png"))[a.start:][:a.count]
        if not files or a.count and len(files)!=a.count:
            p.error(f"incomplete source: {root}")
        h,w = png(files[0]).shape[:2]
        if net is None:
            net = Renderer(load(a.model),w,h)
        for profile in a.profile:
            for mode in a.mode:
                record(net,root,a.out/shot/profile/mode,files,profile,mode,
                       a.vectors/shot if a.vectors else None)
