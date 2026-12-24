"""Exercise the installed wheel and compare with the pinned upstream implementation."""
import argparse
import json
from pathlib import Path
import subprocess
from dataclasses import replace
import cv2
import numpy as np
import torch
from ada_nr.engine import DLL_SHA, Renderer, load
from ada_nr.cli import digest, settings
from dlssnr.model import NRNet


def test(model):
    cv2.setNumThreads(2)
    torch.set_num_threads(3)
    weights = load(model)
    cfg = settings("natural")
    h,w = 320,448
    y,x = np.indices((h,w))
    src = np.stack([30+x*164//w,26+y*188//h,64+80*((x//20+y//20)%2)],-1).astype("uint8")
    cv2.circle(src,(145,155),94,(167,102,52),-1)
    cv2.circle(src,(145,155),94,(218,183,110),4)
    engine = Renderer(weights,w,h)
    baseline = NRNet(weights,w,h).eval().to("cuda")
    ref = baseline(src,cfg)
    del baseline
    identity,_ = engine.render(src,replace(cfg,intensity=0.))
    np.testing.assert_array_equal(np.rint(identity*255).astype("uint8"),src)
    engine.reset()
    rows = []
    flow = np.zeros((h,w,2),dtype="f")
    flow[:,:,0] = -1.
    for i in range(12):
        frame = np.roll(src,i,axis=1)
        out,weight = engine.render(frame,cfg,flow if i else None)
        if not i:
            first = out.copy()
            delta = np.abs((out*255+.5).astype("int16")-ref.astype("int16"))
            if delta.mean()>.5 or weight!=0:
                raise ValueError("first frame reference diverged")
        elif weight<=0:
            raise ValueError("no temporal activity")
        mae = float(np.mean(np.abs(out-frame.astype("f")/255)))
        if not 1e-4 < mae < .25:
            raise ValueError("implausible output")
        rows.append(dict(i=i,input_sha256=digest(frame),result_sha256=digest(out),
                         history_weight=weight,edit_mae=mae))
    if len({r["result_sha256"] for r in rows})!=12:
        raise ValueError("duplicate output")
    engine.reset()
    independent,_ = engine.render(frame,cfg)
    ablation = float(np.mean(np.abs(out-independent)))
    if ablation<1e-5:
        raise ValueError("temporal output indistinguishable from no history")
    engine.reset()
    replay,_ = engine.render(src,cfg)
    np.testing.assert_array_equal(replay,first)
    return dict(backend="kabuki-ada-nr",ngx=False,network="ht",layers=len(engine.net.layers),
                dll_sha256=DLL_SHA,controls=vars(cfg),gain=engine.net.layers[-1].scale,
                gpu=torch.cuda.get_device_name(),sm=list(torch.cuda.get_device_capability()),
                torch=str(torch.__version__),cuda=torch.version.cuda, numpy=np.__version__, cv2=cv2.__version__,
                driver=subprocess.check_output(["nvidia-smi","--query-gpu=driver_version",
                                                "--format=csv,noheader"],text=True).strip(),
                upstream_single_frame_mae_8bit=float(delta.mean()),
                upstream_single_frame_max_8bit=int(delta.max()),zero_intensity_exact=True,
                reset_replay_exact=True,final_frame_ablation_mae=ablation,frames=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model",type=Path)
    p.add_argument("result",type=Path)
    a = p.parse_args()
    report = test(a.model)
    a.result.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print({k:v for k,v in report.items() if k!="frames"})
