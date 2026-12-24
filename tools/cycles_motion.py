"""Resample jittered Cycles Z and IDs onto the centered, rigid turntable sequence."""
import argparse
import json
import os
from pathlib import Path
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import cv2
import numpy as np


def planes(root, meta, x, y):
    dx, dy = meta["sensor_px"]
    maps = []
    for key in ("Depth","IndexOB"):
        name = meta[key]
        if Path(name).name != name:
            raise ValueError(name)
        data = cv2.imread(str(root/name),-1)
        if data is None or data.dtype!=np.float32 or data.shape[:2]!=x.shape:
            raise ValueError(f"bad EXR: {name}")
        if data.ndim == 3:
            data = data[:,:,0]
        maps.append(cv2.remap(data,x-dx,y-dy,cv2.INTER_NEAREST,borderMode=cv2.BORDER_REPLICATE))
    z, ids = maps
    mask = ids==1
    if not np.isfinite(z).all() or not mask.any() or (z[mask]<=meta["near"]).any():
        raise ValueError("missing object or invalid depth")
    return z, mask


def project(meta, prev, z, mask, old_z, old_mask, x, y):
    if any(meta[k]!=prev[k] for k in ("camera","shot","master","width","height")):
        raise ValueError("static camera and a single scene are required")
    h,w = z.shape
    fx,fy = meta["projection"][0][0]*w/2,meta["projection"][1][1]*h/2
    px,py = x[mask]+.5-w/2,y[mask]+.5-h/2
    xyz = np.stack((px/fx,-py/fy,-np.ones_like(px)))*z[mask]
    m = (np.linalg.inv(prev["camera"])@prev["turn"]@np.linalg.inv(meta["turn"])@meta["camera"]).astype("f")
    a,b,c = m[:3,:3]@xyz + m[:3,3:4]
    motion = np.zeros((h,w,2),np.float32)
    motion[mask,0] = -fx*a/c-px
    motion[mask,1] = fy*b/c-py
    if not np.isfinite(motion).all() or np.abs(motion).max()>64:
        raise ValueError("unexpected turntable motion")
    u,v = x+motion[:,:,0],y+motion[:,:,1]
    old_ids = cv2.remap(old_mask.astype("uint8"),u,v,cv2.INTER_NEAREST)
    prev_depth = cv2.remap(old_z,u,v,cv2.INTER_NEAREST)
    allowed = (old_ids==mask)
    allowed[mask] &= np.abs(prev_depth[mask]+c)<.005*np.abs(c)
    confidence = cv2.erode(allowed.astype("uint8"),np.ones((3,3),"uint8"))
    return motion, confidence


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("geometry",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    for key in ("guard","eye","base","full"):
        source = args.geometry/key
        dest = args.out/key
        dest.mkdir(parents=True)
        for i in range(48):
            meta = json.loads((source/f"{i:04}.json").read_text())
            if meta["shot"]!=key or meta["index"]!=i:
                raise ValueError("shot or index mismatch")
            if not i:
                y,x = np.indices((meta["height"],meta["width"]),dtype="f")
            z,mask = planes(source,meta,x,y)
            if i:
                motion,confidence = project(meta,prev,z,mask,old_z,old_mask,x,y)
                np.savez(dest/f"{i:04}.npz",motion=motion,confidence=confidence)
            prev,old_z,old_mask = meta,z,mask
        print(key, "47 motion fields", flush=True)


if __name__ == "__main__":
    main()
