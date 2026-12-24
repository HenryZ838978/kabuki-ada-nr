# Kabuki Ada NR · Sword

[![Sword: footage, 3D reveal and turntable](https://raw.githubusercontent.com/HenryZ838978/kabuki-ada-nr/v0.1.0-sword/docs/media/sword.webp)](https://github.com/HenryZ838978/kabuki-ada-nr/releases/download/v0.1.0-sword/sword-reveal-30s-v2.mp4)

**[Download the 30 s film](https://github.com/HenryZ838978/kabuki-ada-nr/releases/download/v0.1.0-sword/sword-reveal-30s-v2.mp4)** · [Install](https://github.com/HenryZ838978/kabuki-ada-nr/tree/v0.1.0-sword#install-the-wheel-pair) · [中文](https://github.com/HenryZ838978/kabuki-ada-nr/blob/v0.1.0-sword/README.zh-CN.md)

The first public release pairs the tested **0.1.0 wheels** with the Sword V2 demo.
Kabuki runs the DLSS 5 Neural Rendering HT network independently in PyTorch, with
motion reprojection, history rejection, a learned gate and RGB16 output. It does not
run NVIDIA NGX, upscale the image or generate intermediate frames.

- **Film:** H.264, 720 × 1280, 30 fps playback. Handheld footage transitions to a
  reconstructed Blender model, followed by a pullback and 360° turn.
- **Inference:** one separate transition plate and [480 consecutive frames](https://github.com/HenryZ838978/kabuki-ada-nr/blob/v0.1.0-sword/evidence/sword-v2-motion.json)
  on Linux RTX 4090. Median after the first frame: **399.705 ms**, about 2.50 fps offline.
- **Requirements:** Python 3.13, CUDA PyTorch 2.8.0 and an [authorized HT model](https://github.com/HenryZ838978/kabuki-ada-nr/blob/v0.1.0-sword/docs/NOTICE.md).
  No NVIDIA DLL, model weights, raw footage or Blender scene are included.

## Verify downloads

Download both wheels, `requirements-linux-py313.txt`, the MP4 and `SHA256SUMS.release`
to the same folder, then run `sha256sum -c SHA256SUMS.release` there. The automatic
GitHub source archives are separate. The `v0.1.0-sword` tag adds documentation, demo
evidence and checks to the `v0.1.0` wheel snapshot without changing either wheel.

## Verify and rebuild

From the `v0.1.0-sword` repository root:

```bash
sha256sum -c SHA256SUMS
python3 tools/verify.py
SOURCE_DATE_EPOCH=1767225600 uv build --python 3.13 --wheel --out-dir dist
```

The recorded build used setuptools 84.2.1. The build backend is not locked; newer
versions can change archive metadata. Rebuilding does not replace the tested wheel.
Compare `ada_nr/*.py` byte for byte before considering a rebuilt artifact equivalent.
The other wheel is built separately from the [pinned upstream source](https://github.com/mauri870/dlssnr-pytorch/tree/a2b8a9915c8973675dea190c74f1f1ab7aa97039).

The CPU checks do not certify CUDA execution. For a fresh GPU result, use the
[synthetic probe](https://github.com/HenryZ838978/kabuki-ada-nr/tree/v0.1.0-sword#render-a-shot) and compare against `evidence/probe.json`.
The 192-frame benchmark used a separate four-shot sequence, not the synthetic probe.
