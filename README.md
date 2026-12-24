# Kabuki Ada NR · Neural rendering on Linux RTX 4090

[![Sword: handheld footage, a matched wipe into the 3D guard, and a full turntable. Download the 30-second film.](docs/media/sword.webp)](https://github.com/HenryZ838978/kabuki-ada-nr/releases/download/v0.1.0-sword/sword-reveal-30s-v2.mp4)

**[Download the 30 s film · MP4, 19.7 MiB](https://github.com/HenryZ838978/kabuki-ada-nr/releases/download/v0.1.0-sword/sword-reveal-30s-v2.mp4)** · [Wheel release](https://github.com/HenryZ838978/kabuki-ada-nr/releases/tag/v0.1.0-sword) · [Install](#install-the-wheel-pair) · [中文](README.zh-CN.md)

Kabuki runs the **DLSS 5 Neural Rendering (HT) network** on a Linux RTX 4090 using an
independent PyTorch implementation. It takes a sequence of Blender Cycles frames, uses
motion to carry detail across frames and writes RGB16 PNGs at the **original resolution**.
No Super Resolution, frame generation or Wine.

**This is not NVIDIA's NGX runtime.** Feature 18 did not initialize in our test, so we
have no vendor frames to compare against. The wheels contain Python code only. You need
an [authorized HT model](docs/NOTICE.md) to render.

## Sword · From footage to 3D

The preview plays three consecutive ten-second sections side by side. In the film, the
camera moves into the guard at **0:05**. A wipe at **0:10** matches the handheld view
to a Blender reconstruction. The camera pulls back at **0:14**, then the entire sword
turns 360° from **0:20** to **0:30**.

![Guard detail: live reference and clay mesh above; identical Cycles input and HT output crops below.](docs/media/guard.png)

**What changed?** The scrolls and ridges are already in the clay mesh (02), modeled
from the footage. Compare **03 and 04** for the network's contribution: the gold
highlights are less yellow and the recesses darker. Both crops come from the same
[transition plate](evidence/sword-v2-plate.json), with no history or wipe effect.
The model processes pixels, not the mesh. The live reference is not ground truth for
the lighting or material.

## What ran on the 4090

The **900-frame edit** combines live footage, a separately processed close-up and
**480 distinct rendered frames**. Only the last 16 seconds are a continuous HT sequence.
The MP4 plays at 30 fps. Inference was offline at about **2.50 fps**.

| Recorded run | RGB16 input | Frames | Render call | Peak allocation |
| --- | --- | ---: | ---: | ---: |
| [Sword V2 · pullback and turn](evidence/sword-v2-motion.json) | 720 × 1280 | 480 | **399.705 ms** | 1,908.9 MiB |
| [Sword V2 · transition plate](evidence/sword-v2-plate.json) | 1152 × 2048 | 1 | 1,047.195 ms | 3,385.2 MiB |
| [Earlier four-shot test](evidence/sword-ada-ht.json) | 720 × 1280 | 4 × 48 | 407.28 ms | 1,908.9 MiB |

Times are medians excluding the first frame of each shot, or the single call for the
plate. They include transfers and temporal processing but exclude Cycles, motion
preprocessing, PNG I/O and encoding. Allocation is PyTorch's peak, not total VRAM.
The earlier test is a separate 24 fps edit.

V2 used `natural` (intensity `0.8`, local tone `0.6`, local structure `0.85`, style `0`).
The first frame resets history. The next 479 use motion and visibility derived from
camera transforms, object motion, depth and object IDs. Only the RTX 4090 (SM 8.9)
was tested here.

## Check the distribution

With Git, Python 3.13 and no GPU or model:

```bash
git clone -b v0.1.0-sword https://github.com/HenryZ838978/kabuki-ada-nr.git
cd kabuki-ada-nr
sha256sum -c SHA256SUMS
python3 tools/verify.py
```

This checks the wheels against the manifest, compares packaged Kabuki modules with the source
and audits saved run records. It does **not** rerun the network or reconstruct private inputs.
For files downloaded directly from the Release, see [asset checksums](docs/RELEASE.md).

## Install the wheel pair

Tested on Ubuntu 22.04 x86-64, driver 580.95.05, CPython 3.13.13 and PyTorch 2.8.0+cu128.
Use both files from the same checkout. `py3-none-any` describes the Python packages;
rendering still requires NVIDIA CUDA. There is no CPU fallback.

```bash
uv venv --python 3.13 .venv
source .venv/bin/activate
uv pip install -r requirements-linux-py313.txt \
  wheels/dlssnr_pytorch-0.1.0-py3-none-any.whl \
  wheels/kabuki_ada_nr-0.1.0-py3-none-any.whl
uv pip check
export DLSSNR_TRITON=0 DLSSNR_COMPILE=0
ada-nr --help
python -I -m unittest discover -s tests -v
```

## Render a shot

Supply a trusted, authorized HT model matching build `310.9.16.0`. See
[provenance and permissions](docs/NOTICE.md) before using external files.
The synthetic CUDA probe needs no footage. It checks first-frame agreement with the
**upstream PyTorch model**, zero intensity, reset replay and the effect of removing history.

```bash
export MODEL=/path/to/authorized/ht.safetensors
python tests/probe_cuda.py "$MODEL" probe-local.json
```

For a comparison, put 12 consecutive, moving RGB8 or RGB16 PNGs with zero-padded filenames
in `png-shot/`. Use one shot, consistent dimensions and a fresh destination.

```bash
ada-nr "$MODEL" png-shot runs/test --count 12 --profile natural --mode temporal single
```

Compare `runs/test/natural/temporal/` with `runs/test/natural/single/`. Each contains PNGs
and a `run.json` with timings, hashes and history weights. The CLI rejects duplicate outputs,
so static holds are unsuitable for this motion test. Use `--shots` for separate shot folders.

## What Kabuki adds

The pinned [dlssnr-pytorch reference](https://github.com/mauri870/dlssnr-pytorch/tree/a2b8a9915c8973675dea190c74f1f1ab7aa97039)
processes one image. Kabuki reprojects the preceding result with a
five-tap filter, rejects unreliable history using visibility and color disagreement, and feeds
the prior into the HT network. The fourth output channel gates blending. State resets at cuts.

By default, OpenCV estimates backward flow. For renderer motion use `--vectors DIR`: for
every frame after the first, supply a matching `.npz` with `motion` (float32 `[H,W,2]`,
**current to previous**, pixels, right/down positive) and optional `confidence` (`[H,W]`, 0 to 1).
Both recorded sequences used geometry, not estimated flow.
[Cycles motion](tools/cycles_motion.py) and [video conform](tools/conform.py) are specific to
the four-shot rigid turntable experiment, not general Blender importers.

On one 12-frame sequence, the mean motion-aligned difference between adjacent edits
fell from **0.4661 to 0.4499** in 8-bit levels with `natural`. It increased slightly with
`balanced`. This measures consistency of the edits, not realism or freedom from ghosting.
See [all five profiles](README.zh-CN.md#实测), [recorded trials](evidence/trials/)
and [the synthetic probe](evidence/probe.json).

[Release notes and rebuild](docs/RELEASE.md) · [Attribution and rights](docs/NOTICE.md) · [Security](SECURITY.md)
