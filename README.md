# Kabuki Ada NR: Temporal Neural Rendering on Linux RTX 4090

[Wheels](wheels/) · [SHA-256](SHA256SUMS) · [RTX 4090 run](evidence/sword-ada-ht.json) · [中文实验记录](README.zh-CN.md)

**Can the DLSS 5 Neural Rendering (DLSS-NR) HT network process a whole shot on an RTX 4090 under Linux?**
Yes, through an independent PyTorch implementation. Kabuki adds motion-aware history to
[dlssnr-pytorch](https://github.com/mauri870/dlssnr-pytorch/tree/a2b8a9915c8973675dea190c74f1f1ab7aa97039)
and writes 16-bit PNGs at the input resolution. No Super Resolution, frame generation or Wine.

**This is not NVIDIA's DLSS runtime.** NGX Feature 18 did not initialize in our experiment.
We have no vendor output for comparison, no drop-in DLL and no claim of official support.
The two wheels contain Python code, not model weights. See [model requirements](docs/NOTICE.md).

| One offline Blender Cycles run | Result |
| --- | --- |
| Device | GeForce RTX 4090, Ada Lovelace, SM 8.9 |
| Input | 4 shots of 48 RGB16 frames, 720 x 1280 |
| Output | 192 distinct frames, history reset at each cut |
| Median render call, excluding first frames | **407.28 ms** (about 2.46 fps, not real time) |
| Peak PyTorch allocation | 1,908.9 MiB, not total device memory |

Timing includes transfers and temporal processing, not PNG I/O, motion preprocessing or video encoding.
The 24 fps playback rate is not inference speed. Only this GPU configuration has been tested here.

## Check the distribution

From the repository root, with Python 3.13 and no GPU or model:

```bash
sha256sum -c SHA256SUMS
python3 tools/verify.py
```

This checks the wheels against the manifest, compares packaged Kabuki modules with the source
and audits saved run records. It does **not** rerun the network or reconstruct private inputs.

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

The upstream network processes one image. Kabuki reprojects the preceding result with a
five-tap filter, rejects unreliable history using visibility and color disagreement, and feeds
the prior into the HT network. The fourth output channel gates blending. State resets at cuts.

By default, OpenCV estimates backward flow. For renderer motion use `--vectors DIR`: for
every frame after the first, supply a matching `.npz` with `motion` (float32 `[H,W,2]`,
**current to previous**, pixels, right/down positive) and optional `confidence` (`[H,W]`, 0 to 1).
The recorded run used geometry, not estimated flow.
[Cycles motion](tools/cycles_motion.py) and [video conform](tools/conform.py) are specific to
the four-shot rigid turntable experiment, not general Blender importers.

On one 12-frame sequence, the mean motion-aligned difference between adjacent edits
fell from **0.4661 to 0.4499** in 8-bit levels with `natural`. It increased slightly with
`balanced`. This measures consistency of the edits, not realism or freedom from ghosting.
See [all five profiles](README.zh-CN.md#实测), [recorded trials](evidence/trials/)
and [the synthetic probe](evidence/probe.json).

[Release notes and rebuild](docs/RELEASE.md) · [Attribution and rights](docs/NOTICE.md) · [Security](SECURITY.md)
