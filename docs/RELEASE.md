# Kabuki Ada NR v0.1.0

Independent, native-resolution HT neural rendering on Linux RTX 4090 using PyTorch.
Adds temporal reprojection, an output gate, RGB16 PNG output, per-shot reset and
optional motion fields to the pinned single-frame reference.

The two Python wheels are a matched pair. Use a checkout of `v0.1.0` for the complete
installation, environment pins, verification script and benchmark records.
No NVIDIA runtime, DLL, model, input footage or demo video is included.
This is not a release of NVIDIA DLSS 5 or an NGX implementation.

## Verify and rebuild

From the repository root:

```bash
sha256sum -c SHA256SUMS
python3 tools/verify.py
SOURCE_DATE_EPOCH=1767225600 uv build --python 3.13 --wheel --out-dir dist
```

The recorded build used setuptools 84.2.1. The build backend is not locked; newer
versions can change archive metadata. Rebuilding does not replace the tested wheel.
Compare `ada_nr/*.py` byte for byte before considering a rebuilt artifact equivalent.
The other wheel is built separately from the [pinned upstream source](NOTICE.md).

The CPU checks do not certify CUDA execution. For a fresh GPU result, use the
[synthetic probe](../README.md#render-a-shot) and compare against `evidence/probe.json`.
The 192-frame benchmark used a separate four-shot sequence, not the synthetic probe.
