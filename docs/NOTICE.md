# Provenance and permissions

Kabuki Ada NR is an independent research project. NVIDIA, GeForce, RTX, DLSS and NGX
are names of their respective owner. There is no affiliation or endorsement. The package
does not expose an NGX ABI, modify drivers or provide an NVIDIA runtime.

## Components

- `kabuki-ada-nr`: temporal processing, controls, CLI, tests, Blender utilities and run
  records. No open-source license has been granted for the original Kabuki material.
  The MIT license of the following component does not apply to the whole repository.
- [`dlssnr-pytorch` at a2b8a99](https://github.com/mauri870/dlssnr-pytorch/tree/a2b8a9915c8973675dea190c74f1f1ab7aa97039):
  reference model, input reader and arithmetic. The accompanying wheel contains the
  [upstream MIT license](https://github.com/mauri870/dlssnr-pytorch/blob/a2b8a9915c8973675dea190c74f1f1ab7aa97039/LICENSE)
  in `dlssnr_pytorch-0.1.0.dist-info/licenses/LICENSE`. Copyright (c) 2026 Mauri de Souza Meneguzzo.
  Its `dlssnr/int4.py` credits DLSSNR-AMD, copyright (c) 2026 mochizuki0323 (MIT).
- [OpenDLSS-NR-AMD frame notes](https://github.com/spydrful/OpenDLSS-NR-AMD/blob/main/docs/frame.md)
  informed the history channels, filtering, gating and half-precision truncation.
  Kabuki's own confidence and visibility rules are not a specification of vendor behavior.

## External model files

Neither wheel contains model weights or a vendor DLL. Use only files you are authorized
to use for the intended purpose. Check the terms applicable to your particular distribution,
including any restrictions on extraction, use, redistribution or publication. See the
[NVIDIA RTX SDK terms](https://github.com/NVIDIA/DLSS/blob/main/LICENSE.txt) for context.
Possession of a file is not permission. No rights to models, third-party footage or
other external assets are granted here.

The tested HT model identifies build `310.9.16.0`. Expected source library SHA-256:

```text
2bc19bc09a7b89dd44f73e2ac0108fcc586e2154bdd0830f242f4f040e28789f
```

This identifies the library, **not** a safetensors file. The loader checks model metadata
for `network=ht` and `dll_sha256`; metadata alone is not proof of origin. For an authorized
local DLL input, the loader hashes and reads the file as data, without executing it.
Temporary weights are written under the system temp directory; use a private `TMPDIR`.
