# Security

- Use a trusted checkout. Compare both wheel hashes with a separately trusted copy of
  `SHA256SUMS`. Checksums stored beside artifacts detect corruption, not a compromised source.
- Work in a disposable virtual environment. Use only trusted model, PNG, NPZ and EXR inputs.
  The metadata check on a safetensors file is not authentication. See [model handling](docs/NOTICE.md).
- Do not upload credentials, DLLs, weights, private paths, customer images or raw logs to
  issues, pull requests or CI. Review file names, device information and hashes in reports.
- To report a security concern, use GitHub's private reporting option if enabled.
  Otherwise open a minimal issue asking for a private contact without including sensitive details.
