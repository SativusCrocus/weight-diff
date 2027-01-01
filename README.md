# Weight-Diff

Screen BF16 checkpoints for unusual value distributions before promoting a model. Use the Rust CLI for signed scans, checkpoint comparisons and endpoint drift checks.

[Open workspace](https://weight-diff-eight.vercel.app/) · [Overview film](public/launch.mp4) · [Guided walkthrough](public/tour.mp4) · [Rust commands](docs/operations.md) · [Security](SECURITY.md)

![Weight-Diff workspace with synthetic data](docs/workspace.png)

## First review

1. Open **Checkpoint scanner** and select **Run scan** to inspect the synthetic example.
2. Look for 32 low-diversity blocks among 256. The remaining 224 meet the BF16-like threshold.
3. Choose a BF16-only SafeTensors file and rerun. Compare sampled blocks with available blocks before drawing conclusions.
4. Export the unsigned JSON report. Investigate anomalies against a trusted checkpoint with the CLI.

| Measurement | Interpretation |
| --- | --- |
| ≤16 distinct values in 128 | Very low diversity. Sparse or constant matrices can also produce this signal. |
| 17–64 distinct values | Reduced diversity. Check the tensor and training history. |
| >96 distinct and ≥2.8 bits of low-nibble entropy | BF16-like sample. This cannot establish model identity. |
| Other | Inconclusive distribution. |

The worker accepts headers up to 4 MiB and up to 1,024 eligible matrices. It skips ranks below two and incomplete blocks, taking at most 4,096 complete blocks divided equally across matrix prefixes. Changes outside those prefixes can go undetected.

## Architecture

[Explore the animated workflow](https://weight-diff-eight.vercel.app/#flow)

```mermaid
flowchart LR
  A["SafeTensors"] --> B["Browser worker"]
  B --> C["Block statistics"]
  B --> D["Entropy checks"]
  C --> E["Local JSON"]
  D --> E
```

The static site serves the browser edition. Files are read on device with no upload endpoint, analytics or external fonts. Reset the workspace to discard the active report. Downloads remain on disk. The Rust binaries run separately in your environment. Keep private keys outside the repository. Browser reports are unsigned and cannot substitute for verified CLI receipts or independent review.

## Run locally

```sh
python3 -m http.server 8080 --bind 127.0.0.1 --directory public
```

Open [localhost:8080](http://localhost:8080). To rebuild the browser worker with Node 24 and test the Rust workspace with stable Rust, run from the repository root.

```sh
(cd studio && npm ci --ignore-scripts && npm test && npm run build)
cargo test --workspace --locked
cargo build --release --locked --bin weightdiff
./target/release/weightdiff --help
```

## Release checks

- Publish only `public/`. [Vercel configuration](vercel.json) restricts scripts, workers and media to the same origin and disables outbound fetches.
- Check the example, a valid file, malformed input, JSON download and both films before promoting changes.
- Keep the previous deployment available for rollback. Review [the specification](SPEC.md) for the native engine's data model.
