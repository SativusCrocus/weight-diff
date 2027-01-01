<p align="center">
  <a href="https://weight-diff-eight.vercel.app/"><img src="docs/cover.png" width="100%" alt="Weight-Diff · BF16 checkpoint screening"></a>
</p>

<p align="center">
  <a href="https://weight-diff-eight.vercel.app/#lab"><b>Open workspace</b></a> &nbsp; · &nbsp;
  <a href="https://weight-diff-eight.vercel.app/#watch-tour">Watch the walkthrough</a> &nbsp; · &nbsp;
  <a href="docs/operations.md">CLI guide</a> &nbsp; · &nbsp;
  <a href="SPEC.md">Specification</a> &nbsp; · &nbsp;
  <a href="SECURITY.md">Security</a>
</p>

# Weight-Diff

**A supplier labels a checkpoint BF16. How do you decide whether it deserves a closer look?**

Weight-Diff counts distinct values and measures low-bit entropy in sampled blocks. Use the browser for a first look, then compare against a trusted baseline with the Rust CLI.

## Watch the product

| [![Product film](public/launch.jpg)](https://weight-diff-eight.vercel.app/#watch-launch) | [![Guided walkthrough](public/tour.jpg)](https://weight-diff-eight.vercel.app/#watch-tour) |
| :--- | :--- |
| **[Product film · 52 seconds](https://weight-diff-eight.vercel.app/#watch-launch)** | **[Guided walkthrough · 52 seconds](https://weight-diff-eight.vercel.app/#watch-tour)** |
| See the distribution of 256 sample blocks. | Run a scan, open a control file and export the results. |

## Read a checkpoint in two passes

Select **Run scan** with the built-in example. Then open the synthetic control file below and run a second scan.

| Input | Sampled blocks | ≤16 distinct values | BF16-like |
| --- | ---: | ---: | ---: |
| Built-in example | 256 | **32** | 224 |
| Synthetic control | 8 | **0** | 8 |

**What changed?** One in eight example blocks has very low diversity. Every control block has 128 distinct values. Low diversity can occur in legitimate weights. Compare unusual results with a trusted source before making a release decision.

<details>
<summary>Recreate the walkthrough control with Python 3</summary>

This writes a small file containing a single 32 × 32 matrix. Use an empty directory, then choose the file in the scanner.

```python
import json
import struct

tensor = {"dtype": "BF16", "shape": [32, 32], "data_offsets": [0, 2048]}
header = json.dumps({"layers.0": tensor}).encode()
header += b" " * (-len(header) % 8)
with open("control.safetensors", "xb") as output:
    output.write(struct.pack("<Q", len(header)))
    output.write(header)
    for j in range(1024):
        output.write(struct.pack("<H", 0x3B00 + j % 128))
```

</details>

## Inside the browser worker

[![Read header, sample blocks, measure entropy and export JSON.](docs/flow.gif)](https://weight-diff-eight.vercel.app/#flow)

The worker checks file structure before reading weight blocks. Each measurement describes the sample only. Changes outside the sampled region can escape detection.

[Interactive workflow with pause controls](https://weight-diff-eight.vercel.app/#flow) · [Worker source](studio/analyse.ts) · [Native architecture](docs/ARCHITECTURE.md)

<details>
<summary><strong>Block thresholds and sampling limits</strong></summary>

| Measurement | Interpretation |
| --- | --- |
| ≤16 distinct values in 128 | Very low diversity. Sparse or constant matrices can also produce this signal. |
| 17–64 distinct values | Reduced diversity. Check the tensor and training history. |
| >96 distinct and ≥2.8 bits of low-nibble entropy | BF16-like sample. This cannot establish model identity. |
| Other | Inconclusive distribution. |

The worker accepts headers up to 4 MiB and up to 1,024 eligible matrices. It skips ranks below two and incomplete blocks, taking at most 4,096 complete blocks divided equally across matrix prefixes. Changes outside those prefixes can go undetected.

</details>

<details>
<summary><strong>View the example report in the workspace</strong></summary>

![Weight-Diff example result](docs/workspace.png)

</details>

## Choose how to run it

| Environment | Best use | Output |
| --- | --- | --- |
| [Browser workspace](https://weight-diff-eight.vercel.app/#lab) | Screen a local BF16 checkpoint. | Unsigned JSON saved locally |
| [Rust CLI](docs/operations.md) | Compare checkpoints, probe an endpoint against a baseline and verify Ed25519 receipts. | Native audit evidence and receipts |

The browser has no upload endpoint. **Use example** clears the selected file and active result. Downloads remain on disk. Keep signing keys outside the repository and verify native receipts before relying on them.

## Run from source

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

### Release checks

- Publish only `public/`. [Vercel configuration](vercel.json) restricts scripts, workers and media to the same origin and disables outbound fetches.
- Check the example, a valid file, malformed input, JSON download and both films before promoting changes.
- Keep the previous deployment available for rollback. Review [the specification](SPEC.md) for the native engine's data model.

---

[Browser tests](studio/test.mjs) · [Forensics integration tests](tests/forensics_integration.rs) · [Deployment policy](vercel.json) · [Report a vulnerability](SECURITY.md)
