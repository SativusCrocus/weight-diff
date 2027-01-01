import { evaluateBlock } from "./engine.ts";
export async function analyse(file?: File) {
  const bins = [0, 0, 0, 0],
    histogram = Array(32).fill(0);
  let blocks = 0,
    tensors = 0,
    entropy = 0,
    unique = 0,
    skipped = 0,
    available = 0;
  function add(a: Uint16Array) {
    const b = evaluateBlock(a);
    bins[
      b.u128 <= 16
        ? 0
        : b.u128 <= 64
          ? 1
          : b.classification === "GENUINE_BF16"
            ? 2
            : 3
    ]++;
    histogram[Math.floor((b.u128 - 1) / 4)]++;
    entropy += b.hLow4;
    unique += b.u128;
    blocks++;
  }
  if (!file) {
    for (let i = 0; i < 256; i++)
      add(
        Uint16Array.from(
          { length: 128 },
          (_, j) => 0x3800 + ((j * 131) % (i % 8 === 0 ? 16 : 97 + (i % 32))),
        ),
      );
    tensors = 8;
    available = 256;
  } else {
    const fail = () => {
      throw Error(
        "Expected a valid BF16-only SafeTensors file with aligned shapes and offsets.",
      );
    };
    if (file.size < 10) fail();
    const n = Number(
      new DataView(await file.slice(0, 8).arrayBuffer()).getBigUint64(0, true),
    );
    if (n < 2 || n > 4194304 || n + 8 > file.size) fail();
    let header;
    try {
      header = JSON.parse(
        new TextDecoder("utf-8", { fatal: true }).decode(
          await file.slice(8, 8 + n).arrayBuffer(),
        ),
      );
    } catch {
      fail();
    }
    if (!header || typeof header !== "object" || Array.isArray(header)) fail();
    const ranges = [];
    for (const [key, v] of Object.entries<any>(header)) {
      if (key === "__metadata__") continue;
      if (
        v?.dtype !== "BF16" ||
        !Array.isArray(v.shape) ||
        !v.shape.every((x: number) => Number.isSafeInteger(x) && x > 0) ||
        !Array.isArray(v.data_offsets) ||
        v.data_offsets.length !== 2
      )
        fail();
      const [a, b] = v.data_offsets;
      if (
        !Number.isSafeInteger(a) ||
        !Number.isSafeInteger(b) ||
        b - a !== 2 * v.shape.reduce((x: number, y: number) => x * y, 1)
      )
        fail();
      ranges.push({ a, b, rank: v.shape.length });
    }
    let cursor = 0;
    for (const { a, b, rank } of ranges.sort((x, y) => x.a - y.a)) {
      if (cursor !== a || b > file.size - 8 - n) fail();
      cursor = b;
      if (rank < 2 || b - a < 256) {
        skipped++;
        continue;
      }
      tensors++;
      available += Math.floor((b - a) / 256);
    }
    if (cursor !== file.size - 8 - n) fail();
    if (!tensors || tensors > 1024)
      throw Error("Need 1–1,024 matrices with at least 128 BF16 values each.");
    for (const { a, b, rank } of ranges) {
      if (rank < 2 || b - a < 256) continue;
      const size =
        Math.min(Math.floor((b - a) / 256), Math.floor(4096 / tensors)) * 256;
      const view = new DataView(
        await file.slice(8 + n + a, 8 + n + a + size).arrayBuffer(),
      );
      for (let i = 0; i < size; i += 256)
        add(
          Uint16Array.from({ length: 128 }, (_, j) =>
            view.getUint16(i + j * 2, true),
          ),
        );
    }
  }
  return {
    source: file ? "local" : "example",
    tensors,
    skipped,
    blocks,
    available,
    meanUnique: +(unique / blocks).toFixed(2),
    entropy: +(entropy / blocks).toFixed(3),
    lowDiversity: bins[0],
    moderate: bins[1],
    bf16Like: bins[2],
    other: bins[3],
    histogram,
    scope:
      "Unsigned screening only. First complete blocks per matrix. Low diversity can occur naturally.",
  };
}
