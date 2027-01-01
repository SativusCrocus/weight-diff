/** BF16 block forensics, matching weightdiff-core thresholds. */

export const BLOCK = 128;

export type Verdict =
  | "INT4_NF4_DEQUANTIZED"
  | "FP8_E4M3_DEQUANTIZED"
  | "GENUINE_BF16"
  | "ANOMALOUS_QUANTIZED";

export interface BlockMetrics {
  u128: number;
  u128Hi5: number;
  hLow4: number;
  chi2: number;
  bitplane: number[];
  lsbDitherSuspected: boolean;
  classification: Verdict;
}

export interface TensorReport {
  name: string;
  shape: number[];
  blocksEvaluated: number;
  meanU128: number;
  meanU128Hi5: number;
  meanH: number;
  meanChi2: number;
  bitplane: number[];
  lsbDither: boolean;
  classification: Verdict;
  int4: number;
  fp8: number;
  genuine: number;
  anomalous: number;
}

export interface ScanReport {
  id: string;
  title: string;
  blurb: string;
  fileLabel: string;
  shards: number;
  skipped1d: number;
  blocks: number;
  meanU128: number;
  meanU128Hi5: number;
  meanH: number;
  meanChi2: number;
  bitplane: number[];
  lsbDither: boolean;
  mixed: boolean;
  tamperedFraction: number;
  compromised: string[];
  verdict: Verdict;
  tensors: TensorReport[];
  reason: string;
}

export interface TensorInput {
  name: string;
  shape: number[];
  blocks: Uint16Array[];
}

export function classifyBlock(u128: number, hLow4: number): Verdict {
  if (u128 <= 16) return "INT4_NF4_DEQUANTIZED";
  if (u128 <= 64) return "FP8_E4M3_DEQUANTIZED";
  if (u128 > 96 && hLow4 >= 2.8) return "GENUINE_BF16";
  return "ANOMALOUS_QUANTIZED";
}

function binaryEntropy(ones: number, total: number): number {
  if (ones === 0 || ones === total) return 0;
  const p1 = ones / total;
  const p0 = 1 - p1;
  return -(p1 * Math.log2(p1) + p0 * Math.log2(p0));
}

function countUnique(values: ArrayLike<number>): number {
  const arr = Array.from(values);
  arr.sort((a, b) => a - b);
  let unique = 1;
  for (let i = 1; i < arr.length; i++) if (arr[i] !== arr[i - 1]) unique += 1;
  return unique;
}

export function evaluateBlock(values: Uint16Array): BlockMetrics {
  if (values.length !== BLOCK)
    throw new Error("block must contain 128 BF16 values");
  const masked = new Uint16Array(BLOCK);
  const nibbles = new Array<number>(16).fill(0);
  const bitOnes = new Array<number>(7).fill(0);
  for (let i = 0; i < BLOCK; i++) {
    const v = values[i]!;
    masked[i] = v & 0xfffc;
    nibbles[v & 0x000f]! += 1;
    for (let b = 0; b < 7; b++) bitOnes[b]! += (v >> b) & 1;
  }
  const u128 = countUnique(values);
  const u128Hi5 = countUnique(masked);
  const expected = BLOCK / 16;
  let hLow4 = 0;
  let chi2 = 0;
  for (const count of nibbles) {
    const diff = count - expected;
    chi2 += (diff * diff) / expected;
    if (count > 0) {
      const p = count / BLOCK;
      hLow4 -= p * Math.log2(p);
    }
  }
  const bitplane = bitOnes.map((ones) => binaryEntropy(ones, BLOCK));
  const lsbDitherSuspected = u128 > 24 && u128Hi5 <= 24;
  let classification = classifyBlock(u128, hLow4);
  if (lsbDitherSuspected && classification === "GENUINE_BF16") {
    classification = "ANOMALOUS_QUANTIZED";
  }
  return {
    u128,
    u128Hi5,
    hLow4,
    chi2,
    bitplane,
    lsbDitherSuspected,
    classification,
  };
}
