// A deterministic optimal-parse deflater (RFC 1951) with a zlib wrapper (RFC 1950), written for this entry.
// It exists because Node's zlib stops at the stock algorithm: here the token stream itself is chosen by dynamic
// programming against a cost model built from the data, per block, so the parse bends to the statistics of each
// stretch of filtered scanlines the way zopfli's does. The work is a function of the bytes alone — never of the
// clock — so two runs emit the same stream.
//
// Pipeline per block: a hash-chain scan records up to three match candidates per position; a lazy parse of the
// block gathers symbol statistics; length-limited Huffman lengths turn those into bit costs; a shortest-path
// parse then picks literals and matches minimising the block's true bit count; the block is written with a
// dynamic Huffman table, or with the fixed table when that prices lower for the chosen tokens.

import { adler32 } from './png.ts';

const LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

/** Length symbol index (0..28 for symbols 257..285) and extra-bit count for a match length. */
const LEN_SYM = new Int32Array(259);
const LEN_EXT = new Int32Array(259);
for (let s = 0; s < 29; s++) {
  const end = s === 28 ? 258 : LEN_BASE[s + 1] - 1;
  for (let l = LEN_BASE[s]; l <= end; l++) {
    LEN_SYM[l] = s;
    LEN_EXT[l] = LEN_EXTRA[s];
  }
}
/** Distance symbol index (0..29) and extra-bit count for a distance. */
const DIST_SYM = new Int32Array(32769);
const DIST_EXT = new Int32Array(32769);
for (let s = 0; s < 30; s++) {
  const end = s === 29 ? 32768 : DIST_BASE[s + 1] - 1;
  for (let d = DIST_BASE[s]; d <= end; d++) {
    DIST_SYM[d] = s;
    DIST_EXT[d] = DIST_EXTRA[s];
  }
}

// ---- bit writer (deflate packs bits least-significant first; Huffman codes are written most-significant first) ----

class BitWriter {
  bytes: number[] = [];
  private acc = 0;
  private nbits = 0;
  bits = 0; // total bits written, for cost accounting by callers that pre-count

  writeBits(value: number, count: number): void {
    this.acc |= value << this.nbits;
    this.nbits += count;
    this.bits += count;
    while (this.nbits >= 8) {
      this.bytes.push(this.acc & 0xff);
      this.acc >>>= 8;
      this.nbits -= 8;
    }
  }

  /** Write a Huffman code (given in canonical, most-significant-first order). */
  writeCode(code: number, count: number): void {
    let rev = 0;
    for (let i = 0; i < count; i++) rev = (rev << 1) | ((code >>> i) & 1);
    this.writeBits(rev, count);
  }

  finish(): Uint8Array {
    if (this.nbits > 0) {
      this.bytes.push(this.acc & 0xff);
      this.acc = 0;
      this.nbits = 0;
    }
    return Uint8Array.from(this.bytes);
  }
}

// ---- length-limited Huffman code lengths from frequencies (zlib's overflow repair, then longest-first assign) ----

/**
 * Code lengths (at most `limit` bits) for symbols with the given frequencies, by the package-merge algorithm:
 * optimal for the length limit. Every symbol with freq > 0 gets a length; symbols with freq 0 get 0. The result
 * is verified against the Kraft equality before it is trusted; on any inconsistency a flat assignment (lengths
 * differing by at most one, Kraft-exact by construction) is used instead.
 */
export function codeLengths(freq: ArrayLike<number>, limit: number): Int32Array {
  const n = freq.length;
  const lengths = new Int32Array(n);
  const used: number[] = [];
  for (let i = 0; i < n; i++) if (freq[i] > 0) used.push(i);
  if (used.length === 0) return lengths;
  if (used.length === 1) {
    lengths[used[0]] = 1;
    return lengths;
  }
  const m = used.length;
  // Package-merge: leaves sorted by weight; each round packages consecutive pairs and merges back with the
  // leaves; after `limit` rounds, a symbol's length is how many of the first 2m-2 items contain it.
  interface Item {
    w: number;
    members: number[]; // indices into `used`
  }
  const leaves: Item[] = used
    .map((s, i) => ({ w: freq[s], members: [i] }))
    .sort((a, b) => a.w - b.w);
  let list: Item[] = leaves;
  for (let round = 0; round < limit; round++) {
    const packaged: Item[] = [];
    for (let i = 0; i + 1 < list.length; i += 2) {
      packaged.push({ w: list[i].w + list[i + 1].w, members: [...list[i].members, ...list[i + 1].members] });
    }
    const merged: Item[] = [];
    let a = 0;
    let b = 0;
    while (a < leaves.length || b < packaged.length) {
      if (b >= packaged.length || (a < leaves.length && leaves[a].w <= packaged[b].w)) merged.push(leaves[a++]);
      else merged.push(packaged[b++]);
    }
    list = merged;
  }
  const counts = new Int32Array(m);
  const take = Math.min(list.length, 2 * m - 2);
  for (let i = 0; i < take; i++) {
    for (const member of list[i].members) counts[member]++;
  }
  for (let i = 0; i < m; i++) lengths[used[i]] = counts[i];
  // Verify: every used symbol coded, no length over the limit, Kraft sum exactly 1 (in units of 2^-limit).
  let kraft = 0;
  let ok = true;
  for (const s of used) {
    const l = lengths[s];
    if (l < 1 || l > limit) ok = false;
    else kraft += 1 << (limit - l);
  }
  if (!ok || kraft !== 1 << limit) {
    // Flat fallback: lengths k-1 (for x symbols) and k (for the rest), x = 2^k - m, k = ceil(log2 m).
    let k = 0;
    while ((1 << k) < m) k++;
    const x = (1 << k) - m;
    const byFreq = [...used].sort((a, b) => freq[b] - freq[a] || a - b);
    byFreq.forEach((s, i) => {
      lengths[s] = i < x ? k - 1 : k;
    });
    if (k === 0) lengths[used[0]] = 1;
  }
  return lengths;
}

/** Canonical deflate codes for a set of code lengths: returns [codes, maxBits]. */
function canonicalCodes(lengths: ArrayLike<number>): Int32Array {
  const codes = new Int32Array(lengths.length);
  const blCount = new Int32Array(16);
  for (let i = 0; i < lengths.length; i++) if (lengths[i] > 0) blCount[lengths[i]]++;
  const next = new Int32Array(16);
  let code = 0;
  for (let b = 1; b < 16; b++) {
    code = (code + blCount[b - 1]) << 1;
    next[b] = code;
  }
  for (let s = 0; s < lengths.length; s++) {
    if (lengths[s] > 0) codes[s] = next[lengths[s]]++;
  }
  return codes;
}

// ---- match finding ----

const HASH_BITS = 15;
const HASH_SIZE = 1 << HASH_BITS;

function hash3(data: Uint8Array, i: number): number {
  return (((data[i] << 16) ^ (data[i + 1] << 8) ^ data[i + 2]) * 0x9e3779b1 >>> (32 - HASH_BITS)) & (HASH_SIZE - 1);
}

interface Candidates {
  len1: Uint16Array;
  dist1: Uint16Array;
  len2: Uint16Array;
  dist2: Uint16Array;
  len3: Uint16Array;
  dist3: Uint16Array;
}

/**
 * Scan the data once, recording up to three match candidates (distinct distances, longest first) per position.
 * Every position is inserted into the hash chains as the scan passes it, so candidates never depend on a parse.
 * The chain is walked 192 deep with no early stop: measured on the practice set, the deeper walk and the
 * third candidate are worth far more per second than any other use of the time they take.
 */
function scanCandidates(data: Uint8Array): Candidates {
  const n = data.length;
  const len1 = new Uint16Array(n);
  const dist1 = new Uint16Array(n);
  const len2 = new Uint16Array(n);
  const dist2 = new Uint16Array(n);
  const len3 = new Uint16Array(n);
  const dist3 = new Uint16Array(n);
  const head = new Int32Array(HASH_SIZE).fill(-1);
  const prev = new Int32Array(n).fill(-1);
  for (let i = 0; i < n; i++) {
    if (i + 2 < n) {
      const h = hash3(data, i);
      let cand = head[h];
      let best = 0;
      let bestDist = 0;
      let second = 0;
      let secondDist = 0;
      let third = 0;
      let thirdDist = 0;
      let chain = 0;
      const maxLen = Math.min(258, n - i);
      while (cand >= 0 && i - cand <= 32768 && chain < 192) {
        chain++;
        // Cheap rejection: a match here must beat `best` to matter, so first compare the byte at offset best.
        if (best === 0 || data[cand + best] === data[i + best]) {
          let l = 0;
          while (l < maxLen && data[cand + l] === data[i + l]) l++;
          if (l >= 3) {
            const d = i - cand;
            if (l > best) {
              third = second;
              thirdDist = secondDist;
              second = best;
              secondDist = bestDist;
              best = l;
              bestDist = d;
              if (best >= maxLen) break;
            } else if (l > second && d !== bestDist) {
              third = second;
              thirdDist = secondDist;
              second = l;
              secondDist = d;
            } else if (l > third && d !== bestDist && d !== secondDist) {
              third = l;
              thirdDist = d;
            }
          }
        }
        cand = prev[cand];
      }
      if (best >= 3) {
        len1[i] = best;
        dist1[i] = bestDist;
        if (second >= 3) {
          len2[i] = second;
          dist2[i] = secondDist;
        }
        if (third >= 3) {
          len3[i] = third;
          dist3[i] = thirdDist;
        }
      }
      prev[i] = head[h];
      head[h] = i;
    }
  }
  return { len1, dist1, len2, dist2, len3, dist3 };
}

// ---- tokens ----

interface Token {
  /** Literal byte when dist is 0; otherwise a match of `len` at distance `dist`. */
  len: number;
  dist: number;
  lit: number;
}

/** A lazy parse over the candidates, used to gather a block's symbol statistics. */
function lazyTokens(data: Uint8Array, cand: Candidates, start: number, end: number): Token[] {
  const tokens: Token[] = [];
  let i = start;
  while (i < end) {
    const l1 = cand.len1[i];
    if (l1 >= 3 && i + 1 < end) {
      const l2 = i + 1 < end ? cand.len1[i + 1] : 0;
      if (l2 > l1) {
        tokens.push({ len: 1, dist: 0, lit: data[i] });
        i++;
        continue;
      }
      const len = Math.min(l1, end - i);
      tokens.push({ len, dist: cand.dist1[i], lit: 0 });
      i += len;
    } else {
      tokens.push({ len: 1, dist: 0, lit: data[i] });
      i++;
    }
  }
  return tokens;
}

/**
 * Symbol frequencies of a token list. With `epsilon` set, every symbol also gets a count of 1: that is the
 * cost model's table, so the optimal parse can price any symbol it might choose. Without it, the counts are
 * the block's true ones, which is what the emitted Huffman table is built from (an epsilon there would force
 * the header to describe hundreds of symbols the block never uses).
 */
function tokenStats(tokens: Token[], epsilon: boolean): { litFreq: Float64Array; distFreq: Float64Array } {
  const litFreq = new Float64Array(286).fill(epsilon ? 1 : 0);
  const distFreq = new Float64Array(30).fill(epsilon ? 1 : 0);
  for (const t of tokens) {
    if (t.dist === 0) litFreq[t.lit]++;
    else {
      litFreq[257 + LEN_SYM[t.len]]++;
      distFreq[DIST_SYM[t.dist]]++;
    }
  }
  return { litFreq, distFreq };
}

// ---- optimal parse of one block ----

/**
 * Shortest-path parse of data[start, end) under the block's cost model (bit costs scaled by 256). Returns the
 * token list. Candidate lengths tried per distance: every length up to 24, every length-code boundary above
 * that, and the longest — enough choice points for the path to bend without an exhaustive fan-out.
 */
function optimalTokens(
  data: Uint8Array,
  cand: Candidates,
  start: number,
  end: number,
  litCost: Int32Array,
  lenCost: Int32Array,
  distCost: Int32Array,
): Token[] {
  const n = end - start;
  const dp = new Float64Array(n + 1).fill(Infinity);
  const back = new Int32Array(n + 1).fill(-1);
  const backDist = new Uint16Array(n + 1);
  dp[0] = 0;
  // lenPart[l]: bits (x256) of the length symbol for l plus its extra bits, precomputed so the inner loop
  // prices a (length, distance) pair with one lookup and two adds.
  const lenPart = new Int32Array(259);
  for (let l = 3; l <= 258; l++) lenPart[l] = lenCost[LEN_SYM[l]] + LEN_EXT[l] * 256;
  for (let i = 0; i < n; i++) {
    const base = dp[i];
    if (base === Infinity) continue;
    const pos = start + i;
    // Literal step.
    const lc = base + litCost[data[pos]];
    if (lc < dp[i + 1]) {
      dp[i + 1] = lc;
      back[i + 1] = i;
      backDist[i + 1] = 0;
    }
    // Match steps from up to three candidates.
    for (let c = 0; c < 3; c++) {
      const maxLen = c === 0 ? cand.len1[pos] : c === 1 ? cand.len2[pos] : cand.len3[pos];
      if (maxLen < 3) continue;
      const dist = c === 0 ? cand.dist1[pos] : c === 1 ? cand.dist2[pos] : cand.dist3[pos];
      const cap = Math.min(maxLen, n - i);
      if (cap < 3) continue;
      const dPart = distCost[DIST_SYM[dist]] + DIST_EXT[dist] * 256;
      const tryLen = (l: number) => {
        const cost = base + lenPart[l] + dPart;
        if (cost < dp[i + l]) {
          dp[i + l] = cost;
          back[i + l] = i;
          backDist[i + l] = dist;
        }
      };
      const small = Math.min(cap, 24);
      for (let l = 3; l <= small; l++) tryLen(l);
      for (let s = 0; s < 29; s++) {
        const b = LEN_BASE[s];
        if (b > 24 && b <= cap) tryLen(b);
      }
      if (cap > 24) tryLen(cap);
    }
  }
  const tokens: Token[] = [];
  let at = n;
  while (at > 0) {
    const from = back[at];
    const dist = backDist[at];
    const len = at - from;
    if (dist === 0) tokens.push({ len: 1, dist: 0, lit: data[start + from] });
    else tokens.push({ len, dist, lit: 0 });
    at = from;
  }
  tokens.reverse();
  return tokens;
}

// ---- block emission ----

const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
const FIXED_LIT = (() => {
  const l = new Int32Array(288);
  for (let i = 0; i < 288; i++) l[i] = i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8;
  return l;
})();
const FIXED_DIST = new Int32Array(32).fill(5);

interface RleItem {
  sym: number;
  extra: number;
  extraBits: number;
}

/** Run-length encode a code-length sequence (litlen lengths followed by dist lengths) for a dynamic header. */
function rleLengths(seq: ArrayLike<number>): RleItem[] {
  const items: RleItem[] = [];
  let i = 0;
  while (i < seq.length) {
    const v = seq[i];
    let run = 1;
    while (i + run < seq.length && seq[i + run] === v) run++;
    if (v === 0) {
      let left = run;
      while (left >= 11) {
        const take = Math.min(left, 138);
        items.push({ sym: 18, extra: take - 11, extraBits: 7 });
        left -= take;
      }
      if (left >= 3) {
        items.push({ sym: 17, extra: left - 3, extraBits: 3 });
        left = 0;
      }
      while (left > 0) {
        items.push({ sym: 0, extra: 0, extraBits: 0 });
        left--;
      }
    } else {
      items.push({ sym: v, extra: 0, extraBits: 0 });
      let left = run - 1;
      while (left >= 3) {
        const take = Math.min(left, 6);
        items.push({ sym: 16, extra: take - 3, extraBits: 2 });
        left -= take;
      }
      while (left > 0) {
        items.push({ sym: v, extra: 0, extraBits: 0 });
        left--;
      }
    }
    i += run;
  }
  return items;
}

/** Exact bit cost of writing tokens with the given code lengths (excluding any block header). */
function tokenBits(tokens: Token[], litLen: ArrayLike<number>, distLen: ArrayLike<number>): number {
  let bits = 0;
  for (const t of tokens) {
    if (t.dist === 0) bits += litLen[t.lit];
    else {
      bits += litLen[257 + LEN_SYM[t.len]] + LEN_EXT[t.len] + distLen[DIST_SYM[t.dist]] + DIST_EXT[t.dist];
    }
  }
  bits += litLen[256];
  return bits;
}

/** Write one block (BFINAL flag `last`) holding tokens, choosing the cheaper of dynamic and fixed tables. */
function writeBlock(w: BitWriter, tokens: Token[], litFreq: Float64Array, distFreq: Float64Array, last: boolean): void {
  const litLenFull = codeLengths(litFreq, 15);
  const distLenFull = codeLengths(distFreq, 15);
  // Trim trailing zero lengths, keeping at least the minimum table sizes deflate requires.
  let hlit = 286;
  while (hlit > 257 && litLenFull[hlit - 1] === 0) hlit--;
  let hdist = 30;
  while (hdist > 1 && distLenFull[hdist - 1] === 0) hdist--;
  const litLen = litLenFull.subarray(0, Math.max(hlit, 257));
  const distLen = distLenFull.subarray(0, Math.max(hdist, 1));
  // The dynamic header's own price: RLE of the length sequence, its code-length code, and the header fields.
  const seq: number[] = [];
  for (let i = 0; i < litLen.length; i++) seq.push(litLen[i]);
  for (let i = 0; i < distLen.length; i++) seq.push(distLen[i]);
  const rle = rleLengths(seq);
  const clFreq = new Float64Array(19);
  for (const it of rle) clFreq[it.sym]++;
  const clLen = codeLengths(clFreq, 7);
  let hclen = 19;
  while (hclen > 4 && clLen[CL_ORDER[hclen - 1]] === 0) hclen--;
  let headerBits = 3 + 5 + 5 + 4 + hclen * 3;
  for (const it of rle) headerBits += clLen[it.sym] + it.extraBits;
  const dynBits = headerBits + tokenBits(tokens, litLen, distLen);
  const fixBits = 3 + tokenBits(tokens, FIXED_LIT, FIXED_DIST);

  w.writeBits(last ? 1 : 0, 1);
  if (dynBits <= fixBits) {
    w.writeBits(2, 2); // dynamic Huffman
    w.writeBits(litLen.length - 257, 5);
    w.writeBits(distLen.length - 1, 5);
    w.writeBits(hclen - 4, 4);
    const clCodes = canonicalCodes(clLen);
    for (let i = 0; i < hclen; i++) w.writeBits(clLen[CL_ORDER[i]], 3);
    for (const it of rle) {
      w.writeCode(clCodes[it.sym], clLen[it.sym]);
      if (it.extraBits > 0) w.writeBits(it.extra, it.extraBits);
    }
    writeTokens(w, tokens, canonicalCodes(litLenFull), litLenFull, canonicalCodes(distLenFull), distLenFull);
  } else {
    w.writeBits(1, 2); // fixed Huffman
    writeTokens(w, tokens, canonicalCodes(FIXED_LIT), FIXED_LIT, canonicalCodes(FIXED_DIST), FIXED_DIST);
  }
}

function writeTokens(
  w: BitWriter,
  tokens: Token[],
  litCodes: Int32Array,
  litLen: ArrayLike<number>,
  distCodes: Int32Array,
  distLen: ArrayLike<number>,
): void {
  for (const t of tokens) {
    if (t.dist === 0) {
      w.writeCode(litCodes[t.lit], litLen[t.lit]);
    } else {
      const ls = 257 + LEN_SYM[t.len];
      w.writeCode(litCodes[ls], litLen[ls]);
      if (LEN_EXT[t.len] > 0) w.writeBits(t.len - LEN_BASE[LEN_SYM[t.len]], LEN_EXT[t.len]);
      const ds = DIST_SYM[t.dist];
      w.writeCode(distCodes[ds], distLen[ds]);
      if (DIST_EXT[t.dist] > 0) w.writeBits(t.dist - DIST_BASE[ds], DIST_EXT[t.dist]);
    }
  }
  w.writeCode(litCodes[256], litLen[256]);
}

interface ParsedBlock {
  tokens: Token[];
  litFreq: Float64Array;
  distFreq: Float64Array;
}

/**
 * Parse one block: optimal parse under a cost model built from a lazy parse, then refinement rounds —
 * rebuild the cost model from the optimal parse's own token statistics and parse again, keeping whichever
 * parse writes fewer bytes under its own true table. The first model is only an estimate of the block's
 * symbol prices; later parses are priced by something much closer to the truth.
 */
function parseBlock(data: Uint8Array, cand: Candidates, start: number, end: number, rounds: number): ParsedBlock {
  let stats = tokenStats(lazyTokens(data, cand, start, end), true);
  let best: (ParsedBlock & { size: number }) | null = null;
  for (let round = 0; round < rounds; round++) {
    const litLen = codeLengths(stats.litFreq, 15);
    const distLen = codeLengths(stats.distFreq, 15);
    const litCost = new Int32Array(286);
    for (let i = 0; i < 286; i++) litCost[i] = litLen[i] * 256;
    const lenCost = new Int32Array(29);
    for (let i = 0; i < 29; i++) lenCost[i] = litLen[257 + i] * 256;
    const distCost = new Int32Array(30);
    for (let i = 0; i < 30; i++) distCost[i] = distLen[i] * 256;
    const tokens = end === start ? [] : optimalTokens(data, cand, start, end, litCost, lenCost, distCost);
    // The emitted table is built from the true frequencies of the tokens that will actually be written.
    const real = tokenStats(tokens, false);
    real.litFreq[256] = 1;
    if (tokens.length > 0 && real.distFreq.every((f) => f === 0)) real.distFreq[0] = 1; // a table needs one dist code
    const probe = new BitWriter();
    writeBlock(probe, tokens, real.litFreq, real.distFreq, false);
    const size = probe.finish().length;
    if (best === null || size < best.size) best = { tokens, litFreq: real.litFreq, distFreq: real.distFreq, size };
    stats = tokenStats(tokens, true);
  }
  return best!;
}

/**
 * Compress data into a complete zlib stream with the optimal-parse deflater. Deterministic: the output is a
 * function of the input bytes and blockSize alone.
 *
 * blockSize is the caller's adaptivity choice: small blocks re-fit the Huffman tables often, which pays on
 * noisy, non-stationary data (and, the DP arrays being cache-sized, also runs faster); large blocks amortise
 * the table headers and keep the full context, which pays on structured data.
 */
export function deflateOptimal(data: Uint8Array, blockSize: number): Uint8Array {
  const w = new BitWriter();
  const cand = scanCandidates(data);
  // Refinement rounds buy about a percent on smaller streams, and a third round still pays there; on
  // multi-megabyte ones the single parse keeps the whole set's running time in budget. The split is a
  // function of the data size alone.
  const rounds = data.length <= 2_000_000 ? 3 : 1;
  const blocks: ParsedBlock[] = [];
  for (let start = 0; start < Math.max(data.length, 1); start += blockSize) {
    const end = Math.min(data.length, start + blockSize);
    blocks.push(parseBlock(data, cand, start, end, rounds));
  }
  blocks.forEach((b, i) => writeBlock(w, b.tokens, b.litFreq, b.distFreq, i === blocks.length - 1));
  const body = w.finish();
  const out = new Uint8Array(2 + body.length + 4);
  out[0] = 0x78;
  out[1] = 0xda;
  out.set(body, 2);
  const adler = adler32(data);
  out[out.length - 4] = (adler >>> 24) & 0xff;
  out[out.length - 3] = (adler >>> 16) & 0xff;
  out[out.length - 2] = (adler >>> 8) & 0xff;
  out[out.length - 1] = adler & 0xff;
  return out;
}
