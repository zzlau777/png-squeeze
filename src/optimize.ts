// The squeeze pipeline: analyse the RGBA screenshot, build every lossless form that can hold it (palette orders,
// grey, grey+alpha, RGB, RGBA, tRNS single-colour keying), filter each form's samples under several per-row
// heuristics, screen the results with zlib, and keep the smallest stream. The custom deflater in deflate.ts then
// gets its chance to beat the screen's winner on the same filtered data.

import { constants, deflateSync } from 'node:zlib';
import { filterRow, ihdrOf, pngOf } from './png.ts';

export interface Form {
  colourType: number;
  bpp: number;
  samples: Uint8Array;
  plte: Uint8Array | null;
  trns: Uint8Array | null;
}

export interface Analysis {
  opaque: boolean;
  grey: boolean;
  /** Distinct RGBA colours with counts, when the image holds at most 256 of them; else null. */
  colours: { r: number; g: number; b: number; a: number; count: number; first: number }[] | null;
}

const keyOf = (r: number, g: number, b: number, a: number): number => r * 16777216 + g * 65536 + b * 256 + a;

/** What the image holds: opacity, greyness, and its colour census when it is small enough to palette. */
export function analyse(rgba: Uint8Array): Analysis {
  const n = rgba.length >>> 2;
  let opaque = true;
  let grey = true;
  const counts = new Map<number, { count: number; first: number }>();
  let many = false;
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    const r = rgba[d];
    const g = rgba[d + 1];
    const b = rgba[d + 2];
    const a = rgba[d + 3];
    if (a !== 255) opaque = false;
    if (r !== g || r !== b) grey = false;
    if (!many) {
      const k = keyOf(r, g, b, a);
      const e = counts.get(k);
      if (e === undefined) {
        if (counts.size === 256) many = true;
        else counts.set(k, { count: 1, first: i });
      } else e.count++;
    }
  }
  let colours: Analysis['colours'] = null;
  if (!many) {
    colours = [...counts.entries()].map(([k, e]) => ({
      r: Math.floor(k / 16777216),
      g: Math.floor(k / 65536) % 256,
      b: Math.floor(k / 256) % 256,
      a: k % 256,
      count: e.count,
      first: e.first,
    }));
  }
  return { opaque, grey, colours };
}

/**
 * The single fully transparent colour the image may key by tRNS instead of an alpha channel: every pixel is
 * opaque or exactly that colour at alpha 0, and no opaque pixel shares its channels. Null when there is none.
 */
export function transparentKey(rgba: Uint8Array, grey: boolean): number | null {
  let key = -1;
  for (let d = 0; d < rgba.length; d += 4) {
    const a = rgba[d + 3];
    if (a === 255) continue;
    if (a !== 0) return null;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (key === -1) key = v;
    else if (key !== v) return null;
  }
  if (key === -1) return null;
  for (let d = 0; d < rgba.length; d += 4) {
    if (rgba[d + 3] !== 255) continue;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (v === key) return null;
  }
  return key;
}

/** The image's samples in colour type ct (0, 2, 4 or 6) from its RGBA bytes. */
export function samplesOf(rgba: Uint8Array, ct: number): Uint8Array {
  const n = rgba.length >>> 2;
  if (ct === 6) return rgba;
  const ch = ct === 0 ? 1 : ct === 4 ? 2 : 3;
  const out = new Uint8Array(n * ch);
  for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += ch) {
    if (ct === 0) out[s] = rgba[d];
    else if (ct === 4) {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 3];
    } else {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 1];
      out[s + 2] = rgba[d + 2];
    }
  }
  return out;
}

type PaletteOrder = 'count' | 'luminance' | 'first' | 'sim';
type Colour = NonNullable<Analysis['colours']>[number];

/**
 * The 'sim' entry order: a greedy nearest-neighbour chain through colour space, starting from the most used
 * opaque colour. Adjacent palette indices then hold similar colours, so the differences a Sub or Up filter
 * sees in the index stream stay small and the stream compresses better.
 */
function similarityOrder(colours: Colour[]): Colour[] {
  const dist = (x: Colour, y: Colour) => {
    const dr = x.r - y.r;
    const dg = x.g - y.g;
    const db = x.b - y.b;
    const da = x.a - y.a;
    return 2 * dr * dr + 4 * dg * dg + 3 * db * db + 2 * da * da;
  };
  const transparent = colours.filter((c) => c.a !== 255).sort((x, y) => x.a - y.a || y.count - x.count);
  const pool = new Set(colours.filter((c) => c.a === 255));
  const entries = [...transparent];
  if (pool.size > 0) {
    let last = [...pool].reduce((a, b) => (b.count > a.count ? b : a));
    entries.push(last);
    pool.delete(last);
    while (pool.size > 0) {
      let best: Colour | null = null;
      let bestDist = Infinity;
      for (const c of pool) {
        const d = dist(last, c);
        if (d < bestDist) {
          bestDist = d;
          best = c;
        }
      }
      last = best!;
      entries.push(last);
      pool.delete(last);
    }
  }
  return entries;
}

/**
 * A palette form in the given entry order. Entries with alpha below 255 always lead (tRNS is a prefix of the
 * palette), ordered among themselves by alpha then the same key as the rest.
 */
function paletteForm(rgba: Uint8Array, colours: NonNullable<Analysis['colours']>, order: PaletteOrder): Form {
  const lum = (c: { r: number; g: number; b: number }) => 299 * c.r + 587 * c.g + 114 * c.b;
  const keyFns: Record<Exclude<PaletteOrder, 'sim'>, (c: Colour) => number> = {
    count: (c) => -c.count,
    luminance: (c) => lum(c),
    first: (c) => c.first,
  };
  const entries =
    order === 'sim'
      ? similarityOrder(colours)
      : [...colours].sort((x, y) => {
          const tx = x.a === 255 ? 1 : 0;
          const ty = y.a === 255 ? 1 : 0;
          if (tx !== ty) return tx - ty;
          if (tx === 0 && x.a !== y.a) return x.a - y.a;
          return keyFns[order](x) - keyFns[order](y) || keyOf(x.r, x.g, x.b, x.a) - keyOf(y.r, y.g, y.b, y.a);
        });
  const index = new Map<number, number>(entries.map((c, i) => [keyOf(c.r, c.g, c.b, c.a), i]));
  const plte = new Uint8Array(entries.length * 3);
  let transparent = 0;
  entries.forEach((c, i) => {
    plte[i * 3] = c.r;
    plte[i * 3 + 1] = c.g;
    plte[i * 3 + 2] = c.b;
    if (c.a !== 255) transparent = i + 1;
  });
  const trns = transparent === 0 ? null : Uint8Array.from(entries.slice(0, transparent), (c) => c.a);
  const n = rgba.length >>> 2;
  const indices = new Uint8Array(n);
  for (let i = 0, d = 0; i < n; i++, d += 4) indices[i] = index.get(keyOf(rgba[d], rgba[d + 1], rgba[d + 2], rgba[d + 3]))!;
  return { colourType: 3, bpp: 1, samples: indices, plte, trns };
}

/** Every lossless form that can hold the image, cheapest shapes first. */
export function formsOf(rgba: Uint8Array, an: Analysis): Form[] {
  const forms: Form[] = [];
  if (an.colours !== null) {
    for (const order of ['count', 'luminance', 'first', 'sim'] as PaletteOrder[]) {
      forms.push(paletteForm(rgba, an.colours, order));
    }
    if (!an.grey) return forms;
  }
  const key = an.opaque ? null : transparentKey(rgba, an.grey);
  let ct: number;
  let trns: Uint8Array | null = null;
  if (an.grey) {
    ct = an.opaque || key !== null ? 0 : 4;
    if (key !== null) trns = Uint8Array.of(0, key);
  } else {
    ct = an.opaque || key !== null ? 2 : 6;
    if (key !== null) trns = Uint8Array.of(0, key >>> 16, 0, (key >>> 8) & 0xff, 0, key & 0xff);
  }
  const bpp = { 0: 1, 2: 3, 4: 2, 6: 4 }[ct]!;
  forms.push({ colourType: ct, bpp, samples: samplesOf(rgba, ct), plte: null, trns });
  return forms;
}

// ---- per-row filter heuristics ----

const LOG2 = new Float64Array(8192);
for (let i = 1; i < LOG2.length; i++) LOG2[i] = Math.log2(i);

/** Sum of |signed byte| over a filtered row: the PNG specification's minimum-sum heuristic cost. */
function signedSum(row: Uint8Array): number {
  let s = 0;
  for (let i = 0; i < row.length; i++) {
    const v = row[i];
    s += v < 128 ? v : 256 - v;
  }
  return s;
}

/** Order-0 entropy of a filtered row in bits, from its own byte histogram: the minimum-entropy cost. */
function entropyCost(row: Uint8Array, hist: Int32Array): number {
  hist.fill(0);
  for (let i = 0; i < row.length; i++) hist[row[i]]++;
  let cost = 0;
  for (let b = 0; b < 256; b++) {
    const c = hist[b];
    if (c !== 0) cost -= c * (LOG2[c] - LOG2[row.length]);
  }
  return cost;
}

/** Distinct adjacent byte pairs in a filtered row: the fewest-pairs cost (more pairs, worse compression). */
function pairsCost(row: Uint8Array, seen: Int32Array, stamp: number): number {
  let n = 0;
  for (let i = 1; i < row.length; i++) {
    const pair = (row[i - 1] << 8) | row[i];
    if (seen[pair] !== stamp) {
      seen[pair] = stamp;
      n++;
    }
  }
  return n;
}

export type FilterChoice = number | 'minsum' | 'entropy' | 'pairs' | 'brute';

/**
 * The 'brute' per-row choice: trial-deflate every version of the row (with the tail of the output so far as
 * the dictionary, as a continuing stream would see it) and keep the version that actually compresses
 * smallest. This is the most faithful per-row cost there is, at the price of five small deflations per row,
 * so the caller applies it to one leading form only.
 */
function bruteFiltered(samples: Uint8Array, width: number, height: number, bpp: number): Uint8Array {
  const stride = width * bpp;
  const raw = new Uint8Array(height * (stride + 1));
  const trial = Array.from({ length: 5 }, () => new Uint8Array(stride));
  const probe = new Uint8Array(stride + 1);
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * (stride + 1);
    const dict = y === 0 ? undefined : raw.subarray(Math.max(0, at - 32768), at);
    let type = 0;
    let best = Infinity;
    for (let t = 0; t < 5; t++) {
      filterRow(t, cur, prev, bpp, trial[t]);
      let dup = false;
      for (let u = 0; u < t && !dup; u++) {
        dup = true;
        for (let i = 0; i < stride; i++) {
          if (trial[t][i] !== trial[u][i]) {
            dup = false;
            break;
          }
        }
      }
      if (dup) continue;
      probe[0] = t;
      probe.set(trial[t], 1);
      const size = deflateSync(probe, { level: 6, dictionary: dict }).length;
      if (size < best) {
        best = size;
        type = t;
      }
    }
    raw[at] = type;
    raw.set(trial[type], at + 1);
  }
  return raw;
}

/**
 * The filtered scanline data of samples (height rows of width x bpp) under a filter choice: a fixed filter type
 * for every row, or a per-row heuristic ('minsum', 'entropy', 'pairs'), the lower filter type winning a tie.
 * 'brute' instead picks each row by trial compression.
 */
export function filteredSamples(
  samples: Uint8Array,
  width: number,
  height: number,
  bpp: number,
  choice: FilterChoice,
): Uint8Array {
  if (choice === 'brute') return bruteFiltered(samples, width, height, bpp);
  const stride = width * bpp;
  const raw = new Uint8Array(height * (stride + 1));
  const trial = Array.from({ length: 5 }, () => new Uint8Array(stride));
  const hist = new Int32Array(256);
  const seen = new Int32Array(65536);
  let stamp = 0;
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * (stride + 1);
    if (typeof choice === 'number') {
      raw[at] = choice;
      filterRow(choice, cur, prev, bpp, raw.subarray(at + 1, at + 1 + stride));
      continue;
    }
    let type = 0;
    let best = Infinity;
    for (let t = 0; t < 5; t++) {
      filterRow(t, cur, prev, bpp, trial[t]);
      const cost =
        choice === 'minsum' ? signedSum(trial[t]) : choice === 'entropy' ? entropyCost(trial[t], hist) : pairsCost(trial[t], seen, ++stamp);
      if (cost < best) {
        best = cost;
        type = t;
      }
    }
    raw[at] = type;
    raw.set(trial[type], at + 1);
  }
  return raw;
}

/** The filter choices screened for a form of the given bytes-per-pixel. */
export function filterChoicesFor(bpp: number): FilterChoice[] {
  return bpp === 1 ? [0, 'minsum', 'entropy'] : [0, 2, 'minsum', 'entropy']; // 'pairs' never leads on multi-byte forms
}

const SCREEN6 = Object.freeze({ level: 6, memLevel: 8, strategy: constants.Z_DEFAULT_STRATEGY });

/** Bytes the form's PLTE and tRNS chunks add around the IDAT stream. */
export function chunkOverhead(form: Form): number {
  return (form.plte === null ? 0 : 12 + form.plte.length) + (form.trns === null ? 0 : 12 + form.trns.length);
}

export interface Candidate {
  form: Form;
  choice: FilterChoice;
  data: Uint8Array;
  /** The zlib stream chosen for data at screen time. */
  stream: Uint8Array;
  /** Stream bytes plus the form's chunk overhead. */
  bytes: number;
}

const toU8 = (b: Buffer): Uint8Array => new Uint8Array(b.buffer, b.byteOffset, b.length);

/**
 * Screen every (form, filter choice) at zlib level 6 and return the best few candidates by size, best first.
 * Screening is a ranking device only; the caller re-weighs the leaders at full strength.
 */
export function screenForms(forms: Form[], width: number, height: number, keep = 3): Candidate[] {
  const found: Candidate[] = [];
  for (const form of forms) {
    for (const choice of filterChoicesFor(form.bpp)) {
      const data = filteredSamples(form.samples, width, height, form.bpp, choice);
      const stream = toU8(deflateSync(data, SCREEN6));
      found.push({ form, choice, data, stream, bytes: stream.length + chunkOverhead(form) });
    }
  }
  found.sort((x, y) => x.bytes - y.bytes);
  return found.slice(0, keep);
}

/** Screen one extra (form, filter choice) the caller picked by hand, at the same level-6 setting as screenForms. */
export function screenOne(form: Form, width: number, height: number, choice: FilterChoice): Candidate {
  const data = filteredSamples(form.samples, width, height, form.bpp, choice);
  const stream = toU8(deflateSync(data, SCREEN6));
  return { form, choice, data, stream, bytes: stream.length + chunkOverhead(form) };
}



/** Assemble the final PNG for a candidate whose IDAT stream has been chosen. */
export function pngOfCandidate(width: number, height: number, cand: Candidate): Uint8Array {
  const chunks: [string, Uint8Array][] = [['IHDR', ihdrOf(width, height, cand.form.colourType)]];
  if (cand.form.plte !== null) chunks.push(['PLTE', cand.form.plte]);
  if (cand.form.trns !== null) chunks.push(['tRNS', cand.form.trns]);
  chunks.push(['IDAT', cand.stream]);
  chunks.push(['IEND', new Uint8Array(0)]);
  return pngOf(chunks);
}
