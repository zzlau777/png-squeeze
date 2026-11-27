// PNG codec for png-squeeze: chunk IO, CRC-32, a decoder for 8-bit non-interlaced PNGs of every colour type the
// contest allows, the five PNG row filters in both directions, and a writer that emits only the chunks the
// contest's checker reads (IHDR, PLTE, tRNS, IDAT, IEND). Written from the PNG specification (ISO/IEC 15948).

const CRC_TABLE = (() => {
  const t = new Int32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c;
  }
  return t;
})();

/** CRC-32 (ISO 3309) of bytes[start, end). */
export function crc32(bytes: Uint8Array, start = 0, end = bytes.length): number {
  let c = -1;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}

/** Adler-32 (RFC 1950) of bytes. */
export function adler32(bytes: Uint8Array): number {
  let a = 1;
  let b = 0;
  for (let i = 0; i < bytes.length; ) {
    const end = Math.min(bytes.length, i + 5552);
    for (; i < end; i++) {
      a += bytes[i];
      b += a;
    }
    a %= 65521;
    b %= 65521;
  }
  return ((b << 16) | a) >>> 0;
}

/** Samples per pixel by colour type at bit depth 8. */
export const CHANNELS: Record<number, number> = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };

export interface DecodedPng {
  width: number;
  height: number;
  colourType: number;
  /** Raw samples, height rows of width x channels bytes, filters removed. */
  samples: Uint8Array;
  plte: Uint8Array | null;
  trns: Uint8Array | null;
}

/** Undo the filter of one row into `out` (the row's samples). prev is the previous row's samples or null. */
export function unfilterRow(type: number, row: Uint8Array, prev: Uint8Array | null, bpp: number, out: Uint8Array): void {
  if (type === 0) {
    out.set(row);
    return;
  }
  for (let i = 0; i < row.length; i++) {
    const a = i >= bpp ? out[i - bpp] : 0;
    const b = prev !== null ? prev[i] : 0;
    const c = prev !== null && i >= bpp ? prev[i - bpp] : 0;
    let v = row[i];
    if (type === 1) v += a;
    else if (type === 2) v += b;
    else if (type === 3) v += (a + b) >> 1;
    else {
      const p = a + b - c;
      const pa = Math.abs(p - a);
      const pb = Math.abs(p - b);
      const pc = Math.abs(p - c);
      v += pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
    }
    out[i] = v & 0xff;
  }
}

/** Apply filter `type` to `cur` (previous row `prev`, bytes per pixel `bpp`), writing samples into `out`. */
export function filterRow(type: number, cur: Uint8Array, prev: Uint8Array | null, bpp: number, out: Uint8Array): void {
  if (type === 0) {
    out.set(cur);
    return;
  }
  for (let i = 0; i < cur.length; i++) {
    const a = i >= bpp ? cur[i - bpp] : 0;
    const b = prev !== null ? prev[i] : 0;
    const c = prev !== null && i >= bpp ? prev[i - bpp] : 0;
    let pred = 0;
    if (type === 1) pred = a;
    else if (type === 2) pred = b;
    else if (type === 3) pred = (a + b) >> 1;
    else {
      const p = a + b - c;
      const pa = Math.abs(p - a);
      const pb = Math.abs(p - b);
      const pc = Math.abs(p - c);
      pred = pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
    }
    out[i] = (cur[i] - pred) & 0xff;
  }
}

import { inflateSync } from 'node:zlib';

/** Decode a PNG the contest accepts (bit depth 8, non-interlaced) into its samples, palette and tRNS. */
export function decodePng(bytes: Uint8Array): DecodedPng {
  if (bytes.length < 8) throw new Error('short file');
  for (let i = 0; i < 8; i++) if (bytes[i] !== [137, 80, 78, 71, 13, 10, 26, 10][i]) throw new Error('bad signature');
  let pos = 8;
  let width = 0;
  let height = 0;
  let colourType = -1;
  let plte: Uint8Array | null = null;
  let trns: Uint8Array | null = null;
  const idat: Uint8Array[] = [];
  while (pos + 8 <= bytes.length) {
    const len = ((bytes[pos] << 24) | (bytes[pos + 1] << 16) | (bytes[pos + 2] << 8) | bytes[pos + 3]) >>> 0;
    const type = String.fromCharCode(bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]);
    const data = bytes.subarray(pos + 8, pos + 8 + len);
    if (type === 'IHDR') {
      width = ((data[0] << 24) | (data[1] << 16) | (data[2] << 8) | data[3]) >>> 0;
      height = ((data[4] << 24) | (data[5] << 16) | (data[6] << 8) | data[7]) >>> 0;
      if (data[8] !== 8) throw new Error('bit depth not 8');
      colourType = data[9];
      if (data[12] !== 0) throw new Error('interlaced');
    } else if (type === 'PLTE') plte = new Uint8Array(data);
    else if (type === 'tRNS') trns = new Uint8Array(data);
    else if (type === 'IDAT') idat.push(new Uint8Array(data));
    else if (type === 'IEND') break;
    pos += 12 + len;
  }
  if (colourType < 0) throw new Error('no IHDR');
  const channels = CHANNELS[colourType];
  const stride = width * channels;
  const raw = inflateSync(Buffer.concat(idat.map((d) => Buffer.from(d))));
  if (raw.length !== height * (stride + 1)) throw new Error('inflated size mismatch');
  const samples = new Uint8Array(height * stride);
  const row = new Uint8Array(stride);
  let prev: Uint8Array | null = null;
  for (let y = 0; y < height; y++) {
    const at = y * (stride + 1);
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    unfilterRow(raw[at], raw.subarray(at + 1, at + 1 + stride), prev, channels, row);
    cur.set(row);
    prev = cur;
  }
  return { width, height, colourType, samples, plte, trns };
}

/** Expand decoded samples of any colour type to RGBA bytes (the checker's notion of a pixel). */
export function toRgba(img: DecodedPng): Uint8Array {
  const { width, height, colourType, samples, plte, trns } = img;
  const n = width * height;
  const out = new Uint8Array(n * 4);
  if (colourType === 6) return samples.slice();
  for (let i = 0, s = 0, d = 0; i < n; i++, d += 4) {
    if (colourType === 0) {
      const g = samples[s++];
      out[d] = g;
      out[d + 1] = g;
      out[d + 2] = g;
      out[d + 3] = trns !== null && g === ((trns[0] << 8) | trns[1]) ? 0 : 255;
    } else if (colourType === 2) {
      const r = samples[s++];
      const g = samples[s++];
      const b = samples[s++];
      out[d] = r;
      out[d + 1] = g;
      out[d + 2] = b;
      out[d + 3] =
        trns !== null && r === ((trns[0] << 8) | trns[1]) && g === ((trns[2] << 8) | trns[3]) && b === ((trns[4] << 8) | trns[5])
          ? 0
          : 255;
    } else if (colourType === 3) {
      const idx = samples[s++];
      out[d] = plte![idx * 3];
      out[d + 1] = plte![idx * 3 + 1];
      out[d + 2] = plte![idx * 3 + 2];
      out[d + 3] = trns !== null && idx < trns.length ? trns[idx] : 255;
    } else {
      // colour type 4
      const g = samples[s++];
      const a = samples[s++];
      out[d] = g;
      out[d + 1] = g;
      out[d + 2] = g;
      out[d + 3] = a;
    }
  }
  return out;
}

function chunk(type: string, data: Uint8Array): Uint8Array {
  const out = new Uint8Array(12 + data.length);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, data.length);
  for (let i = 0; i < 4; i++) out[4 + i] = type.charCodeAt(i);
  out.set(data, 8);
  dv.setUint32(8 + data.length, crc32(out.subarray(4, 8 + data.length)));
  return out;
}

/** The IHDR chunk data for an 8-bit non-interlaced image of the given colour type. */
export function ihdrOf(width: number, height: number, colourType: number): Uint8Array {
  const out = new Uint8Array(13);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, width);
  dv.setUint32(4, height);
  out[8] = 8;
  out[9] = colourType;
  return out;
}

/** Assemble a whole PNG from chunks in order. */
export function pngOf(chunks: [string, Uint8Array][]): Uint8Array {
  const parts: Uint8Array[] = [Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10)];
  let total = 8;
  for (const [type, data] of chunks) {
    const c = chunk(type, data);
    parts.push(c);
    total += c.length;
  }
  const out = new Uint8Array(total);
  let at = 0;
  for (const p of parts) {
    out.set(p, at);
    at += p.length;
  }
  return out;
}
