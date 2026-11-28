// png-squeeze: write each screenshot of the set again as the smallest lossless PNG we can manage.
//
// For every instance under the input directory we decode the stored PNG to its RGBA pixels, then search the
// space of lossless writings: every colour form that can hold the image exactly (palette orders including a
// similarity chain, grey, grey+alpha, RGB, RGBA, a tRNS colour key) screened under several per-row filter
// heuristics at zlib level 6, a brute-force per-row filter variant of the leading form on 1-byte-per-pixel
// forms (where it sometimes wins big), and finally our own optimal-parse deflater (src/deflate.ts) on the
// leader's filtered data — verified by re-inflating it, and never allowed to lose to the level-6 stream the
// screen already had. The smallest complete file wins. The search is bounded by the data alone — never by
// the clock — so two runs on the same set write byte-identical answers. The time budget is spent where
// measurement says it buys the most: a 192-deep hash chain with no early stop, three match candidates per
// position, a third cost-model refinement round on smaller streams, and the pairs filter heuristic back in
// the screen — while the searches that cost more than they earned (challenger parses of runner-up forms,
// brute-force filtering of multi-byte forms) stay dropped. The whole set measures about 36 s on one local
// core, inside the 60-second wall with margin: the first submission timed out on the server, so the slack
// is deliberate, not accidental.
//
// Local run on the practice set:
//   mkdir -p out && MAKEFUN_INPUT_DIR=<kit>/practice/input MAKEFUN_OUTPUT_DIR=out node main.ts

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { deflateSync, inflateSync } from 'node:zlib';
import { decodePng, toRgba } from './src/png.ts';
import {
  analyse,
  chunkOverhead,
  formsOf,
  pngOfCandidate,
  screenForms,
  screenOne,
  type Candidate,
} from './src/optimize.ts';
import { deflateOptimal } from './src/deflate.ts';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

/**
 * Our optimal-parse deflater's stream for a candidate, but only when it provably round-trips: the stream is
 * inflated back and compared byte for byte, and any surprise (a throw, a mismatch) returns null so the caller
 * falls back to other streams. A compressor bug must never become a wrong answer.
 *
 * The block size follows the candidate's screen ratio: above a tenth of the raw size the data is noisy and
 * non-stationary, where small blocks (fresh Huffman tables, cache-sized parse arrays) win; below it the data
 * is structured and large blocks win.
 */
function ownStream(cand: Candidate): Uint8Array | null {
  const blockSize = cand.stream.length > cand.data.length / 10 ? 150_000 : 600_000;
  try {
    const stream = deflateOptimal(cand.data, blockSize);
    const back = inflateSync(stream);
    if (back.length !== cand.data.length) return null;
    for (let i = 0; i < cand.data.length; i++) if (back[i] !== cand.data[i]) return null;
    return stream;
  } catch {
    return null;
  }
}

/** Squeeze one screenshot's RGBA pixels into the smallest PNG we find. */
export function squeeze(rgba: Uint8Array, width: number, height: number): Uint8Array {
  const an = analyse(rgba);
  const forms = formsOf(rgba, an);
  const leaders = screenForms(forms, width, height, 3);
  // One more variant of the leading form: brute-force per-row filtering. It joins the leaders only if its
  // level-6 size earns a place among them.
  // Brute per-row filtering only pays on 1-byte-per-pixel forms (palette/grey), where it sometimes wins
  // big; on multi-byte forms it costs 720 rows x 5 trial deflations and almost never beats the leader.
  if (leaders[0].form.bpp === 1) {
    const brute = screenOne(leaders[0].form, width, height, 'brute');
    if (brute.bytes < leaders[leaders.length - 1].bytes) {
      leaders[leaders.length - 1] = brute;
      leaders.sort((x, y) => x.bytes - y.bytes);
    }
  }
  // The custom deflater runs on the leader only. A challenger parse costs a full optimal parse and
  // almost never wins (level-6 ranking is only a proxy, but the leader's lead survives the re-weighing in
  // practice); the saved time is what keeps the whole set inside the 60-second wall on a single slow CPU.
  // Each result is weighed against the candidate's own level-6 screen stream, so a bad day for the
  // hand-rolled parser can never produce a file worse than the screen already had.
  let best: Candidate | null = null;
  for (let i = 0; i < leaders.length; i++) {
    if (i > 0) continue; // leader only
    let cand = leaders[i];
    const own = ownStream(cand);
    if (own !== null) {
      const bytes = own.length + chunkOverhead(cand.form);
      if (bytes < cand.bytes) cand = { ...cand, stream: own, bytes };
    }
    if (best === null || cand.bytes < best.bytes) best = cand;
  }
  // Last safety net: zlib at full strength on the winner's data. The custom deflater beats it on every
  // shape we have measured, but an unseen shape where it has a bad day must still never lose to plain zlib.
  const winner = best!;
  const net = deflateSync(winner.data, { level: 9, memLevel: 9 });
  const netBytes = net.length + chunkOverhead(winner.form);
  const final = netBytes < winner.bytes ? { ...winner, stream: new Uint8Array(net.buffer, net.byteOffset, net.length), bytes: netBytes } : winner;
  return pngOfCandidate(width, height, final);
}

for (const id of readdirSync(INPUT_DIR).sort()) {
  const stored = new Uint8Array(readFileSync(join(INPUT_DIR, id, 'image.png')));
  const decoded = decodePng(stored);
  const rgba = toRgba(decoded);
  const png = squeeze(rgba, decoded.width, decoded.height);
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'image.png'), png);
}
