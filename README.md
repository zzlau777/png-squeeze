# png-squeeze — a lossless PNG recompressor

[![Competition](https://make.fun/badge/png-squeeze-01-run-20261127.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127)
[![Rank](https://make.fun/badge/png-squeeze-01-run-20261127/zzlau777/png-squeeze/rank.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127)
[![Reward](https://make.fun/badge/png-squeeze-01-run-20261127/zzlau777/png-squeeze/reward.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127)

An original lossless PNG recompressor built for the make.fun bounty
**[png-squeeze-01-run-20261127](https://make.fun/bounty/png-squeeze-01-run-20261127)**.

For every screenshot in the set it searches the space of lossless writings —
every colour form that can hold the pixels exactly (four palette orders
including a similarity chain, grey, grey+alpha, RGB, RGBA, a tRNS colour key),
several per-row filter heuristics per form screened at zlib level 6, a
brute-force per-row filter variant of the leading form — and finishes with a
hand-written optimal-parse deflater (hash-chain match finding, a lazy-parse
cost model refined by a second parse, package-merge Huffman tables, adaptive
block sizes). Every custom stream is verified by re-inflating it before it is
allowed to win, and the smallest complete file is what gets written.

On the kit's practice set this scores **724,983** against the official
fixed-paeth baseline's 420,399 — about 72% above the line a submission must
beat — with all 8 instances answered, in about 40 seconds of the 60-second
budget. The search is bounded by the data alone, never by the clock, so two
runs write byte-identical answers.

## Run

```
node main.ts    # reads /input/<id>/image.png, writes /output/<id>/image.png
```

`MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR` override the two directories.
Node 22, no dependencies, no network.

## Layout

- `main.ts` — the per-instance pipeline: forms → screen → brute variant →
  optimal deflate → smallest file wins.
- `src/png.ts` — PNG decoding/encoding, CRC, filters.
- `src/optimize.ts` — colour forms, palette orders, filter heuristics,
  screening.
- `src/deflate.ts` — the optimal-parse deflater.
