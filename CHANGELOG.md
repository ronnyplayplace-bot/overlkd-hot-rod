# Changelog

## v1.1.0 – 2026-12-15 (development release)

Release 4 of the HOT ROD engine. Recommended model:
[HOTROD-CODER v2 (BCQ)](https://huggingface.co/overlkd/HOTROD-CODER-v2-BCQ)
([v1](https://huggingface.co/overlkd/HOTROD-CODER-v1-BCQ) stays supported).
Full notes: the GitHub release `v1.1.0`.

### Added
- Everyday 128K profile without expert banks: KV tiering of the full-attention
  layers to a file on the NVMe drive (`HR_KVTIER`, `HR_KVTIER_DIR`). With v2,
  quotes from 9K, 16K, 65K and 116K back were exact; up to 65,536 positions the
  output is byte-identical to the profile without tiering.
- Prefix anchor (`HR_ANCHOR`): a repeated 116K-token request reuses the stored
  state (5.7 ms prefill, byte-identical answer); a changed last message takes 0.62 s.
- Faster byte-identical decoding: n-gram read-ahead per draft token
  (`HR_PLE_PREFETCH=3`), early GPU submit (`HR_KICK=1`), 8-row q8r kernels
  (`HR_Q8R_RN=8`). With v2 in the everyday profile: 176.6 t/s greedy on 6 short
  new-code prompts (v1 with default settings: 140–142 t/s).
- Copy acceleration (`HR_COPYRUN=1`) works together with tiering.
- HOTROD-CODER v2 support (same format as v1) in the bank-free and everyday profiles.
- 30 new shaders (391 in total); the 361 shaders of the previous build are unchanged.

### Changed / removed
- Without the new switches, greedy output is byte-identical to our previous
  service engine (10 of 10 comparisons) at equal speed.
- Removed `HR_LENIENT` and `HR_NVME_KEEPALIVE` (no gain in our measurements).
- Experimental, off by default: `HR_DRAFT_CORR` (no correction file shipped),
  `HR_FH_ROUTER`. New diagnostic switches change nothing unless set.
- `engine/glslc` is executable in the repository, so builds from a source archive work.

### Known limits
- Free host memory is tight above 100K (lowest 673 MB with v2 at 116K).
- Past 65,536 positions greedy output is not exactly repeatable between runs;
  tasks that touch many places at once are weaker once the tier is in use.
- The 128K expert banks (`HR_BCQ_BANKS`) still accept only HOTROD-CODER v1.
- Not supported together with `HR_KVTIER`: session payload save/load, disk KV
  cache, multi-session decode, F16 KV, the expert banks.

## v1.0.0-preview – 2026-12-15

First public release of the HOT ROD engine, together with the
[HOTROD-CODER v1 (BCQ)](https://huggingface.co/overlkd/HOTROD-CODER-v1-BCQ)
model on Hugging Face.

### Added
- `engine/`: complete source of the HOT ROD engine, a fork of
  [PreonStar](https://github.com/Trecto34/PreonStar) `7ef48fb` (MIT). The first
  engine commit is the unchanged upstream subset; HOT ROD changes follow as
  separate commits.
- Bank-free 32K and 64K profiles: all experts resident, KV cache grows on demand.
- 128K profile with expert banks and graded loan (`HR_BCQ_BANKS=40`, `HR_LADDER=1`),
  experimental.
- Copy-run (`HR_COPYRUN=1`): verbatim copies from the context are verified in
  batched prefill windows (file rewrites ~2.3× faster).
- BC-250 decode kernels (wave/pair variants for the q6r/q8r trunk and experts),
  row-fast verify kernels, exact top-32 for sampled MTP drafts.
- Prefill switches `P36_PF2K` (bit-identical `dqxp` recommended) and split-K
  switches `P36_BCQ_SPLITK` (off by default).
- Vendored Khronos Vulkan headers v1.4.363.
- `INSTALL.md`, `engine/HOTROD.md`, license table in `THIRD_PARTY.md`.

### Not included
- Our request router, agent launchers, control center, installer and
  benchmark scripts.
- Enclosure files.
