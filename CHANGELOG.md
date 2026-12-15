# Changelog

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
