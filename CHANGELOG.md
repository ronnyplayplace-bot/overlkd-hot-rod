# Changelog

## v1.1.1 – 2026-12-15 (bug-fix release)

Recommended for everyone who uses v1.1.0 or v1.0.0-preview, above all for coding
agents. Same shaders, same commands, same models; only the server has to be rebuilt.

### Fixed
- **Long pauses in agent sessions with thinking on.** After a tool call the
  server compared its cache with a re-rendered version of the conversation.
  The renderer writes `</think>` and the tool call with other blank lines than
  the model does, so the texts differed and the whole conversation was read
  again, often after every step. The server now keeps the generated turn and
  puts it back into the next prompt exactly as it was.
  Same agent task with thinking on, one run each on our BC-250: v1.1.0 re-read the
  conversation 13 times (214 s, 37% of the run), v1.1.1 not once. A longer session
  up to 118,895 tokens with 113 answers had no re-read after tool calls either.
  When a client compacts or changes the history, that part is still read again.
- **Prompts were split into the wrong tokens in some places.** Our text splitter
  differed from the model's `tokenizer.json`: a `/` after punctuation and a line
  break was cut off (`/**` after `}` became `/` + `**`), ` _name` and ` .name`
  were split before instead of after the symbol, and every non-ASCII character
  counted as a letter. The model then "saw" an invisible character or a double
  space in its own code and sometimes started to write a zero-width space
  (U+200B) into files. The splitter now follows the original rule exactly:
  0 differences to the Hugging Face tokenizer in 266,465 test texts, including
  all characters of the main Unicode ranges.
- A `chat_template.jinja` that the built-in template evaluator does not support
  is now reported in the log. Before, the server silently used its built-in Qwen format.

### Good to know
- Because prompts are now split correctly, greedy answers can differ from
  v1.1.0. The benchmark numbers below were measured before this fix.
- The template shipped with HOTROD-CODER v1 and v2 is one of the unsupported
  ones. As before, the server uses the built-in Qwen format for them, and
  `reasoning_effort` low, medium and high lead to the same prompt.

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
