# Changelog

## v1.4.2 – 2026-12-19

HOT ROD v1.4.2 updates the portable Pi client and installation files. The Vulkan server, kernels, tokenizer and HOTROD-CODER v2 Large weights are unchanged from v1.4.1.

- Inspect a trusted local app with an optional Playwright tool. Each call returns visible text, page errors and a screenshot.
- Temporarily narrow eligible screenshot requests after successful edits. The stored Pi history stays intact.
- Preserve LF line endings for build and launch scripts across checkouts.
- [Play all four game builds](https://overlkd.com/hotrod/) and [review the measurements](https://github.com/ronnyplayplace-bot/overlkd-hot-rod/blob/v1.4.2/UPDATE6.md). HOTROD's Frost Relay has a blocked mission. The games used the private Studio client on engine 1.4.1.

[Install or roll back](https://github.com/ronnyplayplace-bot/overlkd-hot-rod/blob/v1.4.2/INSTALL.md) · [Browser setup](https://github.com/ronnyplayplace-bot/overlkd-hot-rod/blob/v1.4.2/client/README.md#optional-browser-check) · [Large model](https://huggingface.co/overlkd/HOTROD-CODER-v2-Large-BCQ)

Auto allows up to 1,048,576 text positions including output. Images share a separate 65,536-position limit with text and output. Growing a long session still takes minutes. The portable client does not include Studio's GPU scheduler or system memory helpers.

## v1.4.1 – 2026-12-17

Auto now shares more work across the GPU during draft verification and prompt processing. It uses smaller tiles for the expert down projection. The v2 Large weights, draft weights, manual profiles and context limits are unchanged.

On one BC-250 the warm six-task coding comparison went from 171.39 to 176.23 tokens/s. Fresh 8K prefill went from 1,005 to 1,046 tokens/s. Workload, cache state and paging matter. At 32K, generated text differed with asynchronous paging. All 96 output token IDs matched in a separate fixed-selection check.

The Pi client reminds the model to check field names and units after tool calls in long indexed tasks. It can still confuse identifiers and values. The 65,536-position multimodal limit includes text and output. Use the same model files and rebuild the engine in a separate directory.

## v1.4.0 – 2026-12-17

- Auto is now the default on AMD BC-250. It grows the attention index up to a 1,048,576-position text window and releases MTP under memory pressure. Use `--context 128K` for the previous fixed default. Manual 256K, 512K and 1M continue to run without MTP.
- Improved Vulkan prefill and verification paths, NVMe prefix reuse and text restoration after screenshots. Pi can use a local source index. The combined image, text and reply budget remains 65,536 positions.
- Keep your verified HOTROD-CODER v2 Large weights and optional projector. This is an engine and client update. No new model download is required.
- Long prompts can take tens of minutes. Measurements cover one BC-250 and assisted retrieval in a growing conversation. Cold million-token ingestion, exact recall and identical continuations across runs are unverified.

## v1.3.0 – 2026-12-17

- [HOTROD-CODER v2 Large](https://huggingface.co/overlkd/HOTROD-CODER-v2-Large-BCQ) ships separately. Keep the smaller model in its own directory.
- [Manual profiles](INSTALL.md) start at 128K with MTP. For 256K, 512K and 1M the launcher uses target-only decoding, compact candidate storage and deferred NVMe writes.
- The [Pi client](client/) quotes matching source lines and uses a temporary image window. Screenshots share 65,536 positions with text and generation.
- [Measurements and limitations](INSTALL.md#measurements) include cache reuse and the cost of long prefill.

## v1.2.0 – 2026-12-16

HOTROD-CODER v2 can now read a screenshot in the same conversation as your code and tool results. The 50 model files are unchanged. For images, add a separate Qwen4 F16 projector and enable streaming as shown in the [installation guide](INSTALL.md).

### What changed since v1.1.1

- **Screenshots.** The server checks image identity when reusing chat history. Replacing a screenshot with another of the same size invalidates incompatible cached state. A tool call can be followed by an updated screenshot. The projector loads its weights in pieces.
- **Context.** Our daily profile has 131,072 positions for text. Any request with images has a combined limit of 65,536 positions in this profile. History, input, thinking and output all count. The server checks length again after restoring generated turns and limits thinking when space is tight.
- **Memory.** Switching to images releases text-only prefix snapshots. Three occupied slots returned 102.3 MiB in one test. The next text session can rebuild them. The guide selects `HR_BCQ_BLOCK_MIB=512` for weight allocation. The default stays at 2,048 MiB. An indivisible weight can exceed the target. Six short code outputs matched byte for byte in the block-size comparison.
- **Tools.** Complete Qwen XML tool calls now produce JSON booleans for `True` and `False` when the OpenAI tool schema explicitly requires a boolean. This applies to streamed and single responses. Ambiguous types stay unchanged.
- **Thinking.** Quoted control markers and markers in code can be discussed without accidentally toggling thinking in the tested cases. Standalone control words still work. For a predictable limit, send an explicit `thinking_budget`. The reasoning level alone does not select a different prompt for v2.
- **Accounting.** Prefix reuse includes restored anchors. Interrupted prompt processing reports completed chunks instead of counting all planned work. This changes how to interpret counters across releases.

### What we checked

On our 16 GB AMD BC-250 with Linux and Mesa RADV, a screenshot test at 65,484 input positions recovered an early text key and the heading. The follow-up reused 65,494 positions and processed 19 new ones. The combined build passed two image checks and matched six short code references. These checks cover specific cases. We make no general speed or coding-quality claim for this update.

### Limits and experiments

- Use up to four PNG or JPEG images per tiered request, up to 4,194,304 decoded pixels and 896 merged visual tokens each. Avoid single-row or single-column token grids. The model replies in text. Image requests run without speculative decoding.
- Memory headroom is small. One monitored startup crossed our 8 GiB VRAM threshold and rolled back. Subsequent starts with the same files succeeded. Keep the previous installation and all memory protections.
- **Experimental, outside this release profile.** Separate text-only lab runs reached 256K, 512K and a million positions. The million-position result continued a cached conversation. It does not establish a cold million-token prompt or reliable everyday use at those lengths. Client automation, experimental weights and lab cache policies are outside this source update.

### Upgrade

Build in a separate directory and follow [INSTALL.md](INSTALL.md). Reuse your verified [HOTROD-CODER v2](https://huggingface.co/overlkd/HOTROD-CODER-v2-BCQ) files. To roll back, stop the new server and start v1.1.1 with its original command in a fresh shell.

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
