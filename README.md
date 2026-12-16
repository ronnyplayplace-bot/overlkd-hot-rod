**[Follow OVERLKD Studio on Steam](https://store.steampowered.com/publisher/overlkd)** · [Explore our games and software](#discover-our-games--software)

[Studio website](https://overlkd.com/) · [Discord](https://discord.gg/JnwdF9UdPQ) · [YouTube](https://www.youtube.com/@overlkd_studio) · [Instagram](https://www.instagram.com/overlkd_studio/) · [X](https://x.com/overlkd) · [TikTok](https://www.tiktok.com/@overlkdstudio)

![HOT ROD Development Preview](hot-rod-banner.png)

# HOT ROD Development Preview

Local AI for game development on AMD BC-250. **HOT ROD** is OVERLKD Studio’s project to make repurposed hardware useful for everyday coding, rapid prototyping, and iteration. It combines a Vulkan inference engine, local clients, and an enclosure designed around the board.

**v1.2.0 · engine source + HOTROD-CODER v2 model · AMD BC-250 · Vulkan · Linux**

[Install](INSTALL.md) · [Engine](#engine-and-model) · [Benchmark kit](#quickstart) · [Benchmarks](#benchmarks) · [Hugging Face evaluation](https://huggingface.co/spaces/overlkd/hot-rod-development-preview) · [Roadmap](#roadmap) · [Credits](THIRD_PARTY.md) · [Discover our games & software](#discover-our-games--software)

## Engine and model

The HOT ROD engine is public: [`engine/`](engine/) holds the complete source of
the engine we run every day, a fork of [PreonStar](https://github.com/Trecto34/PreonStar)
(MIT) tuned for one AMD BC-250. The recommended model,
[**HOTROD-CODER v2 (BCQ)**](https://huggingface.co/overlkd/HOTROD-CODER-v2-BCQ),
is on Hugging Face ([v1](https://huggingface.co/overlkd/HOTROD-CODER-v1-BCQ) stays available).
Check the requirements in [INSTALL.md](INSTALL.md) before you download its 25.1 GB.

### What changed in v1.2.0

You can now send a screenshot alongside code or a tool result. Use the same v2 weights for text and images. For screenshots, add the separate F16 projector from the [installation guide](INSTALL.md). The server checks image identity before reusing a conversation, even when two screenshots have the same dimensions.

| Everyday profile on a 16 GB BC-250 | Total positions | Requirements |
| --- | ---: | --- |
| Text and code | 131,072 | HOTROD-CODER v2 and an NVMe tier directory |
| Requests with screenshots | 65,536 | The same setup plus the projector, up to four PNG or JPEG files |

History, input, thinking and output share the limit. The guide uses 512 MiB allocation targets and streams projector weights. This release also fixes boolean tool arguments, handles quoted thinking controls and corrects prefix accounting.

**Experimental lab results only (256K, 512K and 1M).** The longer text tests used a research build. The 1M test continued a cached conversation. These results do not establish reliable everyday use at those lengths or a cold 1M prompt.

[Build and test v1.2.0](INSTALL.md) · [Release notes](https://github.com/ronnyplayplace-bot/overlkd-hot-rod/releases/tag/v1.2.0) · [Engine settings and earlier measurements](engine/HOTROD.md) · [Changelog](CHANGELOG.md)

## Supported hardware

| Hardware | Status |
|---|---|
| AMD BC-250, Linux, Mesa RADV | Tested (8 GB VRAM / 8 GB system split, `ttm.pages_limit=1572864`) |
| NVIDIA, Linux, Vulkan | Runs, not optimized (RTX 5090: ~50 t/s with v1) |
| Windows | Not supported |

## The case: HOT ROD V5

[**HOT ROD V5**](https://www.printables.com/model/1958450-overlkd-250-hot-rod-v5-amd-bc-250-case-for-tower-c) is our printable enclosure for the AMD BC-250, available as a paid model on Printables. It is a development release: designed and verified in CAD, build photos follow.

## Quickstart

[Download the benchmark kit](https://github.com/ronnyplayplace-bot/overlkd-hot-rod/raw/main/hot-rod-benchmark-kit.zip) or [browse its files](benchmark-kit/README.md). It contains a reviewed table of measured decode runs and the tool that calculates the comparison below. Python 3.10+ and its standard library are enough. Unzip the kit, open a terminal in its folder, and run:

```sh
python summarize.py runs.csv
```

You can check the individual rates, generation-weighted pooled throughput, and paired baseline gain. The kit runs offline on an ordinary computer. Running the engine requires a BC-250 Linux host with working Vulkan drivers; see [INSTALL.md](INSTALL.md).

[Download TraceCheck](https://github.com/ronnyplayplace-bot/overlkd-hot-rod/raw/main/hot-rod-tracecheck.zip) or [read its export contract](tracecheck/README.md). It checks token IDs and bitwise scores at committed speculative-window boundaries using your own local exports. Run `python -B test_tracecheck.py` in the extracted folder for the synthetic self-test.

## Benchmarks

**102.53 and 102.47 tokens/s** in two adaptive-width LAB runs on a physical BC-250. A 1,024-token open HTML/JavaScript prefix, 8,192 reserved slots, and 128 generated tokens per run. Configuration: Qwen4-35B-A3B GSQ-RCO Q2_K_XL–derived model, Q8 keys/Q4 values, greedy decoding, EOS and lookup speculation disabled. Timing covers decode after prefix restore. Model loading, prefill, and independent correctness checks were timed separately.

| LAB decode arm | Tokens/s, two runs | Verification steps | Four-token steps |
| --- | ---: | ---: | ---: |
| Fixed width 3 | 94.36 / 94.40 | 45 each | 0 / 0 |
| Fixed width 4 | 100.68 / 100.64 | 37 each | 36 / 36 |
| Adaptive width 3–4 | **102.53 / 102.47** | 37 each | 31 / 31 |

The adaptive path was **8.60% faster** than fixed width 3 by pooled decode time. Separate correctness passes matched every output token and all 128 target logit rows per run against the local serial reference. Minimum reported host-available memory across the trial was 1,563 MiB. This adaptive MTP configuration was tested on one short greedy workload. Its full-context throughput and behavior with sampling, reasoning and other coding tasks still need evaluation. These LAB runs used an earlier engine line with a GGUF model; their exact runtime and test prefix are not part of this repository. See [measurement scope and validation](benchmark-kit/README.md) and [the published LlamaPerf report](https://llamaperf.com/report/3e60e790-ac53-49fc-b172-7d367eeebb0a).

### Fork20 context sweep · latest LAB rerun

The lookup-only Fork20 rerun used Qwen4-35B-A3B GSQ-RCO Q2_K_XL, Q4_0 K/V, disk-backed IQ4_NL n-grams, up to 8 lookup proposals per step, 131,072 reserved slots and 256 generated tokens. Greedy decode suppressed EOS. Rates exclude loading and restoring the prefix. The first four C workloads stop at different positions in the same source file. Both near-128K workload series restore a complete saved state.

| Workload | Prefix tokens | Windows | Median tokens/s (3 runs) | Observed range | ms/window (median run) |
| --- | ---: | ---: | ---: | ---: | ---: |
| C source | 1,024 | 167 | 62.42 | 61.54–63.11 | 24.56 |
| C source | 16,384 | 154 | 53.35 | 53.00–53.76 | 31.16 |
| C source | 32,768 | 88 | 92.84 | 87.39–93.37 | 31.33 |
| C source | 65,536 | 154 | 58.10 | 58.06–58.52 | 28.61 |
| C source | 130,432 | 87 | 68.37 | 65.02–71.76 | 43.04 |
| Repeated-passage control | 130,688 | 32 | 140.31 | 137.21–141.41 | 57.02 |

[Open the chart](benchmark-kit/fork20-context.svg) · [Download all timing values](benchmark-kit/fork20-context.csv)

Separate validation matched all 256 output token IDs per workload and 682 end-of-window logit vectors against serial decoding. During timed runs 640 of 640 GPU clock samples read 1,850 MHz. Observed logical CPU samples ranged from 1,262 to 3,503 MHz. Minimum host-available memory was 1,004 MiB across the trial and 1,504 / 1,524 MiB in the two near-128K timed series.

The near-128K C rerun took the same 87 windows as the earlier trial and reached a 68.37 tokens/s median, below the earlier 77.19 / 77.09 tokens/s pair. The 32K and near-128K C prefixes needed about the same number of verification windows. Average time per window in the median run rose from 31.33 to 43.04 ms. The repeated-passage control had the highest window cost and the highest decode throughput because it needed only 32 windows. The C prefixes stop at different source positions, so these rows capture the combined effects of context length and predictability. The earlier LlamaPerf reports document separate runs.

### Earlier 128K LAB · long-context decode

This separate BC-250 trial used a 131,072-slot reservation, Q4_0 keys and values, and lookup speculation with width up to 8. Neural MTP was disabled. The two workloads behaved differently because the copy control deliberately repeated an earlier passage.

| Workload | Prefix tokens | Generated tokens | Verification windows | Fork20 tokens/s, two runs |
| --- | ---: | ---: | ---: | ---: |
| [C source passage](https://llamaperf.com/report/6ee659aa-c342-4210-bfff-b9c9d63b5358) | 130,432 | 256 | 87 | 77.19 / 77.09 |
| [Repeated passage (copy control)](https://llamaperf.com/report/52daf2c6-ace6-4cf4-a393-547afff22713) | 130,688 | 256 | 32 | 138.61 / 138.55 |

A separate validation path compared the ending logit row of every window against serial decoding. Both workloads matched. Minimum observed host-available memory across the trial was 1,546 MiB. The GPU clock was 1,700 MHz in the observed end segment. The code passage was also used for tuning. The copy case measures behavior on intentionally repeated text.

### Separate cache-growth and API trials

- **128K LAB.** A cache-growth trial restored 130,432 tokens into a growing reservation and generated 256 more at 61.97 and 62.94 tokens/s. It used another configuration with Q4 keys and values and lookup speculation. The baseline reserved all slots in advance. The token sequence and three full logit snapshots per run matched the baseline. Minimum host-available memory across the four trial arms was 1,484 MiB. This checks one restored session and a cache-growth boundary.
- **R3 STABLE.** A separate API probe generated 16,384 tokens in 178.206 s including prefill. The follow-up reused 16,579 tokens, processed 28 new input tokens and took 0.200 s in that request pair. Request timings depend heavily on prefix reuse, model residency and output length.

### Earlier community reports

- [Qwen3.6 at 204.28 tokens/s](https://llamaperf.com/report/8ba496d2-28b3-4784-a4cd-67d7f0688453), a community summary of a 2K speculative run.
- [Qwen3.6 at 179.84 tokens/s](https://llamaperf.com/report/4e210212-d6b6-4692-a062-728d4055c93c), a single warm 2K QuarkStar reference run with MTP.
- [Fork11 Qwen4 at 58.2 tokens/s](https://llamaperf.com/report/fabf69c6-c52b-4e68-8bf8-106628f9f159), an earlier 128K LAB report with Q2_K_XL.

These reports document separate model and workload configurations. See the individual notes for measurement scope.

## Roadmap

| Track | Status |
| --- | --- |
| **STABLE** | v1.2.0 is our daily engine with HOTROD-CODER v2, 128K text and optional screenshots at 64K. |
| **LAB** | Adaptive MTP widths have serial-equivalence evidence on a narrow workload. Long-context allocation, separate API and client checks, and broader independent quality checks are ongoing. |
| **V1** | Deliver the complete reproducible engine and local tooling, a Studio quantization with documented lineage and independent validation, a clean installer with rollback, and a physically fit-tested printable enclosure with validated cooling. Qualify agreed throughput, latency, context, memory and quality milestones on representative workloads. |

This repository includes the engine source, the benchmark kit, TraceCheck, methodology, roadmap and attribution; the HOTROD-CODER v2 and v1 weights are on Hugging Face. The installer, our request router and agent tooling, and the enclosure files are V1 candidates. Their release depends on reproducibility, independent testing, and component-level rights clearance.

## Credits and terms

HOT ROD is developed by OVERLKD Studio. The engine is a fork of PreonStar by Trecto (MIT), which builds on q36 by Ninnix. Qwen publishes the base model family, and ISTA-DASLab and Unsloth publish related GGUF conversions. See [third-party credits and scope](THIRD_PARTY.md).

## Discover Our Games & Software

### OverLKD AI Studio

A Windows app for running AI on your own PC, with tools for chat, coding, and image generation.

December 2026

**[Add to your wishlist](https://store.steampowered.com/app/5570160/?utm_source=github&utm_medium=repository&utm_campaign=hot-rod-development-preview&utm_content=product)** · [Watch the trailer on Steam](https://store.steampowered.com/app/5570160/?utm_source=github&utm_medium=repository&utm_campaign=hot-rod-development-preview&utm_content=trailer)

### By My Side

Build a home, raise a stray pup, and explore an island through changing seasons in an open-world survival adventure.

17 Jul, 2026

**[Play now on Steam](https://store.steampowered.com/app/4859700/?utm_source=github&utm_medium=repository&utm_campaign=hot-rod-development-preview&utm_content=product)** · [Try the free demo](https://store.steampowered.com/app/4859700/?utm_source=github&utm_medium=repository&utm_campaign=hot-rod-development-preview&utm_content=demo) · [Watch the trailer on Steam](https://store.steampowered.com/app/4859700/?utm_source=github&utm_medium=repository&utm_campaign=hot-rod-development-preview&utm_content=trailer)

### INKBORN

Trace tools and weapons into existence by hand and survive inside the pages of an unfinished comic.

27 Oct, 2026

**[Play now on Steam](https://store.steampowered.com/app/5187050/?utm_source=github&utm_medium=repository&utm_campaign=hot-rod-development-preview&utm_content=product)** · [Try the free demo](https://store.steampowered.com/app/5187050/?utm_source=github&utm_medium=repository&utm_campaign=hot-rod-development-preview&utm_content=demo) · [Watch the trailer on Steam](https://store.steampowered.com/app/5187050/?utm_source=github&utm_medium=repository&utm_campaign=hot-rod-development-preview&utm_content=trailer)

### Only Sheep

Turn one hungry sheep into a busy flock in an offline incremental adventure. Graze, upgrade, and get home before the wolf catches you.

17 Nov, 2026

**[Play now on Steam](https://store.steampowered.com/app/5506410/?utm_source=github&utm_medium=repository&utm_campaign=hot-rod-development-preview&utm_content=product)** · [Try the free demo](https://store.steampowered.com/app/5506410/?utm_source=github&utm_medium=repository&utm_campaign=hot-rod-development-preview&utm_content=demo) · [Watch the trailer on Steam](https://store.steampowered.com/app/5506410/?utm_source=github&utm_medium=repository&utm_campaign=hot-rod-development-preview&utm_content=trailer)

### PARRYGON

Parry energy orbs in collapsing arenas across a 36-mission campaign, an endless score chase, and local multiplayer.

26 Oct, 2026

**[Play now on Steam](https://store.steampowered.com/app/5185580/?utm_source=github&utm_medium=repository&utm_campaign=hot-rod-development-preview&utm_content=product)** · [Try the free demo](https://store.steampowered.com/app/5185580/?utm_source=github&utm_medium=repository&utm_campaign=hot-rod-development-preview&utm_content=demo) · [Watch the trailer on Steam](https://store.steampowered.com/app/5185580/?utm_source=github&utm_medium=repository&utm_campaign=hot-rod-development-preview&utm_content=trailer)

**DLC** · [PARRYGON - Afterlight](https://store.steampowered.com/app/5401020/?utm_source=github&utm_medium=repository&utm_campaign=hot-rod-development-preview&utm_content=dlc) · [PARRYGON - Aurora Pack](https://store.steampowered.com/app/5401030/?utm_source=github&utm_medium=repository&utm_campaign=hot-rod-development-preview&utm_content=dlc) · [PARRYGON - Ember Pack](https://store.steampowered.com/app/5401040/?utm_source=github&utm_medium=repository&utm_campaign=hot-rod-development-preview&utm_content=dlc)

### SlapGains

Train to the beat, build your physique, and slap your way through five competitive leagues.

25 Aug, 2026

**[Play now on Steam](https://store.steampowered.com/app/5053840/?utm_source=github&utm_medium=repository&utm_campaign=hot-rod-development-preview&utm_content=product)** · [Try the free demo](https://store.steampowered.com/app/5053840/?utm_source=github&utm_medium=repository&utm_campaign=hot-rod-development-preview&utm_content=demo) · [Watch the trailer on Steam](https://store.steampowered.com/app/5053840/?utm_source=github&utm_medium=repository&utm_campaign=hot-rod-development-preview&utm_content=trailer)

### The Nugget

Hunt for gold in the Australian outback, keep your mining camp running, and manage heat, fuel, and supplies.

8 Nov, 2026

**[Play in Early Access](https://store.steampowered.com/app/5277580/?utm_source=github&utm_medium=repository&utm_campaign=hot-rod-development-preview&utm_content=product)** · [Try the free demo](https://store.steampowered.com/app/5277580/?utm_source=github&utm_medium=repository&utm_campaign=hot-rod-development-preview&utm_content=demo) · [Watch the trailer on Steam](https://store.steampowered.com/app/5277580/?utm_source=github&utm_medium=repository&utm_campaign=hot-rod-development-preview&utm_content=trailer)

### Tidewrack

Build a floating settlement from driftwood, dive beneath the waves, and face ocean threats solo or with friends.

31 Aug, 2026

**[Play now on Steam](https://store.steampowered.com/app/5035340/?utm_source=github&utm_medium=repository&utm_campaign=hot-rod-development-preview&utm_content=product)** · [Try the free demo](https://store.steampowered.com/app/5035340/?utm_source=github&utm_medium=repository&utm_campaign=hot-rod-development-preview&utm_content=demo) · [Watch the trailer on Steam](https://store.steampowered.com/app/5035340/?utm_source=github&utm_medium=repository&utm_campaign=hot-rod-development-preview&utm_content=trailer)

[OverLKD Co-op Duo](https://store.steampowered.com/bundle/101547/OverLKD_Coop_Duo/) · The Nugget and Tidewrack

**[Follow OVERLKD Studio on Steam](https://store.steampowered.com/publisher/overlkd)**
