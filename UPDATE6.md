# Update 6 · Two prompts and four playable games

[Play all builds, read the prompts and open the screenshots](https://overlkd.com/hotrod/). Each game is the original output. We adjusted absolute asset URLs for subfolders where required and included library notices. Game code is unchanged.

## Session records

One completed development session per build. Both agents used xHigh. HOTROD-CODER v2 Large (`hotrod-coder-v2`) ran on a single 16 GB AMD BC-250 under CachyOS with RADV, private 1.4.1 Auto, Windows Pi 1.9.1 and Studio browser tools. Luna (`gpt-6-luna`) ran through Codex on Windows. The cloud hardware and exact backend build were unavailable.

| Play | Time (min:sec) | Tools | Total tokens | Cached input | Output | Reasoning | Runtime bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Frost Relay · HOTROD](https://overlkd.com/hotrod/frost-hotrod/) | 63:02 | 89 | 7,877,465 | 7,254,550 | 128,247 | 68,444 | 543,641 |
| [Frost Relay · Luna](https://overlkd.com/hotrod/frost-luna/) | 30:02 | 83 | 10,427,574 | 10,073,142 | 83,930 | 39,993 | 579,634 |
| [Fishing Days · HOTROD](https://overlkd.com/hotrod/fishing-hotrod/) | 48:05 | 96 | 6,647,587 | 6,300,661 | 107,343 | 56,477 | 734,873 |
| [Fishing Days · Luna](https://overlkd.com/hotrod/fishing-luna/) | 61:50 | 226 | 31,032,969 | 30,586,482 | 160,385 | 91,152 | 2,142,336 |

Time runs from the main prompt to the first final response. It excludes a failed local start before Fishing Days and later file management. The main prompts matched within each pair. Luna received an additional workspace instruction for Frost Relay. Tool setups differed. Pi counts tool results, including 26 and 11 browser calls respectively. Codex counts function and custom calls. Total usage accumulates repeated cached input across requests. Reasoning is included in output. The two clients report differently. Counts come from private logs and cannot be reconstructed from the games. Sizes exclude notices and transport compression. No comparable FPS, energy, cloud costs or per-game peak memory readings were collected.

## What worked and what broke

**Frost Relay.** HOTROD iterated on lighting, particles and player aiming. It split the game into modules and built combat and enemies. Move up to a supply crate and press E. The prompt appears but the crate stays shut. The methods for crates, repairs and the console lack callers. The main mission is blocked. Luna revised pointer lock, touch controls and shadows. Its main script routes E through interaction, generator repair and the final relay. We did not independently finish a full Luna run. Ronny preferred Luna's scenery and HOTROD's camera, combat and enemies.

**Fishing Days.** HOTROD edited the water, hook and catch-record code. Its ten JS modules include instanced scenery, sky and water shaders, a projectile cast, twelve species and 22 simulated fish. A and D are reversed. The pier has no deck collision. Four pause buttons lack listeners and time advances behind the menu. The active selection ignores the bait rarity bonus. Luna revised saves, the fight and HUD. Its main game script uses eight species with separate decorative fish and a weighted catch selection. Walking off the pier sideways can snap the player ashore. Facing away can still put a cast in the lake. Empty equipped bait blocks immediate repurchase. Ronny preferred HOTROD's scenery here. Neither game satisfies every requested mechanic.

We started each public game in a fresh Chrome profile. [Controlled checks](benchmark-kit/games6.py) enter the hook and catch paths, inspect browser storage, sell the fish and check the resulting inventory and balance. They bypass normal timing, with a temporary in-memory test hook for Luna. They do not measure difficulty or full playability. The script also examines HOTROD's crate and pause issues. Run it with Python, Playwright and Google Chrome in a disposable environment. It uses the public builds and no existing browser profile.

## Engine evidence

| Stage | What was actually measured |
|---|---|
| Update 5 · 1.2.0 | 128K normal text, 64K with images. A cached lab run reached 1,040,403 input tokens and 62.5 decode tokens/s. |
| 1.3.0 | Large weights and selectable text profiles through 1M. 128K default with MTP. |
| 1.4.0 | Auto grew an indexed Pi conversation to 1,036,392 positions in 54 min 41 s. 12 checks and 32 calculation cases passed. The first 1M checkpoint ran at 244.39 fresh prefill and 37.31 decode tokens/s with 535,548 cached positions. |
| 1.4.1 | A resumed session reached 1,036,357 positions. The last growth step ran at 248.36 fresh prefill and 37.33 decode tokens/s. A separate short warm coding pair moved from 171.39 to 176.23 decode tokens/s. |
| 1.4.2 | Rebuilt server and all 430 shaders matched the previous production files byte for byte. Tested Pi text, a browser click, image delivery and rollback. No new throughput or million-token claim. |

[Full timing and cache tables, 32K divergence and MTP measurements](INSTALL.md#measurements). Auto releases draft tensors under pressure and can reload them for a fresh short prefix. Source quotations help retrieval and do not guarantee recall. Images still share 65,536 positions with text, tools and output. Matching text prefixes can be reused. Temporary attention files do not survive shutdown.

On the test board, one monitored public server start with vision took about 85 seconds from monitor start to listening. The device reported a peak of 8,036 MiB VRAM and a minimum of 746 MiB available system memory across that short run. These counters share physical memory. Disk and OS cache state were uncontrolled. No OOM kill occurred. This single check cannot establish long-term stability.

Studio also coordinates GPU ownership between inference and game jobs and can reclaim memory before a cold start. Those machine-specific helpers remain private. The public launcher starts a foreground server. The public Pi extension uses a smaller browser tool than Studio. No new training checkpoint qualified for release. Two games cannot establish a general ranking of models.
