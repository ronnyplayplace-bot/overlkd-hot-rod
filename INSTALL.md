# Install HOT ROD on an AMD BC-250

This guide takes a BC-250 running Linux from a fresh clone to a working local
coding model: build the engine, download **HOTROD-CODER v2 (BCQ)** from Hugging
Face, start an OpenAI-compatible server with 64K, 32K or up to 128K context, and
connect a coding agent. [HOTROD-CODER v1](https://huggingface.co/overlkd/HOTROD-CODER-v1-BCQ)
stays usable, and the 128K expert-bank profile still needs it.

We tested every step below on our BC-250 under CachyOS (see
[What we tested](#what-we-tested)). Other Arch-based distributions with a
current Mesa should behave the same.

## 1. What you need

| | Requirement |
|---|---|
| Board | AMD BC-250 (16 GB GDDR6 shared by CPU and GPU, RDNA2 `gfx1013`) |
| OS | Linux with Mesa RADV (we use CachyOS, Mesa 26.3, kernel 7.3) |
| Disk | 25.1 GB for the model (25,081,595,788 bytes for v2), best on NVMe. The model reads a 10.9 GB n-gram table from disk during decoding, so USB storage is slower. |
| Memory | The 64K profile leaves about 1 GB of host memory free at 60K filled context. Close large programs (browsers, desktop effects) on the board itself. |
| Board setup | We tested only one setup: the board's 8 GB VRAM / 8 GB system split (BIOS P2.00 default) with the kernel parameter `ttm.pages_limit=1572864` (6 GiB GTT). The 512 MB UMA split that upstream PreonStar recommends ([`engine/docs/hardware/bc250.md`](engine/docs/hardware/bc250.md)) was not tested with HOT ROD models. With our split the system keeps only about 7.7 GB of RAM: run no memory-hungry programs next to the server. A running GPU governor is required; without it the GPU stays at low clocks and everything is 20–28 % slower. |

We do not give clock or voltage advice. Our measurements used the community
governor with the GPU at up to 2,000 MHz; see the PreonStar hardware notes
above and the community documentation of the governor for its settings.

Packages (Arch / CachyOS):

```sh
sudo pacman -S --needed base-devel git vulkan-icd-loader vulkan-radeon glslang shaderc python
```

- `glslang` provides `glslangValidator` (most shaders).
- `shaderc` provides `glslc`. The nine hot decode kernels are compiled with its
  optimizer (`GLSLC_OPT`, default `glslc`); the build fails without it.
- No `vulkan-headers` package is needed: the headers are vendored in
  `engine/third_party/vulkan-headers`.

On Debian/Ubuntu the equivalents are `build-essential git libvulkan1
mesa-vulkan-drivers glslang-tools glslc python3` (untested by us).

The shaders need a current glslang with `GL_EXT_integer_dot_product`. Current Arch/CachyOS packages work. On Ubuntu 24.04 the
distribution packages (`glslang-tools` 15.1) are too old: the build stops at `vulkan/dense_iq3_xxs_decode.comp` with
`extension not supported: GL_EXT_integer_dot_product`. Install the LunarG Vulkan SDK (tested: 1.4.363.1 with glslang 16.6 and
shaderc 2026.4) and put its `bin/` first in `PATH`.

## 2. Build the engine

```sh
git clone https://github.com/ronnyplayplace-bot/overlkd-hot-rod.git
cd overlkd-hot-rod/engine
git checkout v1.1.1
make -j8 p36-server
```

Updating from v1.1.0: run `git fetch --tags`, the same `git checkout v1.1.1` and
`make -j8 p36-server`, then restart the server. Model files, shaders and commands
stay the same.

This builds `p36-server` and every `vulkan/*.spv` it loads (391 shaders).
On the BC-250 it takes a few minutes. The binary is built with `-march=native`,
so build it on the board that runs it.

Check:

```sh
ls -l p36-server && ls vulkan/*.spv | wc -l
```

## 3. Download the model

```sh
pip install -U huggingface_hub
hf download overlkd/HOTROD-CODER-v2-BCQ --local-dir ~/models/HOTROD-CODER-v2-BCQ
cd ~/models/HOTROD-CODER-v2-BCQ && sha256sum --strict --check SHA256SUMS && cd -
```

The download is 25.1 GB. The checksum step must print `OK` for all 50 files.

## 4. Start the server

Run from the `engine/` directory (the server loads `vulkan/` from there).

**64K context (recommended for coding agents):**

```sh
cd overlkd-hot-rod/engine
export P36_BCQ_FIT=1 HR_COPYRUN=1 P36_PF2K=dqxp \
       MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=131072
./p36-server --vulkan -m ~/models/HOTROD-CODER-v2-BCQ \
  --host 127.0.0.1 --port 8000 \
  --ctx 65536 -ctk q8_0 -ctv q4_0 --prefill-chunk 512 -t 8 \
  --mtp-draft 5 --mtp-margin 1.0 --lookup-k 0
```

**32K context (more memory headroom):** the same command with `--ctx 32768`.

The server is ready when `curl -s http://127.0.0.1:8000/v1/models` lists the
model. Loading takes about 20–90 s, depending on whether the files are already
in the page cache.

What the settings do (details in [`engine/HOTROD.md`](engine/HOTROD.md)):

| Setting | Meaning |
|---|---|
| `P36_BCQ_FIT=1` | HOT ROD memory layout for this model. Required by all HOT ROD profiles. Needs MTP (`--mtp-draft`) and `--prefill-chunk 512` or `1024`. |
| `HR_COPYRUN=1` | Copy acceleration: text the model repeats from its context (file rewrites, quoted code) is checked in large batches. New code runs at normal speed. |
| `P36_PF2K=dqxp` | Faster prefill kernels that give bit-identical results. |
| `MALLOC_*` | Keep the host memory of the server small. |
| `-ctk q8_0 -ctv q4_0` | KV cache format used in all our tests. |
| `--mtp-draft 5 --mtp-margin 1.0` | Speculative decoding with the model's MTP head, as in all our tests. |
| `--host 127.0.0.1` | Only this machine can connect. Use your LAN address only on a trusted network; the server has no authentication. |

Do not pass `HR_BCQ_BANKS` for 32K/64K. Without it every expert stays resident
on the GPU and the KV cache grows on demand.

Optional, Linux only: start the server under `choom -n 1000 --` so that the
kernel's out-of-memory killer ends the server first instead of your shell or
desktop.

## 5. Send a request

```sh
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
        "model": "HOTROD-CODER-v2-BCQ",
        "messages": [{"role": "user", "content": "Write a C function that reverses a string in place."}],
        "max_tokens": 1024,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": false}
      }'
```

- The model id is the name of the model directory (here `HOTROD-CODER-v2-BCQ`);
  `GET /v1/models` shows it.
- Thinking is on unless you turn it off. Turn it off with
  `"chat_template_kwargs": {"enable_thinking": false}` (or
  `"thinking": {"type": "disabled"}`); leave it on for hard tasks.
- Our tests used greedy decoding (`temperature 0`) or temperature 0.6,
  top-k 20, top-p 0.95.
- Streaming (`"stream": true`) and tool calls in the OpenAI format work as in
  PreonStar; see [`engine/docs/server.md`](engine/docs/server.md). The server
  also speaks the Anthropic Messages API.

## 6. Connect a coding agent

Any agent that can use an OpenAI-compatible endpoint works. Settings:

| Field | Value |
|---|---|
| Base URL | `http://127.0.0.1:8000/v1` (or the board's address) |
| API key | any non-empty string; the server does not check it |
| Model | `HOTROD-CODER-v2-BCQ` |
| Context window | 65536 (or 32768; 131072 with the everyday profile from section 7) |
| Max output tokens | 8192 or less is a good start |

The server handles one generation at a time. Agents that send many parallel
requests will queue.

## 7. Up to 128K context

**Everyday profile (recommended, new in v1.1.0).** All experts stay on the GPU; KV the model does not need right now moves to a
file on the NVMe drive and comes back block by block.

```sh
mkdir -p ~/.cache/hotrod-kvtier
export P36_BCQ_FIT=1 P36_BCQ_FIXED_KV=0 HR_KVTIER=16384,4096,64,128,1 HR_ANCHOR=3 \
       HR_KVTIER_DIR=$HOME/.cache/hotrod-kvtier MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=131072 \
       HR_COPYRUN=1 HR_PLE_PREFETCH=3 HR_KICK=1 HR_Q8R_RN=8
./p36-server --vulkan -m ~/models/HOTROD-CODER-v2-BCQ --host 127.0.0.1 --port 8000 \
  --ctx 131072 -ctk q8_0 -ctv q4_0 --prefill-chunk 512 -t 8 --mtp-draft 5 --mtp-margin 1.0 --lookup-k 0
```

- Put `HR_KVTIER_DIR` on the NVMe drive; the file system must support `O_DIRECT` (not tmpfs). The tier file is unlinked right
  away, leaves nothing behind after a crash and grows to at most ~1.4 GiB.
- Up to about 64K the output is byte-identical to the 64K profile. Above that, greedy output is not exactly repeatable between runs.
- Free host memory gets tight above 100K (673 MB with v2 at 116K). If you need more headroom, use
  `HR_KVTIER=4096,4096,64,128,1 HR_ANCHOR=1` (more than 1.2 GB free in our runs, slower prefill above 64K).
- Tasks that change many places at once are weaker once the tier is in use. See [`engine/HOTROD.md`](engine/HOTROD.md#known-limitations).
- Copy acceleration (`HR_COPYRUN=1`) works together with tiering; copy windows past the ring were verified.

**Expert banks (HOTROD-CODER v1 only).** The 128K bank profile from v1.0.0-preview is unchanged. Cold experts move out of GPU
memory and the KV cache uses the freed space. The bank plan is compiled into the engine for HOTROD-CODER v1's layer sizes; with
v2 the server stops with `HR_BANK rejected layer 0 size`.

```sh
export P36_BCQ_FIT=1 P36_BCQ_FIXED_KV=1 HR_BCQ_BANKS=40 HR_LADDER=1 \
       HR_COPYRUN=1 P36_PF2K=dqxp MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=131072
./p36-server --vulkan -m ~/models/HOTROD-CODER-v1-BCQ \
  --host 127.0.0.1 --port 8000 \
  --ctx 131072 -ctk q8_0 -ctv q4_0 --prefill-chunk 512 -t 8 \
  --mtp-draft 5 --mtp-margin 1.0 --lookup-k 0
```

All values are fixed: `--ctx 131072`, `--prefill-chunk 512`, `--mtp-draft 5`, `q8_0`/`q4_0` KV.

## 8. Troubleshooting

| Symptom | Cause |
|---|---|
| `make: glslc: No such file or directory` | Install `shaderc`. |
| `BCQ_FIT rejected configuration` | `P36_BCQ_FIT=1` needs `--mtp-draft`, `--prefill-chunk 512/1024`, `--ctx` ≤ 131072 and the fused attention path. Use the command above unchanged. |
| `HR_BANK rejected configuration` | Banks only accept the exact 128K command from section 7. |
| Server killed while filling a long context | Out of memory. Use 32K, close other programs, or check that nothing else uses the GPU. |
| Everything is slow | GPU governor not running (see the hardware notes), or the model is on USB storage. |
| `extension not supported: GL_EXT_integer_dot_product` | glslang too old (e.g. Ubuntu 24.04 packages). Install a current Vulkan SDK. |
| `glslangValidator: not found` | Install glslang (Arch: `glslang`; Ubuntu: Vulkan SDK). |
| `HR_BANK rejected layer 0 size` | The 128K bank profile accepts only HOTROD-CODER v1. Use the everyday 128K profile with v2. |
| `HR_KVTIER: cannot create …` | The directory in `HR_KVTIER_DIR` does not exist, is not writable, or its file system does not support `O_DIRECT` (e.g. tmpfs). Create it on the NVMe drive. |

## What we tested

### v1.1.1

Clean build on 15 Dec 2026 on the same BC-250 as below: `make -j6 p36-server` took
34 s with one harmless compiler warning; all 391 shaders are byte-identical to
our internal build. With HOTROD-CODER v2 (local copy), thinking on, a chain of
four tool calls ran in the 64K profile (ready after 28 s) and in the everyday
128K profile (25 s). Follow-up requests read only the new 15 tokens, with no
re-read of the conversation. With our internal build of the same
source, our 72-task coding test (64K, thinking off, greedy) gave 64/72, the same
score as before the fix.

Not tested: other boards and distributions, and the Hugging Face download.

### v1.1.0 with HOTROD-CODER v2

Clean-install test on 15 Dec 2026, on our BC-250 (CachyOS, kernel
7.3.8-1-cachyos, Mesa 26.3.1, gcc 16.2.1, shaderc 2026.4, glslang 1.4.363):

- Fresh clone, `make p36-server`: built in 47 s (`-j4`) with one harmless
  compiler warning, 391 shaders. All shaders are byte-identical to our internal
  Release 4 build. The binary differs only in the built-in default path of
  `HR_KVTIER_DIR`.
- Model given by path to our local copy of HOTROD-CODER v2.
- 64K command from section 4: ready after 73 s, lowest free host memory 1.27 GB.
- Everyday 128K command from section 7: ready after 66 s, lowest free host
  memory 1.25 GB with these short prompts (see section 7 for long contexts).
- In both profiles a tool-call request (thinking off, greedy) returned a valid
  call with the right arguments.
- A short coding request (`void reverse(char *s)`, "only the function, no
  explanation", thinking off, greedy) returned the same C function in both
  profiles. It compiled but had an off-by-one error and failed our check. This
  is the model, not the build: our internal build gives the same wrong answer,
  and so does HOTROD-CODER v1. On our internal build, v2 solves it with
  thinking on, and it answers the request from section 5 correctly with
  thinking off. Test generated code before you use it, and leave thinking on
  for work that matters.

GPU clock range 1,850–2,000 MHz. The answers were too short for a benchmark.

Not tested in that run: the Hugging Face download, contexts beyond a few
hundred tokens, the 32K and expert-bank commands, Debian/Ubuntu, and other
BC-250 boards.

### Earlier: v1.0.0-preview with HOTROD-CODER v1

Clean-install test on 15 Dec 2026, on our BC-250 (CachyOS, kernel
7.3.8-1-cachyos, Mesa 26.3.1, gcc 16.2.1, shaderc 2026.4, glslang 1.4.363):

- Fresh clone of this repository, `make p36-server`: built without errors or
  warnings in 46 s (`-j4`), 383 shaders. The binary and all shaders were
  byte-identical to the build of our daily service engine from the same source.
- Model given by path to our local copy of HOTROD-CODER v1 (byte-identical to
  the Hugging Face upload).
- 64K command from section 4: ready after 51 s. A new-code request (300
  tokens, thinking off, greedy) returned a complete C function. A file rewrite
  (1,988-token prompt) reproduced the 5,997-character file verbatim; 1,874 of
  the 2,600 output tokens came from 9 copy-run windows, at 265 t/s overall.
- 32K command: ready after 66 s, same new-code request answered correctly.
- Lowest free host memory during the test: 1.29 GB.

The GPU clock was not pinned in this test, so its speeds are not benchmarks;
see [`engine/HOTROD.md`](engine/HOTROD.md#benchmarks) for measured numbers.

Not tested in that run: the Hugging Face download itself (the test used our
local copy, which is byte-identical to the uploaded files), Debian/Ubuntu,
other BC-250 boards, and the 128K command.
