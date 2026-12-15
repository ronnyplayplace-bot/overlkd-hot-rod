# Install HOT ROD on an AMD BC-250

This guide takes a BC-250 running Linux from a fresh clone to a working local
coding model: build the engine, download **HOTROD-CODER v1 (BCQ)** from Hugging
Face, start an OpenAI-compatible server with 64K or 32K context, and connect a
coding agent.

We tested every step below on our BC-250 under CachyOS (see
[What we tested](#what-we-tested)). Other Arch-based distributions with a
current Mesa should behave the same.

## 1. What you need

| | Requirement |
|---|---|
| Board | AMD BC-250 (16 GB GDDR6 shared by CPU and GPU, RDNA2 `gfx1013`) |
| OS | Linux with Mesa RADV (we use CachyOS, Mesa 26.3, kernel 7.3) |
| Disk | 25.1 GB for the model, best on NVMe. The model reads a 10.9 GB n-gram table from disk during decoding, so USB storage is slower. |
| Memory | The 64K profile leaves about 1 GB of host memory free at 60K filled context. Close large programs (browsers, desktop effects) on the board itself. |
| Board setup | Tested with the board's 8 GB VRAM / 8 GB system split and the kernel parameter `ttm.pages_limit=1572864`; the 512 MB UMA setup described in PreonStar's BC-250 reference ([`engine/docs/hardware/bc250.md`](engine/docs/hardware/bc250.md)) is what upstream recommends and was not tested by us with this model. With this split the system keeps only about 7.7 GB of RAM: run no memory-hungry programs next to the server (on our board a single 1.8 GB process pushed it into memory shortage). A running GPU governor is required, as described in the same reference. Without the governor the GPU stays at low clocks and everything is 20–28 % slower. |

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

## 2. Build the engine

```sh
git clone https://github.com/ronnyplayplace-bot/overlkd-hot-rod.git
cd overlkd-hot-rod/engine
make -j8 p36-server
```

This builds `p36-server` and every `vulkan/*.spv` it loads (about 380 shaders).
On the BC-250 it takes a few minutes. The binary is built with `-march=native`,
so build it on the board that runs it.

Check:

```sh
ls -l p36-server && ls vulkan/*.spv | wc -l
```

## 3. Download the model

```sh
pip install -U huggingface_hub
hf download overlkd/HOTROD-CODER-v1-BCQ --local-dir ~/models/HOTROD-CODER-v1-BCQ
cd ~/models/HOTROD-CODER-v1-BCQ && sha256sum --strict --check SHA256SUMS && cd -
```

The download is 25.1 GB. The checksum step must print `OK` for all 50 files.

## 4. Start the server

Run from the `engine/` directory (the server loads `vulkan/` from there).

**64K context (recommended for coding agents):**

```sh
cd overlkd-hot-rod/engine
export P36_BCQ_FIT=1 HR_COPYRUN=1 P36_PF2K=dqxp \
       MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=131072
./p36-server --vulkan -m ~/models/HOTROD-CODER-v1-BCQ \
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
        "model": "HOTROD-CODER-v1-BCQ",
        "messages": [{"role": "user", "content": "Write a C function that reverses a string in place."}],
        "max_tokens": 300,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": false}
      }'
```

- The model id is the name of the model directory (here `HOTROD-CODER-v1-BCQ`);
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
| Model | `HOTROD-CODER-v1-BCQ` |
| Context window | 65536 (or 32768) |
| Max output tokens | 8192 or less is a good start |

The server handles one generation at a time. Agents that send many parallel
requests will queue.

## 7. 128K context (experimental)

Contexts above 64K need the expert banks: cold experts move out of GPU memory
and the KV cache uses the freed space. The bank plan is compiled into the engine
for HOTROD-CODER v1; the server checks the model's layer sizes and refuses any
other model or configuration (`HR_BANK rejected configuration`).

```sh
export P36_BCQ_FIT=1 P36_BCQ_FIXED_KV=1 HR_BCQ_BANKS=40 HR_LADDER=1 \
       HR_COPYRUN=1 P36_PF2K=dqxp MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=131072
./p36-server --vulkan -m ~/models/HOTROD-CODER-v1-BCQ \
  --host 127.0.0.1 --port 8000 \
  --ctx 131072 -ctk q8_0 -ctv q4_0 --prefill-chunk 512 -t 8 \
  --mtp-draft 5 --mtp-margin 1.0 --lookup-k 0
```

All values are fixed: `--ctx 131072`, `--prefill-chunk 512`, `--mtp-draft 5`,
`q8_0`/`q4_0` KV. This is the configuration of our daily 128K service, but it
was not part of the clean-install test below, and below 64K the bank-free
profiles are faster.

## 8. Troubleshooting

| Symptom | Cause |
|---|---|
| `make: glslc: No such file or directory` | Install `shaderc`. |
| `BCQ_FIT rejected configuration` | `P36_BCQ_FIT=1` needs `--mtp-draft`, `--prefill-chunk 512/1024`, `--ctx` ≤ 131072 and the fused attention path. Use the command above unchanged. |
| `HR_BANK rejected configuration` | Banks only accept the exact 128K command from section 7. |
| Server killed while filling a long context | Out of memory. Use 32K, close other programs, or check that nothing else uses the GPU. |
| Everything is slow | GPU governor not running (see the hardware notes), or the model is on USB storage. |

## What we tested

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
