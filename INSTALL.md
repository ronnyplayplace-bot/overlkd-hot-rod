# Run HOT ROD v1.4.2 on an AMD BC-250

Use this guide for **HOTROD-CODER v2 Large (BCQ)** on Linux. It starts one server on the loopback interface. The engine is built from source. The model and optional image projector are separate downloads.

Keep your previous installation and launch command. Install Large in its own directory. Stop the previous server before starting this one. Only load one model at a time.

## 1. Check the machine

- Tested on one 16 GB BC-250 with CachyOS, Mesa RADV, an 8 GB VRAM allocation, 8 GB system memory and 6 GiB GTT (`ttm.pages_limit=1572864`). GTT uses system memory. Close other memory-heavy applications and keep your hardware protections enabled.
- Use an NVMe filesystem for the model and tier directory. Large needs 25.73 GB for the 50 model files. Keep **more than 24 GiB free** for the tier after downloading. Allow additional space for the build, download cache and optional 899 MB projector. Use `lsblk` and `df -h` to check the mount and capacity.
- These instructions assume Bash, a working Vulkan driver and a fresh shell. The commands below use Arch/CachyOS package names. Keep the same shell through step 4.

~~~bash
sudo pacman -S --needed util-linux base-devel git vulkan-icd-loader vulkan-radeon vulkan-tools glslang shaderc python python-pip curl
vulkaninfo --summary
~~~

Check that the AMD GPU appears through RADV before continuing.

## 2. Build alongside the previous version

~~~bash
git clone --branch v1.4.2 --single-branch https://github.com/ronnyplayplace-bot/overlkd-hot-rod.git hotrod-1.4.2
cd hotrod-1.4.2
sha256sum --strict --check SHA256SUMS
cd engine
make -j2 p36-server p36_test GLSLC_OPT=glslc
./p36_test --qwen-tool-call-format --server
test -x ./p36-server
~~~

Keep the `vulkan/` directory with the executable. If the build stops, resolve the first compiler error before starting the server.

## 3. Verify the model and choose the input type

Set `MODEL` to your verified v2 Large directory or use the following location. For a first installation, create an isolated download environment and download v2 once. Skip the download if you already have the files.

~~~bash
MODEL="$HOME/models/HOTROD-CODER-v2-Large-BCQ"
HF="$HOME/.venvs/hotrod-download/bin/hf"
python -m venv "$HOME/.venvs/hotrod-download"
"$HOME/.venvs/hotrod-download/bin/python" -m pip install -U huggingface_hub
"$HF" download overlkd/HOTROD-CODER-v2-Large-BCQ --local-dir "$MODEL"
~~~

Verify all 50 files before launch. The empty array selects text only.

~~~bash
(cd "$MODEL" &&
  printf '%s  SHA256SUMS\n' a7bd4db0442c27de2f99deab5282a76b28a98d564f2c36a7bfb73963b6224825 |
  sha256sum --strict --check - && sha256sum --strict --check SHA256SUMS)
VISION=()
~~~

**Optional screenshot support.** Use the [separate Unsloth F16 projector](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) for Qwen4-35B-A3B. The following commands select the file tested on our board. If you skipped the model download, use an existing `hf` command or set up the download environment above. Keep the projector outside the BCQ directory. Stop on any checksum error.

~~~bash
PROJ="$HOME/models/hotrod-projector"
"$HF" download unsloth/Qwen4-35B-A3B-GGUF mmproj-F16.gguf --revision 3260a77d6f04ad2a5b227b1915b6a1d148140fad --local-dir "$PROJ"
printf '%s  %s\n' 3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6 "$PROJ/mmproj-F16.gguf" |
  sha256sum --check --strict - && VISION=(--vision "$PROJ/mmproj-F16.gguf")
~~~

## 4. Start the server

Choose a private directory on a local NVMe filesystem. The launcher checks ownership, permissions and free space. You select the device. Temporary attention data is lost at shutdown. Start from the engine directory used above.

~~~bash
TIER="$HOME/.cache/hotrod-kvtier"
bash ../hotrod --model "$MODEL" --tier "$TIER" "${VISION[@]}"
~~~

Use Ctrl+C and wait for exit before switching. In the same shell, select one of the following values and run the second command. The launcher clears inherited HR_, HR04_, HR05_ and P36_ tuning variables for the child process. It leaves board settings unchanged.

~~~bash
CONTEXT=128K
bash ../hotrod --model "$MODEL" --tier "$TIER" --context "$CONTEXT" "${VISION[@]}"
~~~

| Profile | Total text positions | Acceleration |
|---|---:|---|
| auto (default) | 1,048,576 | Dynamic MTP |
| 128K | 131,072 | MTP draft 5, margin 1.0 |
| 256K | 262,144 | Target model only |
| 512K | 524,288 | Target model only |
| 1M | 1,048,576 | Target model only |

All five use the same Large weights, Q8 keys, Q4 values, 512-token prefill chunks and NVMe attention tier. The three longer manual profiles use the tested reserve configuration. It switches off MTP, lookup and copyrun before allocation. The engine attends to a selected subset of older positions. A large window does not guarantee exact recall.

In **Auto**, the server advertises the full text limit immediately. The sparse attention index grows in 128K steps. At request boundaries the engine estimates growth and aims to keep 800 MiB available. Under pressure it releases MTP weights and working buffers. A fresh prefix can reload them if memory permits, with 48 MiB of hysteresis. This is a forecast, not a guaranteed minimum. Switching depends on memory and request size, so there is no fixed cutoff. Use one conversation at a time for best prefix reuse.

## 5. Check from a second terminal

~~~bash
curl -fsS http://127.0.0.1:8080/props | python -m json.tool
curl -fsS http://127.0.0.1:8080/v1/models
~~~

Compare `n_ctx` with the selected row above. Check `modalities.vision` before sending an image. The test below uses the advertised model ID. Run it once for text. For a screenshot, first set `export SCREENSHOT=/path/to/example.png` in this second terminal. Use a small local PNG or JPEG with a clearly visible heading and no private information.

~~~bash
python - <<'PY'
import base64, json, os, pathlib, urllib.request
url = "http://127.0.0.1:8080"
with urllib.request.urlopen(url + "/v1/models") as response:
    model = json.load(response)["data"][0]["id"]
content = "Reply with only READY"
if os.getenv("SCREENSHOT"):
    path = pathlib.Path(os.environ["SCREENSHOT"])
    mime = {".png":"image/png", ".jpg":"image/jpeg", ".jpeg":"image/jpeg"}[path.suffix.lower()]
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    content = [{"type":"image_url", "image_url":{"url":f"data:{mime};base64,{data}"}},
               {"type":"text", "text":"Transcribe the main heading only."}]
body = {"model":model, "messages":[{"role":"user","content":content}],
        "temperature":0, "max_tokens":64, "thinking":{"type":"disabled"}}
request = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type":"application/json"})
with urllib.request.urlopen(request) as response:
    result = json.load(response)
print(result["choices"][0]["message"]["content"])
print(result.get("usage"))
PY
~~~

For text, look for `READY`. For an image, compare the response with the actual heading. The second line shows how the server counted the request.

For coding with thinking enabled, replace the disabled setting with `"thinking":{"type":"enabled"}, "reasoning_effort":"high", "thinking_budget":4096` and increase `max_tokens` to 8192. The budget limits reasoning within the total response. A short remaining context can reduce it.

## Limits and rollback

- **Text** shares the selected capacity with thinking and output. **Requests containing images** share 65,536 positions across history, images, thinking and output. Up to four PNG/JPEG images, 4,194,304 decoded pixels and 896 merged visual tokens per image. Crop large images and avoid extremely thin strips. Multimodal generation runs without speculative decoding.
- For HTTP 400, read the error, shorten the history or crop the screenshot and retry. A new conversation starts a new history. Client timeouts or compaction thresholds may be lower than the server's limits.
- If memory protection stops startup, inspect available memory, VRAM and other users of the board. Leave the limits intact. In a previous release check, one monitored start on our board exceeded the VRAM threshold. A later start with identical files succeeded.
- To revert, stop this foreground process with Ctrl+C, wait for it to exit, open a fresh terminal in the old engine directory and restore the old launch command. Check `/v1/models` and send a text request. No model conversion is needed.

To return to the previous fixed default, restart with `--context 128K`, check `n_ctx=131072`, look for `BCQ MTP loaded` and repeat the READY request. For the [original smaller v2](https://huggingface.co/overlkd/HOTROD-CODER-v2-BCQ), use its [matching v1.2.0 guide](https://github.com/ronnyplayplace-bot/overlkd-hot-rod/blob/v1.2.0/INSTALL.md).

## Pi and source lookup

Follow the [Pi client guide](client/README.md) to enable local source quotations and temporary screenshot requests. Restart the bridge and Pi after changing profiles. The bare HTTP server does not build the client index. Use a two-hour request timeout for long work. The server listens on loopback and has no authentication. Keep it private. The launcher installs no service or system watchdog.

### v1.4.2 client upgrade

Use a fresh Pi profile for a side-by-side trial. Set both `HOTROD_PI_DIR` and `PI_CODING_AGENT_DIR` to the same new private directory in your terminals. Follow the [optional browser setup](client/README.md#optional-browser-check). Start the bridge from the repository root. To revert, exit Pi and the new bridge, then restart the previous bridge with its original profile and server. Existing v2 Large downloads stay valid.

## Measurements

[Update 6](UPDATE6.md) records the current client checks. The rates below are historical measurements from the unchanged engine paths.

One 16 GB AMD BC-250, CachyOS, RADV, v2 Large. The long test used the Studio Pi integration on Windows, High thinking and an indexed conversation. The portable client shares the index, plan recognition and projection logic. It uses standard Pi tools and a separate local bridge. The portable client and the Studio integration have different tool sets.

### v1.4.1 Auto

| Workload | Previous path | New path |
|---|---:|---:|
| Fresh code, six prompts × 400 tokens, ABBA | 169.93 | 176.27 |
| Warm return pair from the same run | 171.39 | 176.23 |
| 2,036 fresh positions | 1,132 | 1,174 |
| 8,174 fresh positions | 1,005 | 1,046 |
| 32,740 fresh positions | 853 | 893 |

Rates are tokens per second on one board. The comparison switched kernels in the same build at 2 GHz. The initial baseline round had more disk reads. The warm pair is the better estimate of the code speedup. All six tasks had identical output token IDs. Prefill used zero cached positions. The 32K row is a single pair with different disk activity. Its greedy answers diverged at token 21 under asynchronous paging. In a separate check with fixed KV page selection, all 96 generated IDs matched. Fixed selection was only used for diagnosis. Expect variation in normal use.

We reopened a copy of the v1.4.0 indexed Pi conversation after its 256K checks. Rebuilding the prefix took 955.7 seconds for 527,153 input positions. The next step reused 535,116 positions and added 492,377 in 1,982.5 seconds (248.36 tokens/s). Its first response decoded at 37.33 tokens/s. The session reached 1,036,357 positions. A calculation and two retrieval checks passed at each of the 512K and 1M checkpoints. This does not measure a cold million-token request.

Auto released 166 MTP tensors in 1.03 seconds. The target state checksum was unchanged. The next fresh prefix reloaded MTP in 0.96 seconds. After the long run the portable Pi client read a number from an image and recalled an earlier word. The combined image, text and output limit remains 65,536 positions.

The server binary and all 430 shaders rebuilt from these sources matched the tested files byte for byte. The server and tool-call format tests passed. The manual profiles were checked for argument and environment selection. The new kernels are enabled in Auto only.

A short test with the old and new Pi reminders produced the wrong price with both. Specifying the value field and the ordering field separately worked with both. Verify calculations independently. The new reminder is a wording change with no proven accuracy gain.

## Historical v1.4.0 results

### Growing conversation

Each row shows the first request at a checkpoint in one continuous Auto session. Rates use server timings for fresh input and generated tokens. The first request includes the system instructions and tools, so checkpoint labels are approximate. The numbered manual profiles have hard limits.

| Checkpoint | Input | Cached | Fresh prefill (tokens/s) | Decode (tokens/s) |
|---|---:|---:|---:|---:|
| 128K | 134,050 | 0 | 809.61 | 153.17 |
| 256K | 264,928 | 147,849 | 652.69 | 121.60 |
| 512K | 527,145 | 272,997 | 439.14 | 120.24 |
| 1M | 1,027,925 | 535,548 | 244.39 | 37.31 |

At each checkpoint Pi read a tariff file, wrote a calculation and answered two retrieval questions without further tools. All 12 checks and 32 calculation cases passed. The last response ended at 1,036,392 positions without a summary. The 20 requests took **54 min 41 s** in total. The final growth step alone added 492,377 input positions in about 33.6 minutes of prefill.

At 535,548 cached positions the engine released 166 MTP tensors and scratch buffers in 1.04 seconds. Available memory rose from 848 to 1,219 MiB. The checksum of the audited 400,975,856 bytes of target state was unchanged. Starting a new short task reloaded MTP in 2.71 seconds.

### Scope

The workload measures retrieval with local source quotations. Earlier positions can be selected sparsely and quoted lines consume additional space. A cold million-token request, reliable unaided recall of arbitrary details, and a screenshot alongside a million positions are outside this result. A different prefix can require a full prefill. Asynchronous paging can change generated continuations even with identical inputs.

In separate short runs, Auto produced 164.08 tokens/s on six fresh 400-token coding tasks. At 128K, paired verification kernels improved 163.85 to 171.03 tokens/s with the same output hashes on 12 pairs. Auto fresh prefill at 2K, 8K and 32K measured 1,129, 1,004 and 863 tokens/s. These are workload-specific rates. The targets of 250–300 tokens/s on fresh code and 2,000 tokens/s on prefill remain unmet.

The earlier two-screenshot coding test reused 72,704 and 74,240 positions on subsequent text requests. Their prefill took 2.18 and 1.88 seconds respectively after an 83-second initial text prefill. Matching history matters. Cache misses and startup can be much slower.

### Vision and memory

In the final run, Pi corrected a CSS grid placement using two screenshots after a 72,886-position text request, then recalled the prior task. A separate 65,034-position image request recovered both the text marker and screenshot heading. A follow-up reused 65,051 positions. The server rejected a 65,965-position request with HTTP 400. The combined limit stays at 65,536 including the response.

The monitored Auto window including code and image checks reached 55 °C and a low of 812 MiB available system memory. No OOM kills occurred. The Studio test harness had an external 600 MiB / 85 °C stop condition. The public launcher does not install that harness. Keep OS and hardware protections active.

### Installation and rollback check

We rebuilt the published engine sources on CachyOS. The server binary and all 418 compiled shaders matched the long-run build byte for byte. The server and tool-call format tests passed. The launcher reported 1,048,576 positions in Auto. Pi 1.9.1 on Windows used the portable bridge over a loopback SSH tunnel, read 8427 from a PNG and recalled the earlier word ORCHID on the next text turn. Restarting with `--context 128K` reported 131,072 positions, loaded MTP and answered READY. The 256K, 512K and 1M manual settings retain the v1.3.0 arguments and were checked by dry run.
