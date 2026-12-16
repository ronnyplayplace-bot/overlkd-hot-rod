# Run HOT ROD v1.2.0 on an AMD BC-250

Use this guide for **HOTROD-CODER v2 (BCQ)** on Linux. It starts one server on the loopback interface. The engine is built from source. The model and optional image projector are separate downloads.

Upgrading from v1.1.1? Keep the existing directory and launch command for rollback. Reuse the same verified v2 model directory. Build the new version alongside the old one and stop your old model process before starting the new one. Never load both on the same board.

## 1. Check the machine

- Tested on one 16 GB BC-250 with CachyOS, Mesa RADV, an 8 GB VRAM allocation, 8 GB system memory and 6 GiB GTT (`ttm.pages_limit=1572864`). GTT uses system memory. Close other memory-heavy applications and keep your hardware protections enabled.
- Use an NVMe filesystem for the model and tier directory. Allow at least 30 GB free for a new installation, plus build space and download cache. The model takes about 25.1 GB on disk. Check free space on both filesystems if they differ.
- These instructions assume Bash, a working Vulkan driver and a fresh shell. The commands below use Arch/CachyOS package names. Keep the same shell through step 4.

~~~bash
sudo pacman -S --needed base-devel git vulkan-icd-loader vulkan-radeon vulkan-tools glslang shaderc python python-pip curl
vulkaninfo --summary
~~~

Check that the AMD GPU appears through RADV before continuing.

## 2. Build alongside the previous version

~~~bash
git clone --branch v1.2.0 --single-branch https://github.com/ronnyplayplace-bot/overlkd-hot-rod.git hotrod-1.2.0
cd hotrod-1.2.0/engine
make -j1 p36-server GLSLC_OPT=glslc
test -x ./p36-server
~~~

Keep the `vulkan/` directory with the executable. If the build stops, resolve the first compiler error before starting the server.

## 3. Verify the model and choose the input type

Set `MODEL` to your existing v2 directory or use the following location. For a first installation, create an isolated download environment and download v2 once. Skip the download if you already have the files.

~~~bash
MODEL="$HOME/models/HOTROD-CODER-v2-BCQ"
HF="$HOME/.venvs/hotrod-download/bin/hf"
python -m venv "$HOME/.venvs/hotrod-download"
"$HOME/.venvs/hotrod-download/bin/python" -m pip install -U huggingface_hub
"$HF" download overlkd/HOTROD-CODER-v2-BCQ --local-dir "$MODEL"
~~~

Verify all 50 files before launch. The empty array selects text only.

~~~bash
(cd "$MODEL" && sha256sum --strict --check SHA256SUMS)
VISION=()
~~~

**Optional screenshot support.** Use the [separate Unsloth F16 projector](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) for Qwen4-35B-A3B. The following commands select the file tested on our board. If you skipped the model download, use an existing `hf` command or set up the download environment above. Keep the projector outside the BCQ directory. Stop on any checksum error.

~~~bash
PROJ="$HOME/models/hotrod-projector"
"$HF" download unsloth/Qwen4-35B-A3B-GGUF mmproj-F16.gguf --local-dir "$PROJ"
printf '%s  %s\n' 3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6 "$PROJ/mmproj-F16.gguf" |
  sha256sum --check --strict - && VISION=(--vision "$PROJ/mmproj-F16.gguf")
~~~

## 4. Start the server

Use a private directory on NVMe for the tier file. Adjust `TIER` if your home directory is on another disk. The temporary file holds older attention data during the session. Allow about 1.4 GiB for it at 128K. A restart loses this in-memory session and its tier file.

~~~bash
TIER="$HOME/.cache/hotrod-kvtier"
mkdir -p -m 700 "$TIER"
df -h "$MODEL" "$TIER"
export P36_BCQ_FIT=1 P36_BCQ_FIXED_KV=0 HR_BCQ_BANKS=0 HR_COPYRUN=1
export HR_BCQ_BLOCK_MIB=512 HR_VISION_STREAM=1 HR_ANCHOR=3
export HR_KVTIER=16384,4096,64,128,1 HR_KVTIER_DIR="$TIER"
export HR_PLE_PREFETCH=3 HR_KICK=1 HR_Q8R_RN=8
export MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=131072
./p36-server --vulkan -m "$MODEL" --host 127.0.0.1 --port 8000 \
  --ctx 131072 -ctk q8_0 -ctv q4_0 --prefill-chunk 512 -t 8 \
  --mtp-draft 5 --mtp-margin 1.0 --lookup-k 0 "${VISION[@]}"
~~~

Use a fresh shell to switch profiles. Mixing settings from the old v1 expert-bank profile with v2 can stop the model from loading. The published engine does not install a system service or a machine-wide memory watchdog.

## 5. Check from a second terminal

~~~bash
curl -fsS http://127.0.0.1:8000/props | python -m json.tool
curl -fsS http://127.0.0.1:8000/v1/models
~~~

Expect `n_ctx` of 131072. Check `modalities.vision` before sending an image. The test below uses the advertised model ID. Run it once for text. For a screenshot, first set `export SCREENSHOT=/path/to/example.png` in this second terminal. Use a small local PNG or JPEG with a clearly visible heading and no private information.

~~~bash
python - <<'PY'
import base64, json, os, pathlib, urllib.request
url = "http://127.0.0.1:8000"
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

- **Text** has 131,072 positions in this profile. **Requests containing images** share 65,536 positions across history, images, thinking and output. Up to four PNG/JPEG images, 4,194,304 decoded pixels and 896 merged visual tokens per image. Crop large images and avoid extremely thin strips. Multimodal generation runs without speculative decoding.
- For HTTP 400, read the error, shorten the history or crop the screenshot and retry. A new conversation starts a new history. Client timeouts or compaction thresholds may be lower than the server's limits.
- If memory protection stops startup, inspect available memory, VRAM and other users of the board. Leave the limits intact. One monitored start on our test board exceeded the VRAM threshold. A later start with identical files succeeded.
- To revert, stop this foreground process with Ctrl+C, wait for it to exit, open a fresh terminal in the old engine directory and restore the old launch command. Check `/v1/models` and send a text request. No model conversion is needed.

## What we tested

We built a clean checkout on a 16 GB BC-250 with CachyOS and Mesa RADV, using a local Git bundle and verified v2 files. The server tests passed. All 391 compiled shaders matched our running installation. We used an isolated local port and kept the board's memory and temperature protections active.

| Short startup check | Observed reply | Lowest sampled available system memory |
|---|---|---:|
| 128K profile above with the projector | `READY` and the exact screenshot heading `Export / 26` | 1,524 MiB |
| Previous v1.1.1 64K text command with the new executable | `READY` | 1,411 MiB |

These are short checks with existing drivers and packages. Memory use changes with the workload. **256K, 512K and 1M are experimental lab results only.** The 1M run continued a cached text session. This guide covers the daily profile.
