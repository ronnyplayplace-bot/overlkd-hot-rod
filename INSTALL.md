# Run HOT ROD v1.3.0 on an AMD BC-250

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
git clone --branch v1.3.0 --single-branch https://github.com/ronnyplayplace-bot/overlkd-hot-rod.git hotrod-1.3.0
cd hotrod-1.3.0/engine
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

Use Ctrl+C and wait for exit before switching. In the same shell, select one of the following values and run the second command. The launcher clears inherited HR_ and P36_ tuning variables for the child process. It leaves board settings unchanged.

~~~bash
CONTEXT=1M
bash ../hotrod --model "$MODEL" --tier "$TIER" --context "$CONTEXT" "${VISION[@]}"
~~~

| Manual selection | Total text positions | Acceleration |
|---|---:|---|
| 128K (default) | 131,072 | MTP draft 5, margin 1.0 |
| 256K | 262,144 | Target model only |
| 512K | 524,288 | Target model only |
| 1M | 1,048,576 | Target model only |

All four use the same Large weights, Q8 keys, Q4 values, 512-token prefill chunks and NVMe attention tier. The three longer profiles use the tested reserve configuration. It switches off MTP, lookup and copyrun before allocation. No automatic switching. The engine attends to a selected subset of older positions. A large window does not guarantee exact recall.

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
- If memory protection stops startup, inspect available memory, VRAM and other users of the board. Leave the limits intact. One monitored start on our test board exceeded the VRAM threshold. A later start with identical files succeeded.
- To revert, stop this foreground process with Ctrl+C, wait for it to exit, open a fresh terminal in the old engine directory and restore the old launch command. Check `/v1/models` and send a text request. No model conversion is needed.

To return to fast mode, restart without `--context`, check `n_ctx=131072`, look for `BCQ MTP loaded` and repeat the READY request. For the [original smaller v2](https://huggingface.co/overlkd/HOTROD-CODER-v2-BCQ), use its [matching v1.2.0 guide](https://github.com/ronnyplayplace-bot/overlkd-hot-rod/blob/v1.2.0/INSTALL.md).

## Pi and source lookup

Follow the [Pi client guide](client/README.md) to enable local source quotations and temporary screenshot requests. Restart the bridge and Pi after changing profiles. The bare HTTP server does not build the client index. Use a two-hour request timeout for long work. The server listens on loopback and has no authentication. Keep it private. The launcher installs no service or system watchdog.

## Measurements

These are checkpoints in **one growing Pi High session** on the BC-250 using the Large 1M profile, with the local index and no MTP. Each row describes a growth step inside that profile. Rates are tokens per second for fresh prefill and generation.

| Input positions | Reused | Prefill | Decode |
|---:|---:|---:|---:|
| 133,995 | 0 | 818.0 | 74.5 |
| 264,860 | 143,311 | 635.5 | 63.7 |
| 527,071 | 269,260 | 433.4 | 51.5 |
| 1,027,824 | 531,952 | 240.0 | 37.1 |

The last growth step added 495,872 fresh positions in a task taking 34 min 59 s. Follow-ups took 24.9 and 16.5 s. The session reached 1,031,810 input plus 429 output positions. It covered 23,750 structured records. The index quoted all 109 required lines. Twelve task checks passed after resuming one early tool error. This measures assisted retrieval in a warm session. Cold 1M input, general coding reliability and images alongside a million positions are unverified.

A separate short coding run with 128K MTP reached 144.2 tokens/s. Short code in the 1M configuration reached 84.7 tokens/s. Workloads differed. Neither rate predicts sustained throughput near the context limit.

The image test read a marker with 65,034 fresh positions and rejected 65,965. In a separate session after 72,884 text positions, temporary screenshots worked and rebuilding text took about 85–100 s. Allow extra time after switching back. The long tests used the Studio Pi integration. The portable client includes the source index and screenshot attachments.

## Installation check

We built the release source on CachyOS with existing drivers, build dependencies and verified model files. The engine's server and tool tests passed. All 391 compiled shaders matched the reference installation. We started the default, 256K, 512K, 1M and explicit 128K profiles in order. Each reported the requested capacity and answered READY. Both the default and 1M read the test image correctly and returned to text. The 128K restart loaded MTP again. These short startup checks verify profile selection and rollback. They do not measure throughput at each individual limit.

We also ran Pi 1.9.1 on Windows through a loopback SSH tunnel to the clean 1M server. Pi answered ORCHID, read 8427 from a PNG and recalled ORCHID on the next text turn after resuming. This short test checks the portable client path. It does not repeat the full long-session measurement.
