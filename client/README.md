# HOTROD Pi client

Run a HOTROD-compatible server on the same host at http://127.0.0.1:8080/v1. The client needs Node.js 22+ and Pi 1.9.1 or a version compatible with its custom provider configuration. If needed, install Pi in your Node environment with `npm install -g @earendil-works/pi-coding-agent@1.9.1`. Run Pi in a trusted working directory. Its coding tools can change files and run commands.

From the repository root, start the bridge and leave it running.

~~~sh
node client/start.mjs
~~~

Open a second terminal in your project and run Pi. This creates a separate Pi session directory and leaves your regular Pi profile alone.

~~~sh
export PI_CODING_AGENT_DIR="$HOME/.hotrod-pi"
pi --provider hotrod-local --model hotrod-coder-v2
~~~

In PowerShell:

~~~powershell
$env:PI_CODING_AGENT_DIR = Join-Path $HOME '.hotrod-pi'
pi --provider hotrod-local --model hotrod-coder-v2
~~~

Add `-c` to continue a saved session. Restart Pi after restarting the bridge or changing the server profile. If the server exposes several models, set `HOTROD_MODEL` before starting the bridge. The bridge checks `modalities.vision` at startup. Pass `--text-only` to disable attachments. The bridge replaces its generated `models.json` on startup and creates `settings.json` only if missing. Use `HOTROD_PI_DIR` and the matching `PI_CODING_AGENT_DIR` to keep independent bridge sessions in separate directories.

The bridge advertises the server's reported `n_ctx` at `/props` and accepts 131,072, 262,144, 524,288 and 1,048,576 positions. Each limit includes the response. The client reserves room for up to 12,288 output tokens. Pi can compact a session near its reported limit. The generated settings allow two hours for long requests. In existing bridge profiles check `httpIdleTimeoutMs` is 7200000. A single request body is limited to 64 MiB.

For long pasted text, the bridge adds optional, bounded quotations from actual user messages. Pi retains the original messages. The index searches chat text only. It does not read project files or tool results.

Attach a PNG or JPEG screenshot using Pi's normal image attachment. Image requests use a temporary window of up to 65,536 positions, with the current turn and the newest complete earlier turns that fit. For a server-reported overflow the bridge can retry with the current turn only. Pi's saved text history remains available to future text requests. To reference an earlier screenshot visually, attach it again. The server decides exact token usage and requires the corresponding vision support. This client accepts screenshots you supply through Pi.

Run the included tests:

~~~sh
node --test client/test-history.mjs client/test-projection.mjs client/test-bridge.mjs
~~~
