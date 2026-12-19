# HOTROD Pi client

This bridge connects Pi 1.9.1 to HOTROD-CODER v2 Large on the same host. It checks the active server profile, quotes relevant lines from long pasted documents and keeps screenshots within a separate image window.

## Start

Use Node.js 22 or newer and Pi 1.9.1. Install Pi if needed with `npm install -g @earendil-works/pi-coding-agent@1.9.1`. Start the [HOTROD server](../INSTALL.md) on loopback port 8080. In the repository root, run the bridge and leave it open.

~~~sh
node client/start.mjs
~~~

Open a second terminal in a trusted working directory. Pi's coding tools can run commands and modify files with your account's permissions. For a first check without tools, run the following in a POSIX shell.

~~~sh
export PI_CODING_AGENT_DIR="$HOME/.hotrod-pi"
pi --provider hotrod-local --model hotrod-coder-v2 --no-tools -p "Reply OK."
~~~

In PowerShell, use these commands.

~~~powershell
$env:PI_CODING_AGENT_DIR = Join-Path $HOME '.hotrod-pi'
pi --provider hotrod-local --model hotrod-coder-v2 --no-tools -p "Reply OK."
~~~

For interactive work, run `pi --provider hotrod-local --model hotrod-coder-v2` in the same terminal. Add `-c` to continue the last session in this directory. Keep `--no-tools` if you want to disable tools.

## Profile and upgrades

The bridge creates a dedicated profile under `~/.hotrod-pi`. Each start updates `models.json` with a fresh loopback address and key, and installs the Pi extension in `extensions/hotrod-local/`. Keep this directory private. Leave extension loading enabled for the tool checks, screenshot handling and batch behavior described below.

For a separate profile set `HOTROD_PI_DIR` before starting the bridge and set `PI_CODING_AGENT_DIR` to the same directory before running Pi. The bridge creates `settings.json` only if missing. For an existing profile, check `httpIdleTimeoutMs` is 7200000. New profiles use a two-hour timeout, disable automatic retries and reserve 12,544 positions for compaction.

Set `HOTROD_MODEL` to select the upstream ID when the local server lists multiple models. Use the v2 tokenizer because the no-tool bias depends on its tool-call token. The provider name and Pi model alias stay the same. Restart both the bridge and Pi after changing the server profile. To stop, exit Pi and press Ctrl+C in the bridge terminal.

## Text and tools

The bridge reads `n_ctx` at `/props` and accepts 131,072, 262,144, 524,288 or 1,048,576 positions. Auto uses the limit advertised by the server. Each limit includes the response. The client requests up to 12,288 output tokens. Near the edge it lets the server enforce the remaining budget after tokenization. A request body can contain up to 64 MiB.

A pasted text part of at least 8,192 characters activates local search. The bridge adds short quotations with message, part, line and column references. It scans user messages only. The original conversation remains in Pi. Search can miss relevant lines, so check important results against the source.

The first-pass quotation budget is at most 32 KiB. When a long request contains a recognized tool plan, the 512K and 1M profiles can repeat the same source lines after up to two tool results. The combined budget in bytes is at most one twelfth of the profile's position count, capped at 64 KiB. On a context overflow the bridge can retry once without quotations.

The extension recognizes standalone requests such as `No tools.` and some explicit numbered plans. For example, this plan limits the turn to `read` and `write`.

~~~text
1. Read parts.csv with read.
2. Use write to create totals.txt. No other tools.
3. Return only the result.
~~~

The check restricts tool names. It cannot enforce file names, call order or intent. Wording, quotations and code blocks can affect recognition. Use Pi's `--no-tools` or `--tools` switches for a fixed tool set. Repeated identical calls can trigger the loop guard. Pi uses its standard tools and permissions.

For completed print and JSON runs, Pi can defer threshold compaction until the next resume. The answer must contain text and no outstanding tool calls or queued messages. Overflow recovery, manual compaction and interactive sessions retain normal Pi behavior.

## Images

Enable vision on the server before starting the bridge. The bridge checks `modalities.vision` at startup. Use `node client/start.mjs --text-only` to disable attachments. Attach up to four PNG or JPEG files through Pi, for example with `pi --no-tools -p @screen.png "Describe this screenshot."`.

The image window shares 65,536 positions across text, tools, images and the response. For manual images the bridge keeps the current turn intact and adds complete earlier turns as space permits. A conservative estimate can reject large requests before inference. On a server context overflow the bridge can retry with the current turn alone. Shorten the request or start a separate image session if it still exceeds the limit.

A tool returning a screenshot in a long session can use a temporary window. Pi restores the text history after the response. A later text turn omits earlier image data. Attach a screenshot again to inspect it visually. Browser automation requires the optional tool below or a compatible Pi extension.

## Optional browser check

Start a trusted, self-contained development app on an explicit loopback port. Start the server **with vision** and the bridge as above. From the repository root in another terminal, with the same Pi profile, install the extension separately. This example uses a POSIX shell and a project already running on port 5173.

~~~sh
TOOLS="$HOME/.hotrod-tools-1.4.2"
mkdir -p "$TOOLS"
cp client/browser.mjs "$TOOLS/browser.mjs"
npm install --prefix "$TOOLS" --ignore-scripts --no-save --no-package-lock playwright@1.56.1
node "$TOOLS/node_modules/playwright/cli.js" install chromium --only-shell
cp client/test-browser.mjs "$TOOLS/test-browser.mjs"
HOTROD_TEST_BROWSER=1 node --test "$TOOLS/test-browser.mjs"
export HOTROD_PREVIEW_URL=http://127.0.0.1:5173/
export PI_CODING_AGENT_DIR="$HOME/.hotrod-pi"
pi --provider hotrod-local --model hotrod-coder-v2 -e "$TOOLS/browser.mjs" --tools browser -p "Use the browser tool and describe the initial screen."
~~~

Use your app's actual address. Install Chromium's OS dependencies if needed. Omit `--tools browser` to allow Pi's usual coding tools too. Omit `-e` to leave this extension off. Each call opens a clean Chromium context, runs up to 12 click, fill, key or reload steps and returns text, page exceptions and a JPEG. Include the whole interaction in one call. No login or save state carries over. The extension limits requests to the preview origin and blocks WebSockets. Avoid remote dependencies, hot reload and redirects. This is a developer tool for trusted local code. It does not isolate your machine. Check actions and screenshots yourself.

On an eligible browser capture following a successful write or edit, the client can temporarily replace earlier tool exchanges in that turn with a changed-path list. The prompt and browser group stay visible. A new edit, failed tool or ambiguous pairing disables that shortcut. Earlier results can matter for correctness. Inspect the saved session when in doubt. The 64K image limit still applies.

New profiles start on high. Select `--thinking off`, `low`, `medium`, `high` or `xhigh`. The bridge requests 384, 1,024, 4,096 and 6,144 thinking tokens respectively for the four enabled levels after the half-output cap. These are request budgets. Actual generation varies.

## Tests

From the repository root, run the local checks with Node.js.

~~~sh
node --test client/test-history.mjs client/test-projection.mjs client/test-bridge.mjs client/test-policy.mjs client/test-vision.mjs client/test-profile.mjs client/test-pi.mjs client/test-review.mjs
~~~

The Pi integration test runs when `HOTROD_PI_CLI` points to the installed Pi 1.9.1 Node entry file. It uses a temporary profile, a loopback mock server, an actual Pi file read and a tiny PNG. It checks tool blocking, source quotations, image transport, post-answer deferral and resume. It requires no model or GPU.
