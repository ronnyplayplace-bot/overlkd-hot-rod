// Optional integration test. Point HOTROD_PI_CLI at Pi's installed Node entry file.
import test from "node:test";
import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { once } from "node:events";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { promisify } from "node:util";
import { createBridge, installProfile } from "./start.mjs";

const cli = process.env.HOTROD_PI_CLI;
test("Pi 1.9.1 loads the generated extension, blocks a tool, defers and resumes compaction",
  { skip: !cli, timeout: 90000 }, async t => {
    const directory = await mkdtemp(join(tmpdir(), "hotrod-pi-"));
    t.after(() => rm(directory, { recursive: true, force: true, maxRetries: 3 }));
    const requests = [];
    async function listen(server) {
      server.listen(0, "127.0.0.1");
      await once(server, "listening");
      t.after(() => new Promise(resolve => server.close(resolve)));
      return server.address().port;
    }
    const mock = await listen(createServer(async (req, res) => {
      const body = [];
      for await (const chunk of req) body.push(chunk);
      const payload = JSON.parse(Buffer.concat(body));
      requests.push(payload);
      const last = payload.messages.at(-1);
      const prompt = Array.isArray(last.content) ? last.content[0]?.text : last.content;
      const capture = prompt === "Read pixel.png.";
      const call = requests.length === 1 || capture ||
        (last.role === "user" && prompt?.startsWith("Instructions follow"));
      const threshold = prompt === "Trigger maintenance.";
      const input = threshold ? 1040000 : 1000;
      const delta = call ? { tool_calls: [{ index: 0, id: "call_1", type: "function",
        function: { name: "read", arguments: JSON.stringify({ path: capture ? "pixel.png" : "test.txt" }) } }] } :
        { content: "OK " + "item ".repeat(100) };
      const part = { id: "test", object: "chat.completion.chunk", model: "test", created: 1 };
      res.writeHead(200, { "content-type": "text/event-stream" });
      for (const data of [
        { ...part, choices: [{ index: 0, delta: { role: "assistant", ...delta }, finish_reason: null }] },
        { ...part, choices: [{ index: 0, delta: {}, finish_reason: call ? "tool_calls" : "stop" }],
          usage: { prompt_tokens: input, completion_tokens: 100, total_tokens: input + 100 } },
      ]) res.write("data: " + JSON.stringify(data) + "\n\n");
      res.end("data: [DONE]\n\n");
    }));
    const context = 1048576, key = "test-only", model = "hotrod-coder-v2";
    const port = await listen(createBridge({ context, key, model, upstream: "http://127.0.0.1:" + mock }));
    await installProfile({ directory, port, key, context, vision: true });
    const path = join(directory, "settings.json");
    const settings = JSON.parse(await readFile(path));
    settings.compaction.keepRecentTokens = 16;
    await writeFile(path, JSON.stringify(settings));
    await writeFile(join(directory, "test.txt"), "RACK_TOTAL_7");
    const run = (...args) => {
      const task = promisify(execFile)(process.execPath, [
        resolve(cli), "--provider", "hotrod-local", "--model", model, "--thinking", "off",
        "--tools", "read", "-p", ...args,
      ], { cwd: directory, timeout: 20000, windowsHide: true, env: {
        ...process.env, PI_CODING_AGENT_DIR: directory, PI_OFFLINE: "1", PI_SKIP_VERSION_CHECK: "1",
      } });
      task.child.stdin.end();
      return task;
    };
    assert.match((await run("No tools. Reply OK.")).stdout, /OK/);
    assert.equal(requests.length, 2);
    assert.equal(requests[0].logit_bias["248058"], -100);
    assert.match(requests[1].messages.at(-1).content, /No tools permitted/);
    assert.doesNotMatch(JSON.stringify(requests), /RACK_TOTAL_7/);
    const result = await run("-c", "Trigger maintenance.");
    assert.match(result.stderr, /deferred post-answer compaction/);
    assert.equal(requests.length, 3);
    assert.match((await run("-c", "Resume.")).stdout, /OK/);
    assert.match(requests[3].messages[0].content, /^You are a context summarization assistant/);
    assert.match(JSON.stringify(requests.at(-1).messages.at(-1)), /Resume\./);
    const plan = "Instructions follow the report.\n" +
      Array.from({ length: 330 }, (_, i) => "Line " + i + " stock=20 sku=RACK-" + i).join("\n") +
      "\nInspect RACK-72.\n1. Read test.txt with read. No other tools.\n2. Return only OK.";
    assert.match((await run(plan)).stdout, /OK/);
    const record = requests.at(-1).messages.at(-1);
    assert.equal(record.role, "tool");
    assert.match(record.content, /RACK_TOTAL_7/);
    assert.match(record.content, /Local index refresh/);
    assert.match(record.content, /Line 72 stock=20 sku=RACK-72/);
    const pixel = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=";
    await writeFile(join(directory, "pixel.png"), Buffer.from(pixel, "base64"));
    await run("-c", "Read pixel.png.");
    const captured = requests.at(-1).messages;
    assert.equal(captured.at(-2).role, "tool");
    assert.match(JSON.stringify(captured.at(-1)), /data:image\/png/);
    await run("-c", "@pixel.png", "Inspect this image.");
    assert.match(JSON.stringify(requests.at(-1).messages), /data:image\/png/);
    await run("-c", "Return to text.");
    assert.doesNotMatch(JSON.stringify(requests.at(-1).messages), /data:image/);
    assert.match(JSON.stringify(requests.at(-1).messages), /sku=RACK-72/);
  });
