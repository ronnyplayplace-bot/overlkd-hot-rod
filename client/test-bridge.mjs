import { once } from "node:events";
import { createServer } from "node:http";
import test from "node:test";
import assert from "node:assert/strict";
import { createBridge } from "./start.mjs";
import { contextFromProps, projectRequest } from "./request.mjs";

const user = content => ({ role: "user", content });
const screenshot = { type: "image_url", image_url: { url: "data:image/png;base64,eA==" } };
const annotate = messages => ({ output: messages, used: 0 });

test("reads only supported server-reported text capacities", () => {
  for (const n_ctx of [131072, 262144, 524288, 1048576]) {
    assert.equal(contextFromProps({ default_generation_settings: { n_ctx } }), n_ctx);
  }
  assert.throws(() => contextFromProps({ n_ctx: 65536 }), /supported n_ctx/);
  assert.throws(() => contextFromProps({}), /supported n_ctx/);
});

test("vision omits whole old turns temporarily and keeps the current tool exchange intact", () => {
  const prior = user("archive ".repeat(12000));
  const recent = user("the latest file");
  const current = user([{ type: "text", text: "Inspect this." }, screenshot]);
  const call = { role: "assistant", tool_calls: [{ id: "call_1", type: "function" }] };
  const result = { role: "tool", tool_call_id: "call_1", content: "done" };
  const messages = [prior, recent, current, call, result];
  const before = JSON.stringify(messages);
  const projected = projectRequest({ messages, max_tokens: 30000 }, 1048576, annotate);
  assert.deepEqual(projected.full.messages, [recent, current, call, result]);
  assert.deepEqual(projected.retry.messages, [current, call, result]);
  assert.equal(projected.full.max_tokens, 12288);
  assert.equal(JSON.stringify(messages), before);
  const next = projectRequest({ messages: [...messages, user("continue in text")] }, 1048576, annotate);
  assert.equal(next.full.messages[0], prior);
  assert.match(JSON.stringify(next.full.messages), /Earlier image omitted/);
  assert.doesNotMatch(JSON.stringify(next.full.messages), /base64/);
  assert.throws(() => projectRequest({ messages: [current] }, 131072, annotate, false), /disabled/);
  const huge = user([{ type: "text", text: "alpha ".repeat(20000) }, screenshot]);
  assert.throws(() => projectRequest({ messages: [huge] }, 131072, annotate), /complete current image turn/);
});

async function listening(server, t) {
  t.after(() => new Promise(resolve => server.close(resolve)));
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  return `http://127.0.0.1:${server.address().port}`;
}

test("bridge streams upstream events and retries an indexed context overflow once", async t => {
  const received = [];
  const upstream = await listening(createServer(async (req, res) => {
    const chunks = [];
    for await (const chunk of req) chunks.push(chunk);
    received.push(JSON.parse(Buffer.concat(chunks).toString()));
    if (received.length === 1) {
      res.writeHead(400, { "content-type": "application/json" });
      res.end(JSON.stringify({ error: { code: "context_length_exceeded" } }));
      return;
    }
    res.writeHead(200, { "content-type": "text/event-stream" });
    res.write("data: first\n\n");
    res.end("data: [DONE]\n\n");
  }), t);
  const url = await listening(createBridge({ upstream, context: 131072, key: "example-key", model: "test-model" }), t);
  const unauthorized = await fetch(url + "/v1/models");
  assert.equal(unauthorized.status, 401);
  await unauthorized.text();
  const messages = [user("unused line\n".repeat(900) + "\nrecord TITAN = 34\n"), user("Find TITAN.")];
  const response = await fetch(url + "/v1/chat/completions", {
    method: "POST",
    headers: { authorization: "Bearer example-key", "content-type": "application/json" },
    body: JSON.stringify({ model: "test-model", messages, stream: true }),
  });
  assert.equal(response.status, 200);
  assert.match(response.headers.get("content-type"), /event-stream/);
  assert.equal(await response.text(), "data: first\n\ndata: [DONE]\n\n");
  assert.equal(received.length, 2);
  assert.match(received[0].messages.at(-1).content, /record TITAN = 34/);
  assert.deepEqual(received[1].messages, messages);
});
