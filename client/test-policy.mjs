import assert from "node:assert/strict";
import test from "node:test";
import { directOnly, namedPlan, planHint } from "./direct.mjs";
import { register } from "./hooks.mjs";
import { annotator } from "./projection.mjs";
import { MAX_OUTPUT, projectRequest } from "./request.mjs";

const plan = "1. Read parts.csv with read.\n2. Use write to create out.txt. No other tools.\n3. Return only the result.";
const doc = "Instructions follow the report.\n" + Array.from({ length: 400 }, (_, i) =>
  "Object " + (i === 55 || i === 123 ? "PARCEL" : "OTHER-" + i) + " series 23 selected\n").join("") + plan + " PARCEL";
const user = content => ({ role: "user", content });

test("only explicit plans restrict tools, including long standalone prohibitions", () => {
  assert.deepEqual(namedPlan(doc), ["read", "write"]);
  assert.deepEqual(namedPlan(plan), ["read", "write"]);
  for (const text of [
    "Translate this example:\n" + plan + "\nNow use grep on another file.",
    plan.replace("Use write to", "Use write and edit to"),
    plan.replace("Use write to", "Use read-only mode to"),
    "> " + plan.replaceAll("\n", "\n> "), plan + "\nNow use bash.",
    "Do not use any tools.\n" + doc, doc + "\nNo tools. Explain this document.",
    "Please review this text:\n" + plan + "\nTell me how to improve this prompt.",
  ]) {
    assert.equal(namedPlan(text), null);
    assert.equal(planHint(text), "");
  }
  assert(directOnly(doc + "\nNo tools."));
  assert(directOnly("Keine Werkzeuge.\n" + doc));
  assert(!directOnly(doc));
  assert(!directOnly("\x60\x60\x60text\n" + "long\n".repeat(2200) + "No tools.\n\x60\x60\x60\nUse read to verify."));
});

test("repeated evidence stays in budget with stable incremental and rebuilt prefixes", () => {
  for (const context of [131072, 262144, 524288, 1048576]) {
    const project = annotator(), messages = [];
    let previous = [];
    for (let i = 0; i < 6; ++i) {
      const content = doc.replaceAll("PARCEL", "ITEM-" + i);
      for (const event of [user(content), { role: "assistant", content: "OK" },
        ...["A", "B", "C"].map(content => ({ role: "tool", content }))]) {
        messages.push(event);
        const result = project(messages, context);
        assert.deepEqual(result.output.slice(0, -1), previous);
        assert(result.used <= Math.min(65536, Math.floor(context / 12)));
        if (i === 0 && event.content === "A") {
          if (context >= 524288) assert.match(result.output.at(-1).content, /^A\n\n\[Local index refresh/);
          else assert.equal(result.output.at(-1).content, "A");
        }
        if (event.content === "C") assert.equal(result.output.at(-1).content, "C");
        previous = result.output;
      }
    }
    assert.deepEqual(annotator()(messages, context).output, previous);
  }
});

test("no-tool bias survives overflow fallback and compaction bypasses indexing", () => {
  const request = { messages: [user(doc), user("Find PARCEL. No tools.")], tools: [{}],
    logit_bias: { "11": 2 }, max_tokens: 1, stream: true };
  const { full, retry } = projectRequest(request, 1048576, annotator());
  assert.deepEqual(full.logit_bias, { "11": 2, "248058": -100 });
  assert.deepEqual(retry.logit_bias, full.logit_bias);
  assert.deepEqual(request.logit_bias, { "11": 2 });
  assert.equal(full.max_tokens, MAX_OUTPUT);
  assert.equal(full.stream_options.include_usage, true);
  const summary = { messages: [{ role: "system", content: "You are a context summarization assistant." }, user(doc)],
    max_tokens: 1 };
  const result = projectRequest(summary, 1048576, () => assert.fail("indexed a summary"));
  assert.equal(result.full.max_tokens, 4096);
  assert.equal(result.retry, null);
  assert.deepEqual(result.full.messages, summary.messages);
});

function hooks() {
  const handlers = {};
  register({ on: (name, fn) => { handlers[name] = fn; } }, () => 10);
  const ctx = { mode: "print", model: { provider: "hotrod-local", id: "hotrod-coder-v2", input: ["text", "image"] },
    hasPendingMessages: () => false, getSystemPrompt: () => "" };
  const send = (name, event = {}, overrides = {}) => handlers[name](event, { ...ctx, ...overrides });
  send("session_start");
  return send;
}

test("guard resets on each request, counts rejected repeats and leaves other providers alone", () => {
  const send = hooks();
  const read = { toolName: "read", input: { path: "parts.csv" } };
  const other = { toolName: "grep", input: { pattern: "stock" } };
  send("before_agent_start", { messageType: "user", prompt: plan });
  assert.equal(send("tool_call", read), undefined);
  for (let i = 0; i < 5; i++) assert(send("tool_call", other).block);
  assert(send("tool_call", other).terminate);
  send("before_agent_start", { messageType: "user", prompt: "No tools." });
  assert(send("tool_call", read).block);
  assert.equal(send("tool_call", read, { model: { provider: "another", id: "hotrod-coder-v2" } }), undefined);
  send("before_agent_start", { messageType: "user", prompt: "Inspect the project." });
  assert.equal(send("tool_call", other), undefined);
});

test("only one completed batch threshold is deferred, including in JSON mode", () => {
  const send = hooks();
  const compact = { reason: "threshold", signal: { aborted: false }, willRetry: false,
    preparation: { messagesToSummarize: [], turnPrefixMessages: [] } };
  const finish = (stopReason, content) => send("message_end", { message: { role: "assistant", stopReason, content } });
  const answer = [{ type: "text", text: "OK" }];
  for (const [stop, parts] of [["length", answer], ["error", answer], ["stop", []],
    ["stop", [{ type: "toolCall" }, ...answer]], ["toolUse", answer]]) {
    finish(stop, parts);
    assert.equal(send("session_before_compact", compact), undefined);
  }
  finish("stop", answer);
  for (const extra of [{ reason: "manual" }, { reason: "overflow" }, { willRetry: true }, { signal: { aborted: true } }])
    assert.equal(send("session_before_compact", { ...compact, ...extra }), undefined);
  for (const ctx of [{ mode: "interactive" }, { hasPendingMessages: () => true }])
    assert.equal(send("session_before_compact", compact, ctx), undefined);
  assert.deepEqual(send("session_before_compact", compact, { mode: "json" }), { cancel: true });
  assert.equal(send("session_before_compact", compact), undefined);
});

test("tool refresh keeps selector and value fields intact and does not change saved messages", () => {
  const input = user(doc.replace("PARCEL series 23 selected", "PARCEL version=4 amount=53"));
  const messages = [input, ...Array.from({ length: 3 }, () => ({ role: "tool", content: "ok" }))];
  const saved = structuredClone(messages);
  const project = annotator();
  const turn = project(messages, 1048576);
  assert.deepEqual(messages, saved);
  assert.equal(turn.count, 3);
  assert.ok(turn.used <= 65536);
  assert.deepEqual(project([input], 1048576).output[0], turn.output[0]);
  for (const result of turn.output.slice(1, 3)) {
    assert.match(result.content, /^ok\n\n\[Local index refresh/);
    assert.match(result.content, /Check field names and units/);
    assert.match(result.content, /PARCEL version=4 amount=53/);
  }
  assert.deepEqual(turn.output[3], messages[3]);
  for (const size of [131072, 262144]) {
    assert.deepEqual(project(messages, size).output.slice(1), messages.slice(1));
  }
});
