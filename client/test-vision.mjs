import assert from "node:assert/strict";
import test from "node:test";
import { projectRequest } from "./request.mjs";
import { projectScreens, toolWindow } from "./vision.mjs";

const user = content => ({ role: "user", content });
const image = { type: "image", data: "eA==", mimeType: "image/png" };
const capture = text => ({ role: "toolResult", toolName: "browser", isError: false,
  content: [{ type: "text", text }, image] });
const assistant = totalTokens => ({ role: "assistant", content: [], usage: { totalTokens } });
const screenshot = { type: "image_url", image_url: { url: "data:image/png;base64,eA==" } };

test("temporary tool window restores all text after one response and keeps saved usage intact", () => {
  const request = user("Review the current page.");
  const messages = [user("Early instructions."), assistant(80000), request, assistant(81234), capture("Page")];
  const before = structuredClone(messages);
  const window = toolWindow(messages, "", () => 10);
  assert.equal(window.length, 3);
  assert.match(window[0].content[1].text, /Temporary screenshot/);
  assert.equal(window[1].usage.totalTokens, 0);
  assert.equal(window[2].content[1], image);
  const restored = toolWindow([...messages, assistant(2000)], "", () => 10);
  assert.equal(restored[0].content, messages[0].content);
  assert.equal(restored[2], request);
  assert.match(restored[4].content[1].text, /Capture omitted/);
  assert.deepEqual(messages, before);
});

test("identical browser captures retain fresh text and reset at the next user turn", () => {
  const input = [user("Inspect."), capture("Before"), capture("After"), user("Repeat."), capture("Again")];
  const output = projectScreens(input);
  assert.equal(output[1].content[1], image);
  assert.equal(output[2].content[0].text, "After");
  assert.match(output[2].content[1].text, /byte-identical/);
  assert.equal(output[4].content[1], image);
  assert.equal(input[2].content[1], image);
});

test("synthetic tool images stay with their turn during initial projection and overflow retry", () => {
  const prior = user("Previous task.");
  const current = [user("Read the PNG."),
    { role: "assistant", tool_calls: [{ id: "c1", type: "function" }] },
    { role: "tool", tool_call_id: "c1", content: "image" },
    user([{ type: "text", text: "Attached image(s) from tool result:" }, screenshot])];
  const messages = [prior, ...current];
  const { full, retry } = projectRequest({ messages }, 131072, () => assert.fail("indexed an image"));
  assert.deepEqual(full.messages, messages);
  assert.deepEqual(retry.messages, current);
  // An old large group cannot leave behind its synthetic user message.
  const next = [user("x".repeat(90000)), ...current.slice(1), user([screenshot])];
  assert.deepEqual(projectRequest({ messages: next }, 131072).full.messages, next.slice(-1));
});

test("current image count and data URLs are validated before model access", () => {
  const check = parts => projectRequest({ messages: [user(parts)] }, 131072);
  assert.throws(() => check(Array(5).fill(screenshot)), /four images/);
  assert.throws(() => check([{ type: "image_url", image_url: { url: "file:unavailable.png" } }]), /PNG or JPEG/);
  assert.equal(check(Array(4).fill(screenshot)).full.messages[0].content.length, 4);
});
