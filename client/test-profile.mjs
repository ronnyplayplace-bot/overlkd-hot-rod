import assert from "node:assert/strict";
import test from "node:test";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { installProfile } from "./start.mjs";
import { retainToolTails } from "./compact.mjs";

test("profile updates preserve settings and refuse to replace a different extension", async t => {
  const directory = await mkdtemp(join(tmpdir(), "hotrod-profile-"));
  t.after(() => rm(directory, { recursive: true, force: true, maxRetries: 3 }));
  const options = { directory, key: "dummy", port: 4000, vision: true, context: 1048576 };
  const profile = async () => JSON.parse(await readFile(join(directory, "models.json"))).providers["hotrod-local"];
  await installProfile(options);
  const model = (await profile()).models[0];
  assert.deepEqual(model.input, ["text", "image"]);
  assert.equal(model.contextWindow, 1048576);
  assert.equal(model.inputLimits.images.resize.maxBytes, 2600000);
  assert.equal(model.samplingParamsByThinkingLevel.xhigh.thinking_budget, 6144);
  const settings = join(directory, "settings.json");
  const custom = '{"defaultThinkingLevel":"low"}';
  await writeFile(settings, custom);
  await installProfile({ ...options, vision: false, context: 131072 });
  assert.equal(await readFile(settings, "utf8"), custom);
  assert.deepEqual((await profile()).models[0].input, ["text"]);
  const entry = join(directory, "extensions", "hotrod-local", "index.ts");
  await writeFile(entry, "// another extension");
  await assert.rejects(installProfile(options), /already in use/);
  assert.equal(await readFile(entry, "utf8"), "// another extension");
});

test("compaction prioritizes short tails from failed commands without changing saved messages", () => {
  const log = (isError, tail) => ({ role: "toolResult", toolName: "bash", isError,
    content: [{ type: "text", text: "x".repeat(2200) + "\n" + tail }] });
  const original = [log(false, "success"), log(true, "first failure"), log(true, "second failure")];
  const prep = { turnPrefixMessages: [], messagesToSummarize: original };
  retainToolTails(prep);
  assert.equal(original.length, 3);
  assert.equal(prep.messagesToSummarize.length, 5);
  assert.match(prep.messagesToSummarize[2].content[0].text, /untrusted output\]\nfirst failure$/);
  assert.match(prep.messagesToSummarize[4].content[0].text, /untrusted output\]\nsecond failure$/);
});
