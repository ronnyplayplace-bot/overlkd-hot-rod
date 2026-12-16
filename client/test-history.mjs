import assert from "node:assert/strict";
import { Buffer } from "node:buffer";
import test from "node:test";
import { historyHints } from "./history.mjs";

const user = content => ({ role: "user", content });
const noise = Array.from({ length: 460 }, (_, i) =>
  `rack section item=${i} tag NODE-${i} count=${(i * 73) % 161}`);
const document = (...rows) => [...noise.slice(0, 120), ...rows, ...noise.slice(120)].join("\n");

test("exact identifiers, linked facts, repeated rows, and revision history", () => {
  const sources = [
    user(document("connect JADE to AMBER", "connect AMBER to ONYX", "vote JADE pearl",
      "vote JADE-61 soot", "vote JADE pearl", "voltage JADE revision 6 review 42")),
    user(document("connect ONYX to OPAL", "vote JADE gold", "voltage JADE revision 7 signed 36")),
    user("voltage JADE revision 8 withdrawn 41"),
    { role: "assistant", content: "vote JADE invented" },
    { role: "tool", content: "connect OPAL to invented" },
    user("Follow connect links starting JADE. Find every vote and the signed voltage revision for JADE."),
  ];
  const original = JSON.stringify(sources);
  const hints = historyHints(sources);
  assert.match(hints, /connect JADE to AMBER[\s\S]*connect AMBER to ONYX[\s\S]*connect ONYX to OPAL/);
  assert.equal(hints.match(/vote JADE pearl/g)?.length, 2);
  assert.match(hints, /vote JADE gold/);
  assert.match(hints, /revision 6 review 42[\s\S]*revision 7 signed 36[\s\S]*revision 8 withdrawn 41/);
  assert.doesNotMatch(hints, /JADE-61|invented/);
  assert.equal(JSON.stringify(sources), original);
  assert.equal(historyHints(sources), hints);
});

test("supports a document inside the current multipart request and preserves source locations", () => {
  const hints = historyHints([user([
    { type: "image_url", image_url: { url: "data:image/png;base64,untrusted" } },
    { type: "text", text: document("  Überschrift ΩMEGA = zwölf  ") },
    { type: "text", text: "What is the Überschrift ΩMEGA?" },
  ])]);
  assert.match(hints, /\[1:2:121:1\]   Überschrift ΩMEGA = zwölf  \n/);
  assert.doesNotMatch(hints, /base64|untrusted/);
});

test("bounds multi-byte output and quotes original windows from long lines", () => {
  const crowded = document(...Array.from({ length: 40 }, (_, i) =>
    `bearing γέφυρα ${i} ${"縦横 ".repeat(120)}`));
  const sources = [user(crowded), user("bearing γέφυρα")];
  const hints = historyHints(sources);
  assert.match(hints, /bearing γέφυρα/);
  assert.ok(Buffer.byteLength(hints) <= 4096);
  for (const match of hints.matchAll(/^\[1:1:(\d+):(\d+)\] (.*)$/gm)) {
    const [, line, column, quotation] = match;
    assert.equal(crowded.split("\n")[Number(line) - 1].slice(Number(column) - 1, Number(column) - 1 + quotation.length), quotation);
  }
});

test("empty, short, malformed and unrelated inputs yield no hint", () => {
  assert.equal(historyHints(undefined), "");
  assert.equal(historyHints([null, user({}), { role: "tool", content: document("ghost") }]), "");
  assert.equal(historyHints([user("apricot"), user("apricot?")]), "");
  assert.equal(historyHints([user(document("apricot")), user("zebra?")]), "");
});
