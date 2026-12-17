const norm = p => p.replaceAll("\\", "/").toLowerCase();

// Stops an agent that repeats itself. A call counts as a repeat while nothing new has happened since: a change
// the session has not seen before (other file content, other command) starts a fresh count, so test-fix-test is fine.
export class LoopGuard {
  constructor() { this.reset(); }
  reset() { this.count = new Map(); this.seen = new Set(); this.blocks = 0; this.file = null; this.fileRun = 0; this.writes = []; }
  key(tool, input) {
    if (tool === "read" && input && typeof input === "object" && !Array.isArray(input)) {
      // Comparison only. Pi expands @, ~, drive and URI prefixes before
      // resolving a path. Never expose a special prefix or change the call.
      input = Object.fromEntries(Object.keys(input).sort().map(k => [k, input[k]]));
      if (typeof input.path === "string" && input.path.startsWith("./")) {
        const path = input.path.replace(/^(?:\.\/)+/, "");
        if (/^[A-Za-z0-9_.-][A-Za-z0-9_./-]*$/.test(path) &&
            path.split("/").every(p => p && p !== "." && p !== "..")) input.path = path;
      }
    }
    return tool + "\0" + JSON.stringify(input, (k, v) => k === "timeout" ? undefined : v);
  }
  check(tool, input) {
    const key = this.key(tool, input), n = (this.count.get(key) ?? 0) + 1;
    const path = tool === "write" ? norm(String(input.path ?? "")) : null;
    const run = path && path === this.file ? this.fileRun + 1 : path ? 1 : 0;
    const limit = tool === "write" || tool === "edit" ? 3 : 4;
    // A changed comment or a read-back is not progress on a write-only cycle.
    // Keep paths only. Other work (including a test, an edit or inspecting a
    // different file) breaks this streak. A blocked request cannot reset it.
    const writes = this.writes;
    const cycle = path && writes.length === 7 && new Set([...writes, path]).size <= 2;
    if (n < limit && run < 6 && !cycle) {
      if (path) {
        writes.push(path);
        if (writes.length > 7) writes.shift();
      } else if (tool !== "read" || !writes.includes(norm(String(input.path ?? "")))) {
        writes.length = 0;
      }
      if (["write", "edit", "bash"].includes(tool) && !this.seen.has(key)) { this.seen.add(key); this.count.clear(); this.blocks = 0; }
      this.count.set(key, (this.count.get(key) ?? 0) + 1);
      this.file = path; this.fileRun = run;
      return undefined;
    }
    this.blocks++;
    const stop = this.blocks >= 3;
    if (tool === "read") {
      return { stop, reason: "Repeated read blocked. This request was not executed. Use the results already available. " +
        "If essential information is still missing, say what is missing. Do not retry the same read." };
    }
    if (cycle && n < limit && run < 6) {
      return { stop, reason: "Write blocked. Seven writes to at most two files with no independent check. " +
        "Run the relevant test with bash, inspect the failure or report the blocker. Do not rewrite the files again." };
    }
    return { stop, reason: (n >= limit
      ? `Loop stopped: you already made exactly this ${tool} call ${n - 1} times and nothing changed in between. It was NOT executed again. `
      : `Loop stopped: you rewrote ${input.path} ${run - 1} times in a row without running or reading anything. It was NOT written again. `) +
      "Writing a file does not run it. To run a command use the bash tool, for example: npm test. If you cannot continue, tell the user what is missing and stop." };
  }
}

// Only project onto the active request. No inferred success, automatic
// retries, new permissions or changes to the saved user's message.
const interrupted = "[Pi recovery] An interrupted tool may already have changed state. An abort does not imply rollback. Check the actual state first. If the requested change is present, do not repeat it, even for verification. Report the verified result. Retry only if you verified it is still needed and safe. If uncertain, ask.";
function interruptedBatch(calls, batch) {
  for (const call of calls) {
    if (!["bash","edit","write"].includes(call.name) || !call.id) continue;
    const results = batch.filter(r => r.toolCallId === call.id);
    if (results.length !== 1 || calls.filter(c => c.id === call.id).length !== 1) continue;
    const r = results[0];
    // Pi 1.9.1 may also report an abort before entering execute().
    if (r.toolName !== call.name || r.isError !== true || !Array.isArray(r.content) ||
        !Number.isFinite(r.durationMs) || r.durationMs < 0) continue;
    const last = r.content.at(-1);
    if (last?.type === "text" && /(?:^|\n)(?:Command|Operation) aborted\r?\n?$/.test(last.text)) return true;
  }
  return false;
}

// Reconstruct the same historical prefixes on later turns. Each interruption
// affects only the next user message, even across a second interrupted read.
export function interruptionNotice(messages) {
  let copy = messages, calls = [], batch = [], pending = false;
  for (let i=0; i<messages.length; i++) {
    const m = messages[i];
    if (m.role === "toolResult") batch.push(m);
    if (m.role !== "assistant" && m.role !== "user") continue;
    pending ||= interruptedBatch(calls, batch);
    batch = [];
    calls = [];
    if (m.role === "assistant") {
      calls = Array.isArray(m.content) ? m.content.filter(p => p.type === "toolCall") : [];
      if (!calls.length && m.stopReason === "stop") pending = false;
      continue;
    }
    if (!pending) continue;
    pending = false;
    const parts = typeof m.content === "string" ? [{type:"text", text:m.content}] : m.content;
    if (!Array.isArray(parts) || parts.some(p => p.text === interrupted)) continue;
    if (copy === messages) copy = messages.slice();
    copy[i] = {...m, content:[...parts,{type:"text", text:interrupted}]};
  }
  return copy;
}
