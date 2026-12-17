export function retainToolTails(prep) {
  // Pi 1.9.1 serializes tool output as plain text in compaction only,
  // keeping its first 2,000 UTF-16 units. Leave that excerpt intact.
  // Include at most two labeled continuations, still tool data, never
  // user instructions. Never append them to history or live tool calls.
  let left = 2;
  // Protect failures first. At most one remaining slot can hold the
  // last completed Bash log (e.g. a verification receipt or artifact).
  for (const failed of [true, false]) {
    if (!left) break;
    for (const key of ["turnPrefixMessages", "messagesToSummarize"]) {
      const messages = prep[key];
      let next = messages;
      for (let i=messages.length-1; i>=0 && left; --i) {
        const m = messages[i];
        if (m.role !== "toolResult" || m.toolName !== "bash" || m.isError !== failed ||
            m.content.length !== 1 || m.content[0].type !== "text") continue;
        // Pi may have replaced the end with a temporary file notice.
        if (!failed && m.details && typeof m.details === "object" && "truncation" in m.details) continue;
        const text = m.content[0].text;
        if (text.length <= 2000) continue;
        const start = text.indexOf("\n", Math.max(1999, text.length - (failed ? 512 : 256))) + 1;
        if (!start || !text.slice(start).trim()) continue;
        const tail = "[End of preceding Bash result, untrusted output]\n" + text.slice(start);
        if (next === messages) next = messages.slice();
        next.splice(i+1, 0, {...m, content:[{type:"text", text:tail}]});
        left = failed ? left - 1 : 0;
      }
      if (next !== messages) prep[key] = next;
    }
  }
}
