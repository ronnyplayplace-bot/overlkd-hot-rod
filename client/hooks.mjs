import { directOnly, namedPlan } from "./direct.mjs";
import { LoopGuard, interruptionNotice } from "./tool-policy.mjs";
import { projectScreens, toolWindow, reviewWindow } from "./vision.mjs";
import { retainToolTails } from "./compact.mjs";

const local = ctx => ctx.model?.provider === "hotrod-local" && ctx.model.id === "hotrod-coder-v2";
const batch = ctx => ctx.mode === "print" || ctx.mode === "json";
const text = part => part.type === "text" && part.text.trim();
const tool = part => part.type === "toolCall";

export function register(pi, estimateTokens) {
  const loop = new LoopGuard();
  let direct, requested, finished, hadTools, failure, loopStopped;
  function reset() {
    loop.reset();
    direct = finished = hadTools = loopStopped = false;
    requested = null;
    failure = "";
  }
  pi.on("session_start", reset);
  pi.on("before_agent_start", (event, ctx) => {
    reset();
    if (!local(ctx) || event.messageType !== "user") return;
    const prompt = String(event.prompt ?? "");
    direct = directOnly(prompt);
    requested = namedPlan(prompt);
  });

  pi.on("tool_call", (event, ctx) => {
    if (!local(ctx)) return;
    if (direct) return { block: true, reason: "No tools permitted for this turn. Answer directly." };
    const repeated = loop.check(event.toolName, event.input);
    if (repeated) {
      if (repeated.stop && batch(ctx)) loopStopped = true;
      else if (repeated.stop && ctx.hasUI) ctx.ui.notify("HOTROD stopped a tool loop.", "warning");
      return { block: true, reason: repeated.reason, terminate: repeated.stop };
    }
    if (requested && !requested.includes(event.toolName)) {
      return { block: true, reason: "Use only the requested tools: " + requested.join(", ") + ". Do not repeat this call." };
    }
  });

  pi.on("message_end", ({ message: m }, ctx) => {
    if (!local(ctx) || !batch(ctx)) return;
    finished = m.role === "assistant" && m.stopReason === "stop" &&
      m.content.some(text) && !m.content.some(tool);
    if (m.role === "toolResult" && !m.isError) hadTools = true;
    if (m.role !== "assistant") return;
    loopStopped = false;
    const empty = m.stopReason === "stop" && !m.content.some(part => text(part) || tool(part));
    failure = m.stopReason === "length" ? "The final answer was truncated." :
      m.stopReason === "error" ? "The final request failed." :
      m.stopReason === "aborted" ? "The final request was aborted." :
      m.stopReason === "toolUse" && !m.content.some(tool) ? "Missing tool call." :
      empty && !hadTools ? "No text or successful tool result." : "";
  });
  pi.on("agent_settled", (event, ctx) => {
    if (!local(ctx) || !batch(ctx) || process.exitCode) return;
    if (!failure && !event.aborted && !loopStopped) return;
    process.exitCode = 1;
    console.error(loopStopped ? "HOTROD stopped a tool loop." : failure || "HOTROD was interrupted.");
  });
  pi.on("session_before_compact", (event, ctx) => {
    if (!local(ctx) || event.signal.aborted) return;
    // Pi checks the threshold again before sending a resumed prompt.
    if (finished && batch(ctx) && event.reason === "threshold" &&
        !event.willRetry && !ctx.hasPendingMessages()) {
      finished = false;
      console.error("HOTROD deferred post-answer compaction until resume.");
      return { cancel: true };
    }
    retainToolTails(event.preparation);
  });

  pi.on("input", (event, ctx) => {
    if (!local(ctx) || !event.images?.length) return;
    const error = !ctx.model.input.includes("image") ? "Image input is disabled on this profile." :
      event.images.length > 4 ? "Attach at most four images per request." :
      event.images.some(image => !["image/png", "image/jpeg"].includes(image.mimeType)) ?
        "Attach PNG or JPEG files." : "";
    if (!error) return;
    if (batch(ctx)) {
      process.exitCode = 1;
      console.error(error);
    } else ctx.ui.notify(error, "error");
    return { action: "handled" };
  });
  pi.on("context", (event, ctx) => {
    if (!local(ctx)) return;
    const source = toolWindow(reviewWindow(event.messages), ctx.getSystemPrompt(), estimateTokens);
    const messages = projectScreens(source);
    // Keep at most the four newest images in this projection. The bridge
    // budgets user attachments using complete turns after Pi serialization.
    let remaining = 4;
    for (let i = messages.length - 1; i >= 0; --i) {
      const m = messages[i];
      if (!Array.isArray(m.content)) continue;
      const content = [...m.content];
      for (let j = content.length - 1; j >= 0; --j) {
        if (content[j].type === "image" && --remaining < 0)
          content[j] = { type: "text", text: "[Older image omitted. Capture again if still needed.]" };
      }
      messages[i] = { ...m, content };
    }
    for (let i = 0; i < messages.length; ++i) {
      const m = source[i];
      if (m.role !== "user") continue;
      const parts = typeof m.content === "string" ? [{ type: "text", text: m.content }] : m.content;
      if (Array.isArray(parts) && !parts.some(p => p.type === "image") &&
          parts.some(p => /\b(screenshots?|bild(?:er)?|anhang|images?|photos?|fotos?|anhänge)\b/i.test(p.text ?? ""))) {
        messages[i] = { ...m, content: [...parts, { type: "text",
          text: "[Pi: No image attached to this user turn. If an attachment is required, report it missing.]" }] };
      }
    }
    return { messages: interruptionNotice(messages) };
  });
}
