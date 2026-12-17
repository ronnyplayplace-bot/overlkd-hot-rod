import { constrain } from "./direct.mjs";
import { VISION_CONTEXT } from "./vision.mjs";
export { VISION_CONTEXT };
export const MAX_BODY = 64 * 1024 * 1024;
export const MAX_OUTPUT = 12288;
const TEXT_CONTEXTS = new Set([131072, 262144, 524288, 1048576]);
const IMAGE_TOKENS_ESTIMATE = 4096;
const IMAGE_PLACEHOLDER = "[Earlier image omitted from this request.]";

export function contextFromProps(props) {
  const reported = props?.default_generation_settings?.n_ctx ?? props?.n_ctx;
  if (!TEXT_CONTEXTS.has(reported))
    throw new Error("The server must report a supported n_ctx (131072, 262144, 524288 or 1048576) at /props.");
  return reported;
}

const image = part => part?.type === "image_url";
const hasImage = message => Array.isArray(message?.content) && message.content.some(image);

function stripImages(message) {
  if (!hasImage(message)) return message;
  return { ...message, content: message.content.map(part =>
    image(part) ? { type: "text", text: IMAGE_PLACEHOLDER } : part) };
}

function estimate(message) {
  const count = Array.isArray(message.content) ? message.content.filter(image).length : 0;
  // Byte length is deliberately conservative for text. The engine is authoritative
  // for chat-template overhead and image tokenization.
  return Buffer.byteLength(JSON.stringify(stripImages(message))) + count * IMAGE_TOKENS_ESTIMATE + 64;
}

export function projectRequest(payload, context, annotate, visionEnabled = true) {
  const { messages } = payload;
  if (!Array.isArray(messages) || !messages.length || messages.some(message => !message || typeof message.role !== "string"))
    throw new RequestError("Expected a non-empty messages array.");
  // Pi serializes an image from a tool result as an extra user message.
  // Never split that synthetic message from its assistant and tool calls.
  const startsTurn = (message, index) => message.role === "user" &&
    !(messages[index - 1]?.role === "tool" && hasImage(message) &&
      message.content[0]?.text === "Attached image(s) from tool result:");
  const lastUser = messages.findLastIndex(startsTurn);
  const latest = lastUser < 0 ? 0 : lastUser;
  const summary = messages.length === 2 && !messages.some(hasImage) && !payload.tools?.length &&
    messages[0].role === "system" && messages[1].role === "user" &&
    messages[0].content?.startsWith?.("You are a context summarization assistant.");
  let maxTokens = Math.min(MAX_OUTPUT, Math.max(1,
    Number.isInteger(payload.max_tokens) ? payload.max_tokens :
    Number.isInteger(payload.max_completion_tokens) ? payload.max_completion_tokens : MAX_OUTPUT));
  const { max_completion_tokens: _, ...rest } = payload;
  // Pi 1.9.1 may undercount remaining output near the edge. The engine
  // enforces the real limit after tokenizing the complete projected prompt.
  if (!summary && maxTokens < 1024) maxTokens = MAX_OUTPUT;
  if (summary && maxTokens === 1) maxTokens = 4096;
  const upstream = { ...rest, max_tokens: maxTokens };
  if (payload.stream) upstream.stream_options = { ...payload.stream_options, include_usage: true };
  if (summary) return { full: upstream, retry: null };
  const clean = messages.map((message, index) => index < latest ? stripImages(message) : message);
  if (!clean.some(hasImage)) {
    const plain = { ...upstream, messages: clean };
    constrain(plain);
    const { output, used } = annotate(clean, context);
    if (!used || Buffer.byteLength(JSON.stringify(plain)) + used * 6 >= MAX_BODY)
      return { full: plain, retry: null };
    return { full: { ...plain, messages: output }, retry: plain };
  }
  if (!visionEnabled) throw new RequestError("Image input is disabled on this client.");
  let imageCount = 0;
  for (const message of clean.filter(hasImage)) {
    for (const part of message.content.filter(image)) {
      if (++imageCount > 4) throw new RequestError("Attach at most four images per request.");
      if (!/^data:image\/(?:png|jpe?g);base64,[A-Za-z0-9+/]+=*$/i.test(part.image_url?.url ?? ""))
        throw new RequestError("Images must be local PNG or JPEG Pi attachments encoded as image data URLs.");
    }
  }

  // Keep the system/developer instructions and the complete current turn, including
  // an in-flight tool invocation. Then add complete preceding user turns as they fit.
  let start = 0;
  while (["system", "developer"].includes(clean[start]?.role)) start++;
  const system = clean.slice(0, start);
  let first = Math.max(start, latest);
  let remaining = VISION_CONTEXT - maxTokens - 512 - Buffer.byteLength(JSON.stringify(payload.tools ?? []));
  for (const message of [...system, ...clean.slice(first)]) remaining -= estimate(message);
  if (remaining < 0)
    throw new RequestError("The complete current image turn and response reserve exceed the 65536-position vision window. Try a shorter prompt or a separate image session.");
  while (first > start) {
    const previous = messages.findLastIndex((message, index) => index < first && startsTurn(message, index));
    if (previous < start) break;
    const cost = clean.slice(previous, first).reduce((sum, message) => sum + estimate(message), 0);
    if (cost > remaining) break;
    first = previous;
    remaining -= cost;
  }
  const short = { ...upstream, messages: [...system, ...clean.slice(first)] };
  const current = { ...upstream, messages: [...system, ...clean.slice(Math.max(start, latest))] };
  return { full: short, retry: first < latest ? current : null };
}

export class RequestError extends Error {}
