export const VISION_CONTEXT = 65536;

// A manual Pi compaction aborts the active tool batch. Limit only the provider
// projection, keeping complete assistant/tool groups and the current request.
const hasImage = (m) => Array.isArray(m.content) && m.content.some((p) => p.type === "image");
const capture = (m) => m.role === "toolResult" && hasImage(m);

// Pi 1.9.1 otherwise charges the previous full prefix against this shorter
// request, clamping the completion to one token. Never change session usage.
function recount(message) {
  if (message.role !== "assistant" || !message.usage) return message;
  return {...message,usage:{...message.usage,input:0,output:0,cacheRead:0,cacheWrite:0,totalTokens:0}};
}

function cost(message) {
  // Bound text by UTF-8 bytes, including tool arguments, independent of language.
  const text = JSON.stringify(message, (key,value) =>
    value?.type === "image" && value.mimeType ? {type:"image"} : value);
  return Buffer.byteLength(text) + 32;
}

export function toolWindow(messages, systemPrompt, estimateTokens) {
  if (!messages.some(capture)) return messages;
  const budget = VISION_CONTEXT - 8448;
  const system = Buffer.byteLength(systemPrompt);
  let estimated = system;
  let reported = 0;
  let previousOverflow = false;
  for (const message of messages) {
    const size = Math.ceil(estimateTokens(message) * 4 / 3.5);
    estimated += size;
    reported = message.role === "assistant" && message.usage?.totalTokens ?
      message.usage.totalTokens : reported + size;
    if (reported > budget) previousOverflow = true;
  }
  if (estimated <= budget && !previousOverflow) return messages;

  const last = messages.findLastIndex(capture);
  const user = messages.findLastIndex(m => m.role === "user");
  const withoutImage = (m) => !capture(m) ? m : {...m,content:m.content.map((p) =>
    p.type === "image" ? {type:"text",text:"[Capture omitted from this request. Recapture if necessary.]"} : p)};
  const textOnly = messages.map(withoutImage);
  // The next assistant response has already consumed this capture. Restore
  // all text immediately, including when Pi resumes or changes branches.
  if (user < 0 || last < user || messages.slice(last+1).some(m => m.role === "assistant"))
    return textOnly.map(recount);
  const current = messages[user];
  const note = {type:"text",text:"[Pi: Temporary screenshot window. Earlier history omitted. Re-read relevant files before editing.]"};
  const parts = typeof current.content === "string" ? [{type:"text",text:current.content}] : current.content;
  const request = {...current,content:[...parts,note]};
  const header = messages.slice(0,user).filter(m => m.role === "system");
  header.push(request);
  // Allow for tool schemas, one capture and its framing in addition to the answer.
  let room = VISION_CONTEXT - 4096 - 4096 - system - header.reduce((n,m) => n + cost(m),0);
  textOnly[last] = messages[last];
  let start = messages.length;
  for (let i=messages.length-1;i>user;--i) {
    room -= cost(textOnly[i]);
    if (room < 0) break;
    if (messages[i].role === "assistant") start = i;
  }
  if (start > last) return messages;
  return header.concat(textOnly.slice(start).map(recount));
}

// Preserve the first capture and its exact prefix when a browser action
// produces the same pixels. Keep fresh DOM output and the original session.
export function projectScreens(messages) {
  let previous;
  return messages.map(message => {
    if (message.role === "user") previous = undefined;
    if (message.role !== "toolResult" || message.toolName !== "browser" ||
        message.isError || !Array.isArray(message.content)) return message;
    const images = message.content.filter(p => p.type === "image");
    if (images.length !== 1 || !images[0].data) return message;
    const image = images[0], same = previous?.mimeType === image.mimeType && previous?.data === image.data;
    previous = image;
    if (!same) return message;
    return {...message, content:message.content.map(p => p === image ?
      {type:"text", text:"[Fresh screenshot is byte-identical to the previous browser capture. Reuse that image.]"} : p)};
  });
}
