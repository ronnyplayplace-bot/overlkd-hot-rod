// Limit only a current, explicit, standalone instruction. Never inspect a
// previous user turn, assistant output, quoted text, or a code block.
export function directOnly(text) {
  if(typeof text !== "string")return false;
  if(text.length>8192) {
    // Match standalone prohibitions at the request edges, outside code.
    const prose=text.replace(/(?:^|\n)[ \t]*(\x60{3}|~{3})[\s\S]*?(?:\n[ \t]*\1|$)/g,"");
    const head=prose.slice(0,1536).split("\n").slice(0,3).join("\n");
    const tail=prose.slice(-1536).split("\n").slice(-3).join("\n");
    return directOnly(head) || directOnly(tail);
  }
  const clear=text.replace(/\x60\x60\x60[\s\S]*?(?:\x60\x60\x60|$)|\x60[^\x60]*\x60/g,"").replace(/^[ \t]*>.*$/gm,"");
  return /(?:^|[.!?]\s+|\n)[ \t]*(?:(?:please\s+)?(?:no tools(?: or edits)?|do not (?:call|use) (?:any )?tools|without tools)|(?:bitte\s+)?(?:keine (?:tools|werkzeuge)(?: verwenden| benutzen)?|ohne (?:tools|werkzeuge)))[ \t]*(?=[.!]|$)/im.test(clear);
}
export function constrain(payload) {
  const last=payload.messages?.at(-1);
  if(last?.role!=="user" || !payload.tools?.length)return;
  const text=typeof last.content==="string" ? last.content :
      Array.isArray(last.content) ? last.content.filter(p=>p.type==="text").map(p=>p.text).join("\n") : "";
  if(!directOnly(text))return;
  // Pinned v2 tokenizer: <tool_call>. No change to tool schemas or cached prefix.
  payload.logit_bias={...payload.logit_bias,"248058":-100};
}

// Extract only an explicit, numbered allow-list in the current request.
// This restriction never grants tool permissions or bypasses path checks.
export function namedPlan(prompt) {
  if(typeof prompt!=="string") return null;
  const tail=prompt.slice(-4096);
  const edge=prompt.length>8192 ? prompt.slice(0,2048)+"\n"+tail : prompt;
  if(directOnly(edge) || /\b(?:quote[ds]?|translate|explain|example|do not (?:call|use)|instead|ignore (?:earlier|above|previous))\b/i.test(edge))return null;
  if(!/^1[.)]\s/.test(prompt) && !/\binstructions follow\b/i.test(prompt.slice(0,512))) return null;
  if(/^\s*>|^[ \t]+\d+[.)]\s|(?:^|[.!?]\s+)(?:now )?(?:use|call) (?:grep|read|ls|bash|write|edit|find|playtest|browser)\b/im.test(tail.replace(/^\d+[.)]\s.*/gm,"")))return null;
  if(!/\bno other (?:files (?:or|and) )?tools[.!]/i.test(tail) ||
     /```|~~~/.test(tail) || prompt.split("```").length%2===0) return null;
  const steps=[...tail.matchAll(/^(\d+)[.)][ \t]+([^\r\n]+)/gm)];
  if(steps.length<2 || !steps.every(([_,n],i)=>Number(n)===i+1)) return null;
  const names=[];
  for(const [,,line] of steps) {
    if(names.length && /^(?:return|reply|answer)\b/i.test(line))continue;
    const m=/^(?:use|call)\s+(?:the\s+)?([a-z]+)(?=\s+to\s|[.!]|$)/i.exec(line) ||
            /^[a-z]+\s+[^\n]{1,256}?\s+with\s+(?:the\s+)?([a-z]+)(?=[.!]|$)/i.exec(line);
    if(!m)return null;
    const name=m[1].toLowerCase();
    if(!["read","write","edit","bash","find","grep","ls","browser","playtest"].includes(name))return null;
    names.push(name);
  }
  return names.length ? [...new Set(names)] : null;
}

export function planHint(text) {
  const names=namedPlan(text);
  if(!names)return "";
  return "\n\nTool restrictions for this request: "+names.join(", ")+" only. "+
    "Only for actions the user explicitly requested, respect the stated order and valid argument schemas. "+
    "Use the supplied text for records. After the requested operations, return the requested answer directly; no extra tool calls.";
}
