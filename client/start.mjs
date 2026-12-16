import { randomBytes } from "node:crypto";
import { mkdir, writeFile } from "node:fs/promises";
import { createServer, request } from "node:http";
import { homedir } from "node:os";
import { join, resolve } from "node:path";
import { pipeline } from "node:stream/promises";
import { pathToFileURL } from "node:url";
import { annotator } from "./projection.mjs";
import { contextFromProps, MAX_OUTPUT, projectRequest, RequestError, VISION_CONTEXT } from "./request.mjs";

const MODEL_ALIAS = "hotrod-coder-v2";
const UPSTREAM = "http://127.0.0.1:8080";
const MAX_BODY = 64 * 1024 * 1024;
const REQUEST_TIMEOUT = 2 * 60 * 60 * 1000;

async function readBody(stream, max = MAX_BODY) {
  const chunks = [];
  let size = 0;
  for await (const chunk of stream.iterator({ destroyOnReturn: false })) {
    size += chunk.length;
    if (size > max) throw new RequestError("Request body exceeds the local bridge limit.");
    chunks.push(chunk);
  }
  return Buffer.concat(chunks).toString("utf8");
}

function reply(res, status, value) {
  res.writeHead(status, { "content-type": "application/json" });
  res.end(JSON.stringify(value));
}

function upstreamRequest(endpoint, payload, signal, upstream) {
  return new Promise((resolveResponse, reject) => {
    const body = JSON.stringify(payload);
    const outgoing = request(new URL(endpoint, upstream), {
      method: "POST",
      signal,
      headers: { "content-type": "application/json", "content-length": Buffer.byteLength(body) },
    }, resolveResponse);
    outgoing.on("error", reject);
    outgoing.end(body);
  });
}

function contextError(body) {
  try {
    const { error } = JSON.parse(body);
    return error?.code === "context_length_exceeded" || /context.*(?:exceed|too (?:large|long))/i.test(error?.message ?? "");
  } catch {
    return false;
  }
}

export function createBridge({ upstream = UPSTREAM, context, model, upstreamModel = model, key, vision = true }) {
  const annotate = annotator();
  return createServer(async (req, res) => {
    if (req.headers.authorization !== `Bearer ${key}`) {
      reply(res, 401, { error: { message: "Invalid bridge key. Restart Pi using the generated profile." } });
      return;
    }
    if (req.method === "GET" && req.url === "/v1/models") {
      reply(res, 200, { object: "list", data: [{ id: model, object: "model" }] });
      return;
    }
    if (req.method !== "POST" || req.url !== "/v1/chat/completions") {
      reply(res, 404, { error: { message: "Unknown bridge endpoint." } });
      return;
    }

    const disconnect = new AbortController();
    res.on("close", () => disconnect.abort());
    const signal = AbortSignal.any([disconnect.signal, AbortSignal.timeout(REQUEST_TIMEOUT)]);
    try {
      let payload;
      try {
        payload = JSON.parse(await readBody(req));
      } catch (error) {
        if (error instanceof RequestError) throw error;
        throw new RequestError("Expected a complete JSON body.");
      }
      if (!payload || payload.model !== model) throw new RequestError("Model does not match the generated Pi profile.");
      const { full, retry } = projectRequest({ ...payload, model: upstreamModel }, context, annotate, vision);
      let result = await upstreamRequest(req.url, full, signal, upstream);
      if (retry && result.statusCode === 400) {
        const errorBody = await readBody(result, 1024 * 1024);
        if (!contextError(errorBody)) {
          res.writeHead(400, { "content-type": "application/json" });
          res.end(errorBody);
          return;
        }
        result = await upstreamRequest(req.url, retry, signal, upstream);
      }
      res.writeHead(result.statusCode, {
        "content-type": result.headers["content-type"] ?? "application/json",
        "cache-control": "no-store",
      });
      await pipeline(result, res);
    } catch (error) {
      if (!res.headersSent && !res.destroyed) {
        const status = error instanceof RequestError ? 400 : signal.aborted ? 504 : 502;
        const message = error instanceof RequestError ? error.message :
          signal.aborted ? "The bridge request ended." : "The local model server did not complete the request.";
        reply(res, status, { error: { message } });
      } else if (!res.destroyed) {
        res.destroy();
      }
    }
  });
}

async function serverInfo(path) {
  const response = await fetch(new URL(path, UPSTREAM), {
    signal: AbortSignal.timeout(10_000), redirect: "error",
  });
  if (!response.ok) throw new Error(`The local server returned HTTP ${response.status} for ${path}.`);
  return response.json();
}

async function main() {
  const [props, catalog] = await Promise.all([serverInfo("/props"), serverInfo("/v1/models")]);
  const context = contextFromProps(props);
  const vision = props.modalities?.vision === true && !process.argv.includes("--text-only");
  const model = process.env.HOTROD_MODEL ?? catalog.data?.[0]?.id;
  if (!catalog.data?.some(item => item.id === model)) throw new Error("The requested model is absent from /v1/models.");
  const key = randomBytes(24).toString("hex");
  const server = createBridge({ context, model: MODEL_ALIAS, upstreamModel: model, key, vision });
  await new Promise((done, fail) => {
    server.once("error", fail);
    server.listen(0, "127.0.0.1", done);
  });
  try {
    const directory = resolve(process.env.HOTROD_PI_DIR ?? join(homedir(), ".hotrod-pi"));
    await mkdir(directory, { recursive: true, mode: 0o700 });
    const provider = {
      baseUrl: `http://127.0.0.1:${server.address().port}/v1`,
      api: "openai-completions",
      apiKey: key,
      compat: { supportsDeveloperRole: false, supportsStore: false,
        supportsReasoningEffort: false, maxTokensField: "max_tokens", thinkingFormat: "qwen-chat-template" },
      models: [{ id: MODEL_ALIAS, name: "HOTROD Local", reasoning: true, input: vision ? ["text", "image"] : ["text"],
        contextWindow: context, maxTokens: MAX_OUTPUT,
        samplingParamsByThinkingLevel: Object.fromEntries(["off", "low", "medium", "high"].map(level =>
          [level, { reasoning_effort: level }])) }],
    };
    await writeFile(join(directory, "models.json"), JSON.stringify({ providers: { "hotrod-local": provider } }, null, 2),
      { mode: 0o600 });
    try {
      await writeFile(join(directory, "settings.json"), JSON.stringify({
        defaultProvider: "hotrod-local", defaultModel: MODEL_ALIAS,
        defaultThinkingLevel: "high", httpIdleTimeoutMs: 7_200_000,
        compaction: { enabled: true, reserveTokens: MAX_OUTPUT + 256, keepRecentTokens: 8192 },
      }, null, 2), { flag: "wx", mode: 0o600 });
    } catch (error) {
      if (error.code !== "EEXIST") throw error;
    }
    console.log(`HOTROD ready. Text context: ${context}.${vision ? ` Image window: ${VISION_CONTEXT}.` : ""}`);
    console.log(`Set PI_CODING_AGENT_DIR to ${directory} and run pi --provider hotrod-local --model ${MODEL_ALIAS}.`);
  } catch (error) {
    server.close();
    throw error;
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  main().catch(error => {
    console.error(`HOTROD startup failed. ${error.message}`);
    process.exitCode = 1;
  });
}
