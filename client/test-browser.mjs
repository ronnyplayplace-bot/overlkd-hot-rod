import test from "node:test";
import assert from "node:assert/strict";
import {createServer} from "node:http";
import extension from "./browser.mjs";

test("local browser returns a screenshot, respects redirects and isolates each call", {
  skip: process.env.HOTROD_TEST_BROWSER !== "1"
}, async () => {
  let escaped = false;
  const remote = createServer((req, res) => { escaped = true; res.end("unexpected"); });
  const app = createServer((req, res) => {
    if (req.url === "/jump") {
      res.writeHead(302, {Location: "http://127.0.0.1:" + remote.address().port + "/"});
      return res.end();
    }
    res.setHeader("Content-Type", "text/html");
    res.end('<img src="/jump"><button onclick="this.textContent=1234">Start</button>');
  });
  const old = process.env.HOTROD_PREVIEW_URL;
  try {
    for (const server of [remote, app])
      await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
    process.env.HOTROD_PREVIEW_URL = "http://127.0.0.1:" + app.address().port + "/";
    let browser;
    extension({registerTool(tool){ browser = tool; }});
    const result = await browser.execute("one", {steps:[{action:"click",selector:"button"}]});
    assert.equal(JSON.parse(result.content[0].text).visibleText, "1234");
    assert.equal(result.content[1].mimeType, "image/jpeg");
    assert.ok(result.content[1].data.length > 200);
    const fresh = await browser.execute("two", {});
    assert.equal(JSON.parse(fresh.content[0].text).visibleText, "Start");
    assert.equal(escaped, false);
  } finally {
    if (old === undefined) delete process.env.HOTROD_PREVIEW_URL;
    else process.env.HOTROD_PREVIEW_URL = old;
    app.close();
    remote.close();
  }
});
