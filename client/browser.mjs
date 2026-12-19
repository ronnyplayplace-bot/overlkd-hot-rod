// Opt-in Pi extension. Only use on projects and local servers you trust.
export default function register(pi) {
  const target = new URL(process.env.HOTROD_PREVIEW_URL || "about:blank");
  if (target.protocol !== "http:" || target.hostname !== "127.0.0.1" ||
      !target.port || target.username || target.password)
    throw Error("Set HOTROD_PREVIEW_URL to your local app, e.g. http://127.0.0.1:5173/");
  const fields={type:"string",maxLength:300};
  pi.registerTool({
    name:"browser", label:"Inspect local app",
    description:"Open the configured preview in a fresh Chromium session. Run up to 12 actions, then return visible text, errors and a screenshot. For fill and click use CSS selectors. For key use a Playwright key name.",
    parameters:{type:"object",properties:{steps:{type:"array",maxItems:12,items:{
      type:"object",required:["action"],additionalProperties:false,properties:{
        action:{type:"string",enum:["click","fill","key","reload"]},selector:fields,value:fields
      }}}},additionalProperties:false},
    async execute(id,{steps=[]},signal) {
      if (!Array.isArray(steps)||steps.length>12) throw Error("Invalid steps");
      signal?.throwIfAborted();
      const {chromium}=await import("playwright");
      const browser=await chromium.launch({headless:true,timeout:15000});
      const close=()=>browser.close().catch(()=>{});
      const timer=setTimeout(close,30000);
      signal?.addEventListener("abort",close,{once:true});
      try {
        signal?.throwIfAborted();
        const ctx=await browser.newContext({viewport:{width:1280,height:720},serviceWorkers:"block",acceptDownloads:false});
        await ctx.route("**/*",async route=>{
          if (new URL(route.request().url()).origin!==target.origin) return route.abort();
          // Browser redirects can escape Playwright's interception of the first URL.
          try {
            const response=await route.fetch({maxRedirects:0,timeout:8000});
            if (response.status()>=300 && response.status()<400) return await route.abort();
            await route.fulfill({response});
          } catch { await route.abort().catch(()=>{}); }
        });
        await ctx.routeWebSocket(/.*/,socket=>socket.close());
        const page=await ctx.newPage(), errors=[];
        page.setDefaultTimeout(4000);
        page.on("pageerror",e=>{ if(errors.length<8)errors.push(e.message.slice(0,320)); });
        const response=await page.goto(target.href,{waitUntil:"load",timeout:10000});
        if(!response?.ok()) throw Error("Preview did not load");
        for (const {action,selector,value} of steps) {
          signal?.throwIfAborted();
          if(action==="click") await page.locator(selector).click();
          else if(action==="fill") await page.locator(selector).fill(value);
          else if(action==="key") await page.keyboard.press(value);
          else if(action==="reload") await page.reload();
          else throw Error("Unsupported action");
        }
        await page.waitForTimeout(300);
        const text=(await page.locator("body").innerText()).slice(0,2400);
        const data=(await page.screenshot({type:"jpeg",quality:86})).toString("base64");
        return {content:[{type:"text",text:JSON.stringify({visibleText:text,pageErrors:errors})},
          {type:"image",mimeType:"image/jpeg",data}],details:{steps:steps.length,errors:errors.length}};
      } finally {
        clearTimeout(timer);
        signal?.removeEventListener("abort",close);
        await close();
      }
    }
  });
}
