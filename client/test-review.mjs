import test from "node:test";
import assert from "node:assert/strict";
import {reviewWindow} from "./vision.mjs";
import extension from "./browser.mjs";
const group=(name,id)=>[{role:"assistant",stopReason:"toolUse",content:[{type:"toolCall",id,name,arguments:{path:"app.js"}}]},
  {role:"toolResult",toolCallId:id,toolName:name,isError:false,content:[{type:name==="browser"?"image":"text",text:"original"}]}];
const all=[{role:"user",content:"fix"},...group("read","1"),...group("edit","2"),...group("browser","3")];
test("project current browser result without changing saved history",()=>{
  const snap=structuredClone(all);
  const review=reviewWindow(all);
  assert.equal(review.length,3);
  assert.match(review[0].content[1].text,/app.js/);
  assert.deepEqual(review.slice(1),all.slice(-2));
  assert.deepEqual(all,snap);
  for(const rows of [[...all,...group("edit","4")],all.slice(0,-1),all.slice(2),[...all,...group("browser","3")]]) assert.equal(reviewWindow(rows),rows);
  for(const idx of [2,4,6]){
    const rows=structuredClone(all);
    rows[idx].isError=true;
    assert.equal(reviewWindow(rows),rows);
  }
});
test("local browser requires a configured loopback app",()=>{
  const old=process.env.HOTROD_PREVIEW_URL;
  try {
    process.env.HOTROD_PREVIEW_URL="https://example.com";
    assert.throws(()=>extension({}),/HOTROD_PREVIEW_URL/);
    process.env.HOTROD_PREVIEW_URL="http://127.0.0.1:5173/";
    extension({registerTool(tool){assert.equal(tool.name,"browser");}});
  } finally {if(old===undefined)delete process.env.HOTROD_PREVIEW_URL;else process.env.HOTROD_PREVIEW_URL=old;}
});
