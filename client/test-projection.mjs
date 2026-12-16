import test from "node:test";
import assert from "node:assert/strict";
import {annotator} from "./projection.mjs";

const project=annotator();
const user=content=>({role:"user",content});
const doc=Array.from({length:400},(_,i)=>'inventory/'+i+' location='+i+' units='+(i+1000)).join('\n');
test("one session, stable prefix and exact path lookup",()=>{
  const a=[user(doc),user('What are the units for inventory/79?')];
  const b=[...a,{role:'assistant',content:'inventory/79 location=fake'},user('Find inventory/18')];
  const r=project(a,1048576);
  assert.match(r.output.at(-1).content,/inventory\/79 location=79 units=1079/);
  const extended=project(b,1048576);
  assert.deepEqual(extended.output.slice(0,2),r.output);
  assert.deepEqual(extended,annotator()(b,1048576));
  assert.doesNotMatch(extended.output.at(-1).content,/fake/);
  assert.match(extended.output.at(-1).content,/inventory\/18 location=18/);
  assert.equal(a[0].content,doc);
  assert.equal(a[1].content,'What are the units for inventory/79?');
  const changed=project([user(doc.replace("units=1079","units=9087")),a[1]],1048576);
  assert.match(changed.output.at(-1).content,/units=9087/);
  assert.doesNotMatch(changed.output.at(-1).content,/units=1079/);
});
test("short messages and tool results never trigger a source scan",()=>{
  const input=[{role:'tool',content:doc},user("Check inventory/72")];
  assert.deepEqual(project(input,131072),{output:input,used:0,count:0});
});