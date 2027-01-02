import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { runInNewContext } from "node:vm";

const script = readFileSync(new URL("../app.js", import.meta.url), "utf8");
const update = script.match(/^function updateTiming\(\) \{[\s\S]*?^\}/m)?.[0];
assert.ok(update);

test("timed exports respect model capabilities, VAD and agent mode", () => {
  const elements = {
    "#recognize": {elements:{agent:{value:""}}},
    "#timed-options": {}, "#transcript-format": {value:"srt"}, "#timing-note": {},
    "#speaker-option": {}, "#speaker-labels": {checked:true}, "#vad-enable": {checked:true}
  };
  const active = {timestamps:true,diarization:true};
  const refresh = runInNewContext(`(${update})`, {
    $: name => elements[name], model: () => active, data:{defaults:{stt:"meeting"}}
  });
  refresh();
  assert.equal(elements["#speaker-option"].hidden,false);
  assert.equal(elements["#vad-enable"].disabled,true);
  assert.equal(elements["#vad-enable"].checked,false);
  active.diarization = false;
  refresh();
  assert.equal(elements["#speaker-labels"].checked,false);
  elements["#recognize"].elements.agent.value = "echo";
  refresh();
  assert.equal(elements["#timed-options"].hidden,true);
  assert.equal(elements["#transcript-format"].value,"json");
  assert.equal(elements["#vad-enable"].disabled,false);
  active.timestamps = false;
  elements["#recognize"].elements.agent.value = "";
  refresh();
  assert.equal(elements["#timed-options"].hidden,true);
});
