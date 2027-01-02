import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { runInNewContext } from "node:vm";

const script = readFileSync(new URL("../app.js", import.meta.url), "utf8");
const setup = script.slice(script.indexOf("const clearPlayground"), script.indexOf('window.addEventListener("hashchange"'));

function playground() {
  const filter = {checked: false}, panel = {open: false};
  const mode = {
    willValidate: true, validity: {valid: false},
    hasAttribute: name => name === "data-vad",
    reportValidity() { this.reported = true; },
  };
  const result = {}, save = {removeAttribute(name) { delete this[name]; }};
  const submit = {}, player = {
    pause() {}, load() {}, removeAttribute(name) { delete this[name]; },
  };
  function form(transcribe) {
    const fields = Object.assign(transcribe ? [mode] : [], {agent: {}});
    const nodes = {output:result, audio:player, "#save-transcript":transcribe ? save : null,
      "button:not([type=button])":submit};
    return {
      elements: fields,
      querySelector: selector => nodes[selector],
      addEventListener(name, fn) { this[name] = fn; },
      edit() { this.input({target:{hasAttribute:()=>false}}); },
      submit() { return this.onsubmit({preventDefault(){}}); },
    };
  }
  const stt = form(true), tts = form(false), requests = [], revoked = [];
  const controls = {
    "#recognize":stt, "#synthesize":tts, "#vad-enable":filter, "#vad-panel":panel,
    "#vad-reset":{addEventListener(){}}, "#transcript-format":{value:"json"}, "#speaker-labels":{},
  };
  runInNewContext(setup, {
    $: id => controls[id], model: () => ({title:"local"}), data:{defaults:{stt:"a",tts:"b"}},
    FormData: class extends Map { constructor() { super([["language",""],["voice",""]]); } },
    URL:{createObjectURL:()=>"blob:output", revokeObjectURL:url=>revoked.push(url)},
    Blob, refresh() {},
    request: async (url, options) => {
      requests.push([url, options.body]);
      return {json:async()=>({text:"first recording"}), blob:async()=>new Blob()};
    },
  });
  return {stt,tts,filter,panel,mode,result,save,player,submit,requests,revoked};
}

test("changing recordings clears downloads and ignores late replies", async () => {
  const {stt, save, result, revoked, submit} = playground();
  await stt.submit();
  assert.equal(save.download, "transcript.txt");
  assert.equal(result.textContent, "first recording");
  stt.edit();
  assert.equal(save.hidden, true);
  assert.equal(save.href, undefined);
  assert.deepEqual(revoked, ["blob:output"]);
  const pending = stt.submit();
  stt.edit();
  await pending;
  assert.equal(result.textContent, "");
  assert.equal(save.hidden, true);
  assert.equal(submit.disabled, false);
});

test("only active detection settings can stop a transcription", async () => {
  const {stt, filter, mode, panel, requests} = playground();
  assert.equal(stt.noValidate, true);
  await stt.submit();
  assert.equal(requests.length, 1);
  assert.equal(requests[0][1].has("vad"), false);
  filter.checked = true;
  await stt.submit();
  assert.equal(requests.length, 1);
  assert.equal(panel.open, true);
  assert.equal(mode.reported, true);
});

test("editing text retires both completed and pending speech", async () => {
  const {tts, player, revoked} = playground();
  await tts.submit();
  assert.equal(player.hidden, false);
  tts.edit();
  assert.deepEqual(revoked, ["blob:output"]);
  const pending = tts.submit();
  tts.edit();
  await pending;
  assert.equal(player.hidden, true);
  assert.equal(player.src, undefined);
});
