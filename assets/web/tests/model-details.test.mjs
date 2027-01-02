import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { runInNewContext } from "node:vm";

const script = readFileSync(new URL("../app.js", import.meta.url), "utf8");
const renderer = script.match(/^function showDetails\(m\) \{[\s\S]*?^\}/m)?.[0];
assert.ok(renderer, "Model details renderer not found");

function detailsHtml(packing, q4k, speculative) {
  const body = {};
  const showDetails = runInNewContext(`(${renderer})`, {
    $: (selector) => {
      assert.equal(selector, "#details .ss-dialog-body");
      return body;
    },
    active: () => false,
    identity: () => "",
    action: () => "",
    esc: String,
    details: { showModal: () => {} },
  });
  showDetails({ id: "pocket", configured: true, packed_q8: packing, packed_q4k: q4k, speculative, draft_tokens: speculative?.draft_tokens });
  return body.innerHTML;
}

test("model details do not claim un-packed checkpoints were expanded", () => {
  assert.match(detailsHtml(false), /<dt>Q8_0 projections<\/dt><dd>Not packed<\/dd>/);
  assert.match(detailsHtml(true), /<dt>Q8_0 projections<\/dt><dd>Packed<\/dd>/);
  assert.doesNotMatch(detailsHtml(null), /Q8_0 projections/);
});

test("Q4_K details reflect the active device and omit unrelated Q8_0", () => {
  assert.match(detailsHtml(false, true), /<dt>Q4_K projections<\/dt><dd>Packed<\/dd>/);
  assert.match(detailsHtml(false, false), /<dt>Q4_K projections<\/dt><dd>Not packed<\/dd>/);
  assert.doesNotMatch(detailsHtml(false, true), /Q8_0 projections/);
  assert.doesNotMatch(detailsHtml(true), /Q4_K projections/);
});

test("speculative decoding shows the active method and observed counters", () => {
  const render = spec => detailsHtml(null, null, spec);
  assert.doesNotMatch(render(null), /Speculative decoding/);
  const blank = render({ method: "rnnt_blank", blank_frames: 4, accepted: 2, proposed: 3, target_passes: 5 });
  assert.match(blank, /up to 4 frames/);
  assert.match(blank, /2 of 3 \(67%\)/);
  assert.match(blank, /Target passes<\/dt><dd>5/);
  const lookup = render({ method: "whisper_lookup", lookup_ngram: 2, draft_tokens: 4, proposed: 0 });
  assert.match(lookup, /Match 2 tokens · draft up to 4/);
  assert.doesNotMatch(lookup, /Accepted proposals|Draft weights/);
  assert.match(render({ method: "whisper_draft", draft_tokens: 3, draft_ready: false }), /Missing/);
});

test("TTS details distinguish codec batching from speech token verification", () => {
  const flow = detailsHtml(null, null, {method: "codec_continuation", codec_frames: 3, target_passes: 16, codec_passes: 6});
  assert.match(flow, /Speech continuation · up to 3 frames/);
  assert.match(flow, /Flow model steps<\/dt><dd>16/);
  assert.match(flow, /Codec passes<\/dt><dd>6/);
  const speech = detailsHtml(null, null, {method: "speech_lookup", lookup_ngram: 2, draft_tokens: 4});
  assert.match(speech, /Speech token lookup · match 2, draft up to 4/);
  assert.doesNotMatch(speech, /Codec passes/);
});
