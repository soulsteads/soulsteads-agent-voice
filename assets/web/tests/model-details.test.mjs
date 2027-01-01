import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { runInNewContext } from "node:vm";

const script = readFileSync(new URL("../app.js", import.meta.url), "utf8");
const renderer = script.match(/^function showDetails\(m\) \{[\s\S]*?^\}/m)?.[0];
assert.ok(renderer, "Model details renderer not found");

function detailsHtml(packing, q4k) {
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
  showDetails({ id: "pocket", configured: true, packed_q8: packing, packed_q4k: q4k });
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
