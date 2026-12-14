// Exercise the real render function using a saved response from the local API.
const fs = require('node:fs');
const assert = require('node:assert/strict');
const html = fs.readFileSync('app/demo.html', 'utf8');
const payload = JSON.parse(fs.readFileSync('outputs/pilot_images/comparison-check.json', 'utf8'));
const elements = {};
global.document = {
  getElementById(id) { return elements[id] ||= {innerHTML: '', hidden: true}; },
  addEventListener() {},
};
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
new Function('payload', script + '\nrenderSteps(payload);')(payload);
const steps = elements.steps.innerHTML;
assert.equal(elements.steps.hidden, false);
assert.equal((steps.match(/<section/g) || []).length, 5);
assert.equal((steps.match(/data:image\/png;base64,/g) || []).length, 7);
for (const label of ['CLIP', 'DINO', '36 DCT/Haar features', 'Mask decoder output', 'Processing times', 'Softmax']) {
  assert.ok(steps.includes(label), label);
}
const markup = steps.replace(/data:image\/png;base64,[^\"]*/g, 'image');
assert.ok(!markup.includes('undefined') && !markup.includes('NaN'));
for (const name of ['LENS', 'MaskCLIP']) {
  assert.ok(elements.result.innerHTML.includes(payload[name].score.toFixed(4)));
  assert.ok(elements.result.innerHTML.includes(payload[name].threshold.toFixed(4)));
}
assert.equal(payload.LENS.explain.input.sha256, payload.MaskCLIP.explain.input.sha256);
const changed = structuredClone(payload);
changed.LENS.flagged = true;
changed.MaskCLIP.flagged = false;
new Function('payload', script + '\nrenderSteps(payload);')(changed);
assert.ok(elements.result.innerHTML.includes('Review recommended'));
assert.ok(elements.result.innerHTML.includes('Below threshold'));
console.log('Actual comparison response rendered both models, four paired stages and seven previews.');
