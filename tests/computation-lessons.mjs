// Offline acceptance: use the shipped Qwen weights, never substitute demo numbers.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import vm from 'node:vm';
import * as engine from '../engine.js';
import * as lesson from '../lesson.js';
import * as computation from '../computation-lesson.js';
import * as tokenModule from '../qwen2-tokenizer.js';
import * as studyUI from '../study-ui.js';
import { Qwen2 } from '../qwen2-runtime.js';

const base = new URL('../', import.meta.url);
const json = async name => JSON.parse(await readFile(new URL(name, base), 'utf8'));
const manifest = await json('qwen2.5/q8-v1/weights.json');
const weights = {};
for (const shard of manifest.shards) {
  const bytes = new Uint8Array(await readFile(new URL(`qwen2.5/q8-v1/${shard.file}`, base)));
  for (const [name, tensor] of Object.entries(shard.tensors)) {
    const { kind, shape, offset, scaleOffset } = tensor;
    const size = shape.reduce((a, b) => a * b, 1);
    weights[name] = kind === 'float' ? new Float32Array(bytes.buffer, offset, size) : {
      weight: new Int8Array(bytes.buffer, offset, size),
      scale: new Float32Array(bytes.buffer, scaleOffset, shape[0]), rows: shape[0], columns: shape[1],
    };
  }
}
const tokenizer = new tokenModule.Qwen2Tokenizer(await json('qwen2.5/tokenizer.json'));
const questionLesson = lesson.prepareQuestion(engine.QUESTION, tokenizer, engine.SYSTEM_PROMPT);
const ids = questionLesson.promptIds;
const model = new Qwen2(weights);
const rows = ids.map(id => model.forward(id));
const logits = model.logits(rows.at(-1));
const config = { temperature: .7, method: 'top-p', p: .8, k: 20, seed: 42 };
const round = { length: ids.length, logits, config };
const trace = { ids, logits, layers: Array.from({ length: 24 }, (_, layer) => ({
  k: rows.map(r => r.layers[layer].k), v: rows.map(r => r.layers[layer].v),
})) };
const near = (a, b, tolerance = 1e-5) => assert.ok(Math.abs(a - b) < tolerance, `${a} != ${b}`);
const escape = s => String(s).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;');
const tokenById = id => escape(tokenizer.labels[id] ?? id);
let scenes = 0;
for (const row of [questionLesson.tokens[1].position, ids.length - 1]) {
  for (const layerIndex of [0, 23]) for (const head of [0, 6, 7, 13]) {
    const a = rows[row].layers[layerIndex], offset = Math.floor(head / 7) * 64;
    near(Array.from(a.weights[head]).reduce((x, y) => x + y, 0), 1);
    for (let d = 0; d < 4; d++) {
      near(a.mixed[head * 64 + d], Array.from(a.weights[head]).reduce((sum, p, j) => sum + p * rows[j].layers[layerIndex].v[offset + d], 0));
      near(a.residual[d], Math.fround(a.input[d] + a.projected[d]));
      near(a.output[d], Math.fround(a.residual[d] + a.compressed[d]));
      near(a.activated[d], Math.fround(a.gate[d] / (1 + Math.exp(-a.gate[d])) * a.up[d]));
    }
    for (const [stage, steps] of Object.entries(computation.COMPUTATION_STEPS)) for (let step = 0; step <= steps.length; step++) {
      const html = computation.renderComputation({ stage: +stage, step, layer: a, layerIndex, row, head,
        trace, rows, norms: model.norms, round, roundIndex: 0, promptLength: ids.length,
        decode: (...args) => tokenizer.decode(...args), escape, tokenById, tokenName: j => tokenById(ids[j]),
      });
      assert.ok(html.includes('substep-explain'));
      assert.ok(!html.includes('NaN') && !html.includes('undefined'), `stage=${stage} step=${step} layer=${layerIndex} head=${head}: ${html.match(/.{0,80}(?:NaN|undefined).{0,80}/)?.[0]}`);
      if (step === steps.length) assert.ok(html.includes('calc-handoff'));
      scenes++;
    }
  }
}
// Exercise the real application navigation against a minimal DOM, offline.
const elements = new Map();
const element = id => {
  if (!elements.has(id)) elements.set(id, { children: [], innerHTML: '', value: '', dataset: {},
    setAttribute() {}, removeAttribute() {}, addEventListener() {}, querySelectorAll: () => [],
    focus() {}, scrollIntoView() {},
  });
  return elements.get(id);
};
let source = await readFile(new URL('app.js', base), 'utf8');
source = source.replace(/^import .*;\r?\n/gm, '').replaceAll('import.meta.url', JSON.stringify(base.href))
  .replace(/^ensureTokenizer\(\)\.then.*$/m, '');
source += '\nglobalThis.acceptance = { get state() { return state; }, go, navigate, showLessonStep, selectRound, selectPosition, setLayer, renderStage, async ready(fixture) { tokenizer = fixture.tokenizer; questionLesson = fixture.questionLesson; promptIds = fixture.ids; norms = fixture.norms; state = { ...startState(), activations: fixture.rows, logits: fixture.logits }; worker = { postMessage() { const pending = workerPending; workerPending = undefined; pending.resolve(fixture.append); } }; render(); } };';
const context = vm.createContext({ ...engine, ...lesson, ...computation, ...tokenModule, ...studyUI,
  createFlow: () => () => {}, modelJSON() { throw new Error('unexpected network'); }, URL,
  document: { getElementById: element, addEventListener() {}, querySelectorAll: () => [] },
  location: { hostname: 'localhost' }, matchMedia: () => ({ matches: false }), console,
});
vm.runInContext(source, context);
const api = context.acceptance;
const ranked = computation.rankedFor(logits, config);
const chosen = engine.choose(ranked, engine.randomAt(config.seed, 0));
const nextRow = model.forward(chosen), nextLogits = model.logits(nextRow);
await api.ready({ tokenizer, questionLesson, ids, norms: model.norms, rows, logits, append: { rows: [nextRow], logits: nextLogits } });
for (let stage = 3; stage <= 10; stage++) {
  api.go(stage);
  assert.equal(api.state.lessonStep, 0);
  await api.showLessonStep(99);
  assert.equal(api.state.lessonStep, 0, 'cannot skip ahead');
  for (let step = 1; step <= computation.COMPUTATION_STEPS[stage].length; step++) {
    await api.showLessonStep(step);
    assert.equal(api.state.lessonStep, step);
  }
}
api.go(11);
await api.showLessonStep(1);
assert.equal(api.state.history.length, 0, 'selection is still a preview');
await api.showLessonStep(2);
assert.equal(api.state.history.length, 1, 'append exactly once');
await api.showLessonStep(1);
await api.showLessonStep(2);
assert.equal(api.state.history.length, 1, 'replay never appends twice');
await api.showLessonStep(3);
await api.showLessonStep(4);
api.navigate(1);
assert.equal(api.state.round, 1);
assert.equal(api.state.stage, 3);
assert.equal(api.state.layer, 0);
assert.equal(api.state.row, ids.length, 'follow newly appended position');
assert.equal(api.state.lessonStep, 0);
api.go(2);
assert.equal(api.state.row, ids.length);
assert.ok(elements.get('stage-content').innerHTML.includes('本层输入 X'), 'new token stays selected through layer-1 RMSNorm');
api.go(8); api.setLayer(23); api.renderStage();
for (let step = 1; step <= 5; step++) await api.showLessonStep(step);
api.navigate(1);
assert.equal(api.state.stage, 9, 'last layer hands off to final scoring');
assert.ok(elements.get('stage-content').innerHTML.includes('最终 RMSNorm'));
for (const config of [
  { temperature: .7, method: 'greedy', k: 20, p: .8, seed: 42 },
  { temperature: 1.4, method: 'top-k', k: 1, p: .8, seed: 42 },
  { temperature: 1, method: 'top-p', k: 20, p: 1, seed: 42 },
]) {
  const ranked = computation.rankedFor(logits, config);
  assert.equal(ranked.length, engine.TOKEN_VOCAB);
  near(ranked.reduce((sum, r) => sum + r.filtered, 0), 1);
  const html = computation.renderComputation({ stage: 10, step: 4, trace, round: { ...round, config },
    roundIndex: 0, tokenById, tokenName: j => tokenById(ids[j]), row: 0 });
  assert.ok(!html.includes('undefined') && !html.includes('NaN'));
}
api.selectRound(0);
api.state.history[0].chosen = tokenModule.EOS;
api.go(11);
for (let step = 1; step <= 4; step++) await api.showLessonStep(step);
assert.equal(elements.get('next').disabled, true, 'EOS disables next round');
const stoppedRound = api.state.round;
api.navigate(1);
assert.equal(api.state.round, stoppedRound, 'EOS cannot enter another round');
console.log(`PASS: ${scenes} real-weight scenes; GQA, aggregation, SwiGLU, residuals; all page substeps, replay, append and next-round continuity.`);
