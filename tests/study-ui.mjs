import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import vm from 'node:vm';
import * as engine from '../engine.js';
import * as lesson from '../lesson.js';
import * as computation from '../computation-lesson.js';
import * as tokenModule from '../qwen2-tokenizer.js';
import * as studyUI from '../study-ui.js';

// Isolated arithmetic fixtures exercise the renderer; they are never shipped as
// model results or substituted into the application in the browser.
function fixtureRows(length = 7) {
  return Array.from({ length }, (_, position) => ({ layers: Array.from({ length: 24 }, () => ({
    q: Float32Array.from({ length: 896 }, (_, d) => (d + 1) / 896),
    k: Float32Array.from({ length: 128 }, (_, d) => (position + 1) * (d + 1) / 128),
    v: Float32Array.from({ length: 128 }, (_, d) => (position + 1) - d / 128),
    weights: Array.from({ length: 14 }, () => new Float32Array(position + 1).fill(1 / (position + 1))),
  })) }));
}

test('the twelve original stages keep explicit input and output handoffs', () => {
  assert.equal(studyUI.STAGE_GUIDES.length, 12);
  for (let stage = 0; stage < 12; stage++) {
    const html = studyUI.renderStageGuide(stage);
    assert.ok(html.includes('本阶段输入与输出'));
    assert.ok(!/undefined|NaN/.test(html));
  }
});

test('attention tracking uses all 64 dimensions and the correct shared KV head', () => {
  const rows = fixtureRows();
  for (const head of [0, 6, 7, 13]) {
    const data = studyUI.attentionTrace({ rows, length: rows.length, layer: 3, query: 4, key: 2, head });
    const kv = Math.floor(head / 7);
    let dot = 0;
    for (let d = 0; d < 64; d++) dot += rows[4].layers[3].q[head * 64 + d] * rows[2].layers[3].k[kv * 64 + d];
    assert.equal(data.kv, kv);
    assert.equal(data.dot, dot);
    assert.equal(data.scaled, Math.fround(dot / 8));
    assert.equal(data.weight, rows[4].layers[3].weights[head][2]);
    assert.equal(data.allowed, 5);
    for (let d = 0; d < 4; d++) assert.equal(data.contributions[d].product,
      data.weight * rows[2].layers[3].v[kv * 64 + d]);
    assert.ok(Math.abs(data.rowSum - 1) < 1e-6);
  }
});

test('future keys remain inspectable but have zero weight and zero contribution', () => {
  const data = studyUI.attentionTrace({ rows: fixtureRows(), length: 7, layer: 0, query: 2, key: 4, head: 13 });
  assert.equal(data.masked, true);
  assert.equal(data.weight, 0);
  assert.ok(data.contributions.every(item => item.product === 0));
  const html = studyUI.renderAttentionTrace(data, { queryToken: '<query>', keyToken: '名字' });
  assert.ok(html.includes('−∞'));
  assert.ok(html.includes('前两项仅用于展示遮罩前的对照值'));
  assert.ok(html.includes('全部 3 个可见位置'));
  assert.ok(html.includes('&lt;query&gt;'));
  assert.ok(!html.includes('<query>'));
});

test('missing model results do not produce made-up attention numbers', () => {
  assert.equal(studyUI.attentionTrace({ rows: [], length: 0, layer: 0, query: 0, key: 0, head: 0 }), null);
  assert.equal(studyUI.attentionTrace({ rows: fixtureRows(), length: 7, layer: 0, query: 2, key: 2, head: 14 }), null);
  assert.equal(studyUI.attentionTrace({ rows: fixtureRows(), length: 3, layer: 0, query: 2, key: 4, head: 0 }), null);
});

test('vector comparisons use the same zero and scale for all series', () => {
  const html = studyUI.renderVectorComparison([
    { label: '输入 <x>', values: new Float32Array([-1, 0, 1]) },
    { label: '输出 y', values: new Float32Array([-2, 0, 2]) },
  ]);
  assert.ok(html.includes('left:26%;width:24%'));
  assert.ok(html.includes('left:2%;width:48%'));
  assert.ok(html.includes('left:50%;width:0%'));
  assert.ok(html.includes('前 3 / 3 个分量'));
  assert.ok(html.includes('输入 &lt;x&gt;'));
  const zero = studyUI.renderVectorComparison([{ label: '零向量', values: new Float32Array(896) }]);
  assert.ok(!/NaN|Infinity|undefined/.test(zero));
});

async function appHarness() {
  const elements = new Map();
  const handlers = new Map();
  const element = id => {
    if (!elements.has(id)) elements.set(id, { children: [], innerHTML: '', value: '', dataset: {},
      setAttribute() {}, removeAttribute() {}, addEventListener() {}, querySelectorAll: () => [],
      querySelector: () => null, focus() {}, scrollIntoView() {},
    });
    return elements.get(id);
  };
  let callbacks;
  let latestDiagram;
  const sourceURL = new URL('../app.js', import.meta.url);
  let source = await readFile(sourceURL, 'utf8');
  source = source.replace(/^import .*;\r?\n/gm, '').replaceAll('import.meta.url', JSON.stringify(sourceURL.href))
    .replace(/^ensureTokenizer\(\)\.then.*$/m, '');
  source += `\nglobalThis.studyTest = { get state() { return state; }, go, navigate, showLessonStep,
    setup(fixture) { tokenizer = fixture.tokenizer; questionLesson = fixture.lesson; promptIds = fixture.ids;
      state = { ...startState(), activations: fixture.rows ?? [], logits: fixture.logits ?? null }; render(); },
    loading() { busy = true; loadingModel = true; render(); } };`;
  const context = vm.createContext({ ...engine, ...lesson, ...computation, ...tokenModule, ...studyUI,
    createFlow: options => { callbacks = options; return data => { latestDiagram = data; }; },
    modelJSON() { throw new Error('unexpected network'); }, URL,
    document: { getElementById: element, addEventListener: (name, callback) => handlers.set(name, callback), querySelectorAll: () => [] },
    location: { hostname: 'localhost' }, matchMedia: () => ({ matches: false }), console,
  });
  vm.runInContext(source, context);
  const words = ['你', '叫', '什么', '名字'];
  const tokenBytes = words.map(word => new TextEncoder().encode(word));
  let start = 0;
  const tokens = words.map((label, i) => {
    const token = { id: i + 1, label, bytes: tokenBytes[i], start, position: i + 2 };
    start += tokenBytes[i].length;
    return token;
  });
  const ids = [0, 0, 1, 2, 3, 4, 0];
  const sample = { ids, tokenizer: { labels: ['模板', ...words], decode: () => '' },
    lesson: { tokens, bytes: new TextEncoder().encode('你叫什么名字'), merges: [], before: '', after: '',
      promptIds: ids, vocabSize: 151643, addedTokens: 22 } };
  return { api: context.studyTest, sample, elements, callbacks, handlers, diagram: () => latestDiagram };
}

test('model downloads allow reading the first two stages without inventing model values', async () => {
  const { api, sample, elements } = await appHarness();
  api.setup(sample);
  api.loading();
  for (let n = 0; n < 4; n++) api.navigate(1);
  assert.equal(api.state.stage, 1);
  assert.equal(elements.get('next').disabled, false);
  assert.ok(elements.get('stage-content').innerHTML.includes('正在准备真实权重'));
  for (let n = 0; n < 4; n++) api.navigate(1);
  assert.equal(api.state.stage, 2);
  assert.equal(elements.get('next').disabled, true, 'actual numerical stages wait for the model');
  api.navigate(-1);
  assert.equal(api.state.stage, 1, 'reading backwards still works while downloading');
});

test('query/key selection, head changes, and closing the inspector remain synchronized', async () => {
  const { api, sample, callbacks, elements, diagram, handlers } = await appHarness();
  api.setup({ ...sample, rows: fixtureRows(), logits: new Float32Array(16) });
  callbacks.inspectAttention(2, 4);
  assert.equal(api.state.row, 2);
  assert.equal(api.state.attentionKey, 4);
  assert.equal(diagram().selectedKey, 4);
  assert.equal(elements.get('attention-inspector').hidden, false);
  callbacks.selectHead(13);
  assert.ok(elements.get('attention-inspector').innerHTML.includes('Q 头 14 使用 KV 头 2'));
  handlers.get('click')({ target: { closest: () => ({ dataset: { closeAttention: '' } }) } });
  assert.equal(api.state.attentionKey, null);
  assert.equal(elements.get('attention-inspector').hidden, true);
  callbacks.inspectAttention(2, 4);
  callbacks.pickRow(3);
  assert.equal(api.state.row, 3);
  assert.equal(api.state.attentionKey, null, 'a new observed token clears the previous pair');
});
