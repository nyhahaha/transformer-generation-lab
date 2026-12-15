import { QUESTION, SYSTEM_PROMPT, MAX_NEW, WIDTH, LAYERS, HEADS, KV_HEADS, HEAD_WIDTH, VOCAB_SIZE, distribution, randomAt, choose } from './engine.js';
import { Qwen2Tokenizer, EOS, END_OF_TEXT } from './qwen2-tokenizer.js';
import { modelJSON } from './model-cache.js';
import { createFlow } from './flow.js';
import { LESSON_STEPS, prepareQuestion, renderLesson } from './lesson.js';
import { COMPUTATION_STEPS, renderComputation } from './computation-lesson.js';
import { renderExplorationQuiz } from './exploration-quiz.runtime.js?v=046c3979c72b';

const byId = id => document.getElementById(id);
const localPreview = ['127.0.0.1', 'localhost', '[::1]'].includes(location.hostname);
const pad = n => String(n).padStart(2, '0');
const num = (n, digits = 3) => Number.isFinite(n) ? (Math.abs(n) < 0.5 * 10 ** -digits ? 0 : n).toFixed(digits) : '−∞';
const pct = n => `${(n * 100).toFixed(n > 0 && n < 0.001 ? 3 : 1)}%`;
const label = id => tokenizer?.labels[id] ?? (id === EOS ? 'EOS' : String(id));
const escape = value => String(value).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
const showToken = id => escape(label(id));
let tokenizer;
let questionLesson;
let promptIds = [];
let worker;
let workerRequest = 0;
let workerPending;
let norms;
let busy = false;
let workbenchReset = 'idle';
let resetStatusTimer;
const initialConfig = () => ({ temperature: 0.7, method: 'top-p', k: 20, p: 0.8, seed: 42 });
const startState = () => ({ stage: 0, layer: 0, head: 0, row: questionLesson?.tokens[0].position ?? 0, lessonStep: 0, lessonToken: 0, round: 0, tabs: {}, pages: {}, history: [], ids: [...promptIds], config: initialConfig(), done: false, activations: [], logits: null });
let state = startState();

const usesIntroLesson = () => state.stage < 2 || (state.stage === 2 && state.layer === 0 &&
  (!questionLesson || questionLesson.tokens.some(token => token.position === state.row)));
const stepNames = () => usesIntroLesson() ? LESSON_STEPS[state.stage] : COMPUTATION_STEPS[state.stage];

const stages = [
  ['切分文本', 'Qwen BPE', '从用户正文出发，查看字节怎样合成 token。'],
  ['词向量与位置', '词嵌入与 RoPE', '跟踪同一组 Token ID 怎样进入第一层解码器。'],
  ['注意力前归一化', 'RMSNorm 1', '查看每个 token 怎样调整进入注意力前的向量尺度。'],
  ['Q / K / V 投影', '线性映射 + RoPE', '输入分别投影出 Q、K、V；Q、K 再施加旋转位置编码 RoPE。2 个 KV 头被 14 个 Q 头共享。'],
  ['缩放与因果遮罩', '缩放点积 + 因果遮罩 + GQA', '跟踪同一个查询头：先与各位置的键打分，再除以 √64，最后遮住未来位置。'],
  ['注意力聚合', 'Softmax → 加权求和', '用注意力权重对 V 加权求和，每个 Q 头得到一个 64 维输出。'],
  ['输出投影与残差', 'o_proj → 残差相加', '14 个头输出拼接后经过输出投影，再加回该层输入。'],
  ['前馈前归一化', 'RMSNorm 2', '送入前馈前，对刚更新的向量再做一次 RMSNorm。'],
  ['SwiGLU 前馈与残差', 'gate/up → SiLU → down → 残差', '前馈用 SwiGLU：gate 经 SiLU 后与 up 逐项相乘，再降维并加回残差。'],
  ['最终归一化与打分', '最终 RMSNorm → logits', '对最后输出做 RMSNorm，与词嵌入点积得到全词表 logits。'],
  ['候选概率与采样', '温度 → Softmax → 筛选 → 选择', '温度缩放后算 Softmax，再按采样策略筛选并选出一个 token。'],
  ['拼接与循环生成', '追加 → 再推理 / 停止', '把新 token 追加到序列继续推理，直到生成 <|im_end|> 或达到上限。'],
];

function choiceButtons(items, key, current) {
  return `<div class="segmented">${items.map(([name, value]) => `<button type="button" data-${key}="${value}" aria-pressed="${value === current}">${name}</button>`).join('')}</div>`;
}

function selectedRound() {
  return state.history[state.round] ?? { length: state.ids.length, logits: state.logits, config: state.config };
}

function visiblePositions(length = selectedRound().length) {
  const question = questionLesson?.tokens.map(token => token.position) ?? [];
  const generated = Array.from({ length: Math.max(0, length - promptIds.length) }, (_, i) => promptIds.length + i);
  return [...question, ...generated].filter(position => position < length);
}

function positionLabel(position) {
  if (position === promptIds.length - 1) return '回答起点';
  return `${showToken(state.ids[position])} · 位置 ${position}`;
}

function selectPosition(position) {
  state.row = position;
  const index = questionLesson?.tokens.findIndex(token => token.position === position);
  if (index >= 0) state.lessonToken = index;
}

function inputContext(round) {
  if (!questionLesson) return '';
  const positions = visiblePositions(round.length);
  const reply = decode(state.ids.slice(promptIds.length, round.length), true);
  return `<div class="stage-input">${reply ? `<p>本轮已有回答 <strong>${escape(reply)}</strong></p>` : ''}<div class="token-strip">${positions.map(position => `<button type="button" class="token-box" data-input-position="${position}" aria-pressed="${position === state.row}"><strong>${showToken(state.ids[position])}</strong><small>ID ${state.ids[position]} · 位置 ${position}</small></button>`).join('')}</div></div>`;
}

function templateDetails(round) {
  return `<details class="lesson-details context-details"><summary>查看本轮完整模型输入</summary><pre>${escape(decode(state.ids.slice(0, round.length), true))}</pre></details>`;
}

function composeTrace(round) {
  const ids = state.ids.slice(0, round.length);
  if (!round.logits) return { ids };
  const rows = state.activations.slice(0, round.length);
  const gather = (records, keys) => Object.fromEntries(keys.map(key => [key, records.map(item => item[key])]));
  const rms = items => gather(items, ['rms', 'normalized', 'out']);
  const layers = Array.from({ length: LAYERS }, (_, index) => {
    const items = rows.map(row => row.layers[index]);
    return {
      ...gather(items, ['input', 'q', 'k', 'v', 'mixed', 'projected', 'residual', 'gate', 'up', 'activated', 'compressed', 'output']),
      rms1: rms(items.map(item => item.rms1)),
      rms2: rms(items.map(item => item.rms2)),
      weights: items.map(item => item.weights),
    };
  });
  const final = rms(rows.map(row => row.final));
  return { ids, layers, final, last: final.out.at(-1), logits: round.logits };
}

function renderNav() {
  if (!byId('stage-nav').children.length) {
    byId('stage-nav').innerHTML = stages.map(([title], index) => `${({ 0: '<div class="stage-group">输入</div>', 2: '<div class="stage-group">解码层 × 24</div>', 9: '<div class="stage-group">输出与生成</div>' })[index] ?? ''}<button type="button" class="stage-nav-button" data-stage="${index}"><span>${pad(index + 1)}</span>${title}<span class="stage-chevron" aria-hidden="true">›</span></button>`).join('');
  }
  byId('stage-nav').querySelectorAll('button').forEach(button => {
    if (+button.dataset.stage === state.stage) button.setAttribute('aria-current', 'step');
    else button.removeAttribute('aria-current');
  });
  byId('step-count').textContent = `${pad(state.stage + 1)} / ${stages.length}`;
  byId('previous').disabled = state.stage === 0 && state.lessonStep === 0;
  byId('next').disabled = busy || (state.stage === 11 && state.lessonStep === 4 &&
    (selectedRound().chosen === EOS || selectedRound().chosen === END_OF_TEXT || state.round + 1 >= MAX_NEW));
}

function renderConsole() {
  const emitted = state.history.filter(round => round.chosen !== EOS && round.chosen !== END_OF_TEXT).length;
  byId('generation-count').textContent = `${emitted} 个 token`;
  const reply = (tokenizer && decode(state.history.map(round => round.chosen), !state.done)) ?? '';
  byId('decoded-reply').textContent = reply || (emitted ? '等待拼成完整字符' : '');
  byId('decoded-reply').hidden = emitted === 0;
  const html = state.history.length ? state.history.map((round, i) => `<button type="button" data-round="${i}" class="generated-token ${round.chosen === EOS || round.chosen === END_OF_TEXT ? 'eos' : ''} ${i === state.round ? 'is-selected' : ''}" aria-pressed="${i === state.round}" aria-label="第 ${i + 1} 轮，${showToken(round.chosen)}">${showToken(round.chosen)}</button>`).join('') : '<span class="placeholder"><span class="waiting-doodle" aria-hidden="true">✧</span>下一份回答，还在礼物盒里</span>';
  if (byId('generated').innerHTML !== html) byId('generated').innerHTML = html;
  byId('generate').disabled = byId('run').disabled = state.done || busy || !state.logits;
  const restart = byId('restart-console');
  restart.hidden = state.history.length === 0;
  restart.disabled = busy || !state.logits;
  byId('round').innerHTML = state.history.map((round, i) => `<option value="${i}">第 ${i + 1} 轮 · ${showToken(round.chosen)}</option>`).join('') + (state.done ? '' : `<option value="${state.history.length}">第 ${state.history.length + 1} 轮 · 待生成</option>`);
  byId('round').value = state.round;
  const { temperature, method, k, p, seed } = state.config;
  byId('method').value = method;
  byId('temperature').value = temperature;
  byId('temperature-value').textContent = temperature.toFixed(1);
  byId('method-settings').hidden = method === 'greedy';
  const threshold = byId('threshold');
  const config = method === 'top-k' ? [1, VOCAB_SIZE, 1, k] : [0.05, 1, 0.01, p];
  [threshold.min, threshold.max, threshold.step, threshold.value] = config;
  threshold.setAttribute('aria-label', method === 'top-k' ? '保留候选数 k' : '累计概率 p');
  byId('threshold-label').textContent = method === 'top-k' ? '保留候选数 k' : '累计概率 p';
  byId('threshold-value').textContent = method === 'top-k' ? k : p.toFixed(2);
  if (document.activeElement !== byId('seed')) byId('seed').value = seed;
}

function metric(title, value) {
  return `<div class="metric"><small>${title}</small><strong>${value}</strong></div>`;
}

function heat(value, mode, max) {
  if (!Number.isFinite(value)) return '';
  const amount = Math.min(0.94, Math.abs(value) / (max || 1));
  const color = mode === 'probability' || value >= 0 ? '79,166,136' : '112,150,178';
  return ` style="--cell:rgba(${color},${(0.07 + 0.47 * amount).toFixed(3)})"`;
}

function matrix(title, values, trace, { seqColumns = false, rowLabels, mode, rowOffset = 0, allPositions = false, columnPositions } = {}) {
  const columns = columnPositions?.length ?? values[0].length;
  const size = seqColumns ? columns : 12;
  const page = Math.max(0, Math.min(state.pages[title] ?? 0, Math.ceil(columns / size) - 1));
  const start = page * size;
  const end = Math.min(columns, start + size);
  const visible = Array.from({ length: end - start }, (_, index) => columnPositions?.[start + index] ?? start + index);
  let max = 1;
  if (mode !== 'probability') {
    max = 0;
    for (const row of values) for (const value of row) if (Number.isFinite(value)) max = Math.max(max, Math.abs(value));
  }
  const colNames = visible.map(i => seqColumns ? `${showToken(trace.ids[i])}·${i}` : `${i}`);
  function rowName(i) {
    return rowLabels ? rowLabels[i] : positionLabel(i + rowOffset);
  }
  const rows = rowLabels || allPositions || values.length !== trace.ids.length ? values.map((_, i) => i) : visiblePositions(trace.ids.length);
  const body = rows.map(i => `<tr${!rowLabels && state.row === i + rowOffset ? ' class="active-row"' : ''}><th scope="row" class="row-name">${rowName(i)}</th>${visible.map((column, j) => {
    const row = values[i];
    const value = row[column];
    const detail = `${title} [${rowName(i)}, ${colNames[j]}] = ${num(value, 6)}`;
    return `<td><button type="button" class="matrix-cell${Number.isFinite(value) ? '' : ' masked'}"${heat(value, mode, max)} data-cell="${escape(detail)}"${rowLabels ? '' : ` data-row="${i + rowOffset}"`} aria-label="${escape(detail)}" title="${escape(detail)}">${num(value, 2)}</button></td>`;
  }).join('')}</tr>`).join('');
  const pageChoice = columns > size ? `<label class="matrix-pages"><span>查看列</span><select class="tiny-button" data-matrix-page="${escape(title)}" aria-label="${escape(title)} 列范围">${Array.from({ length: Math.ceil(columns / size) }, (_, i) => `<option value="${i}"${i === page ? ' selected' : ''}>${i * size}–${Math.min(columns, (i + 1) * size) - 1}</option>`).join('')}</select></label>` : '';
  return `<section class="matrix-card"><h4 class="matrix-title"><span>${title}</span><small>${rows.length} × ${columns}</small></h4>${pageChoice}<div class="matrix-scroll"><table class="matrix" aria-label="${title}"><thead><tr><th scope="col">${seqColumns ? 'Q ＼ K' : '位置'}</th>${colNames.map(name => `<th scope="col">${name}</th>`).join('')}</tr></thead><tbody>${body}</tbody></table></div><p class="cell-detail" aria-live="polite">点击单元格查看数值</p></section>`;
}

const legend = '<div class="legend"><span>负值</span><i aria-hidden="true"></i><span>正值</span></div>';
const formula = text => `<p class="formula">${escape(text)}</p>`;
const chain = steps => `<div class="transform-chain">${steps.map(name => `<b>${name}</b>`).join('<span aria-hidden="true">→</span>')}</div>`;
const explain = html => `<p class="explain">${html}</p>`;

function views(names) {
  const chosen = state.tabs[state.stage] ?? 0;
  return [`<div class="tab-line">${choiceButtons(names.map((name, i) => [name, i]), 'view', chosen)}</div>`, chosen];
}

function normContent(trace, input, norm, weight, name) {
  const [tabs, active] = views(['输出', '归一化前', '标准化后', '缩放参数']);
  const rmsValue = norm.rms[state.row];
  const matrices = [norm.out, input, norm.normalized, [weight]];
  const names = [`${name} 输出`, `${name} 输入`, '标准化结果 z', '缩放参数 γ'];
  return tabs + matrix(names[active], matrices[active], trace, active === 3 ? { rowLabels: ['γ'] } : {}) + legend + `<div class="metric-row">${metric('位置', `${state.row} · ${showToken(trace.ids[state.row])}`)}${metric('均方根 RMS', num(rmsValue))}${metric('维度', WIDTH)}</div>` + formula('z = x / √(mean(x²) + 0.000001)\n输出 = γ ⊙ z');
}

function qkv(trace, layer) {
  const [tabs, active] = views(['查询 Q', '键 K', '值 V']);
  const part = ['Q', 'K', 'V'][active];
  const values = [layer.q, layer.k, layer.v][active];
  return tabs + matrix(`头投影 · ${part}`, [values[state.row]], trace, { rowOffset: state.row }) + legend + formula(`Q = RoPE(RMSNorm₁(X) · W_q + b_q)\nK = RoPE(RMSNorm₁(X) · W_k + b_k)\nV = RMSNorm₁(X) · W_v + b_v`) + explain(`Q 有 ${WIDTH} 维（${HEADS} 个查询头），K/V 各 ${KV_HEADS * HEAD_WIDTH} 维（${KV_HEADS} 个 KV 头，被 ${HEADS / KV_HEADS} 个查询头共享）。这是分组查询注意力 GQA。`);
}

function attentionMatrix(layer, head) {
  const seq = layer.weights.length;
  return Array.from({ length: seq }, (_, q) => {
    const w = layer.weights[q][head];
    return Array.from({ length: seq }, (_, k) => (k <= q ? w[k] : -Infinity));
  });
}

function attention(trace, layer) {
  const head = Math.min(state.head, HEADS - 1);
  const values = attentionMatrix(layer, head);
  const positions = visiblePositions(trace.ids.length);
  return matrix(`正文与回答的注意力 · 头 ${head + 1}`, values, trace, { seqColumns: true, mode: 'probability', columnPositions: positions }) + explain('行和列沿用「你叫什么名字」的 token，生成后接上已有回答。这里显示完整注意力中的对应部分，概率保留模型原值。模板位置也参与实际计算，可展开查看完整矩阵。') + `<details class="lesson-details"><summary>查看含聊天模板的完整注意力</summary>${matrix(`完整注意力权重 A · 头 ${head + 1}`, values, trace, { seqColumns: true, mode: 'probability', allPositions: true })}</details>` + formula('S[i, j] = (qᵢ · kⱼ) / √64\n当 j > i 时设为 −∞（因果遮罩）\nAᵢ = softmax(Sᵢ)');
}

function weighted(trace, layer) {
  return chain(['注意力权重 A', '值向量 V', '头输出 H']) + matrix('注意力输出 H（加权求和）', [layer.mixed[state.row]], trace, { rowOffset: state.row }) + legend + formula(`H[d] = Σⱼ A[j] × V[j, d]（${WIDTH} 维）`) + explain(`查询位置 ${state.row} 用它对各键的注意力权重，对前 ${state.row + 1} 个位置的 V 加权求和，得到 ${WIDTH} 维的头输出。`);
}

function combine(trace, layer) {
  const [tabs, active] = views(['残差相加后', '头输出拼接', '输出投影后', '残差来源']);
  return chain(['拼接 14 个头', '线性投影', '加回输入']) + tabs + matrix(['残差 R', '头输出拼接 H', '投影 O', '该层输入 X'][active], [layer.residual, layer.mixed, layer.projected, layer.input][active], trace) + legend + formula('O = H · W_o\nR = X + O');
}

function mlp(trace, layer) {
  const [tabs, active] = views(['层输出', 'gate 升维 4864', 'SwiGLU 激活', '降维 896', '残差来源']);
  return chain(['输入 896', 'gate/up 4864', 'SiLU(gate)·up', 'down 896', '残差相加']) + tabs + matrix(['层输出 Y', 'gate', 'SwiGLU(gate)·up', 'down 输出', '残差 R'][active], [layer.output, layer.gate, layer.activated, layer.compressed, layer.residual][active], trace) + legend + formula('gate = RMSNorm₂(R) · W_gate\nup = RMSNorm₂(R) · W_up\nh = SiLU(gate) ⊙ up\nY = R + h · W_down') + explain('Qwen 的前馈是 SwiGLU：先升到 4864 维，用 SiLU 门控，再降回 896 维并加回残差。');
}

const LIST_SIZE = 24;

function pageList(length, key) {
  const pages = Math.max(1, Math.ceil(length / LIST_SIZE));
  const page = Math.max(0, Math.min(state.pages[key] ?? 0, pages - 1));
  const start = page * LIST_SIZE;
  const end = Math.min(start + LIST_SIZE, length);
  const controls = pages > 1 ? `<div class="list-pages"><button type="button" class="tiny-button" data-list-prev="${key}" ${page === 0 ? 'disabled' : ''}>← 前页</button><span>${start + 1}–${end} / ${length.toLocaleString()}</span><label>页 <input type="number" data-list-page="${key}" aria-label="页码" min="1" max="${pages}" value="${page + 1}"></label><button type="button" class="tiny-button" data-list-next="${key}" ${page + 1 === pages ? 'disabled' : ''}>后页 →</button></div>` : '';
  return { start, end, controls };
}

function logitContent(trace) {
  const [tabs, active] = views(['最后位置', '全部位置', '词表打分', '归一化前', '缩放参数']);
  const last = trace.ids.length - 1;
  const best = trace.logits.reduce((id, value, index, all) => value > all[id] ? index : id, 0);
  const final = trace.layers.at(-1).output;
  const logitList = () => {
    const sorted = Array.from(trace.logits, (value, id) => [id, value]).filter(([id]) => id < 151665).sort((a, b) => b[1] - a[1] || a[0] - b[0]);
    const { start, end, controls } = pageList(sorted.length, 'logits-list');
    const page = sorted.slice(start, end);
    return controls + matrix('词表 logits（按分数降序）', page.map(([, value]) => [value]), trace,
      { rowLabels: page.map(([id], index) => `${index + start + 1} · ${showToken(id)} · ID ${id}`) });
  };
  const plots = [
    () => matrix('本轮回答预测的归一化向量 h', [trace.last], trace, { rowLabels: [positionLabel(last)] }),
    () => matrix('最终 RMSNorm 输出', trace.final.out, trace),
    logitList,
    () => matrix('最后一层输出', final, trace),
    () => matrix('最终 RMSNorm 参数', [norms.final], trace, { rowLabels: ['γ'] }),
  ];
  return tabs + plots[active]() + legend + explain(`模型根据问题「${QUESTION}」和本轮已有回答预测下一个 token。第 1 轮读取聊天模板末尾的回答起点，后续轮次读取上一个回答 token 的向量。当前最大 logit 对应 <strong>${showToken(best)}</strong>（ID ${best}），分数 ${num(trace.logits[best])}。`) + formula(`h = RMSNorm_final(Y)[最后]\nlogit[t] = h · E[t]`);
}

function sampleContent(round) {
  const { trace, config, chosen, random } = round;
  const rows = distribution(trace.logits, config);
  const sample = random ?? randomAt(config.seed, state.round);
  const preview = chosen ?? choose(rows, sample);
  const [tabs, active] = views(['排名前 8', '全部候选', '筛选保留项']);
  const group = active === 0 ? rows.slice(0, 8) : active === 1 ? rows : rows.filter(row => row.keep);
  const page = pageList(group.length, active === 2 ? 'kept-list' : 'probability-list');
  const shown = group.slice(page.start, page.end);
  const strategy = { greedy: '贪心', 'top-k': `Top-k · k=${config.k}`, 'top-p': `Top-p · p=${config.p.toFixed(2)}` }[config.method];
  const chart = `<div class="prob-scroll" role="table" aria-label="本轮候选概率"><div class="prob-header" role="row"><span role="columnheader">Token</span><span role="columnheader">Logit</span><span role="columnheader">Softmax 概率</span><span role="columnheader">筛选后</span></div>${shown.map(row => `<div class="prob-row${row.id === preview ? ' selected' : ''}" role="row"><strong role="cell" title="词表 ID ${row.id}">${showToken(row.id)}${row.id === preview ? ' ✓' : ''}</strong><em role="cell">${num(row.logit, 2)}</em><span class="bar-field" role="cell"><span class="bar-track" aria-hidden="true"><i style="width:${row.prob * 100}%"></i></span><em>${pct(row.prob)}</em></span><em role="cell">${pct(row.filtered)}</em></div>`).join('')}</div>`;
  const picked = rows.find(row => row.id === preview);
  const high = rows.slice(0, rows.indexOf(picked) + 1).reduce((sum, row) => sum + row.filtered, 0);
  const reason = config.method === 'greedy' ? '贪心策略取最大值。' : `随机值 u = ${num(sample, 6)}，落在该项累计概率区间 [${num(high - picked.filtered, 6)}, ${num(high, 6)})。`;
  return `<div class="metric-row">${metric('本轮策略', strategy)}${metric('温度 T', config.temperature.toFixed(1))}${metric(chosen === undefined ? '待生成' : '已选 token', showToken(preview))}</div><p class="explain">${reason}</p><div class="tabs-label" style="margin-top:10px">候选分布</div>${tabs}${page.controls}${chart}${formula('p[t] = softmax(logit[t] / T)\n筛选后概率 = p[t] / 保留项概率之和')}`;
}

function decode(ids, streaming = false) {
  return tokenizer.decode(ids, streaming);
}

function sequenceContent(round) {
  const { trace, chosen } = round;
  const existingIds = trace.ids.slice(promptIds.length);
  const old = escape(decode(existingIds, true));
  const stopToken = chosen === EOS || chosen === END_OF_TEXT;
  const expanded = chosen === undefined || stopToken ? old : escape(decode([...existingIds, chosen], true));
  const addition = chosen === undefined ? '等待生成本轮 token' : stopToken ? '本轮生成结束标记' : `本轮追加 <mark>${showToken(chosen)}</mark>`;
  const stop = state.done ? (state.history.at(-1).chosen === EOS || state.history.at(-1).chosen === END_OF_TEXT) ? '已停止 · 生成了结束 token' : `已停止 · 达到 ${MAX_NEW} 个新 token` : '可继续生成';
  return chain(['追加 token', '经过 24 层解码', '预测下一个 token']) + `<div class="sequence-box"><small>第 ${state.round + 1} 轮输入</small><p>用户问题 <strong>${escape(QUESTION)}</strong></p><p>已有回答 ${old || '尚未生成'}</p></div><div class="sequence-box"><small>${addition} · ${stop}</small><p>${expanded || '等待生成'}</p></div>` + (state.history.length ? `<div class="history">${state.history.map((entry, i) => `<button type="button" class="tiny-button" data-round="${i}" aria-pressed="${state.round === i}">${i + 1} · ${showToken(entry.chosen)}</button>`).join('')}</div>` : '') + explain('点击已生成 token 可回放对应轮次。每轮沿用同一问题，并把已生成的回答接到上下文中继续计算。');
}

function renderStage() {
  try {
    document.querySelector('.stage-card').dataset.stage = state.stage;
    const round = selectedRound();
    const lesson = usesIntroLesson();
    const positions = visiblePositions(round.length);
    if (!positions.includes(state.row) && positions.length) selectPosition(positions.at(-1));
    byId('stage-input-context').innerHTML = inputContext(round);
    const inLayer = state.stage >= 2 && state.stage <= 8;
    const withHead = state.stage >= 3 && state.stage <= 5;
    const [title, name, description] = stages[state.stage];
    byId('stage-intro').innerHTML = `<div class="stage-overline"><span>${pad(state.stage + 1)} / ${name}</span>${lesson ? '' : `<span class="tag">第 ${state.round + 1} 轮</span>`}</div><h3 id="stage-title">${title}</h3><p>${description}</p>`;
    const lessonFinished = state.lessonStep === stepNames().length;
    byId('next-hint').textContent = stepNames()[state.lessonStep] ?? (state.stage === 11 ? '继续生成或回看轮次' : stages[Math.min(11, state.stage + 1)][0]);
    byId('next').textContent = !lessonFinished ? '下一步' : state.stage === 11 ? '开始下一轮' : state.stage === 8 && state.layer < LAYERS - 1 ? `进入第 ${state.layer + 2} 层` : `进入${stages[state.stage + 1][0]}`;
    const selector = (name, id, options, value, keys = options.map((_, i) => i)) => `<div class="tool-part"><label for="${id}">${name}</label><select id="${id}" class="tiny-button">${options.map((option, i) => `<option value="${keys[i]}"${keys[i] === value ? ' selected' : ''}>${option}</option>`).join('')}</select></div>`;
    byId('stage-tools').innerHTML = round.logits && inLayer ? `<div class="stage-tools">${selector('解码层', 'layer', Array.from({ length: LAYERS }, (_, i) => `第 ${i + 1} 层`), state.layer)}${withHead ? selector('注意力头', 'head', Array.from({ length: HEADS }, (_, i) => `头 ${i + 1}`), state.head) : ''}${lesson ? '' : selector('正文与回答', 'position', positions.map(positionLabel), state.row, positions)}</div>` : '';
    if (lesson) {
      byId('stage-content').innerHTML = renderLesson({ stage: state.stage, step: state.lessonStep, question: QUESTION, lesson: questionLesson, selected: state.lessonToken, rows: state.activations, norms, loading: busy, escape });
      return;
    }
    if (!round.logits) {
      byId('stage-content').innerHTML = `<div class="load-placeholder"><p>${busy ? '正在准备模型和中间值…' : '加载 Qwen2.5 后即可查看本阶段的真实计算。'}</p><button type="button" class="button primary" data-load ${busy ? 'disabled' : ''}>加载 Qwen2.5 ↓</button></div>`;
      return;
    }
    const trace = composeTrace(round);
    const layer = trace.layers[state.layer];
    const panels = [
      null, null, () => normContent(trace, layer.input, layer.rms1, norms.blocks[state.layer].rms1, 'RMSNorm 1'),
      () => qkv(trace, layer), () => attention(trace, layer), () => weighted(trace, layer), () => combine(trace, layer),
      () => normContent(trace, layer.residual, layer.rms2, norms.blocks[state.layer].rms2, 'RMSNorm 2'), () => mlp(trace, layer),
      () => logitContent(trace), () => sampleContent({ ...round, trace }), () => sequenceContent({ ...round, trace }),
    ];
    byId('stage-content').innerHTML = renderComputation({
      stage: state.stage, step: state.lessonStep, trace, layer: state.activations[state.row].layers[state.layer],
      layerIndex: state.layer, row: state.row, head: state.head, rows: state.activations, norms,
      round, roundIndex: state.round, promptLength: promptIds.length, decode, escape,
      tokenById: showToken, tokenName: position => positionLabel(position),
    }) + '<details class="lesson-details calculation-details"><summary>展开完整矩阵与数值</summary>' + panels[state.stage]() + '</details>' + templateDetails(round);
  } finally {
    renderExplorationQuiz(state.stage);
  }
}

function render() {
  renderNav();
  renderConsole();
  renderStage();
  renderOverview();
}

const updateDiagram = createFlow({
  layers: LAYERS,
  heads: HEADS,
  pickRow(row) {
    selectPosition(row);
    renderStage();
    renderOverview();
  },
  selectLayer(layer) {
    setLayer(layer);
    renderStage();
    renderOverview();
  },
  selectHead(head) {
    state.head = head;
    renderStage();
    renderOverview();
  },
  openStage(stage) {
    go(stage);
    byId('stage-title').setAttribute('tabindex', '-1');
    byId('stage-title').focus({ preventScroll: true });
  },
});

function renderOverview() {
  const round = selectedRound();
  const length = round.length;
  const tokens = visiblePositions(length).map(position => {
    const id = state.ids[position];
    return { id, position, name: showToken(id) || '空格' };
  });
  let weights;
  let candidates = [];
  if (round.logits) {
    const head = Math.min(state.head, HEADS - 1);
    weights = state.activations.slice(0, length).map(row => {
      const w = row.layers[state.layer].weights[head];
      return Array.from({ length }, (_, k) => (k < w.length ? w[k] : undefined));
    });
    const ranked = distribution(round.logits, round.config);
    const chosen = round.chosen ?? choose(ranked, randomAt(round.config.seed, state.round));
    const top = ranked.slice(0, 6);
    if (!top.some(row => row.id === chosen)) top.push(ranked.find(row => row.id === chosen));
    candidates = top.map(row => ({ name: showToken(row.id) || '空格', prob: row.prob, picked: row.id === chosen, kept: row.keep }));
  }
  updateDiagram({ tokens, length, selected: state.row, layer: state.layer, head: Math.min(state.head, HEADS - 1), round: state.round + 1, weights, candidates });
}

function go(stage, scroll = false) {
  if (stage !== state.stage) state.lessonStep = 0;
  state.stage = stage;
  document.dispatchEvent(new Event('lab:show-lesson'));
  if (usesIntroLesson() && questionLesson && !visiblePositions().includes(state.row)) state.row = questionLesson.tokens[state.lessonToken].position;
  render();
  byId('stage-content').scrollTop = 0;
  document.querySelector('.workspace-scroll').scrollTop = 0;
}

function setLayer(layer) {
  state.lessonStep = 0;
  state.layer = layer;
  if (usesIntroLesson() && questionLesson && !visiblePositions().includes(state.row)) state.row = questionLesson.tokens[state.lessonToken].position;
}

async function showLessonStep(step) {
  if (busy || step < 0 || step > stepNames().length || step > state.lessonStep + 1) return;
  if (state.stage === 11 && step >= 2 && selectedRound().chosen === undefined) {
    if (!state.logits) return;
    busy = true;
    renderNav();
    renderConsole();
    try { await emitToken(); }
    catch (error) {
      modelError(error);
      if (!finishModelOperation()) render();
      return;
    }
    if (finishModelOperation()) return;
    renderConsole();
    renderOverview();
  }
  state.lessonStep = step;
  renderNav();
  renderStage();
  document.querySelector('.workspace-scroll').scrollTop = 0;
}

function navigate(direction) {
  if (busy) return;
  const step = state.lessonStep + direction;
  if (step >= 0 && step <= stepNames().length) {
    showLessonStep(step);
    return;
  }
  if (direction === 1 && state.stage === 11) {
    const round = selectedRound();
    if (round.chosen === undefined || round.chosen === EOS || round.chosen === END_OF_TEXT || state.round + 1 >= MAX_NEW) return;
    state.round++;
    state.layer = 0;
    selectPosition(round.length);
    go(3);
    return;
  }
  if (direction === 1 && state.stage === 8 && state.layer < LAYERS - 1) {
    state.layer++;
    go(2);
  } else if (direction === -1 && state.stage === 2 && state.layer > 0) {
    state.layer--;
    go(8);
  } else {
    if (direction === 1 && state.stage === 1) state.layer = 0;
    if (direction === -1 && state.stage === 9) state.layer = LAYERS - 1;
    const target = state.stage + direction;
    if (target < 0 || target >= stages.length) return;
    go(target);
  }
}

function selectRound(index) {
  state.round = index;
  state.lessonStep = 0;
  render();
  document.querySelector('.workspace-scroll').scrollTop = 0;
}

async function emitToken() {
  if (state.done) return;
  const config = { ...state.config };
  const random = randomAt(config.seed, state.history.length);
  const rows = distribution(state.logits, config);
  const chosen = choose(rows, random);
  const done = chosen === EOS || chosen === END_OF_TEXT || state.history.length + 1 >= MAX_NEW;
  const result = done ? null : await askWorker('append', [chosen]);
  state.history.push({ length: state.ids.length, logits: state.logits, config, chosen, random });
  state.round = state.history.length - 1;
  state.done = done;
  if (result) {
    state.ids.push(chosen);
    state.activations.push(...result.rows);
    state.logits = result.logits;
  }
}

function applySetting(key, value) {
  state.config[key] = value;
  if (state.stage >= 10) state.lessonStep = 0;
  if (!state.done && state.round !== state.history.length) {
    state.round = state.history.length;
  }
  render();
}

function restoreFocus(button) {
  const key = Object.keys(button.dataset)[0];
  [...document.querySelectorAll('button')].find(item => item.dataset[key] === button.dataset[key])?.focus({ preventScroll: true });
}

document.addEventListener('click', event => {
  const button = event.target.closest('button');
  if (!button) return;
  const data = button.dataset;
  if (data.finalLayer !== undefined) { setLayer(LAYERS - 1); go(8); }
  if (data.stage !== undefined) {
    if (+data.stage === 2 && state.stage !== 2) state.layer = 0;
    go(+data.stage, true);
  }
  if (data.lessonStep !== undefined) { showLessonStep(+data.lessonStep); restoreFocus(button); }
  if (data.lessonToken !== undefined) {
    state.lessonToken = +data.lessonToken;
    state.row = questionLesson.tokens[state.lessonToken].position;
    renderStage();
    renderOverview();
    restoreFocus(button);
  }
  if (data.inputPosition !== undefined) {
    selectPosition(+data.inputPosition);
    renderStage();
    renderOverview();
    restoreFocus(button);
  }
  if (data.round !== undefined) { selectRound(+data.round); restoreFocus(button); }
  if (data.view !== undefined) { state.tabs[state.stage] = +data.view; renderStage(); restoreFocus(button); }
  if (data.load !== undefined) loadModel();
  if (data.listPrev || data.listNext) {
    const key = data.listPrev || data.listNext;
    state.pages[key] = (state.pages[key] ?? 0) + (data.listNext ? 1 : -1);
    renderStage();
    restoreFocus(button);
  }
  if (data.cell !== undefined) {
    const card = button.closest('.matrix-card');
    const detail = card.querySelector('.cell-detail');
    if (detail) detail.textContent = data.cell;
    if (data.row !== undefined) {
      selectPosition(+data.row);
      if (!usesIntroLesson()) {
        renderStage();
        renderOverview();
        return;
      }
      byId('stage-input-context').innerHTML = inputContext(selectedRound());
      const position = byId('position');
      if (position) position.value = state.row;
      card.querySelector('.active-row')?.classList.remove('active-row');
      button.closest('tr').classList.add('active-row');
      renderOverview();
    }
  }
});

byId('stage-tools').addEventListener('change', ({ target }) => {
  const key = { position: 'row', layer: 'layer', head: 'head' }[target.id];
  if (!key) return;
  if (key === 'layer') setLayer(Number(target.value));
  else if (key === 'row') selectPosition(Number(target.value));
  else state[key] = Number(target.value);
  renderStage();
  renderOverview();
  byId(target.id).focus({ preventScroll: true });
});
byId('stage-content').addEventListener('change', ({ target }) => {
  const field = ['matrixPage', 'listPage'].find(key => target.dataset[key]);
  if (!field) return;
  const key = target.dataset[field];
  state.pages[key] = Math.max(0, Math.trunc(Number(target.value)) - (field === 'listPage' ? 1 : 0));
  renderStage();
  [...byId('stage-content').querySelectorAll('input,select')].find(input => input.dataset[field] === key)?.focus({ preventScroll: true });
});

let tokenizerPromise;
let modelPersisted = false;
function ensureTokenizer() {
  if (tokenizer) return Promise.resolve();
  if (!tokenizerPromise) tokenizerPromise = (async () => {
    const loaded = new Qwen2Tokenizer(await modelJSON(new URL('./qwen2.5/tokenizer.json', import.meta.url)));
    questionLesson = prepareQuestion(QUESTION, loaded, SYSTEM_PROMPT);
    tokenizer = loaded;
    promptIds = questionLesson.promptIds;
    state.ids = promptIds.slice();
    state.row = questionLesson.tokens[state.lessonToken].position;
    byId('prompt-count').textContent = `正文 ${questionLesson.tokens.length} 个 token`;
    render();
  })().catch(error => {
    tokenizerPromise = undefined;
    throw error;
  });
  return tokenizerPromise;
}

function status(message, fraction = null) {
  byId('model-message').textContent = message;
  const progress = byId('model-progress');
  progress.hidden = fraction === null;
  if (fraction !== null) progress.value = fraction;
}

function showProgress(progress) {
  if (progress.phase === 'ready') {
    modelPersisted = progress.persisted;
  } else if (progress.phase === 'retry') {
    status(`下载暂时中断，正在重试 ${progress.file}（第 ${progress.attempt} / ${progress.attempts} 次）：${progress.reason}`,
      progress.total ? progress.loaded / progress.total : 0);
  } else if (progress.phase === 'download' || progress.phase === 'restore') {
    const megabytes = amount => (amount / 1e6).toFixed(1);
    const action = progress.phase === 'restore' ? '正在读取浏览器缓存' : localPreview ? '正在读取本地权重' : '正在下载并保存权重';
    status(`${action} · ${megabytes(progress.loaded)} / ${megabytes(progress.total)} MB`, progress.loaded / progress.total);
  } else {
    status(`正在处理输入 · ${progress.done} / ${progress.total} 个 token`, progress.done / progress.total);
  }
}

function startWorker() {
  worker = new Worker(new URL('./qwen2-worker.js', import.meta.url), { type: 'module' });
  worker.addEventListener('message', ({ data }) => {
    if (data.progress) showProgress(data.progress);
    if (!workerPending || data.request !== workerPending.request) return;
    const { resolve, reject } = workerPending;
    workerPending = undefined;
    if (data.error) reject(new Error(data.error));
    else resolve(data);
  });
  worker.addEventListener('error', error => {
    workerPending?.reject(new Error(error.message || '浏览器无法启动推理进程'));
    workerPending = undefined;
  });
}

function askWorker(action, ids) {
  const request = ++workerRequest;
  return new Promise((resolve, reject) => {
    workerPending = { request, resolve, reject };
    worker.postMessage({ request, action, ids });
  });
}

function modelError(error) {
  worker?.terminate();
  worker = undefined;
  norms = undefined;
  const { stage, config, lessonStep, lessonToken } = state;
  state = { ...startState(), stage, config, lessonStep, lessonToken, row: questionLesson?.tokens[lessonToken].position ?? 0 };
  byId('load-model').hidden = false;
  status(`${error.message}。可重新加载 Qwen2.5。`);
}

async function prefill() {
  const result = await askWorker('prefill', promptIds);
  state.activations = result.rows;
  state.logits = result.logits;
  status(localPreview ? '本地模型已就绪，可以生成回答。' : modelPersisted ? '模型已就绪并保存到本机，后续打开将自动恢复。' : '模型已就绪。浏览器未能保存完整缓存，下次打开可再次加载。');
}

async function loadModel() {
  if (busy || norms) return;
  busy = true;
  byId('load-model').disabled = true;
  status('正在读取 Qwen2.5 模型配置…', 0);
  render();
  try {
    await ensureTokenizer();
    startWorker();
    norms = (await askWorker('load')).norms;
    await prefill();
    byId('load-model').hidden = true;
  } catch (error) {
    modelError(error);
  } finally {
    byId('load-model').disabled = false;
    if (!finishModelOperation()) render();
  }
}

function showResetStatus(message, temporary = false) {
  const feedback = byId('reset-status');
  clearTimeout(resetStatusTimer);
  feedback.textContent = message;
  if (temporary) resetStatusTimer = setTimeout(() => { feedback.textContent = ''; }, 3500);
}

function requestWorkbenchReset() {
  if (workbenchReset !== 'idle') return;
  if (busy) {
    workbenchReset = 'pending';
    showResetStatus('当前计算完成后重置…');
    return;
  }
  resetModel({ workbench: true });
}

function finishModelOperation() {
  busy = false;
  if (workbenchReset !== 'pending') return false;
  resetModel({ workbench: true });
  return true;
}

async function resetModel({ workbench = false } = {}) {
  if (busy) return;
  const config = state.config;
  state = startState();
  if (workbench) {
    workbenchReset = 'running';
    document.dispatchEvent(new Event('lab:show-lesson'));
  } else {
    state.config = config;
    document.querySelector('.workspace-scroll').scrollTop = 0;
  }
  try {
    if (norms) {
      busy = true;
      status('正在恢复初始输入…', 0);
      if (workbench) showResetStatus('正在重置…');
      render();
      await prefill();
    }
    if (workbench) showResetStatus('已重置', true);
  } catch (error) {
    modelError(error);
    if (workbench) showResetStatus('已重置，可重新加载模型', true);
  } finally {
    if (workbench) workbenchReset = 'idle';
    if (!finishModelOperation()) render();
  }
}

async function generate(all) {
  if (busy || state.done || !state.logits) return;
  busy = true;
  renderConsole();
  status('Qwen2.5 正在生成回答…');
  try {
    do {
      await emitToken();
      renderConsole();
    } while (all && !state.done && workbenchReset !== 'pending');
    if (workbenchReset === 'pending') return;
    state.stage = all ? 11 : 10;
    state.lessonStep = 0;
    status(state.done ? '回答已结束，可逐轮回放。' : '权重已加载，下一轮可以继续生成。');
  } catch (error) {
    modelError(error);
  } finally {
    if (!finishModelOperation()) render();
  }
}

byId('previous').addEventListener('click', () => navigate(-1));
byId('next').addEventListener('click', () => navigate(1));
byId('reset').addEventListener('click', requestWorkbenchReset);
byId('load-model').addEventListener('click', loadModel);
byId('generate').addEventListener('click', () => generate(false));
byId('run').addEventListener('click', () => generate(true));
byId('restart-console').addEventListener('click', () => resetModel());
byId('round').addEventListener('change', event => selectRound(+event.target.value));
byId('method').addEventListener('change', event => applySetting('method', event.target.value));
byId('temperature').addEventListener('input', event => applySetting('temperature', +event.target.value));
byId('threshold').addEventListener('input', event => applySetting(state.config.method === 'top-k' ? 'k' : 'p', +event.target.value));
byId('seed').addEventListener('change', event => {
  const seed = Math.max(0, Math.min(4294967295, Math.trunc(+event.target.value || 0)));
  event.target.value = seed;
  applySetting('seed', seed);
});
byId('sample-link').addEventListener('click', event => { event.preventDefault(); go(10, true); });

render();
ensureTokenizer().catch(error => status(`${error.message}。可点击「加载 Qwen2.5」重试。`));
