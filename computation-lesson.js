import { WIDTH, HEADS, KV_HEADS, HEAD_WIDTH, LAYERS, MAX_NEW, TOKEN_VOCAB, distribution, randomAt, choose } from './engine.js';
import { EOS, END_OF_TEXT } from './qwen2-tokenizer.js';
import { renderVectorComparison } from './study-ui.js';

export const COMPUTATION_STEPS = {
  2: ['计算均方根', '统一缩放', '乘学习权重'],
  3: ['分别投影', '拆分注意力头', '旋转 Q 和 K', '交给注意力打分'],
  4: ['取出 Q 和 K', '逐位置点积', '除以 √64', '遮住未来位置'],
  5: ['指数变换', '除以指数总和', '权重乘 V', '汇总头输出'],
  6: ['拼接 14 个头', '输出投影', '加回注意力前输入'],
  7: ['计算新的均方根', '统一缩放', '乘第二套学习权重'],
  8: ['gate / up 双路升维', 'SiLU 激活 gate', '逐项门控', 'down 降维', '残差相加与层间传递'],
  9: ['最终 RMSNorm', '取最后一个位置', '与候选词向量点积', '得到全词表 logits'],
  10: ['温度调整', '全词表 Softmax', '筛选并重新归一化', '选出下一个 token'],
  11: ['接收选中 token', '拼接与解码', '检查停止条件', '准备下一轮上下文'],
};

const n = x => Number.isFinite(x) ? (Math.abs(x) < 0.0000005 ? 0 : x).toFixed(6) : '−∞';
const percent = x => `${(x * 100).toFixed(3)}%`;
const arr = x => Array.from(x);
const arrow = '<span class="calc-arrow" aria-hidden="true">→</span>';
const note = (seen, why, formula = '') => `<p><strong>眼前的变化</strong><br>${seen}</p><p><strong>为什么这样算</strong><br>${why}</p>${formula ? `<p class="formula">${formula}</p>` : ''}`;
const box = (title, body, kind = '') => `<div class="calc-box ${kind}"><small>${title}</small><div>${body}</div></div>`;
const line = (...items) => `<div class="calc-line">${items.join(arrow)}</div>`;
const hint = text => `<p class="scene-hint">${text}</p>`;
const result = text => `<div class="calc-handoff reveal"><strong>本页输出 →</strong> ${text}</div>`;
function vec(title, values, offset = 0, actual = values.length) {
  return box(`${title} · ${actual} 维`, `<div class="calc-components">${arr(values).slice(0, 4).map((v, i) => `<span><small>分量 ${offset + i}</small><b>${n(v)}</b></span>`).join('')}<i>…</i></div>`);
}
function pairs(title, columns, rows) {
  return `<div class="calc-table"><small>${title}</small><table class="lesson-values"><thead><tr>${columns.map(c => `<th>${c}</th>`).join('')}</tr></thead><tbody>${rows.map((cells, i) => `<tr class="reveal" style="--delay:${i * 100}ms">${cells.map(c => `<td>${c}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
}
const four = fn => Array.from({ length: 4 }, (_, d) => fn(d));
const headPart = (v, h) => v.subarray(h * HEAD_WIDTH, (h + 1) * HEAD_WIDTH);

function normScene(o, second = false) {
  const { layer: a, step: s, norms, layerIndex } = o;
  const input = second ? a.residual : a.input;
  const norm = second ? a.rms2 : a.rms1;
  const weight = norms.blocks[layerIndex][second ? 'rms2' : 'rms1'];
  const content = [vec(second ? '第 7 页残差结果 R' : '本层输入 X', input)];
  const notes = [
    note('先接住这个位置的 896 维向量。', 'RMSNorm 按每个位置分别计算。这里不会减均值，也没有平移参数。'),
    note(`将每个分量平方后求平均，得到 ${n(norm.meanSquare)}；均方根为 ${n(norm.rms)}。`, '平方让正负分量都贡献大小；均方根概括整条向量的典型尺度。', 'm = Σ x[d]² / 896；RMS = √m'),
    note(`每个分量都除以 ${n(norm.divisor)}。`, '同一向量共用一个除数，因此分量间的比例不变。ε = 0.000001 避免除零。', 'z[d] = x[d] / √(m + ε)'),
    note(`将缩放结果逐项乘以本层${second ? '第二' : '第一'}套学习权重 γ。`, second ? '这套参数独立于注意力前的 RMSNorm；输入已包含注意力带来的更新。' : '模型学到各分量应保留的尺度，结果送入 Q/K/V 投影。', 'y[d] = z[d] × γ[d]'),
  ];
  if (s === 1) content.push(pairs('放大前 4 项；均方使用全部 896 项', ['d', 'x[d]', 'x[d]²'], four(d => [d, n(input[d]), n(input[d] ** 2)])), line(box('全部平方取平均', n(norm.meanSquare)), box('开平方', n(norm.rms))));
  if (s >= 2) content.push(renderVectorComparison([
    { label: '输入 x', values: input }, { label: '统一缩放 z', values: norm.normalized },
    ...(s >= 3 ? [{ label: '乘 γ 后的输出 y', values: norm.out }] : []),
  ], { title: '归一化前后：对齐同一分量' }), pairs('同一个除数作用于每项', ['x[d]', '÷ √(m+ε)', 'z[d]'], four(d => [n(input[d]), n(norm.divisor), n(norm.normalized[d])])));
  if (s >= 3) content.push(pairs('逐项相乘', ['z[d]', 'γ[d]', 'y[d]'], four(d => [n(norm.normalized[d]), n(weight[d]), n(norm.out[d])])), result(`${WIDTH} 维归一化向量，交给${second ? '第 9 页 SwiGLU' : '第 4 页 Q / K / V 投影'}。`));
  return [content.join(''), notes[s]];
}

function projection(o) {
  const { layer: a, step: s, head: h, row: i } = o;
  const kv = Math.floor(h / (HEADS / KV_HEADS));
  const content = [vec('上页 RMSNorm 1 输出', a.rms1.out)];
  const notes = [
    note('当前 token 的归一化向量先停在左侧。', '投影是用训练得到的权重，把同一输入变换成三种供注意力使用的表示。'),
    note('同一条 896 维输入分成三条计算路径，产生 Q、K、V。', '每个输出分量都对完整输入做加权求和，再加偏置。Q 表示本位置如何查询，K 供查询打分，V 提供稍后汇总的内容。', 'Q₀ = Wq·x + bq；K₀ = Wk·x + bk；V = Wv·x + bv'),
    note(`Q 拆成 14 × 64；K、V 各拆成 2 × 64。查询头 ${h + 1} 使用 KV 头 ${kv + 1}。`, '拆头只重排分组，不重新计算数值。每 7 个查询头共享一组 K、V，这就是分组查询注意力 GQA。'),
    note(`位置 ${i} 的 Q、K 分量对发生旋转，V 保持原值。下方放大当前头的第 0、32 分量。`, 'RoPE 将位置编码进 Q、K 的方向，使之后的点积受相对位置影响。每对分量使用自己的旋转角度；第 0 对的角度等于位置编号。', 'Q[0] = Q₀[0]cosθ − Q₀[32]sinθ；Q[32] = Q₀[0]sinθ + Q₀[32]cosθ'),
    note('带位置信息的 Q、K 和未旋转的 V 已准备好。', '下一页用当前头的 Q 与各位置共享 KV 头的 K 打分；V 等权重产生后再参与汇总。'),
  ];
  if (s >= 1) content.push(`<div class="calc-branches reveal">${vec('Q₀ 投影', a.qRaw)}${vec('K₀ 投影', a.kRaw)}${vec('V 投影', a.v)}</div>`);
  if (s >= 2) content.push(`<div class="calc-heads">${Array.from({ length: HEADS }, (_, j) => `<span class="${h === j ? 'active' : ''}" style="--delay:${j * 35}ms">Q${j + 1}<small>64 维 · KV${Math.floor(j / 7) + 1}</small></span>`).join('')}</div>`, hint('当前高亮头随页面上方选择器联动；K/V 共 2 组，各 64 维。'));
  if (s >= 3) content.push(pairs('RoPE：投影值 → 旋转后的实际值', ['分量', 'Q₀', 'Q', 'K₀ → K'], [0, 32].map(d => [d, n(a.qRaw[h * 64 + d]), n(a.q[h * 64 + d]), `${n(a.kRaw[kv * 64 + d])} → ${n(a.k[kv * 64 + d])}`])));
  if (s === 4) content.push(result(`查询头 ${h + 1} 的 Q（64 维）和 KV 头 ${kv + 1} 的 K、V（各 64 维）；下一页保留此位置与此头。`));
  return [content.join(''), notes[s]];
}

function attentionData(o) {
  const { layer: a, trace, row: i, head: h } = o;
  const kv = Math.floor(h / 7), offset = kv * 64;
  const q = headPart(a.q, h);
  const scores = trace.layers[o.layerIndex].k.map(k => arr(q).reduce((sum, v, d) => sum + v * k[offset + d], 0));
  const allowed = scores.slice(0, i + 1).map(v => Math.fround(v / 8));
  const max = Math.max(...allowed);
  const exp = scores.map((v, j) => j > i ? 0 : Math.exp(allowed[j] - max));
  const sum = exp.reduce((total, v) => total + v, 0);
  const weights = a.weights[h];
  // Keep every position in the computation. Only the diagram is abbreviated.
  const positions = [...new Set([0, Math.max(0, i - 1), i, Math.min(trace.ids.length - 1, i + 1)])].sort((a, b) => a - b);
  return { kv, offset, q, scores, max, exp, sum, weights, positions };
}

function scoresScene(o) {
  const { layer: a, trace, step: s, row: i, tokenName } = o;
  const d = attentionData(o);
  const content = [vec(`第 4 页 Q · 查询头 ${o.head + 1}`, d.q), hint(`固定查询位置 ${i}；下方键来自 KV 头 ${d.kv + 1}。省略位置仍参与完整计算。`)];
  const notes = [
    note('接住上页旋转后的 Q；其余位置各自提供 K。', '点积把两条 64 维向量逐项相乘再相加，得到一个匹配分数。'),
    note(`取出当前查询头的 Q，以及 KV 头 ${d.kv + 1} 在不同位置的 K。`, 'Q 固定在当前查询位置；每一次配对只改变 K 的位置。两条向量都是 64 维。'),
    note('Q 沿连线与各位置的 K 配对，下方放大当前位置这一对的前 4 项乘法。', '最终分数使用全部 64 项。未来位置显示的是遮罩前的对照值；运行时的 KV 缓存只读取已经出现的位置。', 'score[j] = Σ Q[d] × K[j,d]'),
    note('每个点积分数都除以 8。', '64 项相加可能使分数跨度偏大；除以 √64 后，再交给 Softmax 会更稳定。', 'scaled[j] = score[j] / √64 = score[j] / 8'),
    note('当前位置右侧的分数被替换成 −∞。', '预测下一个 token 时不能提前读取未来。当前位置可以使用自己，以及完整模板中位于它之前的所有位置。', 'masked[j] = j > i ? −∞ : scaled[j]'),
  ];
  if (s >= 1) content.push(`<div class="calc-score-lanes">${d.positions.map(j => `<div class="calc-score-lane ${s >= 4 && j > i ? 'future' : ''}">${box(`Q · 位置 ${i}`, '64 维')}${arrow}${box(`K · ${tokenName(j)} · 位置 ${j}`, '64 维')}${s >= 2 ? arrow + box(s >= 3 ? '缩放分数' : '点积', s >= 4 && j > i ? '−∞ · 遮住' : n(d.scores[j] / (s >= 3 ? 8 : 1))) : ''}</div>`).join('')}</div>`);
  if (s === 2) content.push(pairs('放大当前位置：前 4 项相乘，最终求和包含 64 项', ['Q[d]', 'K[i,d]', '乘积'], four(k => [n(d.q[k]), n(a.k[d.offset + k]), n(d.q[k] * a.k[d.offset + k])])));
  if (s === 3) content.push(line(box('当前位置原点积', n(d.scores[i])), box('÷ 8', n(d.scores[i] / 8))));
  if (s === 4) content.push(hint(i === trace.ids.length - 1 ? '当前选中的是序列末尾，没有已显示的未来位置。可切换到问题的中间 token 观察遮罩。' : `位置 ${i + 1} 至 ${trace.ids.length - 1} 全部遮住。`), result(`位置 ${i}、头 ${o.head + 1} 的一整行遮罩后分数 → 第 6 页 Softmax。`));
  return [content.join(''), notes[s]];
}

function aggregate(o) {
  const { layer: a, step: s, row: i, tokenName } = o;
  const d = attentionData(o);
  const content = [pairs('接住第 5 页同一行分数（局部）', ['键位置', '遮罩后分数', ...(s >= 1 ? ['exp(s − max)'] : []), ...(s >= 2 ? ['权重 A'] : [])], d.positions.map(j => [j, j > i ? '−∞' : n(d.scores[j] / 8), ...(s >= 1 ? [n(d.exp[j])] : []), ...(s >= 2 ? [percent(d.weights[j] ?? 0)] : [])]))];
  const notes = [
    note('这一行仍来自上一页的同一位置和查询头。', 'Softmax 将任意实数分数变成非负权重，让它们可以按比例汇总信息。'),
    note(`每个分数减去本行最大值 ${n(d.max)}，然后取指数；遮罩位置变成 0。`, '减去最大值不改变最终比例，却能避免指数溢出。exp(−∞) = 0，因此未来位置不会提供内容。', 'e[j] = exp(s[j] − max(s))'),
    note(`每个指数除以完整行的指数总和 ${n(d.sum)}，可见权重总和约为 1。`, '分母覆盖全部可用模板位置，图中省略的位置也占有权重；这些是模型实际使用的注意力权重。', 'A[j] = e[j] / Σ e[k]'),
    note('每个位置的 V 乘以对应权重，放大输出分量 0 的几个来源。', 'K 负责匹配，V 承载被汇总的内容。权重越大，该位置的 V 对结果的贡献越大。', '贡献[j,d] = A[j] × V[j,d]'),
    note('将所有可用位置的贡献相加，得到当前头的 64 维输出。', '14 个查询头分别做同样的操作。下一页将同一位置的这些头输出拼起来。', 'H[d] = Σ A[j] × V[j,d]'),
  ];
  if (s >= 2) content.push(`<div class="calc-weight-strip">${d.positions.map(j => `<div class="${j > i ? 'future' : ''}"><small>${tokenName(j)} · ${j}</small><i style="--weight:${Math.max(0, (d.weights[j] ?? 0) * 100)}%"></i><b>${percent(d.weights[j] ?? 0)}</b></div>`).join('')}</div>`, hint(`完整有效行含 ${i + 1} 个位置，权重总和 ${n(arr(d.weights).reduce((a, b) => a + b, 0))}。`));
  if (s >= 3) content.push(pairs('分量 0：加权贡献示例', ['键位置', 'A[j]', 'V[j,0]', '贡献'], d.positions.filter(j => j <= i).map(j => {
    const v = o.trace.layers[o.layerIndex].v[j][d.offset];
    return [j, n(d.weights[j]), n(v), n(d.weights[j] * v)];
  })));
  if (s === 4) content.push(line(box(`全部 ${i + 1} 个位置的贡献`, '逐分量求和'), vec(`头 ${o.head + 1} 输出`, headPart(a.mixed, o.head))), result('当前头 64 维输出；14 个头共 896 个分量 → 第 7 页。'));
  return [content.join(''), notes[s]];
}

function combine(o) {
  const { layer: a, step: s } = o;
  const content = [`<div class="calc-heads">${Array.from({ length: HEADS }, (_, j) => `<span class="${j === o.head ? 'active' : ''}">头 ${j + 1}<small>${n(a.mixed[j * 64])} …<br>64 维</small></span>`).join('')}</div>`];
  const notes = [
    note('同一 token 的 14 条头输出已经到齐。', '每个头提供 64 个分量。此处的残差旁路一直保留本层进入注意力前的原始输入 X。'),
    note('头 1 至头 14 按顺序接成一条 896 维向量。', '拼接保留每个头的全部分量；这里还没有相加或平均。', 'H = concat(H₁,…,H₁₄)'),
    note('拼接向量经过学习得到的输出投影，得到 896 维更新 O。', '输出投影混合各头的信息，将其转回残差流使用的表示。', 'O = Wo·H'),
    note('旁路线绕过归一化和整个注意力计算，将本层原始输入 X 加回来。', '逐项相加使本层在原表示上增加更新。加回来的是 RMSNorm 1 之前的 X。', 'R[d] = X[d] + O[d]'),
  ];
  if (s >= 1) content.push(line(box('14 × 64 维', '按头顺序拼接'), vec('拼接 H', a.mixed)));
  if (s >= 2) content.push(line(box('Wo · 896 → 896', '学习到的输出投影'), vec('注意力更新 O', a.projected)));
  if (s >= 3) content.push(renderVectorComparison([
    { label: '原输入 X', values: a.input }, { label: '注意力更新 O', values: a.projected }, { label: '相加结果 R', values: a.residual },
  ], { title: '残差：原表示加上更新量' }), `<div class="calc-residual reveal"><div class="calc-bypass">旁路 X · 本层注意力前原始输入 ──→ ⊕</div>${pairs('同一分量对齐后相加', ['X[d]', '+ O[d]', '= R[d]'], four(d => [n(a.input[d]), n(a.projected[d]), n(a.residual[d])]))}</div>`, result('896 维残差结果 R → 第 8 页第二次 RMSNorm。'));
  return [content.join(''), notes[s]];
}

function feedForward(o) {
  const { layer: a, step: s, layerIndex } = o;
  const content = [vec('第 8 页 RMSNorm 2 输出', a.rms2.out)];
  const notes = [
    note('接住当前 token 第二次归一化后的向量。', 'SwiGLU 是带门控的前馈网络：一条路径提供内容，另一条路径调节各分量的通过量。各位置分别使用同一套权重计算。'),
    note('896 维输入同时进入 gate 和 up 两个投影，各扩展为 4864 维。', '两个投影有独立的学习权重，输出分量一一配对。', 'g = Wgate·y；u = Wup·y'),
    note('gate 的每个分量经过 SiLU；up 路径暂存。', 'SiLU 是平滑的非线性函数。负数也可能输出小负值，门控不是简单的开或关。', 'SiLU(g) = g / (1 + exp(−g))'),
    note('激活后的 gate 与 up 对应分量相乘，得到 4864 维门控结果。', '这一步是逐项乘法，不是向量点积；两个路径共同决定哪些特征被增强或削弱。', 'h[d] = SiLU(g[d]) × u[d]'),
    note('down 投影将 4864 维门控结果变回 896 维更新。', '维度恢复后，才能与这一层前馈前保留的残差向量 R 相加。', 'D = Wdown·h'),
    note(`加回第 7 页的 R，得到第 ${layerIndex + 1} 层输出。`, layerIndex < LAYERS - 1 ? `它将成为第 ${layerIndex + 2} 层的输入，继续重复注意力、前馈和两次残差。各层权重不同。` : '这是第 24 层输出，下一页进入最终 RMSNorm 和词表打分。', 'Y[d] = R[d] + D[d]'),
  ];
  if (s >= 1) content.push(`<div class="calc-branches reveal">${vec('gate 路径 g', a.gate)}${vec('up 路径 u', a.up)}</div>`);
  if (s >= 2) content.push(pairs('放大前 4 项门控过程', ['gate', 'SiLU(gate)', ...(s >= 3 ? ['up', '门控结果'] : [])], four(d => [n(a.gate[d]), n(a.gate[d] / (1 + Math.exp(-a.gate[d]))), ...(s >= 3 ? [n(a.up[d]), n(a.activated[d])] : [])])));
  if (s >= 4) content.push(line(box('down · 4864 → 896', '学习到的投影'), vec('前馈更新 D', a.compressed)));
  if (s === 5) content.push(`<div class="calc-residual"><div class="calc-bypass">旁路 R · 第 7 页结果 → ⊕</div>${pairs('残差相加', ['R[d]', '+ D[d]', '= Y[d]'], four(d => [n(a.residual[d]), n(a.compressed[d]), n(a.output[d])]))}</div>`, result(layerIndex < 23 ? `第 ${layerIndex + 1} 层的 Y → 第 ${layerIndex + 2} 层输入。可逐层继续，也可点击「查看第 24 层」跳转到最后一层。<button type="button" class="tiny-button" data-final-layer>查看第 24 层</button>` : '第 24 层输出 → 第 10 页最终归一化与打分。'));
  return [content.join(''), notes[s]];
}

function finalScores(o) {
  const { trace, step: s, rows, tokenName } = o;
  const last = trace.ids.length - 1, row = rows[last];
  const content = [vec(`第 24 层输出 · 最后位置 ${last}`, row.layers[23].output)];
  const notes = [
    note(`这里接住第 24 层的输出。预测下一 token 使用最后位置 ${last} 的表示。`, '该位置已通过 24 层因果注意力汇总它能访问的上下文。第一轮最后位置属于 assistant 模板，后续轮次则是刚生成的 token。'),
    note('每个位置用独立于各层的最终 RMSNorm 参数归一化，下方放大最后位置。', '仍然是求均方、统一缩放、乘学习权重；使用最终参数 γfinal。', 'h = γfinal ⊙ Y / √(mean(Y²) + ε)'),
    note(`从序列中取出最后位置 ${last}（${tokenName(last)}）的 h。`, '语言模型在此位置的输出用来预测它之后的一个 token；不会平均所有位置的向量。'),
    note('用 h 与候选 token 的词向量逐项相乘、求和，得到候选分数。', '输出投影与输入词嵌入共享权重。下表仅展示前 4 项贡献，右侧 logit 使用全部 896 项。', 'logit[t] = Σ h[d] × E[t,d]'),
    note('同样的点积扩展到词表所有行，得到一整条 logits。', 'logit 是尚未转成概率的分数，可以为负，也不要求总和为 1。当前模型有 151936 行输出，其中 151665 个 token 可解码；填充行在采样前排除。'),
  ];
  if (s >= 1) content.push(line(box('最终归一化', `均方 ${n(row.final.meanSquare)}<br>除数 ${n(row.final.divisor)}`), vec('最终 RMSNorm 输出 h', row.final.out)));
  if (s >= 2) content.push(box(`取序列末尾 · 位置 ${last}`, `${tokenName(last)} → h（896 维）`, 'active'));
  if (s >= 3) content.push(pairs('真实候选词向量的局部贡献', ['候选', 'h[0] × E[t,0]', '前 4 项贡献和', '完整 logit'], (row.logitExamples ?? []).slice(0, 3).map(({ id, embedding }) => [o.tokenById(id), `${n(row.final.out[0])} × ${n(embedding[0])}`, n(arr(embedding).reduce((sum, e, d) => sum + row.final.out[d] * e, 0)), n(trace.logits[id])])));
  if (s === 4) content.push(result('全词表 logits（151936 项）→ 第 11 页温度、概率与采样。'));
  return [content.join(''), notes[s]];
}

const rankCache = new WeakMap();
export function rankedFor(logits, config) {
  const key = JSON.stringify(config), cached = rankCache.get(logits);
  if (cached?.key === key) return cached.rows;
  const rows = distribution(logits, config).filter(row => row.id < TOKEN_VOCAB);
  rankCache.set(logits, { key, rows });
  return rows;
}

function sampling(o) {
  const { round, step: s, tokenById, roundIndex } = o;
  const ranked = rankedFor(o.trace.logits, round.config);
  const random = round.random ?? randomAt(round.config.seed, roundIndex);
  const picked = round.chosen ?? choose(ranked, random), chosen = ranked.find(r => r.id === picked);
  const kept = ranked.filter(r => r.keep), mass = kept.reduce((sum, r) => sum + r.prob, 0);
  const shown = ranked.slice(0, 5);
  if (!shown.includes(chosen)) shown.push(chosen);
  const strategy = { greedy: '贪心：保留最高分', 'top-k': `Top-k：保留前 ${round.config.k} 个`, 'top-p': `Top-p：累计概率达到 ${round.config.p} 的最小候选前缀` }[round.config.method];
  const content = [pairs('从上页 logits 开始；主图放大少量候选', ['候选', 'logit', ...(s >= 1 ? ['÷ T'] : []), ...(s >= 2 ? ['概率'] : []), ...(s >= 3 ? ['筛选后'] : [])], shown.map(r => [tokenById(r.id), n(r.logit), ...(s >= 1 ? [n(r.scaled)] : []), ...(s >= 2 ? [percent(r.prob)] : []), ...(s >= 3 ? [r.keep ? percent(r.filtered) : '排除'] : [])]))];
  const notes = [
    note('接住最后位置预测出的全词表 logits。', '右侧采样设置决定本轮的温度、筛选方式与随机种子。回放已生成轮次时，使用该轮保存的设置。'),
    note(`所有可解码 token 的 logit 都除以温度 T = ${round.config.temperature}。`, '较低温度通常使概率更集中，较高温度使其更分散。排序不变，概率差距会改变。', 'z[t] = logit[t] / T'),
    note('对整个有效词表做 Softmax；图中只是局部候选。', '减去最大值、取指数，再除以所有有效 token 的指数之和。不能只用画面上的几个候选作为分母。', 'p[t] = exp(z[t] − max(z)) / Σ exp(z[k] − max(z))'),
    note(`${strategy}。本轮保留 ${kept.length} 个候选，原始概率质量为 ${percent(mass)}。`, '筛选后，将保留项的概率除以保留概率总和。这样保留范围内的概率重新加到 1；被排除项变成 0。', 'p′[t] = 保留 ? p[t] / 保留质量 : 0'),
    note(`本轮${round.chosen === undefined ? '待写入' : '已选中'} token：${tokenById(picked)}。`, round.config.method === 'greedy' ? '贪心直接选择最高分，不进行随机抽取。' : `固定种子得到 u = ${n(random)}，它落在哪个累积概率区间，就选择那个 token。候选范围与最终选择用不同样式标出。`),
  ];
  if (s >= 2) content.push(`<div class="calc-prob-bars">${shown.map(r => `<div class="${s >= 3 && !r.keep ? 'excluded' : ''} ${s === 4 && r.id === picked ? 'picked' : ''}"><span>${tokenById(r.id)}${s === 4 && r.id === picked ? ' · 最终选中' : s >= 3 && r.keep ? ' · 保留' : ''}</span><i style="--weight:${Math.sqrt(s >= 3 ? r.filtered : r.prob) * 100}%"></i><b>${percent(s >= 3 ? r.filtered : r.prob)}</b></div>`).join('')}</div>`, hint('条长以概率平方根缩放以便观察；精确概率见数字。'));
  if (s === 4) {
    const high = ranked.slice(0, ranked.indexOf(chosen) + 1).reduce((sum, r) => sum + r.filtered, 0);
    content.push(box('最终选择', `${tokenById(picked)} · ID ${picked}${round.config.method === 'greedy' ? '' : `<br>u=${n(random)} ∈ [${n(high - chosen.filtered)}, ${n(high)})`}`, 'picked'), result(`一个 Token ID ${picked} → 第 12 页拼接与循环。${round.chosen === undefined ? '下一页在「拼接与解码」时将它写入序列。' : '回放此轮已保存的选择。'}`));
  }
  return [content.join(''), notes[s]];
}

function sequence(o) {
  const { round, step: s, tokenById, trace, promptLength, decode, roundIndex } = o;
  const ranked = rankedFor(trace.logits, round.config);
  const picked = round.chosen ?? choose(ranked, randomAt(round.config.seed, roundIndex));
  const stopped = picked === EOS || picked === END_OF_TEXT;
  const limit = roundIndex + 1 >= MAX_NEW;
  const existing = trace.ids.slice(promptLength);
  const before = decode(existing, true), after = stopped ? before : decode([...existing, picked], true);
  const content = [box(`第 ${roundIndex + 1} 轮输入上下文 · ${trace.ids.length} 个 token`, `问题：你叫什么名字<br>已生成回答：${o.escape(before) || '（空）'}`)];
  const notes = [
    note('这里接住上一页选择的一个 token，先保留原上下文。', '生成以 token 为单位；一个 token 未必对应一个汉字，必须按字节序列连续解码。'),
    note(`选中的 token 是 ${tokenById(picked)}，ID ${picked}。`, '候选范围可能有许多 token，但这一轮只追加其中一个。'),
    note(stopped ? '收到结束标记，回答文本不再追加可见字符。' : `将 ID ${picked} 追加到位置 ${trace.ids.length}，并重新解码回答文本。`, '解码整段 token 序列才能正确处理跨 token 的 UTF-8 字节；流式解码会暂存未完整的字符。'),
    note(stopped ? '本轮遇到结束标记，停止生成。' : limit ? `已达到 ${MAX_NEW} 个新 token 的上限，停止生成。` : '本轮未遇到结束标记，也未达到上限，可以继续。', '停止判断基于选中的 token 和生成长度；结束标记不显示成回答正文。'),
    note(stopped || limit ? '生成流程到此结束，可以选择之前的轮次回看。' : '新 token 成为上下文末尾，下一轮用它的输出预测再下一个 token。', '项目使用 KV 缓存保存旧位置的 K/V；新增位置经过 24 层计算时读取这些缓存，无需重新计算旧位置。'),
  ];
  if (s >= 1) content.push(box('上一页选中', `${tokenById(picked)} · ID ${picked}`, 'picked'));
  if (s >= 2) content.push(line(box('原序列', `${trace.ids.length} 个 token`), box('追加位置', `${trace.ids.length} · ID ${picked}`, 'active')), box('更新后的回答文本', o.escape(after) || (stopped ? '（空回答）' : '（等待完整字符）')));
  if (s >= 3) content.push(box('停止条件', stopped ? '遇到结束 token → 停止' : limit ? `${MAX_NEW} 个新 token → 停止` : `已生成 ${roundIndex + 1} / ${MAX_NEW} 个 token → 继续`));
  if (s === 4) content.push(result(stopped || limit ? '本轮回答已结束。' : `下一轮完整上下文有 ${trace.ids.length + 1} 个 token。点击下方「开始下一轮」跟踪新增位置 ${trace.ids.length}。`));
  return [content.join(''), notes[s]];
}

export function renderComputation(o) {
  const names = COMPUTATION_STEPS[o.stage];
  const controls = `<div class="substep-stepper" role="group" aria-label="计算子步骤"><button type="button" data-lesson-step="0"${o.step === 0 ? ' aria-current="step"' : ''}>输入</button>${names.map((name, i) => `<button type="button" data-lesson-step="${i + 1}"${o.step === i + 1 ? ' aria-current="step"' : ''}${i + 1 > o.step + 1 ? ' disabled' : ''}><span>${i + 1}</span>${name}</button>`).join('')}</div>`;
  const scene = { 2: () => normScene(o), 3: () => projection(o), 4: () => scoresScene(o), 5: () => aggregate(o), 6: () => combine(o), 7: () => normScene(o, true), 8: () => feedForward(o), 9: () => finalScores(o), 10: () => sampling(o), 11: () => sequence(o) };
  const [visual, explanation] = scene[o.stage]();
  return `${controls}<div class="calc-tracking">第 ${o.roundIndex + 1} 轮${o.stage <= 8 ? ` · 第 ${o.layerIndex + 1} / 24 层 · 位置 ${o.row} · ${o.tokenName(o.row)}${o.stage >= 3 && o.stage <= 6 ? ` · 查询头 ${o.head + 1} / 14` : ''}` : ` · 预测位置 ${o.trace.ids.length - 1}`}</div><div class="substep-body"><div class="substep-anim subscene" id="lesson-scene" data-stage="${o.stage}" data-step="${o.step}">${visual}</div><aside class="substep-explain" aria-live="polite">${explanation}</aside></div>`;
}
