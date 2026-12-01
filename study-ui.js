import { HEADS, KV_HEADS, HEAD_WIDTH, WIDTH } from './engine.js';

const escape = text => String(text).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
const number = value => Number.isFinite(value) ? value.toFixed(4) : '−∞';
const percent = value => `${(value * 100).toFixed(3)}%`;

export const STAGE_GUIDES = [
  ['用户正文', 'UTF-8 · BPE · 查词表', 'Token ID 序列', '观察文字、字节与 token 的边界如何对应；一个 token 可以包含多个汉字。'],
  ['Token ID', '查词嵌入表', '每个位置的 896 维向量', '跟踪同一个 ID 查到的向量。位置在后续 RoPE 中作用于 Q 和 K。'],
  ['本层输入 X', 'RMSNorm 1', 'Q / K / V 的输入', '比较缩放前后同一分量，再观察学习权重 γ 如何改变各分量。'],
  ['归一化向量', '投影 · 拆头 · RoPE', '当前头的 Q、K、V', '固定 token，切换查询头；每 7 个 Q 头共享一组 K、V。'],
  ['当前 Q 与各位置 K', '点积 · 缩放 · 遮罩', '完整一行注意力分数', '固定查询位置，只改变键位置，追踪一个分数怎样得到。'],
  ['遮罩后的分数与 V', 'Softmax · 加权求和', '当前头的 64 维输出', '区分“给位置分配权重”和“按权重汇总 V”这两步。'],
  ['14 个头的输出', '拼接 · 输出投影 · 残差', '更新后的表示 R', '对齐同一分量：原输入 X + 注意力更新 O = 残差结果 R。'],
  ['注意力后的表示 R', 'RMSNorm 2', '前馈网络的输入', '操作与前一次归一化相同，输入和学习权重已经不同。'],
  ['前馈输入与残差 R', '升维 · 门控 · 降维', '本层输出 Y', '跟踪内容与门控两条路径，并观察降维结果怎样加回 R。'],
  ['第 24 层的输出', '最终 RMSNorm · 词表打分', '全词表 logits', '观察序列末尾的向量怎样给每个候选 token 打分。'],
  ['本轮 logits', '温度 · 概率 · 筛选 · 选择', '一个 Token ID', '保持本轮 logits 不变，调整温度，观察概率分布的变化。'],
  ['原上下文与选中 token', '追加 · 停止判断 · 再推理', '下一轮上下文', '观察一次只追加一个 token；下一轮沿用已有上下文。'],
];

export function renderStageGuide(stage) {
  const [before, operation, after, focus] = STAGE_GUIDES[stage];
  return `<div class="stage-route" role="group" aria-label="本阶段输入与输出"><div><small>接住上一步</small><span>${before}</span></div><div class="route-operation"><small>本阶段</small><span>${operation}</span></div><div><small>交给下一步</small><span>${after}</span></div></div><p class="stage-focus"><strong>观察重点</strong>${focus}</p>`;
}

export function renderStudyContext({ round, stage, layer, head, position, token, ready, replay, predictionPosition, questionStart }) {
  const inLayer = stage >= 2 && stage <= 8;
  const withHead = stage >= 3 && stage <= 6;
  const kv = Math.floor(head / (HEADS / KV_HEADS));
  const templateNote = stage < 2 && questionStart !== undefined ? ` 正文从位置 ${questionStart} 开始，前面还有系统提示词和聊天模板。` : '';
  return `<div class="study-chips"><span class="study-mode${ready ? ' is-ready' : ''}">${ready ? replay ? '真实计算 · 回放' : '真实计算' : '结构预览'}</span><span>第 ${round} 轮</span>${position === undefined ? '<span>等待分词器</span>' : `<span class="study-token" data-observed-position="${position}">观察「${escape(token)}」<small>位置 ${position}</small></span>`}${inLayer ? `<span>第 ${layer + 1} / 24 层</span>` : ''}${withHead ? `<span>Q 头 ${head + 1}<small>共享 KV 头 ${kv + 1}</small></span>` : ''}</div><p class="prediction-note">${ready ? `本轮候选概率由完整序列末尾（位置 ${predictionPosition}）预测；切换观察 token 不会改变这组 logits。` : '可先查看分词过程和阶段说明；实际向量与概率将在模型就绪后出现。'}${templateNote}</p>`;
}

export function attentionTrace({ rows, length, layer, head, query, key }) {
  if (![length, layer, head, query, key].every(Number.isInteger) || query < 0 || key < 0 || query >= length || key >= length || head < 0 || head >= HEADS) return null;
  const source = rows[query]?.layers[layer];
  const target = rows[key]?.layers[layer];
  if (!source || !target) return null;
  const kv = Math.floor(head / (HEADS / KV_HEADS));
  const qo = head * HEAD_WIDTH;
  const ko = kv * HEAD_WIDTH;
  let dot = 0;
  for (let d = 0; d < HEAD_WIDTH; d++) dot += source.q[qo + d] * target.k[ko + d];
  const scaled = Math.fround(dot / Math.sqrt(HEAD_WIDTH));
  const masked = key > query;
  const weight = masked ? 0 : source.weights[head][key];
  if (!Number.isFinite(weight) || !Number.isFinite(dot)) return null;
  return {
    query, key, head, kv, layer, dot, scaled, masked, weight,
    allowed: query + 1,
    rowSum: Array.from(source.weights[head]).reduce((sum, value) => sum + value, 0),
    contributions: Array.from({ length: 4 }, (_, d) => ({ value: target.v[ko + d], product: target.v[ko + d] * weight })),
  };
}

export function renderAttentionTrace(data, { queryToken, keyToken }) {
  const cells = [
    ['64 项点积', number(data.dot)],
    ['除以 √64 = 8', number(data.scaled)],
    ['因果遮罩后', data.masked ? '−∞' : number(data.scaled)],
    ['完整行 Softmax', percent(data.weight)],
  ];
  return `<div class="attention-detail-heading"><div><small>正在追踪一个注意力权重</small><h3>Q「${escape(queryToken)}」<span>位置 ${data.query}</span> 与 K「${escape(keyToken)}」<span>位置 ${data.key}</span></h3></div><button type="button" class="tiny-button" data-close-attention aria-label="收起注意力追踪">收起</button></div><div class="attention-pipeline">${cells.map(([label, value]) => `<div${label === '因果遮罩后' && data.masked ? ' class="is-masked"' : ''}><small>${label}</small><strong>${value}</strong></div>`).join('')}</div><p class="attention-detail-note">第 ${data.layer + 1} 层 · Q 头 ${data.head + 1} 使用 KV 头 ${data.kv + 1}。Softmax 覆盖全部 ${data.allowed} 个可见位置，整行权重和为 ${number(data.rowSum)}。${data.masked ? '所选键位于未来；前两项仅用于展示遮罩前的对照值，实际权重为 0。' : '此权重直接读取本轮真实计算结果。'}</p><div class="attention-contribution"><span>这条 V 对头输出的贡献<br><small>展示前 4 / 64 个分量：A × V</small></span><div>${data.contributions.map(({ value, product }) => `<code>${percent(data.weight)} × ${number(value)} = <b>${number(product)}</b></code>`).join('')}</div></div><div class="attention-detail-actions"><button type="button" class="tiny-button" data-trace-stage="4">查看分数与遮罩</button><button type="button" class="tiny-button" data-trace-stage="5">查看 Softmax 与聚合</button></div>`;
}

export function renderVectorComparison(series, { count = 6, title = '同一分量前后对照' } = {}) {
  const sampleCount = Math.min(count, ...series.map(item => item.values.length));
  const maximum = Math.max(1e-12, ...series.flatMap(item => Array.from(item.values).slice(0, sampleCount).map(Math.abs)));
  const rows = Array.from({ length: sampleCount }, (_, d) => `<div class="vector-compare-row"><span>分量 ${d}</span><div>${series.map((item, i) => {
    const value = item.values[d];
    const size = Math.abs(value) / maximum * 48;
    return `<div class="vector-series series-${i}" role="img" aria-label="${escape(item.label)}，分量 ${d}，${number(value)}"><span class="vector-track" aria-hidden="true"><i style="left:${value < 0 ? 50 - size : 50}%;width:${size}%"></i></span><code>${number(value)}</code></div>`;
  }).join('')}</div></div>`).join('');
  return `<section class="vector-comparison" aria-label="${escape(title)}"><div class="vector-compare-heading"><strong>${escape(title)}</strong><span>前 ${sampleCount} / ${series[0].values.length || WIDTH} 个分量 · 共用零点与尺度</span></div><div class="vector-compare-legend">${series.map((item, i) => `<span class="series-${i}"><i></i>${escape(item.label)}</span>`).join('')}</div>${rows}<div class="vector-compare-scale"><span>−${number(maximum)}</span><span>0</span><span>+${number(maximum)}</span></div></section>`;
}
