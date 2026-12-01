import { WIDTH } from './engine.js';
import { EOS, IM_START } from './qwen2-tokenizer.js';
import { renderVectorComparison } from './study-ui.js';

export const LESSON_STEPS = [
  ['UTF-8 编码', 'BPE 合并', '查词表'],
  ['查词嵌入', '标出序列位置', '汇总初始向量'],
  ['计算均方根', '按同一比例缩放', '应用学习到的权重'],
];

const encoder = new TextEncoder();
const hexByte = byte => byte.toString(16).toUpperCase().padStart(2, '0');
const hex = bytes => Array.from(bytes, hexByte).join(' ');
const valueText = n => n.toFixed(6);
const delay = (i, spacing = 75) => `style="--delay:${i * spacing}ms"`;
const count = n => n.toLocaleString('en-US');
const caption = text => `<div class="scene-caption">${text}</div>`;
const code = text => `<code>${text}</code>`;
const arrow = '<span class="lesson-arrow" aria-hidden="true">→</span>';
const explanation = (seen, why = '', formula = '') => `<p>${seen}</p>${why ? `<p>${why}</p>` : ''}${formula ? `<p class="formula">${formula}</p>` : ''}`;

export function prepareQuestion(question, tokenizer, system) {
  const { ids, bytes, merges } = tokenizer.inspect(question);
  const systemTurn = `system\n${system}`;
  const userRole = 'user\n';
  const assistantRole = 'assistant\n';
  const before = `<|im_start|>${systemTurn}<|im_end|>\n<|im_start|>${userRole}`;
  const after = `<|im_end|>\n<|im_start|>${assistantRole}`;
  const newline = tokenizer.encode('\n');
  const leading = [IM_START, ...tokenizer.encode(systemTurn), EOS, ...newline, IM_START, ...tokenizer.encode(userRole)];
  let start = 0;
  const tokens = ids.map((id, i) => {
    const bytes = tokenizer.bytes[id];
    const token = { id, label: tokenizer.labels[id], bytes, start, position: leading.length + i };
    start += bytes.length;
    return token;
  });
  return {
    tokens, bytes, merges, before, after,
    promptIds: [...leading, ...ids, EOS, ...newline, IM_START, ...tokenizer.encode(assistantRole)],
    vocabSize: tokenizer.vocab.size,
    addedTokens: tokenizer.text.length - tokenizer.vocab.size,
  };
}

function renderSource(lesson, question, escape) {
  return `<details class="lesson-details">
    <summary>查看分词器来源与实际聊天模板</summary>
    <p><a href="https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2/tokenizer.json" target="_blank" rel="noopener">Qwen2.5-0.5B-Instruct / tokenizer.json</a>。项目快照 SHA-256 前缀为 <code>c0382117ea32</code>，包含 ${count(lesson.vocabSize)} 个 BPE 词表条目和 ${count(lesson.addedTokens)} 个附加 token。</p>
    <p>用户正文在模型序列中的位置为 ${lesson.tokens[0].position}–${lesson.tokens.at(-1).position}（从 0 开始）。整段模板共 ${lesson.promptIds.length} 个 token。</p>
    <pre>${escape(lesson.before)}<mark>${escape(question)}</mark>${escape(lesson.after)}</pre>
  </details>`;
}

function renderText(lesson, question, step, escape) {
  const chars = [...question];
  const first = chars[0];
  const firstBytes = encoder.encode(first);
  const input = `<div class="lesson-text-row" aria-label="${escape(question)}">${chars.map((char, i) => `<b class="char-chip ${step && i === 0 ? 'focus' : ''}">${escape(char)}</b>`).join('')}</div>`;
  const notes = [
    explanation(`这一排是用户正文「${escape(question)}」。点击「下一步」，先看看浏览器如何把这些字写成字节。`),
    explanation(`「${escape(first)}」展开成 ${code(hex(firstBytes))}，下面陆续出现整句的 ${lesson?.bytes.length ?? chars.length * 3} 个字节。每个两位十六进制数对应一个字节。`, 'UTF-8 把字符的 Unicode 编号按固定规则写入字节。一个汉字的字节随后可以与另一个汉字的字节合成同一个 token。'),
    explanation('同色的相邻字节归到同一个 token。放大的例子来自整句分词过程里与「你」相关的两次合并，完整结果在下面。', 'BPE 训练时反复合并常见的相邻块，并记录规则顺序。分词时按已学好的优先级合并整句字节，直到没有可用规则。'),
    explanation('连线从字节合成的 token 指向词表 ID，最下面按原顺序列出整个问题。', 'Token ID 是词表里的固定编号。下一页用同一排 ID 查词嵌入。'),
  ];
  const content = [caption('用户正文'), input];
  if (step >= 1) {
    const groups = step >= 2 && lesson ? lesson.tokens.flatMap(({ bytes }, i) => Array.from(bytes, () => i + 1)) : [];
    let offset = 0;
    const cells = chars.map((char, i) => `<div class="lesson-byte-group${step === 1 ? ' reveal' : ''}" ${delay(i, 125)}><b>${escape(char)}</b><span>${Array.from(encoder.encode(char), byte => {
      const group = groups[offset++];
      return `<code class="byte${group ? ` byte-group-${group}` : ''}${group && step === 2 ? ' byte-highlight' : ''}" ${delay(i, 60)}>${hexByte(byte)}</code>`;
    }).join('')}</span></div>`).join('');
    content.push(caption('UTF-8 字节'), `<div class="lesson-byte-row">${cells}</div>`);
  }
  if (!lesson && step >= 2) {
    content.push('<p class="lesson-pending">正在读取千问分词器。若加载失败，可使用上方的「加载 Qwen2.5」重试。</p>');
  }
  if (lesson && step >= 2) {
    const { tokens, bytes, merges } = lesson;
    const firstEnd = tokens[0].bytes.length;
    const demo = merges.filter(merge => merge.start >= tokens[0].start && merge.end <= firstEnd);
    const animate = step === 2 ? ' reveal' : '';
    const blocks = tokens.map((token, i) => `<div class="lesson-bpe-token${animate}" ${delay(i + 4, 145)}><div>${Array.from(token.bytes, byte => `<code class="byte byte-group-${i + 1}">${hexByte(byte)}</code>`).join('')}</div><b>${escape(token.label)}</b></div>`).join('');
    content.push(caption('BPE 合并'), `<div class="lesson-merge-demo">${demo.map(({ start, split, end }, i) => `<div class="lesson-link-row${animate}" ${delay(i, 330)}><code class="lesson-merge-input">${hex(bytes.slice(start, split))} <span>+</span> ${hex(bytes.slice(split, end))}</code>${arrow}<code class="lesson-merge-output${animate}" ${delay(i * 2 + 1, 165)}>${hex(bytes.slice(start, end))}</code></div>`).join('')}</div>`, `<div class="lesson-bpe-row">${blocks}</div>`);
  }
  if (lesson && step >= 3) {
    const { tokens } = lesson;
    content.push(caption('查词表'), `<div class="lesson-id-row">${tokens.map(({ id, label, bytes }, i) => `<div class="lesson-link-row reveal" ${delay(i, 155)}><strong>${escape(label)}</strong><code>${hex(bytes)}</code>${arrow}<code class="id-chip">${id}</code></div>`).join('')}</div>`, `<div class="id-summary"><span>整句输出 · ${tokens.length} 个 Token ID</span><code>[${tokens.map(token => token.id).join(', ')}]</code></div>`, renderSource(lesson, question, escape));
  }
  if (step === 1) {
    const scalar = first.codePointAt(0);
    const bits = scalar.toString(2).padStart(16, '0');
    content.push(`<details class="lesson-details"><summary>查看「${escape(first)}」如何填进三字节模板</summary><p>U+${scalar.toString(16).toUpperCase()} 的有效位 ${code(`${bits.slice(0, 4)} ${bits.slice(4, 10)} ${bits.slice(10)}`)} 依次填进 ${code('1110xxxx 10xxxxxx 10xxxxxx')}，得到 ${code(hex(firstBytes))}。</p></details>`);
  }
  return [content.join(''), notes[step]];
}

function tokenList(tokens, selected, escape, { positions = false, vectors = false } = {}) {
  return `<div class="lesson-token-list" role="group" aria-label="选择正文 token">${tokens.map((token, i) => `<button type="button" class="token-box" data-lesson-token="${i}" aria-pressed="${i === selected}"><strong>${escape(token.label)}</strong><small>ID ${token.id}</small>${positions ? `<small>序号 ${i} · 模型位置 ${token.position}</small>` : ''}${vectors ? `<small>${WIDTH} 维</small>` : ''}</button>`).join('')}</div>`;
}

function vector(values, name) {
  return `<div class="vec-preview">${caption(`${name} · ${values.length} 个数`)}<div class="vec-cells">${Array.from(values.subarray(0, 4), (number, i) => `<div class="vcell reveal" ${delay(i)}><i>分量 ${i}</i><b>${valueText(number)}</b></div>`).join('')}<span class="vec-more" aria-hidden="true">…</span></div></div>`;
}

function renderEmbedding({ lesson, selected, step, rows, escape }) {
  const { tokens } = lesson;
  const { id, label, position } = tokens[selected];
  const embedding = rows[position]?.token;
  const content = [caption('从切分文本得到的 Token ID'), tokenList(tokens, selected, escape, { positions: step >= 2, vectors: step >= 3 && !!embedding })];
  const notes = [
    explanation(`这一排 ID 来自刚才的分词。现在放大第 ${selected + 1} 个 token「${escape(label)}」。`),
    explanation(`高亮的 ${code(id)} 指向词嵌入表的第 ${id} 行。这一行的 ${WIDTH} 个数，就是这个 token 的向量。`, '词嵌入来自模型训练。同一个 Token ID 每次都会取到同一行。'),
    explanation(`正文序号从 0 开始；聊天模板里，「${escape(label)}」的模型位置是 ${position}。图中两条线分别显示 ID 和位置的去向。`, '初始向量来自词嵌入。进入注意力时，RoPE 按模型位置旋转查询 Q 和键 K，把位置信息带进注意力计算。'),
    explanation(`整句的 ${tokens.length} 个 ID 各取一条 ${WIDTH} 维词嵌入，按原顺序排成 ${tokens.length} × ${WIDTH} 的初始表示。选任意 token 可查看对应向量。`, '这些向量直接送入第 1 层解码器。下一页会分别处理每个 token 的这条向量。', 'X[i] = E[token_id[i]]'),
  ];
  if (step >= 1) {
    content.push(`<div class="lesson-link-row reveal"><code class="id-chip">${id}</code>${arrow}<span class="table-chip">词嵌入表第 ${id} 行</span></div>`);
  }
  if (step >= 2) {
    content.push(`<div class="lesson-link-row lesson-position reveal" ${delay(2)}><span class="table-chip">正文序号 ${selected}</span>${arrow}<span class="table-chip">模型位置 ${position}</span>${arrow}<span class="table-chip">注意力内的 RoPE（Q / K）</span></div>`);
  }
  if (step >= 1 && embedding) {
    const name = step === 3 ? `初始向量 X[${position}]` : '查得的词嵌入';
    content.push(vector(embedding, name));
  }
  return [content.join(''), notes[step]];
}

function plot(values, normalized) {
  const sample = Array.from(values.subarray(0, 12));
  const scaled = normalized ? Array.from(normalized.subarray(0, sample.length)) : sample;
  const limit = Math.max(...sample.map(Math.abs), ...scaled.map(Math.abs), 0.000001) * 1.18;
  const toPosition = n => 50 + n / limit * 50;
  return `<div class="number-line"><div class="nl-plot" aria-hidden="true"><div class="nl-axis"></div><div class="nl-zero"></div>${sample.map((n, i) => {
    const from = toPosition(n);
    const to = toPosition(scaled[i]);
    const highlighted = i < 3 && !normalized;
    const top = 18 + (i % 4) * 21;
    return `${highlighted ? `<i class="nl-distance" style="left:${Math.min(from, 50)}%;width:${Math.abs(from - 50)}%;top:${top}%"></i>` : ''}<i class="nl-dot${normalized ? ' scaling' : ''}${highlighted ? ' representative' : ''}" style="--delay:${i * 40}ms;--start:${from}%;--end:${to}%;top:${top}%" title="分量 ${i}: ${valueText(n)}${normalized ? ` → ${valueText(scaled[i])}` : ''}"></i>`;
  }).join('')}</div><div class="nl-scale"><span>−${limit.toFixed(3)}</span><span>0</span><span>${limit.toFixed(3)}</span></div><p class="scene-hint">点表示前 ${sample.length} 个分量。计算使用全部 ${values.length} 个分量。</p></div>`;
}

function componentTable(input, normalized, weight, out, step) {
  const columns = step === 1
    ? [['输入 x', input], ['平方 x²', input.map(n => n * n)]]
    : step === 2
      ? [['输入 x', input], ['缩放结果 z', normalized]]
      : [['缩放结果 z', normalized], ['× 学习权重 γ', weight], ['= 输出 y', out]];
  return `<table class="lesson-values"><thead><tr><th scope="col">分量</th>${columns.map(([label]) => `<th scope="col">${label}</th>`).join('')}</tr></thead><tbody>${Array.from({ length: 4 }, (_, i) => `<tr class="reveal" ${delay(i, 145)}><th scope="row">${i}</th>${columns.map(([, values], col) => `<td class="reveal" ${delay(i * 2 + col, 85)}>${valueText(values[i])}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
}

function renderNorm({ lesson, selected, step, rows, norms, escape }) {
  const { tokens } = lesson;
  const { label, position } = tokens[selected];
  const layer = rows[position]?.layers[0];
  const content = [caption(`第 1 层收到的 ${tokens.length} 条初始向量`), tokenList(tokens, selected, escape, { positions: true, vectors: !!layer })];
  const notes = [
    explanation(`现在高亮的是「${escape(label)}」的初始向量。每个 token 都独立使用自己这一条向量的 ${WIDTH} 个数。`),
    explanation('点到 0 的距离对应分量的大小。把每个分量平方，取平均后再开平方，就得到均方根 RMS。', '平方让正负数都贡献大小。RMS 用来衡量整条向量的典型尺度。', 'RMS = √(Σ xᵢ² / 896)'),
    explanation('数轴上的点从原值移动到缩放后的值。正负号保持，零点固定。', '同一条向量的每个分量都除以同一个数。加入 ε 可让分母在所有分量都是 0 时仍然大于 0。', 'zᵢ = xᵢ / √(mean(x²) + ε)，ε = 0.000001'),
    explanation('表格把同一维的缩放结果和学习权重对齐，逐项相乘得到输出。', '第 1 层的所有 token 共用这组权重；每个 token 使用自己的均方根。输出仍是 896 维，接着送入 Q、K、V 投影。', 'yᵢ = zᵢ × γᵢ'),
  ];
  if (layer && step === 0) content.push(vector(layer.input, `初始向量 X[${position}]`));
  if (layer && step >= 1) {
    const { input, rms1 } = layer;
    const { meanSquare, rms, divisor, normalized, out } = rms1;
    if (step < 3) {
      content.push(plot(input, step === 2 ? normalized : undefined));
      content.push(`<div class="lesson-metrics reveal" ${delay(3)}><span>均方 <b>${valueText(meanSquare)}</b></span><span>均方根 <b>${valueText(rms)}</b></span>${step === 2 ? `<span>实际除数 <b>${valueText(divisor)}</b></span>` : ''}</div>`);
    }
    content.push(componentTable(input, normalized, norms.blocks[0].rms1, out, step));
    if (step === 3) content.push(renderVectorComparison([
      { label: '输入 x', values: input }, { label: '统一缩放 z', values: normalized }, { label: '乘 γ 后的输出 y', values: out },
    ], { title: '归一化前后：对齐同一分量' }));
  }
  return [content.join(''), notes[step]];
}

export function renderLesson(options) {
  const { stage, step, question, lesson, rows, loading, escape } = options;
  const names = LESSON_STEPS[stage];
  const controls = `<div class="substep-stepper" role="group" aria-label="小步骤">${names.map((name, index) => {
    const number = index + 1;
    return `<button type="button" data-lesson-step="${number}"${number === step ? ' aria-current="step"' : ''}${number > step + 1 ? ' disabled' : ''}><span>${number}</span>${name}</button>`;
  }).join('')}</div>`;
  const waiting = '<p class="lesson-pending">正在读取千问分词器。</p>';
  const [scene, notes] = stage === 0 ? renderText(lesson, question, step, escape) : !lesson ? [waiting, ''] : (stage === 1 ? renderEmbedding(options) : renderNorm(options));
  const firstPosition = lesson?.tokens[0].position;
  const pending = stage > 0 && !rows[firstPosition] ? `<div class="lesson-pending"><p>${loading ? '正在准备真实权重和中间值…' : '加载千问权重后即可查看这一页的实际数值。'}</p>${loading ? '' : '<button type="button" class="button quiet" data-load>加载 Qwen2.5</button>'}</div>` : '';
  return `${controls}<div class="substep-body"><div class="substep-anim subscene" id="lesson-scene">${scene}${pending}</div><aside class="substep-explain" aria-live="polite">${notes}</aside></div>`;
}
