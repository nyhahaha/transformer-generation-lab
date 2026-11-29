export const QUESTION = '你叫什么名字';
export const SYSTEM_PROMPT = 'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.';
export const MAX_NEW = 64;
export const WIDTH = 896;
export const LAYERS = 24;
export const HEADS = 14;
export const KV_HEADS = 2;
export const HEAD_WIDTH = WIDTH / HEADS;
export const VOCAB_SIZE = 151936;
export const TOKEN_VOCAB = 151665; // 151643 BPE + 22 added tokens; ids >= this are embedding padding

export function softmax(row) {
  let max = -Infinity;
  for (const value of row) max = Math.max(max, value);
  const exps = Array.from(row, value => Math.exp(value - max));
  const sum = exps.reduce((total, value) => total + value, 0);
  return exps.map(value => value / sum);
}

export function distribution(logits, { temperature, method, k, p }) {
  const scaled = new Float32Array(logits.length);
  for (let i = 0; i < logits.length; i++) scaled[i] = i < TOKEN_VOCAB ? logits[i] / temperature : -Infinity;
  const probabilities = softmax(scaled);
  const sorted = probabilities.map((prob, id) => ({ id, prob, logit: logits[id], scaled: scaled[id] }))
    .sort((a, b) => b.logit - a.logit || a.id - b.id);
  let cumulative = 0;
  const rows = sorted.map((row, i) => {
    const keep = method === 'greedy' ? i === 0 : method === 'top-k' ? i < k : cumulative < p || p === 1;
    cumulative += row.prob;
    return { ...row, keep, cumulative };
  });
  const mass = rows.reduce((sum, row) => sum + (row.keep ? row.prob : 0), 0);
  for (const row of rows) row.filtered = row.keep ? row.prob / mass : 0;
  return rows;
}

export function randomAt(seed, index) {
  let h = (seed + Math.imul(index + 1, 0x9e3779b9)) >>> 0;
  h = Math.imul(h ^ (h >>> 16), 0x21f0aaad);
  h = Math.imul(h ^ (h >>> 15), 0x735a2d97);
  return ((h ^ (h >>> 15)) >>> 0) / 4294967296;
}

export function choose(rows, sample) {
  let boundary = 0;
  let fallback = rows[0].id;
  for (const row of rows) {
    if (!row.keep) break;
    boundary += row.filtered;
    fallback = row.id;
    if (sample < boundary) return row.id;
  }
  return fallback;
}
