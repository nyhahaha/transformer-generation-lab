import { modelJSON } from './model-cache.js';
import { downloadShard } from './model-download.js';

export const WIDTH = 896;
export const DEPTH = 24;
export const HEADS = 14;
export const KV_HEADS = 2;
export const HEAD_DIM = WIDTH / HEADS; // 64
export const KV_DIM = KV_HEADS * HEAD_DIM; // 128
export const VOCAB_SIZE = 151936;
export const INTERMEDIATE = 4864;
export const ROPE_THETA = 1000000;
export const RMS_NORM_EPS = 1e-6;

const MODEL_URL = new URL('./qwen2.5/q8-v1/', import.meta.url);
const MAX_SEQ = 512;

function unpackShard(shard, bytes) {
  return Object.fromEntries(Object.entries(shard.tensors).map(([key, { kind, offset, shape, scaleOffset }]) => {
    const size = shape.reduce((product, dimension) => product * dimension, 1);
    const tensor = kind === 'float' ? new Float32Array(bytes.buffer, offset, size) : {
      weight: new Int8Array(bytes.buffer, offset, size),
      scale: new Float32Array(bytes.buffer, scaleOffset, shape[0]),
      rows: shape[0],
      columns: shape[1],
    };
    return [key, tensor];
  }));
}

export async function loadQwen2(progress = () => {}, fetcher = fetch) {
  const controller = new AbortController();
  const manifest = await modelJSON(new URL('weights.json', MODEL_URL), fetcher, {
    onRetry: details => progress({ phase: 'retry', ...details, loaded: 0, total: 0 }),
  });
  if (manifest.format !== 'qwen2-row-int8-v1' || manifest.width !== WIDTH || manifest.depth !== DEPTH
      || manifest.heads !== HEADS || manifest.vocab !== VOCAB_SIZE || manifest.shards.length !== DEPTH + 1) {
    throw new Error('Qwen2 权重配置不匹配');
  }
  let loaded = 0;
  let reported = 0;
  let nextShard = 0;
  let downloaded = 0;
  let restoredBytes = 0;
  let persisted = true;
  const weights = {};
  const advance = (length, local = false) => {
    loaded += length;
    if (local) restoredBytes += length;
    else downloaded += length;
    if (loaded - reported >= 512 * 1024 || loaded === manifest.totalBytes) {
      reported = loaded;
      progress({ phase: local ? 'restore' : 'download', loaded, total: manifest.totalBytes, downloaded, restoredBytes });
    }
  };
  progress({ phase: 'download', loaded: 0, total: manifest.totalBytes });
  try {
    // Each worker downloads one part at a time: at most two network requests.
    await Promise.all(Array.from({ length: 2 }, async () => {
      while (nextShard < manifest.shards.length && !controller.signal.aborted) {
        const shard = manifest.shards[nextShard++];
        const result = await downloadShard(shard, MODEL_URL, {
          fetcher, advance, restored: length => advance(length, true), signal: controller.signal,
          onRetry: details => progress({ phase: 'retry', ...details, loaded, total: manifest.totalBytes }),
        });
        persisted = persisted && result.saved;
        Object.assign(weights, unpackShard(shard, result.bytes));
      }
    }));
  } catch (error) {
    controller.abort();
    throw error;
  }
  progress({ phase: 'ready', persisted, downloaded, restoredBytes });
  return new Qwen2(weights);
}

export function matvec(x, matrix, bias) {
  const { weight, scale, rows, columns } = matrix;
  const output = new Float32Array(rows);
  for (let row = 0, offset = 0; row < rows; row++, offset += columns) {
    let a = 0;
    let b = 0;
    let c = 0;
    let d = 0;
    let i = 0;
    for (; i + 3 < columns; i += 4) {
      a += x[i] * weight[offset + i];
      b += x[i + 1] * weight[offset + i + 1];
      c += x[i + 2] * weight[offset + i + 2];
      d += x[i + 3] * weight[offset + i + 3];
    }
    for (; i < columns; i++) a += x[i] * weight[offset + i];
    output[row] = (a + b + c + d) * scale[row] + (bias ? bias[row] : 0);
  }
  return output;
}

const add = (a, b) => a.map((value, i) => value + b[i]);
const silu = value => value / (1 + Math.exp(-value));

function rmsNorm(x, weight) {
  const meanSquare = x.reduce((sum, value) => sum + value * value, 0) / x.length;
  const rms = Math.sqrt(meanSquare);
  const divisor = Math.sqrt(meanSquare + RMS_NORM_EPS);
  const normalized = x.map(value => value / divisor);
  return { meanSquare, rms, divisor, normalized, out: normalized.map((value, i) => value * weight[i]) };
}

// Rotary position embedding tables (shared across layers, keyed by position).
function buildRoPE(position) {
  const cos = new Float32Array(HEAD_DIM / 2);
  const sin = new Float32Array(HEAD_DIM / 2);
  for (let d = 0; d < HEAD_DIM / 2; d++) {
    const angle = position * Math.pow(ROPE_THETA, (-2 * d) / HEAD_DIM);
    cos[d] = Math.cos(angle);
    sin[d] = Math.sin(angle);
  }
  return { cos, sin };
}

function applyRoPE(x, rope) {
  const { cos, sin } = rope;
  const out = new Float32Array(x.length);
  const half = HEAD_DIM / 2;
  for (let g = 0; g < x.length; g += HEAD_DIM) {
    for (let d = 0; d < half; d++) {
      const a = x[g + d];
      const b = x[g + d + half];
      out[g + d] = a * cos[d] - b * sin[d];
      out[g + d + half] = a * sin[d] + b * cos[d];
    }
  }
  return out;
}

const scale = 1 / Math.sqrt(HEAD_DIM);

export class Qwen2 {
  constructor(weights) {
    this.embedding = weights['model.embed_tokens.weight'];
    this.finalNorm = weights['model.norm.weight'];
    this.blocks = Array.from({ length: DEPTH }, (_, i) => {
      const p = `model.layers.${i}`;
      return {
        input_layernorm: weights[`${p}.input_layernorm.weight`],
        post_attention_layernorm: weights[`${p}.post_attention_layernorm.weight`],
        q_proj: [weights[`${p}.self_attn.q_proj.weight`], weights[`${p}.self_attn.q_proj.bias`]],
        k_proj: [weights[`${p}.self_attn.k_proj.weight`], weights[`${p}.self_attn.k_proj.bias`]],
        v_proj: [weights[`${p}.self_attn.v_proj.weight`], weights[`${p}.self_attn.v_proj.bias`]],
        o_proj: [weights[`${p}.self_attn.o_proj.weight`]],
        gate_proj: [weights[`${p}.mlp.gate_proj.weight`]],
        up_proj: [weights[`${p}.mlp.up_proj.weight`]],
        down_proj: [weights[`${p}.mlp.down_proj.weight`]],
      };
    });
    this.norms = {
      blocks: this.blocks.map(({ input_layernorm, post_attention_layernorm }) => ({ rms1: input_layernorm, rms2: post_attention_layernorm })),
      final: this.finalNorm,
    };
    this.rope = Array.from({ length: MAX_SEQ }, (_, position) => buildRoPE(position));
    this.reset();
  }

  reset() {
    this.cache = this.blocks.map(() => []);
    this.length = 0;
  }

  forward(id) {
    const index = this.length++;
    const { weight, scale: embScale } = this.embedding;
    const token = new Float32Array(WIDTH);
    for (let i = 0; i < WIDTH; i++) token[i] = weight[id * WIDTH + i] * embScale[id];
    let x = token;
    const rope = this.rope[index];
    const layers = this.blocks.map((params, i) => {
      const input = x;
      const rms1 = rmsNorm(input, params.input_layernorm);
      const qRaw = matvec(rms1.out, ...params.q_proj);
      const kRaw = matvec(rms1.out, ...params.k_proj);
      const q = applyRoPE(qRaw, rope);
      const k = applyRoPE(kRaw, rope);
      const v = matvec(rms1.out, ...params.v_proj);
      const cache = this.cache[i];
      cache.push({ k, v });
      const mixed = new Float32Array(WIDTH);
      const weights = [];
      for (let head = 0; head < HEADS; head++) {
        const kv = Math.floor(head / (HEADS / KV_HEADS));
        const qo = head * HEAD_DIM;
        const ko = kv * HEAD_DIM;
        let max = -Infinity;
        const scores = new Float32Array(index + 1);
        for (let j = 0; j <= index; j++) {
          const entry = cache[j];
          let sum = 0;
          for (let d = 0; d < HEAD_DIM; d++) sum += q[qo + d] * entry.k[ko + d];
          scores[j] = sum * scale;
          if (sum > max) max = sum * scale;
        }
        let denom = 0;
        const probs = new Float32Array(index + 1);
        for (let j = 0; j <= index; j++) {
          const e = Math.exp(scores[j] - max);
          probs[j] = e;
          denom += e;
        }
        for (let j = 0; j <= index; j++) probs[j] /= denom;
        weights.push(probs);
        for (let d = 0; d < HEAD_DIM; d++) {
          let sum = 0;
          for (let j = 0; j <= index; j++) sum += cache[j].v[ko + d] * probs[j];
          mixed[qo + d] = sum;
        }
      }
      const projected = matvec(mixed, ...params.o_proj);
      const residual = add(input, projected);
      const rms2 = rmsNorm(residual, params.post_attention_layernorm);
      const gate = matvec(rms2.out, ...params.gate_proj);
      const up = matvec(rms2.out, ...params.up_proj);
      const activated = new Float32Array(INTERMEDIATE);
      for (let d = 0; d < INTERMEDIATE; d++) activated[d] = silu(gate[d]) * up[d];
      const compressed = matvec(activated, ...params.down_proj);
      const output = add(residual, compressed);
      x = output;
      return { input, rms1, qRaw, kRaw, q, k, v, weights, mixed, projected, residual, rms2, gate, up, activated, compressed, output };
    });
    const final = rmsNorm(x, this.finalNorm);
    return { token, layers, final };
  }

  logits(row) {
    const logits = matvec(row.final.out, this.embedding);
    const best = Array.from(logits, (value, id) => ({ value, id }))
      .filter(({ id }) => id < 151665).sort((a, b) => b.value - a.value).slice(0, 4);
    row.logitExamples = best.map(({ id }) => ({ id, embedding: Float32Array.from({ length: 4 }, (_, d) =>
      this.embedding.weight[id * WIDTH + d] * this.embedding.scale[id]) }));
    return logits;
  }
}
