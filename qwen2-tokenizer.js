// Qwen2.5 tokenizer: byte-level BPE (same reversible byte alphabet as GPT-2),
// NFC normalization, plus the Qwen special tokens for the chat template.
const byteValues = [];
for (let b = 0; b < 256; b++) {
  if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)) byteValues.push(b);
}
const byteCodePoints = byteValues.slice();
for (let b = 0, extra = 0; b < 256; b++) {
  if (!byteValues.includes(b)) {
    byteValues.push(b);
    byteCodePoints.push(256 + extra++);
  }
}
const byteToSymbol = [];
const symbolToByte = new Map();
for (let i = 0; i < 256; i++) {
  const symbol = String.fromCodePoint(byteCodePoints[i]);
  byteToSymbol[byteValues[i]] = symbol;
  symbolToByte.set(symbol, byteValues[i]);
}

const tokenPattern = /'(?:s|t|re|ve|m|ll|d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/giu;
const encoder = new TextEncoder();
const decoder = new TextDecoder('utf-8', { ignoreBOM: true });
const strictDecoder = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true });

export const END_OF_TEXT = 151643; // <|endoftext|> (pad/bos, also a stop id)
export const IM_START = 151644;    // <|im_start|>
export const EOS = 151645;         // <|im_end|> (end of turn / eos)
export const TOKEN_VOCAB = 151665; // 151643 BPE + 22 added tokens; ids >= this are embedding padding

export class Qwen2Tokenizer {
  constructor(data) {
    this.vocab = new Map(Object.entries(data.model.vocab));
    this.text = [];
    this.bytes = [];
    this.labels = [];
    this.vocab.forEach((id, text) => {
      this.text[id] = text;
      const bytes = Uint8Array.from(Array.from(text, symbol => symbolToByte.get(symbol)));
      this.bytes[id] = bytes;
      this.labels[id] = this.format(id, bytes);
    });
    for (const token of data.added_tokens ?? []) {
      const id = token.id;
      const content = String(token.content);
      this.text[id] = content;
      this.bytes[id] = encoder.encode(content);
      this.labels[id] = content;
    }
    this.merges = new Map(data.model.merges.map((entry, index) => [Array.isArray(entry) ? entry.join(' ') : entry, index]));
  }

  encode(text) {
    return this.tokenize(text.normalize('NFC'));
  }

  inspect(text) {
    const normalized = text.normalize('NFC');
    const bytes = encoder.encode(normalized);
    const merges = [];
    const ids = this.tokenize(normalized, (start, left, right, rank) => {
      merges.push({ start, split: start + left.length, end: start + left.length + right.length, rank });
    });
    return { ids, bytes, merges };
  }

  tokenize(normalized, onMerge) {
    let offset = 0;
    return [...normalized.matchAll(tokenPattern)].flatMap(([piece]) => {
      const symbols = Array.from(encoder.encode(piece), byte => byteToSymbol[byte]);
      const pieceStart = offset;
      offset += symbols.length;
      while (symbols.length > 1) {
        let bestRank = Infinity;
        let bestPair;
        for (let i = 0; i + 1 < symbols.length; i++) {
          const pair = symbols[i] + ' ' + symbols[i + 1];
          const rank = this.merges.get(pair);
          if (rank !== undefined && rank < bestRank) {
            bestPair = pair;
            bestRank = rank;
          }
        }
        if (bestPair === undefined) break;
        for (let i = 0; i + 1 < symbols.length; i++) {
          if (symbols[i] + ' ' + symbols[i + 1] === bestPair) {
            if (onMerge) {
              const start = symbols.slice(0, i).reduce((sum, symbol) => sum + symbol.length, pieceStart);
              onMerge(start, symbols[i], symbols[i + 1], bestRank);
            }
            symbols.splice(i, 2, symbols[i] + symbols[i + 1]);
          }
        }
      }
      return symbols.map(symbol => this.vocab.get(symbol));
    });
  }

  hex(id) {
    return Array.from(this.bytes[id], byte => byte.toString(16).padStart(2, '0').toUpperCase()).join(' ');
  }

  format(id, bytes) {
    if (id === EOS) return 'EOS';
    try {
      return strictDecoder.decode(bytes).replace(/ /g, '␣').replace(/\n/g, '↵').replace(/\r/g, '␍').replace(/\t/g, '⇥')
        .replace(/[\u0000-\u001F\u007F]/g, char => `\\x${char.charCodeAt(0).toString(16).padStart(2, '0')}`);
    } catch {
      return '⟨' + Array.from(bytes, byte => byte.toString(16).padStart(2, '0').toUpperCase()).join(' ') + '⟩';
    }
  }

  decode(ids, streaming = false) {
    const bytes = Uint8Array.from(ids.filter(id => id !== EOS).flatMap(id => Array.from(this.bytes[id])));
    return streaming ? new TextDecoder('utf-8', { ignoreBOM: true }).decode(bytes, { stream: true }) : decoder.decode(bytes);
  }
}
