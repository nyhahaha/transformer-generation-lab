"""Pack Qwen2.5-0.5B-Instruct (safetensors, BF16) into browser-ready row-int8 shards."""
import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np

SOURCE = "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct"
WIDTH = 896
DEPTH = 24
HEADS = 14
KV_HEADS = 2
HEAD_DIM = WIDTH // HEADS
VOCAB = 151936
INTERMEDIATE = 4864
ROPE_THETA = 1000000.0
RMS_NORM_EPS = 1e-6

# Linear weights to quantize row-wise to int8 (everything else stays float32).
QUANTIZE_SUFFIXES = (
    "embed_tokens.weight", "q_proj.weight", "k_proj.weight", "v_proj.weight",
    "o_proj.weight", "gate_proj.weight", "up_proj.weight", "down_proj.weight",
)


def bf16_to_f32(buf):
    return (np.frombuffer(buf, dtype="<u2").astype(np.uint32) << 16).view("<f4")


class Safetensors:
    def __init__(self, path):
        self.file = path.open("rb")
        length = struct.unpack("<Q", self.file.read(8))[0]
        header = json.loads(self.file.read(length))
        self.data_start = 8 + length
        self.tensors = {name: info for name, info in header.items() if name != "__metadata__"}

    def read(self, name):
        info = self.tensors[name]
        start, end = info["data_offsets"]
        self.file.seek(self.data_start + start)
        raw = self.file.read(end - start)
        if info["dtype"] == "BF16":
            return bf16_to_f32(raw).reshape(info["shape"])
        if info["dtype"] == "F32":
            return np.frombuffer(raw, dtype="<f4").reshape(info["shape"])
        raise ValueError(f"Unsupported dtype {info['dtype']} for {name}")

    def close(self):
        self.file.close()


class Shard:
    def __init__(self, directory, name):
        self.path = directory / f"{name}.bin"
        self.file = self.path.open("wb")
        self.tensors = {}

    def offset(self):
        padding = -self.file.tell() % 4
        self.file.write(b"\0" * padding)
        return self.file.tell()

    def float(self, name, values):
        array = np.asarray(values, dtype="<f4", order="C")
        self.tensors[name] = dict(kind="float", offset=self.offset(), shape=list(array.shape))
        self.file.write(memoryview(array).cast("B"))

    def quantized(self, name, values):
        rows, cols = values.shape
        info = dict(kind="int8", offset=self.offset(), shape=[rows, cols])
        scale = np.empty(rows, dtype="<f4")
        for start in range(0, rows, 256):
            end = min(start + 256, rows)
            chunk = np.asarray(values[start:end], dtype=np.float32)
            factors = np.maximum(np.max(np.abs(chunk), axis=1), 1e-12) / 127
            encoded = np.clip(np.rint(chunk / factors[:, None]), -127, 127).astype(np.int8, order="C")
            self.file.write(memoryview(encoded).cast("B"))
            scale[start:end] = factors
        info["scaleOffset"] = self.offset()
        self.file.write(memoryview(scale).cast("B"))
        self.tensors[name] = info

    def finish(self):
        self.file.close()
        with self.path.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        return dict(file=self.path.name, bytes=self.path.stat().st_size, sha256=digest, tensors=self.tensors)


def pack(checkpoint, directory):
    directory.mkdir(parents=True, exist_ok=True)
    st = Safetensors(checkpoint)
    shards = []

    shard = Shard(directory, "embeddings")
    shard.quantized("model.embed_tokens.weight", st.read("model.embed_tokens.weight"))
    shard.float("model.norm.weight", st.read("model.norm.weight"))
    shards.append(shard.finish())

    for i in range(DEPTH):
        p = f"model.layers.{i}"
        shard = Shard(directory, f"block-{i:02d}")
        shard.float(f"{p}.input_layernorm.weight", st.read(f"{p}.input_layernorm.weight"))
        shard.float(f"{p}.post_attention_layernorm.weight", st.read(f"{p}.post_attention_layernorm.weight"))
        for proj, (out, has_bias) in (("q_proj", (WIDTH, True)), ("k_proj", (KV_HEADS * HEAD_DIM, True)), ("v_proj", (KV_HEADS * HEAD_DIM, True)), ("o_proj", (WIDTH, False))):
            shard.quantized(f"{p}.self_attn.{proj}.weight", st.read(f"{p}.self_attn.{proj}.weight"))
            if has_bias:
                shard.float(f"{p}.self_attn.{proj}.bias", st.read(f"{p}.self_attn.{proj}.bias"))
        shard.quantized(f"{p}.mlp.gate_proj.weight", st.read(f"{p}.mlp.gate_proj.weight"))
        shard.quantized(f"{p}.mlp.up_proj.weight", st.read(f"{p}.mlp.up_proj.weight"))
        shard.quantized(f"{p}.mlp.down_proj.weight", st.read(f"{p}.mlp.down_proj.weight"))
        shards.append(shard.finish())
    st.close()

    manifest = dict(
        model="Qwen2.5-0.5B-Instruct", source=SOURCE, format="qwen2-row-int8-v1",
        width=WIDTH, depth=DEPTH, heads=HEADS, kvHeads=KV_HEADS, headDim=HEAD_DIM,
        vocab=VOCAB, intermediate=INTERMEDIATE, ropeTheta=ROPE_THETA, rmsNormEps=RMS_NORM_EPS,
        totalBytes=sum(s["bytes"] for s in shards), shards=shards,
    )
    (directory / "weights.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Packed {manifest['totalBytes']:,} bytes from {checkpoint.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pack(args.checkpoint, args.output)
