# Qwen2.5 模型资源

`tokenizer.json` 来自 Qwen/Qwen2.5-0.5B-Instruct，供浏览器执行真实 BPE 分词。

`q8-v1/` 是 `pack_qwen.py` 生成的逐行 INT8 模型权重目录，约 496 MB，不提交到 Git。GitHub Actions 在部署时自动生成该目录；本地运行的准备方法见仓库根目录 README。

模型来源：https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct
