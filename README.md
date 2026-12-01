# Transformer 生成实验室 · Qwen2.5

用「你叫什么名字」观察阿里云 **Qwen2.5-0.5B-Instruct** 如何把问题套进聊天模板、经 24 层解码器（RMSNorm / RoPE / GQA / SwiGLU）、全词表打分与采样，逐步生成回答。每层的 14 个查询头、2 个 KV 头和 896 维中间表示均可检查。输入固定为「你叫什么名字」，套用 Qwen 聊天模板后逐 token 生成中文回答。

## 在线访问

[打开在线实验](https://nyhahaha.github.io/transformer-generation-lab/)。合并到 `main` 后，GitHub Actions 自动下载并量化千问权重，再发布到 GitHub Pages。模型权重不提交到 Git 仓库。

首次访问需下载约 496 MB 权重。下载按 1 MiB 分段进行，总并发限制为 2；网络中断或暂时的服务错误会自动重试，单个请求最多尝试 4 次。超时按连续 60 秒没有收到数据计算，持续传输的慢连接不会因下载总时长被中止。浏览器允许缓存时，每个完成的分段都会保存；重新加载或刷新页面后可以复用，完整权重仍按清单做 SHA-256 校验。失败提示包含具体文件、字节范围和原因。

## 本地运行

从 GitHub 下载源码后，需先准备 `qwen2.5/q8-v1/` 下的模型权重；源码仓库不包含约 496 MB 的权重文件。安装 NumPy，从下文模型来源下载 `model.safetensors`，然后运行 `python pack_qwen.py /path/to/model.safetensors qwen2.5/q8-v1`。

完整解压离线包，在 Windows 双击 `Start-Qwen.cmd`，或在 Python 3 环境里运行 `python serve.py --open`。浏览器会打开本机页面。使用时保持终端开着。分词器与约 496 MB 的 INT8 权重均随包提供，页面通过本机地址读取文件，推理在浏览器后台线程执行。关掉终端即可停止服务。

修改页面结构 `page.html` 或样式 `style.css` 后运行 `node build.mjs`，再刷新网页。前三步动画在 `lesson.js`，BPE 分词在 `qwen2-tokenizer.js`，前向计算在 `qwen2-runtime.js`。离线包已包含生成好的 `index.html`，运行它只需要 Python 3 和支持 Web Workers 的现代浏览器。

第 4–12 页的逐步计算演示在 `computation-lesson.js`，页面保留 token、层、头和生成轮次的对应关系。完整矩阵可在详情中展开。启动器会依次检查 8765、随机端口和 IPv6 回环地址；使用自检成功后自动打开的实际地址。遇到连接问题可查看本地 `qwen-server.log`，该日志不上传。

页面保留推理总览、12 个计算阶段和生成控制台。每个阶段显示当前观察的 token、位置、层、Q/KV 头，以及输入、操作、输出和观察重点。点选总览注意力圆点可追踪该项的 64 维点积、缩放、因果遮罩、真实权重与 V 的局部贡献；未来位置可查看遮罩前的对照分数，但实际权重与贡献始终为 0。归一化和注意力残差使用同一坐标尺度对照向量的前几个分量，完整运算仍使用全部维度。下载权重期间可以继续阅读前两个阶段，未加载的模型数值不会用演示值代替。

## 验证

`node build.mjs` 生成页面；`node --test tests/model-download.mjs tests/study-ui.mjs` 验证下载恢复、并发上限、注意力追踪、观察状态联动和加载期间阅读，不需要下载真实模型；`python -m unittest discover -s tests -p test_serve.py -v` 验证服务启动和地址切换。准备模型权重后，可运行 `node tests/computation-lessons.mjs`，验证真实权重下的子步骤数值与生成回放流程。

## 权重来源

权重来自 [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)（Qwen2ForCausalLM，BF16）。浏览器版线性权重和词嵌入做逐行对称 INT8 量化，归一化与偏差保留 FP32；输出投影与词嵌入共享权重（tied embedding）。权重清单包含每个分片的 SHA‑256。

使用 Python 3.11+ 和 NumPy，运行 `python pack_qwen.py /path/to/model.safetensors qwen2.5/q8-v1` 可以重打包权重。`model.safetensors` 和 `tokenizer.json` 可从上述 HuggingFace 仓库下载。

交互设计参考 [Transformer Explainer](https://arxiv.org/abs/2408.04619)。
