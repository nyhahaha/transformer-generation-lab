# Transformer 生成实验室 · 圣诞生成工坊

用一个固定问题「你叫什么名字」，在浏览器里逐步探索 Qwen2.5 的生成过程。本版加入圣诞手帐皮肤：奶油纸纹、酒红与松绿配色、SVG 贴纸、斜贴便签、胶带与纸张叠放。输入与采样栏以下沿边饰为主：象牙白与香槟金缎带交织，两端点缀手绘冬青叶、红浆果、松枝与雪花，柔和投影呈现纸面上的叠放层次。

![圣诞生成工坊界面](docs/christmas-preview.png)

## 界面与交互

- **单屏工作台**：左侧选步骤，中间查看图解与讲解，右侧控制生成与采样；底部固定“上一步 / 下一步”和下一步提示。
- **两种视图**：“逐步探索”和“全局推理图”在同一区域切换；点击推理图中的阶段可进入对应步骤。
- **聚焦当前计算**：分词演示按 UTF-8、BPE 合并和查词表分别展示，减少累积内容造成的滚动。完整矩阵仍可展开。
- **小屏适配**：步骤导航横向排列，生成与采样设置在弹窗中呈现；较长内容在工作区内滚动，底部操作保持可见。
- **按需加载模型**：打开页面自动读取分词器，可先体验真实分词；点击“加载 Qwen2.5”后再读取约 496 MB 权重并执行真实推理。

贴纸资源均在本地 `assets/` 中，无需外部图片服务。装饰不拦截点击，动画遵循系统的减少动态效果偏好。

用「你叫什么名字」观察阿里云 **Qwen2.5-0.5B-Instruct** 如何把问题套进聊天模板、经 24 层解码器（RMSNorm / RoPE / GQA / SwiGLU）、全词表打分与采样，逐步生成回答。每层的 14 个查询头、2 个 KV 头和 896 维中间表示均可检查。输入固定为「你叫什么名字」，套用 Qwen 聊天模板后逐 token 生成中文回答。

## 在线访问

[打开在线实验](https://nyhahaha.github.io/transformer-generation-lab/)。合并到 `main` 后，GitHub Actions 自动下载并量化千问权重，再发布到 GitHub Pages。模型权重不提交到 Git 仓库。

首次访问需下载约 496 MB 权重。下载按 1 MiB 分段进行，总并发限制为 2；网络中断或暂时的服务错误会自动重试，单个请求最多尝试 4 次。超时按连续 60 秒没有收到数据计算，持续传输的慢连接不会因下载总时长被中止。浏览器允许缓存时，每个完成的分段都会保存；重新加载或刷新页面后可以复用，完整权重仍按清单做 SHA-256 校验。失败提示包含具体文件、字节范围和原因。

## 本地运行

从 GitHub 下载源码后，需先准备 `qwen2.5/q8-v1/` 下的模型权重；源码仓库不包含约 496 MB 的权重文件。安装 NumPy，从下文模型来源下载 `model.safetensors`，然后运行 `python pack_qwen.py /path/to/model.safetensors qwen2.5/q8-v1`。

在 Windows 双击 `Start-Qwen.cmd`，或在 Python 3 环境里运行 `python serve.py --open`。浏览器会打开本机页面。使用时保持终端开着，关掉终端即可停止服务。请通过本地 HTTP 地址访问，不要直接双击 `index.html`。源码包含分词器，但不包含模型权重；未准备权重时，分词演示与结构预览仍可使用，真实推理需要先完成上面的权重准备。

修改页面结构 `page.html`、基础样式 `style.css` 或圣诞主题 `christmas.css` 后运行 `node build.mjs`，再刷新网页。构建会把两份样式合并到 `index.html`。标签切换、弹窗与键盘交互在 `workspace.js`，前三步动画在 `lesson.js`，BPE 分词在 `qwen2-tokenizer.js`，前向计算在 `qwen2-runtime.js`。仓库包含生成好的 `index.html`，运行界面需要 Python 3 和支持 Web Workers 的现代浏览器；重新构建另需 Node.js。

## 项目结构

| 文件 / 目录 | 用途 |
| --- | --- |
| `page.html` / `index.html` | 页面模板 / 构建后的入口 |
| `style.css` / `christmas.css` | 基础样式 / 圣诞皮肤 |
| `assets/` | 圣诞 SVG 贴纸、冬青缎带下沿边框及手机端边框 |
| `workspace.js` / `app.js` | 工作台交互 / 实验状态与生成控制 |
| `flow.js` | 全局推理图 |
| `lesson.js` / `computation-lesson.js` | 分词与逐步计算图解 |
| `.github/workflows/` | 测试、权重准备与 GitHub Pages 发布 |

第 4–12 页的逐步计算演示在 `computation-lesson.js`，页面保留 token、层、头和生成轮次的对应关系。完整矩阵可在详情中展开。启动器会依次检查 8765、随机端口和 IPv6 回环地址；使用自检成功后自动打开的实际地址。遇到连接问题可查看本地 `qwen-server.log`，该日志不上传。

## 验证

`node build.mjs` 生成页面；`node --test tests/model-download.mjs` 验证下载中断重试、分段缓存恢复、缓存损坏、超时和并发上限，不需要下载真实模型；`python -m unittest discover -s tests -p test_serve.py -v` 验证服务启动和地址切换。准备模型权重后，可运行 `node tests/computation-lessons.mjs`，验证真实权重下的子步骤数值与生成回放流程。

## 权重来源

权重来自 [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)（Qwen2ForCausalLM，BF16）。浏览器版线性权重和词嵌入做逐行对称 INT8 量化，归一化与偏差保留 FP32；输出投影与词嵌入共享权重（tied embedding）。权重清单包含每个分片的 SHA‑256。

使用 Python 3.11+ 和 NumPy，运行 `python pack_qwen.py /path/to/model.safetensors qwen2.5/q8-v1` 可以重打包权重。`model.safetensors` 和 `tokenizer.json` 可从上述 HuggingFace 仓库下载。

交互设计参考 [Transformer Explainer](https://arxiv.org/abs/2408.04619)。
