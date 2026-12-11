# 从零看懂 AI · 机器学习与神经网络

从同一个问题 **「你叫什么名字」** 出发，用十关交互科普，解释文字怎样变成数值、数值怎样经过神经网络、候选 token 怎样拼成回答。每一关同时说明 **怎么算、画面发生了什么、这在实际任务里意味着什么**，再用每关 3 道小题检查理解。课程沿用原有圣诞工作台：顶部输入与采样栏、左侧流程、中间图解和黄色便签、右侧生成控制台的横向排列保持原版。学习内容随题目、答题反馈和展开的计算自然增高，由中间整栏独立滚动阅读；顶部和两侧保持位置不动。

[初步探索 · 零基础课程](https://nyhahaha.github.io/transformer-generation-lab/) · [真实大模型沉浸探索 · 真实千问](https://nyhahaha.github.io/transformer-generation-lab/transformer.html)

网站分为两个部分，顶部固定保留 **初步探索 / 真实大模型沉浸探索** 双入口，并高亮当前模式。初步探索使用可计算的小网络和十关、共 30 道小测；真实大模型沉浸探索加载真实 Qwen，逐步查看 Transformer 推理，并在 12 个推理步骤各设置 2 道随堂题，共 24 题；随堂题不限制自由探索。进入千问实验后，点击顶部“初步探索”即可返回课程，已答对的关卡进度仍保存在同一浏览器中。

![可点击的神经网络：输入、隐藏层与输出候选](docs/learning-preview.png)

## 十关学习路线

| 关卡 | 动手操作 | 需要理解的含义 |
| --- | --- | --- |
| AI 在做什么 | 沿输入到输出的路线逐步查看 | 训练与推理不同，AI、机器学习与神经网络是包含关系 |
| 文字先变成编号 | 点 token，查看文字、字节与词表 ID | 编号是索引，不是重要性分数 |
| 编号换成一组数 | 查看嵌入表与逐列平均 | 向量使 token 参与运算，单个坐标不能随意命名为某种词义 |
| 打开一个神经元 | 修改一条连线的权重 | 权重改变当前节点的输入贡献，偏置移动计算基准 |
| 节点连成层 | 逐层传递、点节点、开关激活 | 前一层的输出成为后一层输入，非线性改变可表达的关系 |
| 分数变成候选概率 | 比较 logits、概率与温度 | 模型倾向不等于事实正确率；正温度不改变贪心排序 |
| 一句回答怎样长出来 | 逐 token 生成，直到结束 | 生成结果追加到上下文，改变下一轮的计算 |
| 权重是怎样学来的 | 从随机参数训练，观察损失、梯度和参数更新 | 误差经求导指导参数微调，而不是把答案倒着输入 |
| 算出了答案，就算懂了吗 | 交换 token 顺序，比较平均向量 | 表示会丢失信息；单条问答训练成功不代表通用能力 |
| 从小网络走向真实大模型 | 复述全流程，进入 Qwen | 共同的下一 token 循环，不同的模型规模与结构 |

右侧生成控制台在所有关卡都可操作；先生成 token，再查看各轮的实际输入、输出与生成时概率，也可重新生成。选择轮次或点击已生成 token，会在中间原有图解区显示该轮的上下文、向量平均、完整节点网络及选出的 token；回放使用生成时保存的参数、温度和计算结果，后续调参不会改写历史。可点节点展开计算，或返回本关图解。课程答题解锁规则独立保留。

题目答错可重试，并有具体解释；新关卡需完成本关 3 题才解锁下一关，旧版本已解锁的关卡继续保留，可补做新增练习。每次答对都会轮换出现 Good!、Perfect!、Amazing!、Unbelievable! 鼓励词与星星动画。开启减少动态效果时，保留鼓励词并停用动画。进度只保存在当前浏览器，不上传答题记录。支持回看已解锁的关卡、键盘操作节点与标签、减少动态效果偏好。黄色便签内切换说明视角，当前关卡的题目与选项始终显示在同一便签中；切换轮次不会替换题目或重置答题反馈。内容完整展开，“上一步 / 下一步”位于本关内容末尾，需将中间栏滚到底部才会看到；标题、图解、题目和底部操作使用同一个滚动区域。图解在左、便签在右的桌面排列不变；窄屏沿用原来的上下排列与生成设置弹窗。节点图可以放大，并展开每条输入连线的实际乘积。

## 教学模型确实在计算什么

- 固定问题切成 `你 / 叫 / 什么 / 名字`，采用本课自定义小词表和固定的 3 维嵌入表。
- 对当前上下文的嵌入逐列平均，得到 3 个输入坐标。随后通过 **3 → 6 → 5** 的全连接网络：6 个 Sigmoid 隐藏节点、5 个输出分数，再做 Softmax。
- 候选 token 为 `我 / 是 / 小知 / 。 / <结束>`。贪心选取一个，追加到上下文后重新计算。默认参数能逐轮生成 **「我是小知。」**，不是按顺序播放字幕。
- 页面初始化时，以固定随机种子训练 6000 步，得到可探索的演示参数。训练关卡使用独立的随机初始化模型，供读者观察真实学习过程。
- 训练集有 5 条“上下文 → 下一 token”样本。用平均交叉熵损失、反向传播和全批量梯度下降，更新两层的 59 个权重与偏置。嵌入表在本课固定。

这是一个用于解释机制的小模型：简单平均丢失语序，固定词表和单条问答也不构成通用聊天能力。页面中直接说明这些简化。隐藏节点的数值、预测概率、损失与梯度均由 `learning-engine.js` 计算；可见数值按说明取近似值。

## 本地运行与构建

源码包含生成好的页面，可直接在 Python 3 环境运行：

```sh
python serve.py --open
```

Windows 也可双击 `Start-Qwen.cmd`。保持终端开着，通过打开的本地 HTTP 地址访问，不要直接双击 HTML 文件。**零基础课程无需安装模型依赖，也无需下载大模型权重。**

修改课程或界面后，使用 Node.js 重新构建：

```sh
node build.mjs
```

构建生成 `index.html`（零基础课程）、同内容的 `course.html`，以及 `transformer.html`（原有真实 Qwen 实验）。两个模式使用同一套原版页面骨架、`style.css` 与 `christmas.css`；`learning.css` 只补充教学图解的局部样式。样式内联，JavaScript 模块与 SVG 资源保持相对路径。圣诞纸张、贴纸、冬青与金白缎带下沿边饰继续保留。

## 真实 Qwen 实验

进阶页固定输入同样的「你叫什么名字」，使用 Qwen2.5-0.5B-Instruct 的真实分词器与浏览器推理。可检查 24 层解码器中的 RMSNorm、RoPE、GQA、SwiGLU、输出概率及生成轮次。它的回答由自身权重与生成策略决定，不必是教学模型的「我是小知」。

分词器自动读取；点击“加载 Qwen2.5”才开始读取约 496 MB 的 INT8 权重。下载支持分段、重试、缓存恢复与 SHA-256 校验，推理通过后台线程执行。

源码不包含模型权重。需要在本地体验真实推理时，安装 NumPy，准备 `model.safetensors`，然后运行：

```sh
python pack_qwen.py /path/to/model.safetensors qwen2.5/q8-v1
```

缺少权重不影响零基础课程与进阶页的分词、结构预览。启动器会检查可用回环地址与端口；日志 `qwen-server.log` 只保存在本地。

## 项目结构

| 文件 | 用途 |
| --- | --- |
| `learn.html` / `learning.css` | 沿用原版工作台的课程模板 / 局部图解样式 |
| `learning-lessons.js` | 十关原创解释、操作指引、边界说明与题目 |
| `learning-engine.js` | 小网络前向计算、Softmax、梯度、训练与生成 |
| `learning.js` | SVG 节点图、交互、进度、答题与课程控制 |
| `page.html` / `style.css` / `christmas.css` | 真实 Qwen 页模板、基础样式与圣诞皮肤 |
| `app.js` / `workspace.js` / `flow.js` | 真实模型实验、视图切换与全局推理图 |
| `lesson.js` / `computation-lesson.js` | 真实模型分词和逐步计算图解 |
| `assets/` | 本地 SVG 贴纸与冬青缎带边饰 |
| `build.mjs` | 生成课程、原版 Qwen 页与带内容版本号的启动模块 |
| `.github/workflows/pages.yml` | 测试、准备真实权重并发布 GitHub Pages |

## 验证与部署

```sh
node --test tests/learning-engine.mjs tests/model-download.mjs
python -m unittest discover -s tests -p test_serve.py -v
```

小网络测试验证 Softmax 数值稳定性、上下文向量、全部参数的反向传播梯度与数值差分一致性，以及训练后包含结束标记的完整问答生成。浏览器另验证十关解锁、答错反馈、权重修改、激活切换、温度、逐 token 生成、训练损失、进度恢复、手机生成设置弹窗和放大节点图；另核对顶部输入栏和三栏主容器的坐标、宽高与原版一致。

准备真实权重后，可运行 `node tests/computation-lessons.mjs` 检查 Qwen 的中间值与回放。合并到 `main` 后，GitHub Actions 自动测试、构建、准备权重并发布课程、真实实验与全部资源；权重不提交进 Git。

## 内容参考

课程文字、题目与小模型为本项目独立编写。基础概念参考 Google 机器学习速成课程的 [神经网络](https://developers.google.com/machine-learning/crash-course/neural-networks)、[反向传播](https://developers.google.com/machine-learning/crash-course/neural-networks/backpropagation) 与 [分类](https://developers.google.com/machine-learning/crash-course/classification)。

## 权重来源

权重来自 [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)（Qwen2ForCausalLM，BF16）。浏览器版线性权重和词嵌入做逐行对称 INT8 量化，归一化与偏差保留 FP32；输出投影与词嵌入共享权重（tied embedding）。权重清单包含每个分片的 SHA‑256。

使用 Python 3.11+ 和 NumPy，运行 `python pack_qwen.py /path/to/model.safetensors qwen2.5/q8-v1` 可以重打包权重。`model.safetensors` 和 `tokenizer.json` 可从上述 HuggingFace 仓库下载。

交互设计参考 [Transformer Explainer](https://arxiv.org/abs/2408.04619)。
