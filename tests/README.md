# 验证方法

在仓库根目录运行：

```text
python -m unittest discover -s tests -p test_serve.py -v
node tests/computation-lessons.mjs
node --test tests/model-download.mjs
```

第一项不需要模型权重；第二项需先准备 `qwen2.5/q8-v1/`，使用项目真实权重核对计算画面、GQA 聚合、SwiGLU、残差、采样、回放和下一轮位置衔接。

第三项不需要模型权重，使用模拟网络与缓存验证断流重试、断点恢复、校验和损坏处理、慢连接、无缓存场景及最多两个并发下载。
