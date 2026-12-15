# MokioMind-myself

基于开源教学项目 MiniMind 的精简实践仓库：聚焦 Decoder-only LLM 底层实现、CPU 预训练闭环、KV Cache 性能实验与轻量推理封装。

## 项目目标
- 手写/精读 Transformer 核心组件：RMSNorm、RoPE、GQA、Attention、SwiGLU
- 跑通从数据加载到预训练、推理的完整流程
- 用实验记录与分析推理性能

## 已实现功能
- Tokenizer 训练与加载（BPE + ByteLevel）
- 预训练数据集处理，兼容 `{"text":...}` 与 `{"conversations":...}` 格式
- CPU 环境跑通 Pretrain 闭环：Loss 从 9.x 下降到 5.87
- KV Cache 性能对比实验：短序列下开启 cache 反而变慢，分析为 `torch.cat` 内存搬运开销
- 推理脚本 `eval.py`：采样生成、chat_template 渲染

## 运行方式
python trainer/train_pretrain.py
python eval.py
python experiment_test.py

## 实验记录
| 配置 | 耗时 | 说明 |
|---|---|---|
| use_cache=True, max_new_tokens=30 | 0.25s | 短序列，cache 拼接开销占优 |
| use_cache=False, max_new_tokens=30 | 0.22s | 重算开销更低 |

## 后续计划
- FastAPI 封装 /generate
- ReAct + Tool Calling 最小循环
- 最小 RAG demo