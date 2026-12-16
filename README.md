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

### KV Cache 自动扫参实验（CPU + 极小模型）

**实验配置**
- 模型：`hidden_size=128`，`num_hidden_layers=2`，`num_attention_heads=4`，`num_key_value_heads=2`
- 环境：CPU（无 NVIDIA GPU）
- 输入长度：10 tokens
- 变量：`max_new_tokens ∈ [10, 30, 100]`，`use_cache ∈ [True, False]`
- 每组预热 1 次，重复计时 3 次取平均
- 脚本：`python experiments/run_small_exp.py`

**实验结果**

| max_new_tokens | use_cache=True 耗时(s) | use_cache=False 耗时(s) | 对比 |
|---:|---:|---:|---|
| 10 | 0.0662 | 0.0753 | Cache 略快 |
| 30 | 0.1878 | 0.1621 | Cache 反常变慢 |
| 100 | 0.5427 | 0.6693 | Cache 明显更快（约提速 23.3%） |

**结果分析**
- 在极小模型 + CPU 的短/中等序列场景下，KV Cache 的收益并不单调：`max_new_tokens=10` 时开启缓存略快，但 `max_new_tokens=30` 时开启缓存反而更慢。
- 反常原因主要是：模型计算量很小，每步 `torch.cat` 拼接历史 K/V 的内存分配与拷贝开销占比高，甚至超过省下的重算成本；同时 CPU 调度与计时抖动也会影响短任务。
- 当 `max_new_tokens=100` 时，关闭缓存需要每步重复计算越来越长的历史序列，累积重算开销超过缓存拼接开销，KV Cache 开始体现明显加速。
- 结论：KV Cache 的收益依赖序列长度、模型规模、硬件与缓存实现方式（如是否预分配/是否频繁 `torch.cat`）；短序列小模型需实测，不能默认加速。

**实验产物**
- `experiments/run_small_exp.py`
- `experiments/exp_results.csv`
- `experiments/plot.png`

## 后续计划
- FastAPI 封装 /generate
- ReAct + Tool Calling 最小循环
- 最小 RAG demo

用于检测exp-kvcache-sweep分支