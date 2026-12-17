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
- KV Cache 自动扫参脚本：遍历 `max_new_tokens` 与 `use_cache`，输出 CSV 与折线图
- FastAPI 推理服务封装：提供 `/health`、`/generate`、`/generate_stream` 接口

## 运行方式

```bash
# 预训练
python trainer/train_pretrain.py

# 本地推理脚本
python eval.py

# KV Cache 实验测试
python experiment_test.py

# KV Cache 自动扫参实验
python experiments/run_small_exp.py
```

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

**面试题目**
- KV Cache 原理：自回归生成时，每生成一个新 token，Q 是新算的，但历史 token 的 K/V 不变；缓存历史 K/V，避免每一步重新对全序列做线性投影和注意力重算。
    Q:自回归是啥？
    A:自回归 = 一个一个往后面蹦词。输出依赖前面已经生成的输出，这就是自回归。
- 为什么训练时不用 KV Cache：训练是并行输入全序列，要一次性对所有位置算 Loss，且需要反向传播完整计算图；Cache 是为逐 token 推理省重复计算设计的。
    Q:“反向传播完整计算图”是什么意思？
    A:训练时不是只算一步，而是：
        一次性把整句话所有 token 并行送进模型；
        每个位置都算出预测；
        跟真实标签比较，算总 Loss；
        反向传播：从 Loss 往回推，算出每个参数（权重）的梯度，再用优化器更新。
    PyTorch 为了能反向传播，会把前向过程每一步运算都记录下来，形成一张计算图（谁依赖谁）。
    缓存历史 K/V 是为了“推理时省重复计算”，但训练需要整条序列并行计算 + 保留完整依赖关系做梯度反传。
    如果把历史结果缓存起来截断依赖，计算图就断了，梯度算不对。所以训练不用 KV Cache。
    一句话：KV Cache 是推理加速技巧，训练要全序列并行、要反传梯度，不能用。
- 为什么短序列小模型 CPU 上 cache 反而慢：
    torch.cat([past_k, new_k]) 每步分配新内存并拷贝；
    小矩阵算力不是瓶颈，内存搬运/框架调度占比高；
    短序列重算成本本来就低，缓存管理开销反超。
- 怎样改进：
    预分配 KV Cache 或使用 DynamicCache 避免反复 cat；
    测更长生成、更大模型或 GPU；
    用 torch.inference_mode() 减少开销；
    记录 GPU 显存和延迟一起对比。
    Q:“用 torch.inference_mode() 减少开销”是什么意思？
    A:它是 PyTorch 专门给纯推理用的上下文管理器，比 torch.no_grad() 更狠、更省开销：
        with torch.inference_mode():
        output = model.generate(...)
    no_grad()：关闭梯度记录，但张量还是“普通张量”。
    inference_mode()：更进一步，连版本计数、部分 autograd 元数据都不维护，内存更省、速度更快，专门用于不训练、只推理的场景。
    注意：inference_mode 里产生的张量不能拿去做需要梯度的训练计算；纯测速/生成随便用。
    Q:“记录 GPU 显存和延迟一起对比”是什么？
    A:测推理性能不能只看“耗时”，还要看“显存占用”：
        延迟：生成这些 token 花了多少秒/毫秒。
        GPU 显存：推理过程中峰值占用了多少 MB/GB。
    因为有 KV Cache 时，显存占用会随序列变长增加；如果显存爆了，再快也没用。面试说“一起对比”就是：
    “我不仅记录生成耗时，还记录峰值显存，综合看 KV Cache 在不同序列长度下的延迟和显存权衡。”
    在你 CPU 环境里可以说：记录耗时、进程内存（RSS）也可以；有 GPU 时用 torch.cuda.max_memory_allocated() 看峰值显存。
- 面试话术：
    “我搭建了轻量级自动实验流水线：遍历 max_new_tokens=[10,30,100] 与 use_cache=True/False，重复计时并写入 CSV、画折线图。
    实测在 CPU + 极小模型的短序列下，开启缓存因 torch.cat 内存拼接开销反而没有加速甚至略慢；我据此分析出缓存收益取决于序列长度、模型规模和算子内存开销，而不是无条件加速。”

## 推理 API（FastAPI）

启动：
```bash
python -m uvicorn app.fastapi_server:app --host 127.0.0.1 --port 8000
```

健康检查：
```bash
curl.exe http://127.0.0.1:8000/health
```

生成接口：
```bash
curl.exe -X POST "http://127.0.0.1:8000/generate" ^
  -H "Content-Type: application/json" ^
  -d "{\"prompt\":\"你好\",\"max_new_tokens\":10,\"temperature\":0.85,\"top_p\":0.85}"
```

返回字段：
- `prompt`：输入提示词
- `generated_text`：新生成文本
- `params`：本次使用的采样参数
- `note`：当前权重状态说明

Swagger UI：`http://127.0.0.1:8000/docs`

> 说明：当前仓库未包含训练完成的 `.pth` 权重时，模型为随机初始化，输出可能无意义，但接口链路、参数校验与流式返回均已打通。若 `out/pretrain_512.pth` 存在，服务启动时会自动加载。

**面试题目与核心概念**

- FastAPI 是什么？
Python Web 框架，基于类型注解 + Pydantic 自动做请求校验、自动生成 /docs Swagger 文档，写接口快。

- uvicorn 是什么？
ASGI 服务器，负责真正监听端口、收发 HTTP 请求，把请求交给 FastAPI 应用。

- 为什么路由用 def 而不是 async def？
CPU 推理是阻塞重计算。async def 里直接跑会阻塞事件循环；普通 def 会被 FastAPI 丢进线程池，避免服务卡死。真正做高并发 GPU 推理时，再考虑异步队列、批处理或专用推理服务器（vLLM/TGI）。

- 模型为什么全局只加载一次？
每个请求都重新构造模型会极慢且爆内存；启动时加载一次，请求里复用。

- 参数怎么传进生成？
prompt 分词成 input_ids；max_new_tokens 控制生成长度；do_sample=True 时传 temperature 和 top_p，False 时用贪心不传采样参数。

- 流式怎么实现？
TextIteratorStreamer 在后台线程跑 generate，主线程从 streamer 迭代取文本块，通过 StreamingResponse 分块返回。

- 为什么当前输出乱码？
没有训练好的权重，模型随机初始化；接口、校验、生成、解码链路已跑通。

- 面试话术：
“我把本地推理脚本封装成 FastAPI 服务，启动时加载一次模型与分词器，提供 /generate 同步接口与 /generate_stream 流式接口，支持 prompt、max_new_tokens、temperature、top_p 参数校验；用 uvicorn 启动，Swagger 和 curl 都验证过。考虑 CPU 推理阻塞，路由用同步 def 交由线程池执行，避免阻塞事件循环。”

## 后续计划
- ReAct + Tool Calling 最小循环
- 最小 RAG demo