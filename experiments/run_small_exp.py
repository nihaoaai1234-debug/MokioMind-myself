import os
import sys
import csv
import time
import torch

# matplotlib 默认会弹窗口，在无界面/服务器/后台环境容易卡住。
# 用 "Agg" 后端表示：不弹窗，只负责把图保存成文件。
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# 【0. 路径准备】
# 当前文件在 experiments/run_small_exp.py
# abspath(__file__) -> 当前脚本绝对路径
# dirname 一次 -> experiments/
# dirname 两次 -> 项目根目录 MokioMind-myself/
# 加到 sys.path 后，下面才能 from model.model import ...
# ============================================================
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT)

from model.model import MokioMindConfig, MokioMindForCausalLM


# ============================================================
# 【1. build_model：造一个小模型】
# 为什么用极小模型？
# 因为你没有 NVIDIA GPU，CPU 跑大模型太慢；
# hidden_size=128、2 层足够跑通实验，也能看出 Cache 趋势。
# ============================================================
def build_model():
    # 固定随机种子：让每次跑出来的模型参数一致，实验更可复现
    torch.manual_seed(42)

    config = MokioMindConfig(
        hidden_size=128,               # 隐藏层维度，原版是 512，这里缩小
        num_hidden_layers=2,           # Transformer Block 层数
        num_attention_heads=4,         # Q 头数
        num_key_value_heads=2,         # K/V 头数（GQA：4 个 Q 共享 2 组 KV）
        max_position_embeddings=256,   # 最大位置长度
    )

    # 实例化完整模型（包含模型主体 + lm_head）
    model = MokioMindForCausalLM(config)

    # eval()：切到推理模式，关闭 dropout 等训练行为
    model.eval()

    # 你的电脑没有 NVIDIA 显卡，强制放 CPU
    model.to("cpu")

    # 返回模型和配置，后面生成随机输入要用 config.vocab_size
    return model, config


# ============================================================
# 【2. run_once：测一次 generate 的耗时】
# 输入：模型、配置、输入 token、生成长度、是否开 cache
# 输出：这次生成花了多少秒
# ============================================================
def run_once(model, config, input_ids, max_new_tokens, use_cache):
    # perf_counter 是高精度计时器，比 time.time() 更适合测短耗时
    start = time.perf_counter()

    # no_grad：只推理不算梯度，省内存也更快
    with torch.no_grad():
        # generate函数继承自 HuggingFace 的 GenerationMixin
        _ = model.generate(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            use_cache=use_cache,   # 实验变量：开/关 KV Cache
            do_sample=False,       # 贪心解码，避免随机采样影响计时
        )

    # 返回本次耗时（秒）
    return time.perf_counter() - start


# ============================================================
# 【3. main：自动扫参 + 存 CSV + 画图】
# ============================================================
def main():
    # 确保 experiments/ 目录存在，不存在就创建
    os.makedirs(os.path.join(ROOT, "experiments"), exist_ok=True)

    model, config = build_model()

    # 伪造一段输入 token：
    # batch=1，序列长度=10，ID 在 [0, vocab_size) 里随机取
    # 只是测性能，不需要真实语义文本
    input_ids = torch.randint(0, config.vocab_size, (1, 10))

    # 实验网格：3 个生成长度 × 2 种 cache 状态 = 6 组
    max_new_tokens_list = [10, 30, 100]
    cache_options = [True, False]

    # 每组重复测 3 次取平均，减少 CPU 调度抖动
    repeats = 3

    # 用来保存所有实验结果
    results = []

    print("开始自动扫参实验：max_new_tokens × use_cache")

    # 外层循环：生成长度
    for max_new in max_new_tokens_list:
        # 内层循环：开/关 cache
        for use_cache in cache_options:
            times = []

            # 预热一次：第一次调用可能有缓存初始化、算子编译等开销
            # 不算进正式结果，避免污染计时
            _ = run_once(model, config, input_ids, 5, use_cache)

            # 正式重复跑 repeats 次
            for _ in range(repeats):
                elapsed = run_once(model, config, input_ids, max_new, use_cache)
                times.append(elapsed)

            # 取平均耗时
            avg_time = sum(times) / len(times)

            # 存成字典，后面写 CSV 和画图都用这个结构
            results.append({
                "max_new_tokens": max_new,
                "use_cache": use_cache,
                "avg_time_sec": round(avg_time, 4),
            })

            print(
                # Python f-string 的格式化语法:f"{变量:格式说明}"
                # 按整数打印，至少占 3 个字符宽度，不够前面补空格（如 10）
                f"max_new_tokens={max_new:3d:3d}, "
                # 按字符串打印，至少占 5 个字符宽度，不够后面补空格（如 True）
                f"use_cache={str(use_cache):5s}, "
                # 按浮点数打印，保留 4 位小数（如 0.0662）
                f"avg={avg_time:.4f}s"
            )

    # ========================================================
    # 【4. 写 CSV】
    # ========================================================
    csv_path = os.path.join(ROOT, "experiments", "exp_results.csv")

    # newline="" 是写 CSV 的标准写法，防止 Windows 下多空行
    # with open(路径, 模式, 其他参数) as 文件对象:
    #      代码块
    # csv_path：要写入的文件路径
    # "w"：write 写模式，文件不存在就创建，存在就清空重写
    # newline=""：写 CSV 时的关键参数，防止 Windows 下每写一行多出一个空行（\r\n 问题）
    # encoding="utf-8"：用 UTF-8 编码写文件，避免中文乱码
    # as f：把打开的文件对象赋值给变量 f
    # with 的好处：代码块结束时自动关闭文件，即使中间报错也会关，不用手动 f.close()
    '''
    等价于:
        f = open(...)
        try:
            ...
        finally:
            f.close()
    '''
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            field
            names=["max_new_tokens", "use_cache", "avg_time_sec"],
        )
        writer.writeheader()      # 写表头
        writer.writerows(results) # 写 6 行数据

    print(f"CSV 已保存: {csv_path}")

    # ========================================================
    # 【5. 画折线图】
    # ========================================================
    # 从 results 里拆出两条线的数据
    cache_true = [r["avg_time_sec"] for r in results if r["use_cache"] is True]
    cache_false = [r["avg_time_sec"] for r in results if r["use_cache"] is False]

    plt.figure(figsize=(7, 4))

    # 横轴：max_new_tokens；纵轴：平均耗时
    plt.plot(max_new_tokens_list, cache_true, marker="o", label="use_cache=True")
    plt.plot(max_new_tokens_list, cache_false, marker="s", label="use_cache=False")

    plt.xlabel("max_new_tokens")
    plt.ylabel("avg time (sec)")
    plt.title("KV Cache vs No Cache inference time (CPU, small model)")
    plt.legend()                        # 显示图例
    plt.grid(True, linestyle="--", alpha=0.4)  # 虚线网格，方便读数
    plt.tight_layout()

    plot_path = os.path.join(ROOT, "experiments", "plot.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()

    print(f"图已保存: {plot_path}")


# 只有直接运行本文件才执行 main
if __name__ == "__main__":
    main()



'''
1.matplotlib.use("Agg")
表示不弹窗、后台渲染，只保存图片，适合服务器/脚本批量跑实验。

2.为什么先预热一次？
第一次 generate 可能包含缓存初始化、内存分配等开销；预热后计时更接近稳定推理耗时。

3.为什么 repeats=3 取平均？
CPU 计时受调度、频率波动影响大；多次平均比单次更稳。

4.为什么 do_sample=False？
用贪心解码避免随机采样，保证不同组之间对比公平，减少随机性干扰。

5.torch.no_grad()
只做推理，不构建反向传播图，省内存、更快。

6.你实际看到的结果不是“Cache 全程更慢”，而是：
max_new_tokens=10：Cache 略快
max_new_tokens=30：Cache 反常略慢（短/中序列 torch.cat 拼接与内存搬运开销）
max_new_tokens=100：Cache 明显更快
这正好说明：KV Cache 收益不是无条件的，要看序列长度、模型规模、硬件和缓存实现方式。
'''