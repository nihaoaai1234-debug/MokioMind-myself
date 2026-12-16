import os
import sys
import csv
import time
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 让从 experiments/ 目录运行时也能 import 到根目录的 model
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT)

from model.model import MokioMindConfig, MokioMindForCausalLM


def build_model():
    torch.manual_seed(42)
    config = MokioMindConfig(
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    model = MokioMindForCausalLM(config)
    model.eval()
    model.to("cpu")
    return model, config


def run_once(model, config, input_ids, max_new_tokens, use_cache):
    start = time.perf_counter()
    with torch.no_grad():
        _ = model.generate(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            use_cache=use_cache,
            do_sample=False,
        )
    return time.perf_counter() - start


def main():
    os.makedirs(os.path.join(ROOT, "experiments"), exist_ok=True)
    model, config = build_model()

    # 伪造一段输入 token，长度 10
    input_ids = torch.randint(0, config.vocab_size, (1, 10))

    max_new_tokens_list = [10, 30, 100]
    cache_options = [True, False]
    repeats = 3

    results = []

    print("开始自动扫参实验：max_new_tokens × use_cache")
    for max_new in max_new_tokens_list:
        for use_cache in cache_options:
            times = []
            # 先预热一次，减少首次初始化抖动
            _ = run_once(model, config, input_ids, 5, use_cache)
            for _ in range(repeats):
                elapsed = run_once(model, config, input_ids, max_new, use_cache)
                times.append(elapsed)
            avg_time = sum(times) / len(times)
            results.append({
                "max_new_tokens": max_new,
                "use_cache": use_cache,
                "avg_time_sec": round(avg_time, 4),
            })
            print(f"max_new_tokens={max_new:3d}, use_cache={str(use_cache):5s}, avg={avg_time:.4f}s")

    # 写 CSV
    csv_path = os.path.join(ROOT, "experiments", "exp_results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["max_new_tokens", "use_cache", "avg_time_sec"])
        writer.writeheader()
        writer.writerows(results)
    print(f"CSV 已保存: {csv_path}")

    # 画折线图
    cache_true = [r["avg_time_sec"] for r in results if r["use_cache"] is True]
    cache_false = [r["avg_time_sec"] for r in results if r["use_cache"] is False]

    plt.figure(figsize=(7, 4))
    plt.plot(max_new_tokens_list, cache_true, marker="o", label="use_cache=True")
    plt.plot(max_new_tokens_list, cache_false, marker="s", label="use_cache=False")
    plt.xlabel("max_new_tokens")
    plt.ylabel("avg time (sec)")
    plt.title("KV Cache vs No Cache inference time (CPU, small model)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()

    plot_path = os.path.join(ROOT, "experiments", "plot.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"图已保存: {plot_path}")


if __name__ == "__main__":
    main()