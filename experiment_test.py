import torch
import time
import sys
import os

# 强行把当前根目录加入环境变量，防止找不到 model 文件夹
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 【修改点】导入你实际的 model.py 和类名
from model.model import MokioMindConfig, MokioMindForCausalLM

def main():
    print("正在初始化模型（使用极简配置，方便 CPU 运行）...")
    # 1. 配置一个超级小的模型，防止 CPU 跑崩
    config = MokioMindConfig(
        hidden_size=128,          
        num_hidden_layers=2,      
        num_attention_heads=4,    
        num_key_value_heads=2,    
        max_position_embeddings=256 
    )
    
    # 2. 实例化模型
    model = MokioMindForCausalLM(config)
    model.eval() # 切换到推理模式
    model.to('cpu') 
    
    # 3. 伪造一个输入序列 (1个批次，10个词的ID)
    input_ids = torch.randint(0, config.vocab_size, (1, 10))
    
    print("\n开始测试耗时（生成 30 个 Token）：")
    
    # 实验组：开启 KV Cache
    start_time = time.time()
    with torch.no_grad():
        output_with_cache = model.generate(
            input_ids=input_ids, 
            max_new_tokens=30, 
            use_cache=True,  
            do_sample=False 
        )
    time_with_cache = time.time() - start_time
    print(f"✅ 开启 KV Cache 耗时: {time_with_cache:.2f} 秒")
    
    # 对照组：关闭 KV Cache
    start_time = time.time()
    with torch.no_grad():
        output_without_cache = model.generate(
            input_ids=input_ids, 
            max_new_tokens=30, 
            use_cache=False, 
            do_sample=False
        )
    time_without_cache = time.time() - start_time
    print(f"❌ 关闭 KV Cache 耗时: {time_without_cache:.2f} 秒")
    
    # 计算加速比
    speedup = time_without_cache / time_with_cache
    print(f"\n🎉 实验结论：开启 KV Cache 后，推理速度提升了 {speedup:.2f} 倍！")

if __name__ == "__main__":
    main()