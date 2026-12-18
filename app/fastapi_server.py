import os
import sys
import threading
from typing import Optional

import torch
import uvicorn
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, TextIteratorStreamer

'''
fastapi_server.py要掌握的是：

启动前只加载一次模型和 tokenizer。
定义了三个接口：/health、/generate、/generate_stream。
/generate 接收 prompt / max_new_tokens / temperature / top_p，调用 model.generate，把结果 decode 成文本返回 JSON。
用 uvicorn 启动，用 Swagger 或 Python urllib 测试过，返回 200。
能说出流式是 TextIteratorStreamer + StreamingResponse 实现的。

面试官问：“你这个接口怎么做的？”
你答：“我把本地推理脚本封装成 FastAPI 服务，启动时加载一次模型和分词器，用 Pydantic 校验 prompt 和采样参数，提供 /generate 和流式接口；
因为 CPU 推理是阻塞计算，路由用普通 def 交给线程池，避免阻塞事件循环；用 uvicorn 启动，通过 Swagger 和 Python 客户端调通返回 JSON。”
'''


# ============================================================
# 【1. 路径准备】
# 当前文件在 app/fastapi_server.py
# dirname 两次得到项目根目录，加入 sys.path 才能 import model
# ============================================================
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT)

from model.model import MokioMindConfig, MokioMindForCausalLM
from trainer.trainer_utils import setup_seed


# ============================================================
# 【2. 全局加载模型与分词器（只加载一次）】
# 不能在每次请求里重新建模型，否则又慢又吃内存
# ============================================================
setup_seed(2026)

TOKENIZER_DIR = os.path.join(ROOT, "model")

#启动前只加载一次模型和 tokenizer
#为什么不能写在 generate() 里面？
#每次请求都 MokioMindForCausalLM(config) + 分配内存 + 加载权重，又慢又吃内存。
#10 个请求同时来，就造 10 份模型，内存直接炸，服务卡死。
print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR)

print("Building model...")
config = MokioMindConfig(
    hidden_size=512,
    num_hidden_layers=8,
    use_moe=False,
    inference_rope_scaling=False,
)
model = MokioMindForCausalLM(config)

# 如果本地有预训练权重就加载；没有就保持随机初始化
ckp_path = os.path.join(ROOT, "out", "pretrain_512.pth")
if os.path.exists(ckp_path):
    print(f"Loading weights from {ckp_path} ...")
    state_dict = torch.load(ckp_path, map_location="cpu")
    model.load_state_dict(state_dict, strict=True)
else:
    print("No checkpoint found, using randomly initialized weights (for API pipeline demo).")

model.eval()
model.to("cpu")


# ============================================================
# 【3. 请求体定义】
# Pydantic 会自动校验类型和范围，不合法直接返回 422
# ============================================================
class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="输入提示词")
    max_new_tokens: int = Field(default=16, ge=1, le=512, description="最大生成长度")
    temperature: float = Field(default=0.85, gt=0.0, le=2.0, description="采样温度")
    top_p: float = Field(default=0.85, gt=0.0, le=1.0, description="核采样阈值")
    do_sample: bool = Field(default=True, description="True 采样；False 贪心")


# ============================================================
# 【4. FastAPI 应用与路由】
# ============================================================
app = FastAPI(title="MokioMind Inference API", version="1.0.0")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "device": "cpu",
        "checkpoint_loaded": os.path.exists(ckp_path),
    }


def _build_gen_kwargs(req: GenerateRequest, input_ids, attention_mask):
    kwargs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "max_new_tokens": req.max_new_tokens,
        "do_sample": req.do_sample,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    # 注意：do_sample=False 时不要传 temperature/top_p，避免 transformers 警告或冲突
    if req.do_sample:
        kwargs["temperature"] = req.temperature
        kwargs["top_p"] = req.top_p
    return kwargs


# 注意：这里用普通 def，不是 async def。
# 因为 CPU 推理是阻塞计算，FastAPI 会把同步 def 放到线程池执行，避免卡死事件循环。
@app.post("/generate")
def generate(req: GenerateRequest):
    inputs = tokenizer(req.prompt, return_tensors="pt")
    input_len = inputs["input_ids"].shape[1]

    gen_kwargs = _build_gen_kwargs(
        req,
        inputs["input_ids"],
        inputs.get("attention_mask"),
    )

    with torch.inference_mode():
        output_ids = model.generate(**gen_kwargs)

    new_ids = output_ids[0][input_len:]
    generated_text = tokenizer.decode(new_ids, skip_special_tokens=True)

    return {
        "prompt": req.prompt,
        "generated_text": generated_text,
        "params": {
            "max_new_tokens": req.max_new_tokens,
            "temperature": req.temperature,
            "top_p": req.top_p,
            "do_sample": req.do_sample,
        },
        "note": "当前若无 out/pretrain_512.pth，模型为随机初始化，输出可能无意义，但接口链路已通。",
    }


@app.post("/generate_stream")
def generate_stream(req: GenerateRequest):
    """
    可选流式接口：逐个 token 返回文本片段，Content-Type 为 text/plain。
    """
    inputs = tokenizer(req.prompt, return_tensors="pt")

    streamer = TextIteratorStreamer(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True,
    )

    gen_kwargs = _build_gen_kwargs(
        req,
        inputs["input_ids"],
        inputs.get("attention_mask"),
    )
    gen_kwargs["streamer"] = streamer

    def run_generate():
        with torch.inference_mode():
            model.generate(**gen_kwargs)

    thread = threading.Thread(target=run_generate)
    thread.start()

    def event_generator():
        for chunk in streamer:
            yield chunk
        thread.join()

    return StreamingResponse(event_generator(), media_type="text/plain")


# 允许直接 python app/fastapi_server.py 启动
if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)