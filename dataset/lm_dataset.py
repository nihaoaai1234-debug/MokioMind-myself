from torch.utils.data import Dataset
import torch
import os
import random
from datasets import load_dataset

# 禁用 HuggingFace tokenizer 的多进程并行，避免在 DataLoader 多进程环境中产生死锁
os.environ["TOKENIZERS_PARALLELISM"] = "false"




class PretrainDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_length=512):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # ==========================================
        # 阶段一：备菜准备
        # ==========================================
        # 用 HuggingFace 的 datasets 库加载 JSONL 文件。
        # 好处是“惰性加载”：它只建个索引，不会把几个 G 的数据全塞进内存，点外卖一样，点哪条拿哪条。
        self.samples = load_dataset("json", data_files=data_path, split="train")

    def __len__(self):
        # PyTorch 强制要求：告诉系统一共有多少条数据
        return len(self.samples)


    def __getitem__(self, index):
        # ==========================================
        # 阶段二：洗菜切菜流水线
        # ==========================================
        # 1. 拿原料：抽出第 index 条数据
        sample = self.samples[index]

        # 【新增】兼容两种数据格式
        if "text" in sample:
            raw_text = sample["text"]
        elif "conversations" in sample:
            contents = [item.get('content', '') for item in sample['conversations']]
            raw_text = "\n".join(contents)
        else:
            raw_text = ""



        # 2. 切块（Tokenize）
        # add_special_tokens=False：不让分词器自己瞎加特殊符号，咱们手动加。
        # max_length=self.max_length - 2：为什么要减 2？因为马上要在头和尾加 BOS 和 EOS，得给它们留出两个座位。
        # truncation=True：如果文本太长，直接一刀切断。
        tokens = self.tokenizer(
            str(raw_text),
            add_special_tokens=False,
            max_length=self.max_length - 2,
            truncation=True,
        ).input_ids
        #.input_ids自动取出来

        # 3. 盖公章（BOS 和 EOS）
        # BOS（Begin of Sequence）：起跑线，让模型知道要开始干活了。
        # EOS（End of Sequence）：终点线，让模型知道话讲完了。
        tokens = [self.tokenizer.bos_token_id] + tokens + [self.tokenizer.eos_token_id]

        # 4. 塞泡沫（PAD 补齐）
        # 因为一个 Batch 里的句子长短不一，显卡没法处理长短不齐的矩阵，必须全部补齐到 max_length。
        # PAD（Padding）就是用来凑数的填充物。
        input_ids = tokens + [self.tokenizer.pad_token_id] * (
            self.max_length - len(tokens)
        )
        # 把 Python 列表变成 PyTorch 的整数张量。
        input_ids = torch.tensor(input_ids, dtype=torch.long)

        # 5. 复制配方（生成 labels）
        # 预训练是“文字接龙”，预测下一个词。所以标准答案 labels 最开始和输入 input_ids 长得一模一样。
        # （错位是在模型内部计算的，也就是我们上节课学的 shift_logits 和 shift_labels）
        labels = input_ids.clone()

        # 6. 抹除废话（-100）
        # 刚才我们用 PAD（泡沫）填补了长度。但算损失（Loss）的时候，不能拿泡沫当标准答案去惩罚模型。
        # PyTorch 的 CrossEntropyLoss 有一个潜规则：只要看到 -100，就直接无视。
        # 所以把 labels 里所有 PAD 的位置改成 -100。
        labels[input_ids == self.tokenizer.pad_token_id] = -100

        # 7. 配门禁卡（attention_mask）
        # 生成一个由 0 和 1 组成的张量。
        # 如果 input_ids 不是 PAD（是真菜），就是 True（1）；
        # 如果是 PAD（是泡沫），就是 False（0）。
        # 这个传给 Attention 层，告诉它：“泡沫不许看，别把泡沫的信息混进注意力里”。
        attention_mask = (input_ids != self.tokenizer.pad_token_id).long()
        
        # 把切好的菜交出去！
        return input_ids, labels, attention_mask
    '''
    🗺️ PretrainDataset 后厨大纲
    🎯 第一部分：备菜准备（__init__ 和 __len__）
    引入菜谱：用 HuggingFace 的 load_dataset 把 JSONL 文件加载进来（惰性加载，不占内存）。
    记住规矩：把分词器（tokenizer）和最大长度（max_length）存好。
    报个数量：告诉 PyTorch 这口锅里一共有多少条数据。

    🎯 第二部分：洗菜切菜流水线（__getitem__）
    拿原料：从数据里抽出一条文本。
    切块（Tokenize）：把文本变成数字 ID，留出首尾各 1 个位置。
    盖公章（BOS/EOS）：在最前面加“开始”标记，最后面加“结束”标记。
    塞泡沫（PAD）：如果不够长，拿“填充物”补齐到最大长度。
    复制配方（labels）：把刚才切好的数字原样复制一份作为标准答案。
    抹除废话（-100）：把补齐用的“泡沫”在标准答案里标记为 -100（告诉模型算分的时候别管这些）。
    配门禁卡（Mask）：生成掩码，告诉模型哪些是真菜，哪些是泡沫。
    '''