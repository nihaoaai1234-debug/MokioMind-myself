from transformers import PretrainedConfig

#Config：是图纸，上面写着“我要盖 8 层楼、每层 512 平米、开 8 个窗户”。
#Model：是施工队。施工队拿着这张图纸，一层一层把楼盖出来。
#Weights（权重）：是楼盖好后，里面的家具摆设（通过训练得到的具体数值）。

#1.贯穿模型初始化:在 MiniMindModel 或 MiniMindForCausalLM 的 __init__ 里，第一步就是接收这个配置
'''
# 拿着图纸
def __init__(self, config: MokioMindConfig):
    super().__init__()
    # 照着图纸开始施工
    self.layers = nn.ModuleList([
        MiniMindBlock(config) for _ in range(config.num_hidden_layers)
    ])
'''

#2.模型保存与加载（HuggingFace 的规范）
'''
调用 model.save_pretrained("my_model") 时，这个 Config 会被自动转成 config.json 存进硬盘。
当别人（或者未来的你）用 from_pretrained("my_model") 加载时，系统会先读 config.json，自动把整个模型架构搭好，然后再把权重（Weights）填进去。
'''
class MokioMindConfig(PretrainedConfig):
    model_type = "mokiomind"

    def __init__(
        self,
        dropout: float = 0.0,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        hidden_act: str = "silu",
        hidden_size: int = 512,
        intermediate_size: int = None,
        max_position_embeddings: int = 32768,
        num_attention_heads: int = 8,
        num_hidden_layers: int = 8,
        num_key_value_heads: int = 2,
        vocab_size: int = 6400,
        rms_norm_eps: float = 1e-05,
        rope_theta: int = 1000000,
        inference_rope_scaling: bool = False,
        flash_attention: bool = True,
        ############ MoE ############
        use_moe: bool = False,
        num_experts_per_tok: int = 2,
        n_routed_experts: int = 4,
        n_shared_experts: int = 1,
        scoring_func: str = "softmax",
        aux_loss_alpha: float = 0.01,
        seq_aux: bool = True,
        norm_topk_prob: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.dropout = dropout
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.hidden_act = hidden_act
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.num_attention_heads = num_attention_heads
        self.num_hidden_layers = num_hidden_layers
        self.num_key_value_heads = num_key_value_heads
        self.vocab_size = vocab_size
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.inference_rope_scaling = inference_rope_scaling
        self.flash_attention = flash_attention
        self.use_moe = use_moe
        self.num_experts_per_tok = num_experts_per_tok
        self.n_routed_experts = n_routed_experts
        self.n_shared_experts = n_shared_experts
        self.seq_aux = seq_aux
        self.norm_topk_prob = norm_topk_prob
        self.aux_loss_alpha = aux_loss_alpha
        self.scoring_func = scoring_func

        self.rope_scaling = (
            {
                "beta_fast": 32,
                "beta_slow": 1,
                "factor": 16,
                "original_max_position_embeddings": 2048,
                "attention_factor": 1.0,
                "type": "yarn",
            }
            if self.inference_rope_scaling
            else None
        )


import torch
import math
import torch.nn as nn
from torch.nn import init
from typing import Optional, Tuple, List, Union
import torch.nn.functional as F
from transformers.activations import ACT2FN
from transformers import PreTrainedModel, GenerationMixin, PretrainedConfig
from transformers.modeling_outputs import CausalLMOutputWithPast


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        #初始化一个权重，让它作为一个参数可以被后续优化掉，torch.ones(dim)创建一个张量
        self.weight = nn.Parameter(torch.ones(dim))

    #简单的一个计算公式
    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
    #完整的计算公式，type_as(x)类型依然是原始类型
    def forward(self, x):
        return self.weight * self._norm(x.float()).type_as(x)

#输入:维度大小,最大长度,基础底数,YARN配置
#核心处理:根据YARN的算法(长文本外推技术),对ROPE的基础频率向量进行按段缩放
#输出:两个形状为[end,dim]的矩阵freqs_cos, freqs_sin,存放在内存中

#这个函数本质:提前生成位置编码大表的工具,生成好后存到模型中,后续训练Attention层根据位置去查这个表里算好的角度值
#干三件事:
# 1. 创建一个标准RoPE频率向量,算出0-32768每一个位置编码(也就是token),在模型的每一个维度上,需要旋转多少角度
# 2. 如果是超长文本，则根据YaRN配置调整频率向量(用YARN算法把某些维度的角度压缩一下),防止模型在长距离下"找不着北"(频率是每走一步转多少度即角速度,总角度=频率*位置)
# 3. 算出 cos 和 sin 值，拼成两个大矩阵[32768,模型维度],并返回
#Transformer模型里没有顺序概念,必须通过旋转给每个词强加位置信息.如果每次计算都要现计算三角函数则速度太慢.所以直接初始化时一次性把32K个位置的所有sin和cos值算好.后续模型训练,直接像查字典一样按位置取出来用

def precompute_freqs(
    dim: int,#维度,若是128,代表128个数字一组
    end: int = int(32 * 1024),#目标最大长度,准备给32k个词
    rope_base: float = 1e6,#齿轮底数,1e6是慢速大齿轮,让表能转得更久,望得更远
    rope_scaling: Optional[dict] = None,#处理超长文本时的参数
):

    # ==========================================
    # 【阶段一：基础班次】造 64 个转速不同的齿轮
    # ==========================================
    # 1. 初始化标准 RoPE 频率。
    # torch.arange(0, dim, 2) 生成 [0, 2, 4, ... dim-2]
    # 计算出的 freqs 就是标准的 1 / (rope_base ** (2i / d)),这是ROPE的核心公式
    # 算出来的结果是64个速度不断递减的齿轮(前面转的快后面转的慢)
    # attn_factor初始化为1.0，后面会根据YaRN配置调整,注意力温度系数
    freqs, attn_factor = (
        #切片语法[: 64] 的意思就是“取前 64 个元素”
        #torch.arange(0, dim, 2) 生成了 64 个数字（0, 2, 4...126）。加上这个切片求个安全保险。万一以后改代码把步长改成了 1，生成出 128 个数字，这个切片能强行把超出的部分砍掉。
        #(torch.arange(0, dim, 2)本身就已经是公式里的2i了
        1.0 / (rope_base ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim)),
        1.0,
    )

    # ==========================================
    # 【阶段二：开外挂】如果文本超长，怎么防止钟表转爆？
    # ==========================================
    if rope_scaling is not None:
        # 2. 从配置字典中提取 YaRN 的超参数
        # orig_max: 模型预训练时的原始最大长度（例如 Llama-2 是 2048 或 4096）
        # factor: 要扩展的倍数 s (比如从 2k 扩展到 32k，factor 就是 16)
        # beta_fast (对应论文中的 α): 高频边界，波长比例大于此值的维度不缩放
        # beta_slow (对应论文中的 β): 低频边界，波长比例小于此值的维度全量缩放
        # attn_factor: 注意力温度补偿，由于距离拉长导致注意力分布发散（变平缓），需要乘上一个系数让注意力重新“聚焦”
        orig_max, factor, beta_fast, beta_slow, attn_factor = (
            rope_scaling.get("original_max_position_embeddings", 2048),
            rope_scaling.get("factor", 16),
            rope_scaling.get("beta_fast", 32.0),
            rope_scaling.get("beta_slow", 1.0),
            rope_scaling.get("attention_factor", 1.0),
        )

        # 只有当要推断的长度大于原始训练长度也就是这里的2048时，才应用缩放
        if end / orig_max > 1.0:
            # 3.lambda是YaRN里的反解公式,正常ROPE是:给定齿轮编号->算出频率
            # inv_dim反过来:给定一个目标频率->算出这个频率对应的齿轮编号
            # 因为YARN需要我们规定:比某个频率快的齿轮(高频)不动,比某个频率慢的齿轮(低频)减速,时针减速才可能有更多的停止点才能不重叠
            # 所以需要知道具体第几个齿轮算是高频,第几个齿轮算是低频
            # 这就是根据freqs编号算出来的i
            inv_dim = lambda b: (dim * math.log(orig_max / (b * 2 * math.pi))) / (
                2 * math.log(rope_base)
            )

            # 4. 计算高频区和低频区的维度切分点
            # low: 不需要缩放的高频部分的最高索引
            # high: 需要完全缩放的低频部分的最低索引
            # max,min行防止数组越界报错
            low, high = (
                #math.floor 意思是向下取整,inv_dim(beta_fast) 算出来的可能是个带小数的数字（比如 5.7）
                #max(算出来的数, 0)：意思是，如果算出来的数小于 0，就强行让它等于 0（因为齿轮编号最小就是 0，不能是负数）
                max(math.floor(inv_dim(beta_fast)), 0),
                #math.ceil 意思是向上取整
                #min(算出来的数, dim // 2 - 1)
                #如果你算出来的数超过了齿轮的总数（比如一共 64 个，最大编号 63），就强行把它截断在 63，防止数组越界崩溃
                min(math.ceil(inv_dim(beta_slow)), dim // 2 - 1),
            )

            # 5. 计算混合因子 γ (Ramp)
            # 在 low 之前，ramp 为 0；在 high 之后，ramp 为 1；在 low 和 high 之间，线性过渡。
            # clamp 函数限制了数值只能在 [0, 1] 之间。
            ramp = torch.clamp(
                #torch.arange(dim // 2)：就是生成 [0, 1, 2, ..., 63] 的编号
                #把编号减去起点。比如起点 low=10，那编号 10 就变成 0，编号 11 变成 1
                #/ max(high - low, 0.001)：除以区间长度
                #max(..., 0.001) 是防止 high 和 low 碰巧相等导致除以 0 报错
                #device=freqs.device这涉及 PyTorch 的一个硬性规定：所有参与运算的张量，必须在同一个设备上（要么都在 CPU 内存里，要么都在 GPU 显存里）
                #如果你不写 device=freqs.device，就会发生“CPU 的张量”去减“GPU 的张量”，程序直接报错崩溃
                (torch.arange(dim // 2, device=freqs.device).float() - low)
                / max(high - low, 0.001),
                0,
                1,
                '''torch.clamp(..., 0, 1)：这是一个“上下限夹子”。
                如果齿轮编号小于 low，算出来是负数，夹子把它变成 0。
                如果齿轮编号大于 high，算出来是 1.5，夹子把它变成 1。
                中间的齿轮，算出来是 0.1, 0.2... 就保持原样。
                '''
            )

            # 6. 频率融合公式：f'(i) = f(i) * ((1-γ) + γ/s)
            # 当 ramp=0 时（高频）：系数为 1，保持原频率不变。
            # 当 ramp=1 时（低频）：系数为 1/factor，即对频率进行线性插值缩放。
            # ramp在0-1之间时：平滑过渡。
            freqs = freqs * (1 - ramp + ramp / factor)

    # ==========================================
    # 【阶段三：打卡拍照】算好每个位置的角度
    # ==========================================
    # 7. 根据目标长度 end，生成位置索引向量 t,从 0 到 32767，代表第 1 个词到第 32K 个词
    t = torch.arange(end, device=freqs.device)

    # 8. 外积（outer）是个矩阵乘法：
    # 把每一个位置 t（比如第 100 个词），跟所有齿轮的转速乘一遍。
    # 算出来得到每个位置的旋转角度 θ：第 100 个词，在 64 个齿轮上，分别转了多少度。
    # 结果 freqs 的形状是 [32768, 64]
    freqs = torch.outer(t, freqs).float()

    # 9. 把角度转换成正弦（Sin）和余弦（Cos）值。
    # 为什么用 torch.cat 把同样的东西拼两遍？因为 RoPE 的数学操作要求前后两半对称。
    # 乘以 attn_factor 就是把之前领的“清凉油”涂上，进行一个缩放,防止注意力分数爆表。
    freqs_cos = torch.cat([torch.cos(freqs), torch.cos(freqs)], dim=-1) * attn_factor
    freqs_sin = torch.cat([torch.sin(freqs), torch.sin(freqs)], dim=-1) * attn_factor

    # 最后，交出两张巨大的“打卡表”：一个是余弦表，一个是正弦表。
    return freqs_cos, freqs_sin

#precompute_freqs：是后勤部。在模型初始化时，提前把所有可能用到的角度（Cos 和 Sin）算好，存成一本厚厚的“对照表”。
#apply_rotary_pos_emb：是施工队。在模型每次前向传播时，拿着具体的 Q、K 向量，去表里查角度，然后执行“旋转”操作。

#ROPE(旋转位置编码)核心执行现场
#之前我们算好了“钟表齿轮的角度（cos 和 sin）”，现在这段代码就是把这些角度真正“转”到 Q 和 K 向量上
#q, k 的形状通常是: [batch_size, num_heads, seq_len, head_dim]
#cos, sin 的形状通常是: [seq_len, head_dim]
#这个形状是在调用这个函数之前，由上一层（Attention 类的 forward 方法）一步步“变”出来的。
def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    '''
    假设你的向量是 [1, 2, 3, 4]（长度为 4）。
    x[..., x.shape[-1] // 2 :] 意思是取后半段，即 [3, 4]。加个负号变成 [-3, -4]。
    x[..., : x.shape[-1] // 2] 意思是取前半段，即 [1, 2]。
    最后 torch.cat 拼起来，结果变成了：[-3, -4, 1, 2]。
    核心规律：它把向量从中间劈开，前后两半互换位置，并且前半段换到后半段时加了负号。
    为什么要这么干？ 因为这是为了完美对应二维旋转矩阵公式：
    原本的向量：(x1,x2)(x1​,x2​)
    旋转后的公式：(x1cos⁡−x2sin⁡,x2cos⁡+x1sin⁡)(x1​cos−x2​sin,x2​cos+x1​sin)
    你仔细看 rotate_half 的结果，它刚好把 (x1,x2)(x1​,x2​) 变成了 (−x2,x1)(−x2​,x1​)，完美契合了上面的公式。
    '''
    def rotate_half(x):
        return torch.cat(
            (-x[..., x.shape[-1] // 2 :], x[..., : x.shape[-1] // 2]), dim=-1
        )

    # 执行旋转公式： x * cos + rotate_half(x) * sin
    # 1. cos.unsqueeze(unsqueeze_dim)：因为 q 有 4 个维度（包含 Batch 和 Head），
    #    而 cos 只有 2 个维度（位置长度和隐藏维度），所以需要给 cos 插两个 "1" 维度。
    #    变成 [1, 1, seq_len, head_dim]，利用 PyTorch 的广播机制，让它能和 q 自动对齐并逐元素相乘。
    q_embed = (q * cos.unsqueeze(unsqueeze_dim)) + (
        rotate_half(q) * sin.unsqueeze(unsqueeze_dim)
    )


    k_embed = (k * cos.unsqueeze(unsqueeze_dim)) + (
        rotate_half(k) * sin.unsqueeze(unsqueeze_dim)
    )

    # 返回被赋予了位置信息的 Q 和 K
    return q_embed, k_embed

# GQA
#作用：把数量较少的K和V，复制几份，强行塞给数量较多的Q，让他们的头数对齐，好算注意力

"""
这个函数的唯一作用就是：把 K 或 V 复制几份（影分身），好让它们的头数和 Q 对齐。
参数 x：输入的 K 或 V。形状是 [batch_size, seq_len, num_key_value_heads, head_dim]
        (批次数, 句子长度, K/V有几个头, 每个头的维度)
参数 n_rep：每个 K/V 头需要被复制几次。比如 Q 有 8 个头，K 有 2 个头，那 n_rep 就是 4。
"""
def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    # 1. 先把输入 x 的四个维度拆开，存进四个变量里。
    # 假设 x 现在的形状是 [2, 128, 2, 64] 
    # 意思是：2 个句子，长度 128，K 有 2 个头，每个头 64 维。
    bs, slen, num_key_value_heads, head_dim = x.shape
    
    # 2. 如果 n_rep == 1，说明 Q 和 K 的头数一样多（比如标准的多头注意力 MHA），
    # 那就不需要复制了，直接把原来的 x 原封不动退回去。
    if n_rep == 1:
        return x

    # 3. 如果需要复制（比如 n_rep = 4），开始施展“维度魔法”！
    return (
        # 第一步：插入一个空的维度（形状变成 [2, 128, 2, 1, 64]）
        # x[:, :, :, None, :] 这里的 `None` 其实就是 `unsqueeze(3)` 的简写！
        # unsqueeze(3) 的意思就是：“我要在编号为 3 的位置，硬生生插进一个大小为 1 的维度。”
        # 它的作用是在“有几个头”的后面，强行加一个大小为 1 的“空盒子”。
        # 你可以理解为：给每个 K 头套上了一个空位，准备往里面塞复制品。
        # 加上这个 None 之后，它确实从 4 维变成了 5 维。
        x[:, :, :, None, :]
        
        # 第二步：使用 expand 进行“免费的影分身”（形状变成 [2, 128, 2, 4, 64]）
        # `.expand` 是 PyTorch 里的神技。它把刚才那个大小为 1 的维度，强行拉伸成 n_rep（这里假设是4）。
        # 极其重要：expand 并不会真的在内存里复制出 4 份数据，它只是建了一个“虚拟的视图”，极其省内存。
        # 就像你在镜子前面照出了 4 个自己，但你本体其实只有 1 个。
        .expand(bs, slen, num_key_value_heads, n_rep, head_dim)
        
        # 第三步：把虚拟的分身“拍扁合并”（形状变成 [2, 128, 8, 64]）
        # 刚才我们有了 [2, 128, 2, 4, 64]。
        # 其中 2 代表原来的 2 个 K 头，4 代表每个头复制了 4 次。
        # 现在，把这两个数字乘起来（2 * 4 = 8），合并成一个维度。
        # 这样，形状就变成了 [2, 128, 8, 64]。这时候 K 的头数变成了 8，完美和 Q 对齐了！
        .reshape(bs, slen, num_key_value_heads * n_rep, head_dim)
    )
'''
假设我们有：2 个批次（bs=2）,句子长度 128（slen=128）,K 有 2 个头（num_key_value_heads=2）,每个头 64 维（head_dim=64）,需要复制 4 份（n_rep=4）

第一步：进入函数
你拿到的 x 形状是 [2, 128, 2, 64]。

第二步：加个空壳 [..., None, :]
变成 [2, 128, 2, 1, 64]。
就好像原本有 2 个杯子，你在每个杯子旁边放了一个空托盘。

第三步：复制 expand
变成 [2, 128, 2, 4, 64]。
每个空托盘里瞬间变出了 4 个一模一样的分身（注意：是用魔法变的，没占真实内存）。

第四步：拍扁 reshape
变成 [2, 128, 8, 64]。
把原本的 2 个大组，每组 4 个分身，拆开散落在桌子上。
现在桌子上有 2 × 4 = 8 个独立的杯子了！

大功告成！ 这 8 个杯子，刚好够 8 个头的 Q 一人发一个。
'''

class Attention(nn.Module):
    def __init__(self, args: MokioMindConfig):
        super().__init__()

        # 1. 确定“特工(Q)”和“档案管理员(K/V)”的人数（也就是头数）
        # 如果没配置 K/V 的头数，那就和 Q 一样多（标准的 MHA）。
        # 如果配置了，比如 Q 是 8，K/V 是 2，这就是 GQA（分组查询注意力）。
        # 三元表达式
        self.num_key_value_heads = (
            args.num_attention_heads
            if args.num_key_value_heads is None
            else args.num_key_value_heads
        )

        # assert 在 Python 里叫“断言”。它的作用就是：如果条件不成立，直接让程序崩溃报错，不跟你废话。
        # 强制要求 Q 的头数必须是 K/V 头数的整数倍！
        # 比如 Q 是 8，K/V 是 2，没问题。如果 Q 是 8，K/V 是 3，直接报错！
        assert args.num_attention_heads % self.num_key_value_heads == 0

        self.n_local_heads = args.num_attention_heads       # Q 有多少个头
        self.n_local_kv_heads = self.num_key_value_heads    # K/V 有多少个头
        # 计算复制倍数：每个 K/V 头需要被复制几次。（比如 8 / 2 = 4 次）
        self.n_rep = self.n_local_heads // self.n_local_kv_heads
        
        # 计算每个“头”的特征维度：总维度除以头数。
        # 比如 hidden_size=512，头数=8，那么每个头就是 64 维。
        self.head_dim = args.hidden_size // args.num_attention_heads

        # 2. 造出四台“投影机器”（四个线性层）
        # 这四台机器负责把输入的向量，切分、映射成 Q, K, V，最后再拼回去。
        # q_proj：把 512 维映射成 8 * 64 = 512 维（特工 Q 全体）。
        self.q_proj = nn.Linear(
            #输入维度：hidden_size隐藏层维度，输出维度=attention头的数量*头的维度，不需要使用偏置
            args.hidden_size, args.num_attention_heads * self.head_dim, bias=False
        )
        # k_proj：把 512 维映射成 2 * 64 = 128 维（管理员 K 全体）。
        self.k_proj = nn.Linear(
            args.hidden_size, self.num_key_value_heads * self.head_dim, bias=False
        )
        # v_proj：把 512 维映射成 2 * 64 = 128 维（管理员 V 全体）。
        self.v_proj = nn.Linear(
            args.hidden_size, self.num_key_value_heads * self.head_dim, bias=False
        )
        # o_proj：最后把特工们拿到的情报（8 * 64）重新融合回 512 维。
        #output也需要一个线性层，用output把前面的数量都给拼回来
        self.o_proj = nn.Linear(
            args.num_attention_heads * self.head_dim, args.hidden_size, bias=False
        )

        # 3. 防止过拟合的 Dropout，以及 Flash Attention 的开关检测。
        self.attn_dropout = nn.Dropout(args.dropout)
        #残差网络
        self.resid_dropout = nn.Dropout(args.dropout)
        self.dropout = args.dropout

        # 你不需要研究它，把它当成一个“如果装备了官方外挂，就启用外挂；否则走普通路线”的开关就行了。
        # 检查这台机器支不支持 PyTorch 官方自带的极致加速注意力（Flash Attention）。
        # 如果支持，且配置文件里打开了开关，那后面就算得飞快。
        self.flash = (
            hasattr(torch.nn.functional, "scaled_dot_product_attention")
            and args.flash_attention
        )
        '''
        🗺️ Attention.__init__ 建厂大纲
        🎯 第一步：定规矩、算比例（参数配置）
        动作：检查配置，决定 Q（特工）有多少人，K/V（管理员）有多少人。
        目的：如果没配置 K/V 人数，就默认和 Q 一样多；如果配置了（比如 Q=8，K/V=2），这就叫 GQA（分组查询）。
        算账：
        用 assert 强行规定：Q 的人数必须能被 K/V 的人数整除（不然没法分配任务）。
        算出每个人负责多少“维度”（head_dim）。
        算出一个 K/V 需要被复制几份（n_rep），留着以后用。

        🎯 第二步：买四台“投影机器”（定义线性层）
        动作：定义四个 nn.Linear（全连接层），这是模型真正要学习的权重。
        目的：
        q_proj：把输入数据变成 Q（把 512 维变成 8个头的 512 维）。
        k_proj & v_proj：把输入数据变成 K 和 V（把 512 维变成 2个头的 128 维，这就省显存了）。
        o_proj：等特工们把情报带回来后，把多头的拼接结果再重新融合回 512 维。

        🎯 第三步：买保险、配外挂（防过拟合与加速检测）
        动作：准备两个 Dropout 层，并检查你的电脑支不支持 Flash Attention。
        目的：
        Dropout：训练时随机扔掉一些数据，防止模型死记硬背。
        Flash Attention 开关：看看你的 PyTorch 版本够不够新。如果够新，就把 self.flash 设为 True。这就像在车里装了个氮气加速按钮，等 forward 跑的时候，如果条件允许，直接按按钮起飞（用底层的 C++ 算，快 3~5 倍）。
        '''

    #投影，计算q,k,v
    #把输入拆分成多个头，用view
    #q和k,使用rope
    #对于k和v，使用repeat(注意kv cache，就是如果计算往下面的值之前的k和v，前面已经计算过了，缓存起来就不需要再计算了)
    #进行attention计算，q@k^T/sqrt(d)
    #最后拼接头，输出投影，返回
    def forward(
        self,
        x: torch.Tensor,
        # 【Q1】position_embeddings 之前算出来的就是元组吗？
        # 【答】是的。precompute_freqs 最后 return freqs_cos, freqs_sin 返回的就是一个元组（Tuple），这里正好接收，存为两个torch。
        position_embeddings: Tuple[torch.Tensor, torch.Tensor], 
        
        # 【Q2】外面的 Optional 是干嘛的？
        # 【答】这是类型提示（说明书），表示这个参数要么是 Tuple，要么是 None。不影响运行，主要用来防呆。
        # 【Q5】past_key_value[0] 和 [1] 是元组序号吗？
        # 【答】是的。它是一个元组 (以前的K, 以前的V)。[0]取K，[1]取V。
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None, 
        
        # 【Q3】use_cache=False 是干嘛的？
        # 【答】控制“要不要开启记忆”的开关。训练时不用（False），推理生成时为了加速设为 True。
        use_cache=False,
        
        attention_mask: Optional[torch.Tensor] = None, # 掩码（防止偷看未来的词，或者忽略废话）
    ):
        # x 的形状：[batch_size, seq_len, hidden_size] (比如 [2, 128, 512])
        # 【Q4】为什么最后是 _？
        # 【答】解包语法。我们只关心批次(bsz)和长度(seq_len)，不关心最后那个隐藏维度，用 _ 占位符把它丢弃掉。
        bsz, seq_len, _ = x.shape

        # ==========================================
        # 阶段一：特工和档案员到位（生成 Q, K, V）
        # ==========================================
        # 把原始输入 x 丢进三个投影机器。
        xq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        
        # 把大向量拆成一个个小脑袋（多头）。view改变张量形状
        #本来一个头512维度，现在8个头每个64维度
        # xq 变成：[2, 128, 8, 64] （2个批次，128个词，8个特工，每人管 64 维）
        xq = xq.view(bsz, seq_len, self.n_local_heads, self.head_dim)
        # xk 变成：[2, 128, 2, 64] （管理员只有 2 个人）
        xk = xk.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        xv = xv.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)

        # ==========================================
        # 阶段二：盖时间戳（应用 RoPE）
        # ==========================================
        cos, sin = position_embeddings
        # 注意！只给 Q 和 K 盖时间戳（旋转），V 是不用旋转的。
        # 为什么？因为 Q 和 K 是要拿去算“相似度”的，必须带有位置感。
        xq, xk = apply_rotary_pos_emb(xq, xk, cos, sin)

        # ==========================================
        # 阶段三：翻看历史档案（KV Cache）
        # ==========================================
        # 如果这是一次推理（生成文本），并且以前生成过词，那 past_key_value 里就有以前的 K 和 V。
        # 我们直接把以前的和现在的拼在一起，这样就不用重复计算历史词了。
        if past_key_value is not None:
            xk = torch.cat([past_key_value[0], xk], dim=1) # 在 seq_len 维度上拼
            xv = torch.cat([past_key_value[1], xv], dim=1)
        
        # 【Q6 & Q7】past_kv 是用来保存啥的？if use_cache else None 是啥？
        # 【答】past_kv 保存的是拼接了历史的最新 (xk, xv)，留给下一次生成用。
        # 三元表达式：如果 use_cache 是 True，就存，否则就是 None。
        past_kv = (xk, xv) if use_cache else None

        # ==========================================
        # 阶段四：对齐人数（调用你刚学的 repeat_kv）
        # ==========================================
        # 1. xq.transpose(1, 2)：把形状换成 [2, 8, 128, 64]（批次, 头数, 长度, 维度）。
        #    这是 PyTorch 算注意力要求的标准格式（把头数提前）。
        # 2. repeat_kv(xk, 4)：把只有 2 个头的 K，复制成 8 个头！然后再换形状。
        # 3. V 同理。
        xq, xk, xv = (
            xq.transpose(1, 2),
            repeat_kv(xk, self.n_rep).transpose(1, 2),
            repeat_kv(xv, self.n_rep).transpose(1, 2),
        )

        # ==========================================
        # 阶段五：算注意力分数（核心 PK 阶段）
        # ==========================================
        # 【Q8】torch.all(attention_mask == 1) 是啥？
        # 【答】检查是不是所有 mask 全是 1。全是 1 代表这一批数据全是实打实的词，没有为了凑长度补的废话(Padding)。
        
        # 如果有 Flash Attention 神兵利器，且不需要看历史档案，且没有废话 Padding：
        if (
            self.flash
            and (seq_len > 1)
            and (past_key_value is None)
            and (attention_mask is None or torch.all(attention_mask == 1))
        ):
            # 【Q9】这个 Flash Attention 公式需要详细研究吗？
            # 【答】完全不需要！底层是 C++/CUDA 写的。把它当黑盒，丢进 QKV，瞬间吐出结果，快3~5倍。
            output = F.scaled_dot_product_attention(
                xq, xk, xv,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=True, # 自动防止偷看未来的词
            )
        else:
            # 否则，用最原始的方法手动算：
            
            # 【Q10】xq @ xk.transpose(-2, -1) 是啥意思？
            # 【答】@ 是矩阵乘法，transpose 是行列互换。线性代数规定只有行列匹配才能相乘。
            # 这一步算的是“每个特工(Q)和每个管理员(K)的匹配分数”。
            # 除以 sqrt(head_dim) 是为了防止分数太大，导致后面的 softmax 梯度消失。
            scores = (xq @ xk.transpose(-2, -1)) / math.sqrt(self.head_dim)
            
            # 【Q11】torch.triu 和 -inf 是啥？
            # 【答】triu 生成上三角矩阵，-inf 是负无穷大。
            # 语言模型不能作弊偷看未来的词。把未来的位置分数全变成 -inf。
            # 在下一步 softmax 里，e 的负无穷次方等于 0，彻底堵死偷看通道。
            scores[:, :, :, -seq_len:] += torch.triu(
                #让三角形的下面也就是后面的部分都设为负无穷
                torch.full((seq_len, seq_len), float("-inf"), device=scores.device),
                diagonal=1,
            )

            # 【Q12】attention_mask 相关的这两行看不懂？
            # 【答】处理外部传来的“废话掩码”（Padding Mask）。
            # unsqueeze 是为了对齐维度,unsqueeze作用就是强加一个括号，增加一个维度；
            # (1.0 - mask) * -1e9：如果是真正的词(mask=1)，变成0不影响；如果是废话(mask=0)，变成 -1e9（极大的负数，相当于 -inf），把废话的分数抹杀掉。
            if attention_mask is not None:
                extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
                extended_attention_mask = (1.0 - extended_attention_mask) * -1e9
                scores = scores + extended_attention_mask

            # 【Q13】F.softmax 是啥？dim=-1 是啥？
            # 【答】softmax 把乱七八糟的分数，压缩成加起来等于 1 的概率分布。
            # dim=-1 表示在最后一个维度（也就是 seq_len 长度）上算概率。
            scores = F.softmax(scores.float(), dim=-1).type_as(xq)
            
            # 【Q14】为什么要随机丢弃（attn_dropout）？
            # 【答】防过拟合。训练时随机把一部分注意力概率变成 0（不看某些词），逼着模型长出多条腿走路，泛化能力更强。
            scores = self.attn_dropout(scores)
            
            # 【Q15】output = scores @ xv 看不懂？
            # 【答】注意力机制的最后一步：加权求和。
            # scores 是刚才算出来的“注意力权重(概率)”，xv 是“实际的情报内容(Value)”。
            # 用权重乘以内容，就得到了这个词融合了所有相关词信息后的最终结果。
            output = scores @ xv

        # ==========================================
        # 阶段六：汇报总结（拼回去）
        # ==========================================
        # output 现在的形状是 [2, 8, 128, 64]。
        # 先用 transpose(1, 2) 换回 [2, 128, 8, 64]。
        # 再用 reshape 把 8 个头的 64 维拼成一个 512 维的大向量。
        output = output.transpose(1, 2).reshape(bsz, seq_len, -1)
        
        # 最后，通过 o_proj 把大向量再融合一下，并加上 Dropout 防过拟合。
        output = self.resid_dropout(self.o_proj(output))
        
        # 返回融合后的情报，以及历史档案(KV Cache)。
        return output, past_kv
    '''
    🗺️ Attention 前向传播流水线大纲
    🎯 阶段一：三剑客诞生（生成 Q、K、V 并分头）
    动作：把输入（x）丢进三个不同的机器，生成 Q（查询）、K（键）、V（值）。
    目的：为了搞“多头注意力”，把大向量硬生生切分成好几个“小脑袋”（比如切成 8 个特工 Q，2 个管理员 K/V）。

    🎯 阶段二：盖时间戳（加 RoPE 旋转位置编码）
    动作：把之前算好的 cos 和 sin 查出来，给 Q 和 K 进行旋转。
    目的：因为模型本身没有时间概念，必须给 Q 和 K 加上“我是第几个词”的位置信息。（注意：V 是实际内容，不需要盖时间戳）。

    🎯 阶段三：翻历史旧账（KV Cache 机制）
    动作：如果开启了记忆开关（推理生成时），就把以前算过的 K 和 V 拿出来，和现在的拼在一起。
    目的：生成文本时是一个词一个词蹦出来的，为了不重复算前面词的计算量，直接把之前的 K 和 V 存下来复用（这就是省显存、加速生成的神器）。

    🎯 阶段四：对齐人数（repeat_kv）
    动作：把只有 2 个头的 K 和 V，强行复制成 8 个头。
    目的：因为马上要进行矩阵相乘了，Q 有 8 个头，K 只有 2 个头没法乘（维度不匹配），必须复制对齐。

    🎯 阶段五：核心 PK 与情报提取（算注意力）
    动作：Q 和 K 相乘打分 ➡️ 盖住未来的词（因果掩码） ➡️ 盖住废话补齐的词（Padding掩码） ➡️ 用 Softmax 把分数变成概率 ➡️ 用概率去乘以 V。
    目的：算出每个词该给其他词分配多少注意力，然后把有用的信息（V）提取出来。(这里有官方外挂 Flash Attention，如果触发外挂，底层瞬间算完；否则用原生的矩阵乘法一步步算)。

    🎯 阶段六：拼装出厂（合并多头并输出）
    动作：把 8 个特工拿回来的情报（多头结果）重新拼成一整个大向量，最后再经过一个线性层（o_proj）融合。
    目的：输出最终结果，送回给 Transformer 的下一层。
    '''

# FFN
class FeedForward(nn.Module):
    #初始化
    #升维
    #降维
    #门控
    #dropout
    #激活函数
    def __init__(self, config: MokioMindConfig):
        #进行一个父类的初始化
        super().__init__()
        
        # ==========================================
        # 阶段一：量尺寸（确定中间层的维度，也就是升维的维度）
        # ==========================================
        # 如果配置文件里没有指定中间层维度（intermediate_size），就现场算一个。
        if config.intermediate_size is None:
            # 为什么要乘 8/3？因为下面用到了 SwiGLU 机制，需要 3 个矩阵（gate, up, down）。
            # 为了保持和传统 Transformer 的参数量一致，把维度放大 8/3 倍刚好。
            intermediate_size = int(config.hidden_size * 8 / 3)
            
            # 为什么加 64 再减 1 再除以 64，再乘 64？
            # 这就是个数学小把戏，目的是“向上取整到 64 的倍数”。
            # GPU 里的硬件喜欢整齐划一的数字，如果是 64 的倍数，矩阵乘法运算会飞快！
            config.intermediate_size = 64 * ((intermediate_size + 64 - 1) // 64)

        # ==========================================
        # 阶段二：买三台核心机器（定义线性层）
        # ==========================================
        # 1. 扩大器（up_proj）：把原始信息升维（放大），方便提取更复杂的特征。
        self.up_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False
        )
        # 2. 压缩机（down_proj）：把加工完的“大维度”信息，重新压回原始的“小维度”，准备输出给下一层。
        self.down_proj = nn.Linear(
            config.intermediate_size, config.hidden_size, bias=False
        )
        # 3. 门卫机器（gate_proj）：不改变维度，负责找出哪些特征是有用的。和up_proj一样的，因为是走右边。
        self.gate_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False
        )
    
        
        # 防过拟合的 Dropout，以及激活函数（通常是 SiLU）。
        self.dropout = nn.Dropout(config.dropout)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        # ==========================================
        # 阶段三：SwiGLU 流水线（前向传播核心）
        # ==========================================
        # x 的形状：[batch_size, seq_len, hidden_size] (比如 [2, 128, 512])
        
        # 第一步：兵分两路
        # 第一路：x 经过“门卫”（gate_proj），再经过激活函数（act_fn）。这就好比给水加上阀门，控制水流。
        # 第二路：x 经过“扩大器”（up_proj）。这就好比把水管加粗，提供更多的信息容量。
        
        # 第二步：两路相乘（* 表示逐元素相乘）。
        # 门卫的输出（0到1之间，相当于百分比）去乘上扩大器的输出。
        # 这样就实现了“门控”：重要的信息保留放大，不重要的信息被门卫的输出（接近0）给清零了。
        gated = self.act_fn(self.gate_proj(x)) * self.up_proj(x)
        
        # 第三步：压缩机出场。
        # 把混合好的大维度信息丢进 down_proj，压回 hidden_size。
        # 最后过个 Dropout，返回结果！
        return self.dropout(self.down_proj(gated))
'''
🎯 第一部分：定尺寸（__init__）
动作：决定车间要有几个“加工工位”（中间层维度大小）。
算账：如果没配置，就默认把输入维度放大 8/3 倍，并且强行凑成 64 的倍数（为了 GPU 算得更快）。
造机器：
gate_proj（门卫）：负责判断哪些信息有用。
up_proj（扩大器）：把原始信息升维放大。
down_proj（压缩机）：把处理完的信息压缩回原来的尺寸。

🎯 第二部分：三台机器联动（forward）
动作：数据进来后，兵分两路。一路去过“门卫”（激活后），一路去过“扩大器”，然后把两路结果相乘。最后丢进“压缩机”变回原样。
目的：这就是著名的 SwiGLU 门控机制，比传统的 ReLU 表达能力更强。
'''


class MokioMindBlock(nn.Module):
    def __init__(self, layer_id: int, config: MokioMindConfig):
        super().__init__()
        # 保存层号（比如第 0 层、第 1 层...），以及维度信息
        self.num_attention_heads = config.num_attention_heads
        self.hidden_size = config.hidden_size
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.layer_id = layer_id
        
        # ==========================================
        # 阶段一：买零件，组装车间
        # ==========================================
        # 1. 引入 Attention 机器（负责“开会交流”）
        self.self_attention = Attention(config)
        
        # 2. 引入两个 RMSNorm 保安（负责“稳住数据”）
        # 为什么叫 input_layernorm？因为它守在 Attention 的门口。
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        # 为什么叫 post_attention_layernorm？因为它守在 MLP 思考的门口。
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        
        # 3. 引入 MLP 机器（负责“深度思考”）
        # 这里有个判断：如果配置里没开启 MoE，就用普通的 FeedForward；如果开启了，就用混合专家模型。
        self.mlp = (
            FeedForward(config)
            if not config.use_moe
            else MoEFeedForward(config)  # 修正了原作者拼写错误
        )

    def forward(
        self,
        hidden_states, # 进车间的数据
        position_embeddings: Tuple[torch.Tensor, torch.Tensor], # 之前算好的时间表(cos, sin)
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None, # KV Cache
        use_cache=False,
        attention_mask: Optional[torch.Tensor] = None,
    ):
        # ==========================================
        # 阶段二：流水线开工
        # ==========================================
        # 【核心动作：备份！】
        # 把刚进来的数据原封不动备份一份，起名叫 res (residual，残差的缩写)。
        # 为什么？因为 Attention 和 MLP 可能会把数据搞砸。加上备份，就能保证“哪怕搞砸了，也有底线保底”。
        res = hidden_states

        # ------------------------------------------
        # 上半场：去开 Attention 大会
        # ------------------------------------------
        # 1. 先过保安：把数据丢进 input_layernorm，把数值洗得平稳一点。
        # 2. 再去开会：丢进 self_attention，同时把位置信息、历史缓存都带进去。
        # 3. 拿到结果：返回开会交流后的新数据 present_key_value (这是缓存给下次用的)。
        #后面的函数运行完后，交回了两个不同的结果，左边的两个变量“按顺序”分别接住了它们。
        #hidden_states = 经过 Attention 开会交流后，融合了上下文的新特征。
        #present_key_value = 这一层存下来的“历史档案”（KV Cache）。
        #attention层返回融合后的情报，以及历史档案(KV Cache)。return output, past_kv
        hidden_states, present_key_value = self.self_attention(
            self.input_layernorm(hidden_states),  # pre-norm：开会前先归一化
            position_embeddings,
            past_key_value,
            use_cache,
            attention_mask,
        )

        # 【残差连接】：把开会的结果，加上刚才的备份 res。
        # 意义：让模型在原有信息的基础上，增加交流得到的新信息。
        '''
         必须懂的面试核心考点：残差连接（Residual Connection）
         面试官最爱问：“为什么代码里到处都是 x = x + self.xxx(x)？”
         比喻：你在玩传话游戏（深层神经网络）。传到第 20 个人，话已经面目全非了（梯度消失）。怎么办？你在第 20 个人传话时，不仅告诉他听到了什么，还把第 19 个人的原话录音放一遍（加上 res）。这就叫残差连接。
         作用：它是一条“高速公路”，保证了最原始的信息能够无损地直达最深层，让大模型可以堆叠几十层甚至上百层而不崩溃。
        '''
        hidden_states = res + hidden_states

        # ------------------------------------------
        # 下半场：回工位深度思考 (MLP)
        # ------------------------------------------
        # 注意！这里又更新了一次备份 res，把上半场结束后的最新状态存下来。
        res = hidden_states
        
        # 同样的流程：先过保安（post_attention_layernorm），再去 MLP 深度思考。
        # 然后加上刚才的备份 res。
        #mlp也就是FeedForward层return self.dropout(self.down_proj(gated))升维降维加工后的数据
        hidden_states = hidden_states + self.mlp(
            self.post_attention_layernorm(hidden_states)
        )
        
        # 把加工好的数据，以及 KV Cache 一起交出去，准备送往下一个车间。
        return hidden_states, present_key_value


#继承nn.Module类
class MokioMindModel(nn.Module):
    def __init__(self, config: MokioMindConfig):
        super().__init__()
        self.config = config
        #因为最后需要把得到的hidden_states映射到整个词表上，所以需要先获得整个词表大小
        self.vocab_size, self.num_hidden_layers = (
            config.vocab_size,
            config.num_hidden_layers,
        )
        
        # ==========================================
        # 阶段一：建厂备料
        # ==========================================
        # 1. 查词典（Embedding）
        # 把输入的词表 ID (如 100)，变成一个 512 维的向量。
        # torch.nn 这个库（模块），里面装了造神经网络的所有“零件”。
        # nn.Embedding（查字典机）nn.Dropout（随机丢弃）
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.dropout = nn.Dropout(config.dropout)
        
        # 2. 盖车间（ModuleList）
        # 用列表推导式，一口气创建 8 个 Block 车间。
        # nn.ModuleList 是 PyTorch 专属的列表，只有放在它里面，模型参数才会被优化器找到。
        self.layers = nn.ModuleList(
            [MokioMindBlock(l, config) for l in range(self.num_hidden_layers)]
        )
        
        # 3. 请终检员（最后的归一化）
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # 4. 造时间表（预计算 RoPE）
        freqs_cos, freqs_sin = precompute_freqs(
            dim=config.hidden_size // config.num_attention_heads, # 每个头的维度
            end=config.max_position_embeddings, # 最大长度 32K
            rope_base=config.rope_theta, # 底数 1e6
            rope_scaling=config.rope_scaling, # YaRN 配置
        )
        # register_buffer：把张量“挂”在模型上，跟着模型去 CPU 或 GPU。
        # persistent=False：保存模型权重时，不要把这两个大表存进文件，省硬盘空间。
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None, # 输入的文字 ID，形状 [bsz, seq_len]
        attention_mask: Optional[torch.Tensor] = None, # 掩码（挡住废话，防止偷看）
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None, # 历史缓存 (KV Cache)
        use_cache: bool = False, # 是否开启缓存开关
        **kwargs,
        #它的意思是“兜底口袋”。
        #在 Python 里，如果函数定义了 3 个参数，你非要传 5 个，就会报错。
        #加了 **kwargs，它会把你多传的、没见过的参数全装进这个兜底口袋里。
        #这在深度学习里很常见，因为不同的库（比如 HuggingFace）互相调用时，经常会塞一些莫名其妙的参数，用 **kwargs 接住，防止程序崩溃。
    ):
        batch_size, seq_length = input_ids.shape

        # ==========================================
        # 阶段二：流水线开跑
        # ==========================================
        # 【防御性编程】如果传进来的 past_key_values 格式不对，直接清空，防止报错。
        # hasattr 意思是“有没有这个属性”。
        # 这其实是一个历史遗留的防御性代码。有些旧版本的代码框架或者第三方库，传进来的 past_key_values 可能是一个对象，里面带一个叫 layers 的属性。但现在的代码不认识这种格式，为了防止后面报错，直接检查它有没有 layers 属性，有的话就把它清空重置为 None。
        # if hasattr(past_key_values, "layers"): 这句话的意思就是：“看看传进来的 past_key_values 肚子里，有没有一个叫 layers 的属性？”
        if hasattr(past_key_values, "layers"):
            past_key_values = None

        # 如果是第一次推理（没历史），就造一个空列表 [None, None, ..., None]（对应 8 个车间）。
        past_key_values = past_key_values or [None] * len(self.layers)

        # 【非常关键】计算起点位置 (start_pos)
        # 比如现在要生成第 10 个词，历史缓存里已经有 9 个词了，那 start_pos 就是 9。
        # 如果没历史，那就是 0。
        '''
        if past_key_values[0] is not None:
            # 如果第一层有历史缓存
            return past_key_values[0][0].shape[1] 
        else:
            # 如果没历史缓存
            return 0
        '''
        # past_key_values 是一个列表，里面装了每一层的缓存。
        # 第一个 [0]：拿出第一层的缓存。第二层缓存是一个元组 (xk, xv)。
        # 第二个 [0]：拿出元组里的 xk。xk 的形状是 [批次, 序列长度, 头数, 维度]。
        # shape[1]：取出序列长度。
        start_pos = (
            past_key_values[0][0].shape[1] if past_key_values[0] is not None else 0
        )

        # 1. 查词典：把词 ID 变成向量
        hidden_states = self.dropout(
            self.embed_tokens(input_ids)
        )  # [bsz, seq_len, hidden]

        # 2. 切时间表：根据起点，从大表里切出这一段该用的 cos 和 sin。
        # 比如 start_pos=9，seq_length=1，就切出第 9 行的位置编码。
        position_embeddings = (
            self.freqs_cos[start_pos : start_pos + seq_length],
            self.freqs_sin[start_pos : start_pos + seq_length],
        )
        
        # 准备一个空列表，用来收集 8 个车间交出来的最新 KV Cache。
        presents = []
        
        # 3. 挨个车间跑（for 循环）
        # zip 把层和对应的历史缓存绑在一起；enumerate 加上层号。
        for layer_idx, (layer, past_key_value) in enumerate(
            zip(self.layers, past_key_values)
        ):
            # 把数据、时间表、历史缓存丢进当前车间。
            hidden_states, present = layer(
                hidden_states,
                position_embeddings,
                past_key_value=past_key_value,
                use_cache=use_cache,
                attention_mask=attention_mask,
            )
            # 把这一层车间存下来的缓存追加到大列表里。
            presents.append(present)

        # 4. 终极洗澡：跑完所有车间，过最后的 Norm
        hidden_states = self.norm(hidden_states)

        # 5. 算加班费（MoE 的辅助损失 aux_loss）
        # 如果开启了 MoE，有些专家会疯狂加班，有些会摸鱼。
        # 这部分就是收集每个 MoE 层里的惩罚项，加起来作为总损失。
        # 这里的 sum([...], initial_value) 是高级语法：以 0 为起点，把列表里的所有 aux_loss 加起来。

        '''
        aux_loss = sum(
                    [
                        layer.mlp.aux_loss
                        for layer in self.layers
                        # isinstance(对象, 类)：判断这个对象是不是这个类造出来的。
                        if isinstance(layer.mlp, MoEFeedForward)  
                        # 因为如果没用 MoE，而是普通的 FeedForward，里面是没有 aux_loss（加班费）这个属性的。
                        # 用 isinstance 检查一下，只有确实是 MoE 的层，才去收它的加班费。
                    ],
                    hidden_states.new_zeros(1).squeeze(), # 如果没 MoE，返回 0
                    #hidden_states.new_zeros(1)：照着 hidden_states 的样式（同样的设备、同样的数据类型），造一个只有 1 个元素的、值为 0 的张量。
                    #.squeeze()：把这个长条形的张量，压扁成一个 0 维的标量（就是一个点）。
                )
        '''
        


        # 因为我们没开 MoE，直接给 0 就行了
        aux_loss = hidden_states.new_zeros(1).squeeze()

        # 打包出厂：返回处理好的特征、所有车间的缓存、加班费。
        return hidden_states, presents, aux_loss

    '''
    🗺️ MokioMindModel 总厂大纲
    🎯 第一部分：建厂备料（__init__）
    买词典（Embedding）：把人类的文字 ID（比如“苹果”是 100），变成 512 维的数学向量。
    盖车间（ModuleList）：把前面学过的 MokioMindBlock 像千层饼一样，一口气盖 8 层（或 32 层）。
    请终检员（最后的 RMSNorm）：所有车间跑完，数据洗最后一次澡，防止数值爆炸。
    造时间表并挂载（precompute_freqs + register_buffer）：把算好的 cos 和 sin 大表挂在自己身上，跟着模型一起搬到显卡上，但不占用保存权重的硬盘空间。

    🎯 第二部分：流水线开跑（forward）
    对齐缓存：检查有没有历史缓存（KV Cache），没有就建空的。
    算起点（start_pos）：看看这次输入是从第几个词开始的（如果之前生成了 10 个，这次就从 10 开始）。
    查词典：把 input_ids 变成向量（hidden_states）。
    切时间表：根据起点，从大表里切出这一段该用的 cos 和 sin。
    挨个车间跑（for循环）：把数据扔进 8 个车间，每个车间交出加工后的数据和它自己的 KV Cache。
    终极洗澡：跑完 8 个车间，过最后的 RMSNorm。
    算加班费（aux_loss）：如果用了 MoE（混合专家），要把专家的“负载均衡惩罚”加起来。
    打包出厂：返回处理好的特征、所有车间的缓存、加班费。
    '''


#model只是自己创建的模型，这个就是和huggingface的一些类标准化变成一个标准化的模型
class MokioMindForCausalLM(PreTrainedModel, GenerationMixin):
    # 绑定配置类，HuggingFace 要求的格式
    config_class = MokioMindConfig

    def __init__(self, config: MokioMindConfig):
        # 调用 HuggingFace 的父类初始化，建立底层管理（比如注册权重保存机制等）
        super().__init__(config)
        
        # ==========================================
        # 阶段一：公司核心资产盘点
        # ==========================================
        # 1. 引入总工厂（大脑）。也就是我们上一节学的 MokioMindModel。
        self.model = MokioMindModel(config)
        
        # 2. 引入翻译机（线性层）。
        # 作用：把大脑吐出来的 hidden_states (比如 512 维)，映射到词表大小 (比如 6400 维)，变成预测分数 (logits)。
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        
        # 3. 【核心黑科技】权重共享（Weight Tying）
        # 把输入词典（查表机）的权重矩阵，直接赋值给输出翻译机（lm_head）。
        # 为什么？因为输入是“词变向量”，输出是“向量变词”，两者形状完全一样。
        # 这样做能硬生生省下 6400 * 512 的参数量，极其省显存，而且效果更好！
        self.model.embed_tokens.weight = self.lm_head.weight

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None, # 输入的文字 ID
        attention_mask: Optional[torch.Tensor] = None, # 掩码
        labels: Optional[torch.Tensor] = None, # 真实标签（只有在训练时才给，生成时不给）
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None, # KV Cache
        use_cache: bool = False,
        logits_to_keep: Union[int, torch.Tensor] = 0, # 【推理优化】只保留最后几个词的预测结果
        **args,
    ):
        # ==========================================
        # 阶段二：接待流程（前向传播）
        # ==========================================
        # 1. 接客：把数据扔给大脑（总工厂）
        # 大脑会吐出：高级特征、更新后的缓存、以及可能存在的 MoE 加班费
        hidden_states, past_key_values, aux_loss = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            **args,
        )

        # 2. 决定留下哪些词的特征
        # 在推理时（比如对话），我们其实只需要最后一个词的输出，去预测下一个词。
        # 前面的词算出来的特征根本用不上，全扔掉可以省算力。
        # 如果 logits_to_keep 是整数，就切出最后几个；否则就是全部保留。
        # 这个类 MokioMindForCausalLM 必须同时兼顾“训练”（保留全部）和“推理”两种模式
        slice_indices = (
            slice(-logits_to_keep, None)
            if isinstance(logits_to_keep, int)
            else logits_to_keep
        )
        
        # 3. 翻译：把特征扔进翻译机，变成对所有词的预测分数 (Logits)
        # logits 的形状变成: [batch_size, seq_len, vocab_size]
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        # 4. 算 KPI（计算损失）
        # 如果是训练阶段（用户给了真实标签 labels）
        if labels is not None:
            # 【极其关键：错位预测（Shift）】
            # 大模型是自回归的。我们在第 1 个词的位置，应该去预测第 2 个词。
            # 所以，预测分数（logits）要砍掉最后一个，标签（labels）要砍掉第一个，让它们错开一格对齐。
            # contiguous()强行把散落在内存里的数据打包整理成一个连续的整体，如果不加它，后面的 .view() 就会直接报错崩溃。
            # logits[..., :-1, :]（砍掉最后一个学生）
            # view() 函数极度挑剔，它要求内存必须是物理连续的（连续的地砖）。如果数据不是连续的，它就会直接报错。
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            
            # 计算交叉熵损失。把形状拍扁成二维算。
            # ignore_index=-100：告诉模型，标签里是 -100 的位置是凑数的（比如 Padding），不要算损失。
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        # 5. 打包外卖（按照 HuggingFace 规定的标准格式打包）
        output = CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=past_key_values,
            hidden_states=hidden_states,
        )
        
        # 把 MoE 的加班费（辅助损失）也塞进外卖盒里。
        output.aux_loss = aux_loss
        
        # 交差！
        return output
'''
🗺️ MokioMindForCausalLM 服务大厅大纲
🎯 第一部分：公司注册（__init__）
背景：继承 HuggingFace 的 PreTrainedModel（为了能一键保存和加载）和 GenerationMixin（为了白嫖 generate 生成方法）。
买大脑：实例化前面造好的总工厂 MokioMindModel。
买翻译机：实例化 lm_head（线性层），把大脑输出的 512 维特征，翻译成 6400 个词的预测分数。
穿同一条裤子（权重共享）：把“输入词典”和“输出翻译机”的权重绑在一起（self.model.embed_tokens.weight = self.lm_head.weight），省下一大笔显存。

🎯 第二部分：接待流程（forward）
接客：把用户输入的词、掩码、历史缓存丢给大脑（self.model）。
拿结果：大脑吐出高级特征（hidden_states）。
翻译：把特征丢进翻译机（self.lm_head），算出预测分数（logits）。
算 KPI（计算 Loss）：如果用户在训练（传了 labels），就把预测的答案和真实答案错开一位（Shift）对比，算交叉熵损失。
打包外卖：把结果装进标准的外卖盒（CausalLMOutputWithPast）交差。
'''