"""
3D SwinUNet model
修改时间: 2026-08-06
相对于swin_3dunet_v1_1.py的小改: 保留lead-time embedding，并增加全球经度周期边界处理，用于验证0°/360°日期变更线两侧的连续性。
v1_1中的lead-time embedding保持不变，形状仍为(1,D_p,1,1,C)，用于显式区分0/24/48/72/96/120小时预报时效。
v1_2新增1: Shifted Window仍使用torch.roll做循环移位，但经度方向不再写入普通图像边界attention mask，使最西端与最东端token可在移位窗口中直接注意。
v1_2新增2: 若窗口计算出现经度补齐，补齐列从经度起点循环复制，不再使用0填充；纬度和时间维度仍维持原有非周期padding逻辑。
v1_2新增3: 若PatchMerging遇到奇数经度宽度，额外经度列从第0列循环复制；当前1440->360->180->90均为偶数，因此该项主要用于保持周期边界逻辑完整。
当前配置下360/180/90均可被经度窗口9整除，因此真正影响本实验的核心改动是Shifted Window经度mask解除，而不是额外padding。
除上述经度周期边界外，Patch Embedding、lead-time embedding、Encoder、Decoder、窗口大小、跳层连接和输入输出维度均保持v1_1不变。
内容: 
    适用于三维( D,H,W )气象预报订正：空间维度(721，1440)连续5天(0/24/48/72/96/120小时)的10m纬向风+10m纬向风+平均海平面气压的联合订正.
    包含PatchEmbed3D -> Encoder(下采样) -> Decoder(上采样) -> Final x4 -> 输出。
    encoder: linear partition + patch embedding + swin transformer block + patch merging
    decoder: swin transformer block + patch expanding
    skip conncection: 使用拼接，encoder中的swin输出和decoder的上采样输出在通道维度拼接，输入decoder的swin中做融合，并没有W-MCA / SW-MCA (交叉注意力)。
    swin transformer block:[2,2,2], 3层swin block, 2次降采样/上采样。 增加了降采样产生奇数的padding以及维度记录，确保encoder和decoder的维度在拼接时对齐。
    时间维度不变，对空间降采样和上采样。
    保证所有模块间传输均为 5D (B, D, H, W, C)，增强可读性。时间窗口大小和输入时间维度相同，且滑动尺寸为0。
    Patch Embedding：把气象场切成小块。时间维度 D 不变，空间 H/W 缩小 4 倍, 变换通道数。输入：(B,C_in, D, H, W), 输出(B, D, H/4, W/4, C)（方便理解维度变换，实际上是B*L*C）。
    Encoder：
            Layer 0 (Stage 1): swin, 储存跳层信息，patchmerging降采样，输入：(B, D, H/4, W/4, C), 输出(B, D, H/8, W/8, 2C)（方便理解维度变换，实际上是B*L*C）。
            Layer 1 (Stage 2): swin, 储存跳层信息，patchmerging降采样，输入：(B, D, H/8, W/8, 2C), 输出(B, D, H/16, W/16, 4C)（方便理解维度变换，实际上是B*L*C）。
            Layer 2 (Stage 3): Bottleneck。 Swin, 储存跳层信息，不再降采样，输入：(B, D, H/16, W/16, 4C), 输出(B, D, H/16, W/16, 4C)（方便理解维度变换，实际上是B*L*C）。

    Decoder:
            Layer 0 (Bottom up): PatchExpand上采样，空间翻倍，通道减半， 取跳层特征： 取出 x_downsample[1], 拼接，融合，Swin(融合后的特征计算注意力)， (B, D, H/8, W/8, 2C)。
            Layer 1 (Bottom up): PatchExpand上采样，空间翻倍，通道减半， 取跳层特征： 取出 x_downsample[0], 拼接，融合，Swin(融合后的特征计算注意力)， (B, D, H/4, W/4, C)。
            Final Projection: FinalPatchExpand_X4 4 倍上采样，(B, D, H, W, C)， Output Conv 映射成最终输出的气象要素通道， Interpolate插值回到721个维度格点。


"""
# 加载工具并测试环境
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchsummary import summary
import torch.utils.checkpoint as checkpoint
from timm.layers import DropPath, trunc_normal_  # 3D 移除 to_2tuple（改用 _triple）
from torch.nn.modules.utils import _triple  #  新增：三元组工具（替代 to_2tuple）
from functools import reduce, lru_cache
from operator import mul
import math

# print(torch.__version__)
# print(torch.version.cuda)
# print(torch.cuda.is_available())

# ===================== 全局配置参数 =====================
# 数据维度配置
in_channels = 3  # 输入变量数
out_channels = 3  # 输出变量数
time_steps = 6  # 时间时刻数
lat_size = 721  # 原始纬度数
lat_size_target = 720  # 规整后纬度数
lon_size = 1440  # 经度数
patch_size = (1, 4, 4)   # Patch 切分大小 (时间, 纬度, 经度)
embed_dim = 48           # 初始嵌入维度 (C), 决定了模型的宽度/容量
window_size = (6, 9, 9)  # 窗口大小
img_size=(time_steps, lat_size, lon_size)  # 输入三维气象数组
depths=[2, 2, 2]         # 每一层swin transformer block数目 
num_heads=[3, 6, 8]      # swin block的多头数


# Patch Embedding
class PatchEmbed3D(nn.Module):
    """
    输入：(B, C_in, D, H, W)
    输出：(B, D, H, W, C)
    """
    def __init__(self, img_size=(time_steps, lat_size, lon_size), patch_size=patch_size, in_chans=in_channels, embed_dim=embed_dim, norm_layer=None):
        super().__init__()
        img_size = _triple(img_size)        # (D, H, W)
        patch_size = _triple(patch_size)    # (pd, ph, pw)
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1], img_size[2] // patch_size[2]]  # (6,180,360)
        self.num_patches = self.patches_resolution[0] * self.patches_resolution[1] * self.patches_resolution[2]
        self.in_chans = in_chans
        self.embed_dim = embed_dim

        self.proj = nn.Conv3d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)  # Conv2d -> Conv3d
        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        x = self.proj(x)    # Input: (B, C_in, D, H, W)  -> (B, Embed, D_p, H_p, W_p)
        x = x.permute(0, 2, 3, 4, 1).contiguous()     # 变成 Channel-Last 格式 (B, D_p, H_p, W_p, Embed)
        if self.norm is not None:
            x = self.norm(x)
        return x       # Output: (B, D, H, W, C)  <-- 5D 输出


# MLP (多层感知机)
class Mlp(nn.Module):
    """
    Multilayer Perceptron (MLP / FFN)

    输入:
        x: Tensor of shape (..., C)
            - C = in_features
            - 前面的维度可以是:
                * (B, N, C)
                * (B, D*H*W, C)
                * (B*num_windows, Wd*Wh*Ww, C)
              （Video Swin 中常见）

    输出:
        out: Tensor of shape (..., C_out)
             通常形状与输入相同
            - C_out = out_features (默认等于 in_features)
            - token 数量不变，仅在通道维做映射
    """

    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


# 窗口切分 (Window Partition)
def window_partition(x, window_size):
    """
    输入:
        x: (B, D, H, W, C)
        window_size (tuple[int]): 窗口尺寸

    输出:
        windows: (B*num_windows, Wd * Wh * Ww, C)
    """
    B, D, H, W, C = x.shape
    x = x.view(B, D // window_size[0], window_size[0], H // window_size[1], window_size[1], W // window_size[2], window_size[2], C)
    windows = x.permute(0, 1, 3, 5, 2, 4, 6, 7).contiguous().view(-1, reduce(mul, window_size), C)
    return windows

# 窗口还原 (Window Reverse)
def window_reverse(windows, window_size, B, D, H, W):
    """
    输入:
        windows: (B*num_windows, Wd*Wh*Ww, C)
        window_size (tuple[int]): 窗口尺寸
        H (int): 图片高度
        W (int): 图片宽度

    输出:
        x: (B, D, H, W, C)
    """
    x = windows.view(B, D // window_size[0], H // window_size[1], W // window_size[2], window_size[0], window_size[1], window_size[2], -1)
    x = x.permute(0, 1, 4, 2, 5, 3, 6, 7).contiguous().view(B, D, H, W, -1)
    return x


def get_window_size(x_size, window_size, shift_size=None):
    """
    根据当前特征图尺寸动态调整 window 和 shift，使 Swin / Video Swin 在任何尺度下都能安全、合理地执行局部注意力。
    attention 是在 局部 window 内做的,window 有固定大小（如 (2, 7, 7)）,但特征图尺寸会随层变化（下采样、短 clip、边界情况）,
    必须在 forward 时 检查, 当前特征图是否还够大，能不能用原来的 window / shift。
    """
    use_window_size = list(window_size)
    if shift_size is not None:
        use_shift_size = list(shift_size)
    for i in range(len(x_size)):
        if x_size[i] <= window_size[i]:
            use_window_size[i] = x_size[i]
            if shift_size is not None:
                use_shift_size[i] = 0

    if shift_size is None:
        return tuple(use_window_size)
    else:
        return tuple(use_window_size), tuple(use_shift_size)


# WindowAttention3D:
# 传统的Transformer都是基于全局来计算注意力的，因此计算复杂度十分高。
# Swin Transformer将注意力的计算限制在每个窗口内，进而减少了计算量，主要区别是在原始计算Attention的公式中的Q,K时加入了相对位置编码
class WindowAttention3D(nn.Module):
    """
    基于窗口（Window）的三维多头自注意力模块（W-MSA / SW-MSA），
    支持普通窗口注意力和 Shifted Window 注意力（Video Swin Transformer）。
    输入： (B, L, C)
    输出： (B, L, C)

    Args:
        dim (int): 输入特征的通道数 C
        window_size (tuple[int]): 窗口大小 (Wd, Wh, Ww)，分别对应 时间 / 高度 / 宽度
        num_heads (int): 注意力头的数量
        qkv_bias (bool, optional):是否为 Q/K/V 添加可学习偏置，默认 False
        qk_scale (float | None, optional): 手动指定 QK 的缩放系数，默认使用 head_dim ** -0.5
        attn_drop (float, optional): attention 权重的 dropout 比例
        proj_drop (float, optional): 输出投影后的 dropout 比例
    """

    def __init__(self, dim, window_size, num_heads, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):

        super().__init__()
        self.dim = dim
        self.window_size = window_size   # (Wd, Wh, Ww)
        self.num_heads = num_heads
        head_dim = dim // num_heads     # 每个注意力头对应的通道数
        self.scale = qk_scale or head_dim ** -0.5      # QK 缩放系数（self-attention 中的 1/sqrt(d_k)）


        # 相对位置偏置表（Relative Position Bias）
        # 设置一个形状为( (2*Wd-1) * (2*Wh-1) * (2*Ww-1), nH)的可学习变量, 表示窗口内所有可能的三维相对位置， 用于后续的位置编码
        # 比如window_size = 7, 那么就是有13*13*13种相对位置，用向量可以方便理解。
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros( (2 * window_size[0] - 1) * (2 * window_size[1] - 1) * (2 * window_size[2] - 1), num_heads) )  # (2*Wd-1) * (2*Wh-1) * (2*Ww-1), nH

        # 获取窗口内每对token的相对位置索引
        coords_d = torch.arange(self.window_size[0]) # coords_h:tensor([0，1，2，3，4，5，window_size[0] - 1])
        coords_h = torch.arange(self.window_size[1])
        coords_w = torch.arange(self.window_size[2])
        coords = torch.stack(torch.meshgrid(coords_d, coords_h, coords_w, indexing='ij'))  # 生成三维网格坐标，形状：(3, Wd, Wh, Ww)
        coords_flatten = torch.flatten(coords, 1)   # 展平成：(3, Wd*Wh*Ww)

        # 利用广播机制,分别在第二维 ,第一维 ,插入一个维度 ,进行广播相减 ,得到 3, Wd*Wh*Ww, Wd*Wh*Ww的张量
        # 计算两两 token 的相对坐标， 形状：(3, N, N)，其中 N = Wd*Wh*Ww
        # [3, Wd*Wh*Ww, 1] - [3, 1, Wd*Wh*Ww] = [3, Wd*Wh*Ww, Wd*Wh*Ww], 得到每个格点与Wd*Wh*Ww的相对位置
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 3, Wd*Wh*Ww, Wd*Wh*Ww
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()   # 转换为：(N, N, 3)
        # 平移到非负区间
        relative_coords[:, :, 0] += self.window_size[0] - 1  # 刚才相减出现了最小值 1 - window_size[0]， 都变成非负
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 2] += self.window_size[2] - 1

        # 将三维坐标映射为一维索引（行优先展开）
        # 后续我们需要将其展开成一维偏移量 而对于(1 ,2)和(2 ,1)这两个坐标 在二维上是不同的,
        # 但是通过将x,y坐标相加转换为一维偏移的时候,他的偏移量是相等的,所以对其做乘法以进行区分,类似于一种数据转换
        relative_coords[:, :, 0] *= (2 * self.window_size[1] - 1) * (2 * self.window_size[2] - 1)
        relative_coords[:, :, 1] *= (2 * self.window_size[2] - 1)
        #在最后一维上进行求和 ,展开成一个一维坐标 ,并注册为一个不参与网络学习的常量
        relative_position_index = relative_coords.sum(-1)  # 最终相对位置索引表： (Wd*Wh*Ww, Wd*Wh*Ww)
        self.register_buffer("relative_position_index", relative_position_index)

        # QKV 线性映射 & 输出投影
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        # 初始化相对位置偏置
        trunc_normal_(self.relative_position_bias_table, std=.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask=None):
        """
        Args:
            输入：x
               shape = (B * num_windows, N, C)
               其中 N = Wd * Wh * Ww

            mask: attention mask
               shape = (num_windows, N, N)，或 None
               用于 Shifted Window Attention

            输出：  shape = (B * num_windows, N, C)

        """
        B_, N, C = x.shape       # numWindows*B, N, C ,其中N=window_size_d * window_size_h * window_size_w
        # 然后经过self.qkv这个全连接层后进行reshape到(3, numWindows*B, num_heads, N, c//num_heads)
        # 3表示3个向量,刚好分配给q,k,v,
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # B_, nH, N, C

        # 根据公式,对q乘以一个scale缩放系数,
        # 然后与k（为了满足矩阵乘要求，需要将最后两个维度调换）进行相乘.
        # 得(numWindows*B, num_heads, N, N)的attn张量
        q = q * self.scale  # selfattention公式里的根号下dk
        attn = q @ k.transpose(-2, -1)  # (numWindows*B, num_heads, N, N)

        # 之前我们针对位置编码设置了个形状为( (2*Wd-1) * (2*Wh-1) * (2*Ww-1), numHeads)的可学习变量.
        # 我们用计算得到的相对编码位置索引self.relative_position_index选取,
        # 得到形状为(nH, Wd*Wh*Ww, Wd*Wh*Ww)的编码,加到attn张量上
        relative_position_bias = self.relative_position_bias_table[self.relative_position_index[:N, :N].reshape(-1)].reshape( N, N, -1)  # Wd*Wh*Ww,Wd*Wh*Ww,nH
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()  # nH, Wd*Wh*Ww, Wd*Wh*Ww
        attn = attn + relative_position_bias.unsqueeze(0) # B_, nH, N, N

        # 剩下就是跟transformer一样的softmax，dropout,与V矩阵乘,再经过一层全连接层和dropout
        if mask is not None:
            # mask.shape =  nW, N, N,  其中N = Wd*Wh*Ww
            nW = mask.shape[0]
            # 将mask加到attention的计算结果再进行softmax,
            # 由于mask的值设置为-100,softmax后就会忽略掉对应的值,从而达到mask的效果
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x



# SwinTransformerBlock3D:
# tranformer的常规操作，包含MSA、残差连接、dropout、FFN，只不过MSA变成W-MSA或者SW-MSA
class SwinTransformerBlock3D(nn.Module):
    """
    Swin Transformer 的 3D Block（Video Swin 中的基本模块）
    带【动态 Padding】的 Swin Block
    能够处理输入尺寸 (D,H,W) 无法被 window_size 整除的情况

    结构：
        LN → (W-MSA / SW-MSA) → DropPath → 残差
        LN → MLP → DropPath → 残差

    其中：
    - W-MSA : 普通窗口注意力
    - SW-MSA: Shifted Window 注意力（通过 shift + mask 实现）

    Args:
        dim (int):
            输入特征通道数 C
        num_heads (int):
            注意力头数
        window_size (tuple[int]):
            窗口大小 (Wd, Wh, Ww)，对应 时间 / 高度 / 宽度
        shift_size (tuple[int]):
            Shifted Window 的偏移大小 (Sd, Sh, Sw)
        mlp_ratio (float):
            MLP 隐藏层维度与 dim 的比例
        qkv_bias (bool):
            是否给 QKV 加可学习偏置
        qk_scale (float | None):
            手动指定 QK 的缩放系数
        drop (float):
            Dropout 概率
        attn_drop (float):
            Attention Dropout 概率
        drop_path (float):
            Stochastic Depth 概率
        act_layer (nn.Module):
            激活函数，默认 GELU
        norm_layer (nn.Module):
            归一化层，默认 LayerNorm
        use_checkpoint (bool):
            是否使用 gradient checkpoint 节省显存
    """

    def __init__(self, dim, input_resolution, num_heads, window_size=window_size, shift_size=(0, 0, 0),
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution  # tuple: (D, H, W)
        self.num_heads = num_heads
        self.window_size = _triple(window_size)
        self.shift_size = _triple(shift_size)
        self.mlp_ratio = mlp_ratio
        self.periodic_lon = True  # v1_2新增：全球经度为周期维，Shifted Window允许跨0°/360°边界交互。

        # 如果输入分辨率小于窗口大小，则取消该维度的 shift 并截断窗口大小
        # 注意：这里仅做简单的防错处理，实际使用中应由外部保证 input_resolution >= window_size
        if min(self.input_resolution) <= min(self.window_size):
            # 这里的逻辑在3D下比较复杂，通常建议在外部处理好 window_size。
            # 为保持与你提供的2D代码逻辑一致，若任一维度不足，则强制不 shift
            # (严谨的写法应逐维度判断，但通常 Swin 配置会保证尺寸足够)
            pass

        self.norm1 = norm_layer(dim)

        # 假设外部已经定义好了 WindowAttention3D
        self.attn = WindowAttention3D(
            dim, window_size=self.window_size, num_heads=num_heads,
            qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

        # 构建 Attention Mask (如果 shift_size > 0)
        # 3D 版本需要生成 (D, H, W) 的 mask
        if any(s > 0 for s in self.shift_size):
            D, H, W = self.input_resolution
            img_mask = torch.zeros((1, D, H, W, 1))  # 1 D H W 1

            # 深高宽度切片；时间shift=0时无需分区，纬度保留普通Swin边界，经度作为周期维不做边界分区。
            d_slices = (slice(0, D),) if self.shift_size[0] == 0 else (slice(0, -self.window_size[0]), slice(-self.window_size[0], -self.shift_size[0]), slice(-self.shift_size[0], None))
            h_slices = (slice(0, H),) if self.shift_size[1] == 0 else (slice(0, -self.window_size[1]), slice(-self.window_size[1], -self.shift_size[1]), slice(-self.shift_size[1], None))
            w_slices = (slice(0, W),) if self.periodic_lon else ((slice(0, W),) if self.shift_size[2] == 0 else (slice(0, -self.window_size[2]), slice(-self.window_size[2], -self.shift_size[2]), slice(-self.shift_size[2], None)))

            cnt = 0
            for d in d_slices:
                for h in h_slices:
                    for w in w_slices:
                        img_mask[:, d, h, w, :] = cnt
                        cnt += 1

            # 对 mask 进行 Padding，使其能被 window_size 整除， 这与 forward 中的逻辑必须一致
            pad_d = (self.window_size[0] - D % self.window_size[0]) % self.window_size[0]
            pad_h = (self.window_size[1] - H % self.window_size[1]) % self.window_size[1]
            pad_w = (self.window_size[2] - W % self.window_size[2]) % self.window_size[2]

            if pad_w > 0:
                img_mask = torch.cat([img_mask, img_mask[:, :, :, :pad_w, :]], dim=3) if self.periodic_lon else F.pad(img_mask, (0, 0, 0, pad_w))
            if pad_d > 0 or pad_h > 0:
                img_mask = F.pad(img_mask, (0, 0, 0, 0, 0, pad_h, 0, pad_d))

            # 调用 3D 窗口切分 (注意：这里需要依赖外部定义的 window_partition)
            mask_windows = window_partition(img_mask, self.window_size)
            mask_windows = mask_windows.view(-1, self.window_size[0] * self.window_size[1] * self.window_size[2])
            attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
            attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        else:
            attn_mask = None

        self.register_buffer("attn_mask", attn_mask)

    def forward(self, x, D, H, W):
        """
        x: (B, L, C)  Attention， 输入中 L = D*H*W
        但是为了处理 Padding，我们需要先 view 回 (B, D, H, W, C)
        """
        B, L, C = x.shape
        assert L == D * H * W, "input feature has wrong size"

        shortcut = x
        x = self.norm1(x)
        x = x.view(B, D, H, W, C)

        # 1. 动态 Padding （支持任意分辨率）
        pad_d = (self.window_size[0] - D % self.window_size[0]) % self.window_size[0]
        pad_h = (self.window_size[1] - H % self.window_size[1]) % self.window_size[1]
        pad_w = (self.window_size[2] - W % self.window_size[2]) % self.window_size[2]
        if pad_w > 0:
            x = torch.cat([x, x[:, :, :, :pad_w, :]], dim=3) if self.periodic_lon else F.pad(x, (0, 0, 0, pad_w))
        if pad_d > 0 or pad_h > 0:
            x = F.pad(x, (0, 0, 0, 0, 0, pad_h, 0, pad_d))
        _, Dp, Hp, Wp, _ = x.shape   # 记录 Pad 后的大小

        # 2. 移位 (Cyclic Shift) - 3D: dims=(1, 2, 3) 对应 D, H, W
        if any(s > 0 for s in self.shift_size):
            shifted_x = torch.roll(x, shifts=(-self.shift_size[0], -self.shift_size[1], -self.shift_size[2]),  dims=(1, 2, 3))
        else:
            shifted_x = x

        # 3. 切窗口
        x_windows = window_partition(shifted_x, self.window_size)
        x_windows = x_windows.view(-1, self.window_size[0] * self.window_size[1] * self.window_size[2], C)      # view: (B*nW, Wd*Wh*Ww, C)

        # 4. 计算 Attention (传入 mask)
        attn_windows = self.attn(x_windows, mask=self.attn_mask)

        # 5. 还原窗口
        attn_windows = attn_windows.view(-1, self.window_size[0], self.window_size[1], self.window_size[2], C)
        shifted_x = window_reverse(attn_windows, self.window_size, B,  Dp, Hp, Wp)            # 这里必须用 Dp, Hp, Wp (Pad后的尺寸) 来接收数据


        # 6. 反向移位
        if any(s > 0 for s in self.shift_size):
            x = torch.roll(shifted_x, shifts=(self.shift_size[0], self.shift_size[1], self.shift_size[2]),   dims=(1, 2, 3))
        else:
            x = shifted_x

        # 7. 移除 Padding (还原回原始尺寸)
        if pad_d > 0 or pad_h > 0 or pad_w > 0:
            x = x[:, :D, :H, :W, :].contiguous()
        x = x.view(B, D * H * W, C)

        # 8. FFN 与 残差连接
        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))

        return x

# PatchMerging:  维度： [B, D, H, W, C] => [B D H/2 W/2 2*C]
# 仅对 H/W 做 x 2 降采样，D 维度保持不变。 Padding 策略 (pad 到偶数再减半)。
class PatchMerging3D(nn.Module):
    """
       Patch Merging 层（下采样层）

       输入: (B, D, H, W, C)
       输出: (B, D, H/2, W/2, 2C)

       作用：
           - 在空间维度上进行 2×2 的下采样（H、W 各减半）
           - 通道数由 C → 2C
           - 等价于：Swin Transformer 中的“层级金字塔”下采样操作

       与 CNN 中的 stride=2 卷积作用类似，但实现方式不同：
           - 不使用卷积
           - 通过拼接 + 线性映射完成

       输入：
           x: Tensor, shape = (B, D, H, W, C)

       输出：
           x: Tensor, shape = (B, D, H/2, W/2, 2C)

       Args:
           dim (int):
               输入特征通道数 C
           norm_layer (nn.Module):
               归一化层，默认 LayerNorm
       """

    def __init__(self, input_resolution, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.input_resolution = input_resolution # 占位，保持接口一致
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)          # 用全连接层把C由4C->2C，因为是4个cat一起所以是4C
        self.norm = norm_layer(4 * dim)

    def forward(self, x):
        """ Forward function.
        Args:
            x: Input feature, tensor size (B, D, H, W, C).
        """
        B, D, H, W, C = x.shape
        # 奇数纬度仍补0，奇数经度按全球周期边界复制第0列。
        if W % 2 == 1:
            x = torch.cat([x, x[:, :, :, :1, :]], dim=3)
        if H % 2 == 1:
            x = F.pad(x, (0, 0, 0, 0, 0, 1))

        x0 = x[:, :, 0::2, 0::2, :]  # B D H/2 W/2 C
        x1 = x[:, :, 1::2, 0::2, :]  # B D H/2 W/2 C
        x2 = x[:, :, 0::2, 1::2, :]  # B D H/2 W/2 C
        x3 = x[:, :, 1::2, 1::2, :]  # B D H/2 W/2 C
        x = torch.cat([x0, x1, x2, x3], -1)  #    每2X2个patch cat到一起： B D H/2 W/2 4*C
        x = self.norm(x)        # 层归一化， (B, D, H/2, W/2, 4C)
        x = self.reduction(x)   # 全连接层，降维， (B, D, H/2, W/2, 2C)

        return x


# PatchExpand:  维度： [B, D, H/2, W/2, 2C] => [B, D, H, W, C]
# 仅对 H/W 做 x2 上采样，D 维度保持不变（与 PatchMerging 对称）。
class PatchExpand3D(nn.Module):
    """
    输入: (B, D, H, W, C)
    输出: (B, D, 2H, 2W, C/2)
    """
    def __init__(self, input_resolution, dim, dim_scale=2, norm_layer=nn.LayerNorm):
        super().__init__()
        self.input_resolution = _triple(input_resolution)  #  (D, H_in, W_in)，这里的 H_in, W_in = H/2, W/2
        self.dim = dim  # 输入通道数 dim=2C
        self.expand = nn.Linear(dim, 2 * dim, bias=False) if dim_scale == 2 else nn.Identity()     # 只为 H/W 的 2x2 重排准备通道：2C -> 4C（之后 2x2 shuffle 得到 C）
        self.norm = norm_layer(dim // dim_scale)          # 输出通道为 C = dim/2

    def forward(self, x):
        """
        Args:
            x: (B, D, H_in, W_in, C_in)
        Returns:
            x: (B, D, H_in*2, W_in*2, C_in/2)
        """
        B, D, H, W, C = x.shape
        x = self.expand(x)  # C -> 2C
        x = x.view(B, D, H, W, 2, 2, C // 2)   #  (B, D_in, H_in, W_in, C_in // 2)
        x = x.permute(0, 1, 2, 4, 3, 5, 6).contiguous()   # (B, D_in, H_in, W_in, C_in // 2)
        x = x.view(B, D, H * 2, W * 2, C // 2)   # (B, D_in, H_in, W_in, C_in // 2)， 当输入的 H_in, W_in是 23, 输出是 46
        x = self.norm(x)                       # (B, D_in, H_in*2, W_in*2, C_in/2)

        return x


# FinalPatchExpand_X4: 4倍上采样恢复原图尺寸， 维度：[B, D, H/4, W/4, C] => [B, D, H, W, C]
# 要求：D维度不变；空间扩十六倍（H、W各x4，面积x16）。
# 实现原理：通过4x4的pixel shuffle逆操作实现空间上采样
class FinalPatchExpand_X4(nn.Module):
    """
    输入: (B, D, H, W, C)
    输出: (B, D, 4H, 4W, C)
    """
    def __init__(self, input_resolution, dim, dim_scale=4, norm_layer=nn.LayerNorm):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.dim_scale = dim_scale
        self.expand = nn.Linear(dim, 16 * dim, bias=False)
        self.output_dim = dim
        self.norm = norm_layer(self.output_dim)

    def forward(self, x):
        B, D, H, W, C = x.shape
        x = self.expand(x)
        x = x.view(B, D, H, W, 4, 4, self.output_dim)
        x = x.permute(0, 1, 2, 4, 3, 5, 6).contiguous()
        x = x.view(B, D, H * 4, W * 4, self.output_dim)
        x = self.norm(x)

        return x  # [B, D, H/4, W/4, C] => [B, D, H, W, C]


# Encoder 层 (BasicLayer): 包括多层的swintransformer3d + downsampling(patchmerging)
# 充当 5D -> 3D -> 5D 的转换器
class BasicLayer3D(nn.Module):
    def __init__(self, dim, input_resolution, depth, num_heads, window_size,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., norm_layer=nn.LayerNorm, downsample=None, use_checkpoint=False):
        super().__init__()
        self.dim = dim
        self.input_resolution = _triple(input_resolution)  #
        self.depth = depth
        self.use_checkpoint = use_checkpoint
        window_size_3d = _triple(window_size)
        shift_for_odd = (0, window_size_3d[1] // 2, window_size_3d[2] // 2)  # 时间维度不移动
        self.blocks = nn.ModuleList([
            SwinTransformerBlock3D(dim=dim, input_resolution=self.input_resolution,
                                 num_heads=num_heads, window_size=window_size_3d,
                                 shift_size=(0,0,0) if (i % 2 == 0) else shift_for_odd,
                                 mlp_ratio=mlp_ratio,
                                 qkv_bias=qkv_bias, qk_scale=qk_scale,
                                 drop=drop, attn_drop=attn_drop,
                                 drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                                 norm_layer=norm_layer)
            for i in range(depth)])
        if downsample is not None:
            self.downsample = downsample(self.input_resolution, dim=dim, norm_layer=norm_layer)
        else:
            self.downsample = None

    def forward(self, x):
        B, D, H, W, C = x.shape        # Input x: (B, D, H, W, C) --- 5D
        x_flat = x.view(B, -1, C)       # 1. 压扁进 Swin Block (B, L, C)

        # 执行swin block
        for blk in self.blocks:
            if self.use_checkpoint:
                x_flat = checkpoint.checkpoint(blk, x_flat, D, H, W)
            else:
                x_flat = blk(x_flat, D, H, W)  # 显式传入 D, H, W

        # 2. 还原回 5D (B, D, H, W, C)
        x = x_flat.view(B, D, H, W, C)

        # 关键:保存 Skip Connection 特征 (在 Downsample 之前!)
        x_skip = x

        # 3. Downsample (PatchMerging 接收 5D，输出 5D)
        if self.downsample is not None:
            x = self.downsample(x)

        return x, x_skip  # 返回 (下采样后的特征, 下采样前的特征)， 5D


# Decoder 层 (BasicLayer3D_up)
# 同样充当 5D -> 3D -> 5D 转换器
class BasicLayer3D_up(nn.Module):
    def __init__(self, dim, input_resolution, depth, num_heads, window_size,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., norm_layer=nn.LayerNorm, upsample=None, use_checkpoint=False):
        super().__init__()
        self.dim = dim
        self.input_resolution = _triple(input_resolution)
        self.depth = depth
        self.use_checkpoint = use_checkpoint
        window_size_3d = _triple(window_size)
        shift_for_odd = (0, window_size_3d[1] // 2, window_size_3d[2] // 2)  # 时间维度不移动
        self.blocks = nn.ModuleList([
            SwinTransformerBlock3D(dim=dim, input_resolution=self.input_resolution,
                                 num_heads=num_heads, window_size=window_size_3d,
                                 shift_size=(0,0,0) if (i % 2 == 0) else shift_for_odd,
                                 mlp_ratio=mlp_ratio,
                                 qkv_bias=qkv_bias, qk_scale=qk_scale,
                                 drop=drop, attn_drop=attn_drop,
                                 drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                                 norm_layer=norm_layer)
            for i in range(depth)])
        if upsample is not None:
            self.upsample = PatchExpand3D(self.input_resolution, dim=dim, dim_scale=2, norm_layer=norm_layer)
        else:
            self.upsample = None

    def forward(self, x):
        B, D, H, W, C = x.shape         # Input x: (B, D, H, W, C) --- 5D
        x_flat = x.view(B, -1, C)         # 1. 压扁进 Swin Block
        for blk in self.blocks:
            if self.use_checkpoint:
                x_flat = checkpoint.checkpoint(blk, x_flat, D, H, W)
            else:
                x_flat = blk(x_flat, D, H, W)
        x = x_flat.view(B, D, H, W, C)        # 2. 还原回 5D
        if self.upsample is not None:  # 3. Upsample (PatchExpand 接收 5D，输出 5D)
            x = self.upsample(x)

        return x  # Output: 5D


# Swin Transformer U-Net 3D
class SwinTransformerSys3D(nn.Module):
    def __init__(self,
                 img_size=img_size,
                 patch_size=patch_size,
                 in_chans=in_channels,
                 out_chans=out_channels,
                 embed_dim=embed_dim,
                 depths=depths,
                 num_heads=num_heads,
                 window_size=window_size,
                 mlp_ratio=4.,
                 qkv_bias=True,
                 qk_scale=None,
                 drop_rate=0.,
                 attn_drop_rate=0.,
                 drop_path_rate=0.1,
                 norm_layer=nn.LayerNorm,
                 ape=False,
                 patch_norm=True,
                 use_checkpoint=False,
                 final_upsample="expand_first", **kwargs):
        super().__init__()

        self.out_chans = out_chans
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.ape = ape
        self.patch_norm = patch_norm
        self.num_features = int(embed_dim * 2 ** (self.num_layers - 1))
        self.mlp_ratio = mlp_ratio
        self.final_upsample = final_upsample

        # 1. 构建 Patch Embed
        self.patch_embed = PatchEmbed3D(
            img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)

        # 获取最原始的 Patch 分辨率 (例如 D=6, H=180, W=360)
        self.patches_resolution = self.patch_embed.patches_resolution
        num_patches = self.patch_embed.num_patches

        # v1_1新增：可学习的绝对预报时效嵌入，形状为(1,D_p,1,1,C)，在空间位置间共享。
        self.lead_time_embed = nn.Parameter(torch.zeros(1, self.patches_resolution[0], 1, 1, embed_dim))

        # 2. 绝对位置编码
        if self.ape:
            self.absolute_pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
            trunc_normal_(self.absolute_pos_embed, std=.02)
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        # 3. 构建 Encoder (Layers)
        # 0层: H/4 -> H/8
        # 1层: H/8 -> H/16
        # 2层: H/16 -> H/32 (新增的下采样)
        # 3层: H/32 (Bottleneck, 不做下采样)
        # 迭代式计算 Encoder 每一层的真实分辨率
        self.layers = nn.ModuleList()
        self.encoder_resolutions = [] # 存储每一层准确的 (D, H, W)
        # 初始化当前分辨率
        curr_D, curr_H, curr_W = self.patches_resolution
        for i_layer in range(self.num_layers):
            # 记录当前层将要处理的分辨率
            # 例如: Layer0=180, Layer1=90, Layer2=45, Layer3=23 (而不是22!)
            self.encoder_resolutions.append((curr_D, curr_H, curr_W))
            layer = BasicLayer3D(dim=int(embed_dim * 2 ** i_layer),
                                 input_resolution=(curr_D, curr_H, curr_W),  # 使用迭代计算出的精确分辨率, (6, 180开始逐层减半，360开始逐层减半)
                               depth=depths[i_layer],
                               num_heads=num_heads[i_layer],
                               window_size=window_size,
                               mlp_ratio=self.mlp_ratio,
                               qkv_bias=qkv_bias, qk_scale=qk_scale,
                               drop=drop_rate, attn_drop=attn_drop_rate,
                               drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                               norm_layer=norm_layer,
                               # 注意：PatchMerging 会对奇数输入做 pad 后再降采样
                               downsample=PatchMerging3D if (i_layer < self.num_layers - 1) else None,  # num_layers = 3时，在第0到1层，swin后续跟两倍降采样，第2层只做swin。
                               use_checkpoint=use_checkpoint)
            self.layers.append(layer)
            # 模拟 PatchMerging 的逻辑更新分辨率： (H+1)//2, 只有在非最后一层时才做下采样计算
            if i_layer < self.num_layers - 1:
                curr_H = (curr_H + 1) // 2
                curr_W = (curr_W + 1) // 2

        self.num_features = int(embed_dim * 2 ** (self.num_layers - 1))
        self.norm = norm_layer(self.num_features)

        # 4. 构建 Decoder (Layers_up) 和 跳层融合准备,  使用 Encoder 记录的准确分辨率
        # 0层: Bottom-up 纯上采样 H/32 -> H/16
        # 1层: 拼接 H/16 -> H/8
        # 2层: 拼接 H/8 -> H/4
        # 3层: 拼接 H/4 -> (结束, 交给Final)
        self.layers_up = nn.ModuleList()
        self.concat_back_dim = nn.ModuleList()
        self.norm_up = norm_layer(self.embed_dim)

        for i_layer in range(self.num_layers):
            enc_idx = self.num_layers - 1 - i_layer       # i_layer: 0 (最底层), 1, 2, 3 (最顶层), 对应的 Encoder 层索引 (倒序)
            dim_idx = enc_idx            # Decoder 的输入 dim 对应 Encoder 该层的输出 dim
            curr_dim = int(embed_dim * 2 ** dim_idx)

            # 获取该层 Decoder 应该工作的分辨率
            # Decoder L0 (Bottleneck上采样) 实际上是在 Encoder 最后一层的分辨率上工作
            # Decoder L1 实际上是在 Encoder 倒数第二层的分辨率上工作 (为了和 Skip Connection 对齐)

            # 直接读取刚才存好的分辨率
            if i_layer == 0:
                # 第一层 Decoder (Upsample only)，输入分辨率等于 Encoder 最后一层分辨率
                # 例如输入 23
                res_config = self.encoder_resolutions[-1]
            else:
                # 后续层，输入的是上一层 PatchExpand 的结果，
                # 但需要它对齐 Skip Connection 的分辨率，所以直接用 Encoder 对应层的分辨率初始化
                # 例如 Layer 1 对应 Encoder[2] (45) -> 45
                res_config = self.encoder_resolutions[enc_idx]
            # 拼接层
            if i_layer > 0:
                self.concat_back_dim.append(nn.Linear(2 * curr_dim, curr_dim))  # 拼接之后2C变C
            else:
                self.concat_back_dim.append(nn.Identity())   # 占位符

            if i_layer == 0:  # decoder的第一层只有PatchExpand3D，没有swin
                layer_up = PatchExpand3D( input_resolution=res_config,  dim=curr_dim, dim_scale=2, norm_layer=norm_layer)      # 第一层只做上采样
            else:
                # num_layers = 3时， 在decoder的从下往上第1层做swin + 2倍空间上采样PatchExpand3D, 到第2层时，swin后续跟一个4倍空间上采样PatchExpand3D。
                layer_up = BasicLayer3D_up(
                    dim=curr_dim,
                    input_resolution=res_config,
                    depth=depths[dim_idx],
                    num_heads=num_heads[dim_idx],
                    window_size=window_size,
                    mlp_ratio=self.mlp_ratio,
                    qkv_bias=qkv_bias, qk_scale=qk_scale,
                    drop=drop_rate, attn_drop=attn_drop_rate,
                    drop_path=dpr[sum(depths[:dim_idx]):sum(depths[:dim_idx + 1])],
                    norm_layer=norm_layer,
                    upsample=PatchExpand3D if (i_layer < self.num_layers - 1) else None,
                    use_checkpoint=use_checkpoint
                )
            self.layers_up.append(layer_up)

        # 5. 最终输出层
        if self.final_upsample == "expand_first":
            self.up = FinalPatchExpand_X4(input_resolution=self.encoder_resolutions[0], dim=embed_dim, dim_scale=4, norm_layer=norm_layer)
            self.output = nn.Conv3d(in_channels=embed_dim, out_channels=self.out_chans, kernel_size=1, bias=False)  #  Conv3d

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    # 前向传播阶段 1: Encoder (编码器)
    def forward_features(self, x):
        x = self.patch_embed(x)   # x: (B, C, D, H, W)-> (B, D, H/4, W/4, C) --- 5D
        if x.shape[1] != self.lead_time_embed.shape[1]:
            raise ValueError(f"Patch后的时间步数{x.shape[1]}与lead-time embedding长度{self.lead_time_embed.shape[1]}不一致")
        x = x + self.lead_time_embed   # v1_1新增：显式注入每个预报时效的绝对身份，空间维自动广播。
        if self.ape:           # 把 (B, L, C) 的 APE 加到 (B, D, H, W, C) 的 x 上
            x_flat = x.view(x.shape[0], -1, x.shape[-1])         # 1. 展平空间维度: (B, D, H, W, C) -> (B, L, C)
            x_flat = x_flat + self.absolute_pos_embed            # 2. 加上位置编码 (1, L, C)
            x = x_flat.view(x.shape)              # 3. 恢复 5D: (B, L, C) -> (B, D, H, W, C)
        x = self.pos_drop(x)

        x_downsample = []
        for layer in self.layers:
            x, x_skip = layer(x)   # 5D -> 5D
            x_downsample.append(x_skip)  # x 是进入下一层的输入(已降采样)，x_skip 是当前层的高频特征(未降采样)， 5D  (B, D, H, W, C)
        x = self.norm(x)  # LayerNorm supports (B, ..., C)
        return x, x_downsample

    # 前向传播阶段 2: Decoder (解码器) + Skip Connection， forward_up_features(解码器 + 自动裁剪)
    def forward_up_features(self, x, x_downsample):
        # x: Bottleneck Output (B, D, H, W, C) -- 5D， x_downsample: List of 5D tensors
        for inx, layer_up in enumerate(self.layers_up):
            if inx == 0:    # decoder中从下往上数的层数
                x = layer_up(x)        # 第一层 layer_up 是 PatchExpand3D，直接吃 5D, 第一层只做上采样，x 是 Bottleneck 的输出 (如 23)， layer_up(x) 会将其变成 (46)
            else:
                # 1. 取出 Skip Feature (5D)， 取出 Encoder 对应层存下的特征 (如 45)
                skip_feature = x_downsample[self.num_layers - 1 - inx]   # 4-1-1 = 2， 4-1-2 = 1， x_downsample[2]， x_downsample[1]， x_downsample[0]

                # 2. 自动裁剪 (解决 Decoder 上采样 46 vs Encoder 45 的问题)
                # 即使初始化对了，运行时 PatchExpand 可能会多出 1 个像素 (23*2=46)，而 Skip 是 45
                if x.shape[2:] != skip_feature.shape[2:]:
                    x = x[:, :, :skip_feature.shape[2], :skip_feature.shape[3], :]

                # 3. 拼接
                x = torch.cat([x, skip_feature], -1)  # (B, D, H, W, 2C)
                x = self.concat_back_dim[inx](x)          # 4. 线性融合 (Linear 支持最后一维操作，所以支持 5D)
                x = layer_up(x)                # 5. 送入 Layer (BasicLayer_up 接收 5D)
        x = self.norm_up(x)
        return x


    def forward(self, x):
        D_raw, H_raw, W_raw = x.shape[2], x.shape[3], x.shape[4]      # Input: (B, C, D, H, W)
        x, x_downsample = self.forward_features(x)
        x = self.forward_up_features(x, x_downsample)
        x = self.up(x)  # Final x4
        x = x.permute(0, 4, 1, 2, 3)  # (B, C, D, H, W)
        x = self.output(x)

        # 最后的插值对齐到原始输入尺寸 (因为 PatchEmbed/Expand 可能会丢掉边缘像素)
        if x.shape[2:] != (D_raw, H_raw, W_raw):
            x = F.interpolate(x, size=(D_raw, H_raw, W_raw), mode="trilinear", align_corners=False)  # align_corners= False, 几何中心对齐，缩放更均匀、更科学

        return x

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)



# ===================== 测试代码 =====================
if __name__ == "__main__":
    # 1. 初始化模型（可自定义参数覆盖全局配置）
    model = SwinTransformerSys3D(
        img_size=(time_steps, lat_size, lon_size),  
        patch_size=patch_size,
        in_chans=in_channels,
        out_chans=out_channels,
        embed_dim=embed_dim,
        depths=depths,
        num_heads=num_heads,
        window_size=window_size )

    # 2. 将模型放入 GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # 3. 模拟输入
    x = torch.randn(1, in_channels, time_steps, lat_size, lon_size).to(device)

    # 4. 前向传播
    # 开启不计算梯度模式 (节省大量显存)
    print("开始推理...")
    with torch.no_grad():
        y = model(x)
        print(f"输出维度：{y.shape}")
        
        # 如果还要用 summary，也要包在 no_grad 里，且可能需要清空缓存
        try:
            torch.cuda.empty_cache() # 清理碎片
            summary(model, (in_channels, time_steps, lat_size, lon_size))
            print("SwinUNet参数数量:", count_params(model))


            
        except Exception as e:
            print(f"Summary 失败 (可能是显存不足): {e}")
        
