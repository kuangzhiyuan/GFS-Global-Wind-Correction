"""Global PE100六时效IWW：严格沿用原Global MAE计算与训练协议。
仅替换风速损失为IWW对照；模型、数据、u/v/p、PDE及原sqrt保留。
训练2015—2022、2023验证选模；2024按原版每轮无梯度监测，不参与选模。
验证采样、批次/月/全年均值、早停、调度顺序和40轮存档均恢复原Global。
本实验从同一Global MAE PE100母模型全参数微调，30轮/lr1e-5。
提交沿用sbatch xx.sh；配置在前部。SMOKE缩为三个单月小样并隔离保存。
训练SST和辅助密度2015—2024气候态均沿用原Global；测试使用原landcover。
"""

# ===================== 所有可改选项放在这里 =====================
ROUTE = 'finetune'
RUN_MODE = "FULL"  # FULL / SMOKE
RESUME = False
MODEL_ROOT = './checkpoints/ug_hvw'
# best.pt / last.pt / logs均在本实验目录；save_interval沿用Global的40。
SETTINGS = {'seed': 12,
 'batchsize': 1,
 'epochs': 30,
 'num_workers': 1,
 'master_port': 0,
 'lr': 1e-05,
 'weight_decay': 0.0,
 'lr_gamma': 0.9,
 'img_size': [6, 721, 1440],
 'patch_size': [1, 4, 4],
 'window_size': [6, 9, 9],
 'in_channels': 3,
 'out_channels': 3,
 'embed_dim': 48,
 'depths': [2, 2, 2],
 'num_heads': [3, 6, 8],
 'wloss_u': 1.0,
 'wloss_v': 1.0,
 'wloss_p': 1.0,
 'wloss_ws': 1.0,
 'wloss_pex': 100.0,
 'wloss_pey': 100.0,
 'start_quantiles_by_lead': [89.0, 90.0, 90.0, 90.0, 89.0, 88.0],  # 2023 validation thresholds in 0/24/48/72/96/120 h order
 'end_quantile': 99.0,
 'max_weight': 5.0,
 'underforecast_full': 0.0,  # 只要少报就用足附加权重
 'normalize_by_weight': 1,
 'pde_polar_exclude_deg': 5.0,
 'pde_diag_enabled': 1,
 'pde_diag_every_n_calls': 200,
 'pde_diag_max_samples': 65536,
 'loss_contrib_diag_enabled': 1,
 'loss_contrib_diag_every_n_months': 2,
 'loss_contrib_diag_max_sample_elements': 262144,
 'early_stop_patience': 10,
 'early_stop_delta': 0.001,
 'selection_metric': 'loss_all',
 'save_interval': 40,
 'print_interval': 15,
 'train_year_start': 2015,
 'train_year_end': 2022,
 'val_year': 2023,
 'smoke_train_months': ['201501'],
 'smoke_val_months': ['202301'],
 'smoke_samples_per_month': 8,
 'path_data_gfs': './data/processed',
 'path_data_era5': './data/processed',
 'path_norm_gfs': './data/processed',
 'path_norm_era5': './data/processed',
 'path_sst_mask': './data/ancillary/SST_2025010100.nc',
 'path_rio_clim': './data/processed/rio_climatology_2015_2024.zarr',
 'path_ws_percentiles': './data/processed/era5_ws10m_global_ocean_percentile1_99_2015_2022_allleads.zarr',
 'path_pretrained': './checkpoints/swinunet_mae.pt',
 'underforecast_start': 0.0,
 'curve_power': 0.5,
 'smooth_quantile': False,
 'gpu_id': '0,1,2,3',
 'test_year': 2024,
 'smoke_test_months': ['202401']}
# ===================== 以下为实现，通常不用修改 =====================

import os
# 先设置环境变量
os.environ['CUDNN_V8_API_ENABLED'] = '0'
os.environ['CUDNN_LOGINFO_DBG'] = '0'
# 添加这行，更彻底禁用
os.environ['CUDNN_LOGDEST_DBG'] = '/dev/null'
import sys
import random
import h5py
# 添加zarr相关库
import zarr
import numcodecs
import torch
torch.backends.cudnn.enabled = False  # 必须为False才能禁用
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.backends.cuda.matmul.allow_tf32 = False  # 禁用TF32
import numpy as np
import pandas as pd
import torch.utils.data as data
from collections import defaultdict
# from torch.cuda.amp import autocast, GradScaler
from torch.optim.lr_scheduler import ExponentialLR
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist
import torch.multiprocessing as mp
from multiprocessing import Pool
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict
import argparse
from torch.utils.tensorboard import SummaryWriter  
import xarray as xr  #
import gc
import time  
import json
from datetime import datetime
from model import SwinTransformerSys3D  # v1_2=lead-time embedding + 经度周期边界，其余模型结构不变。
import physics_loss as pde_losses
from physics_loss import *


# ===================== 显存打印工具函数（仅主进程执行） =====================
def print_gpu_memory(rank, stage=""):
    """打印指定GPU的显存占用（仅主进程执行）
    Args:
        rank: 进程rank（仅rank=0打印）
        stage: 标记当前阶段（如"模型初始化后""Epoch 1训练前"）
    """
    if rank != 0:
        return
    # 单位转换：字节 → GB
    allocated = torch.cuda.memory_allocated() / (1024 ** 3)
    max_allocated = torch.cuda.max_memory_allocated() / (1024 ** 3)
    cached = torch.cuda.memory_reserved() / (1024 ** 3)
    print(f"\n【显存占用-{stage}】已用显存: {allocated:.2f} GB | 峰值显存: {max_allocated:.2f} GB | 缓存显存: {cached:.2f} GB")
    # 重置峰值显存统计（方便下一次统计）
    torch.cuda.reset_peak_memory_stats()


def _safe_tb_name(value):
    """将诊断分组名称转换为稳定的TensorBoard标签。"""
    name = str(value)
    replacements = (("/", "_"), ("|", "abs"), ("<=", "le"), (">=", "ge"), ("<", "lt"), (">", "gt"), ("=", "eq"), (" ", ""))
    for old, new in replacements:
        name = name.replace(old, new)
    return name


def configure_pde_losses(config, rank):
    """在每个DDP进程中设置physics_loss的模块级PDE参数。"""
    if not 0.0 <= config.pde_polar_exclude_deg < 90.0:
        raise ValueError("pde_polar_exclude_deg必须满足0<=值<90")
    if config.pde_diag_every_n_calls < 1:
        raise ValueError("pde_diag_every_n_calls必须大于等于1")
    if config.pde_diag_max_samples < 1:
        raise ValueError("pde_diag_max_samples必须大于等于1")
    pde_losses.PDE_POLAR_EXCLUDE_DEG = float(config.pde_polar_exclude_deg)
    pde_losses.PDE_DIAGNOSTICS_ENABLED = bool(config.pde_diag_enabled)
    pde_losses.PDE_DIAGNOSTICS_EVERY_N_CALLS = int(config.pde_diag_every_n_calls)
    pde_losses.PDE_DIAGNOSTICS_MAX_SAMPLES = int(config.pde_diag_max_samples)
    pde_losses.reset_pde_diagnostics()
    if rank == 0:
        print(f"PDE配置：排除极区={config.pde_polar_exclude_deg}° | 诊断={bool(config.pde_diag_enabled)} | 间隔={config.pde_diag_every_n_calls}个训练batch | 最大抽样={config.pde_diag_max_samples}")


def log_new_pde_diagnostics(writer, jsonl_path, global_step, last_call_index):
    """把physics_loss中新产生的训练诊断写入TensorBoard和JSONL。"""
    if writer is None or jsonl_path is None:
        return
    diagnostics = pde_losses.get_pde_diagnostics(reset=False)
    for equation_name in ("u", "v"):
        history = diagnostics.get(equation_name, [])
        if not history:
            continue
        entry = history[-1]
        if entry.get("mode") != "train":
            continue
        call_index = int(entry["call_index"])
        if call_index <= last_call_index[equation_name]:
            continue
        last_call_index[equation_name] = call_index
        prefix = f"PDEDiag/{equation_name}"
        residual_stats = entry.get("residual", {})
        for metric_name in ("mean", "abs_mean", "value_rms", "area_weighted_abs_mean_sample"):
            value = residual_stats.get(metric_name)
            if value is not None:
                writer.add_scalar(f"{prefix}/residual/{metric_name}", value, global_step)
        for quantile_name, value in residual_stats.get("abs_quantiles", {}).items():
            writer.add_scalar(f"{prefix}/residual/{quantile_name}", value, global_step)
        for term_name, term_stats in entry.get("terms", {}).items():
            for metric_name in ("mean", "abs_mean", "value_rms", "term_node_grad_rms_sample", "grad_times_value_rms_sample"):
                value = term_stats.get(metric_name)
                if value is not None:
                    writer.add_scalar(f"{prefix}/terms/{term_name}/{metric_name}", value, global_step)
            for quantile_name, value in term_stats.get("abs_quantiles", {}).items():
                writer.add_scalar(f"{prefix}/terms/{term_name}/{quantile_name}", value, global_step)
        for group_name, group_values in entry.get("stratified_residual", {}).items():
            safe_group_name = _safe_tb_name(group_name)
            for bin_name, bin_stats in group_values.items():
                value = bin_stats.get("abs_mean_sample")
                if value is not None:
                    writer.add_scalar(f"{prefix}/stratified/{safe_group_name}/{_safe_tb_name(bin_name)}", value, global_step)
        output_entry = dict(entry)
        output_entry["global_train_step"] = int(global_step)
        with open(jsonl_path, "a", encoding="utf-8") as file:
            file.write(json.dumps(output_entry, ensure_ascii=False) + "\n")

# ===================== 1. 全局配置 & 工具函数（显存优化+随机种子+分布式+文件名列表） =====================
def seed_everything(seed):
    """固定随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False  # 关闭benchmark，减少显存占用


def init_distributed(rank, world_size, master_port):
    """初始化分布式训练（显存优化：单进程单GPU，避免显存竞争）"""
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = master_port
    dist.init_process_group(backend='nccl', rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)
    return torch.device("cuda", rank)
    

def generate_month_indices(start_year, start_month, end_year, end_month):
    """生成YYYYMM格式的月份列表（适配月度H5文件命名）"""
    months = []
    year = start_year
    month = start_month
    while (year < end_year) or (year == end_year and month <= end_month):
        months.append(f"{year}{month:02d}")  # 格式化为YYYYMM（如201501）
        month += 1
        if month > 12:
            month = 1
            year += 1
    return months

# ===================== 2. 数据处理模块（适配月度+global_stats+海陆mask+网格参数+密度信息） =====================
def load_zarr_norm_params(norm_path):
    """加载global_stats标准化参数（Zarr格式）
    Returns: mean(6,), std(6,) （分6个时间步的标准化参数）
    """
    if not os.path.exists(norm_path):
        raise FileNotFoundError(f"标准化Zarr文件不存在: {norm_path}")
    
    root = zarr.open_group(norm_path, mode='r')
    if 'global_stats' not in root:
        raise KeyError(f"标准化Zarr文件{norm_path}中无'global_stats'键")
    
    global_stats = root['global_stats'][:].astype('float32')
    if global_stats.shape != (4, 6):
        raise ValueError(f"global_stats维度错误！期望(4,6)，实际{global_stats.shape}")
    
    mean = global_stats[0]  # 第0维：6个时间步的均值
    std = global_stats[1]   # 第1维：6个时间步的标准差

    return mean, std


def normalize_data(data, mean, std):
    """按时间步标准化（支持NumPy和torch张量）"""
    # 如果是numpy数组，在numpy中处理
    if isinstance(data, np.ndarray):
        # 确保mean/std是numpy
        if torch.is_tensor(mean):
            mean = mean.cpu().numpy()
        if torch.is_tensor(std):
            std = std.cpu().numpy()
        
        # 扩展维度
        if mean.ndim == 1 and mean.shape[0] == 6:
            mean = mean.reshape(1, 6, 1, 1)
            std = std.reshape(1, 6, 1, 1)
        
        return (data - mean) / std
    else:
        # torch张量处理
        mean = torch.tensor(mean).to(data.device)
        std = torch.tensor(std).to(data.device)
        mean_expand = mean.unsqueeze(0).unsqueeze(2).unsqueeze(3)  # (1,6,1,1)
        std_expand = std.unsqueeze(0).unsqueeze(2).unsqueeze(3)
        
        return (data - mean_expand) / std_expand

def denormalize_data(data, mean, std):
    """按时间步反标准化（支持NumPy和torch张量）"""
    # 如果是numpy数组，在numpy中处理
    if isinstance(data, np.ndarray):
        # 确保mean/std是numpy
        if torch.is_tensor(mean):
            mean = mean.cpu().numpy()
        if torch.is_tensor(std):
            std = std.cpu().numpy()
        # 扩展维度
        if data.ndim == 4:  # [N, 6, 721, 1440]
            if mean.ndim == 1 and mean.shape[0] == 6:
                mean = mean.reshape(1, 6, 1, 1)
                std = std.reshape(1, 6, 1, 1)
        elif data.ndim == 5:  # [N, var, 6, 721, 1440]
            if mean.ndim == 1 and mean.shape[0] == 6:
                mean = mean.reshape(1, 1, 6, 1, 1)
                std = std.reshape(1, 1, 6, 1, 1)
        
        return data * std + mean
    else:
        # torch张量处理
        mean = torch.tensor(mean).to(data.device)
        std = torch.tensor(std).to(data.device)
        
        # 扩展维度
        if data.ndim == 4:  # [N, 6, 721, 1440]
            mean_expand = mean.unsqueeze(0).unsqueeze(2).unsqueeze(3)
            std_expand = std.unsqueeze(0).unsqueeze(2).unsqueeze(3)
        elif data.ndim == 5:  # [N, var, 6, 721, 1440)
            mean_expand = mean.unsqueeze(0).unsqueeze(0).unsqueeze(3).unsqueeze(4)
            std_expand = std.unsqueeze(0).unsqueeze(0).unsqueeze(3).unsqueeze(4)
        else:
            raise ValueError(f"不支持的数据维度: {data.ndim}")
        return data * std_expand + mean_expand

def load_sst_mask(sst_path):
    """加载NC格式的全球SST海陆mask（True=陆地，False=海洋）
    Returns: numpy [721, 1440] (bool)
    逻辑：
    1. 读取NC文件中的SST数据（维度721×1440）
    2. 翻转纬度顺序（将原纬度从"90→-90"转为"-90→90"）
    3. 以"SST<0"判定为陆地
    """
    if not os.path.exists(sst_path):
        raise FileNotFoundError(f"SST NC文件不存在: {sst_path}")
    with xr.open_dataset(sst_path) as ds:
        if 'sst' not in ds.keys():
            raise KeyError(f"SST NC文件{sst_path}中无'sst'变量")
        sst_data = ds['sst'].values.astype('float32')  # 转为float32节省显存
    sst_data = np.squeeze(sst_data)  # 移除所有axis=1的维度（如时间维、层级维等）
    sst_data = sst_data[::-1, :]  # 对纬度维度（第0维）反转
    landmask = np.isnan(sst_data)    # 生成海陆mask：nan的区域判定为陆地
    
    return landmask


def create_tensor_4d(data, batch_size, nleads):
    """
    扩展2D张量为4D（适配批次和时间步），同时支持NumPy数组和torch张量
    Args:
        tensor: 2D张量或数组 [nlat, nlon] (支持torch.bool或np.bool_)
        batch_size: 批次大小（int）
        nleads: 预报时间步数（int）
    Returns:
        4D 张量或数组 [batch_size, nleads, nlat, nlon] (保持输入类型)
    """
    # 如果是NumPy数组
    if isinstance(data, np.ndarray):
        # 扩展维度：2D→4D（新增batch和nleads维度）
        data_4d = data[np.newaxis, np.newaxis, :, :]  # [nlat, nlon] → [1, 1, nlat, nlon]
        data_4d = np.broadcast_to(data_4d, (batch_size, nleads, data.shape[0], data.shape[1]))
        return data_4d
    # 如果是torch张量
    elif torch.is_tensor(data):
        # 扩展维度：2D→4D（新增batch和nleads维度）
        data_4d = data.unsqueeze(0).unsqueeze(0)  # [nlat, nlon] → [1, 1, nlat, nlon]
        data_4d = data_4d.expand(batch_size, nleads, -1, -1)  # 广播扩展
        return data_4d
    
    else:
        raise TypeError(f"不支持的tensor类型: {type(data)}，期望np.ndarray或torch.Tensor")


def precompute_global_grid_params():
    """预计算全球网格固定参数（仅执行一次，避免函数内重复计算）"""
    lat = np.linspace(-90, 90, 721)  # 全球纬度数组（-90° → 90°，共721个点）
    cos_lat = np.cos(np.pi / 180 * lat)
    pole_indices = [0, len(lat) - 1]  # 找到lat=±90°的索引（数组首尾），假设lat[0]=-90°, lat[-1]=90°
    cos_lat[pole_indices] = [np.cos(np.pi / 180 * (-89.9)), np.cos(np.pi / 180 * (89.9))]  # 用±89.9代替
    dx = 111200 * cos_lat * 0.25
    dx = dx[:, np.newaxis].repeat(1440, axis=1)  # 扩展到(721, 1440)
    f = 2 * 7.29e-5 * np.sin(np.pi / 180 * lat)  # 科氏参数f = 2Ωsin(纬度弧度)（Ω=7.29e-5 rad/s）(721,)
    f = f[:, np.newaxis].repeat(1440, axis=1)  # 扩展到(721, 1440)（每个纬圈f相同）
    dy = 111200 * 0.25  # dy: 固定（纬度分辨率，单位：m）约27800m
    dt = 60 * 60 * 24  # dt: 时间步长（单位：s，24小时）
    # 预计算纬度权重,只算一次
    lat_weights = cos_lat.astype('float32')

    # 转换为torch张量
    return (
        torch.tensor(f, dtype=torch.float32),
        torch.tensor(dx, dtype=torch.float32),
        torch.tensor(dy, dtype=torch.float32),
        torch.tensor(dt, dtype=torch.float32),
        torch.tensor(lat_weights, dtype=torch.float32)

    )


def _sample_grad_vector(grad_tensor, max_elements):
    """从完整输出端梯度中确定性抽样，用于低显存估计梯度方向余弦相似度。"""
    flat = grad_tensor.detach().reshape(-1)
    n = int(flat.numel())
    max_elements = max(int(max_elements), 1)
    if n <= max_elements:
        return flat.float().clone()
    stride = (n + max_elements - 1) // max_elements
    return flat[::stride][:max_elements].float().clone()


def diagnose_loss_output_gradients(net_out_bias, loss_mae, loss_pe, max_sample_elements=262144):
    """
    低频诊断Base MAE与“已计入wloss_pex/wloss_pey后的PDE分支”注入模型输出端
    Y=net_out_bias的反向梯度强度。

    记录：
      - 完整输出张量上的 ||dL/dY||_2、RMS、|grad|均值；
      - U/V/P三个输出通道各自的L2范数及PDE/MAE比值；
      - MAE与PDE输出梯度方向的抽样余弦相似度。

    注意：这里不是全模型参数梯度逐分支分解。正常训练随后仍只执行一次total loss.backward()。
    """
    diagnostics = {}
    branch_samples = {}
    branch_grads = {}
    branch_losses = (("mae", loss_mae), ("pde", loss_pe))
    output_numel = max(int(net_out_bias.numel()), 1)

    for branch_name, branch_loss in branch_losses:
        branch_grad = torch.autograd.grad(
            branch_loss,
            net_out_bias,
            retain_graph=True,
            create_graph=False,
            allow_unused=True,
        )[0]

        if branch_grad is None:
            diagnostics[f"{branch_name}_out_grad_l2"] = 0.0
            diagnostics[f"{branch_name}_out_grad_rms"] = 0.0
            diagnostics[f"{branch_name}_out_grad_abs_mean"] = 0.0
            for ch_name in ("u", "v", "p"):
                diagnostics[f"{branch_name}_{ch_name}_out_grad_l2"] = 0.0
            branch_samples[branch_name] = torch.zeros(1, device=net_out_bias.device, dtype=torch.float32)
            branch_grads[branch_name] = None
            continue

        grad_detached = branch_grad.detach()
        grad_l2 = torch.linalg.vector_norm(grad_detached)
        diagnostics[f"{branch_name}_out_grad_l2"] = float(grad_l2.item())
        diagnostics[f"{branch_name}_out_grad_rms"] = float((grad_l2 / (output_numel ** 0.5)).item())
        diagnostics[f"{branch_name}_out_grad_abs_mean"] = float(grad_detached.abs().mean().item())

        for ch_idx, ch_name in enumerate(("u", "v", "p")):
            ch_grad = grad_detached[:, ch_idx]
            diagnostics[f"{branch_name}_{ch_name}_out_grad_l2"] = float(torch.linalg.vector_norm(ch_grad).item())

        branch_samples[branch_name] = _sample_grad_vector(grad_detached, max_sample_elements)
        branch_grads[branch_name] = grad_detached
        del branch_grad

    mae_l2 = max(diagnostics["mae_out_grad_l2"], 1.0e-30)
    diagnostics["pde_to_mae_out_grad_l2"] = diagnostics["pde_out_grad_l2"] / mae_l2

    for ch_name in ("u", "v", "p"):
        mae_ch = max(diagnostics[f"mae_{ch_name}_out_grad_l2"], 1.0e-30)
        diagnostics[f"pde_to_mae_{ch_name}_out_grad_l2"] = diagnostics[f"pde_{ch_name}_out_grad_l2"] / mae_ch

    a = branch_samples["mae"]
    b = branch_samples["pde"]
    n = min(int(a.numel()), int(b.numel()))
    if n < 1:
        diagnostics["cos_mae_pde_sample"] = 0.0
    else:
        a = a[:n]
        b = b[:n]
        denom = torch.linalg.vector_norm(a) * torch.linalg.vector_norm(b)
        diagnostics["cos_mae_pde_sample"] = 0.0 if float(denom.item()) <= 1.0e-30 else float(torch.dot(a, b).div(denom).item())

    return diagnostics

def load_zarr_rio_clim(rio_clim_path):
    """加载气候态空气密度文件（Zarr格式）
       维度：(12,721,1440) → 对应1-12月
       陆地为nan,可用固定值如1.25填充.
       返回维度：(12,721,1440)
    """
    if not os.path.exists(rio_clim_path):
        raise FileNotFoundError(f"密度气候态Zarr文件不存在: {rio_clim_path}")

    root = zarr.open_group(rio_clim_path, mode='r')
    if 'rio' not in root:
        raise KeyError(f"密度Zarr文件中无'rio'变量")
    
    rio_clim = root['rio'][:].astype('float32')  # (12, 721, 1440)
    rio_clim[np.isnan(rio_clim)] = 1.25  # 填充陆地,后续用于计算损失函数避免报错

    return torch.tensor(rio_clim, dtype=torch.float32)

# ===================== 3. 数据生成器（构建月份逐样本索引类+多变量拼接，务必注意不要append tensor，numpy处理之后再用torch转换）

"""
WeatherDataset类是与一个月份绑定，因为它需要知道这个月有哪些样本（时间步）。但是，它并不会将整个月的数据一次性读入内存。
数据是在 __getitem__方法被调用时（通常由DataLoader的worker进程触发）才按需从磁盘加载的。
"""
class WeatherDataset(torch.utils.data.Dataset):
    def __init__(self, month_list, data_dir_gfs, data_dir_era5, var_names, norm_gfs, norm_era5, norm_bias, landmask):
        self.month_list = month_list
        self.data_dir_gfs = data_dir_gfs
        self.data_dir_era5 = data_dir_era5
        self.var_names = var_names
        self.norm_gfs = norm_gfs
        self.norm_era5 = norm_era5
        self.norm_bias = norm_bias
        self.landmask = landmask
        
        # 关键：建立索引映射 (月份, 样本在月内的序号)
        # 例如：[(201501, 0), (201501, 1), ... (201501, 119), (201502, 0), ...]
        self.samples = []
        for month in month_list:
            # 获取该月的样本数（时间步数），例如120
            sample_zarr_path = os.path.join(data_dir_gfs, f"gfs_{var_names[0]}_{month}.zarr")
            z = zarr.open(sample_zarr_path, mode='r')['data']
            num_samples_in_month = z.shape[0]
            for sample_idx in range(num_samples_in_month):
                self.samples.append((month, sample_idx))
            z = None  # 关闭文件，我们只需要样本数
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        month, sample_idx = self.samples[idx]
        
        gfs_sample_list = []
        era5_sample_list = []
        bias_sample_list = []

        # 对每个变量，加载单个样本（一个时间步）
        for var in self.var_names:
            # 加载GFS数据 - 单个时间步
            gfs_zarr_path = os.path.join(self.data_dir_gfs, f"gfs_{var}_{month}.zarr")
            gfs_z = zarr.open_group(gfs_zarr_path, mode='r')
            gfs_data = gfs_z['data'][sample_idx: sample_idx + 1]  # 形状: (1,6, 721, 1440)，一个时间步！
            # 加载ERA5数据 - 单个时间步
            era5_zarr_path = os.path.join(self.data_dir_era5, f"era5_{var}_{month}.zarr")
            era5_z = zarr.open_group(era5_zarr_path, mode='r')
            era5_data = era5_z['data'][sample_idx: sample_idx + 1]  # 形状: (1,6, 721, 1440)
            # 计算gfs残差
            bias_data = gfs_data - era5_data  # 形状: (1,6, 721, 1440)
            # 归一化 (单个样本)
            gfs_norm = normalize_data(gfs_data, self.norm_gfs[var]['mean'], self.norm_gfs[var]['std'])
            era5_norm = normalize_data(era5_data, self.norm_era5[var]['mean'], self.norm_era5[var]['std'])
            bias_norm = normalize_data(bias_data, self.norm_bias[var]['mean'], self.norm_bias[var]['std'])
            # 应用陆地mask (为这个样本创建mask)
            landmask_4d = create_tensor_4d(self.landmask, 1, 6) # 为单个样本创建mask
            gfs_norm[landmask_4d] = 0
            era5_norm[landmask_4d] = 0
            bias_norm[landmask_4d] = 0
            gfs_sample_list.append(gfs_norm)
            era5_sample_list.append(era5_norm)
            bias_sample_list.append(bias_norm)

        # 堆叠变量维度 [3, 6, 721, 1440]
        gfs_sample = np.concatenate(gfs_sample_list, axis=0)  # 形状: (3, 6, 721, 1440)
        era5_sample = np.concatenate(era5_sample_list, axis=0)   
        bias_sample = np.concatenate(bias_sample_list, axis=0)   

        return (torch.tensor(gfs_sample, dtype=torch.float32),
                torch.tensor(era5_sample, dtype=torch.float32),
               torch.tensor(bias_sample, dtype=torch.float32))



from wind_weighting import load_global_ws_percentiles
from high_wind_loss import GlobalWindSpeedLoss


def _torch_load(path, device='cpu'):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)

def _state_dict(checkpoint):
    state = checkpoint
    if isinstance(state, dict):
        for key in ('model_state_dict', 'state_dict', 'model'):
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break
    if not isinstance(state, dict) or not state:
        raise ValueError('checkpoint中没有模型参数')
    return {k.removeprefix('module.') if hasattr(k, 'removeprefix') else
            (k[7:] if k.startswith('module.') else k): v for k, v in state.items()}

def _atomic_save(payload, path):
    temporary = str(path) + '.tmp'
    torch.save(payload, temporary)
    os.replace(temporary, path)

def _identity(config):
    keys = ('training_protocol', 'test_year', 'route', 'loss_mode', 'run_mode', 'seed', 'batchsize', 'lr', 'lr_gamma',
            'weight_decay', 'img_size', 'patch_size', 'window_size', 'embed_dim',
            'depths', 'num_heads', 'in_channels', 'out_channels',
            'wloss_u', 'wloss_v', 'wloss_p', 'wloss_ws', 'wloss_pex', 'wloss_pey',
            'pde_polar_exclude_deg', 'start_quantile', 'start_quantiles_by_lead', 'end_quantile', 'max_weight',
            'underforecast_start', 'underforecast_full', 'curve_power', 'smooth_quantile',
            'normalize_by_weight', 'selection_metric',
            'path_sst_mask', 'path_data_gfs', 'path_data_era5', 'path_norm_gfs',
            'path_norm_era5', 'path_ws_percentiles', 'path_pretrained',
            'path_rio_clim', 'train_year_start', 'train_year_end', 'val_year')
    # 保留旧权重元数据兼容字段；自动取列表首项，不再单独配置起点。
    return json.loads(json.dumps({k: (config.start_quantiles_by_lead[0]
        if k == 'start_quantile' else getattr(config, k)) for k in keys}))

def _check_identity(saved, config):
    current = _identity(config)
    if saved != current:
        changes = [k for k in current if saved.get(k) != current[k]]
        raise ValueError('断点与当前配置不一致，不能覆盖或续训：' + ', '.join(changes))

class _Tee:
    def __init__(self, stream, filename):
        self.stream = stream
        self.file = open(filename, 'a', encoding='utf-8', buffering=1)
    def write(self, text):
        self.stream.write(text)
        self.file.write(text)
    def flush(self):
        self.stream.flush()
        self.file.flush()

def _require_finite(value, name):
    flag = torch.isfinite(value.detach()).all().to(dtype=torch.int32)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    if not bool(flag.item()):
        raise FloatingPointError(name + '包含NaN/Inf，停止训练以避免保存损坏权重')

def _collect_rng(world_size):
    local = {'python': random.getstate(), 'numpy': np.random.get_state(),
             'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state()}
    states = [None] * world_size
    dist.all_gather_object(states, local)
    return states

def _restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    torch.cuda.set_rng_state(state['cuda'].cpu())

def train_batch(model, input_batch, label_batch, optimizer, scaler, norm_bias, norm_gfs, var_names, landmask_4d, config, f_4d, dx_4d, dy, dt,  rio_4d, lat_weights_4d, device, do_loss_contrib_diag=False):
    model.train()
    batch_metrics = defaultdict(list)  # 用defaultdict自动初始化列表
    input_batch = input_batch.to(device, non_blocking=True) # 陆地已经为0
    label_batch = label_batch.to(device, non_blocking=True) # 陆地已经为0
    net_out_bias = model(input_batch).to(device)  # 直接前向，无检查点
    for var_idx in range(net_out_bias.shape[1]):
        net_out_bias[:, var_idx][landmask_4d] = 0
    # 要素反标准化
    output_bias_origin = torch.zeros_like(net_out_bias, device=device) # 输出的残差
    label_origin = torch.zeros_like(label_batch, device=device)        # 真值的残差
    gfs_origin = torch.zeros_like(input_batch, device=device)          # gfs
    for var_idx, var in enumerate(var_names):
        mean_bias, std_bias = norm_bias[var]['mean'], norm_bias[var]['std']
        mean_gfs, std_gfs = norm_gfs[var]['mean'], norm_gfs[var]['std']
        output_bias_origin[:, var_idx] = denormalize_data(net_out_bias[:, var_idx], mean_bias, std_bias)
        label_origin[:, var_idx] = denormalize_data(label_batch[:, var_idx], mean_bias, std_bias)
        gfs_origin[:, var_idx] = denormalize_data(input_batch[:, var_idx], mean_gfs, std_gfs)

    # 计算MAE损失（仅海洋区域）：
    loss_u = lat_weight_mae_mask(net_out_bias[:, 0], label_batch[:, 0], landmask_4d, lat_weights_4d).to(device) # 只算海洋
    loss_v = lat_weight_mae_mask(net_out_bias[:, 1], label_batch[:, 1], landmask_4d, lat_weights_4d).to(device)
    loss_p = lat_weight_mae_mask(net_out_bias[:, 2], label_batch[:, 2], landmask_4d, lat_weights_4d).to(device)
    # 计算原始空间ws损失
    output_origin = gfs_origin - output_bias_origin  # 订正后的gfs
    truth_origin = gfs_origin - label_origin         # era5
    for var_idx in range(output_origin.shape[1]):
        output_origin[:, var_idx][landmask_4d] = 0
        truth_origin[:, var_idx][landmask_4d] = 0

    ws_out = torch.sqrt(output_origin[:, 0] ** 2 + output_origin[:, 1] ** 2) # 此时陆地有固定数值，没关系
    ws_truth = torch.sqrt(truth_origin[:, 0] ** 2 + truth_origin[:, 1] ** 2)
    loss_ws = config.ws_criterion(ws_out, ws_truth, landmask_4d, lat_weights_4d)
    loss_ws_plain = lat_weight_mae_mask(ws_out, ws_truth, landmask_4d, lat_weights_4d)   # 只算海洋
    loss_mae = config.wloss_u * loss_u + config.wloss_v * loss_v + config.wloss_p * loss_p + config.wloss_ws * loss_ws
    # 新PDE损失：周期经度中心差分、完整海洋邻域mask、极区排除和cos(phi)面积加权
    loss_pex = pde_losses.mae_motion_equation_ocean_u(dx_4d, dy, dt, output_origin[:, 0], output_origin[:, 1], output_origin[:, 2], rio_4d, f_4d, landmask_4d)
    loss_pey = pde_losses.mae_motion_equation_ocean_v(dx_4d, dy, dt, output_origin[:, 0], output_origin[:, 1], output_origin[:, 2], rio_4d, f_4d, landmask_4d)
    loss_pe = config.wloss_pex * loss_pex + config.wloss_pey * loss_pey
    # 总损失。注意：loss_pe已经包含PDE=100权重（默认wloss_pex=wloss_pey=100）。
    loss = loss_mae + loss_pe

    # 低频输出端反向信号诊断：只在rank0上对模型最终输出Y=net_out_bias求dL/dY。
    # 诊断中的PDE梯度是“已经乘以当前PDE权重”的真实训练分支梯度。
    loss_contrib_diag = None
    current_rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
    if bool(do_loss_contrib_diag) and current_rank == 0:
        loss_contrib_diag = diagnose_loss_output_gradients(
            net_out_bias,
            loss_mae,
            loss_pe,
            max_sample_elements=config.loss_contrib_diag_max_sample_elements,
        )
        loss_contrib_diag["loss_mae_value"] = float(loss_mae.detach().item())
        loss_contrib_diag["loss_pde_weighted_value"] = float(loss_pe.detach().item())
        loss_contrib_diag["loss_pde_raw_value"] = float((loss_pex + loss_pey).detach().item())
        loss_contrib_diag["wloss_pex"] = float(config.wloss_pex)
        loss_contrib_diag["wloss_pey"] = float(config.wloss_pey)

    optimizer.zero_grad(set_to_none=True)   # 正常总损失只反向一次
    _require_finite(loss, '训练损失')
    loss.backward()
    total_param_grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)   # 梯度裁剪
    if loss_contrib_diag is not None:
        total_param_grad_norm_value = float(total_param_grad_norm.detach().item() if torch.is_tensor(total_param_grad_norm) else total_param_grad_norm)
        loss_contrib_diag["total_param_grad_l2_preclip"] = total_param_grad_norm_value
        loss_contrib_diag["clip_max_norm"] = 1.0
        loss_contrib_diag["clip_scale_estimate"] = 1.0 if total_param_grad_norm_value <= 1.0 else 1.0 / (total_param_grad_norm_value + 1.0e-12)
    _require_finite(total_param_grad_norm, '参数梯度')
    optimizer.step()
    # 记录指标
    batch_metrics['loss_mae'].append(loss_mae.item())
    batch_metrics['loss_u'].append(loss_u.item())
    batch_metrics['loss_v'].append(loss_v.item())
    batch_metrics['loss_p'].append(loss_p.item())
    batch_metrics['loss_ws'].append(loss_ws.item())
    batch_metrics['loss_ws_plain'].append(loss_ws_plain.item())
    batch_metrics['loss_pe'].append(loss_pe.item())
    batch_metrics['loss_pex'].append(loss_pex.item())
    batch_metrics['loss_pey'].append(loss_pey.item())
    batch_metrics['loss_all'].append(loss.item())

    return batch_metrics, loss_contrib_diag

def eval_batch(model, input_batch, label_batch, norm_bias, norm_gfs, var_names, landmask_4d, config, f_4d, dx_4d, dy, dt, rio_4d, lat_weights_4d, device, mode='val'):
    model.eval()
    batch_metrics = defaultdict(list)
    with torch.no_grad():
        input_batch = input_batch.to(device, non_blocking=True)
        label_batch = label_batch.to(device, non_blocking=True)
        net_out_bias = model(input_batch).to(device)
        for var_idx in range(net_out_bias.shape[1]):
            net_out_bias[:, var_idx][landmask_4d] = 0
        # 要素反标准化
        output_bias_origin = torch.zeros_like(net_out_bias, device = device)  # 输出的残差
        label_origin = torch.zeros_like(label_batch, device = device)         # 真值的残差
        gfs_origin = torch.zeros_like(input_batch, device = device)           # gfs
        for var_idx, var in enumerate(var_names):
            mean_bias, std_bias = norm_bias[var]['mean'], norm_bias[var]['std']
            mean_gfs, std_gfs = norm_gfs[var]['mean'], norm_gfs[var]['std']
            output_bias_origin[:, var_idx] = denormalize_data(net_out_bias[:, var_idx], mean_bias, std_bias)
            label_origin[:, var_idx] = denormalize_data(label_batch[:, var_idx], mean_bias, std_bias)
            gfs_origin[:, var_idx] = denormalize_data(input_batch[:, var_idx], mean_gfs, std_gfs)
        # MAE损失（仅海洋区域）
        loss_u = lat_weight_mae_mask(net_out_bias[:, 0], label_batch[:, 0], landmask_4d, lat_weights_4d).to(device)
        loss_v = lat_weight_mae_mask(net_out_bias[:, 1], label_batch[:, 1], landmask_4d, lat_weights_4d).to(device)
        loss_p = lat_weight_mae_mask(net_out_bias[:, 2], label_batch[:, 2], landmask_4d, lat_weights_4d).to(device)
        # 计算原始空间ws损失
        output_origin = gfs_origin - output_bias_origin  # 订正后的gfs
        truth_origin = gfs_origin - label_origin         # era5
        for var_idx in range(output_origin.shape[1]):
            output_origin[:, var_idx][landmask_4d] = 0
            truth_origin[:, var_idx][landmask_4d] = 0
        ws_out = torch.sqrt(output_origin[:, 0] ** 2 + output_origin[:, 1] ** 2)   
        ws_truth = torch.sqrt(truth_origin[:, 0] ** 2 + truth_origin[:, 1] ** 2)
        loss_ws = config.ws_criterion(ws_out, ws_truth, landmask_4d, lat_weights_4d)
        loss_ws_plain = lat_weight_mae_mask(ws_out, ws_truth, landmask_4d, lat_weights_4d)
        loss_mae = config.wloss_u * loss_u + config.wloss_v * loss_v + config.wloss_p * loss_p + config.wloss_ws * loss_ws
        # 验证/测试沿用相同PDE计算，但主循环关闭诊断统计
        loss_pex = pde_losses.mae_motion_equation_ocean_u(dx_4d, dy, dt, output_origin[:, 0], output_origin[:, 1], output_origin[:, 2], rio_4d, f_4d, landmask_4d)
        loss_pey = pde_losses.mae_motion_equation_ocean_v(dx_4d, dy, dt, output_origin[:, 0], output_origin[:, 1], output_origin[:, 2], rio_4d, f_4d, landmask_4d)
        loss_pe = config.wloss_pex * loss_pex + config.wloss_pey * loss_pey
        # 总损失
        loss = loss_mae + loss_pe

        # 4. 反归一化后MAE（真实物理量误差）
        batch_metrics['mae_input_u'].append(lat_weight_mae_mask(gfs_origin[:, 0], truth_origin[:, 0], landmask_4d, lat_weights_4d).item())
        batch_metrics['mae_output_u'].append(lat_weight_mae_mask(output_origin[:, 0], truth_origin[:, 0], landmask_4d, lat_weights_4d).item())
        batch_metrics['mae_input_v'].append(lat_weight_mae_mask(gfs_origin[:, 1], truth_origin[:, 1], landmask_4d, lat_weights_4d).item())
        batch_metrics['mae_output_v'].append(lat_weight_mae_mask(output_origin[:, 1], truth_origin[:, 1], landmask_4d, lat_weights_4d).item())
        batch_metrics['mae_input_p'].append(lat_weight_mae_mask(gfs_origin[:, 2], truth_origin[:, 2], landmask_4d, lat_weights_4d).item())
        batch_metrics['mae_output_p'].append(lat_weight_mae_mask(output_origin[:, 2], truth_origin[:, 2], landmask_4d, lat_weights_4d).item())

        # 记录指标
        batch_metrics['loss_mae'].append(loss_mae.item())
        batch_metrics['loss_u'].append(loss_u.item())
        batch_metrics['loss_v'].append(loss_v.item())
        batch_metrics['loss_p'].append(loss_p.item())
        batch_metrics['loss_ws'].append(loss_ws.item())
        batch_metrics['loss_ws_plain'].append(loss_ws_plain.item())
        batch_metrics['loss_pe'].append(loss_pe.item())
        batch_metrics['loss_pex'].append(loss_pex.item())
        batch_metrics['loss_pey'].append(loss_pey.item())
        batch_metrics['loss_all'].append(loss.item())

    return batch_metrics

# Main loop extracted from the original Global PE100 trainer.
# Only combination-loss initialization, initialization strategy, isolated paths,
# checkpoint continuation and explicit SMOKE subsets are added.

class EarlyStopping:
    def __init__(self, patience=10, delta=0.001, save_dir=None, wloss_ws=None):
        self.patience = patience
        self.delta = delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        self.save_dir = save_dir
        self.wloss_ws = wloss_ws
        self.best_path = None  
        
    def __call__(self, val_loss, model, epoch, rank):
        # 这是第一个 Epoch，或者发现了更好的 Loss
        if self.best_loss is None or val_loss < self.best_loss - self.delta:
            self.best_loss = val_loss        # 损失改善
            self.counter = 0
            # 仅在 rank 0 执行保存逻辑  
            if rank == 0:  
                self.best_path = os.path.join(self.save_dir, "best.pt")  
                _atomic_save({'model_state_dict': model.state_dict(), 'epoch': epoch + 1,
                              'meta': _identity(self.config), 'best_val_loss': val_loss}, self.best_path)      # 保存 model.module (DDP包装后的原始模型)  
                print(f"--- 发现更优模型 (Epoch {epoch+1}),  损失={val_loss:.5f}，已保存至磁盘 ---")  
            return False   # 告诉主程序，不要停，继续练

        # 没有进步，或者变大了，或者变小的不够多
        else:  
            self.counter += 1  # 忍耐计数器加1
            if rank == 0:  
                print(f"--- 早停计数器: {self.counter}/{self.patience} ---")    # 只有主进程负责打印，告诉现在忍了多久了
            # 检查是否忍无可忍
            if self.counter >= self.patience:  
                return True    # 若满足，告诉主程序，停止训练
            return False

def _save_last_checkpoint(model, optimizer, scheduler, early_stopping, config,
                          epoch, rank, world_size, train_metrics, val_metrics, test_metrics,
                          current_month_train, current_month_val, current_month_test,
                          global_train_step, stopped_after_validation=False):
    """Save continuation state without changing any phase or aggregate calculation."""
    local_state = dict(train_metrics=dict(train_metrics), val_metrics=dict(val_metrics),
                       test_metrics=dict(test_metrics), current_month_train=current_month_train,
                       current_month_val=current_month_val, current_month_test=current_month_test,
                       global_train_step=global_train_step)
    rank_states = [None] * world_size
    dist.all_gather_object(rank_states, local_state)
    rng_states = _collect_rng(world_size)
    if rank == 0:
        payload = dict(model_state_dict=model.module.state_dict(),
                       optimizer_state_dict=optimizer.state_dict(),
                       scheduler_state_dict=scheduler.state_dict(), epoch=epoch + 1,
                       best_val_loss=early_stopping.best_loss,
                       early_stop_counter=early_stopping.counter,
                       stopped_after_validation=bool(stopped_after_validation),
                       rank_training_states=rank_states, rng_states=rng_states,
                       world_size=world_size, meta=_identity(config))
        _atomic_save(payload, os.path.join(config.path_model, 'last.pt'))
    dist.barrier()


def main_train(rank, world_size, config):
    # 1. 初始化+设备
    seed_everything(config.seed)
    device = init_distributed(rank, world_size, config.master_port)
    if rank == 0:
        os.makedirs(config.path_model, exist_ok=True)
        os.makedirs(config.path_log, exist_ok=True)
        sys.stdout = _Tee(sys.stdout, os.path.join(config.path_log, 'train.log'))
        print(f'ROUTE={config.route} LOSS={config.loss_mode} MODE={config.run_mode}')
        print('沿用原Global逐轮2015—2022训练/2023验证/2024只读监控；仅2023决定best与早停。')
        with open(os.path.join(config.path_model, 'run_config.json'), 'w', encoding='utf-8') as file:
            json.dump(vars(config), file, ensure_ascii=False, indent=2)
    dist.barrier()
    configure_pde_losses(config, rank)
    early_stopping = EarlyStopping(patience=config.early_stop_patience, delta=config.early_stop_delta,  save_dir=config.path_model, wloss_ws=config.wloss_ws)
    early_stopping.config = config
    resume_checkpoint = None
    var_names = ['u10m', 'v10m', 'mslp']
    # 2. 预加载全局参数（仅执行一次）
    nleads = 6
    f, dx, dy, dt, lat_weights = precompute_global_grid_params()
    rio_clim = load_zarr_rio_clim(config.path_rio_clim)  # 改为Zarr加载
    # 关键：每个进程移到自己的GPU
    f = f.to(device)
    dx = dx.to(device)
    dy = dy.to(device)
    dt = dt.to(device)
    lat_weights = lat_weights.to(device)
    rio_clim = rio_clim.to(device)
    if rank == 0:
        print("加载全局网格参数 & 密度气候态 成功")
    # 3. 加载归一化参数 & 海陆mask, 均为numpy
    # GFS归一化参数
    norm_gfs = {} 
    for var in var_names:
        norm_path = os.path.join(config.path_norm_gfs, f'gfs_global_stats_{var}_2015-2022.zarr') 
        mean, std = load_zarr_norm_params(norm_path)   # 调用load_zarr_norm_params
        norm_gfs[var] = {'mean': mean, 'std': std}
    # ERA5归一化参数
    norm_era5 = {}
    for var in var_names:
        norm_path = os.path.join(config.path_norm_era5, f'era5_global_stats_{var}_2015-2022.zarr')  
        mean, std = load_zarr_norm_params(norm_path)
        norm_era5[var] = {'mean': mean, 'std': std}
    # 残差归一化参数
    norm_bias = {}
    for var in var_names:
        norm_path = os.path.join(config.path_norm_era5, f'bias_global_stats_{var}_2015-2022.zarr')  
        mean, std = load_zarr_norm_params(norm_path)
        norm_bias[var] = {'mean': mean, 'std': std}

    if rank == 0:
        print("加载归一化参数 & 海陆mask 成功")
    # 海陆mask
    landmask = load_sst_mask(config.path_sst_mask)  # [721, 1440]
    # 2D变4D,开始训练前就要全部转换成同设备的tensor
    with torch.no_grad():
    # 预计算4D版本
        landmask_4d = create_tensor_4d(landmask, config.batchsize, nleads)
        landmask_4d = torch.tensor(landmask_4d).to(device)
        f_4d = create_tensor_4d(f, config.batchsize, nleads).to(device)
        dx_4d = create_tensor_4d(dx, config.batchsize, nleads).to(device)
        lat_weights_4d = lat_weights.view(1, 1, 721, 1)  # [1,1,H,1], lat_weights_4d 不需要 expand 到 batch / nleads PyTorch 会自动 broadcast，显存最省、最安全

    # 仅替换本对照的风速损失；完整Global数据和物理网格仍使用上面的原流程。
    thresholds, levels = load_global_ws_percentiles(config.path_ws_percentiles, device=device)
    config.ws_criterion = GlobalWindSpeedLoss(
        thresholds, levels, max_weight=config.max_weight,
        end_quantile=config.end_quantile,
        start_quantiles_by_lead=config.start_quantiles_by_lead,
        underforecast_start=config.underforecast_start,
        underforecast_full=config.underforecast_full,
        curve_power=config.curve_power, smooth_quantile=config.smooth_quantile,
        normalize_by_weight=bool(config.normalize_by_weight)).to(device)
    # 4. 加载模型
    if rank == 0:
        print(f"当前进程数（GPU数）：{world_size}")
        for i in range(world_size):
            print(f"GPU {i} 名称：{torch.cuda.get_device_name(i)}")

    model = SwinTransformerSys3D(
        img_size=tuple(config.img_size),  
        patch_size=tuple(config.patch_size),
        in_chans=config.in_channels,
        out_chans=config.out_channels,
        embed_dim=config.embed_dim,
        depths=config.depths,
        num_heads=config.num_heads,
        window_size=tuple(config.window_size),
        use_checkpoint=True   # 开启梯度检查点，显存优化
        ).to(device)

    # 两条路线仅在初始化策略上分开；微调不继承MAE优化器状态。
    if config.resume:
        resume_checkpoint = _torch_load(os.path.join(config.path_model, 'last.pt'))
        _check_identity(resume_checkpoint.get('meta', {}), config)
        if int(resume_checkpoint.get('world_size', -1)) != world_size:
            raise ValueError('续训GPU数量必须与原断点一致')
        model.load_state_dict(_state_dict(resume_checkpoint), strict=True)
    elif config.route == 'finetune':
        pretrained = _torch_load(config.path_pretrained)
        model.load_state_dict(_state_dict(pretrained), strict=True)
        del pretrained
        if rank == 0:
            print('加载原Global MAE PE100权重，全部参数参与IWW微调：' + config.path_pretrained)
    elif rank == 0:
        print('Global直接训练：随机初始化，从第一轮使用IWW。')
    model = DDP(model, device_ids=[rank])
    if rank == 0:
        print_gpu_memory(rank, stage="模型初始化完成")  # 打印模型加载后的显存

    # 5. 优化器 & 调度器
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
        eps=1e-8
    )
    scheduler = ExponentialLR(optimizer, gamma=config.lr_gamma)
    # scaler = GradScaler()
    scaler = None  # 保留变量名，避免传参报错
    # 6. 初始化TensorBoard和PDE诊断文件（仅主进程）
    writer = None
    tb_log_dir = None
    pde_diag_jsonl_path = None
    loss_contrib_diag_jsonl_path = None
    global_train_step = 0
    last_pde_diag_call = {"u": 0, "v": 0}
    if rank == 0:
        tb_log_dir = config.path_log
        os.makedirs(tb_log_dir, exist_ok=True)
        writer = SummaryWriter(log_dir=tb_log_dir, comment=f"ug_hvw-batch{config.batchsize}-lr{config.lr}-ws{config.wloss_ws}")
        pde_diag_jsonl_path = os.path.join(tb_log_dir, "pde_diagnostics.jsonl")
        with open(pde_diag_jsonl_path, "a" if config.resume else "w", encoding="utf-8"):
            pass
        loss_contrib_diag_jsonl_path = os.path.join(tb_log_dir, "loss_contribution_diagnostics_pde100.jsonl")
        with open(loss_contrib_diag_jsonl_path, "a" if config.resume else "w", encoding="utf-8"):
            pass
        pde_config_path = os.path.join(tb_log_dir, "pde_config.json")
        pde_config = {
            "polar_exclude_deg": config.pde_polar_exclude_deg,
            "diagnostics_enabled": bool(config.pde_diag_enabled),
            "diagnostics_every_n_calls": config.pde_diag_every_n_calls,
            "diagnostics_max_samples": config.pde_diag_max_samples,
            "wloss_pex": config.wloss_pex,
            "wloss_pey": config.wloss_pey,
            "loss_contrib_diag_enabled": bool(config.loss_contrib_diag_enabled),
            "loss_contrib_diag_every_n_months": config.loss_contrib_diag_every_n_months,
        }
        with open(pde_config_path, "w", encoding="utf-8") as file:
            json.dump(pde_config, file, ensure_ascii=False, indent=2)
        print(f"TensorBoard日志将保存至：{tb_log_dir}")
        print(f"PDE诊断将保存至：{pde_diag_jsonl_path}")
        print(f"PDE100损失贡献诊断将保存至：{loss_contrib_diag_jsonl_path} | 每{config.loss_contrib_diag_every_n_months}个训练月一次")
    # 7. 生成训练/验证/测试月份列表
    train_months = generate_month_indices(config.train_year_start, 1, config.train_year_end, 12)
    val_months = generate_month_indices(config.val_year, 1, config.val_year, 12)
    test_months = generate_month_indices(config.test_year, 1, config.test_year, 12)
    if config.run_mode == 'SMOKE':
        train_months = list(config.smoke_train_months)
        val_months = list(config.smoke_val_months)
        test_months = list(config.smoke_test_months)
    if rank == 0:
        print(f"训练集月份数：{len(train_months)} | 验证集月份数：{len(val_months)} | 测试集月份数：{len(test_months)}")
    # 8. 训练循环
    # batch_metrics： 每批次的训练误差
    # train_month_metrics：每轮每月的训练误差
    # train_epoch_metrics: 每轮的训练误差
    # train_metrics： 所有轮的训练误差
    train_metrics = defaultdict(list) # 逐轮的训练误差
    val_metrics = defaultdict(list) # 逐轮的验证误差
    test_metrics = defaultdict(list) # 逐轮的测试误差
    best_val_loss = float('inf')
    current_month_train = 0
    current_month_val = 0
    current_month_test = 0
    start_epoch = 0
    if resume_checkpoint is not None:
        optimizer.load_state_dict(resume_checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(resume_checkpoint['scheduler_state_dict'])
        start_epoch = int(resume_checkpoint['epoch'])
        early_stopping.best_loss = resume_checkpoint['best_val_loss']
        early_stopping.counter = int(resume_checkpoint['early_stop_counter'])
        local_state = resume_checkpoint['rank_training_states'][rank]
        train_metrics = defaultdict(list, local_state['train_metrics'])
        val_metrics = defaultdict(list, local_state['val_metrics'])
        test_metrics = defaultdict(list, local_state['test_metrics'])
        current_month_train = int(local_state['current_month_train'])
        current_month_val = int(local_state['current_month_val'])
        current_month_test = int(local_state['current_month_test'])
        global_train_step = int(local_state['global_train_step'])
        _restore_rng(resume_checkpoint['rng_states'][rank])
        del resume_checkpoint
        if early_stopping.counter >= config.early_stop_patience:
            if rank == 0:
                print('last.pt已经达到原早停条件，本次不会自动追加训练。')
            if writer is not None:
                writer.close()
            dist.destroy_process_group()
            return
    for epoch in range(start_epoch, config.epochs):
        current_epoch = epoch + 1
        pde_losses.PDE_DIAGNOSTICS_ENABLED = bool(config.pde_diag_enabled)
        pde_losses.reset_pde_diagnostics()
        last_pde_diag_call = {"u": 0, "v": 0}
        if rank == 0:
            print(f"\n===== Epoch {current_epoch}/{config.epochs} | LR: {optimizer.param_groups[0]['lr']:.6f} =====")
            print_gpu_memory(rank, stage=f"Epoch {current_epoch} 训练前")  # 每个Epoch训练前打印
        # ---------------------- 训练阶段：分月分批次处理 ----------------------
        train_month_mean_metrics = defaultdict(list) # 逐轮的训练误差
        for month in train_months:
            current_month_train += 1
            train_month_batch_metrics = defaultdict(list)  # 单月的所有批次训练误差
            if rank == 0:
                print(f"\n处理训练月份：{month}")
                month_start = time.time()  # 记录月份开始时间

            # 创建包含当前月份所有样本的数据集
            month_dataset = WeatherDataset([month], config.path_data_gfs, config.path_data_era5,  var_names, norm_gfs, norm_era5,norm_bias, landmask)
            if config.run_mode == 'SMOKE':
                month_dataset = torch.utils.data.Subset(month_dataset, list(range(min(len(month_dataset), config.smoke_samples_per_month))))
            # 关键：创建DistributedSampler，它会自动为每个rank分配不同的数据子集
            # DistributedSampler的作用：它的工作是在样本级别进行划分。在4卡训练时，它确保进程0（GPU0）读取样本0, 1, 4, 5, 8, 9...，进程1（GPU1）读取样本2, 3, 6, 7, 10, 11...，以此类推。
            # 这样，每个进程的DataLoader都只会拿到属于自己的那部分样本，然后组合成自己的批次。所有进程的模型副本同时对这些不同的批次进行前向和反向计算，梯度通过后端（如NCCL）自动同步，从而实现真正的并行训练
            month_sampler = torch.utils.data.DistributedSampler(
                month_dataset, 
                num_replicas=world_size, 
                rank=rank, 
                shuffle=True  # 训练时打乱数据
            )
            # 创建DataLoader，它现在会利用sampler自动加载当前进程分配到的数据
            month_loader = torch.utils.data.DataLoader(
                month_dataset,
                batch_size=config.batchsize,  # 这是每个GPU的batch_size
                sampler=month_sampler,        # 使用sampler
                num_workers=config.num_workers,  # 多进程加载数据
                pin_memory=True,
                drop_last=True
            )
            # 获取当前月份对应的密度（month是YYYYMM，提取后两位为月份）
            month_num = int(month[-2:])   # 1-12
            rio = rio_clim[month_num - 1]  # 密度气候态索引0-11
            rio_4d = create_tensor_4d(rio, config.batchsize, nleads).to(device)
            month_sampler.set_epoch(epoch)      # 重要：在每个epoch开始时设置sampler的epoch
           # 直接遍历DataLoader，它已经只包含当前进程应处理的数据了
            for batch_idx, (input_batch, truth_batch, label_batch) in enumerate(month_loader):
                # 此时，input_batch的形状就是 [config.batchsize, 3, 6, 721, 1440], 例如，4卡，每卡batch_size=2，则一个迭代总共处理8个样本
                input_batch = input_batch.to(device, non_blocking=True)
                label_batch = label_batch.to(device, non_blocking=True)
                do_loss_contrib_diag = (
                    bool(config.loss_contrib_diag_enabled)
                    and batch_idx == 0
                    and ((current_month_train - 1) % config.loss_contrib_diag_every_n_months == 0)
                )
                batch_metrics, loss_contrib_diag = train_batch(
                    model, input_batch, label_batch, optimizer, scaler, norm_bias, norm_gfs, var_names,
                    landmask_4d, config, f_4d, dx_4d, dy, dt, rio_4d, lat_weights_4d, device,
                    do_loss_contrib_diag=do_loss_contrib_diag
                )
                global_train_step += 1
                if rank == 0:
                    log_new_pde_diagnostics(writer, pde_diag_jsonl_path, global_train_step, last_pde_diag_call)
                    if loss_contrib_diag is not None:
                        loss_contrib_diag.update({
                            "epoch": int(current_epoch),
                            "month": str(month),
                            "batch_idx": int(batch_idx),
                            "global_train_step": int(global_train_step),
                        })
                        for metric_name, metric_value in loss_contrib_diag.items():
                            if isinstance(metric_value, (int, float)) and metric_name not in ("epoch", "batch_idx", "global_train_step"):
                                writer.add_scalar(f"LossContribPDE100/{metric_name}", metric_value, global_train_step)
                        with open(loss_contrib_diag_jsonl_path, "a", encoding="utf-8") as file:
                            file.write(json.dumps(loss_contrib_diag, ensure_ascii=False) + "\n")
                        print(
                            f"[输出端损失梯度诊断-PDE100] Epoch {current_epoch} 月份 {month} | "
                            f"dL/dY L2: MAE={loss_contrib_diag['mae_out_grad_l2']:.6e}, "
                            f"PDE(weighted)={loss_contrib_diag['pde_out_grad_l2']:.6e} "
                            f"({loss_contrib_diag['pde_to_mae_out_grad_l2']:.3e}×MAE) | "
                            f"cos(MAE,PDE)={loss_contrib_diag['cos_mae_pde_sample']:.4f}"
                        )
                        print(
                            f"  通道L2比值 PDE/MAE: "
                            f"U={loss_contrib_diag['pde_to_mae_u_out_grad_l2']:.3e}, "
                            f"V={loss_contrib_diag['pde_to_mae_v_out_grad_l2']:.3e}, "
                            f"P={loss_contrib_diag['pde_to_mae_p_out_grad_l2']:.3e} | "
                            f"总参数梯度L2(裁剪前)={loss_contrib_diag['total_param_grad_l2_preclip']:.6e}, "
                            f"clip_scale≈{loss_contrib_diag['clip_scale_estimate']:.4f}"
                        )
                    month_time = time.time() - month_start
                    # print(f"训练 轮数 {current_epoch} 月份 {month} 批次 {batch_idx} 完成，耗时: {month_time:.2f}秒")
                for k, v in batch_metrics.items():       
                    train_month_batch_metrics[k].extend(v)  # 累加单月批次指标
                if batch_idx % 15 == 0 and rank == 0:     # 打印日志（仅主进程）
                    print(f"训练 轮数 {current_epoch} 月份 {month} 批次 {batch_idx} | loss_mae: {batch_metrics['loss_mae'][-1]:.5f}, loss_u: {batch_metrics['loss_u'][-1]:.5f},  loss_v: {batch_metrics['loss_v'][-1]:.5f}, loss_p: {batch_metrics['loss_p'][-1]:.5f}, loss_ws: {batch_metrics['loss_ws'][-1]:.5f}") 
                    print(f"loss_pe: {batch_metrics['loss_pe'][-1]:.5f}, loss_pex: {batch_metrics['loss_pex'][-1]:.5f}, loss_pey: {batch_metrics['loss_pey'][-1]:.5f}")
                    print(f"loss_all: {batch_metrics['loss_all'][-1]:.5f}")
                del input_batch, label_batch, truth_batch
            for k, v in train_month_batch_metrics.items():        # 计算单月所有批次的平均
                train_month_mean_metrics[k].append(float(np.mean(v)) )
            if rank == 0:
                # 记录训练指标到TensorBoard
                writer.add_scalar('Loss/Train/Total_monthly', train_month_mean_metrics['loss_all'][-1], current_month_train)
                writer.add_scalar('Loss/Train/U_monthly', train_month_mean_metrics['loss_u'][-1], current_month_train)
                writer.add_scalar('Loss/Train/V_monthly', train_month_mean_metrics['loss_v'][-1], current_month_train)
                writer.add_scalar('Loss/Train/P_monthly', train_month_mean_metrics['loss_p'][-1], current_month_train)
                writer.add_scalar('Loss/Train/WS_monthly', train_month_mean_metrics['loss_ws'][-1], current_month_train)
                writer.add_scalar('Loss/Train/PEx_monthly', train_month_mean_metrics['loss_pex'][-1], current_month_train)
                writer.add_scalar('Loss/Train/PEy_monthly', train_month_mean_metrics['loss_pey'][-1], current_month_train)
                month_time = time.time() - month_start
                print(f"训练 轮数 {current_epoch} 月份 {month} 完成，耗时: {month_time:.2f}秒")
        for k, v in train_month_mean_metrics.items():         # 计算训练每轮的所有月的平均指标
            train_metrics[k].append(float(np.mean(v)))    
        if rank == 0:
            print_gpu_memory(rank, stage=f"Epoch {current_epoch} 训练完成")


        # ---------------------- 验证阶段：分月分批次处理 ----------------------
        pde_losses.PDE_DIAGNOSTICS_ENABLED = False
        val_month_mean_metrics = defaultdict(list)
        for month in val_months:
            current_month_val += 1
            val_month_batch_metrics = defaultdict(list)  
            if rank == 0:
                print(f"\n处理验证月份：{month}")
                month_start = time.time()  # 记录月份开始时间
            month_dataset = WeatherDataset([month], config.path_data_gfs, config.path_data_era5,  var_names, norm_gfs, norm_era5, norm_bias, landmask)
            if config.run_mode == 'SMOKE':
                month_dataset = torch.utils.data.Subset(month_dataset, list(range(min(len(month_dataset), config.smoke_samples_per_month))))
            month_sampler = torch.utils.data.DistributedSampler(
                month_dataset, 
                num_replicas=world_size, 
                rank=rank, 
                shuffle=False 
            )
            # 创建DataLoader，它现在会利用sampler自动加载当前进程分配到的数据
            month_loader = torch.utils.data.DataLoader(
                month_dataset,
                batch_size=config.batchsize,  # 这是每个GPU的batch_size
                sampler=month_sampler,        # 使用sampler
                num_workers=config.num_workers,  # 多进程加载数据
                pin_memory=True,
                drop_last=True
            )
               
            month_num = int(month[-2:])
            rio = rio_clim[month_num - 1]
            rio_4d = create_tensor_4d(rio, config.batchsize, nleads).to(device)
            for batch_idx, (input_batch, truth_batch, label_batch) in enumerate(month_loader):
                batch_metrics = eval_batch(model, input_batch, label_batch, norm_bias, norm_gfs, var_names, landmask_4d, config, f_4d, dx_4d, dy, dt, rio_4d, lat_weights_4d, device, mode='val')
                 # 验证当前批次
                if rank == 0:
                    month_time = time.time() - month_start
                    # print(f"验证 轮数 {current_epoch} 月份 {month} 批次 {batch_idx} 完成，耗时: {month_time:.2f}秒")
                for k, v in batch_metrics.items():        # 添加单月所有批次指标
                    val_month_batch_metrics[k].extend(v)
                if batch_idx % 10 == 0 and rank == 0:     # 打印日志（仅主进程）
                    print(f"验证 轮数 {current_epoch} 月份 {month} 批次 {batch_idx} | loss_mae: {batch_metrics['loss_mae'][-1]:.5f}, loss_u: {batch_metrics['loss_u'][-1]:.5f},  loss_v: {batch_metrics['loss_v'][-1]:.5f}, loss_p: {batch_metrics['loss_p'][-1]:.5f}, loss_ws: {batch_metrics['loss_ws'][-1]:.5f}") 
                    print(f"loss_pe: {batch_metrics['loss_pe'][-1]:.5f}, loss_pex: {batch_metrics['loss_pex'][-1]:.5f}, loss_pey: {batch_metrics['loss_pey'][-1]:.5f}")
                    print(f"loss_all: {batch_metrics['loss_all'][-1]:.5f}")
                del input_batch, label_batch
            for k, v in val_month_batch_metrics.items():        # 计算单月所有批次的平均指标
                val_month_mean_metrics[k].append(float(np.mean(v)))    
            if rank == 0:
                # 记录训练指标到TensorBoard
                writer.add_scalar('Loss/Val/Total_monthly', val_month_mean_metrics['loss_all'][-1], current_month_val)
                writer.add_scalar('Loss/Val/U_monthly', val_month_mean_metrics['loss_u'][-1], current_month_val)
                writer.add_scalar('Loss/Val/V_monthly', val_month_mean_metrics['loss_v'][-1], current_month_val)
                writer.add_scalar('Loss/Val/P_monthly', val_month_mean_metrics['loss_p'][-1], current_month_val)
                writer.add_scalar('Loss/Val/WS_monthly', val_month_mean_metrics['loss_ws'][-1], current_month_val)
                writer.add_scalar('Loss/Val/PEx_monthly', val_month_mean_metrics['loss_pex'][-1], current_month_val)
                writer.add_scalar('Loss/Val/PEy_monthly', val_month_mean_metrics['loss_pey'][-1], current_month_val)
                writer.add_scalar('MAE/Val/Input_U_monthly', val_month_mean_metrics['mae_input_u'][-1], current_month_val)
                writer.add_scalar('MAE/Val/Output_U_monthly', val_month_mean_metrics['mae_output_u'][-1], current_month_val)
                writer.add_scalar('MAE/Val/Input_V_monthly', val_month_mean_metrics['mae_input_v'][-1], current_month_val)
                writer.add_scalar('MAE/Val/Output_V_monthly', val_month_mean_metrics['mae_output_v'][-1], current_month_val)
                writer.add_scalar('MAE/Val/Input_P_monthly', val_month_mean_metrics['mae_input_p'][-1], current_month_val)
                writer.add_scalar('MAE/Val/Output_P_monthly', val_month_mean_metrics['mae_output_p'][-1], current_month_val)
                month_time = time.time() - month_start
                print(f"验证 轮数 {current_epoch} 月份 {month} 完成，耗时: {month_time:.2f}秒")
        for k, v in val_month_mean_metrics.items():         # 计算验证每轮所有月份的平均指标
            val_metrics[k].append(float(np.mean(v)))   

        # 早停检查 
        my_val_loss = val_metrics['loss_all'][-1]       # 获取当前进程计算出的 平均验证 Loss
        val_loss_tensor = torch.tensor(my_val_loss).to(device)    # 包装成 Tensor 并送入 GPU
        dist.all_reduce(val_loss_tensor, op=dist.ReduceOp.SUM)    # 多卡通信：把所有卡的 Loss 加起来
        global_val_loss = val_loss_tensor.item() / world_size         # 算出全局平均 Loss
        stop_signal = torch.tensor(0).to(device)          # 准备信号旗， 使用全局 Loss 进行早停判断
        if rank == 0:  
            # 注意：这里传入 global_val_loss 而不是 val_metrics['loss_all'][-1]
            if early_stopping(global_val_loss, model.module, epoch, rank):  
                stop_signal += 1  
        #  广播决定
        dist.broadcast(stop_signal, src=0)  # 如果 Rank 0 是 1，执行完这行，Rank 1,2,3 的 stop_signal 也瞬间变 1。
        if stop_signal.item() > 0:
            print("所有进程同步触发早停！")
            # 保持原版早停位置：不执行本轮2024监控，不推进scheduler。
            _save_last_checkpoint(model, optimizer, scheduler, early_stopping, config,
                epoch, rank, world_size, train_metrics, val_metrics, test_metrics,
                current_month_train, current_month_val, current_month_test, global_train_step,
                stopped_after_validation=True)
            break

        if rank == 0:
            print_gpu_memory(rank, stage=f"Epoch {current_epoch} 验证完成")

        # ---------------------- 测试阶段：分月处理 ----------------------
        pde_losses.PDE_DIAGNOSTICS_ENABLED = False
        test_month_mean_metrics = defaultdict(list)
        for month in test_months:
            current_month_test += 1
            test_month_batch_metrics = defaultdict(list)  
            if rank == 0:
                print(f"\n处理测试月份：{month}")
                month_start = time.time()  # 记录月份开始时间
            month_dataset = WeatherDataset([month], config.path_data_gfs, config.path_data_era5,  var_names, norm_gfs, norm_era5, norm_bias, landmask)
            if config.run_mode == 'SMOKE':
                month_dataset = torch.utils.data.Subset(month_dataset, list(range(min(len(month_dataset), config.smoke_samples_per_month))))
            month_sampler = torch.utils.data.DistributedSampler(
                month_dataset, 
                num_replicas=world_size, 
                rank=rank, 
                shuffle=False  
            )              
            # 创建DataLoader，它现在会利用sampler自动加载当前进程分配到的数据
            month_loader = torch.utils.data.DataLoader(
                month_dataset,
                batch_size=config.batchsize,  # 这是每个GPU的batch_size
                sampler=month_sampler,        # 使用sampler
                num_workers=config.num_workers,  # 多进程加载数据
                pin_memory=True,
                drop_last=True
            )
            month_num = int(month[-2:])
            rio = rio_clim[month_num - 1]
            rio_4d = create_tensor_4d(rio, config.batchsize, nleads).to(device)
            for batch_idx, (input_batch, truth_batch, label_batch) in enumerate(month_loader):
                batch_metrics = eval_batch(model, input_batch, label_batch, norm_bias, norm_gfs, var_names, landmask_4d, config, f_4d, dx_4d, dy, dt, rio_4d, lat_weights_4d, device, mode='test') # 测试当前批次
                if rank == 0:
                    month_time = time.time() - month_start
                    # print(f"测试 轮数 {current_epoch} 月份 {month} 批次 {batch_idx} 完成，耗时: {month_time:.2f}秒")
                for k, v in batch_metrics.items():        # 添加单月所有批次指标
                    test_month_batch_metrics[k].extend(v)
                if batch_idx % 10 == 0 and rank == 0:     # 打印日志（仅主进程）
                    print(f"测试 轮数 {current_epoch} 月份 {month} 批次 {batch_idx} | loss_mae: {batch_metrics['loss_mae'][-1]:.5f}, loss_u: {batch_metrics['loss_u'][-1]:.5f},  loss_v: {batch_metrics['loss_v'][-1]:.5f}, loss_p: {batch_metrics['loss_p'][-1]:.5f}, loss_ws: {batch_metrics['loss_ws'][-1]:.5f}") 
                    print(f"loss_pe: {batch_metrics['loss_pe'][-1]:.5f}, loss_pex: {batch_metrics['loss_pex'][-1]:.5f}, loss_pey: {batch_metrics['loss_pey'][-1]:.5f}")
                    print(f"loss_all: {batch_metrics['loss_all'][-1]:.5f}")
                del input_batch, label_batch
            for k, v in test_month_batch_metrics.items():        # 添加单月的所有批次的平均
                test_month_mean_metrics[k].append(float(np.mean(v)))    
            if rank == 0:
                # 记录训练指标到TensorBoard
                writer.add_scalar('Loss/Test/Total_monthly', test_month_mean_metrics['loss_all'][-1], current_month_test)
                writer.add_scalar('Loss/Test/U_monthly', test_month_mean_metrics['loss_u'][-1], current_month_test)
                writer.add_scalar('Loss/Test/V_monthly', test_month_mean_metrics['loss_v'][-1], current_month_test)
                writer.add_scalar('Loss/Test/P_monthly', test_month_mean_metrics['loss_p'][-1], current_month_test)
                writer.add_scalar('Loss/Test/WS_monthly', test_month_mean_metrics['loss_ws'][-1], current_month_test)
                writer.add_scalar('Loss/Test/PEx_monthly', test_month_mean_metrics['loss_pex'][-1], current_month_test)
                writer.add_scalar('Loss/Test/PEy_monthly', test_month_mean_metrics['loss_pey'][-1], current_month_test)
                writer.add_scalar('MAE/Test/Input_U_monthly', test_month_mean_metrics['mae_input_u'][-1], current_month_test)
                writer.add_scalar('MAE/Test/Output_U_monthly', test_month_mean_metrics['mae_output_u'][-1], current_month_test)
                writer.add_scalar('MAE/Test/Input_V_monthly', test_month_mean_metrics['mae_input_v'][-1], current_month_test)
                writer.add_scalar('MAE/Test/Output_V_monthly', test_month_mean_metrics['mae_output_v'][-1], current_month_test)
                writer.add_scalar('MAE/Test/Input_P_monthly', test_month_mean_metrics['mae_input_p'][-1], current_month_test)
                writer.add_scalar('MAE/Test/Output_P_monthly', test_month_mean_metrics['mae_output_p'][-1], current_month_test)
                month_time = time.time() - month_start
                print(f"测试 轮数 {current_epoch} 月份 {month} 完成，耗时: {month_time:.2f}秒")
        for k, v in test_month_mean_metrics.items():         # 添加每轮所有月份的平均
            test_metrics[k].append(float(np.mean(v)))    
        if rank == 0:
            print_gpu_memory(rank, stage=f"Epoch {current_epoch} 测试完成")

        # ---------------------- 日志记录（TensorBoard）& 模型保存 ----------------------
        if rank == 0:
            # 记录训练指标到TensorBoard
            writer.add_scalar('Loss/Train/U', train_metrics['loss_u'][-1], current_epoch)
            writer.add_scalar('Loss/Train/V', train_metrics['loss_v'][-1], current_epoch)
            writer.add_scalar('Loss/Train/P', train_metrics['loss_p'][-1], current_epoch)
            writer.add_scalar('Loss/Train/WS', train_metrics['loss_ws'][-1], current_epoch)
            writer.add_scalar('Loss/Train/PEx', train_metrics['loss_pex'][-1], current_epoch)
            writer.add_scalar('Loss/Train/PEy', train_metrics['loss_pey'][-1], current_epoch)
            # 保存指标到json文件
            filepath = os.path.join(tb_log_dir, "train_metrics.json")
            with open(filepath, 'w') as f:
                json.dump(train_metrics, f, indent=2)

            # 记录验证指标到TensorBoard
            writer.add_scalar('Loss/Val/U', val_metrics['loss_u'][-1], current_epoch)
            writer.add_scalar('Loss/Val/V', val_metrics['loss_v'][-1], current_epoch)
            writer.add_scalar('Loss/Val/P', val_metrics['loss_p'][-1], current_epoch)
            writer.add_scalar('Loss/Val/WS', val_metrics['loss_ws'][-1], current_epoch)
            writer.add_scalar('Loss/Val/PEx', val_metrics['loss_pex'][-1], current_epoch)
            writer.add_scalar('Loss/Val/PEy', val_metrics['loss_pey'][-1], current_epoch)
            writer.add_scalar('MAE/Val/Input_U', val_metrics['mae_input_u'][-1], current_epoch)
            writer.add_scalar('MAE/Val/Output_U', val_metrics['mae_output_u'][-1], current_epoch)
            writer.add_scalar('MAE/Val/Input_V', val_metrics['mae_input_v'][-1], current_epoch)
            writer.add_scalar('MAE/Val/Output_V', val_metrics['mae_output_v'][-1], current_epoch)
            writer.add_scalar('MAE/Val/Input_P', val_metrics['mae_input_p'][-1], current_epoch)
            writer.add_scalar('MAE/Val/Output_P', val_metrics['mae_output_p'][-1], current_epoch)
            # 保存指标到json文件
            filepath = os.path.join(tb_log_dir, "val_metrics.json")
            with open(filepath, 'w') as f:
                json.dump(val_metrics, f, indent=2)

            # 记录测试指标到TensorBoard
            writer.add_scalar('Loss/Test/U', test_metrics['loss_u'][-1], current_epoch)
            writer.add_scalar('Loss/Test/V', test_metrics['loss_v'][-1], current_epoch)
            writer.add_scalar('Loss/Test/P', test_metrics['loss_p'][-1], current_epoch)
            writer.add_scalar('Loss/Test/WS', test_metrics['loss_ws'][-1], current_epoch)
            writer.add_scalar('Loss/Test/PEx', test_metrics['loss_pex'][-1], current_epoch)
            writer.add_scalar('Loss/Test/PEy', test_metrics['loss_pey'][-1], current_epoch)
            writer.add_scalar('MAE/Test/Input_U', test_metrics['mae_input_u'][-1], current_epoch)
            writer.add_scalar('MAE/Test/Output_U', test_metrics['mae_output_u'][-1], current_epoch)
            writer.add_scalar('MAE/Test/Input_V', test_metrics['mae_input_v'][-1], current_epoch)
            writer.add_scalar('MAE/Test/Output_V', test_metrics['mae_output_v'][-1], current_epoch)
            writer.add_scalar('MAE/Test/Input_P', test_metrics['mae_input_p'][-1], current_epoch)
            writer.add_scalar('MAE/Test/Output_P', test_metrics['mae_output_p'][-1], current_epoch)
            # 保存指标到json文件
            filepath = os.path.join(tb_log_dir, "test_metrics.json")
            with open(filepath, 'w') as f:
                json.dump(test_metrics, f, indent=2)
                
            # 记录学习率
            writer.add_scalar('LearningRate', optimizer.param_groups[0]['lr'], current_epoch)

            # 打印Epoch汇总
            print(f"\n[Epoch {current_epoch} 汇总]")
            print(f"训练总损失：{train_metrics['loss_all'][-1]:.5f} | 验证总损失：{val_metrics['loss_all'][-1]:.5f} | 测试总损失：{test_metrics['loss_all'][-1]:.5f}")
            print(f"验证U-MAE（原始的输入/输出）：{val_metrics['mae_input_u'][-1]:.5f}, {val_metrics['mae_output_u'][-1]:.5f}")
            print(f"验证V-MAE（原始的输入/输出）：{val_metrics['mae_input_v'][-1]:.5f}, {val_metrics['mae_output_v'][-1]:.5f}")
            print(f"验证P-MAE（原始的输入/输出）：{val_metrics['mae_input_p'][-1]:.5f}, {val_metrics['mae_output_p'][-1]:.5f}")
            print(f"测试U-MAE（原始的输入/输出）：{test_metrics['mae_input_u'][-1]:.5f}, {test_metrics['mae_output_u'][-1]:.5f}")
            print(f"测试V-MAE（原始的输入/输出）：{test_metrics['mae_input_v'][-1]:.5f}, {test_metrics['mae_output_v'][-1]:.5f}")
            print(f"测试P-MAE（原始的输入/输出）：{test_metrics['mae_input_p'][-1]:.5f}, {test_metrics['mae_output_p'][-1]:.5f}")


            # 定期保存模型
            if (current_epoch) % config.save_interval == 0:
                _atomic_save({'model_state_dict': model.module.state_dict(), 'epoch': current_epoch,
                              'meta': _identity(config), 'best_val_loss': early_stopping.best_loss},
                             os.path.join(config.path_model, f'epoch{current_epoch:03d}.pt'))
                print(f"保存Epoch {current_epoch} 模型")


        # 学习率调度 + 显存清理
        scheduler.step()
        # 仅新增完整断点；原scheduler位置、模型更新与2024监控顺序不变。
        _save_last_checkpoint(model, optimizer, scheduler, early_stopping, config,
            epoch, rank, world_size, train_metrics, val_metrics, test_metrics,
            current_month_train, current_month_val, current_month_test, global_train_step,
            stopped_after_validation=False)
        torch.cuda.empty_cache()
        gc.collect()
        if rank == 0:
            print_gpu_memory(rank, stage=f"Epoch {current_epoch} 显存清理后")  # 清理后打印

    # 关闭TensorBoard Writer（仅主进程）
    if rank == 0 and writer is not None:
        writer.close()
        print_gpu_memory(rank, stage="训练完全结束")  # 最终显存状态
        print("\n训练完成！TensorBoard日志已保存")
    dist.destroy_process_group()



def build_config():
    parser = argparse.ArgumentParser(description='Global PE100 IWW组合训练；沿用原sbatch提交方式')
    parser.add_argument('--seed', type=int, default=SETTINGS['seed'])
    parser.add_argument('--batchsize', type=int, default=SETTINGS['batchsize'])
    parser.add_argument('--epochs', type=int, default=SETTINGS['epochs'])
    parser.add_argument('--num_workers', type=int, default=SETTINGS['num_workers'])
    parser.add_argument('--master_port', type=str, default=SETTINGS['master_port'])
    parser.add_argument('--lr', type=float, default=SETTINGS['lr'])
    parser.add_argument('--weight_decay', type=float, default=SETTINGS['weight_decay'])
    parser.add_argument('--lr_gamma', type=float, default=SETTINGS['lr_gamma'])
    parser.add_argument('--img_size', type=int, nargs='+', default=SETTINGS['img_size'])
    parser.add_argument('--patch_size', type=int, nargs='+', default=SETTINGS['patch_size'])
    parser.add_argument('--window_size', type=int, nargs='+', default=SETTINGS['window_size'])
    parser.add_argument('--in_channels', type=int, default=SETTINGS['in_channels'])
    parser.add_argument('--out_channels', type=int, default=SETTINGS['out_channels'])
    parser.add_argument('--embed_dim', type=int, default=SETTINGS['embed_dim'])
    parser.add_argument('--depths', type=int, nargs='+', default=SETTINGS['depths'])
    parser.add_argument('--num_heads', type=int, nargs='+', default=SETTINGS['num_heads'])
    parser.add_argument('--wloss_u', type=float, default=SETTINGS['wloss_u'])
    parser.add_argument('--wloss_v', type=float, default=SETTINGS['wloss_v'])
    parser.add_argument('--wloss_p', type=float, default=SETTINGS['wloss_p'])
    parser.add_argument('--wloss_ws', type=float, default=SETTINGS['wloss_ws'])
    parser.add_argument('--wloss_pex', type=float, default=SETTINGS['wloss_pex'])
    parser.add_argument('--wloss_pey', type=float, default=SETTINGS['wloss_pey'])
    parser.add_argument('--iw_end_quantile', type=float, dest='end_quantile', default=SETTINGS['end_quantile'])
    parser.add_argument('--iw_max_weight', type=float, dest='max_weight', default=SETTINGS['max_weight'])
    parser.add_argument('--output_underforecast_full', type=float, dest='underforecast_full', default=SETTINGS['underforecast_full'])
    parser.add_argument('--iw_normalize_by_weight', type=int, dest='normalize_by_weight', choices=[0, 1], default=SETTINGS['normalize_by_weight'])
    parser.add_argument('--pde_polar_exclude_deg', type=float, default=SETTINGS['pde_polar_exclude_deg'])
    parser.add_argument('--pde_diag_enabled', type=int, default=SETTINGS['pde_diag_enabled'])
    parser.add_argument('--pde_diag_every_n_calls', type=int, default=SETTINGS['pde_diag_every_n_calls'])
    parser.add_argument('--pde_diag_max_samples', type=int, default=SETTINGS['pde_diag_max_samples'])
    parser.add_argument('--loss_contrib_diag_enabled', type=int, default=SETTINGS['loss_contrib_diag_enabled'])
    parser.add_argument('--loss_contrib_diag_every_n_months', type=int, default=SETTINGS['loss_contrib_diag_every_n_months'])
    parser.add_argument('--loss_contrib_diag_max_sample_elements', type=int, default=SETTINGS['loss_contrib_diag_max_sample_elements'])
    parser.add_argument('--early_stop_patience', type=int, default=SETTINGS['early_stop_patience'])
    parser.add_argument('--early_stop_delta', type=float, default=SETTINGS['early_stop_delta'])
    parser.add_argument('--selection_metric', type=str, default=SETTINGS['selection_metric'])
    parser.add_argument('--save_interval', type=int, default=SETTINGS['save_interval'])
    parser.add_argument('--print_interval', type=int, default=SETTINGS['print_interval'])
    parser.add_argument('--train_year_start', type=int, default=SETTINGS['train_year_start'])
    parser.add_argument('--train_year_end', type=int, default=SETTINGS['train_year_end'])
    parser.add_argument('--val_year', type=int, default=SETTINGS['val_year'])
    parser.add_argument('--smoke_train_months', type=str, nargs='+', default=SETTINGS['smoke_train_months'])
    parser.add_argument('--smoke_val_months', type=str, nargs='+', default=SETTINGS['smoke_val_months'])
    parser.add_argument('--smoke_samples_per_month', type=int, default=SETTINGS['smoke_samples_per_month'])
    parser.add_argument('--path_data_gfs', type=str, default=SETTINGS['path_data_gfs'])
    parser.add_argument('--path_data_era5', type=str, default=SETTINGS['path_data_era5'])
    parser.add_argument('--path_norm_gfs', type=str, default=SETTINGS['path_norm_gfs'])
    parser.add_argument('--path_norm_era5', type=str, default=SETTINGS['path_norm_era5'])
    parser.add_argument('--path_sst_mask', type=str, default=SETTINGS['path_sst_mask'])
    parser.add_argument('--path_rio_clim', type=str, default=SETTINGS['path_rio_clim'])
    parser.add_argument('--path_ws_percentiles', type=str, default=SETTINGS['path_ws_percentiles'])
    parser.add_argument('--path_pretrained', type=str, default=SETTINGS['path_pretrained'])
    parser.add_argument('--output_underforecast_start', type=float, dest='underforecast_start', default=SETTINGS['underforecast_start'])
    parser.add_argument('--iw_curve_power', type=float, dest='curve_power', default=SETTINGS['curve_power'])
    parser.add_argument('--iw_smooth_quantile', type=int, dest='smooth_quantile', choices=[0, 1], default=SETTINGS['smooth_quantile'])
    parser.add_argument('--gpu_id', type=str, default=SETTINGS['gpu_id'])
    parser.add_argument('--time_steps', type=int, default=SETTINGS['img_size'][0])
    parser.add_argument('--lat_size', type=int, default=SETTINGS['img_size'][1])
    parser.add_argument('--lon_size', type=int, default=SETTINGS['img_size'][2])
    parser.add_argument('--path_model', type=str, default=MODEL_ROOT)
    config = parser.parse_args()
    config.start_quantiles_by_lead = list(SETTINGS['start_quantiles_by_lead'])
    config.test_year = SETTINGS['test_year']
    config.smoke_test_months = SETTINGS['smoke_test_months']
    config.training_protocol = 'global_original_v1'
    config.master_port = int(config.master_port)
    config.smooth_quantile = bool(config.smooth_quantile)
    ids = [v.strip() for v in config.gpu_id.split(',')]
    if not ids or any(not v.isdigit() for v in ids) or len(ids) != len(set(ids)):
        raise ValueError('gpu_id应沿用原写法，例如0,1,2,3')
    config.gpu_count = len(config.gpu_id.split(','))
    if config.img_size != [config.time_steps, config.lat_size, config.lon_size]:
        raise ValueError('img_size与time_steps/lat_size/lon_size不一致')
    if config.img_size != [6, 721, 1440]:
        raise ValueError('本批固定全球六时效[6,721,1440]，不是分片实验')
    config.route, config.loss_mode = ROUTE, 'iww_step_sqrt_f0'
    config.run_mode = RUN_MODE.upper()
    config.resume = bool(RESUME)
    if config.route not in ('directtrain','finetune'):
        raise ValueError('ROUTE必须为directtrain或finetune')
    if config.run_mode not in ('FULL','SMOKE'):
        raise ValueError('RUN_MODE必须为FULL或SMOKE')
    if config.run_mode == 'SMOKE':
        config.path_model = os.path.join(config.path_model,'smoke')
        config.epochs = 1
    config.path_log = os.path.join(config.path_model,'logs')
    if config.master_port == 0:
        job_id = os.environ.get('SLURM_JOB_ID',str(os.getpid()))
        config.master_port = 10000 + int(job_id.split('_')[0]) % 45000
    config.master_port = str(config.master_port)  # 原init_distributed写入环境变量，必须为字符串
    if config.route == 'directtrain':
        config.path_pretrained = ''
    if config.train_year_end >= config.val_year or config.val_year >= 2024:
        raise ValueError('本批训练年份应早于2023验证，最佳模型仍仅由2023验证决定')
    if config.save_interval < 1:
        raise ValueError('save_interval沿用原Global正整数轮数，默认40')
    if config.epochs < 1 or config.batchsize < 1 or config.gpu_count < 1:
        raise ValueError('epochs/batchsize/gpu_count必须为正数')
    if config.selection_metric != 'loss_all':
        raise ValueError('沿用原Global：只能按2023验证总损失loss_all选择模型')
    if config.resume:
        if not os.path.isfile(os.path.join(config.path_model,'last.pt')):
            raise FileNotFoundError('RESUME=True但找不到本方案last.pt')
        # 在任何覆盖run_config.json之前先核对断点身份。
        saved = _torch_load(os.path.join(config.path_model,'last.pt'))
        _check_identity(saved.get('meta',{}),config)
        del saved
    else:
        if os.path.isdir(config.path_model) and os.listdir(config.path_model):
            raise FileExistsError('输出目录已有内容：请用RESUME续训，或为新实验设置独立MODEL_ROOT；不会覆盖旧结果。')
        if config.route == 'finetune' and not os.path.isfile(config.path_pretrained):
            raise FileNotFoundError('Global MAE PE100母模型不存在：'+config.path_pretrained)
    return config

if __name__ == '__main__':
    config = build_config()
    if not torch.cuda.is_available() or torch.cuda.device_count() < config.gpu_count:
        raise RuntimeError(f'需要{config.gpu_count}张可见GPU，当前{torch.cuda.device_count()}张；请核对sbatch申请的GPU资源。')
    if int(os.environ.get('WORLD_SIZE','1')) > 1:
        raise RuntimeError('本脚本内部mp.spawn；不要再用torchrun或每GPU启动一份脚本。')
    world_size = len(config.gpu_id.split(','))
    print(f'启动分布式训练 | GPU数：{world_size} | 端口：{config.master_port}',flush=True)
    mp.spawn(main_train, args=(world_size, config), nprocs=world_size, join=True)
