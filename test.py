"""Global PE100 IWW对照损失：独立测试推理。

Match train.py in the same experiment folder. All editable
settings are below. GFS minus the predicted physical bias is the corrected
u/v/MSLP field. Only CRRT Zarr arrays are saved; ERA5 is read for log metrics.
Inference retains the original Global LAND_L1 >= 0.01 landcover mask.
Training still uses its original SST mask; its path is checked only as training
metadata. This preserves the historical Global inference protocol.
The 5-degree polar exclusion belongs only to the PDE training loss.
Run this script from the repository root or pass explicit paths.
"""

# ===================== 集中选项：提交sbatch前在这里修改 =====================
ROUTE = "finetune"                # 直接训练directtrain / 微调finetune
RUN_MODE = "FULL"                    # 与训练对应；SMOKE读smoke权重，仅测首月2样本
YEAR = 2024                         # 改为2023即可推理验证集
MONTHS = list(range(1, 13))
MAX_SAMPLES_PER_MONTH = 0            # 0为整月；小样自检可设2，另存smoke目录
BATCH_SIZE = 1
GPU_ID = 0                          # logical GPU index within Slurm allocation
SEED = 12
ALLOW_CPU_FALLBACK = False
OVERWRITE_EXISTING = False           # 已有CRRT默认不覆盖；明确重算时才改True

# 固定路径均写成完整绝对路径。2023/2024分别运行对应test文件。
MODEL_DIR = "./checkpoints/ug_hvw"
CHECKPOINT_PATH = "./checkpoints/ug_hvw/best.pt"
RESULT_DIR = "./outputs/2024"
RESULT_DIR_2023 = "./outputs/2023"
RESULT_DIR_2024 = "./outputs/2024"
EXPECTED_STARTS = [89.0, 90.0, 90.0, 90.0, 89.0, 88.0]
EXPECTED_SMOOTH = False
EXPECTED_POWER = 0.5
DATA_DIR = "./data/processed"
NORM_DIR = "./data/processed"
LAND_MASK_PATH = "./data/ancillary/gfs.0p25.2015011500.nc"

# 模型结构必须与Global v1_2训练文件一致。
MODEL_CONFIG = {
    "img_size": [6, 721, 1440], "patch_size": [1, 4, 4],
    "in_channels": 3, "out_channels": 3, "embed_dim": 48,
    "depths": [2, 2, 2], "num_heads": [3, 6, 8], "window_size": [6, 9, 9],
}
# ===================== END OF OPTIONS ======================================

import os
os.environ.setdefault("CUDNN_V8_API_ENABLED", "0")
import argparse
from datetime import datetime
import gc
import json
from pathlib import Path
import time

import numpy as np
import torch
import xarray as xr
import zarr
import numcodecs
from model import SwinTransformerSys3D

torch.backends.cudnn.enabled = False
VARIABLES = ("u10m", "v10m", "mslp")
LEADS = (0, 24, 48, 72, 96, 120)


def default_paths(route, year, run_mode="FULL"):
    if route != "finetune" or run_mode not in ("FULL", "SMOKE"):
        raise ValueError("This experiment uses finetune FULL/SMOKE only")
    if int(year) not in (2023,2024):
        raise ValueError("Use the explicit 2023 or 2024 inference script")
    result = RESULT_DIR_2023 if int(year)==2023 else RESULT_DIR_2024
    model = MODEL_DIR + "/smoke/best.pt" if run_mode=="SMOKE" else CHECKPOINT_PATH
    return model, result


def load_zarr_data(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(file_path)
    root = zarr.open_group(file_path, mode="r")
    values = root["data"][:].astype("float32")
    run_times = np.asarray(root["run_times"][:])
    if values.ndim != 4 or tuple(values.shape[1:]) != tuple(MODEL_CONFIG["img_size"]):
        raise ValueError(f"{file_path}: shape={values.shape}; expected (N,6,721,1440)")
    if run_times.ndim != 1 or len(run_times) != len(values):
        raise ValueError(f"{file_path}: run_times do not match sample axis")
    if len(np.unique(run_times)) != len(run_times):
        raise ValueError(f"{file_path}: duplicate run_times")
    return values, run_times


def check_times(expected, actual, file_path):
    # train uses astype(str) to compare timestamps; preserve the first GFS array for output.
    actual = np.asarray(actual)
    if expected is not None and not np.array_equal(np.asarray(expected).astype(str), actual.astype(str)):
        raise ValueError(f"GFS/ERA5 variable run_times are not aligned: {file_path}")
    return actual if expected is None else expected


def load_sst_mask(sst_path):
    """加载海陆mask，返回numpy数组"""
    with xr.open_dataset(sst_path) as ds:
        sst_data = ds['sst'].values.astype('float32')
    sst_data = sst_data[0, ::-1, :]  # 纬度从南到北
    return np.isnan(sst_data)

def load_land_mask(land_path):
    """加载陆地覆盖比例mask，返回numpy数组"""
    with xr.open_dataset(land_path) as ds:
        landcover_data = ds['LAND_L1'].values.astype('float32')
    landcover_data = landcover_data[0, ::-1, :]   # 纬度从南到北
    land_mask = (landcover_data >= 0.01)
    return land_mask


def validate_checkpoint_metadata(meta, route, loss_mode, img_size, run_mode="FULL",
                                 model_config=None):
    if not isinstance(meta, dict):
        raise ValueError("New experiment checkpoint must contain a meta dictionary")
    if meta.get('training_protocol') != 'global_original_v1':
        raise ValueError('Checkpoint does not match the global UG-HVW training protocol')
    for key, expected in (("route", route), ("loss_mode", loss_mode), ("run_mode", run_mode)):
        if meta.get(key) != expected:
            raise ValueError(f"Checkpoint {key}={meta.get(key)!r}; requested {expected!r}")
    architecture = model_config or {"img_size": img_size}
    for key, expected in architecture.items():
        actual = meta.get(key)
        if isinstance(expected, (list, tuple)):
            equal = isinstance(actual, (list, tuple)) and tuple(actual) == tuple(expected)
        else:
            equal = actual == expected
        if not equal:
            raise ValueError(f"Checkpoint model configuration {key}={actual!r}, expected {expected!r}")
    for key in ("wloss_pex", "wloss_pey"):
        if key not in meta or float(meta[key]) != 100.0:
            raise ValueError(f"Checkpoint physics-loss coefficient {key} must equal 100")
    return meta


def checkpoint_state_and_metadata(checkpoint, config):
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError("Expected this experiment's best.pt/last.pt with model_state_dict and meta; raw legacy weights are not accepted for test")
    meta = validate_checkpoint_metadata(checkpoint.get("meta"), config.route, config.loss_mode,
        MODEL_CONFIG["img_size"], run_mode=config.run_mode, model_config=MODEL_CONFIG)
    expected_weights = dict(start_quantiles_by_lead=EXPECTED_STARTS,
        smooth_quantile=EXPECTED_SMOOTH, curve_power=EXPECTED_POWER,
        end_quantile=99.0, max_weight=5.0, normalize_by_weight=1,
        underforecast_start=0.0, underforecast_full=0.0)
    for key, expected in expected_weights.items():
        if meta.get(key) != expected:
            raise ValueError(f"Checkpoint weight configuration {key}={meta.get(key)!r}, expected {expected!r}")
    state = checkpoint["model_state_dict"]
    return state, meta


def load_model(config, device):
    checkpoint = torch.load(config.path_model, map_location="cpu", weights_only=False)
    state, meta = checkpoint_state_and_metadata(checkpoint, config)
    if not isinstance(state, dict) or not state:
        raise ValueError("Empty or invalid model_state_dict")
    prefixed = [key.startswith("module.") for key in state]
    if any(prefixed) and not all(prefixed):
        raise ValueError("Mixed DDP/non-DDP checkpoint keys")
    if all(prefixed):
        state = {key[7:]: value for key, value in state.items()}
    model = SwinTransformerSys3D(
        img_size=tuple(MODEL_CONFIG["img_size"]), patch_size=tuple(MODEL_CONFIG["patch_size"]),
        in_chans=MODEL_CONFIG["in_channels"], out_chans=MODEL_CONFIG["out_channels"],
        embed_dim=MODEL_CONFIG["embed_dim"], depths=MODEL_CONFIG["depths"],
        num_heads=MODEL_CONFIG["num_heads"], window_size=tuple(MODEL_CONFIG["window_size"]),
        use_checkpoint=False,
    ).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    print(f"Loaded checkpoint epoch={checkpoint.get('epoch')} route={config.route} loss={config.loss_mode}")
    del state, checkpoint
    return model, meta

def load_zarr_norm_params(norm_path):
    """从Zarr加载标准化参数"""
    if not os.path.exists(norm_path):
        raise FileNotFoundError(f"标准化Zarr文件不存在: {norm_path}")
    root = zarr.open_group(norm_path, mode='r')
    global_stats = root['global_stats'][:].astype('float32')
    return global_stats[0], global_stats[1]

def normalize_data(data, mean, std):
    """标准化"""
    if mean.ndim == 1 and mean.shape[0] == 6:
        mean = mean.reshape(1, 6, 1, 1)
        std = std.reshape(1, 6, 1, 1)
    return (data - mean) / std

def denormalize_data(data, mean, std):
    """反标准化"""
    if data.ndim == 4:
        if mean.ndim == 1 and mean.shape[0] == 6:
            mean = mean.reshape(1, 6, 1, 1)
            std = std.reshape(1, 6, 1, 1)
    return data * std + mean

def compute_wind_direction(u, v):
    """计算风向（气象角度，0°为正北，顺时针旋转），返回0-360度。"""
    # 计算角度（弧度），注意：atan2(v, u) 不是 atan2(u, v)
    wd_rad = np.arctan2(-u, -v)  # 注意负号，因为气象风向是风来的方向

    # 转换为度（0-360）
    wd_deg = np.degrees(wd_rad) % 360.0
    return wd_deg

def compute_angle_difference(angle1, angle2):
    """计算两个角度之间的最小差值并返回[-180,180]范围差值。"""
    diff = angle1 - angle2
    # 处理角度循环：将差值调整到[-180, 180]范围内
    diff = (diff + 180) % 360 - 180
    return diff

def compute_ocean_mae(pred, true, landmask,  var_name, lat_weights=None):
    """计算海洋区域MAE，支持纬度加权以及wd10m循环角度差。"""
    # 1.确保landmask与pred形状一致
    if landmask.ndim == 2 and pred.ndim > 2:
        # 扩展landmask到pred的形状
        new_shape = list(pred.shape)
        new_shape[-2:] = landmask.shape
        landmask_expanded = np.broadcast_to(landmask, new_shape)
    else:
        landmask_expanded = landmask
    # 只取海洋区域
    ocean_mask = ~landmask_expanded
    if len(ocean_mask) == 0:
        return 0.0

    # 2.判断是否风向
    is_wd = var_name is not None and ('wd10m' in var_name)
    if is_wd:
        # 风向：用角度差函数计算最小差值，再取绝对值
        diff = compute_angle_difference(pred, true)
        abs_err = np.abs(diff)
    else:
        # 风速/其他标量：沿用原绝对差
        abs_err = np.abs(pred - true)

    # 3.如果没有提供纬度权重，使用简单平均
    if lat_weights is None:
        # 只取海洋区域的误差
        abs_err_ocean = abs_err[ocean_mask]
        if len(abs_err_ocean) == 0:
            return 0.0
        return np.mean(abs_err_ocean)

    # 4. 纬度加权
    if lat_weights.ndim == 1:
        lat_weights = lat_weights.reshape(1, 1, -1, 1)
    weighted_err = abs_err * lat_weights * ocean_mask
    weight_sum = lat_weights * ocean_mask

    # 加权平均
    return weighted_err.sum() / (weight_sum.sum() + 1e-12)


def compute_unified_month_metrics(gfs_data, crrt_data, era5_data, landmask, lat_weights, var_name, idx_var):
    """统一计算u/v/p/ws/wd月度分时效海洋MAE统计。"""
    print(f'计算 {var_name} 月度误差统计')
    metrics = {}
    nleads = 6
    lead_hours = [0, 24, 48, 72, 96, 120]
    ocean_mask = ~landmask
    # 1.计算整体统计
    # print(f"计算整体统计...")
    # mae_gfs = compute_ocean_mae(gfs_data, era5_data, landmask, lat_weights)
    # mae_crrt = compute_ocean_mae(crrt_data, era5_data, landmask, lat_weights)
    # metrics[f'mae_gfs_{var_name}'] = mae_gfs
    # metrics[f'mae_crrt_{var_name}'] = mae_crrt
    # metrics[f'improvement_{var_name}'] = (mae_gfs - mae_crrt)/mae_gfs * 100
    # print(f"{var_name}: GFS MAE={mae_gfs:.4f}, 订正 MAE={mae_crrt:.4f}, 改进了{metrics[f'improvement_{var_name}']:.4f}%")
    # 2.分时效计算
    print(f"计算分预报时效统计...")
    mae_gfs_lead = np.zeros(nleads)
    mae_crrt_lead = np.zeros(nleads)
    mae_imprv_lead = np.zeros(nleads)
    for lead_idx, lead_hour in enumerate(lead_hours):
        if var_name in ['u10m', 'v10m', 'mslp']:
            # 使用统一的compute_ocean_mae函数 计算当前时效的数据误差 [N, 721, 144]
            mae_gfs_lead[lead_idx] = compute_ocean_mae(gfs_data[:, idx_var, lead_idx], era5_data[:, idx_var, lead_idx], landmask, var_name, lat_weights)
            mae_crrt_lead[lead_idx] = compute_ocean_mae(crrt_data[:, idx_var,lead_idx], era5_data[:, idx_var, lead_idx], landmask, var_name, lat_weights)
            mae_imprv_lead[lead_idx] = (mae_gfs_lead[lead_idx] - mae_crrt_lead[lead_idx]) / mae_gfs_lead[lead_idx] * 100
        elif var_name == 'ws10m':
            # 计算风速
            ws_gfs = np.sqrt(gfs_data[:, 0, lead_idx]**2 + gfs_data[:, 1, lead_idx]**2)  # (N,6,721,1440)
            ws_crrt = np.sqrt(crrt_data[:, 0, lead_idx]**2 + crrt_data[:, 1, lead_idx]**2)  # (N,6,721,1440)
            ws_era5 = np.sqrt(era5_data[:, 0, lead_idx]**2 + era5_data[:, 1, lead_idx]**2)  # (N,6,721,1440)
            # 使用统一的compute_ocean_mae函数 计算当前时效的数据误差 [N, 721, 144]
            mae_gfs_lead[lead_idx] = compute_ocean_mae(ws_gfs, ws_era5, landmask, var_name, lat_weights)
            mae_crrt_lead[lead_idx] = compute_ocean_mae(ws_crrt, ws_era5, landmask, var_name, lat_weights)
            mae_imprv_lead[lead_idx] = (mae_gfs_lead[lead_idx] - mae_crrt_lead[lead_idx]) / mae_gfs_lead[lead_idx] * 100
            del ws_gfs, ws_era5, ws_crrt
        elif var_name == 'wd10m':
            wd_gfs = compute_wind_direction(gfs_data[:, 0, lead_idx], gfs_data[:, 1, lead_idx])
            wd_crrt = compute_wind_direction(crrt_data[:, 0, lead_idx], crrt_data[:, 1, lead_idx])
            wd_era5 = compute_wind_direction(era5_data[:, 0, lead_idx], era5_data[:, 1, lead_idx])
            # 使用统一的compute_ocean_mae函数 计算当前时效的数据误差 [N, 721, 144]
            mae_gfs_lead[lead_idx] = compute_ocean_mae(wd_gfs, wd_era5, landmask, var_name, lat_weights)
            mae_crrt_lead[lead_idx] = compute_ocean_mae(wd_crrt, wd_era5, landmask, var_name, lat_weights)
            mae_imprv_lead[lead_idx] = (mae_gfs_lead[lead_idx] - mae_crrt_lead[lead_idx]) / mae_gfs_lead[lead_idx] * 100
            del wd_gfs, wd_era5, wd_crrt
        print(f"  {lead_hour}h: GFS={mae_gfs_lead[lead_idx]:.4f}, 订正={mae_crrt_lead[lead_idx]:.4f}, 改进了{mae_imprv_lead[lead_idx]:.4f}%")

    metrics[f'mae_gfs_{var_name}_6lead'] = mae_gfs_lead
    metrics[f'mae_crrt_{var_name}_6lead'] = mae_crrt_lead
    metrics[f'mae_improvement_{var_name}_6lead'] = mae_imprv_lead
    print(f" {var_name} 月度误差统计计算完成")

    return metrics

def month_metrics(gfs, crrt, truth, landmask, lat_weights):
    # 原Global统计函数原样复用，保留分时效MAE及相对GFS改善率字段。
    metrics = {"sample_count": int(gfs.shape[0])}
    for j, variable in enumerate(('u10m', 'v10m', 'mslp', 'ws10m', 'wd10m')):
        original = compute_unified_month_metrics(
            gfs, crrt, truth, landmask, lat_weights, variable, j)
        metrics.update({key: value.tolist() if isinstance(value, np.ndarray) else value
                        for key, value in original.items()})
    return metrics



def crrt_paths(month, save_dir):
    return [Path(save_dir) / f"crrt_{variable}_{month}_{lead:03d}h.zarr"
            for variable in VARIABLES for lead in LEADS]


def check_output_paths(month, save_dir, overwrite):
    root = Path(save_dir).resolve()
    for path in crrt_paths(month, save_dir):
        if path.is_symlink() or path.resolve().parent != root:
            raise ValueError(f"Output path is outside the configured result directory: {path}")
        if path.exists() and not overwrite:
            raise FileExistsError(f"Output already exists: {path}; set OVERWRITE_EXISTING only to intentionally replace this experiment's output")


def save_zarr_results(month, save_dir, output_data, run_times, overwrite=False):
    check_output_paths(month, save_dir, overwrite)
    os.makedirs(save_dir, exist_ok=True)
    compressor = numcodecs.Blosc(cname="lz4", clevel=5, shuffle=numcodecs.Blosc.SHUFFLE, blocksize=0)
    times = [value.decode("utf-8") if isinstance(value, bytes) else value for value in run_times.tolist()]
    for j, variable in enumerate(VARIABLES):
        for k, lead in enumerate(LEADS):
            path = os.path.join(save_dir, f"crrt_{variable}_{month}_{lead:03d}h.zarr")
            values = output_data[:, j, k]
            array = zarr.open_array(path, mode="w", shape=values.shape,
                                    chunks=(1,) + tuple(values.shape[-2:]), dtype="float32", compressor=compressor)
            array[:] = values
            array.attrs["run_times"] = times
    print(f"Saved CRRT only: {month}, 3 variables x 6 leads")


def process_single_month(model, month, config, device, landmask, lat_weights, norm_gfs, norm_bias):
    check_output_paths(month, config.save_dir, config.overwrite)
    gfs_list, truth_list, run_times = [], [], None
    for variable in VARIABLES:
        for source, output in (("gfs", gfs_list), ("era5", truth_list)):
            path = os.path.join(config.path_data_dir, f"{source}_{variable}_{month}.zarr")
            values, current_times = load_zarr_data(path)
            run_times = check_times(run_times, current_times, path)
            if config.max_samples > 0:
                values = values[:config.max_samples]
            output.append(values)
    if config.max_samples > 0:
        run_times = run_times[:config.max_samples]
    if len(run_times) == 0:
        raise ValueError(f"Empty month: {month}")
    gfs_all, truth_all = np.stack(gfs_list, axis=1), np.stack(truth_list, axis=1)
    del gfs_list, truth_list, values, current_times
    gfs_norm_all = np.stack([normalize_data(gfs_all[:, j], norm_gfs[v]["mean"], norm_gfs[v]["std"])
                             for j, v in enumerate(VARIABLES)], axis=1)
    gfs_norm_all[..., landmask] = 0.0
    if not np.isfinite(gfs_norm_all).all():
        raise ValueError(f"Non-finite model inputs after original Global landcover masking: {month}")
    crrt_all = np.zeros_like(gfs_all)
    started = time.time()
    with torch.no_grad():
        for start in range(0, len(run_times), config.batchsize):
            batch = gfs_norm_all[start:start + config.batchsize]
            x = torch.from_numpy(batch).to(device=device, dtype=torch.float32)
            output_bias = model(x).float().cpu().numpy()
            if output_bias.shape != batch.shape:
                raise ValueError(f"Model output shape {output_bias.shape} differs from {batch.shape}")
            for j, variable in enumerate(VARIABLES):
                bias = denormalize_data(output_bias[:, j], norm_bias[variable]["mean"], norm_bias[variable]["std"])
                original = denormalize_data(batch[:, j], norm_gfs[variable]["mean"], norm_gfs[variable]["std"])
                corrected = original - bias
                corrected[..., landmask] = 0.0
                if not np.isfinite(corrected).all():
                    raise ValueError(f"Non-finite corrected output: {month} {variable}")
                crrt_all[start:start + len(batch), j] = corrected
            del x, output_bias
    print(f"{month}: inference {time.time()-started:.1f}s, {len(run_times)} samples")
    del gfs_norm_all
    metrics = month_metrics(gfs_all, crrt_all, truth_all, landmask, lat_weights)
    save_zarr_results(month, config.save_dir, crrt_all, run_times, config.overwrite)
    del gfs_all, crrt_all, truth_all
    gc.collect()
    return metrics


def build_config():
    parser = argparse.ArgumentParser(description="Global PE100 IWW对照模型测试（只保存CRRT）")
    # 沿用原Global测试文件的参数名和parse_args写法；默认值在文件前面修改。
    # 基础配置
    parser.add_argument('--seed', type=int, default=SEED, help='随机种子')
    parser.add_argument('--batchsize', type=int, default=BATCH_SIZE, help='批次大小')
    parser.add_argument('--gpu_id', type=int, default=GPU_ID, help='GPU ID')
    # 模型配置：必须与本实验Global训练结构一致。
    parser.add_argument('--in_channels', type=int, default=MODEL_CONFIG['in_channels'], help='输入通道数')
    parser.add_argument('--out_channels', type=int, default=MODEL_CONFIG['out_channels'], help='输出通道数')
    parser.add_argument('--time_steps', type=int, default=MODEL_CONFIG['img_size'][0], help='输入时间步数')
    parser.add_argument('--lat_size', type=int, default=MODEL_CONFIG['img_size'][1], help='输入原始纬度格点数')
    parser.add_argument('--lon_size', type=int, default=MODEL_CONFIG['img_size'][2], help='输入原始经度格点数')
    parser.add_argument('--embed_dim', type=int, default=MODEL_CONFIG['embed_dim'], help='初始嵌入维度')
    parser.add_argument('--patch_size', type=int, nargs='+', default=MODEL_CONFIG['patch_size'], help='模型token尺寸')
    parser.add_argument('--window_size', type=int, nargs='+', default=MODEL_CONFIG['window_size'], help='窗口大小')
    parser.add_argument('--img_size', type=int, nargs='+', default=MODEL_CONFIG['img_size'], help='输入尺寸')
    parser.add_argument('--depths', type=int, nargs='+', default=MODEL_CONFIG['depths'], help='各层block数')
    parser.add_argument('--num_heads', type=int, nargs='+', default=MODEL_CONFIG['num_heads'], help='各层heads数')
    # 路径配置
    parser.add_argument('--path_data_dir', type=str, default=DATA_DIR, help='GFS/ERA5月度数据目录')
    parser.add_argument('--path_norm_dir', type=str, default=NORM_DIR, help='标准化参数目录')
    parser.add_argument('--path_land_mask', type=str, default=LAND_MASK_PATH, help='推理沿用原Global的landcover掩膜')
    parser.add_argument('--path_model', type=str, default=CHECKPOINT_PATH, help='本路线最佳模型权重')
    parser.add_argument('--save_dir', type=str, default=RESULT_DIR, help='本路线CRRT保存目录')
    config = parser.parse_args()
    config.route = ROUTE
    config.loss_mode = "iww_step_sqrt_f0"  # 本目录固定的独立损失对照
    config.run_mode = str(RUN_MODE).upper()
    config.year = int(YEAR)
    config.months = list(MONTHS)
    config.max_samples = int(MAX_SAMPLES_PER_MONTH)
    for key, expected in MODEL_CONFIG.items():
        actual = getattr(config, key)
        equal = tuple(actual) == tuple(expected) if isinstance(expected, (list, tuple)) else actual == expected
        if not equal:
            raise ValueError(f'模型参数{key}={actual}与本实验Global训练结构{expected}不一致')
    if [config.time_steps, config.lat_size, config.lon_size] != list(MODEL_CONFIG['img_size']):
        raise ValueError('time_steps/lat_size/lon_size必须与本实验Global输入尺寸一致')
    if config.batchsize < 1 or config.max_samples < 0:
        raise ValueError("batchsize must be positive; max_samples must be nonnegative")
    if not config.months or len(set(config.months)) != len(config.months) or any(m < 1 or m > 12 for m in config.months):
        raise ValueError("MONTHS must contain unique calendar months between 1 and 12")
    if config.run_mode == "SMOKE":
        config.months = config.months[:1]
        config.max_samples = config.max_samples if config.max_samples > 0 else 2
    model_path, result_path = default_paths(config.route, config.year, config.run_mode)
    config.path_model = model_path if config.path_model == CHECKPOINT_PATH else (config.path_model or model_path)
    config.save_dir = result_path if config.save_dir == RESULT_DIR else (config.save_dir or result_path)
    if config.max_samples:
        config.save_dir = os.path.join(config.save_dir, "smoke")
    config.overwrite = OVERWRITE_EXISTING
    return config


def main_infer(config):
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{config.gpu_id}")
    elif ALLOW_CPU_FALLBACK:
        device = torch.device("cpu")
    else:
        raise RuntimeError("CUDA is unavailable; refusing accidental full Global inference on CPU")
    print(f"ROUTE={config.route} LOSS={config.loss_mode} RUN_MODE={config.run_mode} YEAR={config.year} MONTHS={config.months}")
    print(f"CHECKPOINT={config.path_model}\nCRRT_OUTPUT={config.save_dir}\nDEVICE={device}")
    model, meta = load_model(config, device)
    landmask = load_land_mask(config.path_land_mask)
    if tuple(landmask.shape) != tuple(MODEL_CONFIG["img_size"][-2:]):
        raise ValueError("Landcover mask shape does not match Global architecture")
    lat = np.linspace(-90, 90, 721)
    lat_weights = np.cos(np.pi / 180 * lat)
    norm_gfs, norm_bias = {}, {}
    for variable in VARIABLES:
        for source, output in (("gfs", norm_gfs), ("bias", norm_bias)):
            mean, std = load_zarr_norm_params(os.path.join(config.path_norm_dir, f"{source}_global_stats_{variable}_2015-2022.zarr"))
            if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
                raise ValueError(f"Invalid normalization parameters: {source} {variable}")
            output[variable] = {"mean": mean, "std": std}
    os.makedirs(config.save_dir, exist_ok=True)
    run_info = {"route": config.route, "loss_mode": config.loss_mode, "run_mode": config.run_mode,
                "year": config.year,
                "months": config.months, "max_samples": config.max_samples, "checkpoint": config.path_model,
                "checkpoint_meta": {key: value for key, value in meta.items() if not key.startswith("path_")}, "mask_source": "landcover", "mask_path": config.path_land_mask,
                "saved_data": ["crrt"], "leads": list(LEADS), "created": datetime.now().isoformat()}
    with open(os.path.join(config.save_dir, f"inference_{config.year}.json"), "w", encoding="utf-8") as f:
        json.dump(run_info, f, ensure_ascii=False, indent=2, default=str)
    all_metrics = {}
    for month in config.months:
        month_str = f"{config.year}{month:02d}"
        all_metrics[month_str] = process_single_month(model, month_str, config, device, landmask, lat_weights, norm_gfs, norm_bias)
        with open(os.path.join(config.save_dir, f"monthly_stats_{config.year}.json"), "w", encoding="utf-8") as f:
            json.dump(all_metrics, f, indent=2)
    # 原Global口径：月份等权平均，保存5位小数，沿用annual_stats.json名称和字段。
    annual_stats = {}
    for variable in ("u10m", "v10m", "mslp", "ws10m", "wd10m"):
        for product in ("gfs", "crrt"):
            key = f"mae_{product}_{variable}_6lead"
            mean_values = np.mean([m[key] for m in all_metrics.values()], axis=0)
            annual_stats[key] = [round(x, 5) for x in mean_values.tolist()]
    with open(os.path.join(config.save_dir, 'annual_stats.json'), "w", encoding="utf-8") as f:
        json.dump(annual_stats, f, ensure_ascii=False, indent=2)
    sample_count = sum(m["sample_count"] for m in all_metrics.values())
    print(f"Inference completed: {sample_count} samples, six leads; CRRT only")
    print(f"RESULT={config.save_dir}")


if __name__ == "__main__":
    main_infer(build_config())
