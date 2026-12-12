# -*- coding: utf-8 -*-
"""Global PE100 IWW_F0 wind-speed loss ablation.

The IWW implementation is retained from audited P0 PE100. The F0 gate
is the strict hard switch (underprediction > 0); normalization is retained.
Only the wind-speed branch changes. The Global physics_loss module continues to
provide u/v/p MAE and the original Global periodic-ocean PDE implementation.
mask=True denotes land. Wind speed inputs have shape [B,T,H,W] in m/s.
"""
import os
import numpy as np
import torch
from torch import nn

def load_global_ws_percentiles(percentile_path, device="cpu"):
    """加载 ERA5 全球海洋 cos(lat) 面积加权 P1-P99 一维 WS 阈值。"""
    if percentile_path is None or str(percentile_path).strip() == '':
        raise ValueError('已启用Output-underforecast gated IWW WS loss，但path_ws_percentiles为空')
    if not os.path.exists(percentile_path):
        raise FileNotFoundError(f'全球ws10m分位数Zarr不存在: {percentile_path}')
    import zarr
    root = zarr.open_group(percentile_path, mode='r')
    if 'data' not in root or 'quantile_levels' not in root:
        raise KeyError(f'{percentile_path}必须同时包含data和quantile_levels数组')
    if not bool(root.attrs.get('global_not_gridpoint', False)):
        raise ValueError('分位数文件global_not_gridpoint属性不为True；bridge要求全球一维阈值')
    if not bool(root.attrs.get('ocean_only', False)):
        raise ValueError('分位数文件ocean_only属性不为True')
    if not bool(root.attrs.get('area_weighted', False)):
        raise ValueError('分位数文件area_weighted属性不为True')
    thresholds_np = root['data'][:].astype('float32')
    levels_np = root['quantile_levels'][:].astype('float32')
    if thresholds_np.ndim != 1 or levels_np.ndim != 1:
        raise ValueError(f'bridge要求一维[Q]阈值/levels，实际{thresholds_np.shape}/{levels_np.shape}')
    if thresholds_np.shape[0] != levels_np.shape[0] or thresholds_np.shape[0] < 2:
        raise ValueError('全球阈值数量与quantile_levels不一致或数量不足')
    if not np.all(np.isfinite(thresholds_np)) or not np.all(np.isfinite(levels_np)):
        raise ValueError('全球分位数阈值/levels存在NaN或Inf')
    if np.any(np.diff(levels_np) <= 0) or np.any(np.diff(thresholds_np) < 0):
        raise ValueError('全球分位数levels必须严格递增，阈值必须单调不减')
    thresholds = torch.tensor(thresholds_np.tolist(), dtype=torch.float32, device=device)
    levels = torch.tensor(levels_np.tolist(), dtype=torch.float32, device=device)
    return thresholds, levels


def inverse_weight_mae_ws_mask_global_v2(pred, target, mask, lat_weights, percentile_thresholds, quantile_levels=None, max_weight=50.0, normalize_by_iw_weight=False, eps=1e-12, return_weight_stats=False, weight_mode='paper_scheepens_2023', start_quantile=50.0, end_quantile=99.0, curve_power=1.0, smooth_quantile=False, paper_auto_max_weight=True, return_aux=False):
    """使用一维全球分位数阈值[Q]计算全球海洋10 m风速逆加权MAE。

    return_aux=True 仅用于 no_grad 数学诊断，并要求 return_weight_stats=True；
    此时额外返回 matched_quantile 与 inv_weight，避免验证阶段为诊断重复构造权重场。
    默认 return_aux=False，保持原返回接口完全不变。
    """
    if return_aux and not return_weight_stats:
        raise ValueError('return_aux=True时必须同时设置return_weight_stats=True')
    if pred.shape != target.shape:
        raise ValueError(f'预测值与真值维度不匹配: {pred.shape} vs {target.shape}')
    if mask.shape != target.shape:
        raise ValueError(f'海陆掩码与风速维度不匹配: {mask.shape} vs {target.shape}')
    if target.ndim != 4:
        raise ValueError(f'pred和target必须为四维[B,T,H,W]，当前target维度为{target.shape}')
    if percentile_thresholds is None:
        raise ValueError('使用全局逆加权风速损失时，percentile_thresholds不可为空')
    if percentile_thresholds.ndim != 1:
        raise ValueError(f'全局percentile_thresholds必须为一维[Q]，当前维度为{percentile_thresholds.shape}')
    if not 0.0 < float(start_quantile) < float(end_quantile) < 100.0:
        raise ValueError(f'必须满足0 < start_quantile < end_quantile < 100，当前start={start_quantile}, end={end_quantile}')
    weight_mode = str(weight_mode).lower()
    valid_modes = ('paper_scheepens_2023', 'anchored_inverse')
    if weight_mode not in valid_modes:
        raise ValueError(f'weight_mode仅支持{valid_modes}，当前为{weight_mode}')
    if weight_mode == 'anchored_inverse' and max_weight is None:
        raise ValueError('anchored_inverse模式必须明确设置max_weight')
    if weight_mode == 'anchored_inverse' and float(max_weight) < 1.0:
        raise ValueError(f'anchored_inverse模式下max_weight必须不小于1，当前为{max_weight}')
    if weight_mode == 'anchored_inverse' and float(curve_power) <= 0.0:
        raise ValueError(f'curve_power必须大于0，当前为{curve_power}')
    device = target.device
    dtype = target.dtype
    thresholds = percentile_thresholds.to(device=device, dtype=dtype).flatten()
    n_q = thresholds.numel()
    if quantile_levels is None:
        levels = torch.arange(1, 1 + n_q, device=device, dtype=dtype)
    elif torch.is_tensor(quantile_levels):
        levels = quantile_levels.to(device=device, dtype=dtype).flatten()
    else:
        levels = torch.tensor(quantile_levels, device=device, dtype=dtype).flatten()
    if levels.numel() != n_q:
        raise ValueError(f'quantile_levels长度{levels.numel()}与阈值数量{n_q}不一致')
    if bool(torch.any(levels <= 0).item()) or bool(torch.any(levels >= 100).item()):
        raise ValueError('所有分位数必须位于(0,100)')
    if n_q > 1 and (not bool(torch.all(levels[1:] > levels[:-1]).item())):
        raise ValueError('quantile_levels必须严格单调递增')
    if n_q > 1 and (not bool(torch.all(thresholds[1:] >= thresholds[:-1]).item())):
        raise ValueError('全球分位数阈值必须单调不减')
    start_q = torch.as_tensor(start_quantile, device=device, dtype=dtype)
    end_q = torch.as_tensor(end_quantile, device=device, dtype=dtype)
    start_match = torch.nonzero(torch.isclose(levels, start_q, rtol=0.0, atol=1e-06), as_tuple=False).flatten()
    end_match = torch.nonzero(torch.isclose(levels, end_q, rtol=0.0, atol=1e-06), as_tuple=False).flatten()
    if start_match.numel() == 0:
        raise ValueError(f'start_quantile={start_quantile}不在quantile_levels中')
    if end_match.numel() == 0:
        raise ValueError(f'end_quantile={end_quantile}不在quantile_levels中')
    start_idx = int(start_match[0].item())
    end_idx = int(end_match[0].item())
    if start_idx >= end_idx:
        raise ValueError('start_quantile对应索引必须小于end_quantile对应索引')
    active_levels = levels[start_idx:end_idx + 1]
    active_thresholds = thresholds[start_idx:end_idx + 1]
    active_start_quantile = active_levels[0]
    active_end_quantile = active_levels[-1]
    nlat = target.shape[-2]
    nlon = target.shape[-1]
    if lat_weights.ndim == 1:
        if lat_weights.shape[0] != nlat:
            raise ValueError(f'一维lat_weights长度应为{nlat}，实际为{lat_weights.shape[0]}')
        lat_weights = lat_weights.view(1, 1, nlat, 1)
    elif lat_weights.ndim == 2:
        if lat_weights.shape != (nlat, nlon):
            raise ValueError(f'二维lat_weights应为{(nlat, nlon)}，实际为{lat_weights.shape}')
        lat_weights = lat_weights.view(1, 1, nlat, nlon)
    elif lat_weights.ndim == 4:
        if lat_weights.shape[-2] != nlat:
            raise ValueError(f'四维lat_weights纬度维应为{nlat}，实际为{lat_weights.shape[-2]}')
        if lat_weights.shape[-1] not in (1, nlon):
            raise ValueError(f'四维lat_weights经度维必须为1或{nlon}，实际为{lat_weights.shape[-1]}')
    else:
        raise ValueError(f'lat_weights仅支持一维、二维或四维广播形式，当前维度为{lat_weights.shape}')
    lat_weights = lat_weights.to(device=device, dtype=dtype)
    ocean_bool = ~mask.bool()
    ocean = ocean_bool.to(dtype=dtype)
    if not bool(ocean_bool.any().item()):
        raise ValueError('当前batch中没有有效海洋网格')
    matched_quantile = torch.full_like(target, fill_value=-1.0, device=device, dtype=dtype)
    if smooth_quantile:
        for local_idx in range(active_levels.numel() - 1):
            q_low = active_levels[local_idx]
            q_high = active_levels[local_idx + 1]
            thr_low = active_thresholds[local_idx]
            thr_high = active_thresholds[local_idx + 1]
            in_interval = (target >= thr_low) & (target < thr_high)
            threshold_span = torch.clamp(thr_high - thr_low, min=eps)
            fraction = torch.clamp((target - thr_low) / threshold_span, min=0.0, max=1.0)
            interpolated_q = q_low + fraction * (q_high - q_low)
            matched_quantile = torch.where(in_interval, interpolated_q, matched_quantile)
        highest_thr = active_thresholds[-1]
        matched_quantile = torch.where(target >= highest_thr, active_end_quantile, matched_quantile)
    else:
        for local_idx in range(active_levels.numel()):
            level = active_levels[local_idx]
            threshold = active_thresholds[local_idx]
            matched_quantile = torch.where(target >= threshold, level, matched_quantile)
    tail_mask = matched_quantile >= active_start_quantile
    safe_quantile = torch.clamp(matched_quantile, min=float(start_quantile), max=float(end_quantile))
    if weight_mode == 'paper_scheepens_2023':
        if paper_auto_max_weight:
            paper_scale = 100.0 - float(start_quantile)
            effective_start_weight = 1.0
            effective_max_weight = paper_scale / (100.0 - float(end_quantile))
            if max_weight is not None:
                tolerance = 1e-06 * max(1.0, abs(float(effective_max_weight)))
                if abs(float(max_weight) - float(effective_max_weight)) > tolerance:
                    raise ValueError(f'paper自动模式参数不自洽：start={start_quantile}, end={end_quantile}时max_weight应为{effective_max_weight:.6f}，当前为{float(max_weight):.6f}')
        else:
            if max_weight is None or float(max_weight) <= 0.0:
                raise ValueError('paper_auto_max_weight=False时max_weight必须大于0')
            paper_scale = float(max_weight)
            effective_start_weight = paper_scale / (100.0 - float(start_quantile))
            effective_max_weight = paper_scale / (100.0 - float(end_quantile))
        paper_weight = torch.as_tensor(paper_scale, device=device, dtype=dtype) / (100.0 - safe_quantile)
        inv_weight = torch.where(tail_mask, paper_weight, torch.ones_like(paper_weight))
    else:
        max_weight_value = torch.as_tensor(max_weight, device=device, dtype=dtype)
        inverse_tail = 1.0 / (100.0 - safe_quantile)
        inverse_tail_start = 1.0 / (100.0 - active_start_quantile)
        inverse_tail_end = 1.0 / (100.0 - active_end_quantile)
        normalized_position = torch.clamp((inverse_tail - inverse_tail_start) / (inverse_tail_end - inverse_tail_start + eps), min=0.0, max=1.0).pow(curve_power)
        inv_weight = torch.where(tail_mask, 1.0 + (max_weight_value - 1.0) * normalized_position, torch.ones_like(normalized_position))
        inv_weight = torch.clamp(inv_weight, min=1.0, max=float(max_weight))
        effective_start_weight = 1.0
        effective_max_weight = float(max_weight)
    abs_err = torch.abs(pred - target)
    weighted_err = abs_err * lat_weights * inv_weight * ocean
    denom = (lat_weights * inv_weight * ocean).sum() + eps if normalize_by_iw_weight else (lat_weights * ocean).sum() + eps
    loss = weighted_err.sum() / denom
    if return_weight_stats:
        ocean_count = ocean.sum() + eps
        area_denom = (lat_weights * ocean).sum() + eps
        observed_max_weight = inv_weight.masked_fill(~ocean_bool, float('-inf')).max().detach()
        tail_fraction = ((matched_quantile >= active_start_quantile) & ocean_bool).sum().detach().to(dtype) / ocean_count
        end_fraction = ((matched_quantile >= active_end_quantile) & ocean_bool).sum().detach().to(dtype) / ocean_count
        stats = {'iw_weight_mean': (inv_weight * ocean).sum().detach() / ocean_count, 'iw_weight_area_mean': (inv_weight * lat_weights * ocean).sum().detach() / area_denom, 'iw_weight_max': observed_max_weight, 'iw_configured_start_weight': torch.as_tensor(effective_start_weight, device=device, dtype=dtype).detach(), 'iw_configured_max_weight': torch.as_tensor(effective_max_weight, device=device, dtype=dtype).detach(), 'iw_tail_fraction': tail_fraction, 'iw_end_fraction': end_fraction, 'iw_weight_p99_fraction': end_fraction}
        if return_aux:
            aux = {
                'matched_quantile': matched_quantile.detach(),
                'inv_weight': inv_weight.detach(),
            }
            return (loss, stats, aux)
        return (loss, stats)
    return loss


def output_underforecast_gated_inverse_weight_mae_ws_mask_global_v2(
    pred,
    target,
    mask,
    lat_weights,
    percentile_thresholds,
    quantile_levels=None,
    max_weight=5.0,
    normalize_by_output_weight=True,
    eps=1e-12,
    return_weight_stats=False,
    weight_mode='anchored_inverse',
    start_quantile=70.0,
    end_quantile=99.0,
    curve_power=1.0,
    smooth_quantile=False,
    paper_auto_max_weight=True,
    underforecast_start=0.0,
    underforecast_full=0.0,
):
    """在原 IWW 额外权重上加入当前订正模型剩余低估门控。"""
    if pred.shape != target.shape:
        raise ValueError(f'pred/target维度必须一致，当前为{pred.shape}/{target.shape}')
    if mask.shape != target.shape:
        raise ValueError(f'海陆掩码与风速维度不匹配: {mask.shape} vs {target.shape}')
    if max_weight is None:
        raise ValueError('Output-underforecast gated IWW要求明确设置max_weight')
    if float(underforecast_start) < 0.0:
        raise ValueError(f'underforecast_start必须>=0，当前为{underforecast_start}')
    if float(underforecast_full) < float(underforecast_start):
        raise ValueError(
            f'必须满足underforecast_full>=underforecast_start，当前为{underforecast_full}<={underforecast_start}'
        )

    _, iw_stats, iw_aux = inverse_weight_mae_ws_mask_global_v2(
        pred=pred,
        target=target,
        mask=mask,
        lat_weights=lat_weights,
        percentile_thresholds=percentile_thresholds,
        quantile_levels=quantile_levels,
        max_weight=max_weight,
        normalize_by_iw_weight=True,
        eps=eps,
        return_weight_stats=True,
        weight_mode=weight_mode,
        start_quantile=start_quantile,
        end_quantile=end_quantile,
        curve_power=curve_power,
        smooth_quantile=smooth_quantile,
        paper_auto_max_weight=paper_auto_max_weight,
        return_aux=True,
    )

    device = target.device
    dtype = target.dtype
    nlat = target.shape[-2]
    nlon = target.shape[-1]
    if lat_weights.ndim == 1:
        lat_weights = lat_weights.view(1, 1, nlat, 1)
    elif lat_weights.ndim == 2:
        lat_weights = lat_weights.view(1, 1, nlat, nlon)
    elif lat_weights.ndim != 4:
        raise ValueError(f'lat_weights仅支持一维、二维或四维广播形式，当前维度为{lat_weights.shape}')
    lat_weights = lat_weights.to(device=device, dtype=dtype)

    ocean_bool = ~mask.bool()
    ocean = ocean_bool.to(dtype=dtype)
    if not bool(ocean_bool.any().item()):
        raise ValueError('当前batch中没有有效海洋网格')

    inv_weight = iw_aux['inv_weight'].to(device=device, dtype=dtype)
    matched_quantile = iw_aux['matched_quantile'].to(device=device, dtype=dtype)

    # 当前模型输出只用于定义动态门控，不允许权重函数反向传播到模型。
    pred_for_gate = pred.detach()
    underforecast = torch.clamp(target.detach() - pred_for_gate, min=0.0)
    if float(underforecast_full) == float(underforecast_start):
        gate = (underforecast > float(underforecast_start)).to(dtype=dtype)
    else:
        gate = torch.clamp(
            (underforecast - float(underforecast_start))
            / (float(underforecast_full) - float(underforecast_start) + eps),
            min=0.0, max=1.0)

    # 只门控 IWW 的额外部分，基础权重1始终保留。
    output_weight = 1.0 + (inv_weight - 1.0) * gate
    output_weight = torch.clamp(output_weight, min=1.0, max=float(max_weight))

    abs_err = torch.abs(pred - target)
    weighted_err = abs_err * lat_weights * output_weight * ocean
    if normalize_by_output_weight:
        denom = (lat_weights * output_weight * ocean).sum() + eps
    else:
        denom = (lat_weights * ocean).sum() + eps
    loss = weighted_err.sum() / denom

    if not return_weight_stats:
        return loss

    ocean_count = ocean.sum() + eps
    area_denom = (lat_weights * ocean).sum() + eps
    tail_bool = (matched_quantile >= float(start_quantile)) & ocean_bool
    under_pos = (underforecast > float(underforecast_start)) & ocean_bool
    under_ge1 = (underforecast >= 1.0) & ocean_bool
    under_full = ((underforecast > float(underforecast_start)) if float(underforecast_full) == float(underforecast_start) else (underforecast >= float(underforecast_full))) & ocean_bool
    stats = dict(iw_stats)
    stats.update({
        'outgate_weight_mean': (output_weight * ocean).sum().detach() / ocean_count,
        'outgate_weight_area_mean': (output_weight * lat_weights * ocean).sum().detach() / area_denom,
        'outgate_weight_max': output_weight.masked_fill(~ocean_bool, float('-inf')).max().detach(),
        'outgate_gate_mean': (gate * ocean).sum().detach() / ocean_count,
        'outgate_gate_area_mean': (gate * lat_weights * ocean).sum().detach() / area_denom,
        'outgate_under_pos_fraction': under_pos.sum().detach().to(dtype) / ocean_count,
        'outgate_under_ge1_fraction': under_ge1.sum().detach().to(dtype) / ocean_count,
        'outgate_under_full_fraction': under_full.sum().detach().to(dtype) / ocean_count,
        'outgate_tail_under_pos_fraction': (tail_bool & under_pos).sum().detach().to(dtype) / ocean_count,
        'outgate_tail_under_ge1_fraction': (tail_bool & under_ge1).sum().detach().to(dtype) / ocean_count,
        'outgate_tail_under_full_fraction': (tail_bool & under_full).sum().detach().to(dtype) / ocean_count,
    })
    return loss, stats


def safe_wind_speed(u, v):
    """Exact sqrt(u*u+v*v) away from zero, with zero subgradient at zero.

    Computing sqrt(0) and then multiplying by a land mask can still produce
    NaN gradients (0*inf). The inactive sqrt branch below instead receives 1.
    No epsilon is added to positive speeds; NaN/Inf values are not hidden.
    """
    speed_squared = u.square() + v.square()
    at_zero = speed_squared == 0
    safe_squared = torch.where(at_zero, torch.ones_like(speed_squared), speed_squared)
    return torch.where(at_zero, torch.zeros_like(speed_squared), torch.sqrt(safe_squared))


class GlobalWindSpeedLoss(nn.Module):
    """Fixed IWW_F0 ablation; preserve audited IWW and normalization."""
    def __init__(self, percentile_values, quantile_levels=None,
                 max_weight=5.0, start_quantile=70.0, end_quantile=99.0,
                 underforecast_start=0.0, underforecast_full=0.0,
                 normalize_by_weight=True, curve_power=1.0,
                 smooth_quantile=False, eps=1e-12):
        super().__init__()
        self.max_weight = float(max_weight)
        self.start_quantile = float(start_quantile)
        self.end_quantile = float(end_quantile)
        self.underforecast_start = float(underforecast_start)
        self.underforecast_full = float(underforecast_full)
        self.normalize_by_weight = bool(normalize_by_weight)
        self.curve_power = float(curve_power)
        self.smooth_quantile = bool(smooth_quantile)
        self.eps = float(eps)
        values = torch.as_tensor(percentile_values).detach().clone()
        if not values.is_floating_point():
            values = values.float()
        levels = (torch.arange(1, 1 + values.numel(), dtype=values.dtype,
                               device=values.device) if quantile_levels is None
                  else torch.as_tensor(quantile_levels, dtype=values.dtype,
                                       device=values.device).detach().clone())
        if values.ndim != 1 or levels.ndim != 1 or values.numel() < 2:
            raise ValueError('Global percentile values/levels must be nonempty 1D arrays')
        if values.numel() != levels.numel():
            raise ValueError('Percentile values and levels must have the same length')
        if not bool(torch.isfinite(values).all()) or not bool(torch.isfinite(levels).all()):
            raise ValueError('Percentile values and levels must be finite')
        if not bool((values[1:] >= values[:-1]).all()):
            raise ValueError('Percentile values must be nondecreasing')
        if not bool((levels[1:] > levels[:-1]).all()):
            raise ValueError('Quantile levels must be strictly increasing')
        if not (0.0 < self.start_quantile < self.end_quantile < 100.0):
            raise ValueError('Require 0 < start_quantile < end_quantile < 100')
        for q in (self.start_quantile, self.end_quantile):
            if not bool(torch.isclose(levels, levels.new_tensor(q), rtol=0., atol=1e-6).any()):
                raise ValueError(f'Required quantile {q} is missing')
        if self.max_weight < 1.0 or self.curve_power <= 0.0:
            raise ValueError('Require max_weight >= 1 and curve_power > 0')
        if not (0.0 <= self.underforecast_start <= self.underforecast_full):
            raise ValueError('Require 0 <= underforecast_start <= underforecast_full')
        self.register_buffer('percentile_values', values)
        self.register_buffer('quantile_levels', levels)

    def forward(self, pred, target, mask, lat_weights, return_weight_stats=False):
        return output_underforecast_gated_inverse_weight_mae_ws_mask_global_v2(
            pred=pred, target=target, mask=mask, lat_weights=lat_weights,
            percentile_thresholds=self.percentile_values,
            quantile_levels=self.quantile_levels, max_weight=self.max_weight,
            eps=self.eps, return_weight_stats=return_weight_stats,
            weight_mode='anchored_inverse', start_quantile=self.start_quantile,
            end_quantile=self.end_quantile, curve_power=self.curve_power,
            smooth_quantile=self.smooth_quantile, paper_auto_max_weight=True,
            normalize_by_output_weight=self.normalize_by_weight,
            underforecast_start=self.underforecast_start,
            underforecast_full=self.underforecast_full)
