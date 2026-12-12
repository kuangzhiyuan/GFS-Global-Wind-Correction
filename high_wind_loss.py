# -*- coding: utf-8 -*-
"""Square-root step IWW with an output-underforecast F0 gate and lead-specific starts. Preserve one joint B,T,H,W normalization.

Only wind-speed weights change. All u/v/p and PDE losses remain in physics_loss.
The legacy losses_global_iww.py is retained unchanged for regression checks.
"""
import torch
from wind_weighting import GlobalWindSpeedLoss as OriginalIWW


class GlobalWindSpeedLoss(OriginalIWW):
    def __init__(self, *args, start_quantiles_by_lead, **kwargs):
        starts = tuple(float(q) for q in start_quantiles_by_lead)
        if len(starts) != 6:
            raise ValueError('Require starts in order 0,24,48,72,96,120 h')
        # 原父类初始化所需的兼容值直接取列表首项；逐时效加权只使用下方列表。
        super().__init__(*args, start_quantile=starts[0], **kwargs)
        self.start_quantiles_by_lead = starts
        for q in self.start_quantiles_by_lead:
            if not 0 < q < self.end_quantile:
                raise ValueError('Every start must lie below the end quantile')
            if not bool(torch.isclose(self.quantile_levels,
                                      self.quantile_levels.new_tensor(q),
                                      rtol=0., atol=1e-6).any()):
                raise ValueError('Missing start percentile: '+str(q))

    def build_weight_field(self, target):
        if target.ndim != 4 or target.shape[1] != 6:
            raise ValueError('Expected physical wind speed [B,6,H,W] in m/s')
        levels = self.quantile_levels.to(device=target.device, dtype=target.dtype)
        thresholds = self.percentile_values.to(device=target.device, dtype=target.dtype)
        weights, matched, tail_masks = [], [], []
        for lead, start in enumerate(self.start_quantiles_by_lead):
            truth = target[:, lead:lead+1]
            use = (levels >= start) & (levels <= self.end_quantile)
            active_levels, active_thresholds = levels[use], thresholds[use]
            qfield = torch.full_like(truth, -1.)
            if self.smooth_quantile:
                # Same within-bin interpolation as the original IWW module.
                for j in range(active_levels.numel()-1):
                    low, high = active_thresholds[j], active_thresholds[j+1]
                    inside = (truth >= low) & (truth < high)
                    fraction = torch.clamp((truth-low)/torch.clamp(high-low,min=self.eps),0.,1.)
                    q = active_levels[j]+fraction*(active_levels[j+1]-active_levels[j])
                    qfield = torch.where(inside,q,qfield)
                qfield = torch.where(truth >= active_thresholds[-1],active_levels[-1],qfield)
            else:
                for q, threshold in zip(active_levels,active_thresholds):
                    qfield = torch.where(truth >= threshold,q,qfield)
            tail = qfield >= start
            safe_q = torch.clamp(qfield,min=start,max=self.end_quantile)
            inverse_tail = 1./(100.-safe_q)
            inverse_start = 1./(100.-active_levels[0])
            inverse_end = 1./(100.-active_levels[-1])
            position = torch.clamp((inverse_tail-inverse_start)/
                (inverse_end-inverse_start+self.eps),0.,1.).pow(self.curve_power)
            weight = torch.where(tail,1.+(self.max_weight-1.)*position,torch.ones_like(position))
            weights.append(torch.clamp(weight,min=1.,max=self.max_weight))
            matched.append(qfield)
            tail_masks.append(tail)
        return torch.cat(weights,dim=1),torch.cat(matched,dim=1),torch.cat(tail_masks,dim=1)

    def forward(self,pred,target,mask,lat_weights,return_weight_stats=False):
        if pred.shape != target.shape or mask.shape != target.shape:
            raise ValueError('Prediction, truth and land mask must have identical shapes')
        inverse_weight,matched,tail = self.build_weight_field(target.detach())
        # F0只调节额外权重。门控按当前物理风速误差判断，不参与反向传播。
        shortfall = (target.detach() - pred.detach()).clamp(min=0.0)
        if self.underforecast_full == self.underforecast_start:
            gate = (shortfall > self.underforecast_start).to(shortfall.dtype)
        else:
            gate = ((shortfall - self.underforecast_start) /
                    (self.underforecast_full - self.underforecast_start + self.eps)).clamp(0.0, 1.0)
        weight = (1.0 + (inverse_weight - 1.0) * gate).clamp(1.0, self.max_weight)
        ocean_bool = ~mask.bool()
        if not bool(ocean_bool.any().item()):
            raise ValueError('No valid ocean points')
        ocean = ocean_bool.to(dtype=target.dtype)
        lat = lat_weights.to(device=target.device,dtype=target.dtype)
        if lat.ndim == 1:
            lat = lat.view(1,1,target.shape[-2],1)
        elif lat.ndim == 2:
            lat = lat.view(1,1,*target.shape[-2:])
        elif lat.ndim != 4:
            raise ValueError('Latitude weights must be 1D,2D or 4D')
        weighted_error = torch.abs(pred-target)*lat*weight*ocean
        # Exactly one denominator over all six leads (same as legacy IWW).
        denom = (lat*weight*ocean).sum()+self.eps if self.normalize_by_weight else (lat*ocean).sum()+self.eps
        loss = weighted_error.sum()/denom
        if not return_weight_stats:
            return loss
        ocean_count = ocean.sum()+self.eps
        area_denom = (lat*ocean).sum()+self.eps
        stats = {
            'iw_weight_mean': (inverse_weight*ocean).sum().detach()/ocean_count,
            'iw_weight_area_mean': (inverse_weight*lat*ocean).sum().detach()/area_denom,
            'outgate_weight_area_mean': (weight*lat*ocean).sum().detach()/area_denom,
            'outgate_weight_max': weight.masked_fill(~ocean_bool,float('-inf')).max().detach(),
            'iw_weight_max': inverse_weight.masked_fill(~ocean_bool,float('-inf')).max().detach(),
            'iw_configured_start_weight': target.new_tensor(1.),
            'iw_configured_max_weight': target.new_tensor(self.max_weight),
            'iw_tail_fraction': (tail & ocean_bool).sum().detach().to(target.dtype)/ocean_count,
            'iw_end_fraction': ((matched>=self.end_quantile)&ocean_bool).sum().detach().to(target.dtype)/ocean_count,
            'iw_weight_p99_fraction': ((matched>=self.end_quantile)&ocean_bool).sum().detach().to(target.dtype)/ocean_count,
        }
        return loss,stats
