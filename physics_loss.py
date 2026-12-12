# physics_loss, 包含优化后的全球海洋水平运动方程损失函数

import torch
import torch.nn as nn
import torch.nn.functional as F
from math import exp
import numpy as np

## 1.MSE
def mse(input, target):
  input = input.ravel()
  target = target.ravel()
  loss = torch.mean((input - target)**2)
  return loss

## 1.2 MAE
def mae(input, target):
  input = input.ravel()
  target = target.ravel()
  loss = torch.mean(abs(input - target))
  return loss

def mae_mask(pred, target, mask):
    """带海陆mask的MAE损失（仅计算海洋区域）
       pred:   [batch_size, nleads, nlat, nlon]
       target: [batch_size, nleads, nlat, nlon]
       mask: [batch_size, nleads, nlat, nlon]

    """
    # mask_expand = mask.unsqueeze(1).expand_as(pred)  # 扩展维度匹配pred
    pred_ocean = pred[~mask]
    target_ocean = target[~mask]
    if len(pred_ocean) == 0:
        return torch.tensor(0.0, device=pred.device, dtype=torch.float32)
    return torch.mean(torch.abs(pred_ocean - target_ocean))

def lat_weight_mae_mask(pred, target, mask, lat_weights):
    """
    带海陆mask + 纬度加权 的 MAE 损失（仅计算海洋区域）

    pred:        [batch_size, nleads, nlat, nlon]
    target:      [batch_size, nleads, nlat, nlon]
    mask:        [batch_size, nleads, nlat, nlon]  (True=陆地)
    lat_weights: [nlat] 或 [1,1,nlat,1]

    返回：
        标量 tensor
    """
    # 保证 lat_weights 维度可广播 
    if lat_weights.ndim == 1:
        lat_weights = lat_weights.view(1, 1, -1, 1)  # [1,1,nlat,1]
    # 海洋区域 
    ocean = ~mask
    if ocean.sum() == 0:
        return torch.tensor(0.0, device=pred.device, dtype=torch.float32)

    # 绝对误差
    abs_err = torch.abs(pred - target)

    # 纬度加权 + mask 
    weighted_err = abs_err * lat_weights * ocean
    weight_sum = lat_weights * ocean

    #  加权平均
    return weighted_err.sum() / (weight_sum.sum() + 1e-12)
    

  
## 1.3 L1_Charbonnier_loss
def charloss(input, target):
  eps = 1e-3
  input = input.ravel()
  target = target.ravel()
  diff = torch.add(input, -target)
  error = torch.sqrt(diff * diff + eps ** 2)
  loss = torch.mean(error)
  
  return loss


# 2.WME
def wmse(input, target, weight):
   input = input.ravel()
   target = target.ravel()
   weight = weight.ravel()
   ret = torch.mean(weight * (input - target)**2)
   return ret

  
## 3. SSIM ：实际用这个，也叫MSSIM(Mean SSIM)
# 3.1)计算一维的高斯分布向量
def gaussian(window_size, sigma):
  gauss = torch.Tensor([exp(-(x - window_size//2)**2/float(2*sigma**2)) for x in range(window_size)])
  return gauss/gauss.sum()

# 3.2)创建高斯核，通过两个一维高斯分布向量进行矩阵乘法得到
def create_window(window_size, channel=1):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
    return window   

# 3.3)计算SSIM
# 直接使用SSIM的公式，但是在计算均值时，不是直接求像素平均值，而是采用归一化的高斯核卷积来代替。
# 在计算方差和协方差时用到了公式Var(X)=E[X^2]-E[X]^2, cov(X,Y)=E[XY]-E[X]E[Y].
# 正如前面提到的，上面求期望的操作采用高斯核卷积代替。
def mssim(img1, img2, window_size=11, window=None, size_average=True, full=False, val_range=None):
    # import ipdb
    # ipdb.set_trace()
    # Value range can be different from 255. Other common ranges are 1 (sigmoid) and 2 (tanh).
    if val_range is None:
        if torch.max(img1) > 128:
            max_val = 255
        else:
            max_val = 1

        if torch.min(img1) < -0.5:
            min_val = -1
        else:
            min_val = 0
        L = max_val - min_val
    else:
        L = val_range

    padd = 0
    (_, channel, height, width) = img1.size()
    if window is None:
        real_size = min(window_size, height, width)
        window = create_window(real_size, channel=channel).to(img1.device)
        
    mu1 = F.conv2d(img1, window, padding=padd, groups=channel) # 高斯滤波 求均值
    mu2 = F.conv2d(img2, window, padding=padd, groups=channel) # 求均值
    mu1_sq = mu1.pow(2) # 平方
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=padd, groups=channel) - mu1_sq # var(x) = Var(X)=E[X^2]-E[X]^2
    sigma2_sq = F.conv2d(img2 * img2, window, padding=padd, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=padd, groups=channel) - mu1_mu2 # 协方差

    C1 = (0.01 * L) ** 2
    C2 = (0.03 * L) ** 2

    v1 = 2.0 * sigma12 + C2
    v2 = sigma1_sq + sigma2_sq + C2
    cs = torch.mean(v1 / v2)  # contrast sensitivity

    ssim_map = ((2 * mu1_mu2 + C1) * v1) / ((mu1_sq + mu2_sq + C1) * v2)

    if size_average:
        ret = ssim_map.mean()
    else:
        ret = ssim_map.mean(1).mean(1).mean(1)
    if full:
        return ret, cs
    return ret    
    
#%% PDE LOSS
def motion_equation_u_fixdx(dx, dy, dt, u, v, p, rio, f):
    """
    differentiate: forward in time, central in space
    dx: grid distance in x direction, 1d
    dy: grid distance in y direction, 1d
    dt: time step in x direction, 1d
    u: velocity in x direction, 4d[batch, nlead, nlat, nlon]
    v: velocity in y direction, 4d[batch, nlead, nlat, nlon]
    p: mean sea level pressure, 4d[batch, nlead, nlat, nlon]
    rio: rio in surface air, 4d[batch, nlead, nlat, nlon]
    f: Coriolis coefficient in the space,  4d[batch, nlead, nlat, nlon]
    """
    batch, nlead, nlat, nlon = u.shape
    u_x = torch.zeros((nlead - 1, nlat, nlon))
    u_y = torch.zeros((nlead - 1, nlat, nlon))
    p_x = torch.zeros((nlead - 1, nlat, nlon))
    left_term = torch.zeros((batch, nlead - 1, nlat, nlon))
    right_term = torch.zeros((batch, nlead - 1, nlat, nlon))
    for b in range(batch):
        u_t = (u[b, 1::, :, :] - u[b, 0:-1, :, :]) / dt
        u_x[:, :, 1:-1] = (u[b, 0:-1, :, 2::] - u[b, 0:-1, :, 0:-2]) / (2 * dx)
        u_x[:, :, 0] = (u[b, 0:-1, :, 1] - u[b, 0:-1, :, 0]) / dx
        u_x[:, :, -1] = (u[b, 0:-1, :, -1] - u[b, 0:-1, :, -2]) / dx
        u_y[:, 1:-1, :] = (u[b, 0:-1, 2::, :] - u[b, 0:-1, 0:-2, :]) / (2 * dy)
        u_y[:, 0, :] = (u[b, 0:-1, 1, :] - u[b, 0:-1, 0, :]) / dy
        u_y[:, -1, :] = (u[b, 0:-1, -1, :] - u[b, 0:-1, -2, :]) / dy
        p_x[:, :, 1:-1] = (p[b, 0:-1, :, 2::] - p[b, 0:-1, :, 0:-2]) / (2 * dx)
        p_x[:, :, 0] = (p[b, 0:-1, :, 1] - p[b, 0:-1, :, 0]) / dx
        p_x[:, :, -1] = (p[b, 0:-1, :, -1] - p[b, 0:-1, :, -2]) / dx
        left_term[b] = u_t.clone() + u[b, 0:-1].clone() * u_x.clone() + v[b, 0:-1].clone() * u_y.clone() + p_x.clone() / rio.clone() - f[b, 0:-1].clone() * v[b, 0:-1].clone()  # rio[b, 0:-1].clone()
        right_term[b] = torch.zeros_like(left_term[b]).clone() 
    left_term_clone = left_term.clone()
    right_term_clone = right_term.clone()

    return mae(left_term_clone, right_term_clone)


def motion_equation_v_fixdx(dx, dy, dt, u, v, p, rio, f):
    """
    differentiate: forward in time, central in space
    dx: grid distance in x direction, 1d
    dy: grid distance in y direction, 1d
    dt: time step in x direction, 1d
    u: velocity in x direction, 4d[batch, nlead, nlat, nlon]
    v: velocity in y direction, 4d[batch, nlead, nlat, nlon]
    p: mean sea level pressure, 4d[batch, nlead, nlat, nlon]
    rio: rio in surface air, 4d[batch, nlead, nlat, nlon]
    f: Coriolis coefficient in the space,  4d[batch, nlead, nlat, nlon]
    """
    batch, nlead, nlat, nlon = u.shape
    v_x = torch.zeros((nlead - 1, nlat, nlon))
    v_y = torch.zeros((nlead - 1, nlat, nlon))
    p_y = torch.zeros((nlead - 1, nlat, nlon))
    left_term = torch.zeros((batch, nlead - 1, nlat, nlon))
    right_term = torch.zeros((batch, nlead - 1, nlat, nlon))
    for b in range(batch):
        v_t = (v[b, 1::, :, :] - v[b, 0:-1, :, :]) / dt
        v_x[:, :, 1:-1] = (v[b, 0:-1, :, 2::] - v[b, 0:-1, :, 0:-2]) / (2 * dx)
        v_x[:, :, 0] = (v[b, 0:-1, :, 1] - v[b, 0:-1, :, 0]) / dx
        v_x[:, :, -1] = (v[b, 0:-1, :, -1] - v[b, 0:-1, :, -2]) / dx
        v_y[:, 1:-1, :] = (v[b, 0:-1, 2::, :] - v[b, 0:-1, 0:-2, :]) / (2 * dy)
        v_y[:, 0, :] = (v[b, 0:-1, 1, :] - v[b, 0:-1, 0, :]) / dy
        v_y[:, -1, :] = (v[b, 0:-1, -1, :] - v[b, 0:-1, -2, :]) / dy
        p_y[:, 1:-1, :] = (p[b, 0:-1, 2::, :] - p[b, 0:-1, 0:-2, :]) / (2 * dy)
        p_y[:, 0, :] = (p[b, 0:-1, 1, :] - p[b, 0:-1, 0, :]) / dy
        p_y[:, -1, :] = (p[b, 0:-1, -1, :] - p[b, 0:-1, -2, :]) / dy

        left_term[b] = v_t.clone() + u[b, 0:-1].clone() * v_x.clone() + v[b, 0:-1].clone() * v_y.clone() + p_y.clone() / rio.clone() + f[b, 0:-1].clone() * u[b, 0:-1].clone() #  rio[b, 0:-1].clone()
        right_term[b] = torch.zeros_like(left_term[b]).clone() 

    left_term_clone = left_term.clone()
    right_term_clone = right_term.clone()

    return mae(left_term_clone, right_term_clone)



def motion_equation_u1(dx, dy, dt, u, v, p, rio, f):
    """
    differentiate: forward in time, central in space
    dx: grid distance in x direction, 1d
    dy: grid distance in y direction, a constant
    dt: time step in x direction, a constant
    u: velocity in x direction, 4d[batch, nlead, nlat, nlon]
    v: velocity in y direction, 4d[batch, nlead, nlat, nlon]
    p: mean sea level pressure, 4d[batch, nlead, nlat, nlon]
    rio: rio in surface air, 4d[batch, nlead, nlat, nlon]
    f: Coriolis coefficient in the space,  4d[batch, nlead, nlat, nlon]
    mask_weight: mask_weight,  4d[batch, nlead - 1, nlat, nlon]
    """
    import torch
    batch, nlead, nlat, nlon = u.shape
    u_x = torch.zeros((batch, nlead - 1, nlat, nlon))
    u_y = torch.zeros((batch, nlead - 1, nlat, nlon))
    p_x = torch.zeros((batch, nlead - 1, nlat, nlon))
    # diff_term = np.zeros((nlead - 1, nlat, nlon))
    # const_term = np.zeros((nlead - 1, nlat, nlon))

    u_t = (u[:, 1::, :, :] - u[:, 0:-1, :, :]) / dt
    #u_t = u_t.to(device)
    for i in range(nlat):
        u_x[:, :, i, 1:-1] = (u[:, 0:-1, i, 2::] - u[:, 0:-1, i, 0:-2]) / (2 * dx[i])
        u_x[:, :, i, 0] = (u[:, 0:-1, i, 1] - u[:, 0:-1, i, 0]) / dx[i]
        u_x[:, :, i, -1] = (u[:, 0:-1, i, -1] - u[:, 0:-1, i, -2]) / dx[i]
    u_y[:, :, 1:-1, :] = (u[:, 0:-1, 2::, :] - u[:, 0:-1, 0:-2, :]) / (2 * dy)
    u_y[:, :, 0, :] = (u[:, 0:-1, 1, :] - u[:, 0:-1, 0, :]) / dy
    u_y[:, :, -1, :] = (u[:, 0:-1, -1, :] - u[:, 0:-1, -2, :]) / dy
    for i in range(nlat):
        p_x[:, :, i, 1:-1] = (p[:, 0:-1, i, 2::] - p[:, 0:-1, i, 0:-2]) / (2 * dx[i])
        p_x[:, :, i, 0] = (p[:, 0:-1, i, 1] - p[:, 0:-1, i, 0]) / dx[i]
        p_x[:, :, i, -1] = (p[:, 0:-1, i, -1] - p[:, 0:-1, i, -2]) / dx[i]
    # term
    #u_x = u_x.to(device)
    #u_y = u_y.to(device)
    #p_x = p_x.to(device)
    
    equation_left_final = u_t + u[:, 0:-1] * u_x + v[:, 0:-1] * u_y
    equation_right_final = - p_x / rio + f[:, 0:-1] * v[:, 0:-1]  # rio[0:-1]
    # equation_left = u_t.clone() + u[:, 0:-1].clone() * u_x.clone() + v[:, 0:-1].clone() * u_y.clone()
    # equation_right = - p_x.clone() / rio.clone() + f[:, 0:-1].clone() * v[:, 0:-1].clone()  # rio[0:-1]
    # equation_left_final = equation_left.clone()
    # equation_right_final = equation_right.clone()
    # mask_weight_clone = mask_weight.clone()

    # mask
    # landmask_3d = torch.repeat_interleave(landmask[None, :, :], equation_left.shape[1], dim=0)
    # landmask_4d = torch.repeat_interleave(landmask_3d[None, :, :, :], equation_left.shape[0], dim=0)
    # equation_left_final = equation_left_clone.to(device)
    # equation_right_final = equation_right_clone.to(device)
    # mask_weight_clone = mask_weight_clone.to(device)
    # equation_left_final = torch.mul(equation_left_clone, mask_weight_clone)
    # equation_right_final = torch.mul(equation_right_clone, mask_weight_clone)

    return mae(equation_left_final, equation_right_final)   


def motion_equation_v1(dx, dy, dt, u, v, p, rio, f):
    """
    differentiate: forward in time, central in space
    dx: grid distance in x direction, 1d
    dy: grid distance in y direction, a constant
    dt: time step in x direction, a constant
    u: velocity in x direction, 4d[batch, nlead, nlat, nlon]
    v: velocity in y direction, 4d[batch, nlead, nlat, nlon]
    p: mean sea level pressure, 4d[batch, nlead, nlat, nlon]
    rio: rio in surface air, 4d[batch, nlead, nlat, nlon]
    f: Coriolis coefficient in the space,  4d[batch, nlead, nlat, nlon]
    mask_weight: mask_weight,  4d[batch, nlead - 1, nlat, nlon]

    """
    import torch
    batch, nlead, nlat, nlon = u.shape
    v_x = torch.zeros((batch, nlead - 1, nlat, nlon))
    v_y = torch.zeros((batch, nlead - 1, nlat, nlon))
    p_y = torch.zeros((batch, nlead - 1, nlat, nlon))
    # diff_term = np.zeros((nlead - 1, nlat, nlon))
    # const_term = np.zeros((nlead - 1, nlat, nlon))
    v_t = (v[:, 1::, :, :] - v[:, 0:-1, :, :]) / dt
    # v_t = v_t.to(device)
    for i in range(nlat):
        v_x[:, :, i, 1:-1] = (v[:, 0:-1, i, 2::] - v[:, 0:-1, i, 0:-2]) / (2 * dx[i])
        v_x[:, :, i, 0] = (v[:, 0:-1, i, 1] - v[:, 0:-1, i, 0]) / dx[i]
        v_x[:, :, i, -1] = (v[:, 0:-1, i, -1] - v[:, 0:-1, i, -2]) / dx[i]
    v_y[:, :, 1:-1, :] = (v[:, 0:-1, 2::, :] - v[:, 0:-1, 0:-2, :]) / (2 * dy)
    v_y[:, :, 0, :] = (v[:, 0:-1, 1, :] - v[:, 0:-1, 0, :]) / dy
    v_y[:, :, -1, :] = (v[:, 0:-1, -1, :] - v[:, 0:-1, -2, :]) / dy
    p_y[:, :, 1:-1, :] = (p[:, 0:-1, 2::, :] - p[:, 0:-1, 0:-2, :]) / (2 * dy)
    p_y[:, :, 0, :] = (p[:, 0:-1, 1, :] - p[:, 0:-1, 0, :]) / dy
    p_y[:, :, -1, :] = (p[:, 0:-1, -1, :] - p[:, 0:-1, -2, :]) / dy
    # term
    #v_x = v_x.to(device)
    #v_y = v_y.to(device)
    #p_y = p_y.to(device)
    equation_left_final = v_t + u[:, 0:-1] * v_x + v[:, 0:-1] * v_y
    equation_right_final = - p_y / rio - f[:, 0:-1] * u[:, 0:-1] # rio[0:-1]
    
    # equation_left = v_t.clone() + u[:, 0:-1].clone() * v_x.clone() + v[:, 0:-1].clone() * v_y.clone()
    # equation_right = - p_y.clone() / rio.clone() - f[:, 0:-1].clone() * u[:, 0:-1].clone() # rio[0:-1]
    # equation_left_final = equation_left.clone()
    # equation_right_final = equation_right.clone()
    # mask_weight_clone = mask_weight.clone()
    
    # mask
    # landmask_3d = torch.repeat_interleave(landmask[None, :, :], equation_left.shape[1], dim=0)
    # landmask_4d = torch.repeat_interleave(landmask_3d[None, :, :, :], equation_left.shape[0], dim=0)
    # equation_left_final = equation_left_clone.to(device
    # equation_right_final = equation_right_clone.to(device)
    # mask_weight_clone = mask_weight_clone.to(device)
    # equation_left_final = torch.mul(equation_left_clone, mask_weight_clone)
    # equation_right_final = torch.mul(equation_right_clone, mask_weight_clone)
    
    return mae(equation_left_final, equation_right_final)   
  
  


def motion_equation_u2(dx, dy, dt, u, v, p, rio, f):
    """
    differentiate: forward in time, central in space
    dx: grid distance in x direction, 1d
    dy: grid distance in y direction, 1d
    dt: time step in x direction, 1d
    u: velocity in x direction, 4d[batch, nlead, nlat, nlon]
    v: velocity in y direction, 4d[batch, nlead, nlat, nlon]
    p: mean sea level pressure, 4d[batch, nlead, nlat, nlon]
    rio: rio in surface air, 4d[batch, nlead, nlat, nlon]
    f: Coriolis coefficient in the space,  4d[batch, nlead, nlat, nlon]
    """
    batch, nlead, nlat, nlon = u.shape
    u_x = torch.zeros((nlead - 1, nlat, nlon))
    u_y = torch.zeros((nlead - 1, nlat, nlon))
    p_x = torch.zeros((nlead - 1, nlat, nlon))
    left_term = torch.zeros((batch, nlead - 1, nlat, nlon))
    right_term = torch.zeros((batch, nlead - 1, nlat, nlon))
    for b in range(batch):
        u_t = (u[b, 1::, :, :] - u[b, 0:-1, :, :]) / dt
        for i in range(nlat):
          u_x[:, i, 1:-1] = (u[b, 0:-1, i, 2::] - u[b, 0:-1, i, 0:-2]) / (2 * dx[i])
          u_x[:, i, 0] = (u[b, 0:-1, i, 1] - u[b, 0:-1, i, 0]) / dx[i]
          u_x[:, i, -1] = (u[b, 0:-1, i, -1] - u[b, 0:-1, i, -2]) / dx[i]
        u_y[:, 1:-1, :] = (u[b, 0:-1, 2::, :] - u[b, 0:-1, 0:-2, :]) / (2 * dy)
        u_y[:, 0, :] = (u[b, 0:-1, 1, :] - u[b, 0:-1, 0, :]) / dy
        u_y[:, -1, :] = (u[b, 0:-1, -1, :] - u[b, 0:-1, -2, :]) / dy
        for i in range(nlat):
          p_x[:, i, 1:-1] = (p[b, 0:-1, i, 2::] - p[b, 0:-1, i, 0:-2]) / (2 * dx[i])
          p_x[:, i, 0] = (p[b, 0:-1, i, 1] - p[b, 0:-1, i, 0]) / dx[i]
          p_x[:, i, -1] = (p[b, 0:-1, i, -1] - p[b, 0:-1, i, -2]) / dx[i]
        left_term[b] = u_t.clone() + u[b, 0:-1].clone() * u_x.clone() + v[b, 0:-1].clone() * u_y.clone() 
        right_term[b] = - p_x.clone() / rio.clone() +  f[b, 0:-1].clone() * v[b, 0:-1].clone()
    left_term_clone = left_term.clone()
    right_term_clone = right_term.clone()

    return mae(left_term_clone, right_term_clone)


def motion_equation_v2(dx, dy, dt, u, v, p, rio, f):
    """
    differentiate: forward in time, central in space
    dx: grid distance in x direction, 1d
    dy: grid distance in y direction, 1d
    dt: time step in x direction, 1d
    u: velocity in x direction, 4d[batch, nlead, nlat, nlon]
    v: velocity in y direction, 4d[batch, nlead, nlat, nlon]
    p: mean sea level pressure, 4d[batch, nlead, nlat, nlon]
    rio: rio in surface air, 4d[batch, nlead, nlat, nlon]
    f: Coriolis coefficient in the space,  4d[batch, nlead, nlat, nlon]
    """
    batch, nlead, nlat, nlon = u.shape
    v_x = torch.zeros((nlead - 1, nlat, nlon))
    v_y = torch.zeros((nlead - 1, nlat, nlon))
    p_y = torch.zeros((nlead - 1, nlat, nlon))
    left_term = torch.zeros((batch, nlead - 1, nlat, nlon))
    right_term = torch.zeros((batch, nlead - 1, nlat, nlon))
    for b in range(batch):
        v_t = (v[b, 1::, :, :] - v[b, 0:-1, :, :]) / dt
        for i in range(nlat):
          v_x[:, i, 1:-1] = (v[b, 0:-1, i, 2::] - v[b, 0:-1, i, 0:-2]) / (2 * dx[i])
          v_x[:, i, 0] = (v[b, 0:-1, i, 1] - v[b, 0:-1, i, 0]) / dx[i]
          v_x[:, i, -1] = (v[b, 0:-1, i, -1] - v[b, 0:-1, i, -2]) / dx[i]
        v_y[:, 1:-1, :] = (v[b, 0:-1, 2::, :] - v[b, 0:-1, 0:-2, :]) / (2 * dy)
        v_y[:, 0, :] = (v[b, 0:-1, 1, :] - v[b, 0:-1, 0, :]) / dy
        v_y[:, -1, :] = (v[b, 0:-1, -1, :] - v[b, 0:-1, -2, :]) / dy
        p_y[:, 1:-1, :] = (p[b, 0:-1, 2::, :] - p[b, 0:-1, 0:-2, :]) / (2 * dy)
        p_y[:, 0, :] = (p[b, 0:-1, 1, :] - p[b, 0:-1, 0, :]) / dy
        p_y[:, -1, :] = (p[b, 0:-1, -1, :] - p[b, 0:-1, -2, :]) / dy
        
        left_term[b] = v_t.clone() + u[b, 0:-1].clone() * v_x.clone() + v[b, 0:-1].clone() * v_y.clone() 
        right_term[b] = - p_y.clone() / rio.clone() - f[b, 0:-1].clone() * u[b, 0:-1].clone()

    left_term_clone = left_term.clone()
    right_term_clone = right_term.clone()

    return mae(left_term_clone, right_term_clone)
    

def motion_equation_u_mask(dx, dy, dt, u, v, p, rio, f, landmask):
    """
    differentiate: forward in time, central in space
    dx: grid distance in x direction, 3d[nlead - 1, nlat, nlon]
    dy: grid distance in y direction, one value
    dt: time step in x direction, 1d
    u: velocity in x direction, 4d[batch, nlead, nlat, nlon]
    v: velocity in y direction, 4d[batch, nlead, nlat, nlon]
    p: mean sea level pressure, 4d[batch, nlead, nlat, nlon]
    rio: rio in surface air, 4d[batch, nlead, nlat, nlon]
    f: Coriolis coefficient in the space,  4d[batch, nlead, nlat, nlon]
    landmask: landmask,  4d[batch, nlead - 1, nlat, nlon]
    """
    batch, nlead, nlat, nlon = u.shape
    u[landmask] = 0
    v[landmask] = 0
    p[landmask] = 0
    u_x = torch.zeros((nlead - 1, nlat, nlon))
    u_y = torch.zeros((nlead - 1, nlat, nlon))
    p_x = torch.zeros((nlead - 1, nlat, nlon))
    left_term = torch.zeros((batch, nlead - 1, nlat, nlon))
    right_term = torch.zeros((batch, nlead - 1, nlat, nlon))    
    for b in range(batch):
        u_t = (u[b, 1::, :, :] - u[b, 0:-1, :, :]) / dt
        u_x[:, :, 1:-1] = (u[b, 0:-1, :, 2::] - u[b, 0:-1, :, 0:-2]) / (dx[:, :,  0:-2] + dx[:, :, 1:-1])
        u_x[:, :, 0] = (u[b, 0:-1, :, 1] - u[b, 0:-1, :, 0]) / dx[:, :, 0]
        u_x[:, :, -1] = (u[b, 0:-1, :, -1] - u[b, 0:-1, :, -2]) / dx[:, :, -1]
        u_y[:, 1:-1, :] = (u[b, 0:-1, 2::, :] - u[b, 0:-1, 0:-2, :]) / (2 * dy)
        u_y[:, 0, :] = (u[b, 0:-1, 1, :] - u[b, 0:-1, 0, :]) / dy
        u_y[:, -1, :] = (u[b, 0:-1, -1, :] - u[b, 0:-1, -2, :]) / dy
        p_x[:, :, 1:-1] = (p[b, 0:-1, :, 2::] - p[b, 0:-1, :, 0:-2]) / (dx[:, :, 0:-2] + dx[:, :, 1:-1])
        p_x[:, :, 0] = (p[b, 0:-1, :, 1] - p[b, 0:-1, :, 0]) / dx[:, :, 0]
        p_x[:, :, -1] = (p[b, 0:-1, :, -1] - p[b, 0:-1, :, -2]) / dx[:, :, -1]
        left_term[b] = u_t.clone() + u[b, 0:-1].clone() * u_x.clone() + v[b, 0:-1].clone() * u_y.clone() 
        right_term[b] = - p_x.clone() / rio.clone() + f[b, 0:-1].clone() * v[b, 0:-1].clone()
    left_term_clone = left_term.clone()
    right_term_clone = right_term.clone()
    left_term_clone[landmask[:,0:-1]] = 0
    right_term_clone[landmask[:,0:-1]] = 0
    num_sea = torch.sum(landmask[0,0] == False)
    num_all = nlat * nlon
    rate_all2sea = num_all / num_sea

    return mae(left_term_clone, right_term_clone) * rate_all2sea


def motion_equation_v_mask(dx, dy, dt, u, v, p, rio, f, landmask):
    """
    differentiate: forward in time, central in space
    dx: grid distance in x direction, 3d[nlead - 1, nlat, nlon]
    dy: grid distance in y direction, one value
    dt: time step in x direction, 1d
    u: velocity in x direction, 4d[batch, nlead, nlat, nlon]
    v: velocity in y direction, 4d[batch, nlead, nlat, nlon]
    p: mean sea level pressure, 4d[batch, nlead, nlat, nlon]
    rio: rio in surface air, 4d[batch, nlead, nlat, nlon]
    f: Coriolis coefficient in the space,  4d[batch, nlead, nlat, nlon]
    landmask: landmask,  4d[batch, nlead - 1, nlat, nlon]

    """
    batch, nlead, nlat, nlon = u.shape
    u[landmask] = 0
    v[landmask] = 0
    p[landmask] = 0
    v_x = torch.zeros((nlead - 1, nlat, nlon))
    v_y = torch.zeros((nlead - 1, nlat, nlon))
    p_y = torch.zeros((nlead - 1, nlat, nlon))
    left_term = torch.zeros((batch, nlead - 1, nlat, nlon))
    right_term = torch.zeros((batch, nlead - 1, nlat, nlon))
    for b in range(batch):
        v_t = (v[b, 1::, :, :] - v[b, 0:-1, :, :]) / dt
        v_x[:, :, 1:-1] = (v[b, 0:-1, :, 2::] - v[b, 0:-1, :, 0:-2]) /  (dx[:, :, 0:-2] + dx[:, :, 1:-1])
        v_x[:, :, 0] = (v[b, 0:-1, :, 1] - v[b, 0:-1, :, 0]) / dx[:, :, 0]
        v_x[:, :, -1] = (v[b, 0:-1, :, -1] - v[b, 0:-1, :, -2]) / dx[:, :, -1]
        v_y[:, 1:-1, :] = (v[b, 0:-1, 2::, :] - v[b, 0:-1, 0:-2, :]) / (2 * dy)
        v_y[:, 0, :] = (v[b, 0:-1, 1, :] - v[b, 0:-1, 0, :]) / dy
        v_y[:, -1, :] = (v[b, 0:-1, -1, :] - v[b, 0:-1, -2, :]) / dy
        p_y[:, 1:-1, :] = (p[b, 0:-1, 2::, :] - p[b, 0:-1, 0:-2, :]) / (2 * dy)
        p_y[:, 0, :] = (p[b, 0:-1, 1, :] - p[b, 0:-1, 0, :]) / dy
        p_y[:, -1, :] = (p[b, 0:-1, -1, :] - p[b, 0:-1, -2, :]) / dy
        left_term[b] = v_t.clone() + u[b, 0:-1].clone() * v_x.clone() + v[b, 0:-1].clone() * v_y.clone() 
        right_term[b] = - p_y.clone() / rio.clone() - f[b, 0:-1].clone() * u[b, 0:-1].clone()
    left_term_clone = left_term.clone()
    right_term_clone = right_term.clone()
    left_term_clone[landmask[:,0:-1]] = 0
    right_term_clone[landmask[:,0:-1]] = 0
    num_sea = torch.sum(landmask[0,0] == False)
    num_all = nlat * nlon
    rate_all2sea = num_all / num_sea

    return mae(left_term_clone, right_term_clone) * rate_all2sea


# 定义打印函数（简化重复逻辑）
def print_tensor_stats(name, tensor):
    """打印张量的最大值、最小值、是否含NaN/Inf（兼容PyTorch<1.8.0）"""
    # 仅主进程打印
    try:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            if torch.distributed.get_rank() != 0:
                return
    except:
        pass  # 未初始化分布式时跳过
    
    # 手动过滤NaN/Inf后计算极值（替代torch.nanmax/nanmin）
    tensor_clean = tensor[~torch.isnan(tensor) & ~torch.isinf(tensor)]
    if tensor_clean.numel() == 0:
        max_val = "无有效值"
        min_val = "无有效值"
    else:
        max_val = tensor_clean.max().item()
        min_val = tensor_clean.min().item()
    
    # 检查NaN/Inf
    has_nan = torch.any(torch.isnan(tensor)).item()
    has_inf = torch.any(torch.isinf(tensor)).item()
    
    print(f"\n【{name} 统计】")
    print(f"  最大值: {max_val} | 最小值: {min_val}")
    print(f"  包含NaN: {has_nan} | 包含Inf: {has_inf}")


# ===================== 优化后的全球海洋水平运动方程损失 =====================
# 保持 mae_motion_equation_ocean_u/v 的函数入口与标量出口不变。
# 修改点：
#   1) 经度方向使用周期中心差分；
#   2) 使用邻域有效海洋掩膜，禁止跨海陆差分；
#   3) 用可修改参数排除极区；
#   4) PDE 残差按 cos(phi) 做面积加权；
#   5) 压力直接使用原始 MSLP 数值，不做 p-p0；
#   6) 低频、抽样式诊断各方程项及分层残差，不改变返回值。

# --------------------- 可直接修改的参数 ---------------------
PDE_POLAR_EXCLUDE_DEG = 5.0          # 排除南北极各多少度；5.0 表示仅使用 |lat| <= 85°
PDE_LAT_MIN_DEG = -90.0              # 当前训练网格纬度起点
PDE_LAT_MAX_DEG = 90.0               # 当前训练网格纬度终点
PDE_MIN_DX_M = 1.0                   # 防止异常/零经向网格距进入除法
PDE_MIN_DY_M = 1.0
PDE_MIN_DT_S = 1.0
PDE_MIN_DENSITY = 1.0e-6
PDE_WEIGHT_EPS = 1.0e-12

# 诊断默认只在 rank 0 每 200 次调用抽样一次；不做额外反向传播。
PDE_DIAGNOSTICS_ENABLED = True
PDE_DIAGNOSTICS_EVERY_N_CALLS = 200
PDE_DIAGNOSTICS_MAX_SAMPLES = 65536
PDE_DIAGNOSTICS_HISTORY_SIZE = 32
PDE_DIAGNOSTICS_QUANTILES = (0.50, 0.90, 0.99)

_PDE_DIAGNOSTIC_CALLS = {"u": 0, "v": 0}
_PDE_DIAGNOSTIC_HISTORY = {"u": [], "v": []}


def get_pde_diagnostics(reset=False):
    """读取最近的低频 PDE 诊断结果；不改变两个损失函数的入口/出口。

    梯度字段在 loss.backward() 后由 autograd hook 填入：
      - term_node_grad_rms_sample: 总 PDE 损失对该方程项张量的梯度 RMS；
      - grad_times_value_rms_sample: 梯度×项值的 RMS，作为该项一阶贡献尺度代理。

    注意：这里不是模型全部参数的逐项梯度范数。若要精确比较每个损失项对
    model.parameters() 的梯度，需要在训练脚本中分别调用 autograd.grad，代价较高。
    """
    result = {
        key: [dict(item) for item in value]
        for key, value in _PDE_DIAGNOSTIC_HISTORY.items()
    }
    if reset:
        _PDE_DIAGNOSTIC_HISTORY["u"].clear()
        _PDE_DIAGNOSTIC_HISTORY["v"].clear()
    return result


def reset_pde_diagnostics():
    """清空 PDE 诊断缓存和调用计数。"""
    _PDE_DIAGNOSTIC_HISTORY["u"].clear()
    _PDE_DIAGNOSTIC_HISTORY["v"].clear()
    _PDE_DIAGNOSTIC_CALLS["u"] = 0
    _PDE_DIAGNOSTIC_CALLS["v"] = 0


def _pde_is_rank0():
    try:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return torch.distributed.get_rank() == 0
    except Exception:
        return True
    return True


def _pde_validate_and_cast(dx, dy, dt, u, v, p, rio, f, mask):
    """校验维度，并在半精度输入时仅把方程计算提升到 float32。"""
    assert u.dim() == 4, f"u必须是4D张量！当前维度：{u.dim()}"
    assert u.shape == v.shape == p.shape == dx.shape == f.shape == rio.shape == mask.shape, \
        (f"输入张量维度不匹配！u:{u.shape}, v:{v.shape}, p:{p.shape}, "
         f"dx:{dx.shape}, f:{f.shape}, rio:{rio.shape}, mask:{mask.shape}")
    _, nlead, nlat, nlon = u.shape
    assert nlead == 6, f"时间步nlead需=6！当前：{nlead}"
    assert nlat >= 3 and nlon >= 3, f"空间维度至少为3×3，当前：{nlat}×{nlon}"

    calc_dtype = torch.float32 if u.dtype in (torch.float16, torch.bfloat16) else u.dtype
    device = u.device

    u_calc = u.to(dtype=calc_dtype)
    v_calc = v.to(device=device, dtype=calc_dtype)
    p_calc = p.to(device=device, dtype=calc_dtype)       # 原始压力值；不减 p0
    dx_calc = dx.to(device=device, dtype=calc_dtype)
    rio_calc = rio.to(device=device, dtype=calc_dtype)
    f_calc = f.to(device=device, dtype=calc_dtype)
    mask_bool = mask.to(device=device, dtype=torch.bool)
    dy_calc = torch.as_tensor(dy, device=device, dtype=calc_dtype)
    dt_calc = torch.as_tensor(dt, device=device, dtype=calc_dtype)

    return dx_calc, dy_calc, dt_calc, u_calc, v_calc, p_calc, rio_calc, f_calc, mask_bool


def _pde_latitude_and_weight(nlat, device, dtype):
    """按训练脚本的 -90°→90° 网格生成纬度与 cos(phi) 面积权重。"""
    lat = torch.linspace(PDE_LAT_MIN_DEG, PDE_LAT_MAX_DEG, nlat, device=device, dtype=dtype)
    area_weight = torch.cos(torch.deg2rad(lat)).clamp_min(0.0)
    return lat, area_weight


def _pde_periodic_centered_dx(field, dx_cell):
    """经度周期中心差分。

    dx_cell 解释为当前格点到东侧相邻格点的距离，因此中心格点两侧总距离为
    dx_west + dx_center。当前规则经纬网中二者相同，即常见的 2*dx。
    """
    east = torch.roll(field, shifts=-1, dims=-1)
    west = torch.roll(field, shifts=1, dims=-1)
    dx_west = torch.roll(dx_cell, shifts=1, dims=-1)
    denominator = (dx_west + dx_cell).clamp_min(PDE_MIN_DX_M)
    return (east - west) / denominator


def _pde_centered_dy(field, dy):
    """纬度方向中心差分；首尾纬圈稍后由有效掩膜排除，不进行极点环绕。"""
    north = torch.roll(field, shifts=-1, dims=-2)
    south = torch.roll(field, shifts=1, dims=-2)
    denominator = (2.0 * dy).clamp_min(PDE_MIN_DY_M)
    return (north - south) / denominator


def _pde_valid_stencil_mask(mask, lat, dx_now, rio_now):
    """构造完整方程所需的有效中心点掩膜。

    一个中心点只有在以下条件同时满足时才进入 PDE 损失：
      - 当前时刻和下一时刻均为海洋；
      - 当前时刻东西、南北邻点均为海洋；
      - 不在指定极区，且不位于纬度数组首尾；
      - dx、rho 为有限正值。

    因而不会使用陆地填充值，也不会跨海陆边界做中心差分。
    """
    ocean_now = ~mask[:, :-1]
    ocean_next = ~mask[:, 1:]

    ocean_east = torch.roll(ocean_now, shifts=-1, dims=-1)
    ocean_west = torch.roll(ocean_now, shifts=1, dims=-1)
    valid_x = ocean_now & ocean_east & ocean_west

    ocean_north = torch.roll(ocean_now, shifts=-1, dims=-2)
    ocean_south = torch.roll(ocean_now, shifts=1, dims=-2)
    valid_y = ocean_now & ocean_north & ocean_south
    valid_y[:, :, 0, :] = False
    valid_y[:, :, -1, :] = False

    max_abs_lat = 90.0 - float(PDE_POLAR_EXCLUDE_DEG)
    valid_lat_1d = torch.abs(lat) <= max_abs_lat
    valid_lat = valid_lat_1d.view(1, 1, -1, 1)

    dx_west = torch.roll(dx_now, shifts=1, dims=-1)
    valid_dx = (
        torch.isfinite(dx_now)
        & torch.isfinite(dx_west)
        & (dx_now > PDE_MIN_DX_M)
        & (dx_west > PDE_MIN_DX_M)
    )
    valid_rho = torch.isfinite(rio_now) & (rio_now > PDE_MIN_DENSITY)

    return ocean_now & ocean_next & valid_x & valid_y & valid_lat & valid_dx & valid_rho


def _pde_weighted_abs_mean(residual, valid, area_weight):
    """在有效格点上计算 cos(phi) 面积加权的 |PDE残差| 均值。

    全程使用张量运算，不在每个 batch 做 Python 端 ``torch.any(...).item()``
    同步；即使没有有效点，分母截断后也会安全返回带计算图的 0。
    """
    valid = valid & torch.isfinite(residual)
    weights = area_weight.view(1, 1, -1, 1).expand_as(residual)
    safe_abs_residual = torch.where(valid, torch.abs(residual), torch.zeros_like(residual))
    safe_weights = torch.where(valid, weights, torch.zeros_like(weights))
    loss = torch.sum(safe_abs_residual * safe_weights) / torch.sum(safe_weights).clamp_min(PDE_WEIGHT_EPS)
    return loss, valid


def _pde_sample_flat_indices(valid, max_samples):
    valid_indices = torch.nonzero(valid.reshape(-1), as_tuple=False).squeeze(1)
    if valid_indices.numel() <= max_samples:
        return valid_indices
    step = (valid_indices.numel() + max_samples - 1) // max_samples
    return valid_indices[::step][:max_samples]


def _pde_stats_from_values(values):
    """返回有符号均值、绝对均值和绝对值分位数。"""
    values = values.detach()
    values = values[torch.isfinite(values)]
    if values.numel() == 0:
        return {"count": 0, "mean": None, "abs_mean": None, "abs_quantiles": {}}

    values_cpu = values.float().cpu()
    abs_cpu = torch.abs(values_cpu)
    q_tensor = torch.tensor(PDE_DIAGNOSTICS_QUANTILES, dtype=torch.float32)
    q_values = torch.quantile(abs_cpu, q_tensor)
    quantiles = {
        f"q{int(round(q * 100)):02d}": float(value.item())
        for q, value in zip(PDE_DIAGNOSTICS_QUANTILES, q_values)
    }
    return {
        "count": int(values_cpu.numel()),
        "mean": float(values_cpu.mean().item()),
        "abs_mean": float(abs_cpu.mean().item()),
        "abs_quantiles": quantiles,
        "value_rms": float(torch.sqrt(torch.mean(values_cpu * values_cpu)).item()),
    }


def _pde_group_abs_mean(values, group_ids, group_definitions):
    """在诊断抽样上按粗粒度分组统计残差绝对均值。"""
    result = {}
    abs_values = torch.abs(values.detach()).float().cpu()
    group_ids_cpu = group_ids.detach().cpu()
    for group_id, label in group_definitions:
        selected = group_ids_cpu == group_id
        count = int(selected.sum().item())
        result[label] = {
            "count_sample": count,
            "abs_mean_sample": float(abs_values[selected].mean().item()) if count > 0 else None,
        }
    return result


def _pde_land_within_radius_periodic_lon(land_2d, radius):
    """用于低频诊断的粗略距岸环带；经度周期，纬度不环绕。"""
    land = land_2d.to(dtype=torch.float32).view(1, 1, land_2d.shape[-2], land_2d.shape[-1])
    land = F.pad(land, (radius, radius, 0, 0), mode="circular")
    land = F.pad(land, (0, 0, radius, radius), mode="constant", value=0.0)
    return F.max_pool2d(land, kernel_size=2 * radius + 1, stride=1).squeeze(0).squeeze(0) > 0


def _pde_register_gradient_hooks(terms, sample_indices, entry):
    """不增加额外 backward，利用 hook 记录抽样项节点梯度与一阶贡献尺度。"""
    if not torch.is_grad_enabled() or sample_indices.numel() == 0:
        return

    for term_name, term in terms.items():
        if not term.requires_grad:
            continue
        sampled_value = term.detach().reshape(-1)[sample_indices]

        def _hook(grad, name=term_name, value=sampled_value, indices=sample_indices, target=entry):
            sampled_grad = grad.detach().reshape(-1)[indices]
            finite = torch.isfinite(sampled_grad) & torch.isfinite(value)
            if torch.any(finite):
                grad_values = sampled_grad[finite].float()
                term_values = value[finite].float()
                target["terms"][name]["term_node_grad_rms_sample"] = float(
                    torch.sqrt(torch.mean(grad_values * grad_values)).item()
                )
                target["terms"][name]["grad_times_value_rms_sample"] = float(
                    torch.sqrt(torch.mean((grad_values * term_values) ** 2)).item()
                )
            return grad

        term.register_hook(_hook)


def _pde_maybe_record_diagnostics(equation_name, terms, residual, valid, area_weight,
                                  u_now, v_now, mask_now, lat, dt_seconds):
    """低频抽样诊断；默认每200次、仅rank0，不改变损失返回值。"""
    _PDE_DIAGNOSTIC_CALLS[equation_name] += 1
    call_index = _PDE_DIAGNOSTIC_CALLS[equation_name]
    if not PDE_DIAGNOSTICS_ENABLED or not _pde_is_rank0():
        return
    every = max(int(PDE_DIAGNOSTICS_EVERY_N_CALLS), 1)
    if call_index % every != 0:
        return

    with torch.no_grad():
        sample_indices = _pde_sample_flat_indices(valid, int(PDE_DIAGNOSTICS_MAX_SAMPLES))
        if sample_indices.numel() == 0:
            return

        sampled_residual = residual.detach().reshape(-1)[sample_indices]
        entry = {
            "equation": equation_name,
            "call_index": int(call_index),
            "mode": "train" if residual.requires_grad else "eval",
            "valid_count": int(valid.sum().item()),
            "sample_count": int(sample_indices.numel()),
            "polar_exclude_deg": float(PDE_POLAR_EXCLUDE_DEG),
            "residual": _pde_stats_from_values(sampled_residual),
            "terms": {},
            "stratified_residual": {},
        }

        for term_name, term in terms.items():
            entry["terms"][term_name] = _pde_stats_from_values(
                term.detach().reshape(-1)[sample_indices]
            )

        # 从展平索引恢复时间、纬度和经度索引。
        _, ntime, nlat, nlon = residual.shape
        lon_index = sample_indices % nlon
        tmp = sample_indices // nlon
        lat_index = tmp % nlat
        lead_index = (tmp // nlat) % ntime

        sampled_lat_abs = torch.abs(lat[lat_index])
        lat_group = torch.full_like(lat_index, fill_value=3)
        lat_group[sampled_lat_abs < 60.0] = 2
        lat_group[sampled_lat_abs < 40.0] = 1
        lat_group[sampled_lat_abs < 20.0] = 0
        entry["stratified_residual"]["latitude"] = _pde_group_abs_mean(
            sampled_residual,
            lat_group,
            [(0, "|lat|<20"), (1, "20<=|lat|<40"), (2, "40<=|lat|<60"), (3, "|lat|>=60")],
        )

        wind_speed = torch.sqrt(u_now.detach() ** 2 + v_now.detach() ** 2).reshape(-1)[sample_indices]
        wind_group = torch.full_like(lat_index, fill_value=3)
        wind_group[wind_speed < 17.0] = 2
        wind_group[wind_speed < 10.0] = 1
        wind_group[wind_speed < 5.0] = 0
        entry["stratified_residual"]["wind_speed_ms"] = _pde_group_abs_mean(
            sampled_residual,
            wind_group,
            [(0, "<5"), (1, "5-10"), (2, "10-17"), (3, ">=17")],
        )

        dt_hours = float(dt_seconds.detach().float().cpu().item()) / 3600.0
        lead_definitions = [
            (i, f"{i * dt_hours:g}-{(i + 1) * dt_hours:g}h")
            for i in range(ntime)
        ]
        entry["stratified_residual"]["lead_interval"] = _pde_group_abs_mean(
            sampled_residual, lead_index, lead_definitions
        )

        # 距岸只做三档粗诊断，避免精确距离变换拖慢训练。
        land_2d = mask_now[0, 0].detach()
        within_2 = _pde_land_within_radius_periodic_lon(land_2d, radius=2)
        within_4 = _pde_land_within_radius_periodic_lon(land_2d, radius=4)
        coast_group = torch.full_like(lat_index, fill_value=2)
        coast_group[within_4[lat_index, lon_index]] = 1
        coast_group[within_2[lat_index, lon_index]] = 0
        entry["stratified_residual"]["coast_grid_distance"] = _pde_group_abs_mean(
            sampled_residual,
            coast_group,
            [(0, "within_2_grid"), (1, "3-4_grid"), (2, ">=5_grid")],
        )

        # 面积加权残差均值也记录下来，便于与函数返回值核对。
        sampled_weight = area_weight[lat_index]
        finite = torch.isfinite(sampled_residual) & torch.isfinite(sampled_weight)
        if torch.any(finite):
            numerator = torch.sum(torch.abs(sampled_residual[finite]) * sampled_weight[finite])
            denominator = torch.sum(sampled_weight[finite]).clamp_min(PDE_WEIGHT_EPS)
            entry["residual"]["area_weighted_abs_mean_sample"] = float((numerator / denominator).item())

        history = _PDE_DIAGNOSTIC_HISTORY[equation_name]
        history.append(entry)
        if len(history) > PDE_DIAGNOSTICS_HISTORY_SIZE:
            del history[:-PDE_DIAGNOSTICS_HISTORY_SIZE]

    # hook 必须在 no_grad 块外注册；它们在主 loss.backward() 时触发，不额外反传。
    _pde_register_gradient_hooks(terms, sample_indices, entry)


# x方向: ∂u/∂t + u∂u/∂x + v∂u/∂y = - (1/ρ)∂p/∂x + fv
# 仍然把完整方程残差压向 0，不改成残差匹配。
def mae_motion_equation_ocean_u(dx, dy, dt, u, v, p, rio, f, mask):
    """优化后的 u 方向大气水平运动方程损失。

    函数入口和返回值与原实现完全一致，返回海洋有效区域上的标量 MAE。
    经度采用周期中心差分，海岸采用完整邻域有效掩膜，极区由
    PDE_POLAR_EXCLUDE_DEG 控制，最终按 cos(phi) 面积加权。
    """
    dx, dy, dt, u, v, p, rio, f, mask = _pde_validate_and_cast(
        dx, dy, dt, u, v, p, rio, f, mask
    )
    _, _, nlat, _ = u.shape
    lat, area_weight = _pde_latitude_and_weight(nlat, u.device, u.dtype)

    u_now = u[:, :-1]
    v_now = v[:, :-1]
    p_now = p[:, :-1]                  # 直接使用原始压力值
    dx_now = dx[:, :-1]
    rio_now = rio[:, :-1]
    f_now = f[:, :-1]

    u_t = (u[:, 1:] - u_now) / dt.clamp_min(PDE_MIN_DT_S)
    u_x = _pde_periodic_centered_dx(u_now, dx_now)
    u_y = _pde_centered_dy(u_now, dy)
    p_x = _pde_periodic_centered_dx(p_now, dx_now)

    terms = {
        "local_acceleration": u_t,
        "zonal_advection": u_now * u_x,
        "meridional_advection": v_now * u_y,
        "pressure_gradient": p_x / rio_now.clamp_min(PDE_MIN_DENSITY),
        "coriolis": -f_now * v_now,
    }
    residual = sum(terms.values())

    valid = _pde_valid_stencil_mask(mask, lat, dx_now, rio_now)
    for term in terms.values():
        valid = valid & torch.isfinite(term)

    loss, valid = _pde_weighted_abs_mean(residual, valid, area_weight)
    _pde_maybe_record_diagnostics(
        "u", terms, residual, valid, area_weight, u_now, v_now, mask[:, :-1], lat, dt
    )
    return loss


# y方向: ∂v/∂t + u∂v/∂x + v∂v/∂y = - (1/ρ)∂p/∂y - fu
# 仍然把完整方程残差压向 0，不改成残差匹配。
def mae_motion_equation_ocean_v(dx, dy, dt, u, v, p, rio, f, mask):
    """优化后的 v 方向大气水平运动方程损失。

    函数入口和返回值与原实现完全一致，返回海洋有效区域上的标量 MAE。
    经度采用周期中心差分，海岸采用完整邻域有效掩膜，极区由
    PDE_POLAR_EXCLUDE_DEG 控制，最终按 cos(phi) 面积加权。
    """
    dx, dy, dt, u, v, p, rio, f, mask = _pde_validate_and_cast(
        dx, dy, dt, u, v, p, rio, f, mask
    )
    _, _, nlat, _ = u.shape
    lat, area_weight = _pde_latitude_and_weight(nlat, u.device, u.dtype)

    u_now = u[:, :-1]
    v_now = v[:, :-1]
    p_now = p[:, :-1]                  # 直接使用原始压力值
    dx_now = dx[:, :-1]
    rio_now = rio[:, :-1]
    f_now = f[:, :-1]

    v_t = (v[:, 1:] - v_now) / dt.clamp_min(PDE_MIN_DT_S)
    v_x = _pde_periodic_centered_dx(v_now, dx_now)
    v_y = _pde_centered_dy(v_now, dy)
    p_y = _pde_centered_dy(p_now, dy)

    terms = {
        "local_acceleration": v_t,
        "zonal_advection": u_now * v_x,
        "meridional_advection": v_now * v_y,
        "pressure_gradient": p_y / rio_now.clamp_min(PDE_MIN_DENSITY),
        "coriolis": f_now * u_now,
    }
    residual = sum(terms.values())

    valid = _pde_valid_stencil_mask(mask, lat, dx_now, rio_now)
    for term in terms.values():
        valid = valid & torch.isfinite(term)

    loss, valid = _pde_weighted_abs_mean(residual, valid, area_weight)
    _pde_maybe_record_diagnostics(
        "v", terms, residual, valid, area_weight, u_now, v_now, mask[:, :-1], lat, dt
    )
    return loss

