import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_msssim import ssim, ms_ssim
from colorama import Fore

class TVLoss(nn.Module):
    def __init__(self, tv_loss_weight=1.0):
        super(TVLoss, self).__init__()
        self.tv_loss_weight = tv_loss_weight

    def forward(self, x):
        batch_size = x.size(0)
        h_x = x.size(2)
        w_x = x.size(3)
        count_h = self.tensor_size(x[:, :, 1:, :])
        count_w = self.tensor_size(x[:, :, :, 1:])
        h_tv = torch.pow((x[:, :, 1:, :] - x[:, :, :h_x - 1, :]), 2).sum()
        w_tv = torch.pow((x[:, :, :, 1:] - x[:, :, :, :w_x - 1]), 2).sum()
        return self.tv_loss_weight * 2 * (h_tv / count_h + w_tv / count_w) / batch_size

    @staticmethod
    def tensor_size(t):
        return t.size(1) * t.size(2) * t.size(3)


# -----------------------------
# 稳健 Charbonnier L1
# -----------------------------
class CharbonnierLoss(nn.Module):
    def __init__(self, eps: float = 1e-3, reduction: str = "mean"):
        super().__init__()
        self.eps = eps
        self.reduction = reduction

    def forward(self, x, y):
        diff = torch.sqrt((x - y) ** 2 + self.eps ** 2)
        if self.reduction == "mean":
            return diff.mean()
        elif self.reduction == "sum":
            return diff.sum()
        return diff


# -----------------------------
# 方向性 Sobel 梯度
# -----------------------------
class SobelGrad(nn.Module):
    """
    固定 3x3 Sobel 卷积核，对每个通道独立计算 ∂x/∂y。
    """
    def __init__(self, channels: int = 1):
        super().__init__()
        gx = torch.tensor([[1, 0, -1],
                           [2, 0, -2],
                           [1, 0, -1]], dtype=torch.float32) / 8.0
        gy = torch.tensor([[1,  2,  1],
                           [0,  0,  0],
                           [-1, -2, -1]], dtype=torch.float32) / 8.0
        self.register_buffer("gx", gx.view(1, 1, 3, 3).repeat(channels, 1, 1, 1))
        self.register_buffer("gy", gy.view(1, 1, 3, 3).repeat(channels, 1, 1, 1))

    def forward(self, x):
        # 确保卷积核与输入张量在同一设备上
        device = x.device
        gx = F.conv2d(x, self.gx.to(device), padding=1, groups=x.shape[1])
        gy = F.conv2d(x, self.gy.to(device), padding=1, groups=x.shape[1])
        return gx, gy


# -----------------------------
# 3：频域高频差异
# -----------------------------
def fft_highfreq_loss(pred, target, frac: float = 0.25, axis: str = "y", reduction: str = "mean"):
    """
    在频域（rfft2）对高频差异做 L1。
    frac: 高频带比例（最后 frac 的频率）
    axis: 'y'（竖向/层位更敏感）、'x' 或 'both'
    """
    assert pred.shape == target.shape, "pred/target shape mismatch"
    P = torch.fft.rfft2(pred, norm="ortho")
    T = torch.fft.rfft2(target, norm="ortho")

    B, C, H, W_r = P.shape
    yy = torch.fft.fftfreq(H, d=1.0).abs().to(pred.device)          # (H,)
    xx = torch.fft.rfftfreq(pred.shape[-1], d=1.0).abs().to(pred.device)  # (W_r,)

    if axis == "y":
        thr = yy.max() * (1.0 - frac)
        mask = (yy[:, None] >= thr).float().expand(H, W_r)
    elif axis == "x":
        thr = xx.max() * (1.0 - frac)
        mask = (xx[None, :] >= thr).float().expand(H, W_r)
    else:  # both
        thr_y = yy.max() * (1.0 - frac)
        thr_x = xx.max() * (1.0 - frac)
        mask = ((yy[:, None] >= thr_y) | (xx[None, :] >= thr_x)).float()

    mask = mask.view(1, 1, H, W_r)
    mag = torch.abs(P - T) * mask
    if reduction == "mean":
        return mag.mean()
    elif reduction == "sum":
        return mag.sum()
    return mag


# -----------------------------
# 损失
# -----------------------------
class RobustImpedanceLoss(nn.Module):
    """
    基础项：
      - ms-SSIM（alpha）
      - MSE（beta）
    细节项：
      - Charbonnier（w_char）
      - 方向性梯度（w_grad；wy > wx 强化纵向/层位）
      - 频域高频（w_fft；axis='y' 强调竖向高频）
    可选：
      - TV 正则（use_tv/tv_weight），默认关闭。
    注：默认权重较温和，通常能稳定收敛；可根据验证集调大 w_grad/w_fft 提升细节敏感。
    """
    def __init__(self,
                 alpha: float = 0.80, beta: float = 0.2, data_range: float = 2.0,  # 0.8, 0.2 1.0
                 w_char: float = 0.10,  # 0.1
                 w_grad: float = 0.30, wx: float = 1.0, wy: float = 1.7,  # 0.3 1.0 1.7
                 w_fft: float = 0.40, frac: float = 0.25, axis: str = "y",  # 0.06 0.25
                 use_tv: bool = True, tv_weight: float = 0.01,   # False 0.00
                 verbose: bool = False):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.data_range = data_range

        self.w_char = w_char
        self.w_grad = w_grad
        self.wx = wx
        self.wy = wy

        self.w_fft = w_fft
        self.frac = frac
        self.axis = axis

        self.use_tv = use_tv
        self.verbose = verbose

        self.charb = CharbonnierLoss()
        self.sobel = SobelGrad(channels=1)  # 会按输入通道自动裁剪
        self.tv = TVLoss(tv_loss_weight=tv_weight) if use_tv and tv_weight > 0 else None

    def forward(self, fake_HR, real_HR):
        # 与你原逻辑一致：先 Norm 再算指标
        # real_HR1 = Norm(real_HR)
        # fake_HR1 = Norm(fake_HR)

        real_HR1 = real_HR
        fake_HR1 = fake_HR

        # ---- 基础项：ms-SSIM + MSE ----
        msssim_val = ms_ssim(real_HR1, fake_HR1,
                             data_range=self.data_range,
                             size_average=True,
                             win_size=5)

        mse_val = F.mse_loss(real_HR1, fake_HR1, reduction="mean")
        loss = self.alpha * (1.0 - msssim_val) + self.beta * mse_val

        # Charbonnier（稳健像素）
        if self.w_char > 0:
            l_char = self.charb(fake_HR1, real_HR1)
            loss = loss + self.w_char * l_char
        else:
            l_char = torch.tensor(0.0, device=loss.device)

        # 方向性梯度（竖向权重大）
        if self.w_grad > 0:
            gx_p, gy_p = self.sobel(fake_HR1)
            gx_t, gy_t = self.sobel(real_HR1)
            l_grad = (self.wx * (gx_p - gx_t).abs() + self.wy * (gy_p - gy_t).abs()).mean()
            loss = loss + self.w_grad * l_grad
        else:
            l_grad = torch.tensor(0.0, device=loss.device)

        # 3：频域高频约束（默认聚焦 y 方向）
        if self.w_fft > 0:
            l_fft = fft_highfreq_loss(fake_HR1, real_HR1, frac=self.frac, axis=self.axis, reduction="mean")
            loss = loss + self.w_fft * l_fft
        else:
            l_fft = torch.tensor(0.0, device=loss.device)

        # TV 正则
        if self.tv is not None:
            l_tv = self.tv(fake_HR1)
            loss = loss + l_tv
        else:
            l_tv = torch.tensor(0.0, device=loss.device)

        # 若出现 NaN/Inf，回退到纯 MSE，避免训练中断
        if not torch.isfinite(loss):
            loss = mse_val

        if self.verbose:
            # 打印或记录到日志
            print({
                'ms_ssim': msssim_val.detach(),
                'mse': mse_val.detach(),
                'charb': l_char.detach(),
                'grad': l_grad.detach(),
                'fft': l_fft.detach(),
                'tv': l_tv.detach(),
                'total': loss.detach()
            })

        print(Fore.WHITE + f"ms_ssim: {msssim_val.detach()}, "
                           f"mse: {mse_val.detach()}, "
                           f"charb: {l_char.detach()}, "
                           f"grad: {l_grad.detach()}, "
                           f"fft: {l_fft.detach()}")

        return loss
