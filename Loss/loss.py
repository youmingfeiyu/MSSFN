import torch.nn as nn
from utils import Norm, UnNorm
from pytorch_msssim import ssim, ms_ssim
import torch.nn.functional as F
import torch
from torch.autograd import Variable
import torch.nn as nn
import torch

class TVLoss(nn.Module):
    def __init__(self, tv_loss_weight=1):
        super(TVLoss, self).__init__()
        self.tv_loss_weight = tv_loss_weight

    def forward(self, x):
        batch_size = x.size()[0]
        h_x = x.size()[2]
        w_x = x.size()[3]
        count_h = self.tensor_size(x[:, :, 1:, :])  # 获取x垂直方向的元素个数
        count_w = self.tensor_size(x[:, :, :, 1:])
        h_tv = torch.pow((x[:, :, 1:, :] - x[:, :, :h_x - 1, :]), 2).sum()  # 计算输入张量 x 在第二个维度上相邻元素之间差异的平方和
        w_tv = torch.pow((x[:, :, :, 1:] - x[:, :, :, :w_x - 1]), 2).sum()
        return self.tv_loss_weight * 2 * (h_tv / count_h + w_tv / count_w) / batch_size

    @staticmethod
    def tensor_size(t):
        return t.size()[1] * t.size()[2] * t.size()[3]

class RobustImpedanceLoss(torch.nn.Module):
    def __init__(self, alpha=0.8, beta=0.2, data_range=1.0):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.data_range = data_range

    def forward(self, fake_HR, real_HR):
        real_HR1 = UnNorm(real_HR)
        fake_HR1 = UnNorm(fake_HR)

        msssim = ms_ssim(real_HR1, fake_HR1,
                         data_range=self.data_range,
                         size_average=True,
                         win_size=5)
        mse = F.mse_loss(real_HR1, fake_HR1, reduction="mean")

        loss = self.alpha * (1.0 - msssim) + self.beta * mse

        # 额外的稳定性：若出现 NaN/Inf，回退到纯 MSE（不会中断训练）
        if not torch.isfinite(loss):
            loss = mse
        print({'ms_ssim': msssim.detach(), 'mse': mse.detach()})
        return loss
