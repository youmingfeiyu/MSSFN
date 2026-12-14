import torch
import torch.nn as nn
import torch.nn.functional as F
from model_utils.Py_SSIM import MambaBlock


#  loss_fn = RobustImpedanceLoss(
#      alpha=1.0,  # best:0.7
#      beta=1.5,  # best:0.3
#      w_char=0.0,  # best:0.3
#      w_grad=0.4,  # best:0.4
#      wx=1.0,  # best:1.0
#      wy=1.0,  # best:0.2
#      w_fft=0.01,  # best:0.01
#      use_tv=True,  #
#      tv_weight=0.0005,  # best:0.01
#      verbose=False
#  )


# -----------------------------
# Basic conv blocks
# -----------------------------
class ConvBNAct(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=None, d=1, groups=1, act=True):
        super().__init__()
        if p is None:
            p = (k // 2) * d
        self.conv = nn.Conv2d(in_ch, out_ch, k, s, p, dilation=d, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True) if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class ResBlock(nn.Module):
    def __init__(self, ch, bottleneck_ratio=4, dilations=(1, 1)):
        super().__init__()
        hidden = max(ch // bottleneck_ratio, 1)
        self.conv1 = ConvBNAct(ch, hidden, k=1, s=1, p=0)
        self.conv2 = ConvBNAct(hidden, hidden, k=3, s=1, d=dilations[0])
        self.conv3 = ConvBNAct(hidden, ch, k=3, s=1, d=dilations[1], act=False)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.conv3(self.conv2(self.conv1(x))) + x
        return self.act(out)


# -----------------------------
# 2D attention modules (CBAM-like)
# -----------------------------
class ChannelAttention2D(nn.Module):
    def __init__(self, in_planes, ratio=8):
        super().__init__()
        hidden = max(in_planes // ratio, 4)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Linear(in_planes, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, in_planes, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _ = x.shape
        avg = self.avg_pool(x).view(b, c)
        max_ = self.max_pool(x).view(b, c)
        out = self.mlp(avg) + self.mlp(max_)
        out = self.sigmoid(out).view(b, c, 1, 1)
        return x * out


class SpatialAttention2D(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # channel-wise avg and max
        avg = torch.mean(x, dim=1, keepdim=True)
        max_, _ = torch.max(x, dim=1, keepdim=True)
        cat = torch.cat([avg, max_], dim=1)
        out = self.conv(cat)
        out = self.sigmoid(out)
        return out


class CBAM2D(nn.Module):
    def __init__(self, channels, ratio=8):
        super().__init__()
        self.ca = ChannelAttention2D(channels, ratio=ratio)
        self.sa = SpatialAttention2D()

    def forward(self, x):
        x = self.ca(x)
        sa = self.sa(x)
        return x * sa


# -----------------------------
# Attention gate for U-Net skip connections
# -----------------------------
class AttentionGate(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(nn.Conv2d(F_g, F_int, kernel_size=1, bias=False), nn.BatchNorm2d(F_int))
        self.W_x = nn.Sequential(nn.Conv2d(F_l, F_int, kernel_size=1, bias=False), nn.BatchNorm2d(F_int))
        self.psi = nn.Sequential(nn.ReLU(inplace=True), nn.Conv2d(F_int, 1, kernel_size=1, bias=True), nn.Sigmoid())

    def forward(self, g, x):
        # g: gating (decoder feature), x: skip (encoder feature)
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.psi(g1 + x1)
        return x * psi


# -----------------------------
# Improved 2D U-Net (residual + attention gates + CBAM) - FIXED CHECKERBOARD ARTIFACTS
# -----------------------------
class ResidualDoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.relu = nn.ReLU(inplace=True)
        self.res_conv = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        out = self.conv(x)
        res = self.res_conv(x)
        return self.relu(out + res)


class UpsampleBlock(nn.Module):
    """替换转置卷积，使用插值+卷积来避免棋盘效应"""

    def __init__(self, in_ch, out_ch, scale_factor=2):
        super().__init__()
        self.scale_factor = scale_factor
        self.conv = ResidualDoubleConv(in_ch, out_ch)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=self.scale_factor, mode='bilinear', align_corners=False)
        return self.conv(x)


class UNet2Improved(nn.Module):
    def __init__(self, in_channels=2, out_channels=64, features=(64, 128, 256, 512)):
        super().__init__()
        self.features = features
        self.downs = nn.ModuleList()
        in_ch = in_channels
        for f in features:
            self.downs.append(ResidualDoubleConv(in_ch, f))
            in_ch = f
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ResidualDoubleConv(features[-1], features[-1] * 2)

        # up path - 使用改进的上采样避免棋盘效应
        self.ups = nn.ModuleList()
        self.attentions = nn.ModuleList()
        prev_ch = features[-1] * 2
        for f in reversed(features):
            # 使用插值上采样代替转置卷积
            self.ups.append(UpsampleBlock(prev_ch, f))
            self.ups.append(ResidualDoubleConv(f * 2, f))
            self.attentions.append(AttentionGate(F_g=f, F_l=f, F_int=max(f // 2, 8)))
            prev_ch = f

        self.cbam_bottleneck = CBAM2D(features[-1] * 2, ratio=8)
        # 添加抗棋盘效应的最终卷积
        self.final_conv = nn.Sequential(
            nn.Conv2d(features[0], features[0] // 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(features[0] // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(features[0] // 2, out_channels, kernel_size=1)
        )

    def forward(self, x):
        skip_connections = []
        for down in self.downs:
            x = down(x)
            skip_connections.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        x = self.cbam_bottleneck(x)

        skip_connections = skip_connections[::-1]
        att_idx = 0
        for idx in range(0, len(self.ups), 2):
            x = self.ups[idx](x)  # 上采样
            skip = skip_connections[att_idx]
            att = self.attentions[att_idx]

            # 确保尺寸匹配
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)

            skip_att = att(x, skip)
            x = torch.cat([x, skip_att], dim=1)
            x = self.ups[idx + 1](x)  # 卷积
            att_idx += 1
        return self.final_conv(x)


# -----------------------------
# 1D branch improvements: add Multi-Head Self-Attention + FFN after Mamba
# -----------------------------
class DWConv1d(nn.Module):
    """Depthwise separable 1D conv: DW → PW"""

    def __init__(self, ch, k=3, d=1, dropout=0.0):
        super().__init__()
        p = (k // 2) * d
        self.dw = nn.Conv1d(ch, ch, kernel_size=k, padding=p, dilation=d, groups=ch, bias=False)
        self.pw = nn.Conv1d(ch, ch, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm1d(ch)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        x = self.bn(self.pw(self.dw(x)))
        x = F.gelu(x)
        return self.drop(x)


class TCNBlock(nn.Module):
    """三尺度膨胀卷积 (d=1,2,4) 的残差堆叠"""

    def __init__(self, ch, dropout=0.0):
        super().__init__()
        self.conv1 = DWConv1d(ch, k=3, d=1, dropout=dropout)
        self.conv2 = DWConv1d(ch, k=3, d=2, dropout=dropout)
        self.conv3 = DWConv1d(ch, k=3, d=4, dropout=dropout)
        self.proj = nn.Conv1d(ch, ch, 1, bias=False)
        self.bn = nn.BatchNorm1d(ch)
        self.act = nn.GELU()

    def forward(self, x):
        idt = x
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.bn(self.proj(x)) + idt
        return self.act(x)


class SE1d(nn.Module):
    """Squeeze-and-Excitation for 1D (通道维 C)"""

    def __init__(self, ch, r=8):
        super().__init__()
        hidden = max(ch // r, 4)
        self.avg = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Conv1d(ch, hidden, 1), nn.ReLU(inplace=True),
            nn.Conv1d(hidden, ch, 1), nn.Sigmoid()
        )

    def forward(self, x):
        w = self.fc(self.avg(x))
        return x * w


# keep the dynamic Mamba wrapper (uses external MambaBlock if available)
class MambaBlockLN_Dynamic(nn.Module):
    def __init__(self, d_model, mamba_kwargs=None):
        super().__init__()
        self.d_model = d_model
        self.ln = nn.LayerNorm(d_model)
        self.mamba_kwargs = dict(state_size=16, expand=2, d_conv=3, bias=False)
        if mamba_kwargs is not None:
            self.mamba_kwargs.update(mamba_kwargs)
        self._cache = nn.ModuleDict()

    def _get_mamba(self, seq_len: int, device, dtype):
        key = str(int(seq_len))
        if key not in self._cache:
            if MambaBlock is None:
                raise RuntimeError("MambaBlock (from Py_SSIM) not found. Please ensure Py_SSIM is importable.")
            m = MambaBlock(seq_len=seq_len, d_model=self.d_model, **self.mamba_kwargs)
            m = m.to(device=device, dtype=dtype)
            self._cache[key] = m
        else:
            self._cache[key] = self._cache[key].to(device=device, dtype=dtype)
        self._cache[key].train(self.training)
        return self._cache[key]

    def forward(self, x_blc):
        B, L, C = x_blc.shape
        mamba = self._get_mamba(L, x_blc.device, x_blc.dtype)
        out = mamba(x_blc)
        out = self.ln(out + x_blc)
        return out


class AdvancedColumn1DBranch(nn.Module):
    def __init__(self, in_step_ch=2, d_model=96, out_ch=128, mamba_kwargs=None, dropout=0.05, num_heads=4):
        super().__init__()
        self.in_step_ch = in_step_ch
        self.d_model = d_model

        # step projection
        self.step_in = nn.Linear(in_step_ch, d_model, bias=True)
        self.tcn = TCNBlock(d_model, dropout=dropout)

        self.m1 = MambaBlockLN_Dynamic(d_model=d_model, mamba_kwargs=mamba_kwargs)
        self.m2 = MambaBlockLN_Dynamic(d_model=d_model, mamba_kwargs=mamba_kwargs)

        # Multi-head self-attention over the sequence (H dimension)
        self.mha_ln1 = nn.LayerNorm(d_model)
        self.mha = nn.MultiheadAttention(embed_dim=d_model, num_heads=num_heads, batch_first=True)
        self.mha_ln2 = nn.LayerNorm(d_model)
        self.mha_ffn = nn.Sequential(nn.Linear(d_model, d_model * 4), nn.GELU(), nn.Linear(d_model * 4, d_model),
                                     nn.Dropout(dropout))

        # SE & output
        self.se = SE1d(d_model, r=8)
        self.step_out = nn.Linear(d_model, out_ch, bias=True)
        self.refine2d = nn.Sequential(ConvBNAct(out_ch, out_ch, 3), ResBlock(out_ch, dilations=(1, 2)))

    def forward(self, x):
        B, C, H, W = x.shape
        assert C == self.in_step_ch
        x_col = x.permute(0, 3, 2, 1).contiguous().view(B * W, H, C)
        x_col = self.step_in(x_col)

        # TCN (as 1D conv blocks expect (B, d_model, H))
        x_tcn = x_col.transpose(1, 2).contiguous()
        x_tcn = self.tcn(x_tcn)
        x_col = x_tcn.transpose(1, 2).contiguous()

        # Mamba x2
        x_col = self.m1(x_col)
        x_col = self.m2(x_col)

        # Multi-head self-attention with residual & FFN (batch_first=True)
        # x_col: (BW, H, d_model)
        x_ln = self.mha_ln1(x_col)
        mha_out, _ = self.mha(x_ln, x_ln, x_ln, need_weights=False)
        x_col = x_col + mha_out
        x_col = x_col + self.mha_ffn(self.mha_ln2(x_col))

        # SE expects (B, C, L)
        x_se = x_col.transpose(1, 2).contiguous()
        x_se = self.se(x_se)
        x_col = x_se.transpose(1, 2).contiguous()

        # project out and reshape back
        x_col = self.step_out(x_col)
        y = x_col.view(B, W, H, -1).permute(0, 3, 2, 1).contiguous()
        y = self.refine2d(y)
        return y


# -----------------------------
# Improved Fusion: Dual attention + per-branch softmax weights (guaranteed non-negative)
# -----------------------------
class DualAttentionFusion(nn.Module):
    def __init__(self, ch, squeeze=16):
        super().__init__()
        self.ch = ch
        self.channel_att = ChannelAttention2D(ch, ratio=squeeze)
        self.spatial_att = SpatialAttention2D()
        # 添加抗棋盘效应的权重计算
        self.weight_logits = nn.Sequential(
            ConvBNAct(ch * 2, ch, k=3),
            nn.Conv2d(ch, ch // 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(ch // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch // 2, 2, kernel_size=1)
        )

    def forward(self, f1, f2):
        # channel attention per branch
        f1c = self.channel_att(f1)
        f2c = self.channel_att(f2)

        # compute per-pixel branch weights (softmax over 2 branches -> non-negative)
        logits = self.weight_logits(torch.cat([f1c, f2c], dim=1))  # (B,2,H,W)
        weights = F.softmax(logits, dim=1)
        w1 = weights[:, 0:1, :, :]
        w2 = weights[:, 1:2, :, :]

        # global spatial attention on concatenated features
        sp = self.spatial_att(torch.cat([f1c, f2c], dim=1))  # (B,1,H,W)

        fused = (w1 * f1c + w2 * f2c) * sp
        return fused, weights


# -----------------------------
# Whole network
# -----------------------------
class Mamba1D_UNet2D_FusionNet(nn.Module):
    def __init__(self, in_ch=2, branch_ch=128, d_model=96, unet_features=(64, 128, 256, 512)):
        super().__init__()
        self.in_ch = in_ch
        self.branch_ch = branch_ch

        # 1D branch
        self.branch_1d = AdvancedColumn1DBranch(in_step_ch=in_ch, d_model=d_model, out_ch=branch_ch,
                                                mamba_kwargs=dict(state_size=16, expand=2, d_conv=3, bias=False),
                                                dropout=0.05, num_heads=4)

        # 2D branch (improved U-Net) -> outputs branch_ch channels
        self.branch_2d = UNet2Improved(in_channels=in_ch, out_channels=branch_ch, features=unet_features)

        # fusion
        self.fusion = DualAttentionFusion(ch=branch_ch, squeeze=16)

        # output head - 改进输出头减少棋盘效应
        self.head = nn.Sequential(
            ResBlock(branch_ch, dilations=(1, 2)),
            ConvBNAct(branch_ch, branch_ch // 2, k=3),
            ConvBNAct(branch_ch // 2, branch_ch // 4, k=3),
            nn.Conv2d(branch_ch // 4, 1, kernel_size=1)
        )

        self._init_weights()

    def forward(self, x):
        B, C, H, W = x.shape
        assert C == self.in_ch
        f1 = self.branch_1d(x)
        f2 = self.branch_2d(x)
        fused, weights = self.fusion(f1, f2)
        y = self.head(fused)
        return y, weights, f1, f2, fused

    def _init_weights(self):
        # 更稳定的权重初始化
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)


if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = Mamba1D_UNet2D_FusionNet(in_ch=2, branch_ch=128, d_model=96, unet_features=(64, 128, 256, 512)).to(device)
    x = torch.randn(1, 2, 128, 128).to(device)
    y, weights, f1, f2, fused = net(x)
    print('Input :', tuple(x.shape))
    print('1D branch :', tuple(f1.shape))
    print('2D branch :', tuple(f2.shape))
    print('Weights :', tuple(weights.shape), 'min/max:', float(weights.min()), float(weights.max()))
    print('Fused :', tuple(fused.shape))
    print('Output :', tuple(y.shape))
