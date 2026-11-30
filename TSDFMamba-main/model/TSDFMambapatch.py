from model.VSS_module import VSSLayer_Dual
import math
from mamba_ssm import Mamba
import torch.nn.functional as F
from einops import rearrange
from ptflops import get_model_complexity_info
import torch
import torch.nn as nn
import torch.nn.init as init


class TSSFM(nn.Module):
    def __init__(self, in_channels, num_groups=4, expand_ratio=2):
        super(TSSFM, self).__init__()
        self.in_channels = in_channels
        inter_channels = in_channels * expand_ratio

        self.gate_mlp_A = nn.Sequential(
            nn.Conv2d(in_channels, inter_channels, kernel_size=1, stride=1, padding=0),
            nn.GroupNorm(num_groups, inter_channels),
            nn.GELU(),
            nn.Conv2d(inter_channels, in_channels, kernel_size=1, stride=1, padding=0),
        )
        self.gate_mlp_B = nn.Sequential(
            nn.Conv2d(in_channels, inter_channels, kernel_size=1, stride=1, padding=0),
            nn.GroupNorm(num_groups, inter_channels),
            nn.GELU(),
            nn.Conv2d(inter_channels, in_channels, kernel_size=1, stride=1, padding=0),
        )

        self.res_weight = nn.Parameter(torch.ones(1))

    def forward(self, A, B):
        # 校验输入维度一致性
        assert A.shape == B.shape, f"A({A.shape}) 和 B({B.shape}) 维度必须一致"
        assert A.shape[1] == self.in_channels, f"输入通道数需为 {self.in_channels}"

        # 生成通道级门控（sigmoid 归一化到 [0,1]）
        gate_A = torch.sigmoid(self.gate_mlp_A(A))  # (B, C, H, W)
        gate_B = torch.sigmoid(self.gate_mlp_B(B))  # (B, C, H, W)

        # 门控加权融合
        fused_gated = gate_A * A + gate_B * B

        fused_final = fused_gated + self.res_weight * (A + B) / 2  # 残差补充原始信息

        return fused_final


class CS(nn.Module):

    def __init__(self, in_channels=32, num_groups=4):
        super().__init__()
        self.num_groups = num_groups
        self.group_channels = in_channels // num_groups

        # 可学习交换权重（可选）
        self.swap_weights = nn.Parameter(torch.ones(num_groups))

    def forward(self, fm, fv):
        B, C, H, W = fm.shape

        # 1. 通道分组
        fm_groups = torch.split(fm, self.group_channels, dim=1)  # 分成num_groups组
        fv_groups = torch.split(fv, self.group_channels, dim=1)

        # 2. 通道交换（基于权重的动态交换）
        swapped_fm = []
        swapped_fv = []
        for i in range(self.num_groups):
            weight = torch.sigmoid(self.swap_weights[i])
            # 交换第i组特征，权重控制交换程度
            swapped_fm_group = weight * fv_groups[i] + (1 - weight) * fm_groups[i]
            swapped_fv_group = weight * fm_groups[i] + (1 - weight) * fv_groups[i]

            swapped_fm.append(swapped_fm_group)
            swapped_fv.append(swapped_fv_group)

        # 3. 重组通道
        fm_swap = torch.cat(swapped_fm, dim=1)
        fv_swap = torch.cat(swapped_fv, dim=1)

        return fm_swap, fv_swap


class TSIAM(nn.Module):
    def __init__(self, channels, use_residual=False):
        super(TSIAM, self).__init__()
        self.channels = channels
        self.use_residual = use_residual
        self.mamba1 = Mamba(  # This module uses roughly 3 * expand * d_model^2 parameters
            d_model=self.channels,  # Model dimension d_model
            d_state=16,  # SSM state expansion factor
            d_conv=4,  # Local convolution width
            expand=2,  # Block expansion factor
        )
        self.mamba2 = Mamba(  # This module uses roughly 3 * expand * d_model^2 parameters
            d_model=self.channels,  # Model dimension d_model
            d_state=16,  # SSM state expansion factor
            d_conv=4,  # Local convolution width
            expand=2,  # Block expansion factor
        )
        self.cs = CS(in_channels=32, num_groups=4)
        self.proj = nn.Sequential(
            nn.LayerNorm(self.channels),
            nn.SiLU()
        )

    def forward(self, x_lists):
        x1 = x_lists[0]
        x2 = x_lists[1]

        B, C, H, W = x1.shape
        x11 = rearrange(x1, 'b c h w  -> b (h w) c')
        x22 = rearrange(x2, 'b c h w -> b (h w) c')
        x_flat1 = self.mamba1(x11)
        x_flat2 = self.mamba2(x22)
        x_proj1 = self.proj(x_flat1)
        x_proj2 = self.proj(x_flat2)
        x_recon1 = rearrange(x_proj1, 'b (h w) c -> b c h w', b=B, h=H, w=W)
        x_recon2 = rearrange(x_proj2, 'b (h w) c -> b c h w', b=B, h=H, w=W)
        x_recon1, x_recon2 = self.cs(x_recon1, x_recon2)

        if self.use_residual:
            out1 = x1 + x_recon1
            out2 = x2 + x_recon2
            return out1, out2
        else:
            return x_recon1, x_recon2


class GSDSM(nn.Module):
    def __init__(self, hidden_dim, patch_size=1):
        super(GSDSM, self).__init__()
        self.hidden_dim = hidden_dim
        self.patch_size = patch_size
        self.vss = VSSLayer_Dual(dim=hidden_dim, depth=1)
        if self.patch_size != 1:
            self.patch_embedding = nn.Sequential(
                nn.Conv2d(in_channels=hidden_dim, out_channels=hidden_dim,
                          kernel_size=patch_size, stride=patch_size, padding=0),
                nn.GroupNorm(4, hidden_dim),
                nn.SiLU()
            )

            self.up_sample = nn.Upsample(scale_factor=patch_size, mode='bilinear')

    def forward(self, x):
        if self.patch_size != 1:
            x = self.patch_embedding(x)
        x_input = rearrange(x, 'b c h w -> b h w c')
        x_spa = self.vss(x_input)
        x_spa = rearrange(x_spa, 'b h w c -> b c h w')
        if self.patch_size != 1:
            x_spa = self.up_sample(x_spa)
        return x_spa


class TSDFModule(nn.Module):
    def __init__(self, hidden_dim, patch_size=2):
        super(TSDFModule, self).__init__()
        self.hidden_dim = hidden_dim
        self.patch_size = patch_size
        self.spe = TSIAM(channels=self.hidden_dim)
        self.spa = GSDSM(hidden_dim=hidden_dim, patch_size=patch_size)
        self.fusion = TSSFM(in_channels=hidden_dim)

    def forward(self, x_lists):
        x_spa = x_lists[0]
        x_spa = self.spa(x_spa)

        x1 = x_lists[1]
        x2 = x_lists[2]
        x1, x2 = self.spe([x1, x2])

        x1 = x_spa * x1
        x2 = x_spa * x2

        x_dd = x2 - x1

        x_fusion = self.fusion(x_spa, x_dd)
        return x_fusion, x1, x2


class TSDFMambapatch(nn.Module):
    def __init__(self, input_dim, hidden_dim=32, num_classes=2, patch_size=1, group_num=4, blocks=3):
        super(TSDFMambapatch, self).__init__()

        if isinstance(hidden_dim, int):
            hidden_dim = [int(hidden_dim) for _ in range(blocks)]
            patch_size = [int(patch_size) for _ in range(blocks)]
        self.down_ratio = max(patch_size)

        self.patch_embedding = nn.Sequential(
            nn.Conv2d(in_channels=input_dim, out_channels=hidden_dim[0], kernel_size=1, stride=1, padding=0),
            nn.GroupNorm(group_num, hidden_dim[0]),
            nn.SiLU()
        )
        self.patch_embedding_1 = nn.Sequential(
            nn.Conv2d(in_channels=input_dim, out_channels=hidden_dim[0], kernel_size=1, stride=1, padding=0),
            nn.GroupNorm(group_num, hidden_dim[0]),
            nn.SiLU()
        )
        self.patch_embedding_2 = nn.Sequential(
            nn.Conv2d(in_channels=input_dim, out_channels=hidden_dim[0], kernel_size=1, stride=1, padding=0),
            nn.GroupNorm(group_num, hidden_dim[0]),
            nn.SiLU()
        )

        # patch 版：输出中心像素类别
        self.cls_head = nn.Linear(in_features=hidden_dim[-1], out_features=num_classes)

        gda_modules_list = [
            TSDFModule(hidden_dim=hidden_dim[i], patch_size=patch_size[i])
            for i in range(blocks)
        ]
        self.GDA_modules = nn.ModuleList(gda_modules_list)

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.LSTM):
                for name, param in m.named_parameters():
                    if 'weight' in name:
                        init.orthogonal_(param)
                    elif 'bias' in name:
                        init.constant_(param, 0)

    def forward(self, x1, x2):
        x = x2 - x1
        _, _, h, w = x.shape

        pad_1 = math.ceil(h / self.down_ratio) * self.down_ratio - h
        pad_2 = math.ceil(w / self.down_ratio) * self.down_ratio - w

        x_patch = F.pad(x, (0, pad_2, 0, pad_1), mode="reflect")
        x_patch_1 = F.pad(x1, (0, pad_2, 0, pad_1), mode="reflect")
        x_patch_2 = F.pad(x2, (0, pad_2, 0, pad_1), mode="reflect")

        x = self.patch_embedding(x_patch)
        x1 = self.patch_embedding_1(x_patch_1)
        x2 = self.patch_embedding_1(x_patch_2)

        for layer in self.GDA_modules:
            x, x1, x2 = layer([x, x1, x2])

        x = x[:, :, :h, :w]

        # 取中心位置特征
        x = x[:, :, h // 2, w // 2]
        x = x.view(x.size(0), -1)

        results = self.cls_head(x)
        return results


