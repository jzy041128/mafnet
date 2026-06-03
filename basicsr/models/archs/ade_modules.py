import torch
import torch.nn as nn
import torchvision.ops as ops
from .mamba_utils import VSSBlock  # 依赖咱们之前写好的基础 Mamba 块


# ==========================================
# 1. 图像分支：Image-VSSB (带局部感知与形变卷积)
# ==========================================
class ImageVSSB(nn.Module):
    """
    Image-VSSB: 结合 Mamba 的全局感知与 Deformable Conv 的局部结构补偿
    """

    def __init__(self, channels):
        super().__init__()
        self.ln1 = nn.LayerNorm(channels)

        # 乘法分支的局部特征提取
        self.linear1 = nn.Linear(channels, channels)
        self.dwconv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels)

        self.linear2 = nn.Linear(channels, channels)
        self.dwconv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels)

        # 核心 2D-SSM
        self.global_ssm = VSSBlock(hidden_dim=channels)

        self.ln2 = nn.LayerNorm(channels)
        self.linear_out = nn.Linear(channels, channels)

        # 局部补偿路径 (Local Compensation Path) - 使用形变卷积 DeformConv2d
        self.ln_local = nn.LayerNorm(channels)
        self.offset_conv = nn.Conv2d(channels, 2 * 3 * 3, kernel_size=3, padding=1)  # 预测偏移量
        self.deform_conv = ops.DeformConv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x):
        # x shape: (B, C, H, W)
        B, C, H, W = x.shape

        # 转换通道到最后以适应 LayerNorm 和 Linear
        x_permuted = x.permute(0, 2, 3, 1)

        # 主干路径
        x_norm = self.ln1(x_permuted)

        # 左侧路径
        branch1 = self.dwconv1(self.linear1(x_norm).permute(0, 3, 1, 2))
        branch1 = torch.sigmoid(branch1)

        # 右侧路径
        branch2 = self.dwconv2(self.linear2(x_norm).permute(0, 3, 1, 2))
        branch2 = torch.sigmoid(branch2)

        # 全局 Mamba 特征 (Fg)
        fg = self.global_ssm(branch1)

        # 乘法融合
        merged = fg * branch2
        merged = self.ln2(merged.permute(0, 2, 3, 1))
        merged = self.linear_out(merged).permute(0, 3, 1, 2)

        # 局部补偿特征 (Fl)
        norm_merged = self.ln_local(merged.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        offset = self.offset_conv(norm_merged)
        fl = self.deform_conv(norm_merged, offset)

        # 最终输出 = 全局 + 局部补偿
        return merged + fl + x


# ==========================================
# 2. 事件分支：Event-VSSB (带 3D 卷积与通道注意力)
# ==========================================
class ChannelAttention(nn.Module):
    """轻量级通道注意力 (CA)"""

    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        return x * self.sigmoid(avg_out + max_out)


class EventVSSB(nn.Module):
    """
    Event-VSSB: 针对事件流时间特性的专属模块
    """

    def __init__(self, channels):
        super().__init__()
        self.ln1 = nn.LayerNorm(channels)

        self.linear1 = nn.Linear(channels, channels)
        # 引入 3D 卷积提取时空模式 (在 2D 特征图上通过 unsqueeze 模拟时间维度)
        self.conv3d = nn.Conv3d(1, 1, kernel_size=(3, 3, 3), padding=(1, 1, 1))
        self.dwconv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels)

        self.linear2 = nn.Linear(channels, channels)
        self.dwconv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels)

        self.global_ssm = VSSBlock(hidden_dim=channels)

        self.ln2 = nn.LayerNorm(channels)
        self.linear_out = nn.Linear(channels, channels)

        # 通道注意力增强
        self.ln_ca = nn.LayerNorm(channels)
        self.conv_ca = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.ca = ChannelAttention(channels)

    def forward(self, x):
        B, C, H, W = x.shape
        x_permuted = x.permute(0, 2, 3, 1)

        x_norm = self.ln1(x_permuted)

        # 左侧 3D 卷积路径
        branch1 = self.linear1(x_norm).permute(0, 3, 1, 2)
        # 将通道 C 视为深度/时间维度 D 进行 3D 卷积处理: (B, C, H, W) -> (B, 1, C, H, W)
        branch1_3d = branch1.unsqueeze(1)
        branch1 = self.conv3d(branch1_3d).squeeze(1)
        branch1 = self.dwconv1(branch1)
        branch1 = torch.sigmoid(branch1)

        # 右侧路径
        branch2 = self.dwconv2(self.linear2(x_norm).permute(0, 3, 1, 2))
        branch2 = torch.sigmoid(branch2)

        # 全局 Mamba 特征 (Eg)
        eg = self.global_ssm(branch1)

        # 融合
        merged = eg * branch2
        merged = self.ln2(merged.permute(0, 2, 3, 1))
        merged = self.linear_out(merged).permute(0, 3, 1, 2)

        # 通道注意力特征增强
        norm_merged = self.ln_ca(merged.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        ca_out = self.ca(self.conv_ca(norm_merged))

        # 最终输出
        return merged + ca_out + x