import torch
import torch.nn as nn
import torch.nn.functional as F

from .mamba_utils import VSSBlock, CrossVSSBlock
from .ade_modules import ImageVSSB, EventVSSB

# ========== 1. MCU：根据特征池化生成修正权重 ==========
class MCU(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels * 2, channels * 2, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels * 2, channels * 2, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
        self.pool_conv = nn.Sequential(
            nn.Conv2d(channels * 2, channels * 2, 3, 1, 1),
            nn.Sigmoid()
        )

    def forward(self, feat_i, feat_e):
        context = torch.cat([feat_i, feat_e], dim=1)
        channel_attn = self.sigmoid(self.mlp(self.global_pool(context)))
        context_mod = context * channel_attn

        feat_i_mod, feat_e_mod = torch.split(context_mod, feat_i.shape[1], dim=1)

        pool_feat = torch.cat([
            F.max_pool2d(feat_i_mod, 2, stride=1, padding=1)[:, :, :feat_i.size(2), :feat_i.size(3)],
            F.avg_pool2d(feat_e_mod, 2, stride=1, padding=1)[:, :, :feat_e.size(2), :feat_e.size(3)]
        ], dim=1)

        spatial_attn = self.pool_conv(pool_feat)
        attn_i, attn_e = torch.split(spatial_attn, feat_i.shape[1], dim=1)
        return attn_i, attn_e

# ========== 2. Contact(Concat) Mamba 联合建模 ==========
class ConcatMambaBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.joint_mamba = VSSBlock(hidden_dim=channels * 2)

    def forward(self, img_feat, ev_feat):
        joint_feat = torch.cat([img_feat, ev_feat], dim=1)
        joint_out = self.joint_mamba(joint_feat)
        return torch.split(joint_out, img_feat.shape[1], dim=1)

# ========== 3. 完全体 MCFM (你的核心创新) ==========
class MCFM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.linear_i1 = nn.Conv2d(channels, channels, 1)
        self.dwconv_i1 = nn.Conv2d(channels, channels, 3, 1, 1, groups=channels)
        self.linear_e1 = nn.Conv2d(channels, channels, 1)
        self.dwconv_e1 = nn.Conv2d(channels, channels, 3, 1, 1, groups=channels)

        self.mcu = MCU(channels)
        self.cross_mamba = CrossVSSBlock(channels)

        self.ln_i1 = nn.GroupNorm(1, channels)
        self.ln_e1 = nn.GroupNorm(1, channels)
        self.linear_i2 = nn.Conv2d(channels, channels, 1)
        self.linear_e2 = nn.Conv2d(channels, channels, 1)

        self.linear_i3 = nn.Conv2d(channels, channels, 1)
        self.dwconv_i3 = nn.Conv2d(channels, channels, 3, 1, 1, groups=channels)
        self.linear_e3 = nn.Conv2d(channels, channels, 1)
        self.dwconv_e3 = nn.Conv2d(channels, channels, 3, 1, 1, groups=channels)

        self.contact_mamba = ConcatMambaBlock(channels)
        self.ln_i2 = nn.GroupNorm(1, channels)
        self.ln_e2 = nn.GroupNorm(1, channels)

        self.scale_i = nn.Conv2d(channels, channels, 1)
        self.scale_e = nn.Conv2d(channels, channels, 1)
        self.linear_out = nn.Conv2d(channels * 2, channels, 1)

    def forward(self, img_feat, ev_feat):
        fi_1 = self.dwconv_i1(self.linear_i1(img_feat))
        fe_1 = self.dwconv_e1(self.linear_e1(ev_feat))

        attn_i, attn_e = self.mcu(fi_1, fe_1)
        cross_i, cross_e = self.cross_mamba(fi_1, fe_1)

        cross_i = cross_i * attn_i
        cross_e = cross_e * attn_e

        cross_i = self.linear_i2(self.ln_i1(cross_i)) + img_feat
        cross_e = self.linear_e2(self.ln_e1(cross_e)) + ev_feat

        fi_2 = self.dwconv_i3(self.linear_i3(cross_i))
        fe_2 = self.dwconv_e3(self.linear_e3(cross_e))

        concat_i, concat_e = self.contact_mamba(fi_2, fe_2)

        concat_i = self.ln_i2(concat_i) * self.scale_i(fi_2)
        concat_e = self.ln_e2(concat_e) * self.scale_e(fe_2)

        joint = torch.cat([concat_i, concat_e], dim=1)
        return self.linear_out(joint) + cross_i

# ========== [备用] 退化版的基础融合模块 (用于消融实验对比) ==========
class SimpleFusion(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)
        )

    def forward(self, img_feat, ev_feat):
        joint_feat = torch.cat([img_feat, ev_feat], dim=1)
        out_feat = self.fusion_conv(joint_feat)
        return out_feat + img_feat

# ========== 4. 尾部 SAM 和 RefineBranch ==========
class SAM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, 1, 1)
        self.conv2 = nn.Conv2d(channels, 3, 3, 1, 1)
        self.conv3 = nn.Conv2d(3, channels, 3, 1, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        img = self.conv2(self.conv1(x))
        out = x + x * self.sigmoid(self.conv3(img))
        return out, img

class RefineBranch(nn.Module):
    def __init__(self, channels, out_channels=3):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(channels, channels, 3, 1, 1), nn.LeakyReLU(0.1, True),
                                     nn.Conv2d(channels, channels, 3, 1, 1), nn.LeakyReLU(0.1, True))
        self.decoder = nn.Sequential(nn.Conv2d(channels, channels, 3, 1, 1), nn.LeakyReLU(0.1, True))
        self.out_conv = nn.Conv2d(channels, out_channels, 3, 1, 1)

    def forward(self, x):
        return self.out_conv(self.decoder(self.encoder(x)))

# ========== 5. MAFNet 主网络装配 ==========
class MAFNet(nn.Module):
    def __init__(self, img_channels=3, ev_channels=2, base_dim=64):
        super().__init__()
        self.img_embed = nn.Conv2d(img_channels, base_dim, 3, 1, 1)
        self.ev_embed = nn.Conv2d(ev_channels, base_dim, 3, 1, 1)

        self.img_enc1 = ImageVSSB(channels=base_dim)
        self.ev_enc1 = EventVSSB(channels=base_dim)
        self.down1 = nn.Conv2d(base_dim, base_dim * 2, 4, 2, 1)

        self.img_enc2 = ImageVSSB(channels=base_dim * 2)
        self.ev_enc2 = EventVSSB(channels=base_dim * 2)
        self.down2 = nn.Conv2d(base_dim * 2, base_dim * 4, 4, 2, 1)

        # 🔥 核心融合层开关
        self.fusion_bottleneck = MCFM(channels=base_dim * 4)
        # self.fusion_bottleneck = SimpleFusion(channels=base_dim * 4)

        self.up2 = nn.ConvTranspose2d(base_dim * 4, base_dim * 2, 4, 2, 1)
        self.dec2 = VSSBlock(hidden_dim=base_dim * 2)

        self.up1 = nn.ConvTranspose2d(base_dim * 2, base_dim, 4, 2, 1)
        self.dec1 = VSSBlock(hidden_dim=base_dim)

        self.sam = SAM(base_dim)
        self.refine_branch = RefineBranch(base_dim, img_channels)

    def forward(self, x, event, **kwargs):
        img, ev = x, event
        img_f0, ev_f0 = self.img_embed(img), self.ev_embed(ev)

        img_f1, ev_f1 = self.img_enc1(img_f0), self.ev_enc1(ev_f0)
        img_d1, ev_d1 = self.down1(img_f1), self.down1(ev_f1)

        img_f2, ev_f2 = self.img_enc2(img_d1), self.ev_enc2(ev_d1)
        img_d2, ev_d2 = self.down2(img_f2), self.down2(ev_f2)

        fused_b = self.fusion_bottleneck(img_d2, ev_d2)

        dec_f2 = self.dec2(self.up2(fused_b) + img_f2)
        dec_f1 = self.dec1(self.up1(dec_f2) + img_f1)

        sam_feat, img_stage1 = self.sam(dec_f1)
        img_stage2 = self.refine_branch(sam_feat)

        return [img_stage1 + img, img_stage2 + img + img_stage1]