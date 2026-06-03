import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
import math

try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
except ImportError:
    print("Mamba 底层算子未找到，请检查环境！")


class SS2D(nn.Module):
    """标准的 2D 视觉 Mamba (四向扫描)"""
    def __init__(self, d_model, d_state=16, d_conv=3, expand=2, dt_rank="auto"):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank

        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=False)
        self.conv2d = nn.Conv2d(
            in_channels=self.d_inner, out_channels=self.d_inner,
            groups=self.d_inner, bias=True, kernel_size=d_conv, padding=(d_conv - 1) // 2,
        )
        self.act = nn.SiLU()

        self.x_proj = nn.ModuleList([nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False) for _ in range(4)])
        self.dt_projs = nn.ModuleList([self.dt_init(self.dt_rank, self.d_inner) for _ in range(4)])

        self.A_logs = nn.Parameter(self.A_log_init(self.d_state, self.d_inner, copies=4))
        self.Ds = nn.Parameter(self.D_init(self.d_inner, copies=4))

        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=False)

    @staticmethod
    def dt_init(dt_rank, d_inner):
        proj = nn.Linear(dt_rank, d_inner, bias=True)
        nn.init.constant_(proj.bias, 0.0)
        return proj

    @staticmethod
    def A_log_init(d_state, d_inner, copies=1):
        A = repeat(torch.arange(1, d_state + 1, dtype=torch.float32), "n -> d n", d=d_inner).contiguous()
        A_log = torch.log(A)
        if copies > 1:
            A_log = repeat(A_log, "d n -> r d n", r=copies).contiguous()
        return A_log

    @staticmethod
    def D_init(d_inner, copies=1):
        D = torch.ones(d_inner, dtype=torch.float32)
        if copies > 1:
            D = repeat(D, "n1 -> r n1", r=copies).contiguous()
        return D

    def forward_core(self, x: torch.Tensor):
        B, C, H, W = x.shape
        L = H * W
        K = 4

        xs = torch.stack([
            x.view(B, -1, L),
            torch.transpose(x, dim0=2, dim1=3).contiguous().view(B, -1, L),
            torch.flip(x.contiguous().view(B, -1, L), dims=[-1]),
            torch.flip(torch.transpose(x, dim0=2, dim1=3).contiguous().view(B, -1, L), dims=[-1]),
        ], dim=1)

        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs.view(B, K, -1, L), torch.stack([p.weight for p in self.x_proj]))
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts.view(B, K, -1, L), torch.stack([p.weight for p in self.dt_projs]))

        xs = xs.float().view(B, -1, L)
        dts = dts.contiguous().float().view(B, -1, L)
        Bs = Bs.float().view(B, K, -1, L)
        Cs = Cs.float().view(B, K, -1, L)
        Ds = self.Ds.float().view(-1)
        As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)
        dt_projs_bias = torch.stack([p.bias for p in self.dt_projs]).float().view(-1)

        out_y = selective_scan_fn(
            xs, dts, As, Bs, Cs, Ds, z=None,
            delta_bias=dt_projs_bias, delta_softplus=True, return_last_state=False,
        ).view(B, K, -1, L)

        inv_y = torch.flip(out_y[:, 2:4], dims=[-1]).view(B, 2, -1, L)
        wh_y = torch.transpose(out_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)
        invwh_y = torch.transpose(inv_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)

        y = out_y[:, 0] + inv_y[:, 0] + wh_y + invwh_y
        y = torch.transpose(y, dim0=1, dim1=2).contiguous().view(B, H, W, -1)
        return self.out_norm(y)

    def forward(self, x: torch.Tensor, **kwargs):
        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=-1)
        x = self.act(self.conv2d(x.permute(0, 3, 1, 2).contiguous()))
        y = self.forward_core(x)
        return self.out_proj(y * F.silu(z))


class VSSBlock(nn.Module):
    def __init__(self, hidden_dim: int = 0):
        super().__init__()
        self.ln_1 = nn.LayerNorm(hidden_dim)
        self.self_attention = SS2D(d_model=hidden_dim)

    def forward(self, input: torch.Tensor):
        x = input.permute(0, 2, 3, 1).contiguous()
        x = x + self.self_attention(self.ln_1(x))
        return x.permute(0, 3, 1, 2).contiguous()


# ==========================================================
# 终极奥义：参数交叉的 CrossSS2D (对应图中的 Cross-Mamba Block)
# ==========================================================
class CrossSS2D(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.mamba_i = SS2D(d_model)
        self.mamba_e = SS2D(d_model)

    def forward(self, x_i, x_e):
        B, H, W, C = x_i.shape
        L = H * W
        K = 4

        # --- 获取图像和事件的输入投影 ---
        xz_i = self.mamba_i.in_proj(x_i)
        x_i_feat, z_i = xz_i.chunk(2, dim=-1)
        x_i_feat = self.mamba_i.act(self.mamba_i.conv2d(x_i_feat.permute(0, 3, 1, 2).contiguous()))

        xz_e = self.mamba_e.in_proj(x_e)
        x_e_feat, z_e = xz_e.chunk(2, dim=-1)
        x_e_feat = self.mamba_e.act(self.mamba_e.conv2d(x_e_feat.permute(0, 3, 1, 2).contiguous()))

        # --- 图像分支参数 ---
        xs_i = torch.stack([
            x_i_feat.view(B, -1, L),
            torch.transpose(x_i_feat, dim0=2, dim1=3).contiguous().view(B, -1, L),
            torch.flip(x_i_feat.contiguous().view(B, -1, L), dims=[-1]),
            torch.flip(torch.transpose(x_i_feat, dim0=2, dim1=3).contiguous().view(B, -1, L), dims=[-1]),
        ], dim=1)
        x_dbl_i = torch.einsum("b k d l, k c d -> b k c l", xs_i.view(B, K, -1, L), torch.stack([p.weight for p in self.mamba_i.x_proj]))
        dts_i, Bs_i, Cs_i = torch.split(x_dbl_i, [self.mamba_i.dt_rank, self.mamba_i.d_state, self.mamba_i.d_state], dim=2)
        dts_i = torch.einsum("b k r l, k d r -> b k d l", dts_i.view(B, K, -1, L), torch.stack([p.weight for p in self.mamba_i.dt_projs]))

        # --- 事件分支参数 ---
        xs_e = torch.stack([
            x_e_feat.view(B, -1, L),
            torch.transpose(x_e_feat, dim0=2, dim1=3).contiguous().view(B, -1, L),
            torch.flip(x_e_feat.contiguous().view(B, -1, L), dims=[-1]),
            torch.flip(torch.transpose(x_e_feat, dim0=2, dim1=3).contiguous().view(B, -1, L), dims=[-1]),
        ], dim=1)
        x_dbl_e = torch.einsum("b k d l, k c d -> b k c l", xs_e.view(B, K, -1, L), torch.stack([p.weight for p in self.mamba_e.x_proj]))
        dts_e, Bs_e, Cs_e = torch.split(x_dbl_e, [self.mamba_e.dt_rank, self.mamba_e.d_state, self.mamba_e.d_state], dim=2)
        dts_e = torch.einsum("b k r l, k d r -> b k d l", dts_e.view(B, K, -1, L), torch.stack([p.weight for p in self.mamba_e.dt_projs]))

        # --- 格式化给 CUDA ---
        xs_i = xs_i.float().view(B, -1, L)
        dts_i = dts_i.contiguous().float().view(B, -1, L)
        Bs_i = Bs_i.float().view(B, K, -1, L)
        Cs_i = Cs_i.float().view(B, K, -1, L)
        Ds_i = self.mamba_i.Ds.float().view(-1)
        As_i = -torch.exp(self.mamba_i.A_logs.float()).view(-1, self.mamba_i.d_state)
        dt_bias_i = torch.stack([p.bias for p in self.mamba_i.dt_projs]).float().view(-1)

        xs_e = xs_e.float().view(B, -1, L)
        dts_e = dts_e.contiguous().float().view(B, -1, L)
        Bs_e = Bs_e.float().view(B, K, -1, L)
        Cs_e = Cs_e.float().view(B, K, -1, L)
        Ds_e = self.mamba_e.Ds.float().view(-1)
        As_e = -torch.exp(self.mamba_e.A_logs.float()).view(-1, self.mamba_e.d_state)
        dt_bias_e = torch.stack([p.bias for p in self.mamba_e.dt_projs]).float().view(-1)

        # 🔥🔥🔥 图纸精髓：在调用底层算子前，把 Cs_e 喂给图像，把 Cs_i 喂给事件！ 🔥🔥🔥
        out_y_i = selective_scan_fn(
            xs_i, dts_i, As_i, Bs_i, Cs_e, Ds_i, z=None, # 注意这里的 Cs_e!
            delta_bias=dt_bias_i, delta_softplus=True, return_last_state=False
        ).view(B, K, -1, L)

        out_y_e = selective_scan_fn(
            xs_e, dts_e, As_e, Bs_e, Cs_i, Ds_e, z=None, # 注意这里的 Cs_i!
            delta_bias=dt_bias_e, delta_softplus=True, return_last_state=False
        ).view(B, K, -1, L)

        # --- 合并还原 ---
        def merge_4_dirs(out_y, mamba_inst, z_gate):
            inv_y = torch.flip(out_y[:, 2:4], dims=[-1]).view(B, 2, -1, L)
            wh_y = torch.transpose(out_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)
            invwh_y = torch.transpose(inv_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)
            y = out_y[:, 0] + inv_y[:, 0] + wh_y + invwh_y
            y = torch.transpose(y, dim0=1, dim1=2).contiguous().view(B, H, W, -1)
            return mamba_inst.out_proj(mamba_inst.out_norm(y) * F.silu(z_gate))

        return merge_4_dirs(out_y_i, self.mamba_i, z_i), merge_4_dirs(out_y_e, self.mamba_e, z_e)

class CrossVSSBlock(nn.Module):
    def __init__(self, hidden_dim: int = 0):
        super().__init__()
        self.ln_i = nn.LayerNorm(hidden_dim)
        self.ln_e = nn.LayerNorm(hidden_dim)
        self.cross_attention = CrossSS2D(d_model=hidden_dim)

    def forward(self, x_i, x_e):
        xi_p = x_i.permute(0, 2, 3, 1).contiguous()
        xe_p = x_e.permute(0, 2, 3, 1).contiguous()
        out_i, out_e = self.cross_attention(self.ln_i(xi_p), self.ln_e(xe_p))
        return out_i.permute(0, 3, 1, 2).contiguous(), out_e.permute(0, 3, 1, 2).contiguous()