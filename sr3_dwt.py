import math
from einops import rearrange
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from inspect import isfunction
from timm.models.layers import DropPath
from pytorch_wavelets import DWTForward, DWTInverse


# from diffusion_engine import norm

class ResMLP(nn.Module):
    def __init__(self, n_feats=512):
        super(ResMLP, self).__init__()
        self.resmlp = nn.Sequential(
            nn.Conv2d(n_feats, n_feats, 1),
            nn.LeakyReLU(0.1, True),
        )

    def forward(self, x):
        res = self.resmlp(x)
        return res


class denoise(nn.Module):
    def __init__(self, n_feats=64, n_denoise_res=5, timesteps=5):
        super(denoise, self).__init__()
        self.max_period = timesteps * 10
        n_featsx4 = 4 * n_feats
        self.proj = nn.Conv2d(1, 32, 3, 1, 1)
        self.DWTForward = DWTForward(wave='db1', mode='symmetric')
        resmlp = [
            nn.Conv2d(n_featsx4 * 2 + 1, n_featsx4, 1),
            nn.LeakyReLU(0.1, True),
        ]
        for _ in range(n_denoise_res):
            resmlp.append(ResMLP(n_featsx4))
        self.resmlp = nn.Sequential(*resmlp)

    def forward(self, x, t, c):
        *_, h, w = x.shape
        t = t.float()
        t = t / self.max_period
        t = t.view(-1, 1).unsqueeze(-1).unsqueeze(-1)
        t = t.repeat(1, 1, h, w)
        cond = self.proj(c)
        c, _ = self.DWTForward(cond)
        # print(c.shape, x.shape)
        c = torch.cat([c, t, x], dim=1)
        fea = self.resmlp(c)

        return fea


class SRCNN(nn.Module):
    def __init__(self, num_channels=64, time_dim=64, cond_channels=64, latent_dim=256):
        super(SRCNN, self).__init__()
        self.time_encoder = nn.Sequential(
            nn.Linear(1, 128),
            nn.ReLU(),
            nn.Linear(128, time_dim)  # 输出 [B, 64]
        )  # 时间编码器
        self.cond_encoder = nn.Sequential(
            nn.Conv2d(cond_channels, 32, 3, padding=1),  # [B,64,64,64] -> [B,32,64,64]
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),  # [B,32,64,64] -> [B,32,64,64]
            nn.ReLU(),

            # 全局池化
            nn.AdaptiveAvgPool2d(1),  # [B,32,64,64] -> [B,32,1,1]
            nn.Flatten(),  # [B,32,1,1] -> [B,32]

            # 编码
            nn.Linear(32, 64),  # [B,32] -> [B,64]
            nn.ReLU(),
            nn.Linear(64, 64)  # [B,64] -> [B,64]
        )  # 条件编码器
        self.encode_fusion = nn.Sequential(
            nn.Linear(time_dim + 64, 256),  # [B,128] -> [B,256]
            nn.ReLU(),
            nn.Linear(256, latent_dim),  # [B,256] -> [B,256]
            nn.Tanh()
        )  # 时间条件融合
        self.conv1 = nn.Conv2d(num_channels, 64, kernel_size=9, padding=9 // 2)
        self.conv2 = nn.Conv2d(64, 32, kernel_size=5, padding=5 // 2)
        self.conv3 = nn.Conv2d(32, num_channels, kernel_size=5, padding=5 // 2)
        self.relu = nn.ReLU(inplace=True)
        self.prior_fc1 = nn.Linear(latent_dim, 128)  # 64*2
        self.prior_fc2 = nn.Linear(latent_dim, 64)  # 32*2

    def fuse_prior(self, rs, prior, prior_fc):
        prior = prior_fc(prior)
        prior_mul, prior_add = torch.chunk(prior, 2, dim=1)
        prior_mul = prior_mul.unsqueeze(-1).unsqueeze(-1)
        prior_add = prior_add.unsqueeze(-1).unsqueeze(-1)
        rs = rs * prior_mul + prior_add
        return rs

    def forward(self, x, t, c):
        # 编码时间
        t_emb = self.time_encoder(t.unsqueeze(1).float())  # [B,1] -> [B,64]

        # 编码条件
        c_emb = self.cond_encoder(c)  # [B,64,64,64] -> [B,64]

        # 融合
        combined = torch.cat([t_emb, c_emb], dim=1)  # [B,128]
        prior = self.encode_fusion(combined)  # [B,256]
        x = self.relu(self.conv1(x))
        x = self.fuse_prior(x, prior, self.prior_fc1)
        x = self.relu(self.conv2(x))
        x = self.fuse_prior(x, prior, self.prior_fc2)
        x = self.conv3(x)
        return x


class UNetSR3(nn.Module):
    def __init__(self, pan_channel=64, inner_channel=64, condition_channels=128, norm_groups=32,
                 channel_mults=(1, 2, 2), dropout=0., ):
        super().__init__()
        self.pan_channel = pan_channel
        self.inner_channel = inner_channel

        # 独立的投影层，保持语义分离
        self.cond_proj = nn.Sequential(
            nn.Conv2d(condition_channels, inner_channel, 3, padding=1),
            nn.GroupNorm(norm_groups, inner_channel),
            nn.SiLU()
        )
        self.noise_proj = nn.Sequential(
            nn.Conv2d(pan_channel, inner_channel, 3, padding=1),
            nn.GroupNorm(norm_groups, inner_channel),
            nn.SiLU()
        )

        # 时间编码
        self.noise_level_mlp = nn.Sequential(
            PositionalEncoding(inner_channel),
            nn.Linear(inner_channel, inner_channel * 4),
            Swish(),
            nn.Linear(inner_channel * 4, inner_channel),
        )

        # 关键：输入通道数为 inner_channel * 2（拼接后）
        num_mults = len(channel_mults)
        pre_channel = inner_channel * 2  # 128
        feat_channels = [pre_channel]

        # 第一层卷积处理拼接后的特征
        downs = [nn.Conv2d(pre_channel, inner_channel, kernel_size=3, padding=1)]
        pre_channel = inner_channel  # 更新为 64

        for ind in range(num_mults):
            is_last = ind == num_mults - 1
            channel_mult = inner_channel * channel_mults[ind]
            downs.append(ResnetBlocWithAttn(
                pre_channel,
                channel_mult,
                cond_dim=condition_channels,
                noise_level_emb_dim=inner_channel,
                norm_groups=norm_groups,
                dropout=dropout,
                encoder=True,
            ))
            feat_channels.append(channel_mult)
            pre_channel = channel_mult
            if not is_last:
                downs.append(Downsample(pre_channel))
        self.downs = nn.ModuleList(downs)

        self.mid = ResnetBlocWithAttn(
            pre_channel, pre_channel,
            noise_level_emb_dim=inner_channel,
            norm_groups=norm_groups,
            dropout=dropout
        )

        # 上采样部分
        ups = []
        for ind in reversed(range(num_mults)):
            is_last = ind < 1
            channel_mult = inner_channel * channel_mults[ind]
            ups.append(
                ResnetBlocWithAttn(
                    pre_channel + feat_channels.pop(),
                    channel_mult,
                    noise_level_emb_dim=inner_channel,
                    norm_groups=norm_groups,
                    dropout=dropout,
                    encoder=False,
                    cond_dim=condition_channels,
                )
            )
            pre_channel = channel_mult
            if not is_last:
                ups.append(Upsample(pre_channel))
        self.ups = nn.ModuleList(ups)

        self.final_conv = nn.Sequential(
            nn.GroupNorm(norm_groups, pre_channel),
            Swish(),
            nn.Conv2d(pre_channel, pan_channel, 3, padding=1)
        )

    def forward(self, x, t, c):
        """
        x: 噪声特征 [B, pan_channel, H, W]
        t: 时间步 [B]
        c: 条件特征 [B, condition_channels, H, W]
        """
        time = t.float()

        # 分别投影并激活
        cond_feat = self.cond_proj(c)  # [B, inner_channel, H, W]
        noise_feat = self.noise_proj(x)  # [B, inner_channel, H, W]

        # 特征融合
        x = torch.cat([cond_feat, noise_feat], dim=1)  # [B, inner_channel*2, H, W]

        # 时间编码
        t_emb = self.noise_level_mlp(time)

        feats = []
        for layer in self.downs:
            if isinstance(layer, ResnetBlocWithAttn):
                x = layer(x, t_emb, c)
                feats.append(x)
            else:
                x = layer(x)

        x = self.mid(x, t_emb)

        for layer in self.ups:
            if isinstance(layer, ResnetBlocWithAttn):
                x = layer(torch.cat([x, feats.pop()], dim=1), t_emb, c)
            else:
                x = layer(x)

        return self.final_conv(x)


# PositionalEncoding Source： https://github.com/lmnt-com/wavegrad/blob/master/src/wavegrad/model.py
class PositionalEncoding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, noise_level):
        count = self.dim // 2
        step = (
                torch.arange(count, dtype=noise_level.dtype, device=noise_level.device)
                / count
        )
        encoding = noise_level.unsqueeze(1) * torch.exp(
            -math.log(1e4) * step.unsqueeze(0)
        )
        encoding = torch.cat([torch.sin(encoding), torch.cos(encoding)], dim=-1)
        return encoding


class FeatureWiseAffine(nn.Module):
    def __init__(self, in_channels, out_channels, use_affine_level=False):
        super(FeatureWiseAffine, self).__init__()
        self.use_affine_level = use_affine_level
        self.noise_func = nn.Sequential(
            nn.Linear(in_channels, out_channels * (1 + self.use_affine_level))
        )

    def forward(self, x, noise_embed):
        batch = x.shape[0]
        if self.use_affine_level:
            gamma, beta = (
                self.noise_func(noise_embed).view(batch, -1, 1, 1).chunk(2, dim=1)
            )
            x = (1 + gamma) * x + beta
        else:
            x = x + self.noise_func(noise_embed).view(batch, -1, 1, 1)
        return x


class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)


class Upsample(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv = nn.Conv2d(dim, dim, 3, padding=1)

    def forward(self, x):
        return self.conv(self.up(x))


class Downsample(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.Conv2d(dim, dim, 3, 2, 1)

    def forward(self, x):
        return self.conv(x)


# building block modules
class Block(nn.Module):
    def __init__(self, dim, dim_out, groups=32, dropout=0.):
        super().__init__()
        self.block = nn.Sequential(
            nn.GroupNorm(groups, dim),
            Swish(),
            nn.Dropout(dropout) if dropout != 0 else nn.Identity(),
            nn.Conv2d(dim, dim_out, 3, padding=1),
        )

    def forward(self, x):
        return self.block(x)


class ResnetBlock(nn.Module):
    def __init__(
            self,
            dim,
            dim_out,
            noise_level_emb_dim=None,
            dropout=0.,
            use_affine_level=False,
            norm_groups=32,
    ):
        super().__init__()
        self.noise_func = FeatureWiseAffine(
            noise_level_emb_dim, dim_out, use_affine_level
        )

        self.block1 = Block(dim, dim_out, groups=norm_groups)
        self.block2 = Block(dim_out, dim_out, groups=norm_groups, dropout=dropout)
        self.res_conv = nn.Conv2d(dim, dim_out, 1) if dim != dim_out else nn.Identity()

    def forward(self, x, time_emb):
        b, c, h, w = x.shape
        h = self.block1(x)
        h = self.noise_func(h, time_emb)
        h = self.block2(h)
        return h + self.res_conv(x)


class SelfAttention(nn.Module):
    def __init__(self, in_channel, n_head=1, norm_groups=32):
        super().__init__()

        self.n_head = n_head

        self.norm = nn.GroupNorm(norm_groups, in_channel)
        self.qkv = nn.Conv2d(in_channel, in_channel * 3, 1, bias=False)
        self.out = nn.Conv2d(in_channel, in_channel, 1)

    def forward(self, input):
        batch, channel, height, width = input.shape
        n_head = self.n_head
        head_dim = channel // n_head

        norm = self.norm(input)
        qkv = self.qkv(norm).view(batch, n_head, head_dim * 3, height, width)
        query, key, value = qkv.chunk(3, dim=2)

        attn = torch.einsum(
            "bnchw, bncyx -> bnhwyx", query, key
        ).contiguous() / math.sqrt(channel)
        attn = attn.view(batch, n_head, height, width, -1)
        attn = torch.softmax(attn, -1)
        attn = attn.view(batch, n_head, height, width, height, width)

        out = torch.einsum("bnhwyx, bncyx -> bnchw", attn, value).contiguous()
        out = self.out(out.view(batch, channel, height, width))

        return out + input


class LayerNorm(nn.Module):
    def __init__(self, dim, bias=False):
        super().__init__()
        self.g = nn.Parameter(torch.ones(1, dim, 1, 1))
        self.b = nn.Parameter(torch.zeros(1, dim, 1, 1)) if bias else None

    def forward(self, x):
        eps = 1e-5 if x.dtype == torch.float32 else 1e-3
        var = torch.var(x, dim=1, unbiased=False, keepdim=True)
        mean = torch.mean(x, dim=1, keepdim=True)
        return (x - mean) * (var + eps).rsqrt() * self.g + default(self.b, 0)


class CondInjection(nn.Module):
    def __init__(self, fea_dim, cond_dim, hidden_dim, groups=32) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(cond_dim, hidden_dim * 4, 3, padding=1, bias=False),
            nn.GroupNorm(groups, hidden_dim * 4),
            nn.SiLU(),
            nn.Conv2d(hidden_dim * 4, hidden_dim * 2, 1, bias=True),
        )
        # 修改：如果 fea_dim 不等于 hidden_dim，使用 1x1 卷积进行投影
        if fea_dim != hidden_dim:
            self.x_conv = nn.Conv2d(fea_dim, hidden_dim, 1, bias=True)
        else:
            self.x_conv = nn.Identity()
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    def forward(self, x, cond):
        cond = self.body(cond)
        scale, shift = cond.chunk(2, dim=1)

        x = self.x_conv(x)  # 如果 fea_dim == hidden_dim，这里就是恒等映射
        x = x * (1 + scale) + shift
        return x


class FreqCondInjection(nn.Module):
    def __init__(
            self,
            fea_dim,
            cond_dim,
            qkv_dim,
            dim_out,
            groups=32,
            nheads=8,
            drop_path_prob=0.2,
    ) -> None:
        super().__init__()
        assert fea_dim % nheads == 0, "@dim must be divisible by @nheads"

        self.prenorm_x = nn.GroupNorm(groups, fea_dim)
        # self.prenorm_cond = nn.GroupNorm(groups // 4, cond_dim)

        self.q = nn.Sequential(
            nn.Conv2d(fea_dim, fea_dim, 3, 1, 1, bias=False, groups=fea_dim),
            nn.Conv2d(fea_dim, qkv_dim, 1, bias=True),
        )
        self.kv = nn.Sequential(
            nn.Conv2d(cond_dim, cond_dim, 3, 1, 1, bias=False, groups=cond_dim),
            nn.Conv2d(cond_dim, qkv_dim * 2, 1, bias=True),
        )
        self.nheads = nheads
        self.scale = 1 / math.sqrt(qkv_dim // nheads)

        self.attn_out = nn.Conv2d(qkv_dim, dim_out, 1, bias=True)
        self.attn_res = (
            nn.Conv2d(fea_dim, dim_out, 1, bias=True)
            if fea_dim != dim_out
            else nn.Identity()
        )

        self.ffn = nn.Sequential(
            nn.Conv2d(dim_out, dim_out * 2, 3, 1, 1, bias=False),
            nn.SiLU(),
            nn.Conv2d(dim_out * 2, dim_out, 3, 1, 1, bias=False),
            nn.Conv2d(dim_out, dim_out, 1, bias=True),
        )
        self.ffn_drop_path = DropPath(drop_prob=drop_path_prob)

    def forward(self, x, cond):
        x = self.prenorm_x(x)
        # cond = self.prenorm_cond(cond)

        q = self.q(x)
        k, v = self.kv(cond).chunk(2, dim=1)

        q, k, v = map(lambda in_qkv: F.normalize(in_qkv, dim=1), (q, k, v))

        # convert to freq space
        q = torch.fft.rfft2(q, dim=(-2, -1), norm="ortho")  # b, c, h, w/2+1
        k = torch.fft.rfft2(k, dim=(-2, -1), norm="ortho")  # b, c, h, w/2+1
        v = torch.fft.rfft2(v, dim=(-2, -1), norm="ortho")  # b, c, h, w/2+1

        # amp and phas attention
        amp_out = self.attn_op(q.abs(), k.abs(), v.abs())
        phas_out = self.attn_op(q.angle(), k.angle(), v.angle())

        # convert to complex
        out = torch.polar(amp_out, phas_out)

        # convert to rgb space
        out = torch.fft.irfft2(out, dim=(-2, -1), norm="ortho")

        attn_out = self.attn_out(out) + self.attn_res(x)

        # ffn
        ffn_out = self.ffn_drop_path(self.ffn(attn_out)) + attn_out
        return ffn_out

    def attn_op(self, q, k, v):
        b, c, xf, yf = q.shape

        q, k, v = map(
            lambda in_x: rearrange(
                in_x, "b (h c) xf yf -> b h c (xf yf)", h=self.nheads
            ),
            (q, k, v),
        )
        # n x n attn map
        sim = torch.einsum("b h c m, b h c n -> b h m n", q, k) * self.scale
        sim = sim.softmax(-1)
        # h w fused feature map
        out = torch.einsum("b h m n, b h c n-> b h c m", sim, v)
        out = rearrange(
            out, "n h c (xf yf) -> n (h c) xf yf", xf=xf, yf=yf, h=self.nheads
        )

        return out


class FastAttnCondInjection(nn.Module):
    def __init__(
            self,
            fea_dim,
            cond_dim,
            qkv_dim,
            dim_out,
            groups=32,
            nheads=8,
            drop_path_prob=0.2,
    ) -> None:
        super().__init__()
        assert fea_dim % nheads == 0, "@dim must be divisible by @nheads"

        self.prenorm_x = nn.GroupNorm(groups, fea_dim)
        # self.prenorm_cond = nn.GroupNorm(groups // 4, cond_dim)

        self.q = nn.Sequential(
            nn.Conv2d(fea_dim, fea_dim, 3, 1, 1, bias=False, groups=fea_dim),
            nn.Conv2d(fea_dim, qkv_dim, 1, bias=True),
        )
        self.kv = nn.Sequential(
            nn.Conv2d(cond_dim, cond_dim, 3, 1, 1, bias=False, groups=cond_dim),
            nn.Conv2d(cond_dim, qkv_dim * 2, 1, bias=True),
        )
        self.nheads = nheads
        self.scale = 1 / math.sqrt(qkv_dim // nheads)

        self.attn_out = nn.Conv2d(qkv_dim, dim_out, 1, bias=True)
        self.attn_res = (
            nn.Conv2d(fea_dim, dim_out, 1, bias=True)
            if fea_dim != dim_out
            else nn.Identity()
        )

        self.ffn = nn.Sequential(
            nn.Conv2d(dim_out, dim_out * 2, 3, 1, 1, bias=False),
            nn.SiLU(),
            nn.Conv2d(dim_out * 2, dim_out, 3, 1, 1, bias=False),
            nn.Conv2d(dim_out, dim_out, 1, bias=True),
        )
        self.ffn_drop_path = DropPath(drop_prob=drop_path_prob)

    def forward(self, x, cond):
        x = self.prenorm_x(x)
        # cond = self.prenorm_cond(cond)

        q = self.q(x)
        k, v = self.kv(cond).chunk(2, dim=1)

        # q, k, v = map(lambda in_qkv: F.normalize(in_qkv, dim=1), (q, k, v))

        q = q.softmax(dim=-2)
        k = k.softmax(dim=-1)

        b, c, xf, yf = q.shape

        q, k, v = map(
            lambda in_x: rearrange(
                in_x, "b (h c) xf yf -> b h c (xf yf)", h=self.nheads
            ),
            (q, k, v),
        )
        q = q * self.scale
        # c x c attn map
        context = torch.einsum("b h d n, b h e n -> b h d e", k, v)
        # h w fused feature map
        out = torch.einsum("b h d e, b h d n -> b h e n", context, q)
        out = rearrange(
            out, "n h c (xf yf) -> n (h c) xf yf", xf=xf, yf=yf, h=self.nheads
        )

        attn_out = self.attn_out(out) + self.attn_res(x)

        # ffn
        ffn_out = self.ffn_drop_path(self.ffn(attn_out)) + attn_out
        return ffn_out


class WrappedCondInj(nn.Module):
    def __init__(
            self,
            fea_dim,
            cond_dim,
            qkv_dim,
            dim_out,
            groups=32,
            nheads=8,
            ffn_drop_path=0.2,
    ) -> None:
        super().__init__()
        self.rgb_cond_inj = CondInjection(fea_dim, cond_dim, dim_out, groups=groups)
        self.fft_cond_inj = FastAttnCondInjection(
            fea_dim,
            cond_dim,
            qkv_dim,
            dim_out,
            groups=groups,
            nheads=nheads,
            drop_path_prob=ffn_drop_path,
        )
        self.to_out = nn.Conv2d(dim_out * 2, dim_out, 1, bias=True)

    def forward(self, x, cond):
        rgb_out = self.rgb_cond_inj(x, cond)
        fft_out = self.fft_cond_inj(x, cond)

        fuse_out = torch.cat([rgb_out, fft_out], dim=1)

        out = self.to_out(fuse_out)
        return out


class ResnetBlocWithAttn(nn.Module):
    def __init__(self, dim, dim_out, cond_dim=None, noise_level_emb_dim=None,
                 norm_groups=32, dropout=0., encoder=True):
        super().__init__()
        self.encoder = encoder
        self.with_cond = exists(cond_dim)

        # 修改：ResnetBlock 的输入通道应该是 dim_out（因为 cond_inj 已经处理了通道变换）
        self.res_block = ResnetBlock(
            dim_out,
            dim_out,
            noise_level_emb_dim,
            norm_groups=norm_groups,
            dropout=dropout,
        )

        if self.with_cond:
            if encoder:
                self.cond_inj = CondInjection(
                    dim, cond_dim, hidden_dim=dim_out, groups=norm_groups
                )
            else:
                self.cond_inj = FastAttnCondInjection(
                    dim,
                    cond_dim,
                    dim,
                    dim_out,
                    groups=norm_groups,
                    nheads=8,
                    drop_path_prob=0.2,
                )

    def forward(self, x, time_emb, cond=None):
        if self.with_cond:
            # 先进行条件注入
            x = self.cond_inj(
                x, F.interpolate(cond, size=x.shape[-2:], mode="bilinear")
            )
        # 然后进行残差块处理
        x = self.res_block(x, time_emb)
        return x


def exists(x):
    return x is not None


def default(val, d):
    if exists(val):
        return val
    return d() if isfunction(d) else d


if __name__ == "__main__":
    from fvcore.nn import FlopCountAnalysis, flop_count_table

    # context to test runtime
    import contextlib
    import time


    @contextlib.contextmanager
    def time_it(t=10):
        t1 = time.time()
        yield
        t2 = time.time()
        print('total time: {}, ave time: {:.3f}s'.format((t2 - t1), (t2 - t1) / t))


    device = 'cuda:1' if torch.cuda.is_available() else 'cpu'

    net = UNetSR3(
        channel_mults=(1, 2, 2),
        pan_channel=1,
        inner_channel=32,
        norm_groups=1,
        dropout=0.2,
    ).to(device)

    x = torch.randn(1, 1, 64, 64).to(device)
    cond = torch.randn(1, 128, 64, 64).to(device)
    t = torch.LongTensor([1]).to(device)

    with torch.no_grad():
        y = net(x, t, cond)
        print(f"Output shape: {y.shape}")
        tt = 25
        with time_it(tt):
            for _ in range(tt):
                y = net(x, t, cond)

    # print(flop_count_table(FlopCountAnalysis(net, (x, t, cond))))