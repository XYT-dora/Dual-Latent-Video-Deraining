import torch.nn as nn
import torch.nn.functional as F
from pytorch_wavelets import DWTForward, DWTInverse
import torch
from ddpm1 import DDPM
from sr3_dwt import SRCNN, UNetSR3
from basicsr.utils.registry import ARCH_REGISTRY


class conv_ours_ds(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(conv_ours_ds, self).__init__()
        self.stride = stride
        self.padding = padding
        self.number_of_weights = in_channels * out_channels * kernel_size * kernel_size
        self.shape = (out_channels, in_channels, kernel_size, kernel_size)
        # self.weight = nn.Parameter(torch.rand((self.number_of_weights,1)) * 0.001, requires_grad=True)
        self.weight = nn.Parameter(torch.rand((self.shape)) * 0.001, requires_grad=True)

    def forward(self, x):
        real_weights = self.weight
        scaling_factor = torch.mean(torch.mean(torch.mean(abs(real_weights), dim=3, keepdim=True), dim=2, keepdim=True),
                                    dim=1, keepdim=True)

        scaling_factor = scaling_factor.detach()
        binary_weights_no_grad = scaling_factor * torch.sign(real_weights)
        cliped_weights = torch.clamp(real_weights, -1.0, 1.0)
        binary_weights = binary_weights_no_grad.detach() - cliped_weights.detach() + cliped_weights

        y = F.conv2d(x, binary_weights, stride=self.stride, padding=self.padding)

        return y


def uniform_quantize():
    class qfn(torch.autograd.Function):

        @staticmethod
        def forward(ctx, input):
            out = torch.sign(input)

            return out

        @staticmethod
        def backward(ctx, grad_output):
            grad_input = grad_output.clone()
            return grad_input

    return qfn().apply


class OursBinActivation(nn.Module):
    def __init__(self):
        super(OursBinActivation, self).__init__()

    def forward(self, x, itv1, itv2):
        out_forward = torch.sign(x)

        mask1 = x < -1 * (2 / itv1)
        mask2 = x < 0
        mask3 = x < (2 / itv2)

        out1 = (-1) * mask1.type(torch.float32) + (0.25 * (itv1 * itv1) * x * x + itv1 * x) * (
                1 - mask1.type(torch.float32))
        out2 = out1 * mask2.type(torch.float32) + (-0.25 * (itv2 * itv2) * x * x + itv2 * x) * (
                1 - mask2.type(torch.float32))
        out3 = out2 * mask3.type(torch.float32) + 1 * (1 - mask3.type(torch.float32))

        out = out_forward.detach() - out3.detach() + out3

        return out


class LearnableBias(nn.Module):
    def __init__(self, out_chn):
        super(LearnableBias, self).__init__()
        self.bias = nn.Parameter(torch.zeros(1, out_chn, 1, 1), requires_grad=True)

    def forward(self, x):
        out = x + self.bias.expand_as(x)
        return out


class LL_residual_blocks(nn.Module):
    def __init__(self, in_channels=12, out_channels=12):
        super(LL_residual_blocks, self).__init__()
        self.conv1 = conv_ours_ds(in_channels, in_channels, 3, 1, 1)
        self.conv2 = conv_ours_ds(in_channels, in_channels, 3, 1, 1)
        self.itv1 = nn.Parameter(torch.Tensor([1]))
        self.itv2 = nn.Parameter(torch.Tensor([1]))
        self.move0 = LearnableBias(in_channels)
        self.move1 = LearnableBias(in_channels)

        self.relu11 = nn.PReLU(out_channels)
        self.relu12 = nn.PReLU(out_channels)
        self.aq = OursBinActivation()

    def forward(self, x, z):
        binary_bias1 = self.aq(self.move0(x), self.itv1, self.itv2)
        out1 = self.conv1(binary_bias1)
        out1 = self.relu11(out1) + z

        binary_bias2 = self.aq(self.move1(out1), self.itv1, self.itv2)
        out2 = self.conv2(binary_bias2)
        out2 = self.relu12(out2) + z

        return out2


class HH_residual_blocks(nn.Module):
    def __init__(self, in_channels=12 * 3, out_channels=12 * 3):
        super(HH_residual_blocks, self).__init__()
        self.conv1 = conv_ours_ds(in_channels, in_channels, 3, 1, 1)
        self.conv2 = conv_ours_ds(in_channels, in_channels, 3, 1, 1)
        self.itv1 = nn.Parameter(torch.Tensor([2]))
        self.itv2 = nn.Parameter(torch.Tensor([2]))
        self.move0 = LearnableBias(in_channels)
        self.move1 = LearnableBias(in_channels)

        self.relu11 = nn.PReLU(out_channels)
        self.relu22 = nn.PReLU(out_channels)

        self.aq = OursBinActivation()

    def forward(self, x):
        res = x
        binary_bias1 = self.aq(self.move0(x), self.itv1, self.itv2)

        out1 = self.conv1(binary_bias1)
        out1 = self.relu11(out1)

        binary_bias2 = self.aq(self.move1(out1), self.itv1, self.itv2)
        out2 = self.conv2(binary_bias2)
        out2 = self.relu22(out2)
        return out2 + res


class Encoder_GT(nn.Module):
    def __init__(self, lms_channels, hid_channels):
        super(Encoder_GT, self).__init__()
        self.DWTForward = DWTForward(wave='db1', mode='symmetric')
        self.encoder = nn.Sequential(nn.Conv2d(lms_channels, hid_channels // 2, 3, 1, 1),
                                     nn.LeakyReLU(0.1, inplace=True),
                                     nn.Conv2d(hid_channels // 2, hid_channels, 3, 1, 1))

    def forward(self, gt):
        input = self.encoder(gt)
        input_wavelet_LL, input_wavelet_H = self.DWTForward(input)
        return input_wavelet_LL


class Body(nn.Module):
    def __init__(self, pan_channels, lms_channels, hid_channels):
        super(Body, self).__init__()
        self.n_feats = hid_channels
        self.colors = lms_channels
        self.resblocks = 4
        self.kernel_size = 3
        self.stride = 1
        self.padding = 1
        self.dialitation = 1
        self.conv_head = nn.Conv2d(pan_channels + self.colors, self.n_feats, 3, 1, 1)
        # self.scale_factor = args.scale
        self.DWTForward = DWTForward(wave='db1', mode='symmetric')
        self.DWTInverse = DWTInverse(wave='db1', mode='symmetric')
        self.body_LL_1 = LL_residual_blocks(in_channels=self.n_feats, out_channels=self.n_feats)
        self.body_LL_2 = LL_residual_blocks(in_channels=self.n_feats, out_channels=self.n_feats)
        self.body_LL_3 = LL_residual_blocks(in_channels=self.n_feats, out_channels=self.n_feats)
        self.body_LL_4 = LL_residual_blocks(in_channels=self.n_feats, out_channels=self.n_feats)
        HH_modules_body = [
            HH_residual_blocks(in_channels=self.n_feats * 3, out_channels=self.n_feats * 3) \
            for _ in range(4)]
        self.body_HH = nn.Sequential(*HH_modules_body)
        self.conv_last_h = nn.Conv2d(self.n_feats, self.colors, 3, 1, 1)
        self.relu = nn.PReLU()
        self.pixel = nn.PixelShuffle(2)
        self.parameters1 = torch.nn.Parameter(torch.FloatTensor(1, 1, 1, 1), requires_grad=True)
        self.parameters2 = torch.nn.Parameter(torch.FloatTensor(1, 1, 1, 1), requires_grad=True)
        self.parameters3 = torch.nn.Parameter(torch.FloatTensor(1, 1, 1, 1), requires_grad=True)
        self.parameters4 = torch.nn.Parameter(torch.FloatTensor(1, 1, 1, 1), requires_grad=True)
        self.parameters5 = torch.nn.Parameter(torch.FloatTensor(1, 1, 1, 1), requires_grad=True)
        self.parameters1.data.fill_(1 / 5)
        self.parameters2.data.fill_(1 / 5)
        self.parameters3.data.fill_(1 / 5)
        self.parameters4.data.fill_(1 / 5)
        self.parameters5.data.fill_(1 / 5)

    def forward(self, lms, pan, z):
        input = self.conv_head(torch.cat((lms, pan), dim=1))
        input_wavelet_LL, input_wavelet_H = self.DWTForward(input)

        b, c, n, h, w = input_wavelet_H[0].shape
        input_wavelet_H = input_wavelet_H[0].view(b, -1, h, w)

        res_wavelet_H = input_wavelet_H

        input_wavelet_LL_1 = self.body_LL_1(input_wavelet_LL, z)
        input_wavelet_LL_2 = self.body_LL_2(input_wavelet_LL_1, z)

        input_wavelet_LL_3 = self.body_LL_3(input_wavelet_LL_2, z)
        input_wavelet_LL_4 = self.body_LL_4(input_wavelet_LL_3, z)

        input_wavelet_LL_final = self.parameters1 * input_wavelet_LL + self.parameters2 * input_wavelet_LL_1 + self.parameters3 * input_wavelet_LL_2 + self.parameters4 * input_wavelet_LL_3 + self.parameters5 * input_wavelet_LL_4
        out_LL = input_wavelet_LL_final

        for i in range(4):
            input_wavelet_H = self.body_HH[i](input_wavelet_H)

        out_H = input_wavelet_H + res_wavelet_H
        out_H = out_H.view(b, c, n, h, w)
        out = self.DWTInverse((out_LL, [out_H]))
        out = self.conv_last_h(out)
        return out


class MS2PAN(nn.Module):
    def __init__(self, panch: int = 1, msch: int = 8, dim: int = 32):
        super().__init__()
        _Net = [nn.Linear(msch, dim),
                nn.LeakyReLU(0.1, inplace=True),
                nn.Linear(dim, dim),
                nn.LeakyReLU(0.1, inplace=True),
                nn.Linear(dim, panch), ]
        self.Net = nn.Sequential(*_Net)
        self.conv = nn.Conv2d(panch, dim, 3, 1, 1)
        self.DWTForward = DWTForward(wave='db1', mode='symmetric')

    def forward(self, pan, ms):
        pan_hat = self.Net(ms.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        pan = self.conv(pan - pan_hat)
        panl, _ = self.DWTForward(pan)
        return panl


class DM_arch(nn.Module):
    def __init__(self, num_feat=64, n_denoise_res=1, linear_start=0.1, linear_end=0.99, timesteps=4):
        super().__init__()
        self.num_feat = num_feat

        self.denoise = UNetSR3(
            pan_channel=num_feat,  # 输入通道: 64
            inner_channel=num_feat,  # 内部通道: 64
            condition_channels=num_feat*2,  # 条件通道: 64
            norm_groups=32,
            channel_mults=[1, 2, 2],
            dropout=0.2
        )


        self.diffusion = DDPM(
            denoise=self.denoise,
            input_channels=num_feat,  # 输入图像通道: 64
            condition_channels=num_feat*2,  # 条件通道: 64
            timesteps=timesteps,
            linear_start=linear_start,
            linear_end=linear_end
        )

    def forward(self, x, c):
        """
        修改输入:
          x: 输入图像 [b, 64, 32, 32] (训练时为GT，推理时为None)
          c: 条件 [b, 128, 32, 32]
        """
        if self.training:
            if x is None:
                raise ValueError("训练模式下x不能为None")

            # 训练时：使用x作为扩散过程的输入
            IPR,_= self.diffusion(x=x, c=c, training=True)
            return IPR
        else:
            # 推理时：x为None，从噪声开始生成
            IPR = self.diffusion(x=None, c=c, training=False)
            return IPR


class BiWaveDiffS1(nn.Module):
    def __init__(self, pan_channels, lms_channels, hid_channels):
        super(BiWaveDiffS1, self).__init__()
        self.LE = Encoder_GT(lms_channels, hid_channels)
        self.net = Body(pan_channels, lms_channels, hid_channels)

    def forward(self, lms, ms, pan, gt):
        z = self.LE(gt)
        out = self.net(lms, pan, z)
        return out + lms


class BiWaveDiffS2(nn.Module):
    def __init__(self, hid_channels, n_denoise_res=1, linear_start=0.1, linear_end=0.99, timesteps=50):
        super(BiWaveDiffS2, self).__init__()
        self.DM = DM_arch(
            num_feat=hid_channels,
            n_denoise_res=n_denoise_res,
            linear_start=linear_start,
            linear_end=linear_end,
            timesteps=timesteps
        )

    def forward(self, x, c):
        # input = F.interpolate(input, scale_factor=self.scale_factor, mode='bicubic', align_corners=False)
        if self.training:
            z = self.DM(x=x, c=c)
            return z
        else:
            z_hat = self.DM(x=None, c=c)
            return z_hat
