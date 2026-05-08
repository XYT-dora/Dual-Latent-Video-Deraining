import os
import torch
import torch.nn as nn
import pytorch_lightning as pl
import torch.nn.functional as F
import torchmetrics
from torchmetrics import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torch.utils.data import DataLoader
from dataset1 import PairVideoDataset
from diffusers import AutoencoderDC
from copy import deepcopy
import wandb
from BiWaveDiff1 import BiWaveDiffS2

class BiWaveLDI(nn.Module):
    def __init__(self, n_hiddens):
        super().__init__()
        self.biwave = BiWaveDiffS2(
            hid_channels=n_hiddens,
            n_denoise_res=2,
            linear_start=0.1,
            linear_end=0.99,
            timesteps=50
        )

    def forward(self, x, condition):

        if self.training:
            # 训练时：x 作为目标，condition 作为条件
            pred = self.biwave(x=x, c=condition)
            return pred
        else:
            # 推理时：从噪声生成，condition 作为条件
            generated = self.biwave(x=None, c=condition)
            return generated


class LNet(nn.Module):
    def __init__(self, n_hiddens):
        super().__init__()
        self.n_hiddens = n_hiddens

        self.conv1 = nn.Conv2d(n_hiddens * 2, n_hiddens * 4, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(n_hiddens * 4, n_hiddens * 2, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(n_hiddens * 2, n_hiddens, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(n_hiddens, n_hiddens, kernel_size=3, padding=1)

        self.residual_conv = nn.Conv2d(n_hiddens * 2, n_hiddens, kernel_size=1)
        self.dropout = nn.Dropout(p=0.3)

    def forward(self, x):
        residual = self.residual_conv(x[:, :self.n_hiddens * 2])
        out = F.relu(self.conv1(x))
        out = self.dropout(out)
        out = F.relu(self.conv2(out))
        out = self.dropout(out)
        out = F.relu(self.conv3(out))
        out = self.conv4(out)
        return out + residual


class VideoModel(pl.LightningModule):
    def __init__(self, config, autoencoder_ckpt=None, load_full_model=False):
        super().__init__()
        self.config = config
        self.load_full_model = load_full_model  # 新增参数
        base_autoencoder = AutoencoderDC(
            in_channels=24,
            latent_channels=config['model']['latent_channels'],
            attention_head_dim=config['model']['attention_head_dim'],
            encoder_block_out_channels=config['model']['encoder_block_out_channels'],
            decoder_block_out_channels=config['model']['decoder_block_out_channels']
        )

        self.encoder_gt = deepcopy(base_autoencoder.encoder)
        self.encoder_rain = deepcopy(base_autoencoder.encoder)
        self.encoder_rain2 = deepcopy(base_autoencoder.encoder)
        self.decoder_gt = deepcopy(base_autoencoder.decoder)
        self.decoder_rain = deepcopy(base_autoencoder.decoder)
        self.lnet = LNet(config['model']['latent_channels'])
        self.diff = BiWaveLDI(config['model']['latent_channels'])

        if autoencoder_ckpt is not None:
            print(f"\n加载checkpoint: {autoencoder_ckpt}")
            checkpoint = torch.load(autoencoder_ckpt, map_location='cpu')

            if 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            else:
                state_dict = checkpoint

            if load_full_model:
                #完整加载所有参数（包括优化器状态等）
                missing_keys, unexpected_keys = self.load_state_dict(state_dict, strict=False)
                if missing_keys:
                    print(f"前10个missing keys: {missing_keys[:10]}")
                print(f"Unexpected keys: {len(unexpected_keys)}")
                if unexpected_keys:
                    print(f"前10个unexpected keys: {unexpected_keys[:10]}")
        else:
            print("未提供checkpoint，使用随机初始化")

        if load_full_model:
            for param in self.encoder_gt.parameters():
                param.requires_grad = False
            for param in self.encoder_rain.parameters():
                param.requires_grad = False
            for param in self.decoder_gt.parameters():
                param.requires_grad = False
            for param in self.decoder_rain.parameters():
                param.requires_grad = False
            for param in self.lnet.parameters():
                param.requires_grad = False
            for param in self.diff.parameters():
                param.requires_grad = True

            # 设置训练模式
            self.encoder_gt.eval()
            self.encoder_rain.eval()
            self.decoder_gt.eval()
            self.decoder_rain.eval()
            self.lnet.eval()
            self.diff.train()

        print("\n=== 训练状态 ===")
        print(
            f"encoder_gt: {'可训练' if any(p.requires_grad for p in self.encoder_gt.parameters()) else '冻结'}，模式: {'train' if self.encoder_gt.training else 'eval'}")
        print(
            f"encoder_rain: {'可训练' if any(p.requires_grad for p in self.encoder_rain.parameters()) else '冻结'}，模式: {'train' if self.encoder_rain.training else 'eval'}")
        print(
            f"decoder_gt: {'可训练' if any(p.requires_grad for p in self.decoder_gt.parameters()) else '冻结'}，模式: {'train' if self.decoder_gt.training else 'eval'}")
        print(
            f"decoder_rain: {'可训练' if any(p.requires_grad for p in self.decoder_rain.parameters()) else '冻结'}，模式: {'train' if self.decoder_rain.training else 'eval'}")
        print(
            f"lnet: {'可训练' if any(p.requires_grad for p in self.lnet.parameters()) else '冻结'}，模式: {'train' if self.lnet.training else 'eval'}")
        print(
            f"diff: {'可训练' if any(p.requires_grad for p in self.diff.parameters()) else '冻结'}，模式: {'train' if self.diff.training else 'eval'}")
        print("=" * 60 + "\n")

        # Metrics
        self.psnr_metric = PeakSignalNoiseRatio()
        self.ssim_metric = StructuralSimilarityIndexMeasure()
        self.mse_loss = nn.MSELoss()
        self.validation_step_outputs = []

    def forward(self, latent_gt, latent_rain):
        if self.training:
            fused_latent = self.diff(latent_gt, latent_rain)
            return fused_latent
        else:
            fused_latent = self.diff(None, latent_rain)  # 从噪声生成
            return fused_latent

    def training_step(self, batch, batch_idx):
        gt_video = batch['gt_video']
        rain_video = batch['rain_video']

        B, C, T, H, W = gt_video.shape
        gt_video = gt_video.view(B, C * T, H, W)  # [B, 24, H, W]
        rain_video = rain_video.view(B, C * T, H, W)  # [B, 24, H, W]

        # 编码（根据训练模式决定是否计算梯度）
        if self.load_full_model:
            # 全模型训练模式，encoder也需要梯度
            latent_gt = self.encoder_gt(gt_video)
            latent_rain = self.encoder_rain(rain_video)
        else:
            # 原有模式，encoder不计算梯度
            with torch.no_grad():
                latent_gt = self.encoder_gt(gt_video)
                latent_rain = self.encoder_rain(rain_video)

        combined_latent = torch.cat([latent_gt, latent_rain], dim=1)

        # 前向传播
        generated_latent = self(latent_gt, combined_latent)

        fused_latent = torch.cat([generated_latent, latent_rain], dim=1)
        output=self.lnet(fused_latent)

        out = self.decoder_rain(output)
        # 重构损失
        diff_loss = F.l1_loss(generated_latent, latent_gt)


        train_loss = self.mse_loss(out, gt_video)

        total_loss = train_loss + diff_loss

        self.log('train_total_loss', total_loss)

        return total_loss

    def validation_step(self, batch, batch_idx):
        gt_video = batch['gt_video']
        rain_video = batch['rain_video']

        B, C, T, H, W = gt_video.shape
        gt_video = gt_video.view(B, C * T, H, W)
        rain_video = rain_video.view(B, C * T, H, W)

        # 编码（验证时统一不计算梯度）
        with torch.no_grad():
            latent_gt = self.encoder_gt(gt_video)
            latent_rain = self.encoder_rain(rain_video)

        combined_latent = torch.cat([latent_gt, latent_rain], dim=1)

        # 生成归一化残差
        generated_latent = self(latent_gt, combined_latent)

        combined_latent1 = torch.cat([generated_latent, latent_rain], dim=1)
        fused_latent = self.lnet(combined_latent1)

        output = self.decoder_rain(fused_latent)

        psnr = self.psnr_metric(output, gt_video)
        ssim = self.ssim_metric(output, gt_video)
        diff_loss = F.l1_loss(generated_latent, latent_gt)
        train_loss = self.mse_loss(output, gt_video)
        total_loss= train_loss + diff_loss
        self.log('val_psnr', psnr, on_epoch=True, prog_bar=True)
        self.log('val_ssim', ssim, on_epoch=True, prog_bar=True)
        self.log('val_loss', total_loss, on_epoch=True, prog_bar=True)

        with torch.no_grad():
            # 测试LNet
            combined = torch.cat([latent_gt, latent_rain], dim=1)
            fused = self.lnet(combined)
            output_with_lnet = self.decoder_rain(fused)
            psnr_with_lnet = self.psnr_metric(output_with_lnet, gt_video)
            print(f"LNet PSNR: {psnr_with_lnet:.2f} dB")

            # 对比：直接用rain latent解码
            print(f"Rain直接解码PSNR: {psnr:.2f} dB")

        return total_loss

    def on_validation_epoch_end(self):
        if self.validation_step_outputs:
            avg_loss = torch.stack([x['loss'] for x in self.validation_step_outputs]).mean()
            avg_psnr = torch.stack([x['psnr'] for x in self.validation_step_outputs]).mean()
            avg_ssim = torch.stack([x['ssim'] for x in self.validation_step_outputs]).mean()

            print(f"\n{'=' * 60}")
            print(f"Epoch {self.current_epoch} Validation Results:")
            print(f"  Average Loss:  {avg_loss:.6f}")
            print(f"  Average PSNR:  {avg_psnr:.2f} dB")
            print(f"  Average SSIM:  {avg_ssim:.6f}")
            print(f"{'=' * 60}\n")

            self.validation_step_outputs.clear()

    def log_images(self, output, gt_video):
        B, CxT, H, W = output.shape
        T = CxT // 3

        output_frames = output.view(B, 3, T, H, W)
        gt_frames = gt_video.view(B, 3, T, H, W)

        examples = []
        for i in range(min(5, T)):
            examples.append(wandb.Image(output_frames[0, :, i].cpu()))
            examples.append(wandb.Image(gt_frames[0, :, i].cpu()))

        if self.logger:
            self.logger.experiment.log({"examples": examples})

    def configure_optimizers(self):
        if self.load_full_model:
            all_params = list(self.encoder_gt.parameters()) + \
                         list(self.encoder_rain.parameters()) + \
                         list(self.decoder_gt.parameters()) + \
                         list(self.decoder_rain.parameters()) + \
                         list(self.lnet.parameters()) + \
                         list(self.diff.parameters())
            optimizer = torch.optim.AdamW(
                all_params,
                lr=1e-4,  # 可以调整学习率
                weight_decay=0.01
            )
        else:
            # 原有模式：只优化diff模块
            optimizer = torch.optim.AdamW(
                self.diff.parameters(),
                lr=1e-4,
                weight_decay=0.01
            )

        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[
                torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=20),
                torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=480)
            ],
            milestones=[20]
        )

        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'interval': 'epoch',
                'frequency': 1
            }
        }


class VideoData(pl.LightningDataModule):
    def __init__(self, config):
        super().__init__()
        self.config = config

    def setup(self, stage=None):
        if stage in ('fit', None):
            self.train_ds = PairVideoDataset(
                root_dir=self.config['data']['root_dir'],
                config=self.config,
                split='train'
            )
            self.val_ds = PairVideoDataset(
                root_dir=self.config['data']['root_dir'],
                config=self.config,
                split='val'
            )

    def train_dataloader(self):
        return DataLoader(
            self.train_ds,
            batch_size=self.config['training']['batch_size'],
            shuffle=True,
            num_workers=self.config['data']['num_workers'],
            persistent_workers=True,
            pin_memory=True
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_ds,
            batch_size=self.config['training']['batch_size'],
            num_workers=self.config['data']['num_workers'],
            persistent_workers=True,
            pin_memory=True
        )


def main(config):
    # 全模型训练模式：加载checkpoint并训练所有模块
    model = VideoModel(
        config,
        autoencoder_ckpt=config['training']['checkpoint_path'],
        load_full_model=True  # 设置为True，加载所有参数并全部可训练
    )

    data_module = VideoData(config)

    checkpoint_callback = pl.callbacks.ModelCheckpoint(
        monitor='val_loss',
        dirpath=config['training']['checkpoint_save_dir'],
        filename='checkpoint-{epoch:02d}-{val_loss:.2f}',
        save_top_k=1,
        mode='min',
        verbose=False
    )

    trainer = pl.Trainer(
        max_epochs=200,
        devices=[0],
        accelerator='gpu',
        logger=pl.loggers.WandbLogger(
            project="video-denoising-256",
            name="full-model-finetune"  # 修改项目名称便于区分
        ),
        log_every_n_steps=10,
        callbacks=[checkpoint_callback]
    )

    trainer.fit(model, data_module)


if __name__ == '__main__':
    config = {
        'data': {
            'root_dir': '/home/wutong/proj/WXH/step3/Comprehensive Night-Haze Dataset/Comprehensive Night-Rain with Veiling Dataset',
            'seq_length': 8,
            'sample_every': 1,
            'img_size': 256,
            'split_ratio': 0.9,
            'num_workers': 2
        },
        'model': {
            'latent_channels': 64,
            'attention_head_dim': 32,
            'encoder_block_out_channels': (128, 256, 512),
            'decoder_block_out_channels': (128, 256, 512)
        },
        'training': {
            'batch_size': 2,
            'max_epochs': 200,
            'gpus': [0],
            'checkpoint_path': '/home/wutong/proj/WXH/step3/test-loading9/checkpoint-epoch=199-val_loss=0.64.ckpt',
            'checkpoint_save_dir': './full-model-finetune'  
        }
    }

    main(config)