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
import wandb
from copy import deepcopy


class LNet(nn.Module):
    def __init__(self, n_hiddens):
        super().__init__()
        self.n_hiddens = n_hiddens

        self.conv1 = nn.Conv2d(n_hiddens * 2, n_hiddens * 4, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(n_hiddens * 4, n_hiddens * 2, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(n_hiddens * 2, n_hiddens, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(n_hiddens, n_hiddens, kernel_size=3, padding=1)

        # 残差连接
        self.residual_conv = nn.Conv2d(n_hiddens * 2, n_hiddens, kernel_size=1)
        self.dropout = nn.Dropout(p=0.3)

    def forward(self, x):
        residual = self.residual_conv(x[:, :self.n_hiddens * 2])  # 取输入的前半部分

        out = F.relu(self.conv1(x))
        out = self.dropout(out)
        out = F.relu(self.conv2(out))
        out = self.dropout(out)
        out = F.relu(self.conv3(out))
        out = self.conv4(out)

        return out + residual


class VideoDenoisingModel(pl.LightningModule):
    def __init__(self, config, autoencoder_ckpt=None):
        super().__init__()

        # Load base autoencoder from ckpt
        base_autoencoder = AutoencoderDC(
            in_channels=24,
            latent_channels=config['model']['latent_channels'],
            attention_head_dim=config['model']['attention_head_dim'],
            encoder_block_out_channels=config['model']['encoder_block_out_channels'],
            decoder_block_out_channels=config['model']['decoder_block_out_channels']
        )

        if autoencoder_ckpt is not None:
            state_dict = torch.load(autoencoder_ckpt, map_location='cpu')['state_dict']
            base_autoencoder.load_state_dict(state_dict, strict=False)

        # Encoders (not shared)
        self.encoder_gt = deepcopy(base_autoencoder.encoder)
        self.encoder_rain = deepcopy(base_autoencoder.encoder)

        # Decoders (not shared)
        self.decoder_gt = deepcopy(base_autoencoder.decoder)
        self.decoder_rain = deepcopy(base_autoencoder.decoder)

        # LNet
        self.lnet = LNet(config['model']['latent_channels'])

        # Metrics and loss
        self.psnr_metric = PeakSignalNoiseRatio()
        self.ssim_metric = StructuralSimilarityIndexMeasure()
        self.mse_loss = nn.MSELoss()

    def forward(self, gt_video, rain_video):
        latent_gt = self.encoder_gt(gt_video)
        latent_rain = self.encoder_rain(rain_video)

        # 保存原始 latent
        latent_gt_original = latent_gt

        # 下采样用于 LNet
        H, W = latent_gt.shape[2], latent_gt.shape[3]
        latent_gt_down = F.avg_pool2d(latent_gt, kernel_size=2, stride=2)
        latent_rain_down = F.avg_pool2d(latent_rain, kernel_size=2, stride=2)

        # LNet 在低分辨率空间
        combined_latent = torch.cat([latent_gt_down, latent_rain_down], dim=1)
        fused_latent = self.lnet(combined_latent)

        # 上采样回原分辨率
        fused_latent_up = F.interpolate(fused_latent, size=(H, W), mode='bilinear', align_corners=False)

        # 解码
        decoded_output = self.decoder_rain(fused_latent_up)
        decoded_gt = self.decoder_gt(latent_gt_original)  # 用原始 latent 重建

        return decoded_output, decoded_gt

    def training_step(self, batch, batch_idx):
        gt_video = batch['gt_video']
        rain_video = batch['rain_video']

        B, C, T, H, W = gt_video.shape
        gt_video = gt_video.view(B, C * T, H, W)
        rain_video = rain_video.view(B, C * T, H, W)

        output, d_gt = self(gt_video, rain_video)

        loss_rain = self.mse_loss(output, gt_video)
        loss_gt = self.mse_loss(d_gt, gt_video)
        total_loss = loss_rain + loss_gt

        psnr = self.psnr_metric(output, gt_video)
        ssim = self.ssim_metric(output, gt_video)

        #ssim_loss = 1 - ssim
        total_loss = total_loss

        self.log('train_loss', total_loss)
        self.log('train_psnr', psnr)
        self.log('train_ssim', ssim)

        return total_loss

    def validation_step(self, batch, batch_idx):
        gt_video = batch['gt_video']
        rain_video = batch['rain_video']

        B, C, T, H, W = gt_video.shape
        gt_video = gt_video.view(B, C * T, H, W)
        rain_video = rain_video.view(B, C * T, H, W)

        output, d_gt = self(gt_video, rain_video)

        loss_rain = self.mse_loss(output, gt_video)
        loss_gt = self.mse_loss(d_gt, gt_video)
        total_loss = loss_rain + loss_gt

        psnr = self.psnr_metric(output, gt_video)
        ssim = self.ssim_metric(output, gt_video)

        self.log('val_loss', total_loss,on_epoch=True, prog_bar=True)
        self.log('val_psnr', psnr,on_epoch=True, prog_bar=True)
        self.log('val_ssim', ssim,on_epoch=True, prog_bar=True)

        if batch_idx % 10 == 0:
            self.log_images(output, gt_video)

        return total_loss

    def log_images(self, output, gt_video):
        B, CxT, H, W = output.shape
        T = CxT // 3

        output_frames = output.view(B, 3, T, H, W)
        gt_frames = gt_video.view(B, 3, T, H, W)

        examples = []
        for i in range(min(5, T)):
            examples.append(wandb.Image(output_frames[0, :, i].cpu()))
            examples.append(wandb.Image(gt_frames[0, :, i].cpu()))

        self.logger.experiment.log({"examples": examples})

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=1e-4)

    def on_train_end(self):
        metrics = self.trainer.callback_metrics
        final_psnr = metrics.get('val_psnr')
        final_ssim = metrics.get('val_ssim')
        if final_psnr is not None and final_ssim is not None:
            print(f" 最终验证集指标: PSNR = {final_psnr:.4f}, SSIM = {final_ssim:.4f}")


class VideoDataModule(pl.LightningDataModule):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.save_hyperparameters()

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
    model = VideoDenoisingModel(config, autoencoder_ckpt=config['training']['checkpoint_path'])
    data_module = VideoDataModule(config)

    checkpoint_callback = pl.callbacks.ModelCheckpoint(
        monitor='val_loss',
        dirpath=config['training']['checkpoint_save_dir'],
        filename='checkpoint-{epoch:02d}-{val_loss:.2f}',
        save_top_k=1,
        mode='min',
        verbose=True
    )

    trainer = pl.Trainer(
        max_epochs=config['training']['max_epochs'],
        devices=[1],
        accelerator='gpu',
        logger=pl.loggers.WandbLogger(project="video-denoising-256", name="stage3-yuanstage1"),
        log_every_n_steps=50,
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
            'batch_size': 4,
            'max_epochs': 500,
            'gpus': [1],
            'checkpoint_path': '/home/wutong/proj/WXH/step3/checkpoints-nossim/checkpoint-epoch=195-val_loss=0.00.ckpt',
            'checkpoint_save_dir': './chchange'
        }
    }

    main(config)

