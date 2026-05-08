import os
import numpy as np
import random
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torchvision.transforms.functional as TF
from PIL import Image
from sklearn.model_selection import train_test_split
import pytorch_lightning as pl
from natsort import natsorted


class PairVideoDataset(Dataset):
    def __init__(self, root_dir, config, split='train'):
        self.root_dir = root_dir
        self.split = split
        self.seq_length = config['data']['seq_length']
        self.sample_every = config['data']['sample_every']
        self.img_size = config['data']['img_size']
        self.video_names = self._prepare_video_names(config)

        if len(self.video_names) > 0:
            self._validate_sample(0)

        # 统一 resize 的验证集 transform
        self.val_transform = transforms.Compose([
            transforms.Resize((self.img_size, self.img_size)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])

    def _prepare_video_names(self, config):
        # 视频目录直接就是 root_dir 下的各个编号文件夹
        if not os.path.exists(self.root_dir):
            raise FileNotFoundError(f"Root directory not found: {self.root_dir}")

        # 获取所有视频文件夹（如001,002等）
        all_videos = [d for d in os.listdir(self.root_dir)
                      if os.path.isdir(os.path.join(self.root_dir, d))]

        if len(all_videos) == 0:
            raise RuntimeError(f"No video directories found in {self.root_dir}")

        # 验证每个视频文件夹是否包含gt和inp子文件夹
        valid_videos = []
        for video in all_videos:
            video_path = os.path.join(self.root_dir, video)
            gt_path = os.path.join(video_path, 'gt')
            inp_path = os.path.join(video_path, 'inp')
            if os.path.isdir(gt_path) and os.path.isdir(inp_path):
                valid_videos.append(video)

        if len(valid_videos) == 0:
            raise RuntimeError(f"No valid videos with gt and inp folders found in {self.root_dir}")

        # 分割训练集和验证集
        train_names, val_names = train_test_split(
            valid_videos,
            test_size=1 - config['data']['split_ratio'],
            random_state=config['data'].get('seed', 42)
        )
        return train_names if self.split == 'train' else val_names

    def _validate_sample(self, idx):
        video_name = self.video_names[idx]
        rain_dir = os.path.join(self.root_dir, video_name, 'inp')
        gt_dir = os.path.join(self.root_dir, video_name, 'gt')

        if not os.path.isdir(rain_dir):
            raise NotADirectoryError(f"Rain frames directory missing: {rain_dir}")
        if not os.path.isdir(gt_dir):
            raise NotADirectoryError(f"GT frames directory missing: {gt_dir}")

        rain_frames = natsorted([f for f in os.listdir(rain_dir) if f.endswith('.jpg')])
        gt_frames = natsorted([f for f in os.listdir(gt_dir) if f.endswith('.jpg')])

        if len(rain_frames) != len(gt_frames):
            raise ValueError(
                f"Frame count mismatch in {video_name}: "
                f"rain({len(rain_frames)}) vs gt({len(gt_frames)})"
            )

        for rf, gf in zip(rain_frames, gt_frames):
            r_num = ''.join(filter(str.isdigit, rf.split('.')[0]))
            g_num = ''.join(filter(str.isdigit, gf.split('.')[0]))
            if r_num != g_num:
                raise ValueError(
                    f"Frame number mismatch in {video_name}: "
                    f"rain frame {rf} vs gt frame {gf}"
                )

    def __len__(self):
        return len(self.video_names)

    def __getitem__(self, idx):
        video_name = self.video_names[idx]
        rain_dir = os.path.join(self.root_dir, video_name, 'inp')
        gt_dir = os.path.join(self.root_dir, video_name, 'gt')

        rain_frames = natsorted([f for f in os.listdir(rain_dir) if f.endswith('.jpg')])
        gt_frames = natsorted([f for f in os.listdir(gt_dir) if f.endswith('.jpg')])

        total_frames = len(rain_frames)
        if total_frames < self.seq_length * self.sample_every:
            raise ValueError(
                f"Video {video_name} has only {total_frames} frames, "
                f"but required sequence length is {self.seq_length} "
                f"with stride {self.sample_every}"
            )

        if self.split == 'train':
            max_start = total_frames - self.seq_length * self.sample_every
            start_idx = np.random.randint(0, max_start + 1)
        else:
            max_start = total_frames - self.seq_length * self.sample_every
            start_idx = max_start // 2

        indices = range(start_idx, start_idx + self.seq_length * self.sample_every, self.sample_every)

        rain_imgs, gt_imgs = [], []
        for i in indices:
            rain_path = os.path.join(rain_dir, rain_frames[i])
            gt_path = os.path.join(gt_dir, gt_frames[i])
            rain_img = Image.open(rain_path).convert('RGB')
            gt_img = Image.open(gt_path).convert('RGB')
            rain_imgs.append(rain_img)
            gt_imgs.append(gt_img)

        if self.split == 'train':
            rain_video = [self._apply_train_transform(img) for img in rain_imgs]
            gt_video = [self._apply_train_transform(img) for img in gt_imgs]
        else:
            rain_video = [self.val_transform(img) for img in rain_imgs]
            gt_video = [self.val_transform(img) for img in gt_imgs]

        rain_video = torch.stack(rain_video, dim=1)
        gt_video = torch.stack(gt_video, dim=1)

        return {
            'rain_video': rain_video,
            'gt_video': gt_video
        }

    def _apply_train_transform(self, img):
        img = TF.resize(img, (self.img_size, self.img_size))
        if random.random() < 0.5:
            img = TF.hflip(img)
        img = TF.to_tensor(img)
        img = TF.normalize(img, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        return img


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