
# BiWaveDiff 视频去雨模型

本项目实现了一个基于扩散模型（BiWaveDiff）的视频去雨/去噪方法，结合双编码器结构（干净帧与雨帧）和潜在空间融合模块（LNet），实现对雨帧的恢复。

---


## 环境依赖

推荐使用 Python 3.8+ 和 PyTorch 环境：

```bash
pip install torch pytorch-lightning torchmetrics diffusers wandb
```

主要依赖：
- `pytorch_lightning`
- `torchmetrics`
- `diffusers`（用于 DC Autoencoder）
- `wandb`（日志记录）

---

## 数据集格式要求

数据集应存放在 `root_dir` 下，结构如下：

```
root_dir/
├── 001/
│   ├── gt/          # 干净帧视频文件夹
│   └── inp/        # 对应雨帧视频文件夹
├── 002/
│   ├── gt/
│   └── inp/
```

每个视频文件夹内为 `.png` 或 `.jpg` 图像序列，帧序按文件名排序。

`PairVideoDataset` 会根据 `seq_length` 和 `sample_every` 自动抽取连续帧。

---

## 模型架构

- **双编码器**：`encoder_gt`（干净帧）和 `encoder_rain`（雨帧），结构相同。
- **Diff 模块**：基于扩散的潜在空间生成器，将雨帧潜在特征转换为干净帧潜在特征。
- **LNet**：融合模块，将生成特征与雨帧特征融合后解码。
- **解码器**：`decoder_rain` 将融合后的潜在特征重建为图像。

---

## 训练模式

### 1. 仅微调扩散模块（原有模式）

```python
load_full_model=False
```
- 冻结所有编码器、解码器、LNet
- 仅训练 `diff` 模块

### 2. 全模型微调（当前默认）

```python
load_full_model=True
```
- 加载完整模型权重
- 仅冻结编码器/解码器/LNet，训练 `diff` 模块（可修改为全参数训练）

---

## 运行训练

```bash
python new.py
```

训练日志会自动上传到 [WandB](https://wandb.ai/)，项目名称为 `video-denoising-256`。

---

## 监控指标

- `train_total_loss`：总训练损失（MSE + 潜在空间 L1 损失）
- `val_loss`：验证集总损失
- `val_psnr`：验证集 PSNR
- `val_ssim`：验证集 SSIM

---

## 模型保存

模型会按 `val_loss` 最优保存为：

```
./full-model-finetune/checkpoint-epoch={epoch:02d}-val_loss={val_loss:.2f}.ckpt
```
