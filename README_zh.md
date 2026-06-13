# ViRe 检索任务

ViRe 是一个基于 PyTorch Lightning 的 EEG 到图像特征检索项目。目前已经整理并记录的流程有两个：

- `src/retrieval`：标准 EEG 到图像特征检索。
- `src/retrieval_GX`：GX 检索变体，额外带有融合/head 配置。

图像重建相关流程还在整理中，后续再补文档。英文版见 [README.md](README.md)。

## 项目结构

```text
ViRe/
  configs/
    baseline_ubp.yaml       # 标准 retrieval 默认配置
    baseline_ubp_GX.yaml    # GX retrieval 默认配置
  data/
    EEG_ViRe_1202_cov_norm/ # EEG 数据
    Image_feature/          # 缓存后的图像特征
    images_set/             # 用于生成图像特征的图片
  models/                   # 共享模型模块
  src/
    retrieval/
      train.py
      data_eeg.py
      eeg_backbone.py
      utils.py
    retrieval_GX/
      train.py
      data_eeg.py
      eeg_backbone.py
      utils.py
```

## 环境

创建环境并安装依赖：

```bash
conda create -n vire python=3.10
conda activate vire
pip install -r requirements.txt
```

如果默认安装的 PyTorch 不适合你的 CUDA 版本，请单独安装匹配 GPU/CUDA 的 PyTorch。

## 必需文件

两个检索流程都默认从项目根目录读取数据和视觉模型权重：

```text
ViRe/
  data/
    EEG_ViRe_1202_cov_norm/
      sub-01/
        train.pt
        test.pt
      ...
    Image_feature/
    images_set/
  vision_backbone/
    ViT-H-14/
      open_clip_model.safetensors
```

如果你的路径不同，请修改对应目录下的 `data_eeg.py` 里的 `self.data_dir`，以及生成图像特征时使用的视觉模型路径。

## 标准 Retrieval

默认配置文件：`configs/baseline_ubp.yaml`

当前默认参数：

```yaml
eeg_backbone: Ours
vision_backbone: ViT-H-14
seed: 0
alpha: 0.05
timesteps: [25, 250]
data:
  subjects: [sub-01]
models:
  brain:
    params:
      z_dim: 1024
train:
  scheduler: cosine
  min_lr: 1e-6
```

从项目根目录运行：

```bash
python src/retrieval/train.py
```

命令行覆盖示例：

```bash
python src/retrieval/train.py --eeg-backbone OursResidualBranchV2 --seed 1 --subject sub-02
```

```bash
python src/retrieval/train.py --start-time 25 --end-time 250 --alpha 0.05
```

支持的参数：

```text
--config
--eeg-backbone
--vision-backbone
--z-dim
--subject
--sub
--seed
--alpha
--start-time
--end-time
--info
```

## GX Retrieval

默认配置文件：`configs/baseline_ubp_GX.yaml`

当前默认参数：

```yaml
eeg_backbone: Ours_GX
vision_backbone: ViT-H-14
seed: 0
timesteps: [0, 300]
data:
  subjects: [sub-01]
models:
  brain:
    params:
      z_dim: 1024
      nhead: [1024, 1, 0, 0]
train:
  scheduler: cosine
  min_lr: 1e-6
```

从项目根目录运行：

```bash
python src/retrieval_GX/train.py
```

命令行覆盖示例：

```bash
python src/retrieval_GX/train.py --seed 1 --subject sub-02 --nhead 1024 1 0 0
```

```bash
python src/retrieval_GX/train.py --start-time 0 --end-time 300 --save-dir exp_gx
```

支持的参数：

```text
--config
--eeg-backbone
--vision-backbone
--z-dim
--subject
--sub
--seed
--start-time
--end-time
--nhead N0 N1 N2 N3
--info
--save-dir
```

## 多随机种子运行

PowerShell 示例，运行 seed `0` 到 `5`：

```powershell
foreach ($seed in 0,1,2,3,4,5) {
    & E:\DeepLearning\miniconda3\envs\brain\python.exe src/retrieval/train.py --seed $seed --info "-ubp0.05-[25,250]-seed$seed"
}
```

GX 示例：

```powershell
foreach ($seed in 0,1,2,3,4,5) {
    & E:\DeepLearning\miniconda3\envs\brain\python.exe src/retrieval_GX/train.py --seed $seed --info "-ubp-gx-seed$seed"
}
```

## 输出

训练日志、checkpoint、复制的配置文件和测试结果会写到 `save_dir` 下，默认是 `exp/`：

```text
exp/
  <experiment_name>/
    <subject>/seed<seed>/
      checkpoints/
      baseline_ubp.yaml
      hparams.yaml
      test_results.json
      events.out.tfevents...
```

从项目根目录启动 TensorBoard：

```bash
tensorboard --logdir exp
```

## 本地运行注意事项

- 当前检索脚本默认使用 CUDA 训练。
- Windows 本地运行时，不建议使用服务器级别的超大 `num_workers`。
- `triton not found; flop counting will not work for triton kernels` 通常只是提示，不影响训练。
- `train.py` 默认会从 `ckpt_path='last'` 恢复。如果想从头训练，请改实验名/info，或删除旧 checkpoint。
