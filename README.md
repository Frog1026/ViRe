# ViRe

ViRe is a PyTorch project for EEG-based visual representation learning and image reconstruction. The repository contains three main experiment pipelines:

- `src/retrieval`: EEG-to-image feature retrieval.
- `src/recon_vae`: EEG-to-VAE-latent image reconstruction.
- `src/recon_sdxl`: EEG-to-SDXL/IP-Adapter image reconstruction.

The code uses PyTorch Lightning for training, OpenCLIP or VAE features as visual targets, and configuration files in `configs/` to control subjects, channels, time windows, backbones, and optimization settings.

## Project Structure

```text
ViRe/
  configs/                 # YAML experiment configs and result aggregation scripts
  models/                  # Shared EEG/backbone modules
  pytorch_ssim/            # Local SSIM module
  src/
    retrieval/             # Retrieval training pipeline
    recon_vae/             # VAE-latent reconstruction pipeline
    recon_sdxl/            # SDXL reconstruction pipeline
    recon_MF_sdxl/         # Multi-feature SDXL-related modules
```

## Environment

Python 3.8+ is recommended. Create an environment and install dependencies:

```bash
conda create -n vire python=3.10
conda activate vire
pip install -r requirements.txt
```

For GPU training, install the PyTorch build that matches your CUDA version first, then install the remaining dependencies:

```bash
# Example only; choose the correct CUDA wheel from the PyTorch website.
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## Required External Files

The scripts expect datasets and pretrained vision backbones outside this repository. With the current relative paths, place them beside `ViRe`:

```text
DeepLearning/
  ViRe/
  data/
    EEG_ViRe/
      sub-01/
        train.pt
        test.pt
      ...
      Image_feature/
  vision_backbone/
    ViT-bigG-14/
      open_clip_model.safetensors
    ViT-H-14/
      open_clip_model.safetensors
    vae/
    SDXL/
      sdxl-vae-fp16-fix/
      stable-diffusion-xl-base-1.0/
      IP-Adapter/
```

If your data or checkpoint locations differ, update `self.data_dir` in the corresponding `data_eeg.py` file and the pretrained paths in `src/recon_sdxl/_SDXL.py` or `src/recon_vae/VAE.py`.

## Configs

Main configs are stored in `configs/`:

- `baseline.yaml`: retrieval baseline.
- `baseline_ubp.yaml`: uncertainty-aware retrieval with foveated blur.
- `baseline_ubp_vae.yaml`: VAE reconstruction.
- `baseline_ubp_sdxl.yaml`: SDXL reconstruction.

Common fields:

- `data.subjects`: subject IDs such as `sub-01`.
- `data.selected_ch`: EEG channels. Set to `None` in code/config to use all channels where supported.
- `timesteps`: EEG time window.
- `vision_backbone`: visual target backbone, for example `ViT-bigG-14`.
- `models.brain.params.z_dim`: target feature dimension. Keep it consistent with the chosen visual backbone.
- `train.epoch`, `train.lr`, `train.optimizer`: training schedule.
- `save_dir`: TensorBoard logs, checkpoints, and `test_results.json` output directory.

## Run Experiments

The training files contain relative paths such as `../../configs/...`, so run each script from its own source directory.

### Retrieval

```bash
cd src/retrieval
python train.py
```

Default batch experiments are defined near the bottom of `src/retrieval/train.py`. To run a different subject, seed, time window, or backbone, edit the lists in the `if __name__ == "__main__":` block or adjust `configs/baseline_ubp.yaml`.

### VAE Reconstruction

```bash
cd src/recon_vae
python train.py
```

This pipeline predicts VAE latent features and decodes them through the local pretrained VAE under `../../vision_backbone/vae`.

### SDXL Reconstruction

```bash
cd src/recon_sdxl
python train_THINGs_remake.py
```

This pipeline uses SDXL and IP-Adapter weights under `../../vision_backbone/SDXL`. It requires a CUDA-capable GPU with enough memory for SDXL inference.

## Outputs

Training writes logs and checkpoints under `save_dir`, which defaults to `exp/`:

```text
exp/
  <experiment_name>/
    <subject>/seed<seed>/
      checkpoints/
      events.out.tfevents...
      test_results.json
```

Launch TensorBoard from the repository root or the relevant source directory:

```bash
tensorboard --logdir exp
```

## Notes

- The code currently assumes CUDA training through `Trainer(..., accelerator='cuda')`.
- Several scripts generate and cache image/text features in `../../data/EEG_ViRe/Image_feature/`.
- `train.py` files resume from `ckpt_path='last'` by default. Remove or change that value in the script if you want to start a fresh run without an existing checkpoint.
- Some comments in source files appear with mojibake encoding, but the executable code paths are plain Python.
