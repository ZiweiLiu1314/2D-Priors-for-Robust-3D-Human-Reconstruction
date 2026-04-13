## Potential of 2D Priors for Improving Robustness of Ill-Posed 3D Reconstruction

This repository contains code for the experiments of our project for EPFL CS 503 Visual Intelligence. 

In this project we focus on the problem of comprehensive
human full-body mesh reconstruction from a single image,
which is assumed to be taken in daily settings. We tackle the problem of lack of information and corruption by integrating different 2D priors into the workflow to
enhance the robustness of 3D generative models. In other words, we enhance 3D generative performance by leveraging pretrained 2D priors, and investigate different integration techniques for best performance. 

<p align="center" width="100%">
    <img width="60%" src="img/multimodel.png">
</p>

## Contents
- [Potential of 2D Priors for Improving Robustness of Ill-Posed 3D Reconstruction](#potential-of-2d-priors-for-improving-robustness-of-ill-posed-3d-reconstruction)
- [Contents](#contents)
  - [0. Work done](#0-work-done)
  - [1. Environment Configuration](#1-environment-configuration)
  - [Reproducibility](#reproducibility)
  - [Training and testing](#training-and-testing)
  - [Code](#code)
  - [Data Augmentation](#data-augmentation)
- [Acknowledgements](#acknowledgements)

### 0. Work done 

* Environment Configuration 
- [x] For rendering `THuman2.0` data with [JIFF](https://github.com/yukangcao/JIFF) code 
- [x] For training [PIFu](https://github.com/shunsukesaito/PIFu)
- [x] For data augmentation through commom corruptions 
* Data Preprocessing 
- [x] `THuman2.0` data rendering 
- [x] Data augmentation through commom corruptions 
* Model Training and testing
- [x] Testing PIFu on augmented data
- [x] Test-time adaptation of PIFu on the augmented data
- [x] Post-training refinement with CLIP semantic loss
- [ ] Multimodal post-training refinework with CLIP semantic loss and DPT depth loss (planned, not yet implemented) 

### 1. Environment Configuration

**Quick Setup (Recommended)**:

```bash
# Create and activate environment
conda create -n pifu python=3.8
conda activate pifu

# Install from requirements.txt (all dependencies included)
pip install -r requirements.txt
```

**Alternative: Using conda environment file**:

```bash
conda env create -f environment.yml
conda activate pifu
```

**Manual PyTorch Installation** (if needed for your CUDA version):

```bash
# For CUDA 11.7
pip install torch==1.13.0 torchvision==0.14.0 torchaudio==0.13.0 --index-url https://download.pytorch.org/whl/cu117

# For CPU only
pip install torch==1.13.0 torchvision==0.14.0 torchaudio==0.13.0 --index-url https://download.pytorch.org/whl/cpu

# Then install remaining packages
pip install -r requirements.txt
```

**System-level Dependencies**:

- **Ubuntu/Debian**: `sudo apt-get install freeglut3-dev` (for PyOpenGL)
- **macOS**: May need `brew install freeglut` (optional, for advanced rendering)

**Optional Packages**:

The following packages are included in `requirements.txt` but are optional depending on your use case:
- **pytorch3d** (>=0.7.2): Only needed if using advanced 3D geometry operations not in current codebase
- **pytorch-msssim** (>=0.2.1): Only needed if computing MS-SSIM loss metrics

To skip these during installation:
```bash
pip install -r requirements.txt --ignore-installed pytorch3d pytorch-msssim
```

**Troubleshooting**:

- If `rembg` fails to install, try: `pip install rembg[gpu] --no-deps && pip install onnxruntime retinaface`
- If marching cubes fails, ensure `scikit-image>=0.19` is installed
- For CUDA mismatch errors, verify PyTorch matches your system's CUDA version

### Reproducibility

This codebase is designed for reproducible experiments. The following measures are in place:

**Random Seed Management**:
- All training and evaluation scripts (`train_shape.py`, `train_tta.py`, `train_color.py`, `eval.py`, `clip_loss_tta.py`) automatically set random seeds to **1991** at startup
- Seeds are set for Python's `random`, NumPy, PyTorch, and CUDA
- For deterministic CUDA operations, `torch.backends.cudnn.deterministic=True` and `benchmark=False`
- See `lib/reproducibility.py` for the seed initialization function

**To Ensure Reproducibility**:
1. Use the same Python version (3.8)
2. Install exact dependency versions from `requirements.txt`
3. Run scripts without modifying random seed values
4. Use the same GPU device (or CPU) for all runs
5. Note that CUDA determinism may reduce performance slightly

**Known Limitations**:
- Multi-GPU training may have non-deterministic behavior due to CUDA synchronization
- Some operations in external libraries (NumPy, PyTorch) may not be fully deterministic even with seeds set
- Results may differ across different PyTorch/CUDA versions despite identical seeds

### Training and testing 

1. Test time adaptation on Vanilla PIFu

Test time adaptation on vanilla PIFu using the corrupted data to enhance the model's robustness. 

Finetuning for 5 epochs: 
```
python -m apps.train_tta --dataroot <path/to/the/dataset>  --checkpoints_path ./tta_baseline_5_sample --load_netG_checkpoint_path <path/to/PIFu/net_G> vanilla-baseline/netG_epoch_10  --batch_size 16 --tta_adapt_sample 5 --num_epoch 5
```

2. Training the model with only CLIP 

Training the model with self-supervised refinement of the texture network using CLIP (semantic prior) loss. 

Training for 5 epochs from fresh: 
```
python -m apps.train_shape --dataroot <path/to/the/dataset>  --checkpoints_path ./primser --batch_size 16 --mlp_dim 258 1024 512 256 128 1  --freeze_encoder True --feature_fusion prismer --load_netG_checkpoint_path <path/to/PIFu/net_G> --num_epoch 5 --name prismer --use_clip_encoder True
```

3. Training the baseline geometric network

Training the baseline geometric network using the augmented data. 

Training for 10 epochs from fresh: 
```
python -m apps.train_shape --dataroot <path/to/the/dataset>  --checkpoints_path ./baseline_G --batch_size 16  --gpu_ids "0,1" --num_epoch 10
```

Continuing training for 30 epochs: 
```
CUDA_VISIBLE_DEVICES=0 python -m apps.train_shape --dataroot <path/to/the/dataset>  --checkpoints_path ./baseline_G --batch_size 16   --num_epoch 30 --pin_memory --continue_train --resume_epoch 9 --checkpoints_path ./baseline_G --name vanilla-baseline
```

4. Training the baseline geometric network with CLIP 

Training the baseline geometric network with self-supervised refinement of the texture network using CLIP loss. 

Training for 5 epochs from fresh: 
```
python -m apps.train_shape --dataroot <path/to/the/dataset>  --checkpoints_path ./baseline_clip_G --batch_size 16  --num_epoch 5 --name clip_baseline --feature_fusion add --learning_rate 0.001 --use_clip_encoder True
```

Continuing training for 5 epochs:
```
python -m apps.train_shape --dataroot <path/to/the/dataset>  --checkpoints_path ./baseline_clip_G --batch_size 16  --num_epoch 5 --name clip_baseline --feature_fusion add --learning_rate 0.001 --continue_train --resume_epoch 4
```

### Code 
This codebase provides code for: 

**Models, data and rendering**
Our backbone is PIFu model. We included the vanilla PIFu model, PIFu variants, PIFu with CLIP loss, and other helper functions in the folder `lib/model`. The train and evaluation dataset fed into the network are processed by the code in `lib/data`. 

During the training, we need to render images of the specified angles from the human mesh models, and the code for rendering are in the folder `lib/renderer`. 

Other files under the `lib` directory are also helper functions for the training.

**Training and evaluating**
The code for training and evaluating, and also the camera settings are in the folder `apps`.

### Data Augmentation

The training pipeline supports loading corrupted image variants for robustness evaluation. The project uses 4 corruption types inspired by the [**3D Common Corruptions and Data Augmentation**](https://3dcommoncorruptions.epfl.ch/) paper:
- low_light
- iso_noise
- camera_roll
- zoom_blur

**Setup**:
- Pre-generate corrupted variants of your rendered images using an external corruption tool or the 3D Common Corruptions codebase
- Organize the corrupted data in a folder (e.g., `./data/corruptions/`)
- Pass the folder path to training scripts via `--corruption_folder <path>`
- The dataset loader will use the `'augment'` phase to load these variants during training

**Note**: The corruption generation code is not included in this repository. Users must generate corrupted images externally or provide pre-existing corruption datasets.

## Acknowledgements 

Our implementation is based on [PIFu](https://github.com/shunsukesaito/PIFu), [JIFF](https://github.com/yukangcao/JIFF), [3D Common Corruptions](https://3dcommoncorruptions.epfl.ch/), [CLIP](https://github.com/openai/CLIP), and [Prismer](https://shikun.io/projects/prismer). 