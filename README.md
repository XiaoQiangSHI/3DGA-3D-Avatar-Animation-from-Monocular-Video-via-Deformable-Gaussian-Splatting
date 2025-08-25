# 3DGA-3D-Avatar-Animation-from-Monocular-Video-via-Deformable-Gaussian-Splatting

![Method Overview](assets/1756102777033.png)

3DGA is a 3D human avatar animation system based on Deformable Gaussian Splatting technology, capable of learning and reconstructing high-quality human avatars from monocular videos.

## 📅 Update History

- **2025-8** - Project initialization, partial code release
- **Current Status**: Only partial code has been released, including core training and rendering modules
- **Future Plans**: Complete codebase will be released after the paper is accepted, including more tools and examples

> ⚠️ **Note**: Current version is a preliminary release. Complete code will be made public after the paper is officially accepted.

## 🚀 Quick Start

### Environment Setup

```bash
Python 3.7.13, PyTorch 1.12.1 with CUDA 11.6 and cuDNN 8.3.2, Ubuntu 22.04
# Compile submodules
cd submodules/diff-gaussian-rasterization
pip install .
cd ../simple-knn  
pip install .
cd ../..
```

### SMPL Model Preparation

1. Download SMPL models from [SMPL official website](https://smpl.is.tue.mpg.de/)
2. Place the model files in the following directory structure:
```
body_models/smpl/
├── neutral/
│   └── SMPL_NEUTRAL.pkl
├── male/
│   └── SMPL_MALE.pkl
└── female/
    └── SMPL_FEMALE.pkl
```

## 📊 Dataset Preprocessing

Our data preprocessing completely follows the [InstantAvatar](https://github.com/tijiang13/InstantAvatar) project.

### Supported Datasets

#### PeopleSnapshot Dataset
```bash
# 1. Download PeopleSnapshot dataset
https://graphics.tu-bs.de/people-snapshot

# 2. Use InstantAvatar's preprocessing script
python scripts/peoplesnapshot/preprocess_PeopleSnapshot.py --root <PATH_TO_PEOPLESNAPSHOT> --subject male-3-casual
```

#### Custom Video Data
For custom videos, please refer to InstantAvatar's processing pipeline:

1. **Create configuration file**: Create a YAML configuration file in the `./configs/dataset/` directory
2. **Extract image frames**: Extract video frames as image sequences
3. **Run preprocessing script**:
```bash
bash scripts/custom/process-sequence.sh ./data/custom/your_video neutral
```
For detailed data preprocessing steps, please refer to [InstantAvatar's documentation](https://github.com/tijiang13/InstantAvatar#prepare-data).

## 🎯 Training

### Basic Training
```bash
python train.py \
    dataset_name=your_dataset \
    pose_name=your_pose \
    tag=experiment_name
```

### Custom Configuration Training
```bash
python train.py \
    --config-path configs \
    --config-name config \
    dataset.name=custom \
    model.gaussian.sh_degree=3 \
    opt.iterations=60000
```

## 🎬 Rendering and Evaluation

### Test Rendering
```bash
python render.py \
    mode=test \
    exp_dir=exp/your_experiment \
    load_ckpt=path/to/checkpoint.pth
```

### Novel View Synthesis
```bash
python render.py \
    mode=predict \
    dataset.predict_seq=gBR_sBM_cAll_d04_mBR1_ch05_view1 \
    dataset.freeview=true \
    exp_dir=exp/your_experiment
```

## 📁 Project Structure

```
3DGA/
├── configs/                    # Configuration files
├── dataset/                    # Dataset processing
├── gaussian_renderer/          # Gaussian renderer
├── scene/                      # Scene management
├── utils/                      # Utility functions
├── submodules/                 # Submodules
│   ├── diff-gaussian-rasterization/
│   ├── simple-knn/
│   └── custom_smplx/
├── train.py                    # Training script
├── render.py                   # Rendering script
└── body_models/                # SMPL models
```


## 🤝 Acknowledgments

This project is based on the following excellent works:
- [InstantAvatar](https://github.com/tijiang13/InstantAvatar) - Data preprocessing pipeline
- [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) - Core rendering technology
- [SMPL](https://smpl.is.tue.mpg.de/) - Human body parameterization model

---

⭐ If this project is helpful to you, please give us a Star!
