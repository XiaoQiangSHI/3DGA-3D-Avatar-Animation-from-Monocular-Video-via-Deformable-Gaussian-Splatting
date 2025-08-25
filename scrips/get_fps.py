import torch
import numpy as np
from scene import Scene
import os
from tqdm import tqdm, trange
from os import makedirs
from gaussian_renderer import render
import torchvision
from utils.general_utils import fix_random
from utils.general_utils import visualize_point_clouds
from scene import GaussianModel

from utils.general_utils import Evaluator, PSEvaluator

import hydra
from omegaconf import OmegaConf
import wandb



import time

def get_fps(config, num_frames=100, warmup_frames=10):
    with torch.no_grad():
        # Initialize your models and scenes
        gaussians = GaussianModel(config.model.gaussian)
        scene = Scene(config, gaussians, config.exp_dir)
        scene.eval()
        
        load_ckpt = config.get('load_ckpt', None)
        if load_ckpt is None:
            load_ckpt = os.path.join(scene.save_dir, "ckpt" + str(config.opt.iterations) + ".pth")
        scene.load_checkpoint(load_ckpt)

        # Set background color
        bg_color = [1, 1, 1] if config.dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

        # Perform some warmup iterations
        for _ in range(warmup_frames):
            data = scene.test_dataset[0]
            render(data, config.opt.iterations, scene, config.pipeline, background,
                   compute_loss=False, return_opacity=False)
        torch.cuda.synchronize()  # Ensure all operations are complete
        data = scene.test_dataset[0]
        # Timing start
        start_time = time.time()
        # Render multiple frames
        for _ in range(num_frames):
            render(data, config.opt.iterations, scene, config.pipeline, background,
                   compute_loss=False, return_opacity=False)

        # Timing end
        # torch.cuda.synchronize()
        end_time = time.time()
        
        # Calculate FPS
        total_time = end_time - start_time
        fps = num_frames / total_time

        return fps


@hydra.main(version_base=None, config_path="", config_name="config")
def main(config):
    OmegaConf.set_struct(config, False)
    config.dataset.preload = False

    config.exp_dir = ''

    fix_random(config.seed)

    fps = get_fps(config)
    
    print("fps:", fps)

if __name__ == "__main__":
    main()