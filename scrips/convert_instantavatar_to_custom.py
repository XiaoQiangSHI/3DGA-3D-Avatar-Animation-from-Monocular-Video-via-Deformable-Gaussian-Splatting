import os
import shutil
import numpy as np
from os.path import join
from submodules.custom_smplx import SMPL
import torch
from tqdm import tqdm
import json

def get_names(image_path):
    images = sorted(os.listdir(image_path))
    res = []
    for idx, idx_name in enumerate(images):
        res.append({"idx": idx, "idx_name": idx_name})
    return res

def create_directories(directories):
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"Directory checked/created: {directory}")

def copy_files(split_name, image_path, mask_path, smpl_path, smpl_model, dest_paths):
    smpl_params = dict(np.load(smpl_path))
    for d in tqdm(split_name):
        idx, image_name = d["idx"], d["idx_name"]
        
        file_number = f"{idx:05d}"  # 5位数，不足补零
        
        shutil.copy(join(image_path, image_name), join(dest_paths["images"], file_number+'.png'))
        shutil.copy(join(mask_path, image_name), join(dest_paths["masks"], file_number+'.png'))
        
        poses = np.concatenate([smpl_params["global_orient"][idx], smpl_params["body_pose"][idx]]).astype(np.float32)
        shapes = smpl_params["betas"].astype(np.float32)
        Th = smpl_params["transl"][idx].astype(np.float32)
        Rh = np.zeros((1, 3)).astype(np.float32)# TODO
        
        poses = poses.reshape(1, -1)
        shapes = shapes.reshape(1, -1)
        Th = Th.reshape(1, -1)
        Rh = Rh.reshape(1, -1)
        
        smpl_output = smpl_model.forward(
            betas=torch.from_numpy(shapes),
            global_orient=torch.from_numpy(poses[:, :3]),
            body_pose=torch.from_numpy(poses[:, 3:])
        )
        vertices = smpl_output.vertices.cpu().numpy()
        save_ver = {
            "vertices": vertices
        }
        save_smpl = {
            "poses": poses,
            "shapes": shapes,
            "Rh": Rh,
            "Th": Th
        }
        
        np.save(join(dest_paths["smpl_vertices"], file_number), save_ver)
        np.save(join(dest_paths["smpl_params"], file_number), save_smpl)


def process_camera(camera_path, dests_path):
    camera = np.load(camera_path, allow_pickle=True)
    extri = camera['extrinsic']
    K = camera['intrinsic'].tolist()
    R = extri[:3, :3].tolist()
    T = extri[:3, 3]
    T = np.array(T).reshape(3, 1).tolist()
    D = np.array([0., 0., 0., 0., 0.], dtype=np.float32).reshape(5, 1).tolist()
    
    cam_names = ['1'] # TODO
    all_cam_params = {'all_cam_names': cam_names}
    cam_params = {'K': K, 'R': R, 'T': T, 'D': D}
    all_cam_params[cam_names[0]] = cam_params
    with open(dests_path['camera_path'], 'w') as f:
        json.dump(all_cam_params, f)

    
def main():
    # input
    data_folder = ''
    image_path = join(data_folder, 'images')
    mask_path = join(data_folder,'masks')
    camera_path = join(data_folder, 'cameras.npz')
    smpl_path = join(data_folder, 'poses_optimized.npz')
    # output
    out_path = 'Custom/SXQ-1080P-f5'
    params_path = join(out_path, 'params')
    vertices_path = join(out_path, 'vertices')
    camera_img_out_path = join(out_path, '1')# TODO
    camera_img_path = join(camera_img_out_path, 'images')
    camera_mask_path = join(camera_img_out_path, 'masks')
    
    out_camera_path = join(out_path, 'cam_params.json')
    
    directories = [out_path, params_path, vertices_path, camera_img_path, camera_mask_path]
    create_directories(directories=directories)

    smpl_model = SMPL(
        model_path='model.pkl', 
        gender="neutral", 
        batch_size=1
    ).eval()
    
    data_names = get_names(image_path)
    
    dests_path = {
        "images": camera_img_path,
        "masks": camera_mask_path,
        "smpl_vertices": vertices_path,
        "smpl_params": params_path,
        "camera_path": out_camera_path
    }
    
    process_camera(camera_path, dests_path) 
    copy_files(data_names, image_path, mask_path, smpl_path, smpl_model, dests_path)

    print("Done")


if __name__ == '__main__':
    main()