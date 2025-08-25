import numpy as np
import os

def get_novel_smpl(global_rotation_npy_file_path, novel_pose_npy_file_path, save_path, name):
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    
    t_p = {'poses': np.zeros((1, 72), dtype=np.float32)}

    global_rotation = np.load(global_rotation_npy_file_path, allow_pickle=True).item()
    novel_pose = np.load(novel_pose_npy_file_path, allow_pickle=True).item()
    novel_pose_smpl = {}
    novel_pose_smpl['poses'] = t_p['poses']
    novel_pose_smpl['poses'][:, :3] = global_rotation['poses'][:, :3]
    novel_pose_smpl['poses'][:, 3:] = novel_pose['poses'][:, 3:]
    novel_pose_smpl['shapes'] = global_rotation['shapes']
    novel_pose_smpl['Rh'] = np.zeros((1, 3)).astype(np.float32).reshape(1, -1)
    novel_pose_smpl['Th'] = global_rotation['Th']


    np.save(os.path.join(save_path, name), novel_pose_smpl)
    print(f"Saved dictionary to {save_path}")
    
if __name__ == '__main__':
    global_rotation_npy_file_path = ''  
    save_path = ''
    novel_pose_input_dir = ''
    for file in os.listdir(novel_pose_input_dir):
        novel_pose_path = os.path.join(novel_pose_input_dir, file)
        get_novel_smpl(global_rotation_npy_file_path, novel_pose_path, save_path, file.replace('.npz', '.npy'))