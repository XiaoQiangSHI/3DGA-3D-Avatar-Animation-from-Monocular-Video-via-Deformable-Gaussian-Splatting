import numpy as np
import os

def get_canoical_smpl(npy_file_path, save_path):
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    
    big_pose_params = {'poses': np.zeros((1, 72), dtype=np.float32)}
    big_pose_params['poses'][0, 0] = np.deg2rad(180)  
    big_pose_params['poses'][0, 1] = np.deg2rad(180)   
    big_pose_params['poses'][0, 2] = np.deg2rad(0)   
    
    big_pose_params['poses'][0, 5] = np.deg2rad(45)
    big_pose_params['poses'][0, 8] = np.deg2rad(-45)
    big_pose_params['poses'][0, 23] = np.deg2rad(-30)
    big_pose_params['poses'][0, 26] = np.deg2rad(30)
    
    data = np.load(npy_file_path, allow_pickle=True).item()
    canoical_smpl = {}
    canoical_smpl['poses'] = big_pose_params['poses']
    canoical_smpl['poses'][:, :3] = data['poses'][:, :3]
    canoical_smpl['shapes'] = data['shapes']
    canoical_smpl['Rh'] = np.zeros((1, 3)).astype(np.float32).reshape(1, -1)
    # canoical_smpl['Th'] = np.zeros((1, 3)).astype(np.float32).reshape(1, -1)
    canoical_smpl['Th'] = data['Th']

    np.save(os.path.join(save_path, '00000.npy'), canoical_smpl)
    print(f"Saved dictionary to {save_path}")
    
if __name__ == '__main__':
    npy_file_path = '00002.npy'  
    save_path = 'canonical_pose'
    get_canoical_smpl(npy_file_path, save_path)