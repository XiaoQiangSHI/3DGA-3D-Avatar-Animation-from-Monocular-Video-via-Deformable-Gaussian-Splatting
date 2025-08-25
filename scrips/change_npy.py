import numpy as np

def change_npy_and_save(npy_file_path):
    big_pose_smpl_param = {}
    big_pose_smpl_param['poses'] = np.zeros((1, 72), dtype=np.float32)

    big_pose_smpl_param['poses'][0, 5] = 45 / 180 * np.pi
    big_pose_smpl_param['poses'][0, 8] = -45 / 180 * np.pi
    big_pose_smpl_param['poses'][0, 23] = -30 / 180 * np.pi
    big_pose_smpl_param['poses'][0, 26] = 30 / 180 * np.pi
    
    data = np.load(npy_file_path, allow_pickle=True).item()
    # poses = data['poses'].reshape(24, 3)
    # lag = [1, 2, 4, 5]
    # poses[1:, :] = 0.
    # poses = poses.reshape(1,-1)
    data['poses'] = big_pose_smpl_param['poses']


    np.save(npy_file_path, data)
    print(f"Saved dictionary to {npy_file_path}")
    
if __name__ == '__main__':
    npy_file_path = 'predict_seqs/canonical_pose_view1/000000.npy'  # 替换为你想保存的.npy 文件路径
    change_npy_and_save(npy_file_path)