import numpy as np
import os

def npz_to_npy(npz_file_dir, output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    for name in os.listdir(npz_file_dir):
        if name.endswith('.npz'):
            data = np.load(os.path.join(npz_file_dir, name))
            save_p = {
            'poses':np.concatenate([data['root_orient'], data['pose_body'], data['pose_hand']], axis=-1).reshape(1, -1),
            'shapes':data['betas'],
            'Rh': np.zeros((1, 3)).astype(np.float32).reshape(1, -1), # TODO
            'Th': data['trans'].reshape(1, -1)}
    
            np.save(os.path.join(output_dir, name.replace('.npz', '.npy')), save_p)
    

npz_file_dir = ''  
output_dir = ''       
npz_to_npy(npz_file_dir, output_dir)
