import os
import sys
import glob
import cv2
from utils.graphics_utils import focal2fov, fov2focal
import numpy as np
import json
from utils.dataset_utils import fetchPly, storePly, AABB
from scene.cameras import Camera

import torch
from torch.utils.data import Dataset
from scipy.spatial.transform import Rotation
import trimesh
from submodules.custom_smplx import SMPL

class CustomDataset(Dataset):
    def __init__(self, cfg, split='train'):
        super().__init__()
        self.cfg = cfg
        self.split = split
        self.root_dir = cfg.root_dir
        self.subject = cfg.subject
        self.white_bg = cfg.white_background
        self.img_scaling = cfg.img_scaling

        self.smpl_model = self.initialize_smpl_model(cfg)
        self.load_smpl_attributes()

        self.cameras, cam_names, frames, smpl_p_files = self.setup_camera_and_frames(cfg, split)

        self.data = self.construct_dataset(cfg, split, cam_names, frames, smpl_p_files)
        self.frames = frames
        self.smpl_p_files = smpl_p_files
        self.get_metadata()

        self.preload = cfg.get('preload', True)
        if self.preload:
            self.preload_data = [self.getitem(idx) for idx in range(len(self))]

    def initialize_smpl_model(self, cfg):
        return SMPL(
            model_path=cfg.smpl_path, 
            gender=cfg.gender,
            batch_size=1,
            create_betas=True,
            create_global_orient=True,
            create_body_pose=True,
            create_transl=True
        ).eval()

    def load_smpl_attributes(self):
        self.faces = self.smpl_model.faces_tensor.detach().cpu().numpy()
        self.shapedirs = self.smpl_model.shapedirs.detach().cpu().numpy()
        self.skinning_weights = self.smpl_model.lbs_weights.detach().cpu().numpy()
        self.posedirs = self.smpl_model.posedirs.detach().cpu().numpy()
        self.J_regressor = self.smpl_model.J_regressor.detach().cpu().numpy()

    def setup_camera_and_frames(self, cfg, split):
        cam_names, frame_settings = self.get_cam_names_and_frame_settings(cfg, split)
        start_frame, end_frame, sampling_rate = frame_settings

        with open(os.path.join(self.root_dir, self.subject, 'cam_params.json'), 'r') as f:
            cameras = json.load(f)

        if split == 'predict':
            frames, smpl_p_files = self.load_predict_data(cfg, start_frame, end_frame, sampling_rate)
            if cfg.freeview:
                base_camera_name = cfg.get('freeview_views', cam_names[0])
                cameras = self.generate_freeview_camera(cameras[base_camera_name], smpl_p_files[0])
                cam_names = cameras['all_cam_names']
        else:
            frames, smpl_p_files = self.load_standard_data(start_frame, end_frame, sampling_rate)

        return cameras, cam_names, frames, smpl_p_files

    def get_cam_names_and_frame_settings(self, cfg, split):
        if split == 'train':
            return cfg.train_views, cfg.train_frames
        elif split == 'val':
            return cfg.val_views, cfg.val_frames
        elif split == 'test':
            return cfg.test_views, cfg.test_frames
        elif split == 'predict':
            return cfg.predict_views, cfg.predict_frames
        else:
            raise ValueError("Invalid split specified")

    def load_predict_data(self, cfg, start_frame, end_frame, sampling_rate):
        subject_dir = os.path.join(self.root_dir, self.subject)
        predict_seq = cfg.get('predict_seq')
        smpl_p_files = sorted(glob.glob(os.path.join(subject_dir, 'predict_seqs', predict_seq, '*')))
        frames, smpl_p_files = self.select_frames_and_files(smpl_p_files, start_frame, end_frame, sampling_rate)
        return frames, smpl_p_files

    def load_standard_data(self, start_frame, end_frame, sampling_rate):
        subject_dir = os.path.join(self.root_dir, self.subject)
        smpl_p_files = sorted(glob.glob(os.path.join(subject_dir, 'params/*')))
        frames, smpl_p_files = self.select_frames_and_files(smpl_p_files, start_frame, end_frame, sampling_rate)
        return frames, smpl_p_files

    def select_frames_and_files(self, smpl_p_files, start_frame, end_frame, sampling_rate):
        if end_frame == 0:
            end_frame = len(smpl_p_files)
        frame_slice = slice(start_frame, end_frame, sampling_rate)
        frames = list(range(len(smpl_p_files)))
        frames = frames[frame_slice]
        smpl_p_files = smpl_p_files[frame_slice]
        return frames, smpl_p_files

    def generate_freeview_camera(self, base_camera, smpl_file):
        smpl_p = np.load(smpl_file, allow_pickle=True).item()
        trans = smpl_p['Th'].astype(np.float32).reshape(-1)
        return self.freeview_camera(base_camera, trans=trans, rotate_axis='y')

    def construct_dataset(self, cfg, split, cam_names, frames, smpl_p_files):
        data = []
        if split in ['predict']:
            for cam_idx, cam_name in enumerate(cam_names):
                self.append_frame_data(data, cam_idx, cam_name, frames, smpl_p_files, dummy_files=True)
        else:
            for cam_idx, cam_name in enumerate(cam_names):
                cam_dir = os.path.join(self.root_dir, self.subject, cam_name)
                img_files = sorted(glob.glob(os.path.join(cam_dir, 'images', '*')))
                mask_files = sorted(glob.glob(os.path.join(cam_dir, 'masks', '*')))
                self.append_frame_data(data, cam_idx, cam_name, frames, smpl_p_files, img_files, mask_files)
        return data

    def append_frame_data(self, data, cam_idx, cam_name, frames, smpl_p_files, img_files=None, mask_files=None, dummy_files=False):
        subject_dir = os.path.join(self.root_dir, self.subject)
        for d_idx, f_idx in enumerate(frames):
            smpl_p_file = smpl_p_files[d_idx]
            if dummy_files:
                img_file = os.path.join(subject_dir, '1', 'images', '00000.png')
                mask_file = os.path.join(subject_dir, '1', 'masks', '00000.png')
            else:
                img_file = img_files[f_idx]
                mask_file = mask_files[f_idx]
            data.append({
                'cam_idx': cam_idx,
                'cam_name': cam_name,
                'data_idx': d_idx,
                'frame_idx': f_idx,
                'img_file': img_file,
                'mask_file': mask_file,
                'smpl_p_file': smpl_p_file,
            })

    def freeview_camera(self, camera, trans=None,
                        total_frames=100,
                        rotate_axis='z',
                        inv_angle=False,):
        
        def _update_extrinsics(
            extrinsics,
            angle,
            trans=None,
            rotate_axis='y'):
            r""" Uptate camera extrinsics when rotating it around a standard axis.

            Args:
                - extrinsics: Array (3, 3)
                - angle: Float
                - trans: Array (3, )
                - rotate_axis: String

            Returns:
                - Array (3, 3)
            """
            E = extrinsics
            inv_E = np.linalg.inv(E)

            camrot = inv_E[:3, :3]
            campos = inv_E[:3, 3]
            if trans is not None:
                campos -= trans

            rot_y_axis = camrot.T[1, 1]
            if rot_y_axis < 0.:
                angle = -angle

            rotate_coord = {
                'x': 0, 'y': 1, 'z': 2
            }
            grot_vec = np.array([0., 0., 0.])
            grot_vec[rotate_coord[rotate_axis]] = angle
            grot_mtx = cv2.Rodrigues(grot_vec)[0].astype('float32')

            rot_campos = grot_mtx.dot(campos)
            rot_camrot = grot_mtx.dot(camrot)
            if trans is not None:
                rot_campos += trans

            new_E = np.identity(4)
            new_E[:3, :3] = rot_camrot.T
            new_E[:3, 3] = -rot_camrot.T.dot(rot_campos)

            return new_E

        cam_names = [str(cam_name) for cam_name in range(total_frames + 1)]
        all_cam_params = {'all_cam_names': cam_names}
        for frame_idx, cam_name in enumerate(cam_names):
            Ri = np.array(camera['R'], np.float32)
            Ti = np.array(camera['T'], np.float32)
            Ei = np.eye(4)
            Ei[:3,:3] = Ri
            Ei[:3,3:] = Ti

            angle = 2 * np.pi * (frame_idx / total_frames)
            if inv_angle:
                angle = -angle
            Eo = _update_extrinsics(Ei, angle, trans, rotate_axis)

            Ro = Eo[:3,:3]
            To = Eo[:3,3:]
            cam_params = {
                'K': camera['K'],
                'R': Ro,
                'T': To,
                'D': np.array([0., 0., 0., 0., 0.], dtype=np.float32).reshape(5, 1).tolist()
            }

            all_cam_params.update({cam_name: cam_params})
        return all_cam_params

    def get_metadata(self):
        cano_data = self.get_cano_smpl_params()
        if self.split != 'train':
            self.metadata = cano_data
            return

        self.metadata = {
            'faces': self.faces,
            'shapedirs': self.shapedirs,
            'posedirs': self.posedirs,
            'J_regressor': self.J_regressor,
            'skinning_weights': self.skinning_weights,
            'cameras_extent': self.cfg.get('cameras_extent', 1.0),  # hardcoded, used for scaling
            'frame_dict': {frame: i for i, frame in enumerate(self.frames)},  # Dictionary comprehension
            'gender': self.cfg.gender,
        }
        self.metadata.update(cano_data)

        if self.cfg.train_smpl:
            self.metadata.update(self.get_smpl_data())

    def get_cano_smpl_params(self):
        shapes = np.load(self.smpl_p_files[0], allow_pickle=True).item()['shapes']
        smpl_output_shape = self.smpl_model.forward(betas=torch.from_numpy(shapes))
        minimal_shape = smpl_output_shape.vertices.detach().squeeze().cpu().numpy()
        minimal_shape = self.enforce_symmetry(minimal_shape)

        Jtr = smpl_output_shape.joints.detach().squeeze().cpu().numpy()

        big_pose_params = self.get_big_pose_params()
        smpl_output = self.smpl_model.forward(
            betas=torch.from_numpy(shapes),
            global_orient=big_pose_params['poses'][:, :3],
            transl=None,
            body_pose=big_pose_params['poses'][:, 3:],
        )
        # from utils.general_utils import visualize_point_clouds
        # visualize_point_clouds([smpl_output.vertices])
        big_pose_A = smpl_output.A
        big_pose_A_inverse = self.compute_A_inverse(big_pose_A)

        big_pose_xyz = smpl_output.vertices.detach().squeeze().cpu().numpy()
        big_pose_A = big_pose_A.detach().squeeze().cpu().numpy()
        big_pose_A_inverse = big_pose_A_inverse.detach().squeeze().cpu().numpy()
   
        coord_min, coord_max = self.calculate_coordinates(big_pose_xyz)
        
        return {
            'cano_verts': big_pose_xyz.astype(np.float32),
            'minimal_shape': minimal_shape,
            'minimal_shape_Jtr': Jtr,
            'bone_transforms_02v': big_pose_A,
            'bone_transforms_02v_inv': big_pose_A_inverse,
            'cano_mesh': trimesh.Trimesh(vertices=big_pose_xyz.astype(np.float32), faces=self.faces),
            'coord_min': coord_min,
            'coord_max': coord_max,
            'aabb': AABB(coord_max, coord_min),
        }

    def enforce_symmetry(self, minimal_shape):
        """Ensure shape symmetry in float16."""
        if minimal_shape.dtype == np.float16:
            minimal_shape = minimal_shape.astype(np.float32)
            minimal_shape += 1e-4 * np.random.randn(*minimal_shape.shape)
        else:
            minimal_shape = minimal_shape.astype(np.float32)
        return minimal_shape

    def get_big_pose_params(self):
        """Return initialized pose parameters."""
        big_pose_params = {'poses': torch.zeros((1, 72), dtype=torch.float32)}
        big_pose_params['poses'][0, 5] = np.deg2rad(45)
        big_pose_params['poses'][0, 8] = np.deg2rad(-45)
        big_pose_params['poses'][0, 23] = np.deg2rad(-30)
        big_pose_params['poses'][0, 26] = np.deg2rad(30)
        return big_pose_params

    def calculate_coordinates(self, big_pose_xyz):
        """Calculate and return coordinate limits with padding."""
        coord_max = np.max(big_pose_xyz, axis=0)
        coord_min = np.min(big_pose_xyz, axis=0)
        padding_ratio = np.array(self.cfg.padding, dtype=np.float32)
        padding = (coord_max - coord_min) * padding_ratio

        return coord_min - padding, coord_max + padding

    def compute_A_inverse(self, A):
        def compute_inverse_transform(matrix):

            R = matrix[:3, :3]
            t = matrix[:3, 3]
            

            R_inv = R.t()
            

            t_inv = -torch.matmul(R_inv, t)
            

            inverse_matrix = torch.eye(4) 
            inverse_matrix[:3, :3] = R_inv
            inverse_matrix[:3, 3] = t_inv
            
            return inverse_matrix
        
        batch_size = A.shape[0]
        num_matrices = A.shape[1]
        A_inverse = torch.zeros_like(A)
        
        for i in range(batch_size):
            for j in range(num_matrices):
                A_inverse[i, j] = compute_inverse_transform(A[i, j])
        
        return A_inverse

    def get_smpl_data(self):
        # load all smpl fitting of the training sequence
        if self.split != 'train':
            return {}

        from collections import defaultdict
        smpl_data = defaultdict(list)

        for idx, frame in enumerate(self.frames):
            smpl_p_dict = np.load(self.smpl_p_files[idx], allow_pickle=True).item()

            if idx == 0:
                smpl_data['shapes'] = smpl_p_dict['shapes'].astype(np.float32)

            smpl_data['frames'].append(frame)
            smpl_data['root_orient'].append(smpl_p_dict['Rh'].astype(np.float32))
            smpl_data['poses'].append(smpl_p_dict['poses'].astype(np.float32))
            smpl_data['trans'].append(smpl_p_dict['Th'].astype(np.float32))

        return smpl_data

    def resize_images(self, image, mask, K):
        """Resize images and update intrinsic parameters if necessary."""
        if self.img_scaling != 1.0:

            H, W = int(image.shape[0] * self.img_scaling), int(image.shape[1] * self.img_scaling)
            

            image = cv2.resize(image, (W, H), interpolation=cv2.INTER_AREA)
            mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST)
            

            K[0, 0] *= self.img_scaling  
            K[1, 1] *= self.img_scaling  
            K[0, 2] *= self.img_scaling  
            K[1, 2] *= self.img_scaling   

        return image, mask, K

    def calculate_fov(self, K, H, W):
        """Calculate the field of view based on the camera intrinsics."""
        focalX = K[0, 0]
        focalY = K[1, 1]
        FovX = focal2fov(focalX, W)
        FovY = focal2fov(focalY, H)

        return FovX, FovY

    def getitem(self, idx, data_dict=None):
        if data_dict is None:
            data_dict = self.data[idx]
        
        cam_name = data_dict['cam_name']
        frame_idx = data_dict['frame_idx']
        

        K = np.array(self.cameras[cam_name]['K'], dtype=np.float32)
        R = np.array(self.cameras[cam_name]['R'], np.float32)
        T = np.array(self.cameras[cam_name]['T'], np.float32)
        D = np.array(self.cameras[cam_name]['D'], dtype=np.float32).ravel()
        

        image = cv2.cvtColor(cv2.imread(data_dict['img_file']), cv2.COLOR_BGR2RGB) # hwc
        mask = cv2.imread(data_dict['mask_file'], cv2.IMREAD_GRAYSCALE)
        
        W = image.shape[1]
        H = image.shape[0]
        
        M = np.eye(3)
        M[0, 2] = (K[0, 2] - W / 2) / K[0, 0]
        M[1, 2] = (K[1, 2] - H / 2) / K[1, 1]
        K[0, 2] = W / 2
        K[1, 2] = H / 2
        R = M @ R
        T = M @ T

        R = np.transpose(R)
        T = T[:, 0]

        image = cv2.undistort(image, K, D, None)
        mask = cv2.undistort(mask, K, D, None)

        image, mask, K = self.resize_images(image, mask, K)
        mask = mask != 0
        image[~mask] = 255. if self.white_bg else 0.

        image_tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.
        mask_tensor = torch.from_numpy(mask).unsqueeze(0).float()


        FovX, FovY = self.calculate_fov(K, *image_tensor.shape[1:])


        smpl_p = np.load(data_dict['smpl_p_file'], allow_pickle=True).item()
        poses, shapes, Rh, Th = (smpl_p[key].astype(np.float32) for key in ['poses', 'shapes', 'Rh', 'Th'])
        

        smpl_output = self.smpl_model.forward(
            betas=torch.from_numpy(shapes),
            global_orient=torch.from_numpy(poses[:, :3]),
            body_pose=torch.from_numpy(poses[:, 3:]),
            transl=torch.from_numpy(Th)
        )
        
        # from utils.general_utils import visualize_point_clouds
        # visualize_point_clouds([smpl_output.vertices])

        bone_transforms = smpl_output.A.detach().squeeze().cpu().numpy()
        

        pose_mat = Rotation.from_rotvec(poses.reshape([-1, 3])).as_matrix()[1:]
        pose_rot = np.concatenate([np.eye(3, dtype=pose_mat.dtype)[None], pose_mat], axis=0).reshape(-1, 9)


        # Minimally clothed shape
        minimal_shape_Jtr = self.metadata['minimal_shape_Jtr']
        minimal_shape = self.metadata['minimal_shape']


        center = np.mean(minimal_shape, axis=0)
        minimal_shape_centered = minimal_shape - center

        cano_max = minimal_shape_centered.max()
        cano_min = minimal_shape_centered.min()
        padding = (cano_max - cano_min) * 0.05

        Jtr_norm = minimal_shape_Jtr - center  
        Jtr_norm = (Jtr_norm - cano_min + padding) / (cano_max - cano_min) / 1.1  
        Jtr_norm -= 0.5  
        Jtr_norm *= 2.  

        bone_transforms = (bone_transforms @ self.metadata['bone_transforms_02v_inv']).astype(np.float32)
        Rh_matri = cv2.Rodrigues(Rh)[0].astype(np.float32)
        bone_transforms[:, :3, :3] = Rh_matri @ bone_transforms[:, :3, :3]

        return Camera(
            frame_id=frame_idx,
            cam_id=int(cam_name),
            K=K, R=R, T=T,
            FoVx=FovX, FoVy=FovY,
            image=image_tensor,
            mask=mask_tensor,
            gt_alpha_mask=None,
            image_name=f"c{int(cam_name):02d}_f{frame_idx if frame_idx >= 0 else -frame_idx - 1:05d}",
            data_device=self.cfg.data_device,
            rots=torch.from_numpy(pose_rot).float().unsqueeze(0),
            Jtrs=torch.from_numpy(Jtr_norm).float().unsqueeze(0),
            bone_transforms=torch.from_numpy(bone_transforms),
        )

    def readPointCloud(self,):
        n_points = self.cfg.n_points
        if self.cfg.get('random_init', False):
            ply_path = os.path.join(self.root_dir, self.subject, 'random_pc.ply')

            aabb = self.metadata['aabb']
            coord_min = aabb.coord_min.unsqueeze(0).numpy()
            coord_max = aabb.coord_max.unsqueeze(0).numpy()

            xyz_norm = np.random.rand(n_points, 3)
            xyz = xyz_norm * coord_min + (1. - xyz_norm) * coord_max
            rgb = np.ones_like(xyz) * 255
            storePly(ply_path, xyz, rgb)

            pcd = fetchPly(ply_path)
        else:
            ply_path = os.path.join(self.root_dir, self.subject, 'cano_smpl.ply')
            try:
                pcd = fetchPly(ply_path)
            except:
                verts = self.metadata['cano_verts']
                faces = self.faces
                mesh = trimesh.Trimesh(vertices=verts, faces=faces)

                xyz = mesh.sample(n_points)
                rgb = np.ones_like(xyz) * 255
                storePly(ply_path, xyz, rgb)

                pcd = fetchPly(ply_path)

        return pcd
    
    def __getitem__(self, idx):
        if self.preload:
            return self.preload_data[idx]
        else:
            return self.getitem(idx)
        
    def __len__(self):
        return len(self.data)

