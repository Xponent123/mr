
"""
This script defines a PyTorch Dataset class for loading and processing data from the CARLA simulator.
It is designed to prepare data for a Bird's-Eye-View (BEV) perception model. The script handles:
- Loading camera images, LiDAR data, and 3D bounding box information.
- Performing complex geometric transformations between CARLA's left-handed coordinate system
  and a standard right-handed system.
- Transforming data between world, ego-vehicle, and camera reference frames.
- Generating semantic BEV maps and other target tensors for model training.
"""
import torch
import os
import numpy as np
from PIL import Image
import pickle
import cv2
import re
from pyquaternion import Quaternion
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.splits import create_splits_scenes
from nuscenes.utils.data_classes import Box
from glob import glob
import open3d as o3d
from numpy.linalg import inv

import torchvision
from functools import reduce
from nuscenes.utils.data_classes import RadarPointCloud
from nuscenes.utils.data_classes import PointCloud
from nuscenes.utils.geometry_utils import transform_matrix
from nuscenes.map_expansion.map_api import NuScenesMap
import time
import random

import utils.vox
import utils.py
import utils.geom
import itertools
import matplotlib.pyplot as plt

# Set random seeds for reproducibility
random.seed(125)
np.random.seed(125)
MAX_BOXES = 70
# Color mapping for semantic segmentation labels
LABEL_TO_COLOR = {
    "0": (0, 0, 0), "1": (70, 70, 70), "2": (100, 40, 40), "3": (55, 90, 80),
    "4": (220, 20, 60), "5": (153, 153, 153), "6": (157, 234, 50), "7": (128, 64, 128),
    "8": (244, 35, 232), "9": (107, 142, 35), "10": (0, 0, 142), "11": (102, 102, 156),
    "12": (220, 220, 0), "13": (70, 130, 180), "14": (81, 0, 81), "15": (150, 100, 100),
    "16": (230, 150, 140), "17": (180, 165, 180), "18": (250, 170, 30), "19": (110, 190, 160),
    "20": (170, 120, 50), "21": (45, 60, 150), "22": (145, 170, 100)
}

# Scene centroid definition (relative to a reference camera)
SCENE_CENTROID_X = 0.0
SCENE_CENTROID_Y = 1.0
SCENE_CENTROID_Z = 0.0
SCENE_CENTROID_PY = np.array([SCENE_CENTROID_X, SCENE_CENTROID_Y, SCENE_CENTROID_Z]).reshape([1, 3])

# Volumetric grid bounds
XMIN, XMAX = -50, 50
ZMIN, ZMAX = -50, 50
YMIN, YMAX = -5, 5
BOUNDS = (XMIN, XMAX, YMIN, YMAX, ZMIN, ZMAX)

# Voxel grid dimensions
Z_DIM, Y_DIM, X_DIM = 200, 8, 200

# Grid configuration for voxelization
GRID_CONFIG = {
    'xbound': [XMIN, XMAX, (XMAX - XMIN) / float(X_DIM)],
    'ybound': [ZMIN, ZMAX, (ZMAX - ZMIN) / float(Z_DIM)],
    'zbound': [YMIN, YMAX, (YMAX - YMIN) / float(Y_DIM)],
}
def gen_dx_bx(xbound, ybound, zbound):
    dx = torch.Tensor([row[2] for row in [xbound, ybound, zbound]])
    bx = torch.Tensor([row[0] + row[2]/2.0 for row in [xbound, ybound, zbound]])
    nx = torch.LongTensor([int((row[1] - row[0]) / row[2]) for row in [xbound, ybound, zbound]])

    return dx, bx, nx

Z, Y, X = 200, 8, 200
grid_conf = { # note the downstream util uses a different XYZ ordering
    'xbound': [XMIN, XMAX, (XMAX-XMIN)/float(X)],
    'ybound': [ZMIN, ZMAX, (ZMAX-ZMIN)/float(Z)],
    'zbound': [YMIN, YMAX, (YMAX-YMIN)/float(Y)],
}
dx, bx, nx = gen_dx_bx(grid_conf['xbound'], grid_conf['ybound'], grid_conf['zbound'])

def generate_grid_params(x_bound, y_bound, z_bound):
    """Calculate grid parameters (voxel size, origin, and dimensions) from bounds."""
    voxel_sizes = torch.Tensor([row[2] for row in [x_bound, y_bound, z_bound]])
    grid_origins = torch.Tensor([row[0] + row[2] / 2.0 for row in [x_bound, y_bound, z_bound]])
    grid_dimensions = torch.LongTensor([int((row[1] - row[0]) / row[2]) for row in [x_bound, y_bound, z_bound]])
    return voxel_sizes, grid_origins, grid_dimensions

VOXEL_SIZES, GRID_ORIGINS, GRID_DIMENSIONS = generate_grid_params(GRID_CONFIG['xbound'], GRID_CONFIG['ybound'], GRID_CONFIG['zbound'])

def quaternion_to_rotation_matrix(quaternion):
    """Converts a quaternion [w, x, y, z] to a 3x3 rotation matrix."""
    q = np.array(quaternion, dtype=float)
    w, x, y, z = q

    magnitude = np.sqrt(np.sum(q * q))
    if not np.allclose(magnitude, 1.0):
        print("Warning: Quaternion is not normalized. Normalizing...")
        q /= magnitude
        w, x, y, z = q

    rotation_matrix = np.array([
        [1 - 2 * (y**2 + z**2), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x**2 + z**2), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x**2 + y**2)]
    ])

    # Validation checks
    assert np.allclose(rotation_matrix @ rotation_matrix.T, np.identity(3)), "Rotation matrix is not orthogonal"
    assert np.allclose(np.linalg.det(rotation_matrix), 1.0), "Rotation matrix determinant is not +1"
    return rotation_matrix

def create_water_reflection(image, device, dtype):
    """Creates a vertical reflection of a grayscale image."""
    if image.mode != 'L':
        image = image.convert('L')
    reflected_image = image.transpose(Image.FLIP_TOP_BOTTOM)
    return torch.tensor(np.array(reflected_image), device=device, dtype=dtype)

def center_crop_image(image, new_width=None, new_height=None):
    """Crops an image to the specified dimensions from the center."""
    height, width = image.shape[:2]

    if new_width is None: new_width = min(width, height)
    if new_height is None: new_height = min(width, height)

    left = int(np.ceil((width - new_width) / 2))
    right = width - int(np.floor((width - new_width) / 2))
    top = int(np.ceil((height - new_height) / 2))
    bottom = height - int(np.floor((height - new_height) / 2))

    return image[top:bottom, left:right, ...] if image.ndim > 2 else image[top:bottom, left:right]

def is_valid_homogeneous_transform(matrix):
    """Checks if a 4x4 matrix is a valid homogeneous transformation matrix."""
    if matrix.shape != (4, 4): return False
    if not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3)): return False
    if not np.allclose(matrix[3], [0, 0, 0, 1]): return False
    return True

def inverse_homogeneous_transform(matrix):
    """Computes the inverse of a 4x4 homogeneous transformation matrix efficiently."""
    assert matrix.shape == (4, 4), "Input must be a 4x4 matrix."
    rotation = matrix[:3, :3]
    translation = matrix[:3, 3]
    inv_rotation = rotation.T
    inv_translation = -inv_rotation @ translation
    inverse_matrix = np.eye(4)
    inverse_matrix[:3, :3] = inv_rotation
    inverse_matrix[:3, 3] = inv_translation.reshape(3,)
    return inverse_matrix

def batch_inverse_homogeneous_transforms(matrices):
    """Applies inverse_homogeneous_transform to a batch of matrices."""
    return np.array([inverse_homogeneous_transform(m) for m in matrices])

def multiply_homogeneous_transforms(matrix1, matrix2):
    """Multiplies two 4x4 homogeneous transformation matrices."""
    if matrix1.shape != (4, 4) or matrix2.shape != (4, 4):
        raise ValueError("Both input matrices must be 4x4.")
    return matrix1 @ matrix2

def sort_filenames_by_number(file_list):
    """Sorts a list of filenames based on the number in the filename."""
    def get_number(filename):
        match = re.search(r'(\d+)\.npy', filename)
        return int(match.group(1)) if match else 0
    return sorted(file_list, key=get_number)

def rotation_matrix_to_quaternion(matrix):
    """Converts a 3x3 rotation matrix to a quaternion [w, x, y, z]."""
    assert isinstance(matrix, np.ndarray) and matrix.shape == (3, 3), "Input must be a 3x3 numpy array."
    assert np.allclose(matrix @ matrix.T, np.eye(3), atol=1e-6), "Matrix must be orthogonal."
    assert np.isclose(np.linalg.det(matrix), 1.0, atol=1e-6), "Matrix determinant must be 1."

    trace = np.trace(matrix)
    if trace > 0:
        s = 2.0 * np.sqrt(trace + 1.0)
        w, x, y, z = (0.25 * s, (matrix[2, 1] - matrix[1, 2]) / s, (matrix[0, 2] - matrix[2, 0]) / s, (matrix[1, 0] - matrix[0, 1]) / s)
    elif (matrix[0, 0] > matrix[1, 1]) and (matrix[0, 0] > matrix[2, 2]):
        s = 2.0 * np.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2])
        w, x, y, z = ((matrix[2, 1] - matrix[1, 2]) / s, 0.25 * s, (matrix[0, 1] + matrix[1, 0]) / s, (matrix[0, 2] + matrix[2, 0]) / s)
    elif matrix[1, 1] > matrix[2, 2]:
        s = 2.0 * np.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2])
        w, x, y, z = ((matrix[0, 2] - matrix[2, 0]) / s, (matrix[0, 1] + matrix[1, 0]) / s, 0.25 * s, (matrix[1, 2] + matrix[2, 1]) / s)
    else:
        s = 2.0 * np.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1])
        w, x, y, z = ((matrix[1, 0] - matrix[0, 1]) / s, (matrix[0, 2] + matrix[2, 0]) / s, (matrix[1, 2] + matrix[2, 1]) / s, 0.25 * s)
    return w, x, y, z

def remove_duplicate_rows(array):
    """Removes duplicate rows from a numpy array."""
    view = array.view(dtype=[('f{}'.format(i), array.dtype) for i in range(array.shape[1])])
    _, unique_indices = np.unique(view, return_index=True)
    return array[unique_indices]

def save_birdview_image(bev_image, index):
    """Saves a bird's-eye view semantic map as a colored JPG image."""
    img_array = bev_image.reshape((Z_DIM, X_DIM, 4))
    labels = img_array[:, :, -1]
    seg_map_colored = np.zeros((Z_DIM, X_DIM, 3), dtype=np.uint8)
    for i in range(Z_DIM):
        for j in range(X_DIM):
            seg_map_colored[i, j] = LABEL_TO_COLOR[str(int(labels[i, j]))]
    seg_map_rgb = cv2.cvtColor(seg_map_colored, cv2.COLOR_BGR2RGB)
    cv2.imwrite(f"ground_data/bird/birdview_{index}.jpg", seg_map_rgb)

def create_visualization_frame(transform, size=0.5):
    """Creates an Open3D coordinate frame for visualizing a pose."""
    frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=size)
    frame.transform(transform)
    return frame

class CarlaDataset(torch.utils.data.Dataset):
    """PyTorch Dataset for loading and processing CARLA data for BEV perception."""
    def __init__(self, data_files, do_aug=True):
        self.Z, self.Y, self.X = Z_DIM, Y_DIM, X_DIM
        self.vox_util = utils.vox.Vox_util(
            self.Z, self.Y, self.X,
            scene_centroid=torch.from_numpy(SCENE_CENTROID_PY),
            bounds=BOUNDS,
            assert_cube=False)
        self.do_aug = do_aug
        self.img_height = 600
        self.img_width = 800
        self.voxel_size, self.grid_origin, self.grid_dims = VOXEL_SIZES.numpy(), GRID_ORIGINS.numpy(), GRID_DIMENSIONS.numpy()
        self.data_files = data_files
        self.dx, self.bx, self.nx = dx.numpy(), bx.numpy(), nx.numpy()
        
    def __getitem__(self, index):
        # Load data from the specified .npy file
        raw_data = np.load(self.data_files[index], allow_pickle=True).item()

        # Process camera data: images, extrinsics, intrinsics
        images, rotations, translations, intrinsics, ego_T_cams, cam0_T_camX, all_cam_world_poses, flipped_images = self._get_image_data(raw_data)

        # Get rotations and translations from the camera-to-ego transforms
        ego_frame_cam_rotations, ego_frame_cam_translations = self.batch_get_rotations_translations_from_transforms(ego_T_cams)

        # Process LiDAR data
        lidar_points_ego_frame = self._get_lidar_data(raw_data["lidar_data"], raw_data["lidar_ext"], raw_data["ego_transform"])
        lidar_points_ego_frame = lidar_points_ego_frame[:, :3] # Keep only XYZ

        # Generate binary BEV image from 3D bounding boxes
        binary_bev_map = self._get_binary_bev_map(raw_data["ego_transform"], raw_data["all_3d"])
        
        # Generate lrtlist (location, rotation, translation) for bounding boxes
        lrtlist, boxlist = self._get_lrtlist(raw_data, all_cam_world_poses)
        num_boxes = lrtlist.shape[0]
        if num_boxes > 0:
            
            # Transform lrtlist to the reference camera frame
            ego_T_cam_batch = self.batch_create_transform_from_rot_trans(ego_frame_cam_rotations, ego_frame_cam_translations)
            cam_T_ego_batch = batch_inverse_homogeneous_transforms(ego_T_cam_batch)
            
            cam_T_ego_torch = torch.tensor(cam_T_ego_batch, dtype=torch.float32)
            lrtlist_torch = torch.tensor(lrtlist, dtype=torch.float32)
            
            # Apply transform to each box's lrt representation
            lrtlist_cam_frame = utils.geom.apply_4x4_to_lrt(
                cam_T_ego_torch[0:1].repeat(num_boxes, 1, 1), 
                lrtlist_torch
            ).unsqueeze(0)

            # Generate semantic BEV maps from the lrtlist
            seg_bev, valid_bev = self._get_seg_bev(lrtlist_cam_frame)
            center_bev, offset_bev, size_bev, ry_bev, ycoord_bev = self.get_center_and_offset_bev(lrtlist_cam_frame, seg_bev)
        
        else:
            # If no boxes, return empty tensors
            seg_bev = torch.zeros((1, self.Z, self.X), dtype=torch.float32)
            valid_bev = torch.ones((1, self.Z, self.X), dtype=torch.float32)
            center_bev = torch.zeros((1, self.Z, self.X), dtype=torch.float32)
            offset_bev = torch.zeros((2, self.Z, self.X), dtype=torch.float32)
            size_bev = torch.zeros((3, self.Z, self.X), dtype=torch.float32)
            ry_bev = torch.zeros((1, self.Z, self.X), dtype=torch.float32)
            ycoord_bev = torch.zeros((1, self.Z, self.X), dtype=torch.float32)
        
        if self.do_aug and random.random() < 0.5:
            # Use flipped images
            images = flipped_images
            # Flip BEV maps horizontally
            seg_bev = torch.flip(seg_bev, [-1])
            center_bev = torch.flip(center_bev, [-1])
            offset_bev = torch.flip(offset_bev, [-1])
            # Negate the x-offset
            offset_bev[0, :, :] = -offset_bev[0, :, :]
            # Reorder camera transforms for flipped images
            cam_order = [0, 2, 1, 3, 5, 4]
            ego_frame_cam_rotations = ego_frame_cam_rotations[cam_order]
            ego_frame_cam_translations = ego_frame_cam_translations[cam_order]
            intrinsics = [intrinsics[i] for i in cam_order]

        seg_bev = (seg_bev > 0).float()
        # Invert seg_bev: white to black and black to white
        seg_bev = 1.0 - seg_bev
        # Prepare tensors for batching
        images_batch = np.expand_dims(images.transpose(0, 3, 1, 2), axis=0)
        flipped_images_batch = np.expand_dims(flipped_images.transpose(0, 3, 1, 2), axis=0)
        rotations_batch = np.expand_dims(ego_frame_cam_rotations, axis=0)
        translations_batch = np.expand_dims(ego_frame_cam_translations, axis=0)
        intrinsics_batch = np.expand_dims(np.array(intrinsics), axis=0)
        
        lidar_points_batch = np.expand_dims(lidar_points_ego_frame.T, axis=0)
        cam0_T_camX_batch = np.expand_dims(cam0_T_camX, axis=0).astype(np.float32)
        # breakpoint()
        # seg_bev_np = seg_bev.cpu().numpy()
        # j1 = seg_bev_np.squeeze(0)
        # plt.imsave("rn2.png", j1)
        seg_bev_batch = seg_bev.unsqueeze(0)
        valid_bev_batch = valid_bev.unsqueeze(0)
        center_bev_batch = center_bev.unsqueeze(0)
        offset_bev_batch = offset_bev.unsqueeze(0)
        
        ego_pose = raw_data["ego_transform"]
        padded_lrtlist = torch.zeros((MAX_BOXES, 19), dtype=torch.float32)
        if num_boxes > 0:
            padded_lrtlist[:num_boxes] = lrtlist
        lrtlist = padded_lrtlist
        lrtlist_batch = np.expand_dims(np.array(lrtlist), axis=0)
        
        # Using a dummy for lidar as in the original code
        lidar0_data = torch.empty(1, 3, 0)
        lidar0_extra = torch.empty(1, 3, 0)
        lidar_data = torch.empty(1, 3, 0)
        lidar_extra = torch.empty(1, 3, 0)
        vislist = torch.empty(1, 0)
        tidlist = torch.empty(1, 0)
        scorelist = torch.empty(1, 0)
        radar_data = torch.empty(1, 19, 0)

        # The return tuple must match the format expected by the model and vis_nuscenes.py
        # (imgs, rots, trans, intrins, lidar0_data, lidar0_extra, lidar_data, lidar_extra, lrtlist, vislist, tidlist, scorelist, seg_bev, valid_bev, center_bev, offset_bev, radar_data, egopose)
        return (images_batch, rotations_batch, translations_batch, intrinsics_batch, 
                lidar0_data, lidar0_extra, lidar_data, lidar_extra, 
                lrtlist_batch, vislist, tidlist, scorelist, 
                seg_bev_batch, valid_bev_batch, center_bev_batch, offset_bev_batch, 
                radar_data, ego_pose)
    def _get_seg_bev(self, lrtlist_cam_frame):
        """Generates a semantic segmentation map in BEV by projecting 3D bounding boxes."""
        B, N, _ = lrtlist_cam_frame.shape
        assert B == 1, "Batch size for segmentation generation must be 1."
        
        seg_bev_map = np.zeros((self.Z, self.X))
        valid_bev_map = np.ones((self.Z, self.X))
        
        corners_cam = utils.geom.get_xyzlist_from_lrtlist(lrtlist_cam_frame)
        y_coords_cam = corners_cam[:, :, :, 1]
        
        corners_mem = self.vox_util.Ref2Mem(corners_cam.reshape(B, N * 8, 3), self.Z, self.Y, self.X).reshape(B, N, 8, 3)
        corners_mem_bev = torch.stack([corners_mem[:, :, :, 0], corners_mem[:, :, :, 2]], dim=3)
        
        for i in range(N):
            _, bottom_indices = torch.topk(y_coords_cam[0, i], 4, largest=False)
            bottom_points = corners_mem_bev[0, i, bottom_indices].numpy().astype(np.int32)
            ordered_points = np.stack([bottom_points[0], bottom_points[1], bottom_points[3], bottom_points[2]])
            cv2.fillPoly(seg_bev_map, [ordered_points], i + 1.0)
            
        return torch.Tensor(seg_bev_map).unsqueeze(0), torch.Tensor(valid_bev_map).unsqueeze(0)

    def _get_lrtlist(self, raw_data, all_cam_world_poses):
        """Processes 3D bounding boxes to generate a list of lrt (location, rotation, translation) tensors."""
        ego_pose_carla = raw_data['ego_transform']

        # Convert ego pose from CARLA's left-handed to a right-handed coordinate system
        ego_rot_carla, ego_trans_carla = self.get_rotation_translation_from_transform(ego_pose_carla)
        ego_rot_rh = self.convert_carla_to_nuscenes_rotation(ego_rot_carla)
        ego_pose_rh = self.create_transform_from_rot_trans(ego_rot_rh, ego_trans_carla)

        # Get the inverse transform to move from world to ego frame
        world_to_ego_rot, world_to_ego_trans = self.get_rotation_translation_from_transform(ego_pose_rh)
        world_to_ego_trans = -np.array(world_to_ego_trans.reshape(3,))
        world_to_ego_quat = rotation_matrix_to_quaternion(world_to_ego_rot)
        world_to_ego_quat_obj = Quaternion(world_to_ego_quat).inverse
        
        lrtlist = []
        boxlist = []
        
        unique_bbs = self.extract_unique_bounding_boxes(raw_data["all_3d"])
        
        for box_data in unique_bbs:
            center, dims, box_pose_carla = box_data
            w, l, h = dims
            
            box_rot_carla, box_trans_carla = self.get_rotation_translation_from_transform(box_pose_carla)
            box_rot_rh = self.convert_carla_to_nuscenes_rotation(box_rot_carla)
            box_pose_rh = self.create_transform_from_rot_trans(box_rot_rh, box_trans_carla)
            box_rot_final, _ = self.get_rotation_translation_from_transform(box_pose_rh)
            box_quat_final = rotation_matrix_to_quaternion(box_rot_final)
            
            box = Box(center, [w, l, h], Quaternion(box_quat_final))
            box.translate(world_to_ego_trans.reshape(-1, 1))
            box.rotate(world_to_ego_quat_obj)
            
            r, t, l = box.rotation_matrix, box.center, box.wlh
            l = np.stack([l[1], l[0], l[2]]).reshape(-1)
            
            lrt = utils.py.merge_lrt(l, utils.py.merge_rt(r, t))
            lrtlist.append(torch.Tensor(lrt))

            ry, _, _ = Quaternion(box_quat_final).yaw_pitch_roll
            rs = np.stack([ry * 0, ry, ry * 0])
            t = t.reshape(-1)
            box_simple = torch.from_numpy(np.stack([t, l, rs])).reshape(9)
            boxlist.append(box_simple)
            
        if len(lrtlist) > 0:
            return torch.stack(lrtlist, dim=0), torch.stack(boxlist, dim=0)
        else:
            return torch.zeros((0, 19)), torch.zeros((0, 9))

    def __len__(self):
        return len(self.data_files)

    def convert_carla_to_nuscenes_rotation(self, carla_rotation_matrix):
        """Converts rotation from CARLA's coordinate system to one compatible with nuScenes-style processing."""
        # This function contains the original logic from `convert_to_nuscenes_system`
        R_star = np.array([[1, 0, 0], [0, -1, 0], [0, 0, 1]])
        sensor_ = np.array(carla_rotation_matrix)
        t_star = np.matmul(np.matmul(R_star.T, sensor_.T), R_star)
        g1 = np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1]])
        j11 = inv(t_star) @ g1
        return j11

    def extract_unique_bounding_boxes(self, all_boxes_per_cam):
        """Extracts unique bounding boxes from a list where boxes might be duplicated across camera views."""
        all_bounding_boxes = []
        for cam_boxes in all_boxes_per_cam:
            for box_data in cam_boxes:
                center = np.array(box_data[0][0]).reshape(1, -1)
                dims = np.array(box_data[1]).reshape(1, -1)
                transform = np.array(box_data[2].ravel()).reshape(1, -1)
                flat_box = np.concatenate([center, dims, transform], axis=-1)
                all_bounding_boxes.append(flat_box)
        
        if not all_bounding_boxes: return []
            
        unique_boxes_flat = remove_duplicate_rows(np.array(all_bounding_boxes).squeeze(1))

        reconstructed_boxes = []
        for flat_box in unique_boxes_flat:
            center = flat_box[0:3].reshape(-1, 1)
            dims = flat_box[3:6].reshape(-1, 1)
            transform = flat_box[6:].reshape(4, 4)
            reconstructed_boxes.append([center, dims, transform])
        return reconstructed_boxes

    def _get_binary_bev_map(self, ego_pose_carla, all_boxes_per_cam):
        """Creates a binary BEV map by drawing the footprint of each vehicle."""
        unique_boxes = self.extract_unique_bounding_boxes(all_boxes_per_cam)

        ego_rot_carla, ego_trans_carla = self.get_rotation_translation_from_transform(ego_pose_carla)
        ego_rot_rh = self.convert_carla_to_nuscenes_rotation(ego_rot_carla)
        ego_pose_rh = self.create_transform_from_rot_trans(ego_rot_rh, ego_trans_carla)
        world_to_ego_rot, world_to_ego_trans = self.get_rotation_translation_from_transform(ego_pose_rh)
        world_to_ego_trans = -np.array(world_to_ego_trans)
        w, x, y, z = rotation_matrix_to_quaternion(world_to_ego_rot)
        world_to_ego_quat_obj = Quaternion([w, x, y, z]).inverse

        bev_map = np.zeros((200, 200))
        
        for i, box_data in enumerate(unique_boxes):
            center, dims, box_pose_carla = box_data
            w, l, h = dims
            
            box_rot_carla, box_trans_carla = self.get_rotation_translation_from_transform(box_pose_carla)
            box_rot_rh = self.convert_carla_to_nuscenes_rotation(box_rot_carla)
            box_pose_rh = self.create_transform_from_rot_trans(box_rot_rh, box_trans_carla)
            box_rot_final, _ = self.get_rotation_translation_from_transform(box_pose_rh)
            quat = rotation_matrix_to_quaternion(box_rot_final)
            
            box = Box(center, [w, l, h], Quaternion(quat))
            box.translate(world_to_ego_trans.reshape(-1, 1))
            box.rotate(world_to_ego_quat_obj)
            
            bev_points = box.bottom_corners()[:2].T
            bev_points = np.round((bev_points - self.grid_origin[:2] + self.voxel_size[:2] / 2.) / self.voxel_size[:2]).astype(np.int32)
            bev_points[:, [1, 0]] = bev_points[:, [0, 1]]
            cv2.fillPoly(bev_map, [bev_points], i + 1.0)
        
        return bev_map
        
    def _get_lidar_data(self, lidar_points, lidar_extrinsic, ego_transform):
        """Transforms LiDAR points from sensor frame to ego vehicle frame."""
        lidar_to_ego_transform = multiply_homogeneous_transforms(inverse_homogeneous_transform(ego_transform), lidar_extrinsic)
        lidar_points_ego_frame = (lidar_to_ego_transform @ lidar_points.T).T
        return lidar_points_ego_frame
    
    def _scale_intrinsics(self, intrinsics, image):
        """Scales camera intrinsics to match a change in image resolution."""
        img_array = np.array(image)
        H, W = img_array.shape[:2]
        scale_x = 800 / float(W)
        scale_y = 448 / float(H)
        
        scaled_intrinsics = np.copy(intrinsics)
        scaled_intrinsics[0, 0] *= scale_x
        scaled_intrinsics[1, 1] *= scale_y
        scaled_intrinsics[0, 2] *= scale_x
        scaled_intrinsics[1, 2] *= scale_y
        return self.get_4x4_from_3x3_intrinsics(scaled_intrinsics)
    
    def _resize_image(self, image):
        """Applies a fixed vertical crop to an image."""
        return np.array(image)[75:-77, :]
    
    def convert_carla_camera_rotation_to_rh(self, carla_rotation):
        """Converts a CARLA camera's rotation to a standard right-hand system."""
        # This function contains the original logic from `camera_rot_left_hand_to_right`
        R_star = np.array([[0, 0, 1], [1, 0, 0], [0, -1, 0]])
        t_star = carla_rotation @ R_star
        g1 = np.array([[-1, 0, 0], [0, 1, 0], [0, 0, 1]])
        return t_star @ g1

    def _get_image_data(self, raw_data):
        """Processes all camera-related data from the raw loaded dictionary."""
        cam_keys = ["rgb_front", "rgb_left", "rgb_right", "rgb_rear", "rgb_rear_left", "rgb_rear_right"]
        
        images = [self._resize_image(img) / 255.0 for img in raw_data["camera_data"]]
        flipped_images = [cv2.flip(img, 1) for img in images]
        
        # Reorder flipped images to match expected model input
        flipped_images_ordered = [flipped_images[0], flipped_images[2], flipped_images[1], flipped_images[3], flipped_images[5], flipped_images[4]]

        cam_rotations_rh = []
        cam_translations = []
        for extrinsic_matrix in raw_data["camera_ext"]:
            rot, trans = self.get_rotation_translation_from_transform(extrinsic_matrix)
            rot_rh = self.convert_carla_camera_rotation_to_rh(rot)
            cam_rotations_rh.append(rot_rh)
            cam_translations.append(np.expand_dims(trans, axis=-1))

        intrinsics = [self._scale_intrinsics(intr, raw_data["camera_data"][0]) for intr in raw_data["camera_intrinsic"]]
        
        cam_world_poses = self.batch_create_transform_from_rot_trans(np.array(cam_rotations_rh), np.array(cam_translations))

        # Calculate transforms from the reference camera (front) to all other cameras
        world_to_ref_cam = inverse_homogeneous_transform(cam_world_poses[0])
        ref_cam_to_all_cam_transforms = np.array([world_to_ref_cam @ cam_pose for cam_pose in cam_world_poses])

        # Transform camera poses to be relative to the ego vehicle
        ego_rot_carla, ego_trans_carla = self.get_rotation_translation_from_transform(raw_data["ego_transform"])
        ego_rot_rh = self.convert_carla_to_nuscenes_rotation(ego_rot_carla)
        ego_world_pose_rh = self.create_transform_from_rot_trans(ego_rot_rh, ego_trans_carla)
        world_to_ego_rh = inverse_homogeneous_transform(ego_world_pose_rh)
        
        ego_T_cams = np.array([world_to_ego_rh @ cam_pose for cam_pose in cam_world_poses])

        return (np.array(images, dtype=np.float32), np.array(cam_rotations_rh), np.array(cam_translations), 
                intrinsics, ego_T_cams, ref_cam_to_all_cam_transforms, cam_world_poses, 
                np.array(flipped_images_ordered, dtype=np.float32))

    def get_4x4_from_3x3_intrinsics(self, intrinsics_3x3):
        """Converts a 3x3 intrinsic matrix to a 4x4 homogeneous matrix."""
        intrinsics_4x4 = np.zeros((4, 4))
        intrinsics_4x4[:3, :3] = intrinsics_3x3
        intrinsics_4x4[2, 2] = 1.0
        intrinsics_4x4[3, 3] = 1.0
        return intrinsics_4x4
    
    def create_transform_from_rot_trans(self, rotation, translation):
        """Creates a 4x4 homogeneous transform matrix from a 3x3 rotation and 3xN translation."""
        transform = np.zeros((4, 4))
        transform[:3, :3] = rotation
        transform[:3, -1] = translation.reshape(3,)
        transform[3, 3] = 1.0
        return transform
    
    def batch_create_transform_from_rot_trans(self, rotations, translations):
        return np.array([self.create_transform_from_rot_trans(r, t) for r, t in zip(rotations, translations)])

    def get_rotation_translation_from_transform(self, transform):
        """Extracts the 3x3 rotation matrix and 3x1 translation vector from a 4x4 transform."""
        return transform[:3, :3], transform[:3, -1]
    
    def batch_get_rotations_translations_from_transforms(self, transforms):
        """Applies get_rotation_translation_from_transform to a batch of matrices."""
        rotations, translations = [], []
        for t in transforms:
            r, trans = self.get_rotation_translation_from_transform(t)
            rotations.append(r)
            translations.append(trans)
        return np.array(rotations), np.array(translations)
    
    def get_center_and_offset_bev(self, lrtlist_cam_frame, seg_bev):
        """Calculates BEV center, offset, size, rotation, and y-coordinate maps."""
        B, N, _ = lrtlist_cam_frame.shape
        assert B == 1

        centers_cam = utils.geom.get_clist_from_lrtlist(lrtlist_cam_frame)
        lengths, rt_matrices = utils.geom.split_lrtlist(lrtlist_cam_frame)
        rotations, translations = utils.geom.split_rt(rt_matrices.reshape(B * N, 4, 4))

        x_axis_vec = torch.zeros((B * N, 3), dtype=torch.float32, device=rotations.device)
        x_axis_vec[:, 0] = 1
        rotated_x_axis = torch.matmul(rotations, x_axis_vec.unsqueeze(2)).squeeze(2)
        yaw_angles = torch.atan2(rotated_x_axis[:, 0], rotated_x_axis[:, 2]).reshape(N)
        yaw_angles = utils.geom.wrap2pi(yaw_angles + np.pi / 2.0)

        radius = 3
        center_heatmap, offset_map = self.vox_util.xyz2circles_bev(centers_cam, radius, self.Z, self.Y, self.X, already_mem=False, also_offset=True)

        masklist = torch.zeros((1, N, 1, self.Z, 1, self.X), dtype=torch.float32)
        for i in range(N):
            instance_mask = (seg_bev == (i + 1)).float()
            masklist[0, i, 0, :, 0] = (instance_mask.squeeze() > 0.01).float()

        size_bev = torch.zeros((1, 3, self.Z, self.X), dtype=torch.float32)
        ry_bev = torch.zeros((1, 1, self.Z, self.X), dtype=torch.float32)
        ycoord_bev = torch.zeros((1, 1, self.Z, self.X), dtype=torch.float32)
        for i in range(N):
            instance_mask = (seg_bev.squeeze() == (i + 1))
            if torch.any(instance_mask):
                size_bev[0, :, instance_mask] = lengths[0, i].unsqueeze(1)
                ry_bev[0, :, instance_mask] = yaw_angles[i]
                ycoord_bev[0, :, instance_mask] = translations[i, 1]

        offset_map = offset_map * masklist
        offset_map = torch.sum(offset_map, dim=1)
        min_offset, max_offset = torch.min(offset_map, dim=3)[0], torch.max(offset_map, dim=3)[0]
        offset_map = min_offset + max_offset
        
        center_heatmap = torch.max(center_heatmap, dim=1, keepdim=True)[0]
        center_heatmap = torch.max(center_heatmap, dim=3)[0]

        return (center_heatmap.squeeze(0), offset_map.squeeze(0), size_bev.squeeze(0), 
                ry_bev.squeeze(0), ycoord_bev.squeeze(0))

if __name__ == '__main__':
    # Main execution block for debugging the dataset
    target_file = "004976.npy"
    
    if os.path.exists(target_file):
        print(f">> Debugging with specific file: {target_file}")
        # Test with augmentation enabled
        print(">> Testing with augmentation ON...")
        train_dataset_aug = CarlaDataset([target_file], do_aug=True)
        try:
            print(">> Calling __getitem__(0) to load one augmented sample...")
            sample_aug = train_dataset_aug[0]
            print(">> Success! Augmented sample loaded without errors.")
        except Exception as e:
            print(f"!! Error during augmented __getitem__: {e}")
            import traceback
            traceback.print_exc()

        # Test with augmentation disabled
        print("\n>> Testing with augmentation OFF...")
        train_dataset_no_aug = CarlaDataset([target_file], do_aug=False)
        try:
            print(">> Calling __getitem__(0) to load one non-augmented sample...")
            sample_no_aug = train_dataset_no_aug[0]
            print(">> Success! Non-augmented sample loaded without errors.")
        except Exception as e:
            print(f"!! Error during non-augmented __getitem__: {e}")
            import traceback
            traceback.print_exc()
    else:
        print(f"!! Target file for debugging not found: {target_file}")


def compile_carla_data(dataroot, bsz, nworkers, shuffle=True, val_split=0.2, do_aug=True):
    """
    Creates dataloaders for the CARLA dataset.
    """
    # 1. Find all data files and sort them
    file_list = sort_filenames_by_number(glob(os.path.join(dataroot, "*.npy")))
    if not file_list:
        raise FileNotFoundError(f"No .npy files found in {dataroot}")

    # 2. Split into training and validation sets
    if val_split > 0 and val_split < 1.0:
        split_idx = int(len(file_list) * (1 - val_split))
        train_files = file_list[:split_idx]
        val_files = file_list[split_idx:]
        print(f"Found {len(file_list)} files. Split: {len(train_files)} train, {len(val_files)} val.")
    else:
        train_files = file_list
        val_files = []
        print(f"Found {len(file_list)} files. Using all for training.")

    # 3. Create Dataset objects
    traindata = CarlaDataset(data_files=train_files, do_aug=do_aug)
    valdata = CarlaDataset(data_files=val_files, do_aug=False) if val_files else None

    # 4. Create DataLoader objects
    trainloader = torch.utils.data.DataLoader(
        traindata,
        batch_size=bsz,
        shuffle=shuffle,
        num_workers=nworkers,
        drop_last=True,
        pin_memory=False)
    
    valloader = None
    if valdata:
        valloader = torch.utils.data.DataLoader(
            valdata,
            batch_size=bsz,
            shuffle=False, # No need to shuffle validation data
            num_workers=nworkers,
            drop_last=False,
            pin_memory=False)
            
    print('CARLA data ready.')
    return trainloader, valloader

