import numpy as np
from numpy.linalg import inv
from PIL import Image
import matplotlib.pyplot as plt
import cv2
import math
from typing import List
import open3d as o3d
import random
from bev_processing import create_corners,redbev

vibrant_colors = {
    0: [200, 150, 220], 1: [150, 220, 190], 2: [220, 190, 150], 3: [120, 255, 180],
    4: [255, 120, 180], 5: [180, 255, 120], 6: [100, 200, 255], 7: [200, 100, 255],
    8: [255, 200, 100], 9: [175, 255, 255], 10: [255, 175, 255], 11: [255, 255, 175],
    12: [130, 240, 200], 13: [240, 130, 200], 14: [200, 240, 130], 15: [160, 255, 230],
    16: [255, 160, 230], 17: [230, 255, 160], 18: [110, 220, 250], 19: [220, 110, 250],
    20: [250, 220, 110], 21: [190, 140, 255], 22: [140, 190, 255], 23: [255, 140, 190],
    24: [125, 200, 245], 25: [200, 125, 245], 26: [245, 200, 125], 27: [165, 255, 185],
    28: [255, 165, 185], 29: [185, 255, 165], 30: [100, 150, 200], 31: [150, 100, 200],
    32: [200, 150, 100], 33: [170, 250, 210], 34: [250, 170, 210], 35: [210, 250, 170],
    36: [120, 220, 240], 37: [220, 120, 240], 38: [240, 220, 120], 39: [140, 170, 255],
    40: [170, 140, 255], 41: [255, 140, 170], 42: [190, 255, 150], 43: [255, 190, 150],
    44: [150, 255, 190], 45: [110, 180, 255], 46: [180, 110, 255], 47: [255, 180, 110],
    48: [135, 255, 215], 49: [255, 135, 215], 50: [215, 255, 135], 51: [160, 200, 230],
    52: [200, 160, 230], 53: [230, 200, 160], 54: [105, 195, 255], 55: [195, 105, 255],
    56: [255, 195, 105], 57: [155, 240, 175], 58: [240, 155, 175], 59: [175, 240, 155],
    60: [120, 160, 220], 61: [160, 120, 220], 62: [220, 160, 120], 63: [180, 255, 200],
    64: [255, 180, 200], 65: [200, 255, 180], 66: [140, 220, 255], 67: [220, 140, 255],
    68: [255, 220, 140], 69: [190, 150, 240], 70: [150, 190, 240], 71: [240, 150, 190],
    72: [115, 255, 165], 73: [255, 115, 165], 74: [165, 255, 115], 75: [200, 110, 230],
    76: [110, 200, 230], 77: [230, 110, 200], 78: [150, 250, 200], 79: [250, 150, 200],
    80: [200, 250, 150], 81: [100, 220, 190], 82: [220, 100, 190], 83: [190, 220, 100],
    84: [170, 130, 255], 85: [130, 170, 255], 86: [255, 130, 170], 87: [145, 255, 235],
    88: [255, 145, 235], 89: [235, 255, 145], 90: [180, 120, 250], 91: [120, 180, 250],
    92: [250, 120, 180], 93: [195, 245, 165], 94: [245, 195, 165], 95: [165, 245, 195],
    96: [130, 200, 255], 97: [200, 130, 255], 98: [255, 200, 130], 99: [100, 100, 255]
}



def get_rpy_from_matrix(matrix):
    if not isinstance(matrix, np.ndarray) or matrix.shape != (4, 4):
        print("Input must be a 4x4 numpy array.")
        return None, None, None

    R = matrix[0:3, 0:3]

    if abs(R[0, 2]) < 1:
        pitch = -math.asin(R[0, 2])
        yaw = math.atan2(R[0, 1], R[0, 0])
        roll = math.atan2(R[1, 2], R[2, 2])
    else:
        if R[0, 2] == 1:
            pitch = -math.pi / 2
            yaw = math.atan2(R[1, 0], R[1, 1])
            roll = 0
        else:
            pitch = math.pi / 2
            yaw = math.atan2(R[1, 0], R[1, 1])
            roll = 0

    roll_deg = math.degrees(roll)
    pitch_deg = math.degrees(pitch)
    yaw_deg = math.degrees(yaw)

    return roll_deg, pitch_deg, yaw_deg

def inverse_homogeneous_matrix(matrix):
    assert matrix.shape == (4, 4), "Input must be a 4x4 matrix."
    
    rotation = matrix[:3, :3]
    translation = matrix[:3, 3]
    
    inv_rotation = rotation.T
    inv_translation = -np.dot(inv_rotation, translation)
    
    inverse_matrix = np.eye(4)
    inverse_matrix[:3, :3] = inv_rotation
    inverse_matrix[:3, 3] = inv_translation.reshape(3,)
    
    return inverse_matrix

def multiply_T_matrices(matrix1, matrix2):
    if matrix1.shape != (4, 4) or matrix2.shape != (4, 4):
        raise ValueError("Both inputs must be 4x4 matrices.")
    result = np.dot(matrix1, matrix2)
    return result

def get_rots_trans_from_T(P):
    return P[:3, :3], P[:3, -1]

def add_rot_trans(rot, trans):
        temp = np.zeros((4,4))
        temp[:3, :3] = rot
        temp[:3, -1] = trans.reshape(3,)
        temp[3,3] = 1.0
        return temp

def get_unique_vehicle_data(all_vehicles_data):
    unique_tuples_set = set()
    
    for vehicle_data in all_vehicles_data:
        # Extract the numpy array, which is the 8th element (index 7).
        transform_of_box = vehicle_data[7]
        
        # Convert the numpy array to a hashable tuple of tuples.
        # This is a critical step to avoid the TypeError.
        hashable_transform = tuple(map(tuple, transform_of_box))

        # Create a new list with the hashable transform.
        # The other elements (floats/ints) are already hashable.
        hashable_row = vehicle_data[:7] + [hashable_transform]
        
        # Add the entire row (as a tuple) to the set.
        unique_tuples_set.add(tuple(hashable_row))

    # Convert the unique tuples back into a list of lists,
    # restoring the numpy array from the tuple of tuples.
    unique_list_of_lists = []
    for hashable_row_tuple in unique_tuples_set:
        # Get the original data types back
        vehicle_list = list(hashable_row_tuple)
        
        # The last element is the tuple of tuples, convert it back to a numpy array.
        vehicle_list[7] = np.array(vehicle_list[7])
        
        unique_list_of_lists.append(vehicle_list)
    
    return unique_list_of_lists

def create_bounding_boxes(vehicles_data):
    
    def get_box_corners(cx, cy, cz, length, width, height, yaw_deg):
        """
        Calculate 8 corners of a 3D bounding box.
        
        Returns corners in order:
        Bottom face: front-left, front-right, back-right, back-left
        Top face: front-left, front-right, back-right, back-left
        """
        # Convert yaw from degrees to radians
        yaw = np.radians(yaw_deg)
        
        # Half dimensions
        l_half = length / 2
        w_half = width / 2
        h_half = height / 2
        
        # Define box corners relative to center (before rotation)
        # Assuming vehicle coordinate system: x-forward, y-left, z-up
        corners = np.array([
            # Bottom face (z = -h_half)
            [l_half, -w_half, -h_half],   # front-right
            [l_half, w_half, -h_half],    # front-left
            [-l_half, w_half, -h_half],   # back-left
            [-l_half, -w_half, -h_half],  # back-right
            # Top face (z = h_half)
            [l_half, -w_half, h_half],    # front-right
            [l_half, w_half, h_half],     # front-left
            [-l_half, w_half, h_half],    # back-left
            [-l_half, -w_half, h_half]    # back-right
        ])
        
        # Rotation matrix around z-axis (yaw)
        cos_yaw = np.cos(yaw)
        sin_yaw = np.sin(yaw)
        rotation_matrix = np.array([
            [cos_yaw, -sin_yaw, 0],
            [sin_yaw, cos_yaw, 0],
            [0, 0, 1]
        ])
        
        # Apply rotation
        rotated_corners = corners @ rotation_matrix.T
        
        # Translate to center position
        rotated_corners += np.array([cx, cy, cz])
        
        return rotated_corners
    
    def create_box_lineset(corners):
        """
        Create Open3D LineSet from box corners.
        """
        # Define the 12 edges of a box
        lines = [
            # Bottom face edges
            [0, 1], [1, 2], [2, 3], [3, 0],
            # Top face edges
            [4, 5], [5, 6], [6, 7], [7, 4],
            # Vertical edges
            [0, 4], [1, 5], [2, 6], [3, 7]
        ]
        
        # Create LineSet
        line_set = o3d.geometry.LineSet()
        line_set.points = o3d.utility.Vector3dVector(corners)
        line_set.lines = o3d.utility.Vector2iVector(lines)
        
        # Set colors (optional - you can customize this)
        colors = [[1, 0, 0] for _ in range(len(lines))]  # Red color
        line_set.colors = o3d.utility.Vector3dVector(colors)
        
        return line_set
    
    # Process all vehicles
    bounding_boxes = []
    
    for vehicle in vehicles_data:
        cx, cy, cz, length, width, height, actor_id, yaw = vehicle
        
        # Get 8 corners of the box
        corners = get_box_corners(cx, cy, cz, length, width, height, yaw)
        
        # Create LineSet
        box_lineset = create_box_lineset(corners)
        
        bounding_boxes.append(box_lineset)
    
    return bounding_boxes


def generate_bright_colors():
    colors = [
        [255, 0, 0],     # Red
        [0, 255, 0],     # Green  
        [0, 0, 255],     # Blue
        [255, 255, 0],   # Yellow
        [255, 0, 255],   # Magenta
        [0, 255, 255],   # Cyan
        [255, 128, 0],   # Orange
        [128, 255, 0],   # Lime
        [0, 255, 128],   # Spring Green
        [0, 128, 255],   # Sky Blue
        [128, 0, 255],   # Purple
        [255, 0, 128],   # Pink
        [255, 192, 0],   # Gold
        [192, 255, 0],   # Chartreuse
        [0, 255, 192],   # Aquamarine
        [0, 192, 255],   # Deep Sky Blue
        [192, 0, 255],   # Blue Violet
        [255, 0, 192],   # Deep Pink
        [255, 64, 64],   # Light Red
        [64, 255, 64],   # Light Green
        [64, 64, 255],   # Light Blue
        [255, 255, 64],  # Light Yellow
        [255, 64, 255],  # Light Magenta
        [64, 255, 255],  # Light Cyan
        [255, 160, 64],  # Light Orange
        [160, 255, 64],  # Light Lime
        [64, 255, 160],  # Light Spring Green
        [64, 160, 255],  # Light Sky Blue
        [160, 64, 255],  # Light Purple
        [255, 64, 160],  # Light Pink
        [255, 224, 64],  # Light Gold
        [224, 255, 64],  # Light Chartreuse
        [64, 255, 224],  # Light Aquamarine
        [64, 224, 255],  # Light Deep Sky Blue
        [224, 64, 255],  # Light Blue Violet
        [255, 64, 224],  # Light Deep Pink
        [255, 128, 128], # Coral
        [128, 255, 128], # Light Green
        [128, 128, 255], # Light Blue
        [255, 255, 128], # Light Yellow
    ]
    return colors

def create_bev_instance_segmentation(unique_list, span_x, span_y, resolution):
    # Image dimensions
    img_width = int(span_x / resolution)
    img_height = int(span_y / resolution)
    
    bev_image = np.zeros((img_height, img_width, 3), dtype=np.uint8)
    
    ego_vehicle = unique_list[-1]
    ego_cx, ego_cy = ego_vehicle[0], ego_vehicle[1]
    
    bright_colors = generate_bright_colors()
    
    def world_to_pixel(world_x, world_y):
        """Convert world coordinates to pixel coordinates with ego at center."""
        # Translate so ego is at center
        relative_x = world_x - ego_cx
        relative_y = world_y - ego_cy
        
        # Convert to pixel coordinates (origin at top-left)
        pixel_x = int((relative_x + span_x/2) / resolution)
        pixel_y = int((span_y/2 - relative_y) / resolution)  # Flip Y axis
        
        return pixel_x, pixel_y
    
    def draw_rotated_rectangle(img, center_x, center_y, width, length, yaw_deg, color):
        """Draw a filled rotated shape with irregular edges on the image."""
        # from bev_processing import create_corners
        
        # Convert center to pixel coordinates
        center_px, center_py = world_to_pixel(center_x, center_y)
        
        # Check if center is within image bounds
        if (center_px < 0 or center_px >= img_width or 
            center_py < 0 or center_py >= img_height):
            return  # Skip if outside image
        
        # Convert dimensions to pixels
        width_px = int(width / resolution)
        length_px = int(length / resolution)
        
        # Convert yaw to radians
        yaw_rad = math.radians(yaw_deg)
        
        # Check if this is the ego vehicle (white color)
        is_ego = (color == [255, 255, 255])
        
        # Get corners using the imported function
        half_length = length_px / 2
        half_width = width_px / 2
        corners = create_corners(half_length, half_width, is_ego)
        
        # Rotation matrix
        cos_yaw = math.cos(yaw_rad)
        sin_yaw = math.sin(yaw_rad)
        rotation_matrix = np.array([
            [cos_yaw, -sin_yaw],
            [sin_yaw, cos_yaw]
        ])
        
        # Rotate corners
        rotated_corners = corners @ rotation_matrix.T
        
        # Translate to center position
        rotated_corners[:, 0] += center_px
        rotated_corners[:, 1] += center_py
        
        # Convert to integer coordinates
        rotated_corners = rotated_corners.astype(np.int32)
        
        # Draw filled polygon
        cv2.fillPoly(img, [rotated_corners], color)
    
    # Draw all vehicles except ego
    for i, vehicle in enumerate(unique_list[:-1]):  # Exclude ego (last index)
        cx, cy, cz, length, width, height, actor_id, yaw = vehicle
        
        # Use red color for all obstacle vehicles
        color = [255, 0, 0]  # Red
        
        # Draw vehicle rectangle
        draw_rotated_rectangle(bev_image, cx, cy, width, length, yaw, color)
    
    # Draw ego vehicle in white (last)
    ego_cx, ego_cy, ego_cz, ego_length, ego_width, ego_height, ego_actor_id, ego_yaw = ego_vehicle
    ego_color = [255, 255, 255]  # White for ego
    draw_rotated_rectangle(bev_image, ego_cx, ego_cy, ego_width, ego_length, ego_yaw, ego_color)
    
    return bev_image

def get_bev_parameters():
    print("Enter BEV parameters:")
    span_x = float(input("Span X (meters, e.g., 100): "))
    span_y = float(input("Span Y (meters, e.g., 100): "))
    resolution = float(input("Resolution (meters/pixel, e.g., 0.1): "))
    return span_x, span_y, resolution

def save_bev_image(bev_image, filename="bev_instance_segmentation.png"):
    bev_bgr = cv2.cvtColor(bev_image, cv2.COLOR_RGB2BGR)
    cv2.imwrite(filename, bev_bgr)
    print(f"BEV image saved as {filename}")

def display_bev_image(bev_image, window_name="BEV Instance Segmentation"):
    bev_bgr = cv2.cvtColor(bev_image, cv2.COLOR_RGB2BGR)
    cv2.imshow(window_name, bev_bgr)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def superimpose_images(arr1, arr2):
    result = arr1.copy()
    threshold = 10
    arr2_mask = np.any(arr2 > threshold, axis=2)
    result[arr2_mask] = arr2[arr2_mask]
    return result


if __name__ == "__main__":
    # Load data
    data = np.load('/home/jainil.bavishi/Documents/simple_bev/data_bev/000066.npy', allow_pickle=True).item()
    print(f"Loaded data keys: {list(data.keys())}")

    custom_bev_img = cv2.cvtColor(data["custom_bev_image"], cv2.COLOR_BGR2RGB)
    cv2.imwrite("custom_bev.png", custom_bev_img)

    lidar_pts = data["lidar_data"]
    lidar_pts_local = lidar_pts[:, :3]
    world_T_lidar = data["lidar_ext"]

    l1 = world_T_lidar@lidar_pts.T
    l2 = l1.T
    l2 = l2[:, :3]
    
    all_actor_ids = data["camera_wise_actor_ids"]
    non_visible_boxes = data.get("non_visible_all_3d", [])
    
    all_vehicles_data = []
    single_box = []
    
    for indx, per_cam_bb in enumerate(data["all_3d"]):
        print(f"Camera {indx}: {per_cam_bb.shape[0]} bounding boxes")
        
        # Get non-visible boxes for this camera
        non_visible_for_cam = non_visible_boxes[indx] if indx < len(non_visible_boxes) else []
        
        for number_of_box in range(per_cam_bb.shape[0]):
            
            # Extract bounding box information
            centre_x, centre_y, centre_z = per_cam_bb[number_of_box][0][0] 
            
            w, l, h = per_cam_bb[number_of_box][1]
            transform_of_box = per_cam_bb[number_of_box][2]  # Box transformation matrix
            actor_id = all_actor_ids[indx][number_of_box]
            
            # Skip if this box is in non-visible list
            is_non_visible = False
            for non_vis_box in non_visible_for_cam:
                non_vis_center = non_vis_box[0][0]
                # Check if centers match (same box)
                if np.allclose([centre_x, centre_y, centre_z], non_vis_center, atol=0.01):
                    is_non_visible = True
                    break
            
            if is_non_visible:
                continue  # Skip this box
            
            _, _, yaw = get_rpy_from_matrix(transform_of_box.T)
            
            # Store vehicle data: [center_ego, dimensions, actor_id]
            all_vehicles_data.append([centre_x, centre_y, centre_z, 
                                    l, w, h, actor_id, yaw])
    
    # Convert Ego to world frame
    world_t_ego = data["ego_transform"]
    temp1 = world_t_ego[:3, -1]
    centre_x_of_ego, centre_y_of_ego, centre_z_of_ego = temp1
    l, w, h = data["ego_dimensions"]
    _, _, yaw = get_rpy_from_matrix(world_t_ego.T)
    
    
    arr = np.array(all_vehicles_data)
    unique_arr = np.unique(arr, axis=0)
    unique_list = unique_arr.tolist()
    
    # Filter vehicles
    filtered_list = []
    filter_range = 30.0
    
    for vehicle in unique_list:
        veh_x, veh_y = vehicle[0], vehicle[1]
        # Check if vehicle is within ±30m in both x and y from ego
        dx = abs(veh_x - centre_x_of_ego)
        dy = abs(veh_y - centre_y_of_ego)
        
        if dx <= filter_range and dy <= filter_range:
            filtered_list.append(vehicle)
    
    
    print(f"\nFiltered vehicles within 60x60m square around ego:")
    print(f"  Total vehicles: {len(unique_list)}")
    print(f"  Vehicles within range: {len(filtered_list)}")
    
    unique_list = filtered_list
    unique_list.append([centre_x_of_ego, centre_y_of_ego, centre_z_of_ego, l,w,h, 1000, yaw])
    
    box_lineset = create_bounding_boxes(unique_list)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(l2) # l3 is lidar pts in world frame only

    # Add coordinate frame at origin
    # size = length of axis, origin is (0,0,0)
    axis_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
        size=12.0, origin=[0, 0, 0]
    )

    # After your existing code where you have unique_list
    span_x = 200.0  # 100m total (±50m from ego)
    span_y = 200.0  # 100m total (±50m from ego)  
    resolution = 0.1 # 0.1 meters per pixel

    # with_bev = span_x/resolution

    # Generate BEV
    bev_image = create_bev_instance_segmentation(unique_list, span_x, span_y, resolution)

    # Add noise using the imported function from bev_processing module
    
    bev_image = redbev(bev_image)
    
    # Display or save
    #display_bev_image(bev_image)
    save_bev_image(bev_image, "my_bev.png")
    final_bev_data = superimpose_images(custom_bev_img, bev_image)
    save_bev_image(final_bev_data, "final_bev_data.png") 
    
    # Visualize
    o3d.visualization.draw_geometries([pcd, axis_frame, *box_lineset])
    


