import numpy as np
import cv2
import heapq
from typing import List, Tuple, Optional


class AStarPlanner:
    """
    A* path planning algorithm for BEV images.
    Assumes:
    - White pixel [255, 255, 255] is the ego vehicle (start position)
    - Black pixels [0, 0, 0] are drivable areas
    - Colored pixels are obstacles (vehicles/obstacles)
    """
    
    def __init__(self, bev_image: np.ndarray, safe_distance: int = 5, ego_width_pixels: int = None):
        """
        Initialize A* planner.
        
        Args:
            bev_image: BEV image (H x W x 3) in RGB format
            safe_distance: Safety margin around obstacles in pixels
            ego_width_pixels: Width of ego vehicle in pixels (for path width checking)
        """
        self.bev_image = bev_image
        self.height, self.width = bev_image.shape[:2]
        self.safe_distance = safe_distance
        self.ego_width_pixels = ego_width_pixels
        
        # Create obstacle map
        self.obstacle_map = self._create_obstacle_map()
        
        # Find ego vehicle position (white pixel)
        self.ego_position = self._find_ego_position()
        
    def _create_obstacle_map(self) -> np.ndarray:
        """
        Create binary obstacle map.
        0 = drivable, 1 = obstacle
        Road (drivable) = light brown/tan pixels around [235, 206, 135]
        """
        # Identify light brown/tan pixels (drivable road area)
        # Road color is around [235, 206, 135] - allow some tolerance
        road_mask = (
            (self.bev_image[:, :, 0] >= 220) & (self.bev_image[:, :, 0] <= 240) &
            (self.bev_image[:, :, 1] >= 190) & (self.bev_image[:, :, 1] <= 220) &
            (self.bev_image[:, :, 2] >= 120) & (self.bev_image[:, :, 2] <= 150)
        )
        
        # Identify white pixels (ego vehicle) [255, 255, 255]
        white_mask = (self.bev_image[:, :, 0] == 255) & \
                     (self.bev_image[:, :, 1] == 255) & \
                     (self.bev_image[:, :, 2] == 255)
        
        # Drivable area is road OR ego vehicle
        drivable_mask = np.logical_or(road_mask, white_mask).astype(np.uint8)
        
        # OPTIMIZATION 1: Remove thin lines/noise from drivable area using morphological closing
        # This fills small holes and connects nearby drivable regions (use smaller kernel)
        morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        drivable_mask = cv2.morphologyEx(drivable_mask, cv2.MORPH_CLOSE, morph_kernel)
        
        # Obstacle map: 0 = drivable, 1 = obstacle (everything that's not road or ego)
        obstacle_map = np.logical_not(drivable_mask).astype(np.uint8)
        
        # OPTIMIZATION 2: Remove thin obstacle lines using morphological opening (small kernel)
        opening_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        obstacle_map = cv2.morphologyEx(obstacle_map, cv2.MORPH_OPEN, opening_kernel)
        
        # OPTIMIZATION 3: Dilate obstacles based on ego vehicle width + safety margin
        # This ensures paths are wide enough for the vehicle to pass through
        if self.ego_width_pixels is not None:
            # Use half the ego width + safety distance as dilation amount
            dilation_size = int(self.ego_width_pixels / 2) + self.safe_distance
        else:
            dilation_size = self.safe_distance
        
        if dilation_size > 0:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, 
                                              (2*dilation_size+1, 2*dilation_size+1))
            obstacle_map = cv2.dilate(obstacle_map, kernel, iterations=1)
        
        return obstacle_map
    
    def _find_ego_position(self) -> Tuple[int, int]:
        """
        Find the center of the ego vehicle (white pixels [255, 255, 255]).
        
        Returns:
            (y, x) tuple representing ego position in pixel coordinates
        """
        white_mask = (self.bev_image[:, :, 0] == 255) & \
                     (self.bev_image[:, :, 1] == 255) & \
                     (self.bev_image[:, :, 2] == 255)
        ego_pixels = np.argwhere(white_mask)
        
        if len(ego_pixels) == 0:
            raise ValueError("No ego vehicle (white pixels) found in BEV image")
        
        # Calculate centroid
        center_y = int(np.mean(ego_pixels[:, 0]))
        center_x = int(np.mean(ego_pixels[:, 1]))
        
        return (center_y, center_x)
    
    def heuristic(self, pos1: Tuple[int, int], pos2: Tuple[int, int]) -> float:
        """
        Calculate heuristic distance (Euclidean distance).
        
        Args:
            pos1: (y, x) position 1
            pos2: (y, x) position 2
            
        Returns:
            Euclidean distance between positions
        """
        return np.sqrt((pos1[0] - pos2[0])**2 + (pos1[1] - pos2[1])**2)
    
    def get_neighbors(self, pos: Tuple[int, int]) -> List[Tuple[int, int, float]]:
        """
        Get valid neighboring positions.
        Uses 8-connectivity (including diagonals).
        
        Args:
            pos: Current position (y, x)
            
        Returns:
            List of (y, x, cost) tuples for valid neighbors
        """
        y, x = pos
        neighbors = []
        
        # 8-directional movement: (dy, dx, cost)
        directions = [
            (-1, 0, 1.0),   # Up
            (1, 0, 1.0),    # Down
            (0, -1, 1.0),   # Left
            (0, 1, 1.0),    # Right
            (-1, -1, 1.414), # Up-Left (diagonal)
            (-1, 1, 1.414),  # Up-Right (diagonal)
            (1, -1, 1.414),  # Down-Left (diagonal)
            (1, 1, 1.414)    # Down-Right (diagonal)
        ]
        
        for dy, dx, cost in directions:
            new_y, new_x = y + dy, x + dx
            
            # Check if within bounds
            if 0 <= new_y < self.height and 0 <= new_x < self.width:
                # Check if not an obstacle
                if self.obstacle_map[new_y, new_x] == 0:
                    neighbors.append((new_y, new_x, cost))
        
        return neighbors
    
    def plan_path(self, goal: Tuple[int, int]) -> Optional[List[Tuple[int, int]]]:
        """
        Plan path from ego position to goal using A*.
        
        Args:
            goal: Goal position (y, x) in pixel coordinates
            
        Returns:
            List of (y, x) waypoints from start to goal, or None if no path found
        """
        start = self.ego_position
        
        # Check if goal is valid
        if not (0 <= goal[0] < self.height and 0 <= goal[1] < self.width):
            print(f"Goal {goal} is out of bounds")
            return None
        
        if self.obstacle_map[goal[0], goal[1]] == 1:
            print(f"Goal {goal} is in an obstacle")
            return None
        
        # Priority queue: (f_score, counter, position)
        # counter ensures FIFO for equal f_scores
        counter = 0
        open_set = [(0, counter, start)]
        counter += 1
        
        # Track best path
        came_from = {}
        
        # Cost from start to node
        g_score = {start: 0}
        
        # Estimated total cost
        f_score = {start: self.heuristic(start, goal)}
        
        # Track visited nodes
        closed_set = set()
        
        while open_set:
            # Get node with lowest f_score
            _, _, current = heapq.heappop(open_set)
            
            # Check if reached goal
            if current == goal:
                return self._reconstruct_path(came_from, current)
            
            if current in closed_set:
                continue
                
            closed_set.add(current)
            
            # Explore neighbors
            for neighbor_y, neighbor_x, move_cost in self.get_neighbors(current):
                neighbor = (neighbor_y, neighbor_x)
                
                if neighbor in closed_set:
                    continue
                
                # Calculate tentative g_score
                tentative_g = g_score[current] + move_cost
                
                # If this path is better
                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f = tentative_g + self.heuristic(neighbor, goal)
                    f_score[neighbor] = f
                    
                    heapq.heappush(open_set, (f, counter, neighbor))
                    counter += 1
        
        # No path found
        print("No path found to goal")
        return None
    
    def _reconstruct_path(self, came_from: dict, current: Tuple[int, int]) -> List[Tuple[int, int]]:
        """
        Reconstruct path from start to goal.
        
        Args:
            came_from: Dictionary mapping each node to its predecessor
            current: Goal node
            
        Returns:
            List of (y, x) waypoints from start to goal
        """
        path = [current]
        while current in came_from:
            current = came_from[current]
            path.append(current)
        path.reverse()
        return path
    
    def smooth_path(self, path: List[Tuple[int, int]], max_points: int = 100) -> List[Tuple[int, int]]:
        """
        Smooth path by reducing waypoints while maintaining clearance.
        
        Args:
            path: Original path with all waypoints
            max_points: Maximum number of points in smoothed path
            
        Returns:
            Smoothed path with fewer waypoints
        """
        if path is None or len(path) <= 2:
            return path
        
        # Sample path at regular intervals
        if len(path) > max_points:
            indices = np.linspace(0, len(path)-1, max_points, dtype=int)
            smoothed = [path[i] for i in indices]
        else:
            smoothed = path
        
        return smoothed
    
    def visualize_path(self, path: Optional[List[Tuple[int, int]]], 
                       save_path: str = "planned_path.png"):
        """
        Visualize the planned path on the BEV image.
        
        Args:
            path: List of waypoints or None
            save_path: Path to save the visualization
        """
        # Create visualization image
        vis_image = self.bev_image.copy()
        
        if path is not None and len(path) > 0:
            # Draw path
            for i in range(len(path) - 1):
                y1, x1 = path[i]
                y2, x2 = path[i + 1]
                cv2.line(vis_image, (x1, y1), (x2, y2), (0, 255, 255), 2)  # Cyan line
            
            # Mark start (green circle)
            start_y, start_x = path[0]
            cv2.circle(vis_image, (start_x, start_y), 5, (0, 255, 0), -1)
            
            # Mark goal (red circle)
            goal_y, goal_x = path[-1]
            cv2.circle(vis_image, (goal_x, goal_y), 5, (255, 0, 0), -1)
        
        # Convert RGB to BGR for OpenCV
        vis_bgr = cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR)
        cv2.imwrite(save_path, vis_bgr)
        print(f"Path visualization saved to {save_path}")
        
        return vis_image
    
    def visualize_obstacle_map(self, save_path: str = "obstacle_map.png"):
        """
        Visualize the obstacle map.
        
        Args:
            save_path: Path to save the visualization
        """
        # Create visualization (0=black/drivable, 255=white/obstacle)
        obstacle_vis = (self.obstacle_map * 255).astype(np.uint8)
        
        # Mark ego position
        ego_y, ego_x = self.ego_position
        cv2.circle(obstacle_vis, (ego_x, ego_y), 5, 128, -1)
        
        cv2.imwrite(save_path, obstacle_vis)
        print(f"Obstacle map saved to {save_path}")


def main():
    """
    Example usage of A* path planner.
    """
    # Load BEV image generated from roh.py
    bev_image = cv2.imread("final_bev_data.png")
    
    if bev_image is None:
        print("Error: Could not load BEV image. Please run roh.py first to generate final_bev_data.png")
        return
    
    # Convert BGR to RGB
    bev_image = cv2.cvtColor(bev_image, cv2.COLOR_BGR2RGB)
    
    print(f"Loaded BEV image with shape: {bev_image.shape}")
    
    # Initialize A* planner
    planner = AStarPlanner(bev_image, safe_distance=5)
    
    print(f"Ego position found at: {planner.ego_position}")
    
    # Visualize obstacle map
    planner.visualize_obstacle_map("obstacle_map.png")
    
    # Define goal position (example: 200 pixels ahead of ego)
    # You can modify this to any desired goal position
    ego_y, ego_x = planner.ego_position
    goal_y = max(0, ego_y - 200)  # Move forward (up in image coordinates)
    goal_x = ego_x  # Keep same x position
    
    goal = (goal_y, goal_x)
    print(f"Planning path to goal: {goal}")
    
    # Plan path
    path = planner.plan_path(goal)
    
    if path is not None:
        print(f"Path found with {len(path)} waypoints")
        print(f"Path length: {len(path)} pixels")
        
        # Visualize path
        planner.visualize_path(path, "planned_path.png")
        
        # Print first few waypoints
        print("\nFirst 10 waypoints:")
        for i, waypoint in enumerate(path[:10]):
            print(f"  {i}: {waypoint}")
    else:
        print("No path found!")
        # Still visualize (without path)
        planner.visualize_path(None, "planned_path.png")


if __name__ == "__main__":
    main()
