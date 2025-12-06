import numpy as np
import cv2
from planning import AStarPlanner


class InteractivePlanner:
    """
    Interactive A* planner with mouse click for goal selection.
    """
    
    def __init__(self, bev_image_path: str, safe_distance: int = 3):
        # Load BEV image
        self.bev_image = cv2.imread(bev_image_path)
        if self.bev_image is None:
            raise ValueError(f"Could not load image: {bev_image_path}")
        
        # Convert BGR to RGB for planner
        bev_rgb = cv2.cvtColor(self.bev_image, cv2.COLOR_BGR2RGB)
        
        # Initialize planner
        self.planner = AStarPlanner(bev_rgb, safe_distance=safe_distance)
        
        # Calculate scale factor to fit image in window
        self.max_display_size = 800  # Maximum window dimension
        h, w = self.bev_image.shape[:2]
        self.scale = min(self.max_display_size / h, self.max_display_size / w)
        
        # If image is smaller than max size, don't upscale
        if self.scale > 1.0:
            self.scale = 1.0
        
        self.display_width = int(w * self.scale)
        self.display_height = int(h * self.scale)
        
        # Display image
        self.display_image = self.bev_image.copy()
        self.current_path = None
        
        print(f"Loaded BEV image with shape: {bev_rgb.shape}")
        print(f"Display scale: {self.scale:.3f} -> Display size: {self.display_width}x{self.display_height}")
        print(f"Ego position: {self.planner.ego_position}")
        print("\nInstructions:")
        print("- Left click to set goal and plan path")
        print("- Press 's' to save current visualization")
        print("- Press 'r' to reset")
        print("- Press 'q' to quit")
        print("- Press '+' to increase safe distance")
        print("- Press '-' to decrease safe distance")
    
    def mouse_callback(self, event, x, y, flags, param):
        """Handle mouse events."""
        if event == cv2.EVENT_LBUTTONDOWN:
            # Convert display coordinates back to original image coordinates
            orig_x = int(x / self.scale)
            orig_y = int(y / self.scale)
            
            # Plan path to clicked position
            goal = (orig_y, orig_x)  # Note: OpenCV uses (x, y) but image array uses (y, x)
            print(f"\nClicked at display ({x}, {y}) -> original ({orig_x}, {orig_y})")
            print(f"Planning path to goal: {goal}")
            
            # Plan path
            path = self.planner.plan_path(goal)
            
            if path is not None:
                print(f"Path found with {len(path)} waypoints")
                print(f"Path length: {len(path):.1f} pixels")
                self.current_path = path
                self.visualize()
            else:
                print("No path found to goal!")
                self.current_path = None
                self.display_image = self.bev_image.copy()
                # Draw X at goal to show it was invalid (in original coordinates)
                # Check why it failed
                if self.planner.obstacle_map[orig_y, orig_x] == 1:
                    print("  Reason: Goal is in obstacle or too close to obstacle")
                cv2.circle(self.display_image, (orig_x, orig_y), 5, (0, 0, 255), 2)
                cv2.line(self.display_image, (orig_x-10, orig_y-10), (orig_x+10, orig_y+10), (0, 0, 255), 2)
                cv2.line(self.display_image, (orig_x-10, orig_y+10), (orig_x+10, orig_y-10), (0, 0, 255), 2)
                self.show_scaled_image()
    
    def visualize(self):
        """Visualize current path."""
        self.display_image = self.bev_image.copy()
        
        if self.current_path is not None and len(self.current_path) > 0:
            # Draw path
            for i in range(len(self.current_path) - 1):
                y1, x1 = self.current_path[i]
                y2, x2 = self.current_path[i + 1]
                cv2.line(self.display_image, (x1, y1), (x2, y2), (0, 255, 255), 2)
            
            # Mark waypoints
            for i, (y, x) in enumerate(self.current_path):
                if i % 20 == 0:  # Mark every 20th waypoint
                    cv2.circle(self.display_image, (x, y), 3, (255, 0, 255), -1)
            
            # Mark start (green)
            start_y, start_x = self.current_path[0]
            cv2.circle(self.display_image, (start_x, start_y), 8, (0, 255, 0), -1)
            
            # Mark goal (red)
            goal_y, goal_x = self.current_path[-1]
            cv2.circle(self.display_image, (goal_x, goal_y), 8, (0, 0, 255), -1)
        
        self.show_scaled_image()
    
    def show_scaled_image(self):
        """Display the image with proper scaling."""
        if self.scale < 1.0:
            # Resize for display
            display = cv2.resize(self.display_image, (self.display_width, self.display_height), 
                                interpolation=cv2.INTER_AREA)
            cv2.imshow('A* Path Planning', display)
        else:
            cv2.imshow('A* Path Planning', self.display_image)
    
    def run(self):
        """Run interactive planner."""
        window_name = 'A* Path Planning'
        cv2.namedWindow(window_name)
        cv2.setMouseCallback(window_name, self.mouse_callback)
        
        # Initial display
        self.show_scaled_image()
        
        while True:
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('r'):
                # Reset
                self.display_image = self.bev_image.copy()
                self.current_path = None
                self.show_scaled_image()
                print("\nReset visualization")
            elif key == ord('s'):
                # Save
                if self.current_path is not None:
                    cv2.imwrite('planned_path_interactive.png', self.display_image)
                    print("\nSaved to planned_path_interactive.png")
                else:
                    print("\nNo path to save!")
            elif key == ord('+') or key == ord('='):
                # Increase safe distance
                self.planner.safe_distance += 1
                self.planner.obstacle_map = self.planner._create_obstacle_map()
                print(f"\nIncreased safe distance to {self.planner.safe_distance}")
                # Re-plan if there was a path
                if self.current_path is not None:
                    goal = self.current_path[-1]
                    self.current_path = self.planner.plan_path(goal)
                    self.visualize()
            elif key == ord('-') or key == ord('_'):
                # Decrease safe distance
                if self.planner.safe_distance > 0:
                    self.planner.safe_distance -= 1
                    self.planner.obstacle_map = self.planner._create_obstacle_map()
                    print(f"\nDecreased safe distance to {self.planner.safe_distance}")
                    # Re-plan if there was a path
                    if self.current_path is not None:
                        goal = self.current_path[-1]
                        self.current_path = self.planner.plan_path(goal)
                        self.visualize()
        
        cv2.destroyAllWindows()


def main():
    # Run interactive planner
    planner = InteractivePlanner("final_bev_data.png", safe_distance=3)
    planner.run()


if __name__ == "__main__":
    main()
