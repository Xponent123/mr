"""
Interactive CARLA Navigation
Click on BEV image to select goal, then see navigation in CARLA
"""

import numpy as np
import cv2
import math
import time
import sys

try:
    import carla
    CARLA_AVAILABLE = True
except ImportError:
    CARLA_AVAILABLE = False
    print("⚠️  CARLA module not found. Install with:")
    print("   pip install carla")
    print("   or download the .whl file from CARLA releases")

from planning import AStarPlanner


class CARLAInteractiveNavigator:
    def __init__(self, npy_file='000046.npy', bev_image_file='final_bev_data.png'):
        print("=" * 70)
        print("  🚗 CARLA INTERACTIVE NAVIGATOR  ")
        print("=" * 70)
        
        # Load BEV data
        print("\n📁 Loading BEV data...")
        self.data = np.load(npy_file, allow_pickle=True).item()
        
        # Get ego info
        world_t_ego = self.data["ego_transform"]
        ego_pos = world_t_ego[:3, -1]
        self.ego_cx, self.ego_cy, self.ego_cz = ego_pos
        self.ego_length, self.ego_width, self.ego_height = self.data["ego_dimensions"]
        
        # BEV parameters
        self.span_x, self.span_y = 200.0, 200.0
        self.resolution = 0.1
        
        # Load BEV image
        self.bev_image = cv2.imread(bev_image_file)
        if self.bev_image is None:
            raise ValueError(f"{bev_image_file} not found!")
        self.bev_image_rgb = cv2.cvtColor(self.bev_image, cv2.COLOR_BGR2RGB)
        
        # Display setup
        self.display_image = None
        self.scale_factor = 1.0
        self.goal_selected = False
        self.goal_pixel = None
        self.path_pixels = None
        
        # CARLA connection
        self.client = None
        self.world = None
        self.vehicle = None
        self.spectator = None
        
        # Obstacle vehicles - initialize before extraction
        self.obstacle_vehicles = []
        self.spawned_obstacles = []
        
        # Extract obstacle vehicles from data
        self.extract_obstacle_vehicles()
        
        print(f"✅ BEV loaded: {self.bev_image.shape}")
        print(f"   Ego position: ({self.ego_cx:.2f}, {self.ego_cy:.2f}, {self.ego_cz:.2f})")
        print(f"   Obstacle vehicles: {len(self.obstacle_vehicles)}")
        
        # Initialize planner
        ego_clearance = int(max(self.ego_length, self.ego_width) / (2 * self.resolution))
        self.planner = AStarPlanner(self.bev_image_rgb, safe_distance=2, ego_width_pixels=ego_clearance)
        print(f"✅ Path planner ready")
    
    def extract_obstacle_vehicles(self):
        """Extract obstacle vehicle data from .npy file."""
        print("   Extracting obstacle vehicles from data...")
        all_actor_ids = self.data["camera_wise_actor_ids"]
        non_visible_boxes = self.data.get("non_visible_all_3d", [])
        
        # Use dict to remove duplicates by actor_id
        unique_vehicles = {}
        
        for indx, per_cam_bb in enumerate(self.data["all_3d"]):
            non_visible_for_cam = non_visible_boxes[indx] if indx < len(non_visible_boxes) else []
            
            for number_of_box in range(per_cam_bb.shape[0]):
                # Extract bounding box information
                centre_x, centre_y, centre_z = per_cam_bb[number_of_box][0][0]
                w, l, h = per_cam_bb[number_of_box][1]
                transform_of_box = per_cam_bb[number_of_box][2]
                actor_id = all_actor_ids[indx][number_of_box]
                
                # Skip if non-visible
                is_non_visible = False
                for non_vis_box in non_visible_for_cam:
                    non_vis_center = non_vis_box[0][0]
                    if np.allclose([centre_x, centre_y, centre_z], non_vis_center, atol=0.01):
                        is_non_visible = True
                        break
                
                if is_non_visible:
                    continue
                
                # Get yaw angle
                R = transform_of_box.T[0:3, 0:3]
                if abs(R[0, 2]) < 1:
                    yaw = math.atan2(R[0, 1], R[0, 0])
                else:
                    yaw = 0
                yaw_deg = math.degrees(yaw)
                
                # Store unique vehicles by actor_id
                if actor_id not in unique_vehicles:
                    unique_vehicles[actor_id] = {
                        'x': centre_x,
                        'y': centre_y,
                        'z': centre_z,
                        'length': l,
                        'width': w,
                        'height': h,
                        'actor_id': actor_id,
                        'yaw': yaw_deg
                    }
        
        self.obstacle_vehicles = list(unique_vehicles.values())
        print(f"   ✓ Extracted {len(self.obstacle_vehicles)} unique obstacle vehicles")
        for v in self.obstacle_vehicles:
            print(f"      Actor {v['actor_id']}: ({v['x']:.1f}, {v['y']:.1f}, {v['z']:.1f})")
        
    def pixel_to_world(self, pixel_y, pixel_x):
        """Convert pixel to world coordinates."""
        relative_x = (pixel_x * self.resolution) - self.span_x / 2
        relative_y = (self.span_y / 2) - (pixel_y * self.resolution)
        
        world_x = relative_x + self.ego_cx
        world_y = relative_y + self.ego_cy
        world_z = self.ego_cz
        
        return world_x, world_y, world_z
    
    def connect_to_carla(self):
        """Connect to CARLA server."""
        if not CARLA_AVAILABLE:
            print("❌ CARLA module not available")
            return False
        
        print("\n🔗 Connecting to CARLA...")
        try:
            self.client = carla.Client('localhost', 2000)
            self.client.set_timeout(10.0)
            self.world = self.client.get_world()
            self.spectator = self.world.get_spectator()
            print(f"✅ Connected to CARLA (map: {self.world.get_map().name})")
            return True
        except Exception as e:
            print(f"❌ Failed to connect: {e}")
            print("   Make sure CARLA is running!")
            return False
    
    def find_or_spawn_vehicle(self):
        """Find existing vehicle or spawn a new one at ego position."""
        print("\n🚗 Setting up vehicle...")
        
        # Try to find existing vehicle
        vehicles = self.world.get_actors().filter('vehicle.*')
        
        if len(vehicles) > 0:
            # Use the first vehicle found
            self.vehicle = vehicles[0]
            print(f"✅ Using existing vehicle: {self.vehicle.type_id}")
            
            # Move it to ego position
            spawn_location = carla.Location(x=self.ego_cx, y=self.ego_cy, z=self.ego_cz + 1.0)
            spawn_rotation = carla.Rotation(pitch=0, yaw=0, roll=0)
            spawn_transform = carla.Transform(spawn_location, spawn_rotation)
            self.vehicle.set_transform(spawn_transform)
            print(f"   Moved to ego position: ({self.ego_cx:.2f}, {self.ego_cy:.2f})")
        else:
            # Spawn new vehicle
            blueprint_library = self.world.get_blueprint_library()
            vehicle_bp = blueprint_library.filter('vehicle.tesla.model3')[0]
            
            spawn_location = carla.Location(x=self.ego_cx, y=self.ego_cy, z=self.ego_cz + 1.0)
            spawn_rotation = carla.Rotation(pitch=0, yaw=0, roll=0)
            spawn_transform = carla.Transform(spawn_location, spawn_rotation)
            
            self.vehicle = self.world.try_spawn_actor(vehicle_bp, spawn_transform)
            if self.vehicle is None:
                print("❌ Failed to spawn vehicle")
                return False
            print(f"✅ Spawned new vehicle: {self.vehicle.type_id}")
        
        return True
    
    def move_camera_to_vehicle(self, distance=50.0, height=30.0):
        """Move spectator camera to follow vehicle."""
        if self.vehicle is None or self.spectator is None:
            return
        
        vehicle_transform = self.vehicle.get_transform()
        vehicle_location = vehicle_transform.location
        
        # Position camera above and behind vehicle
        spectator_location = carla.Location(
            x=vehicle_location.x - distance,
            y=vehicle_location.y,
            z=vehicle_location.z + height
        )
        
        # Look at vehicle
        spectator_rotation = carla.Rotation(
            pitch=-45,
            yaw=0,
            roll=0
        )
        
        spectator_transform = carla.Transform(spectator_location, spectator_rotation)
        self.spectator.set_transform(spectator_transform)
        print(f"📷 Camera positioned above vehicle")
    
    def spawn_obstacle_vehicles_in_carla(self):
        """Spawn actual vehicle actors at obstacle positions in CARLA."""
        print(f"\n🚗 Spawning {len(self.obstacle_vehicles)} obstacle vehicles...")
        
        blueprint_library = self.world.get_blueprint_library()
        vehicle_blueprints = [
            'vehicle.audi.a2',
            'vehicle.tesla.model3',
            'vehicle.nissan.patrol',
            'vehicle.dodge.charger_2020',
            'vehicle.bmw.grandtourer',
            'vehicle.mercedes.coupe',
            'vehicle.toyota.prius',
            'vehicle.chevrolet.impala'
        ]
        
        self.spawned_obstacles = []
        
        for idx, obs in enumerate(self.obstacle_vehicles):
            try:
                wx, wy, wz = obs['x'], obs['y'], obs['z']
                yaw = obs['yaw']
                actor_id = obs['actor_id']
                
                # Calculate distance from ego
                dist = math.sqrt((wx - self.ego_cx)**2 + (wy - self.ego_cy)**2)
                print(f"   Vehicle {actor_id} at ({wx:.1f}, {wy:.1f}) - distance: {dist:.1f}m")
                
                # Skip cars too far to avoid failing spawn
                if dist > 100:
                    print(f"      ⊗ Skipped (too far)")
                    continue
                
                # Choose vehicle blueprint (cycle through available ones)
                try:
                    bp_name = vehicle_blueprints[idx % len(vehicle_blueprints)]
                    bp_results = blueprint_library.filter(bp_name)
                    if len(bp_results) == 0:
                        bp = blueprint_library.filter('vehicle.*')[0]
                    else:
                        bp = bp_results[0]
                except:
                    bp = blueprint_library.filter('vehicle.*')[0]
                
                # Set color if possible
                if bp.has_attribute('color'):
                    colors = bp.get_attribute('color').recommended_values
                    if len(colors) > 0:
                        bp.set_attribute('color', colors[idx % len(colors)])
                
                # Create spawn transform with slight z offset
                spawn_location = carla.Location(x=wx, y=wy, z=wz + 0.5)
                spawn_rotation = carla.Rotation(pitch=0, yaw=yaw, roll=0)
                spawn_transform = carla.Transform(spawn_location, spawn_rotation)
                
                # Draw red marker at spawn location for debugging
                self.world.debug.draw_point(
                    spawn_location, 
                    size=0.3, 
                    color=carla.Color(255, 0, 0), 
                    life_time=120.0
                )
                
                # Try to spawn
                actor = self.world.try_spawn_actor(bp, spawn_transform)
                
                if actor:
                    self.spawned_obstacles.append(actor)
                    print(f"      ✓ Spawned {bp.id}")
                else:
                    print(f"      ✗ Failed to spawn (collision or invalid location)")
                    
            except Exception as e:
                print(f"      ✗ Error: {e}")
        
        print(f"\n✅ Successfully spawned {len(self.spawned_obstacles)}/{len(self.obstacle_vehicles)} obstacle vehicles!")
        
        if len(self.spawned_obstacles) == 0:
            print("⚠️  WARNING: No vehicles were spawned. You should see red markers at spawn locations.")

    
    def visualize_path_in_carla(self, path_world, lifetime=60.0):
        """Draw path in CARLA world."""
        debug = self.world.debug
        
        print(f"\n🎨 Visualizing path in CARLA...")
        
        # Draw waypoints
        for i, (x, y, z) in enumerate(path_world):
            location = carla.Location(x=x, y=y, z=z + 0.5)
            
            if i == 0:
                color = carla.Color(0, 255, 0, 255)  # Green start
            elif i == len(path_world) - 1:
                color = carla.Color(255, 0, 0, 255)  # Red goal
            else:
                color = carla.Color(0, 255, 255, 255)  # Cyan path
            
            if i % 3 == 0 or i == 0 or i == len(path_world) - 1:
                debug.draw_point(location, size=0.15, color=color, life_time=lifetime)
        
        # Draw connecting lines
        for i in range(len(path_world) - 1):
            loc1 = carla.Location(path_world[i][0], path_world[i][1], path_world[i][2] + 0.5)
            loc2 = carla.Location(path_world[i+1][0], path_world[i+1][1], path_world[i+1][2] + 0.5)
            debug.draw_line(loc1, loc2, thickness=0.15, color=carla.Color(0, 255, 255), life_time=lifetime)
        
        # Labels
        start_loc = carla.Location(path_world[0][0], path_world[0][1], path_world[0][2] + 3.0)
        end_loc = carla.Location(path_world[-1][0], path_world[-1][1], path_world[-1][2] + 3.0)
        debug.draw_string(start_loc, 'START', color=carla.Color(0, 255, 0), life_time=lifetime)
        debug.draw_string(end_loc, 'GOAL', color=carla.Color(255, 0, 0), life_time=lifetime)
        
        print(f"✅ Path visualized in CARLA!")
    
    def navigate_vehicle_along_path(self, path_world):
        """Navigate vehicle along the planned path."""
        print(f"\n🚗 Starting autonomous navigation...")
        print(f"   Waypoints: {len(path_world)}")
        print("   Press Ctrl+C to stop")
        
        waypoint_index = 0
        arrival_threshold = 2.0  # meters
        
        try:
            while waypoint_index < len(path_world):
                # Get current vehicle position
                vehicle_transform = self.vehicle.get_transform()
                vehicle_location = vehicle_transform.location
                
                # Target waypoint
                target_x, target_y, target_z = path_world[waypoint_index]
                target_location = carla.Location(x=target_x, y=target_y, z=target_z)
                
                # Calculate distance to target
                dx = target_x - vehicle_location.x
                dy = target_y - vehicle_location.y
                distance = math.sqrt(dx**2 + dy**2)
                
                # Check if reached waypoint
                if distance < arrival_threshold:
                    waypoint_index += 1
                    if waypoint_index < len(path_world):
                        print(f"   Waypoint {waypoint_index}/{len(path_world)} reached")
                    continue
                
                # Calculate steering angle
                vehicle_yaw = math.radians(vehicle_transform.rotation.yaw)
                target_angle = math.atan2(dy, dx)
                angle_diff = target_angle - vehicle_yaw
                
                # Normalize angle to [-pi, pi]
                while angle_diff > math.pi:
                    angle_diff -= 2 * math.pi
                while angle_diff < -math.pi:
                    angle_diff += 2 * math.pi
                
                # Control signals
                steer = np.clip(angle_diff * 1.5, -1.0, 1.0)
                
                if distance > 10.0:
                    throttle = 0.6
                elif distance > 5.0:
                    throttle = 0.4
                else:
                    throttle = 0.3
                
                # Apply control
                control = carla.VehicleControl()
                control.throttle = throttle
                control.steer = float(steer)
                control.brake = 0.0
                self.vehicle.apply_control(control)
                
                # Update camera
                if waypoint_index % 10 == 0:
                    self.move_camera_to_vehicle(distance=30.0, height=20.0)
                
                time.sleep(0.05)  # 20 Hz
            
            # Stop vehicle
            control = carla.VehicleControl()
            control.throttle = 0.0
            control.brake = 1.0
            self.vehicle.apply_control(control)
            
            print("\n✅ Navigation complete!")
            print("   Vehicle has reached the goal")
            
        except KeyboardInterrupt:
            print("\n⚠️  Navigation stopped by user")
            control = carla.VehicleControl()
            control.throttle = 0.0
            control.brake = 1.0
            self.vehicle.apply_control(control)
    
    def mouse_callback(self, event, x, y, flags, param):
        """Handle mouse clicks on BEV image."""
        if event == cv2.EVENT_LBUTTONDOWN:
            # Convert display coords to original image coords
            orig_x = int(x / self.scale_factor)
            orig_y = int(y / self.scale_factor)
            
            print(f"\n📍 Goal selected at pixel: ({orig_y}, {orig_x})")
            
            # Plan path
            print("🗺️  Planning path...")
            self.path_pixels = self.planner.plan_path((orig_y, orig_x))
            
            if self.path_pixels is None:
                print("❌ No path found to this goal!")
                # Draw X marker on display
                vis_image = self.display_image.copy()
                cv2.drawMarker(vis_image, (x, y), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 20, 2)
                cv2.imshow('BEV - Click to select goal', vis_image)
            else:
                self.goal_pixel = (orig_y, orig_x)
                self.goal_selected = True
                
                # Calculate path distance
                path_dist = sum(
                    math.sqrt((self.path_pixels[i+1][0]-self.path_pixels[i][0])**2 + 
                             (self.path_pixels[i+1][1]-self.path_pixels[i][1])**2)
                    for i in range(len(self.path_pixels)-1)
                ) * self.resolution
                
                print(f"✅ Path found: {len(self.path_pixels)} waypoints, {path_dist:.2f}m")
                
                # Draw path on display
                self.draw_path_on_display()
    
    def draw_path_on_display(self):
        """Draw the planned path on the display image."""
        vis_image = self.display_image.copy()
        
        if self.path_pixels is not None:
            # Draw path
            for i in range(len(self.path_pixels) - 1):
                pt1_y, pt1_x = self.path_pixels[i]
                pt2_y, pt2_x = self.path_pixels[i + 1]
                
                # Scale to display coordinates
                pt1 = (int(pt1_x * self.scale_factor), int(pt1_y * self.scale_factor))
                pt2 = (int(pt2_x * self.scale_factor), int(pt2_y * self.scale_factor))
                
                cv2.line(vis_image, pt1, pt2, (0, 255, 255), 2)
            
            # Draw start (green circle)
            start_y, start_x = self.path_pixels[0]
            start_pt = (int(start_x * self.scale_factor), int(start_y * self.scale_factor))
            cv2.circle(vis_image, start_pt, 8, (0, 255, 0), -1)
            
            # Draw goal (red circle)
            goal_y, goal_x = self.path_pixels[-1]
            goal_pt = (int(goal_x * self.scale_factor), int(goal_y * self.scale_factor))
            cv2.circle(vis_image, goal_pt, 8, (0, 0, 255), -1)
        
        cv2.imshow('BEV - Click to select goal', vis_image)
    
    def show_bev_for_goal_selection(self):
        """Show BEV image and wait for user to select goal."""
        print("\n" + "=" * 70)
        print("📍 GOAL SELECTION")
        print("=" * 70)
        print("Click on the BEV image to select your goal destination")
        print("Press 'q' to quit without selecting")
        
        # Scale image to fit screen
        max_display_size = 1000
        height, width = self.bev_image.shape[:2]
        
        if max(height, width) > max_display_size:
            self.scale_factor = max_display_size / max(height, width)
            new_width = int(width * self.scale_factor)
            new_height = int(height * self.scale_factor)
            self.display_image = cv2.resize(self.bev_image, (new_width, new_height))
        else:
            self.scale_factor = 1.0
            self.display_image = self.bev_image.copy()
        
        # Show window
        cv2.namedWindow('BEV - Click to select goal')
        cv2.setMouseCallback('BEV - Click to select goal', self.mouse_callback)
        cv2.imshow('BEV - Click to select goal', self.display_image)
        
        # Wait for goal selection
        while not self.goal_selected:
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("❌ Goal selection cancelled")
                cv2.destroyAllWindows()
                return False
        
        cv2.destroyAllWindows()
        return True
    
    def run(self):
        """Main execution flow."""
        # Step 1: Show BEV and wait for goal selection
        if not self.show_bev_for_goal_selection():
            return
        
        # Step 2: Connect to CARLA
        if not self.connect_to_carla():
            print("\n⚠️  Could not connect to CARLA")
            print("   Path was planned but cannot visualize in CARLA")
            return
        
        # Step 3: Setup vehicle
        if not self.find_or_spawn_vehicle():
            print("❌ Could not setup vehicle")
            return
        
        # Step 4: Move camera to vehicle
        self.move_camera_to_vehicle()
        time.sleep(1)  # Give camera time to move
        
        # Step 5: Convert path to world coordinates
        path_world = []
        for py, px in self.path_pixels:
            wx, wy, wz = self.pixel_to_world(py, px)
            path_world.append((wx, wy, wz))
        
        # Step 6: Spawn obstacle vehicles in CARLA
        self.spawn_obstacle_vehicles_in_carla()
        time.sleep(0.5)  # Wait for vehicles to spawn
        
        # Step 7: Visualize path in CARLA
        self.visualize_path_in_carla(path_world, lifetime=120.0)
        
        # Step 8: Ask if user wants autonomous navigation
        print("\n" + "=" * 70)
        response = input("🚗 Start autonomous navigation? (y/n): ").strip().lower()
        
        if response == 'y':
            self.navigate_vehicle_along_path(path_world)
        else:
            print("✅ Path visualization complete")
            print("   Path will remain visible in CARLA for 2 minutes")


    def cleanup(self):
        """Clean up spawned vehicles."""
        if len(self.spawned_obstacles) > 0:
            print(f"\n🧹 Cleaning up {len(self.spawned_obstacles)} spawned vehicles...")
            for vehicle in self.spawned_obstacles:
                try:
                    vehicle.destroy()
                except:
                    pass
            print("✅ Cleanup complete")


def main():
    navigator = None
    try:
        navigator = CARLAInteractiveNavigator()
        navigator.run()
    except KeyboardInterrupt:
        print("\n⚠️  Interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        if navigator is not None:
            navigator.cleanup()


if __name__ == "__main__":
    main()
