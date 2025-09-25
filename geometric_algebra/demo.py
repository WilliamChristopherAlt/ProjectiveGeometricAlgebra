import pygame
import numpy as np
import math
from geometric import *

class Camera:
    def __init__(self, geometry, position, yaw, pitch, hfov, aspect, viewport_width, viewport_height):
        self.geometry = geometry
        self.position = np.array(position, dtype=float)
        self.yaw = yaw
        self.pitch = pitch
        self.hfov = hfov
        self.aspect = aspect
        self.viewport_width = viewport_width
        self.viewport_height = viewport_height
        self.move_speed = 5.0
        self.mouse_sensitivity = 0.1

        
        # Cache direction vectors
        self._update_direction_vectors()

    def _update_direction_vectors(self):
        """Update the camera's direction vectors based on yaw and pitch"""
        yaw_rad = math.radians(self.yaw)
        pitch_rad = math.radians(self.pitch)
        
        # Forward direction
        self.forward = np.array([
            math.sin(yaw_rad) * math.cos(pitch_rad),
            math.sin(pitch_rad),
            -math.cos(yaw_rad) * math.cos(pitch_rad)
        ])
        
        # Right vector
        self.right = np.array([-self.forward[2], 0, self.forward[0]])
        self.right = self.right / np.linalg.norm(self.right)
        
        # Up vector
        self.up = np.cross(self.right, self.forward)
        self.up = self.up / np.linalg.norm(self.up)

    def viewplane(self):
        """Create the camera's view plane as a Subspace using three points"""
        # Three points in the view plane:
        # 1. position + forward
        # 2. position + forward + up
        # 3. position + forward + right
        point1 = self.position + self.forward
        point2 = self.position + self.forward + self.up
        point3 = self.position + self.forward + self.right
        
        return self.geometry.plane_from_points(point1, point2, point3)

    def position_subspace(self):
        """Get the camera position as a Subspace"""
        return self.geometry.point(self.position)

    def process_keyboard(self, keys, dt):
        """Process keyboard input for camera movement"""
        move_distance = self.move_speed * dt
        
        # WASD movement
        flat_forward = np.array([self.forward[0], 0, self.forward[2]])
        flat_forward = flat_forward / np.linalg.norm(flat_forward)
        
        if keys[pygame.K_w]:
            if keys[pygame.K_LSHIFT]:
                # Shift+W: move up
                self.position[1] += move_distance
            else:
                # W: move forward (horizontal only)
                self.position += flat_forward * move_distance
                
        if keys[pygame.K_s]:
            if keys[pygame.K_LSHIFT]:
                # Shift+S: move down
                self.position[1] -= move_distance
            else:
                # S: move backward (horizontal only)
                self.position -= flat_forward * move_distance
                
        if keys[pygame.K_a]:
            # A: strafe left
            self.position -= self.right * move_distance
            
        if keys[pygame.K_d]:
            # D: strafe right
            self.position += self.right * move_distance
            
        self._update_direction_vectors()

    def process_mouse(self, xoffset, yoffset):
        """Process mouse input for camera rotation"""
        xoffset *= self.mouse_sensitivity
        yoffset *= self.mouse_sensitivity
        
        self.yaw += xoffset
        self.pitch -= yoffset
        
        # Constrain pitch to prevent camera flipping
        self.pitch = max(-89.0, min(89.0, self.pitch))
        
        self._update_direction_vectors()

class World:
    def __init__(self, geometry, geometry_3d):
        """
        Initialize world with 4D hypercube points and their connections.
        
        Args:
            geometry: GeometricSystem instance for 4D
            geometry_3d: GeometricSystem instance for 3D
        """
        self.geometry = geometry
        self.geometry_3d = geometry_3d
        
        # 4D hypercube vertices (tesseract)
        hypercube_points = []
        for i in range(16):
            x = (i & 1) * 2 - 1
            y = ((i >> 1) & 1) * 2 - 1
            z = ((i >> 2) & 1) * 2 - 1
            w = ((i >> 3) & 1) * 2 - 1
            hypercube_points.append([x, y, z, w])
        
        hypercube_points = np.array(hypercube_points, dtype=float)
        
        # Adjacency matrix for 4D hypercube edges
        # Two vertices are connected if they differ in exactly one coordinate
        n_points = len(hypercube_points)
        self.adjacency_matrix = np.zeros((n_points, n_points), dtype=bool)
        
        for i in range(n_points):
            for j in range(i + 1, n_points):
                # Count differences in coordinates
                diff_count = np.sum(hypercube_points[i] != hypercube_points[j])
                if diff_count == 1:  # Connected if exactly one coordinate differs
                    self.adjacency_matrix[i][j] = True
                    self.adjacency_matrix[j][i] = True
        
        # Convert points to 4D Subspace representation
        self.points_subspace = []
        for point in hypercube_points:
            self.points_subspace.append(geometry.point(point))

        # Initialize 2 rotation planes with 3 points each (origin + 2 random points)
        origin = np.array([0, 0, 0, 0])
        p1_plane1 = np.random.normal(size=4)
        p2_plane1 = np.random.normal(size=4)
        p1_plane2 = np.random.normal(size=4)
        p2_plane2 = np.random.normal(size=4)
        
        self.rotation_axis1 = self.geometry.from_points([origin, p1_plane1, p2_plane1])
        self.rotation_axis2 = self.geometry.from_points([origin, p1_plane2, p2_plane2])
        self.angle1 = 0.3
        self.angle2 = 0.5

    def update(self, dt):
        for i, p in enumerate(self.points_subspace):
            self.points_subspace[i] = p.rotate(self.rotation_axis1, self.angle1 * dt)
            self.points_subspace[i] = self.points_subspace[i].rotate(self.rotation_axis2, self.angle2 * dt)

def extract_point_coordinates(point, d):
    """Extract coordinates from a point subspace"""
    point_arr = point.mv.dual().grade(1, as_array=True)
    point_arr = point_arr[:d] / point_arr[d]
    return point_arr

class PGACameraDemo:
    def __init__(self, width=800, height=600):
        pygame.init()
        self.width = width
        self.height = height
        self.screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption("PGA Camera Demo - 4D Hypercube")
        pygame.mouse.set_visible(False)
        pygame.event.set_grab(True)
        
        # Initialize geometric systems for 4D and 3D space
        self.geometry_4d = GeometricSystem(4)
        self.geometry_3d = GeometricSystem(3)
        
        # Initialize camera
        self.camera = Camera(
            geometry=self.geometry_3d,
            position=[0, 0, 5],
            yaw=0,
            pitch=0,
            hfov=45,
            aspect=width/height,
            viewport_width=width,
            viewport_height=height
        )
        
        # Create world with 4D hypercube
        self.world = World(self.geometry_4d, self.geometry_3d)
        
        # Mouse handling
        self.last_mouse_pos = pygame.mouse.get_pos()
        self.clock = pygame.time.Clock()

    def project_point(self, point_subspace_4d):
        """
        Project a 4D point to screen coordinates using PGA operations.
        First does 4D to 3D perspective projection, then uses the old projection code.
        
        Returns:
            intersection point subspace
        """
        # Extract 4D coordinates
        point_4d_coords = extract_point_coordinates(point_subspace_4d, 4)
        point_3d_coords = point_4d_coords[:3]
        
        # Create 3D subspace representation
        point_subspace_3d = self.geometry_3d.point(point_3d_coords)
        
        # Use old code for 3D projection
        # Create line from point to camera position
        camera_pos_subspace = self.camera.position_subspace()
        line = point_subspace_3d.join(camera_pos_subspace)
        
        # Find intersection with camera view plane
        viewplane = self.camera.viewplane()
        intersection = line.meet(viewplane)

        return intersection
        
    def to_ndc(self, point):
        point_arr = extract_point_coordinates(point, 3)
        point_offset = point_arr - self.camera.position
        
        # Check if point is behind camera
        forward_distance = np.dot(point_offset, self.camera.forward)
        if forward_distance <= 0.1:  # Too close or behind
            return None
        
        # Calculate field of view scaling
        fov_scale = math.tan(math.radians(self.camera.hfov * 0.5))
        
        # Project to camera space
        right_distance = np.dot(point_offset, self.camera.right)
        up_distance = np.dot(point_offset, self.camera.up)
        
        # Apply perspective projection
        ndc_x = (right_distance / forward_distance) / fov_scale
        ndc_y = (up_distance / forward_distance) / (fov_scale / self.camera.aspect)
        
        # Convert NDC to screen coordinates
        screen_x = (ndc_x + 1) * self.width * 0.5
        screen_y = (1 - ndc_y) * self.height * 0.5
        
        # Check if point is within screen bounds (with some margin for clipping)
        if -1000 <= screen_x <= self.width + 1000 and -1000 <= screen_y <= self.height + 1000:
            return (int(screen_x), int(screen_y))
        
        return None

    def _clip_line(self, x0, y0, x1, y1):
        """
        Clip line using Cohen-Sutherland algorithm
        Returns clipped coordinates or None if line is completely outside
        """
        # Define region codes
        INSIDE = 0  # 0000
        LEFT = 1    # 0001
        RIGHT = 2   # 0010
        BOTTOM = 4  # 0100
        TOP = 8     # 1000
        
        def _compute_code(x, y):
            code = INSIDE
            if x < 0:
                code |= LEFT
            elif x > self.width:
                code |= RIGHT
            if y < 0:
                code |= TOP
            elif y > self.height:
                code |= BOTTOM
            return code
        
        code0 = _compute_code(x0, y0)
        code1 = _compute_code(x1, y1)
        
        while True:
            # If both endpoints lie within rectangle
            if code0 == 0 and code1 == 0:
                return (int(x0), int(y0), int(x1), int(y1))
            
            # If both endpoints are outside rectangle, in same region
            if (code0 & code1) != 0:
                return None
            
            # Some segment lies within the rectangle
            code_out = code0 if code0 != 0 else code1
            
            # Find intersection point
            if code_out & TOP:
                x = x0 + (x1 - x0) * (0 - y0) / (y1 - y0)
                y = 0
            elif code_out & BOTTOM:
                x = x0 + (x1 - x0) * (self.height - y0) / (y1 - y0)
                y = self.height
            elif code_out & RIGHT:
                y = y0 + (y1 - y0) * (self.width - x0) / (x1 - x0)
                x = self.width
            elif code_out & LEFT:
                y = y0 + (y1 - y0) * (0 - x0) / (x1 - x0)
                x = 0
            
            # Replace point outside rectangle by intersection point
            if code_out == code0:
                x0, y0 = x, y
                code0 = _compute_code(x0, y0)
            else:
                x1, y1 = x, y
                code1 = _compute_code(x1, y1)

    def handle_input(self, dt):
        """Handle keyboard and mouse input"""
        keys = pygame.key.get_pressed()
        self.camera.process_keyboard(keys, dt)
        
        # Handle mouse movement
        mouse_pos = pygame.mouse.get_pos()
        if hasattr(self, 'last_mouse_pos'):
            dx = mouse_pos[0] - self.last_mouse_pos[0]
            dy = mouse_pos[1] - self.last_mouse_pos[1]
            self.camera.process_mouse(dx, dy)
        
        self.last_mouse_pos = mouse_pos
        
        # Center mouse to prevent it from leaving the window
        pygame.mouse.set_pos(self.width // 2, self.height // 2)
        self.last_mouse_pos = (self.width // 2, self.height // 2)

    def render(self):
        """Render the world"""
        self.screen.fill((0, 0, 0))
        
        # Project all points to screen coordinates
        screen_points = []
        for point_subspace in self.world.points_subspace:
            intersection = self.project_point(point_subspace)
            screen_pos = self.to_ndc(intersection)
            screen_points.append(screen_pos)
        
        # Draw lines based on adjacency matrix (white color, with proper clipping)
        for i in range(len(self.world.points_subspace)):
            for j in range(i + 1, len(self.world.points_subspace)):
                if self.world.adjacency_matrix[i][j]:
                    point1 = screen_points[i]
                    point2 = screen_points[j]
                    
                    # If either point is None (behind camera), skip this line
                    if point1 is None or point2 is None:
                        continue
                    
                    # Use line clipping to handle points outside screen bounds
                    clipped = self._clip_line(point1[0], point1[1], point2[0], point2[1])
                    if clipped is not None:
                        x0, y0, x1, y1 = clipped
                        pygame.draw.line(self.screen, (255, 255, 255), (x0, y0), (x1, y1), 2)
        
        pygame.display.flip()

    def run(self):
        """Main game loop"""
        running = True
        
        while running:
            dt = self.clock.tick(60) / 1000.0  # Delta time in seconds
            
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
            
            self.world.update(dt)
            self.handle_input(dt)
            self.render()
        
        pygame.quit()


if __name__ == "__main__":
    try:
        demo = PGACameraDemo()
        demo.run()
    except NameError as e:
        print(f"Error: {e}")
        print("Make sure the PGA classes (GeometricSystem, Subspace) are imported and available.")
        print("You need to have the code from the provided document accessible.")