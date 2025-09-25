import numpy as np
from typing import List, Union
from pga import *

class Subspace:
    """
    Represents a geometric subspace (point, line, plane, etc.) as a multivector.
    This is essentially a wrapper around a Multivector with geometric operations.
    """
    
    def __init__(self, geometric_system, multivector):
        """
        Initialize a subspace with a reference to the geometric system and its multivector.
        
        Args:
            geometric_system: The GeometricSystem instance that created this subspace
            multivector: The underlying Multivector representation
        """
        self.geometry = geometric_system
        self.mv = multivector
    
    def meet(self, other):
        """
        Meet operation (intersection) using outer product.
        Returns the intersection of two subspaces.
        """
        if not isinstance(other, Subspace):
            raise TypeError("Can only meet with another Subspace")
        if self.geometry != other.geometry:
            raise ValueError("Subspaces must be from the same geometric system")
        
        result_mv = self.mv ^ other.mv
        return Subspace(self.geometry, result_mv)
    
    def join(self, other):
        """
        Join operation (span) using regressive product.
        Returns the subspace that contains both input subspaces.
        """
        if not isinstance(other, Subspace):
            raise TypeError("Can only join with another Subspace")
        if self.geometry != other.geometry:
            raise ValueError("Subspaces must be from the same geometric system")
        
        result_mv = self.mv & other.mv
        return Subspace(self.geometry, result_mv)
    
    def project(self, other):
        """
        Project this subspace onto another subspace.
        Returns (self | other) * other^(-1)
        """
        if not isinstance(other, Subspace):
            raise TypeError("Can only project onto another Subspace")
        if self.geometry != other.geometry:
            raise ValueError("Subspaces must be from the same geometric system")
        
        # Project using: (self | other) * other^(-1)
        inner_product = self.mv | other.mv
        try:
            result_mv = inner_product * other.mv
            return Subspace(self.geometry, result_mv)
        except ValueError as e:
            raise ValueError(f"Cannot project: {e}")
    
    def dual(self):
        """Return the dual of this subspace"""
        return Subspace(self.geometry, self.mv.dual())
    
    def __repr__(self):
        """String representation showing the underlying multivector"""
        return f"Subspace({self.mv})"
    
    def __eq__(self, other):
        """Check equality with another subspace"""
        if not isinstance(other, Subspace):
            return False
        return self.geometry == other.geometry and self.mv == other.mv
    
    def normalize(self):
        """Return a normalized version of this subspace"""
        # Find the largest coefficient to normalize by
        max_coeff = np.max(np.abs(self.mv.coeffs))
        if max_coeff > 1e-12:
            normalized_mv = self.mv / max_coeff
            return Subspace(self.geometry, normalized_mv)
        else:
            return Subspace(self.geometry, self.mv.copy())
        
    def __xor__(self, other):
        """^ operator for meet (intersection)"""
        return self.meet(other)

    def __and__(self, other):
        """& operator for join (span)"""
        return self.join(other)

    def __matmul__(self, other):
        """@ operator for projection"""
        return self.project(other)
    
    def exp(self, angle):
        return self.geometry.exp(self, angle)
    
    def rotate(self, anchor, angle):
        return self.geometry.rotate(self, anchor, angle)

class GeometricSystem:
    """
    High-level interface for working with geometric subspaces in Projective Geometric Algebra.
    Handles n-dimensional space with signature G(n, 0, 1).
    """
    
    def __init__(self, dimension: int):
        """
        Initialize a geometric system for n-dimensional space.
        Creates PGA with signature G(n, 0, 1).
        
        Args:
            dimension: The dimension of the euclidean space (e.g., 3 for 3D space)
        """
        if dimension < 1:
            raise ValueError("Dimension must be at least 1")
        
        self.dimension = dimension
        
        # Create signature: [1, 1, ..., 1, 0] for G(n, 0, 1)
        signature = [1] * dimension + [0]
        
        # Create basis names: ['1', '2', ..., 'n', '0']
        basis_names = [str(i+1) for i in range(dimension)] + ['0']
        
        # Initialize the PGA algebra
        self.algebra = PGA(signature, basis_names)
        
        # Store basis vectors for easy access
        self.basis_vectors = self.algebra.get_basis_vectors()
        
        # The null vector e0 (homogeneous coordinate)
        self.e0 = self.basis_vectors[-1]  # Last basis vector is e0
        
        # Pseudoscalar for the space
        self.I = None
        self._compute_pseudoscalar()
    
    def _compute_pseudoscalar(self):
        """Compute the pseudoscalar for this space"""
        self.I = self.algebra.scalar(1)
        for basis_vec in self.basis_vectors:
            self.I = self.I ^ basis_vec
    
    def point(self, coordinates: Union[List[float], np.ndarray]) -> Subspace:
        """
        Create a point from euclidean coordinates.
        
        Args:
            coordinates: List or array of n coordinates [x, y, z, ...]
            
        Returns:
            Subspace representing the point
        """
        coordinates = np.asarray(coordinates, dtype=float)
        
        if len(coordinates) != self.dimension:
            raise ValueError(f"Expected {self.dimension} coordinates, got {len(coordinates)}")
        
        # Create point in homogeneous coordinates
        # For each coordinate x_i, we need the blade that excludes e_i but includes all others including e0
        point_mv = self.algebra.zero()
        
        # Add coordinate terms: x_i * (blade excluding e_i)
        for i, coord in enumerate(coordinates):
            # Create blade boolean array: all True except position i
            blade = np.ones(self.dimension + 1, dtype=bool)  # +1 for e0
            blade[i] = False  # Exclude e_i
            
            # Convert blade to index
            blade_idx = self.algebra._blade_to_index(blade)
            
            # Calculate sign using swap counting from _sign_from_swaps
            sign = self.algebra._sign_from_swaps(blade)
            
            # Add term with proper sign
            point_mv.coeffs[blade_idx] = coord * sign
        
        # Add homogeneous coordinate term: blade with all euclidean vectors (excluding e0)
        homogeneous_blade = np.zeros(self.dimension + 1, dtype=bool)
        homogeneous_blade[:self.dimension] = True  # Only euclidean basis vectors, not e0
        
        homogeneous_idx = self.algebra._blade_to_index(homogeneous_blade)
        homogeneous_sign = self.algebra._sign_from_swaps(homogeneous_blade)
        
        point_mv.coeffs[homogeneous_idx] = homogeneous_sign
        
        return Subspace(self, point_mv)

    def from_points(self, points: Union[List[List[float]], np.ndarray]) -> Subspace:
        """
        Create a subspace (line, plane, etc.) from a collection of points.
        Uses regressive product to find the subspace containing all points.
        
        Args:
            points: List of point coordinates or numpy array of shape (n_points, dimension)
            
        Returns:
            Subspace representing the geometric object containing all points
        """
        points = np.asarray(points)
        
        if points.ndim == 1:
            points = points.reshape(1, -1)
        
        if points.shape[1] != self.dimension:
            raise ValueError(f"Each point must have {self.dimension} coordinates")
        
        if points.shape[0] < 2:
            raise ValueError("Need at least 2 points to define a subspace")
        
        # Create point subspaces
        point_subspaces = [self.point(point_coords) for point_coords in points]
        
        # Use regressive product to find the join of all points
        result = point_subspaces[0]
        for i in range(1, len(point_subspaces)):
            result = result.join(point_subspaces[i])
        
        return result
    
    def line_from_points(self, point1: Union[List[float], np.ndarray], 
                         point2: Union[List[float], np.ndarray]) -> Subspace:
        """
        Create a line from two points.
        
        Args:
            point1, point2: Coordinates of the two points
            
        Returns:
            Subspace representing the line
        """
        return self.from_points([point1, point2])
    
    def plane_from_points(self, point1: Union[List[float], np.ndarray],
                          point2: Union[List[float], np.ndarray],
                          point3: Union[List[float], np.ndarray]) -> Subspace:
        """
        Create a plane from three points.
        
        Args:
            point1, point2, point3: Coordinates of the three points
            
        Returns:
            Subspace representing the plane
        """
        return self.from_points([point1, point2, point3])
    
    def __eq__(self, other):
        """Check equality with another geometric system"""
        if not isinstance(other, GeometricSystem):
            return False
        return (self.dimension == other.dimension and 
                np.array_equal(self.algebra.signature, other.algebra.signature))
    
    def rotate(self, object, anchor, angle):
        rotor = self.algebra.exp(anchor.mv, angle / 2)
        rotated = rotor.reverse() * object.mv * rotor
        return Subspace(self, rotated)
    
class Point(Subspace):
    """
    Represents a geometric point as a specialized subspace.
    Inherits from Subspace and adds point-specific operations.
    """
    
    def __init__(self, geometric_system, multivector):
        """
        Initialize a point from a geometric system and its multivector representation.
        
        Args:
            geometric_system: The GeometricSystem instance that created this point
            multivector: The underlying Multivector representation in homogeneous coordinates
        """
        super().__init__(geometric_system, multivector)
    
    @property
    def to_array(self):
        """
        Convert the point to a numpy array of euclidean coordinates.
        
        Returns:
            np.ndarray: Array of euclidean coordinates [x, y, z, ...]
        """
        # For each coordinate i, we need the blade that has all basis vectors except e_i
        # In binary: all 1s except position i, so (111...1) XOR (000...010...0)
        n = self.geometry.dimension
        all_bits = (1 << (n + 1)) - 1  # All n+1 bits set (including e0)
        exclude_e0 = all_bits ^ (1 << n)  # Remove e0 bit
        
        blade_indices = exclude_e0 ^ (1 << np.arange(n))  # Remove each e_i
        
        # Get the actual signs from the algebra (vectorized!)
        signs = self.geometry.algebra.dual_signs[blade_indices]
        
        return self.mv.coeffs[blade_indices] * signs
    
    def __repr__(self):
        """String representation showing both the point coordinates and underlying multivector"""
        coords = self.to_array
        coord_str = ', '.join(f'{c:.4f}' for c in coords)
        return f"Point([{coord_str}])"

# Example usage and testing
def test_geometric_system():
    """Test the geometric system with some basic operations"""
    print("=== Testing GeometricSystem ===")
    
    # Create a 3D geometric system
    geo = GeometricSystem(3)
    print(f"Created 3D geometric system: G({geo.dimension}, 0, 1)")
    print(f"Algebra signature: {geo.algebra.signature}")
    print(f"Basis names: {geo.algebra.basis_names}")
    print()
    
    # Create some points
    p0 = geo.point([0, 0, 0])
    p1 = geo.point([1, 0, 0])
    p2 = geo.point([0, 1, 0])
    p3 = geo.point([0, 0, 1])
    p4 = geo.point([1, 1, 1])
    
    print("Created points:")
    print(f"p1 = {p1}")
    print(f"p2 = {p2}")
    print(f"p3 = {p3}")
    print(f"p4 = {p4}")
    print()
    
    # Create a line from two points
    line = p0.join(p4)
    print(f"Line through p1 and p2: {line}")

    print(p1.exp())
    
    # Alternative way to create line
    line2 = geo.line_from_points([1, 0, 0], [0, 1, 0])
    print(f"Line from points [1,0,0] and [0,1,0]: {line2}")
    print()
    
    # Create a plane from three points
    plane = geo.plane_from_points([1, 0, 0], [0, 1, 0], [0, 0, 1])
    print(f"Plane through three points: {plane}")
    print()
    
    # Test meet operation (intersection)
    print("Testing meet operation:")
    try:
        intersection = line.meet(plane)
        print(f"Line ∩ Plane = {intersection}")
    except Exception as e:
        print(f"Error in meet: {e}")
    
    # Test projection
    print("\nTesting projection:")
    try:
        projection = p0.project(plane)
        print(f"p4 projected onto plane = {projection}")
    except Exception as e:
        print(f"Error in projection: {e}")


if __name__ == "__main__":
    # You need to have the PGA and Multivector classes available
    # This assumes the code from your document is imported or available
    test_geometric_system()