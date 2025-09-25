import numpy as np

class PGA:
    """Handles signature information for a geometric algebra"""
    
    def __init__(self, signature, basis_names=None):
        """
        Initialize algebra with signature.
        signature: list of 1, -1, or 0 values representing basis element squares
        basis_names: optional list of strings for basis vector names
        """

        # if not isinstance(signature, np.ndarray) or not isinstance(signature, list):
        #     raise TypeError("Signature must be an list or array")
                
        if not all(s in [1, -1, 0] for s in signature):
            raise ValueError("Signature must only contain 1, -1, or 0")
        
        self.signature = np.array(signature) # copy
        self.dim = len(signature)
        
        # Handle basis names
        if basis_names is None:
            self.basis_names = [str(i) for i in range(self.dim)]
        else:
            if not isinstance(basis_names, list):
                raise TypeError("basis_names must be a list")
            if len(basis_names) != self.dim:
                raise ValueError(f"basis_names must have exactly {self.dim} elements")
            if len(set(basis_names)) != len(basis_names):
                raise ValueError("basis_names must contain unique strings")
            if not all(isinstance(name, str) for name in basis_names):
                raise ValueError("All basis_names must be strings")
            self.basis_names = basis_names[:]  # copy
        
        # Generate blade table: 2^n x n boolean matrix
        # Each row represents a blade, each column represents a basis vector
        self.num_blades = 2 ** self.dim
        self.blade_table = np.zeros((self.num_blades, self.dim), dtype=bool)
        
        for i in range(self.num_blades):
            # Convert i to binary representation (LSB corresponds to first basis vector)
            for j in range(self.dim):
                self.blade_table[i, j] = bool((i >> j) & 1)
        
        # Precompute product tables - now using separate sign and index matrices
        self.geo_product_signs = None
        self.geo_product_indices = None
        self.outer_product_signs = None
        self.outer_product_indices = None
        self.inner_product_signs = None
        self.inner_product_indices = None
        
        # Precompute dual signs
        self.dual_signs = None
        
        self._build_product_tables()
        self._build_dual_signs()
        self._build_bivector_indices()
        self._build_reverse_signs()
    
    def _build_product_tables(self):
        """Build lookup tables for all products - separate sign and index matrices"""
        # Initialize all 6 matrices
        self.geo_product_signs = np.zeros((self.num_blades, self.num_blades), dtype=np.int8)
        self.geo_product_indices = np.zeros((self.num_blades, self.num_blades), dtype=np.int32)
        
        self.outer_product_signs = np.zeros((self.num_blades, self.num_blades), dtype=np.int8)
        self.outer_product_indices = np.zeros((self.num_blades, self.num_blades), dtype=np.int32)
        
        self.inner_product_signs = np.zeros((self.num_blades, self.num_blades), dtype=np.int8)
        self.inner_product_indices = np.zeros((self.num_blades, self.num_blades), dtype=np.int32)
        
        # Fill all tables
        for i in range(self.num_blades):
            for j in range(self.num_blades):
                # Geometric product
                sign, result_idx = self._multiply_blades_geometric(i, j)
                self.geo_product_signs[i, j] = sign
                self.geo_product_indices[i, j] = result_idx
                
                # Outer product
                sign, result_idx = self._multiply_blades_outer(i, j)
                self.outer_product_signs[i, j] = sign
                self.outer_product_indices[i, j] = result_idx
                
                # Inner product
                sign, result_idx = self._multiply_blades_inner(i, j)
                self.inner_product_signs[i, j] = sign
                self.inner_product_indices[i, j] = result_idx
    
    def _build_dual_signs(self):
        """Build lookup table for dual signs"""
        self.dual_signs = np.zeros(self.num_blades, dtype=np.int8)
        
        for i in range(self.num_blades):
            blade = self.blade_table[i]
            self.dual_signs[i] = self._sign_from_swaps(blade)

    def _build_bivector_indices(self):
        """Build lookup for bivector blade indices (blades with exactly 2 basis vectors)"""
        self.bivector_indices = []
        
        for i in range(self.num_blades):
            blade = self.blade_table[i]
            # Count number of basis vectors in this blade
            num_vectors = np.sum(blade)
            
            if num_vectors == 2:
                self.bivector_indices.append(i)
        
        self.bivector_indices = np.array(self.bivector_indices, dtype=np.int32)

    def _build_reverse_signs(self):
        """Build lookup table for reverse signs"""
        grades = np.sum(self.blade_table, axis=1, dtype=np.int8)
        self.reverse_signs = (-1) ** (grades * (grades - 1) // 2)
    
    def _sign_from_swaps(self, blade):
        """Return +1 or -1 depending on parity of swaps needed
        to move all 1s to the front of the array."""
        zeros_so_far = 0
        swaps = 0
        
        for bit in blade:
            if bit == 0:
                zeros_so_far += 1
            else:  # bit == 1
                swaps += zeros_so_far
        
        return -1 if swaps % 2 else 1
    
    def _multiply_blades_geometric(self, blade1_idx, blade2_idx):
        """Multiply two blades using geometric product"""
        blade1 = self.blade_table[blade1_idx]
        blade2 = self.blade_table[blade2_idx]
        
        # XOR to get the result blade
        result_blade = blade1 ^ blade2
        result_idx = self._blade_to_index(result_blade)
        
        # Calculate sign from reordering and signature
        sign = self._calculate_geometric_sign(blade1, blade2)
        
        return sign, result_idx
    
    def _multiply_blades_outer(self, blade1_idx, blade2_idx):
        """Multiply two blades using outer product"""
        blade1 = self.blade_table[blade1_idx]
        blade2 = self.blade_table[blade2_idx]
        
        # Check for common basis vectors (AND operation)
        if np.any(blade1 & blade2):
            return 0, 0  # Zero result
        
        # Same as geometric product if no common elements
        return self._multiply_blades_geometric(blade1_idx, blade2_idx)
    
    def _multiply_blades_inner(self, blade1_idx, blade2_idx):
        """Multiply two blades using inner product"""
        blade1 = self.blade_table[blade1_idx]
        blade2 = self.blade_table[blade2_idx]

        # Indices of basis vectors
        idx1 = np.flatnonzero(blade1)
        idx2 = np.flatnonzero(blade2)

        if idx1.size == 0 or idx2.size == 0:
            return 0, 0  # trivially zero

        # Check if one set of indices is contained in the other
        if np.all(np.isin(idx1, idx2)) or np.all(np.isin(idx2, idx1)):
            return self._multiply_blades_geometric(blade1_idx, blade2_idx)

        return 0, 0

    
    def _calculate_geometric_sign(self, blade1, blade2):
        """Calculate the sign from geometric product of two blades"""
        sign = 1

        # Apply signature for repeated elements
        common_indices = np.where(blade1 & blade2)[0]
        if common_indices.size > 0:
            sigs = self.signature[common_indices]

            if np.any(sigs == 0):
                return 0  # Degenerate

            # Each -1 contributes one sign flip
            n_neg = np.count_nonzero(sigs == -1)
            if n_neg % 2 == 1:
                sign *= -1

        blade1_indices = np.where(blade1)[0]
        blade2_indices = np.where(blade2)[0]

        # Broadcast compare: shape (len(blade1_indices), len(blade2_indices))
        cmp = blade1_indices[:, None] > blade2_indices[None, :]

        # Count how many "inversions" we have
        num_swaps = np.count_nonzero(cmp)

        # Each swap flips sign
        if num_swaps % 2 == 1:
            sign *= -1
                
        return sign
    
    def _blade_to_index(self, blade):
        """Convert boolean blade to index"""
        result = 0
        for i, bit in enumerate(blade):
            if bit:
                result |= (1 << i)
        return result
    
    def blade_to_string(self, blade_idx):
        """Convert blade index to string representation using custom basis names"""
        if blade_idx == 0:
            return "1"
        
        blade = self.blade_table[blade_idx]
        active_indices = np.where(blade)[0]
        
        if len(active_indices) == 0:
            return "1"
        
        # Use custom basis names
        basis_strings = [self.basis_names[i] for i in active_indices]
        return "e" + "".join(basis_strings)
    
    def create_multivector(self, coefficients=None):
        """Create a new multivector using this algebra"""
        return Multivector(self, coefficients)
    
    def zero(self):
        """Create zero multivector in this algebra"""
        return Multivector(self)
    
    def scalar(self, value=1):
        """Create scalar multivector in this algebra"""
        mv = Multivector(self)
        mv.coeffs[0] = value
        return mv
    
    def get_basis_vector(self, axis):
        """Get a single basis vector (1-indexed axis)"""
        if axis < 1 or axis > self.dim:
            raise ValueError(f"Axis must be between 1 and {self.dim}")
        
        mv = Multivector(self)
        blade_idx = 2 ** (axis - 1)  # Convert 1-indexed to blade index
        mv.coeffs[blade_idx] = 1
        return mv
    
    def get_basis_vectors(self):
        """Get all basis vectors"""
        return [self.get_basis_vector(i+1) for i in range(self.dim)]
    
    def get_basis_blades(self, grade):
        """Get all basis blades of a specific grade
        
        Args:
            grade: 0 for scalar, 1 for vectors, 2 for bivectors, etc.
        
        Returns:
            List of multivectors representing basis blades of the given grade
        """
        if grade < 0 or grade > self.dim:
            raise ValueError(f"Grade must be between 0 and {self.dim}")
        
        basis_blades = []
        
        for i in range(self.num_blades):
            blade = self.blade_table[i]
            blade_grade = np.sum(blade)
            
            if blade_grade == grade:
                mv = Multivector(self)
                mv.coeffs[i] = 1
                basis_blades.append(mv)
        
        return basis_blades
    
    @classmethod
    def from_pqr(cls, p, q=0, r=0, basis_names=None):
        """Create algebra from (p, q, r) notation"""
        signature = [1] * p + [-1] * q + [0] * r
        return cls(signature, basis_names)
    
    def exp(self, multivector, angle):
        """
        Compute the exponential of a bivector: exp(angle * B) = cos(angle) + B*sin(angle)
        
        Args:
            multivector: Multivector to exponentiate (must be a bivector)
            angle: angle multiplier (default 1.0)
        
        Returns:
            Multivector representing the exponential
        """
        if not isinstance(multivector, Multivector):
            raise TypeError("First argument must be a Multivector")
        
        if multivector.pga_alg is not self:
            raise ValueError("Multivector must belong to this algebra")
        
        # # Check if multivector is a bivector
        # # All non-bivector blade coefficients must be zero
        # for idx in self.non_bivector_indices:
        #     if abs(multivector.coeffs[idx]) > 1e-12:
        #         raise ValueError("Multivector must be a bivector (only grade-2 blades allowed)")
        
        # Check if bivector has at least one non-zero coefficient
        has_bivector_component = any(abs(multivector.coeffs[idx]) > 1e-12 
                                    for idx in self.bivector_indices)
        
        if not has_bivector_component:
            raise ValueError("Multivector must be a non-zero bivector")
        
        # Create result multivector
        result = Multivector(self)
        result.coeffs = multivector.coeffs[:] * np.sin(angle)
        result.coeffs[0] = np.cos(angle)
        
        return result

class Multivector:
    def __init__(self, algebra, coefficients=None):
        """
        Initialize multivector using an existing algebra.
        
        Args:
            algebra: PGA algebra instance
            coefficients: numpy array of coefficients or dict of {blade_string: coeff}
        """
        if not isinstance(algebra, PGA):
            raise TypeError("First argument must be a PGA algebra instance")
        
        self.pga_alg = algebra
        
        # Initialize coefficient array
        self.coeffs = np.zeros(self.pga_alg.num_blades, dtype=float)
        
        if coefficients is not None:
            if isinstance(coefficients, (list, np.ndarray)):
                # Direct coefficient array
                coefficients = np.asarray(coefficients, dtype=float)
                if len(coefficients) > len(self.coeffs):
                    raise ValueError("Too many coefficients provided")
                self.coeffs[:len(coefficients)] = coefficients
            elif isinstance(coefficients, dict):
                # Dictionary of blade names to coefficients
                for blade_str, coeff in coefficients.items():
                    if blade_str == "1" or blade_str == "":
                        self.coeffs[0] = coeff
                    else:
                        # Parse blade string like "e12", "e123", "e01inf", etc.
                        if blade_str.startswith('e'):
                            blade_name_part = blade_str[1:]  # Remove 'e' prefix
                            
                            # Try to match against custom basis names
                            blade_idx = self._parse_custom_blade_string(blade_name_part)
                            if blade_idx is not None:
                                self.coeffs[blade_idx] = coeff
                            else:
                                # Fall back to numeric parsing for compatibility
                                try:
                                    indices = [int(c) - 1 for c in blade_name_part]  # Convert to 0-indexed
                                    blade_idx = sum(2**i for i in indices)
                                    self.coeffs[blade_idx] = coeff
                                except ValueError:
                                    raise ValueError(f"Invalid blade string: {blade_str}")
                        else:
                            raise ValueError(f"Invalid blade string: {blade_str}")
    
    def _parse_custom_blade_string(self, blade_name_part):
        """Parse a blade string using custom basis names"""
        basis_names = self.pga_alg.basis_names
        
        # Find all possible ways to partition the string into basis names
        def find_partitions(s, names, current_indices=[]):
            if not s:
                return [current_indices] if current_indices else []
            
            results = []
            for i, name in enumerate(names):
                if s.startswith(name):
                    remaining = s[len(name):]
                    results.extend(find_partitions(remaining, names, current_indices + [i]))
            
            return results
        
        partitions = find_partitions(blade_name_part, basis_names)
        
        # Take the first valid partition (should be unique for well-formed input)
        if partitions:
            indices = partitions[0]
            blade_idx = sum(2**idx for idx in indices)
            return blade_idx
        
        return None
    
    @property
    def dim(self):
        """Total dimension"""
        return self.pga_alg.dim
    
    @property
    def signature(self):
        """Get signature list"""
        return self.pga_alg.signature[:]
    
    @property
    def basis_names(self):
        """Get basis names list"""
        return self.pga_alg.basis_names[:]
    
    def copy(self):
        """Create a copy of this multivector"""
        result = Multivector(self.pga_alg)
        result.coeffs = self.coeffs.copy()
        return result
    
    def __repr__(self, precision: int = 4):
        """String representation of multivector using custom basis names"""
        sig_str = f"[{', '.join(map(str, self.signature))}]"
        
        # Find non-zero terms
        non_zero = np.abs(self.coeffs) > 10**(-precision)
        if not np.any(non_zero):
            return f'G{sig_str}: 0'
        
        result = f'G{sig_str}: '
        first_term = True
        
        for i, coeff in enumerate(self.coeffs):
            if abs(coeff) <= 10**(-precision):
                continue
                
            # Format coefficient
            sign = 1 if coeff > 0 else -1
            abs_coeff = abs(coeff)
            coeff_str = f"{abs_coeff:.{precision}f}".rstrip('0').rstrip('.')
            
            # Get blade string using custom basis names
            blade_str = self.pga_alg.blade_to_string(i)
            
            # Build term string
            term = ''
            if first_term:
                if sign == -1:
                    term += '-'
            else:
                term += ' + ' if sign == 1 else ' - '
            
            if blade_str == "1":
                term += coeff_str
            else:
                if abs(abs_coeff - 1) > 10**(-precision):
                    term += coeff_str
                term += blade_str
            
            result += term
            first_term = False
        
        return result
    
    def __add__(self, other):
        if isinstance(other, Multivector):
            if self.pga_alg is not other.pga_alg and not np.array_equal(self.signature, other.signature):
                raise ValueError("Multivectors must use the same algebra")
            result = self.copy()
            result.coeffs += other.coeffs
            return result
        elif isinstance(other, (int, float)):
            result = self.copy()
            result.coeffs[0] += other
            return result
        else:
            raise ValueError(f'Unsupported addition for Multivector and {type(other)}')
    
    def __radd__(self, other):
        return self.__add__(other)
    
    def __neg__(self):
        result = self.copy()
        result.coeffs = -result.coeffs
        return result
    
    def __sub__(self, other):
        return self + (-other)
    
    def __rsub__(self, other):
        return (-self) + other
    
    def to_matrix(self, product_type='geometric'):
        """Convert multivector to its matrix representation for left multiplication
        
        Args:
            product_type: 'geometric', 'outer', or 'inner'
        """
        matrix = np.zeros((self.pga_alg.num_blades, self.pga_alg.num_blades))
        
        # Choose the appropriate sign and index matrices
        if product_type == 'geometric':
            sign_matrix = self.pga_alg.geo_product_signs
            index_matrix = self.pga_alg.geo_product_indices
        elif product_type == 'outer':
            sign_matrix = self.pga_alg.outer_product_signs
            index_matrix = self.pga_alg.outer_product_indices
        elif product_type == 'inner':
            sign_matrix = self.pga_alg.inner_product_signs
            index_matrix = self.pga_alg.inner_product_indices
        else:
            raise ValueError("product_type must be 'geometric', 'outer', or 'inner'")
        
        for j in range(self.pga_alg.num_blades):
            result_coeffs = np.zeros(self.pga_alg.num_blades)
            
            for i in range(self.pga_alg.num_blades):
                if abs(self.coeffs[i]) < 1e-12:
                    continue
                
                # Get precomputed result for self[i] * basis[j]
                sign = sign_matrix[i, j]
                result_blade_idx = index_matrix[i, j]
                
                if sign != 0:
                    result_coeffs[result_blade_idx] += self.coeffs[i] * sign
            
            matrix[:, j] = result_coeffs
        
        return matrix

    def __mul__(self, other):
        if isinstance(other, (int, float)):
            result = self.copy()
            result.coeffs *= other
            return result
        elif isinstance(other, Multivector):
            if self.pga_alg is not other.pga_alg and not np.array_equal(self.signature, other.signature):
                raise ValueError("Multivectors must use the same algebra")
            
            # Use matrix representation
            matrix = self.to_matrix('geometric')
            result_coeffs = matrix @ other.coeffs
            
            result = Multivector(self.pga_alg)
            result.coeffs = result_coeffs
            return result
        
        return NotImplemented
    
    def __rmul__(self, other):
        if isinstance(other, (int, float)):
            return self * other
        return NotImplemented
    
    def __truediv__(self, other):
        if isinstance(other, (int, float)):
            if abs(other) < 1e-12:
                raise ZeroDivisionError("Division by zero")
            result = self.copy()
            result.coeffs /= other
            return result
        elif isinstance(other, Multivector):
            return self * other.inv()
        return NotImplemented
    
    def __rtruediv__(self, other):
        if isinstance(other, (int, float)):
            return other * self.inv()
        return NotImplemented
    
    def inv(self):
        """Compute the multiplicative inverse of the multivector"""
        # Get matrix representation
        matrix = self.to_matrix('geometric')
        
        # Check if matrix is invertible
        det = np.linalg.det(matrix)
        if abs(det) < 1e-12:
            raise ValueError("Multivector is not invertible (determinant near zero)")
        
        # Create identity vector (scalar 1)
        identity_coeffs = np.zeros(self.pga_alg.num_blades)
        identity_coeffs[0] = 1
        
        # Solve for inverse: matrix * inv_coeffs = identity
        inv_coeffs = np.linalg.solve(matrix, identity_coeffs)
        
        result = Multivector(self.pga_alg)
        result.coeffs = inv_coeffs
        return result
    
    def outer(self, other):
        """Outer product"""
        if self.pga_alg is not other.pga_alg and not np.array_equal(self.signature, other.signature):
            raise ValueError("Multivectors must use the same algebra")
        
        # Use matrix representation
        matrix = self.to_matrix('outer')
        result_coeffs = matrix @ other.coeffs
        
        result = Multivector(self.pga_alg)
        result.coeffs = result_coeffs
        return result
    
    def inner(self, other):
        """Inner product"""
        if self.pga_alg is not other.pga_alg and not np.array_equal(self.signature, other.signature):
            raise ValueError("Multivectors must use the same algebra")
        
        # Use matrix representation
        matrix = self.to_matrix('inner')
        result_coeffs = matrix @ other.coeffs
        
        result = Multivector(self.pga_alg)
        result.coeffs = result_coeffs
        return result
    
    def regress(self, other):
        """Regressive product"""
        return (~(~self ^ ~other))
    
    def __and__(self, other):
        return self.regress(other)
    
    def __xor__(self, other):
        """Outer product using ^ operator"""
        return self.outer(other)
    
    def __or__(self, other):
        """Inner product using | operator"""
        return self.inner(other)
    
    def dual(self):
        """Compute the dual of the multivector"""
        result = Multivector(self.pga_alg)
        
        # Reverse the coefficients and apply precomputed signs
        for i in range(self.pga_alg.num_blades):
            target_idx = self.pga_alg.num_blades - 1 - i
            result.coeffs[target_idx] = self.pga_alg.dual_signs[i] * self.coeffs[i]
        return result
    
    def __invert__(self):
        return self.dual()
    
    def reverse(self):
        """Compute the reverse of the multivector"""
        result = Multivector(self.pga_alg)
        result.coeffs = self.coeffs * self.pga_alg.reverse_signs
        return result
    
    def exp(self, angle):
        return PGA.exp(self, angle)
    
    def __eq__(self, other):
        if not isinstance(other, Multivector):
            return False
        if self.pga_alg is not other.pga_alg and not np.array_equal(self.signature, other.signature):
            return False
        return np.allclose(self.coeffs, other.coeffs, atol=1e-10)
    
    def grade(self, k, as_array=False):
        """Extract coefficients of a specific grade
        
        Args:
            k: Grade to extract (0 for scalar, 1 for vector, 2 for bivector, etc.)
            as_array: If True, return numpy array of coefficients for grade k only.
                    If False, return new Multivector with only grade k coefficients.
        
        Returns:
            If as_array=True: numpy array containing only the coefficients of grade k blades
            If as_array=False: new Multivector with coefficients of other grades set to zero
        """
        if k < 0 or k > self.dim:
            raise ValueError(f"Grade must be between 0 and {self.dim}")
        
        # Find indices of blades with grade k
        blade_grades = np.sum(self.pga_alg.blade_table, axis=1)
        grade_k_mask = (blade_grades == k)
        grade_k_indices = np.where(grade_k_mask)[0]
        
        if as_array:
            # Return only the coefficients of grade k blades as numpy array
            return self.coeffs[grade_k_indices] * self.pga_alg.dual_signs[grade_k_indices]
        else:
            # Return new multivector with only grade k coefficients
            result = Multivector(self.pga_alg)
            result.coeffs[grade_k_indices] = self.coeffs[grade_k_indices]
            return result

def main():
    print("=== Testing PGA Implementation ===")
    print("Signature: [1, 1, -1, 0] with basis ['1', '2', '3', '0']")
    print()
    
    # Initialize the algebra system first
    algebra = PGA([1, 1, -1, 0], basis_names=['1', '2', '3', '0'])

    for m in algebra.get_basis_blades(3):
        print(m)
    
    # # Create basis vectors using the algebra
    # e1, e2, e3, e0 = algebra.get_basis_vectors()

    # e12 = e2 * e1
    # e30 = e3 * e0

    # i = e1 ^ e2 ^ e3 ^ e0

    # # Test multivector creation and operations
    # # print("Creating test multivectors:")
    
    # # Multivector with all grades using the same algebra
    # m1 = 2.5 + 1.2*e1 - 0.8*e2 + 0.6*e3 + 0.3*e0
    # m1 = m1 + 0.4*(e1^e2) - 0.7*(e2^e3) + 0.5*(e3^e0)
    # m1 = m1 + 0.2*(e1^e2^e3) + 0.1*(e1^e2^e0)
    # m1 = m1 + 0.3*(e1^e2^e3^e0)
    
    # print(f"m1  = {m1}")
    
    # # Another multivector for operations using the same algebra
    # m2 = 1.5 - 0.3*e1 + 0.9*e2 - 0.4*e3 + 0.2*e0
    # m2 = m2 + 0.6*(e1*e2) + 0.1*(e1*e3) - 0.2*(e2*e0)
    
    # print(f"m2 = {m2}")
    # print()
    
    # # Test basic arithmetic
    # # print("Arithmetic operations:")
    # # print(f"m1 * m2 = {m1 * m2}")
    # # print(f"m1 / m2 = {m1 / m2}")
    # # print(f"m1 ^ m2 = {m1 ^ m2}")
    # # print(f"m1 | m2 = {m1 | m2}")
    # # print(f"m1 & m2 = {m1 & m2}")
    # print(f"{(m1.dual() ^ m2.dual()).dual()}")
    # # print(f"m1 * i^-1 = {m1 * i.inv()}")
    # # print(f"m1.inv() = {m1.inv() * m1}")

if __name__ == "__main__":
    main()