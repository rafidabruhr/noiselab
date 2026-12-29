"""Fundamental physical constants and unit conventions for NoiseLab.

All physical constants are expressed in standard SI units:
- Elementary charge (q): Coulombs (C)
- Boltzmann constant (k_B): Joules per Kelvin (J/K)
- Planck constant (h): Joule seconds (J*s)
- Speed of light in vacuum (c): meters per second (m/s)
"""

try:
    import scipy.constants as _sc
    Q: float = float(_sc.e)
    K_B: float = float(_sc.k)
    H: float = float(_sc.h)
    C: float = float(_sc.c)
except ImportError:
    # Exact CODATA SI definitions (2019 redefinition)
    Q: float = 1.602176634e-19
    K_B: float = 1.380649e-23
    H: float = 6.62607015e-34
    C: float = 299792458.0

# Mathematical and scientific aliases matching literature and equations
q: float = Q
k_B: float = K_B
h: float = H
c: float = C

__all__ = ["Q", "K_B", "H", "C", "q", "k_B", "h", "c"]
