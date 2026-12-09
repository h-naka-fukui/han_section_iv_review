"""Robust domain of attraction estimation using Han and Althoff's SMR formulation and MOSEK."""

from .coordinate_projection import project_coordinate_bounds

__version__ = "0.1.0"

__all__ = ["project_coordinate_bounds"]
