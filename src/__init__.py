"""
BLE Narrowband Jamming Simulation — top-level package.

Author: Anonymous Research Laboratory
Purpose: Mark the src/ directory as a Python package and expose
         the core physics engine at the top level for convenience.
"""

from src.physics.bluetooth import BLEPhysicsEngine, SimulationConfig

__all__ = ["BLEPhysicsEngine", "SimulationConfig"]
