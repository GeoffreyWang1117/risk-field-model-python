# Copyright (c) 2024, Autodrive Project
# SPDX-License-Identifier: BSD-3-Clause

"""
Autodrive environments for Isaac Lab.

This module provides driving simulation environments for:
- Intersection scenarios (like inD dataset)
- Roundabout scenarios (like rounD dataset)
- Highway scenarios (like exiD dataset)

Also includes data export utilities for generating trajectory data
compatible with the inD/rounD/exiD dataset format.
"""

from .intersection_env import IntersectionEnv, IntersectionEnvCfg
from .roundabout_env import RoundaboutEnv, RoundaboutEnvCfg
from .highway_env import HighwayEnv, HighwayEnvCfg
from .base_driving_env import BaseDrivingEnv, BaseDrivingEnvCfg
from .data_exporter import DataExporter, BatchDataExporter, export_episode_data

__all__ = [
    # Base environment
    "BaseDrivingEnv",
    "BaseDrivingEnvCfg",
    # Scenario-specific environments
    "IntersectionEnv",
    "IntersectionEnvCfg",
    "RoundaboutEnv",
    "RoundaboutEnvCfg",
    "HighwayEnv",
    "HighwayEnvCfg",
    # Data export utilities
    "DataExporter",
    "BatchDataExporter",
    "export_episode_data",
]
