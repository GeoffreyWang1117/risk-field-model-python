# Copyright (c) 2024, Autodrive Project
# SPDX-License-Identifier: BSD-3-Clause

"""
Base Driving Environment for Isaac Lab.

This module provides the foundation for all driving simulation environments,
compatible with the autodrive framework for long-tail scenario research.
"""

from __future__ import annotations

import math
import torch
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObject, RigidObjectCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils import configclass
from isaaclab.utils.math import sample_uniform, quat_from_euler_xyz


@dataclass
class VehicleState:
    """State of a single vehicle."""
    position: torch.Tensor  # [x, y, z]
    velocity: torch.Tensor  # [vx, vy, vz]
    heading: float  # radians
    vehicle_type: str = "car"


@dataclass
class TrajectoryRecord:
    """Record for trajectory export."""
    timestamp: float
    vehicle_id: int
    x: float
    y: float
    vx: float
    vy: float
    heading: float
    vehicle_type: str


@configclass
class BaseDrivingEnvCfg(DirectRLEnvCfg):
    """Configuration for the base driving environment."""

    # Environment settings
    decimation = 4
    episode_length_s = 30.0
    action_scale = 1.0

    # Action space: [steering, acceleration]
    action_space = 2

    # Observation space: ego state + nearby vehicles
    # [ego_x, ego_y, ego_vx, ego_vy, ego_heading,
    #  rel_x1, rel_y1, rel_vx1, rel_vy1, ...]
    max_nearby_vehicles = 10
    observation_space = 5 + max_nearby_vehicles * 4  # 45 dims
    state_space = 0

    # Simulation settings
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 100,  # 100Hz physics
        render_interval=4,
        gravity=(0.0, 0.0, -9.81),
    )

    # Scene settings
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=64,
        env_spacing=50.0,
        replicate_physics=True,
    )

    # Vehicle parameters
    vehicle_length: float = 4.5
    vehicle_width: float = 1.8
    vehicle_height: float = 1.5
    max_speed: float = 30.0  # m/s
    max_acceleration: float = 5.0  # m/s^2
    max_steering: float = 0.5  # radians

    # NPC settings
    num_npc_vehicles: int = 5
    npc_speed_range: Tuple[float, float] = (5.0, 15.0)

    # Road settings
    road_width: float = 3.5  # meters per lane
    num_lanes: int = 2

    # Reward settings
    rew_scale_progress: float = 1.0
    rew_scale_collision: float = -10.0
    rew_scale_lane_keeping: float = 0.1
    rew_scale_speed: float = 0.1
    rew_scale_comfort: float = -0.01

    # Safety thresholds
    collision_distance: float = 2.0  # meters
    safe_distance: float = 5.0  # meters for TTC calculation

    # Data export settings
    export_trajectory: bool = True
    export_frequency: int = 4  # every N steps


class BaseDrivingEnv(DirectRLEnv):
    """
    Base driving environment for autonomous driving research.

    This environment provides:
    - Multi-vehicle simulation with ego and NPC vehicles
    - Trajectory recording compatible with inD/rounD/exiD format
    - Risk metrics computation (TTC, THW, etc.)
    - Flexible reward structure for RL training
    """

    cfg: BaseDrivingEnvCfg

    def __init__(self, cfg: BaseDrivingEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        # Initialize vehicle states
        self.num_vehicles = 1 + self.cfg.num_npc_vehicles  # ego + NPCs

        # Vehicle positions: [num_envs, num_vehicles, 3]
        self.vehicle_positions = torch.zeros(
            (self.num_envs, self.num_vehicles, 3),
            device=self.device
        )

        # Vehicle velocities: [num_envs, num_vehicles, 3]
        self.vehicle_velocities = torch.zeros(
            (self.num_envs, self.num_vehicles, 3),
            device=self.device
        )

        # Vehicle headings: [num_envs, num_vehicles]
        self.vehicle_headings = torch.zeros(
            (self.num_envs, self.num_vehicles),
            device=self.device
        )

        # Trajectory buffer for export
        self.trajectory_buffer: List[TrajectoryRecord] = []
        self.step_count = 0

        # Risk metrics storage
        self.ttc_values = torch.zeros(
            (self.num_envs, self.num_vehicles - 1),
            device=self.device
        )

    def _setup_scene(self):
        """Set up the simulation scene with ground, roads, and vehicles."""
        # Add ground plane
        spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg(
            size=(200.0, 200.0),
            color=(0.3, 0.3, 0.3),
        ))

        # Add road markings (visual only)
        self._create_road_visuals()

        # Create ego vehicle
        self._create_ego_vehicle()

        # Create NPC vehicles
        self._create_npc_vehicles()

        # Add lighting
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.9, 0.9, 0.9))
        light_cfg.func("/World/Light", light_cfg)

        # Clone environments
        self.scene.clone_environments(copy_from_source=False)

    def _create_road_visuals(self):
        """Create visual road markings."""
        # This will be overridden by specific environments
        pass

    def _create_ego_vehicle(self):
        """Create the ego vehicle."""
        # Create a simple box as vehicle placeholder
        # In full implementation, use proper vehicle USD assets
        ego_cfg = RigidObjectCfg(
            prim_path="/World/envs/env_.*/EgoVehicle",
            spawn=sim_utils.CuboidCfg(
                size=(self.cfg.vehicle_length, self.cfg.vehicle_width, self.cfg.vehicle_height),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    disable_gravity=True,
                    kinematic_enabled=True,
                ),
                mass_props=sim_utils.MassPropertiesCfg(mass=1500.0),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.5, 0.8)),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.75)),
        )
        self.ego_vehicle = RigidObject(ego_cfg)
        self.scene.rigid_objects["ego_vehicle"] = self.ego_vehicle

    def _create_npc_vehicles(self):
        """Create NPC vehicles."""
        self.npc_vehicles = []
        for i in range(self.cfg.num_npc_vehicles):
            npc_cfg = RigidObjectCfg(
                prim_path=f"/World/envs/env_.*/NPC_{i}",
                spawn=sim_utils.CuboidCfg(
                    size=(self.cfg.vehicle_length, self.cfg.vehicle_width, self.cfg.vehicle_height),
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(
                        disable_gravity=True,
                        kinematic_enabled=True,
                    ),
                    mass_props=sim_utils.MassPropertiesCfg(mass=1500.0),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.2, 0.2)),
                ),
                init_state=RigidObjectCfg.InitialStateCfg(
                    pos=(10.0 + i * 15.0, 0.0, 0.75)
                ),
            )
            npc = RigidObject(npc_cfg)
            self.npc_vehicles.append(npc)
            self.scene.rigid_objects[f"npc_{i}"] = npc

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        """Process actions before physics step."""
        # actions: [num_envs, 2] -> [steering, acceleration]
        self.actions = actions.clone()

        # Clamp actions
        self.actions[:, 0] = torch.clamp(
            self.actions[:, 0] * self.cfg.max_steering,
            -self.cfg.max_steering,
            self.cfg.max_steering
        )
        self.actions[:, 1] = torch.clamp(
            self.actions[:, 1] * self.cfg.max_acceleration,
            -self.cfg.max_acceleration,
            self.cfg.max_acceleration
        )

    def _apply_action(self) -> None:
        """Apply actions to vehicles using kinematic model."""
        dt = self.cfg.sim.dt * self.cfg.decimation

        # Get current ego state
        ego_pos = self.vehicle_positions[:, 0, :2]  # [num_envs, 2]
        ego_vel = self.vehicle_velocities[:, 0, :2]  # [num_envs, 2]
        ego_heading = self.vehicle_headings[:, 0]   # [num_envs]

        # Bicycle model update
        steering = self.actions[:, 0]
        acceleration = self.actions[:, 1]

        # Current speed
        speed = torch.norm(ego_vel, dim=1)

        # Update speed with acceleration
        new_speed = torch.clamp(
            speed + acceleration * dt,
            0.0,
            self.cfg.max_speed
        )

        # Update heading
        # Simple bicycle model: heading_rate = speed * tan(steering) / wheelbase
        wheelbase = self.cfg.vehicle_length * 0.6
        heading_rate = new_speed * torch.tan(steering) / wheelbase
        new_heading = ego_heading + heading_rate * dt

        # Update velocity
        new_vx = new_speed * torch.cos(new_heading)
        new_vy = new_speed * torch.sin(new_heading)

        # Update position
        new_x = ego_pos[:, 0] + new_vx * dt
        new_y = ego_pos[:, 1] + new_vy * dt

        # Store updated states
        self.vehicle_positions[:, 0, 0] = new_x
        self.vehicle_positions[:, 0, 1] = new_y
        self.vehicle_velocities[:, 0, 0] = new_vx
        self.vehicle_velocities[:, 0, 1] = new_vy
        self.vehicle_headings[:, 0] = new_heading

        # Update NPC vehicles (simple forward motion)
        self._update_npc_vehicles(dt)

        # Apply positions to simulation
        self._sync_vehicles_to_sim()

    def _update_npc_vehicles(self, dt: float):
        """Update NPC vehicle positions with simple behavior."""
        for i in range(1, self.num_vehicles):
            # NPCs move forward at constant speed
            speed = sample_uniform(
                self.cfg.npc_speed_range[0],
                self.cfg.npc_speed_range[1],
                (self.num_envs,),
                device=self.device
            )

            heading = self.vehicle_headings[:, i]

            # Update velocity
            self.vehicle_velocities[:, i, 0] = speed * torch.cos(heading)
            self.vehicle_velocities[:, i, 1] = speed * torch.sin(heading)

            # Update position
            self.vehicle_positions[:, i, 0] += self.vehicle_velocities[:, i, 0] * dt
            self.vehicle_positions[:, i, 1] += self.vehicle_velocities[:, i, 1] * dt

    def _sync_vehicles_to_sim(self):
        """Synchronize vehicle states to Isaac Sim."""
        # Update ego vehicle
        ego_pos = self.vehicle_positions[:, 0].clone()
        ego_pos[:, 2] = 0.75  # Fixed height

        # Create quaternion from heading
        ego_heading = self.vehicle_headings[:, 0]
        zeros = torch.zeros_like(ego_heading)
        ego_quat = quat_from_euler_xyz(zeros, zeros, ego_heading)

        self.ego_vehicle.write_root_pose_to_sim(
            torch.cat([ego_pos, ego_quat], dim=1)
        )

        # Update NPC vehicles
        for i, npc in enumerate(self.npc_vehicles):
            npc_pos = self.vehicle_positions[:, i + 1].clone()
            npc_pos[:, 2] = 0.75

            npc_heading = self.vehicle_headings[:, i + 1]
            npc_quat = quat_from_euler_xyz(zeros, zeros, npc_heading)

            npc.write_root_pose_to_sim(
                torch.cat([npc_pos, npc_quat], dim=1)
            )

    def _get_observations(self) -> dict:
        """Compute observations for the policy."""
        # Ego state: [x, y, vx, vy, heading]
        ego_state = torch.cat([
            self.vehicle_positions[:, 0, :2],
            self.vehicle_velocities[:, 0, :2],
            self.vehicle_headings[:, 0:1],
        ], dim=1)  # [num_envs, 5]

        # Relative states of nearby vehicles
        relative_states = []
        for i in range(1, min(self.num_vehicles, self.cfg.max_nearby_vehicles + 1)):
            rel_pos = self.vehicle_positions[:, i, :2] - self.vehicle_positions[:, 0, :2]
            rel_vel = self.vehicle_velocities[:, i, :2] - self.vehicle_velocities[:, 0, :2]
            relative_states.append(torch.cat([rel_pos, rel_vel], dim=1))

        # Pad if fewer vehicles
        while len(relative_states) < self.cfg.max_nearby_vehicles:
            relative_states.append(torch.zeros((self.num_envs, 4), device=self.device))

        relative_obs = torch.cat(relative_states, dim=1)  # [num_envs, 40]

        obs = torch.cat([ego_state, relative_obs], dim=1)

        return {"policy": obs}

    def _get_rewards(self) -> torch.Tensor:
        """Compute rewards."""
        rewards = torch.zeros(self.num_envs, device=self.device)

        # Progress reward (forward movement)
        ego_vel = self.vehicle_velocities[:, 0]
        forward_speed = ego_vel[:, 0]  # Assuming x is forward
        rewards += self.cfg.rew_scale_progress * forward_speed

        # Collision penalty
        collision_mask = self._check_collisions()
        rewards += self.cfg.rew_scale_collision * collision_mask.float()

        # Lane keeping reward
        lane_deviation = torch.abs(self.vehicle_positions[:, 0, 1])
        rewards -= self.cfg.rew_scale_lane_keeping * lane_deviation

        # Speed reward (encourage target speed)
        target_speed = 10.0  # m/s
        speed = torch.norm(self.vehicle_velocities[:, 0, :2], dim=1)
        speed_error = torch.abs(speed - target_speed)
        rewards -= self.cfg.rew_scale_speed * speed_error

        # Comfort penalty (penalize jerky actions)
        if hasattr(self, 'prev_actions'):
            action_change = torch.norm(self.actions - self.prev_actions, dim=1)
            rewards += self.cfg.rew_scale_comfort * action_change
        self.prev_actions = self.actions.clone()

        return rewards

    def _check_collisions(self) -> torch.Tensor:
        """Check for collisions between ego and other vehicles."""
        collision_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        ego_pos = self.vehicle_positions[:, 0, :2]

        for i in range(1, self.num_vehicles):
            npc_pos = self.vehicle_positions[:, i, :2]
            distance = torch.norm(ego_pos - npc_pos, dim=1)
            collision_mask |= (distance < self.cfg.collision_distance)

        return collision_mask

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute termination conditions."""
        # Collision termination
        collision_mask = self._check_collisions()

        # Out of bounds termination
        ego_pos = self.vehicle_positions[:, 0, :2]
        out_of_bounds = (torch.abs(ego_pos[:, 0]) > 100.0) | (torch.abs(ego_pos[:, 1]) > 50.0)

        terminated = collision_mask | out_of_bounds
        truncated = torch.zeros_like(terminated)

        return terminated, truncated

    def _reset_idx(self, env_ids: Sequence[int]):
        """Reset specific environments."""
        super()._reset_idx(env_ids)

        num_reset = len(env_ids)

        # Reset ego vehicle
        self.vehicle_positions[env_ids, 0] = torch.tensor(
            [0.0, 0.0, 0.75], device=self.device
        ).expand(num_reset, -1)
        self.vehicle_velocities[env_ids, 0] = torch.zeros(3, device=self.device)
        self.vehicle_headings[env_ids, 0] = 0.0

        # Reset NPC vehicles with random positions
        for i in range(1, self.num_vehicles):
            x_offset = sample_uniform(10.0, 50.0, (num_reset,), device=self.device)
            y_offset = sample_uniform(-10.0, 10.0, (num_reset,), device=self.device)

            self.vehicle_positions[env_ids, i, 0] = x_offset
            self.vehicle_positions[env_ids, i, 1] = y_offset
            self.vehicle_positions[env_ids, i, 2] = 0.75

            speed = sample_uniform(
                self.cfg.npc_speed_range[0],
                self.cfg.npc_speed_range[1],
                (num_reset,),
                device=self.device
            )
            heading = sample_uniform(-0.1, 0.1, (num_reset,), device=self.device)

            self.vehicle_velocities[env_ids, i, 0] = speed * torch.cos(heading)
            self.vehicle_velocities[env_ids, i, 1] = speed * torch.sin(heading)
            self.vehicle_headings[env_ids, i] = heading

        # Sync to sim
        self._sync_vehicles_to_sim()

    # ==================== Risk Metrics ====================

    def compute_ttc(self) -> torch.Tensor:
        """
        Compute Time-To-Collision for each NPC vehicle.

        Returns:
            TTC values: [num_envs, num_npc_vehicles]
        """
        ego_pos = self.vehicle_positions[:, 0, :2]
        ego_vel = self.vehicle_velocities[:, 0, :2]

        ttc_values = torch.full(
            (self.num_envs, self.num_vehicles - 1),
            float('inf'),
            device=self.device
        )

        for i in range(1, self.num_vehicles):
            npc_pos = self.vehicle_positions[:, i, :2]
            npc_vel = self.vehicle_velocities[:, i, :2]

            # Relative position and velocity
            rel_pos = npc_pos - ego_pos
            rel_vel = npc_vel - ego_vel

            # Compute TTC using quadratic formula
            # |rel_pos + rel_vel * t|^2 = collision_distance^2
            a = torch.sum(rel_vel ** 2, dim=1)
            b = 2 * torch.sum(rel_pos * rel_vel, dim=1)
            c = torch.sum(rel_pos ** 2, dim=1) - self.cfg.collision_distance ** 2

            discriminant = b ** 2 - 4 * a * c

            # Valid TTC only if discriminant >= 0 and approaching
            valid_mask = (discriminant >= 0) & (b < 0)

            ttc = torch.where(
                valid_mask,
                (-b - torch.sqrt(torch.clamp(discriminant, min=0))) / (2 * a + 1e-6),
                torch.tensor(float('inf'), device=self.device)
            )

            ttc_values[:, i - 1] = ttc

        self.ttc_values = ttc_values
        return ttc_values

    def compute_thw(self) -> torch.Tensor:
        """
        Compute Time Headway for vehicles ahead.

        Returns:
            THW values: [num_envs, num_npc_vehicles]
        """
        ego_pos = self.vehicle_positions[:, 0, :2]
        ego_vel = self.vehicle_velocities[:, 0, :2]
        ego_speed = torch.norm(ego_vel, dim=1)

        thw_values = torch.full(
            (self.num_envs, self.num_vehicles - 1),
            float('inf'),
            device=self.device
        )

        for i in range(1, self.num_vehicles):
            npc_pos = self.vehicle_positions[:, i, :2]

            # Distance in forward direction
            rel_pos = npc_pos - ego_pos
            distance = torch.norm(rel_pos, dim=1)

            # THW = distance / ego_speed
            thw = distance / (ego_speed + 1e-6)
            thw_values[:, i - 1] = thw

        return thw_values

    # ==================== Data Export ====================

    def export_trajectory_step(self, timestamp: float):
        """Export current state to trajectory buffer."""
        if not self.cfg.export_trajectory:
            return

        if self.step_count % self.cfg.export_frequency != 0:
            self.step_count += 1
            return

        # Export first environment only (for simplicity)
        env_idx = 0

        for vehicle_idx in range(self.num_vehicles):
            record = TrajectoryRecord(
                timestamp=timestamp,
                vehicle_id=vehicle_idx,
                x=self.vehicle_positions[env_idx, vehicle_idx, 0].item(),
                y=self.vehicle_positions[env_idx, vehicle_idx, 1].item(),
                vx=self.vehicle_velocities[env_idx, vehicle_idx, 0].item(),
                vy=self.vehicle_velocities[env_idx, vehicle_idx, 1].item(),
                heading=self.vehicle_headings[env_idx, vehicle_idx].item(),
                vehicle_type="ego" if vehicle_idx == 0 else "npc"
            )
            self.trajectory_buffer.append(record)

        self.step_count += 1

    def get_trajectory_data(self) -> List[Dict]:
        """
        Get trajectory data in autodrive-compatible format.

        Returns:
            List of trajectory records as dictionaries.
        """
        return [
            {
                "timestamp": r.timestamp,
                "vehicle_id": r.vehicle_id,
                "x": r.x,
                "y": r.y,
                "vx": r.vx,
                "vy": r.vy,
                "heading": r.heading,
                "vehicle_type": r.vehicle_type
            }
            for r in self.trajectory_buffer
        ]

    def clear_trajectory_buffer(self):
        """Clear the trajectory buffer."""
        self.trajectory_buffer = []
        self.step_count = 0
