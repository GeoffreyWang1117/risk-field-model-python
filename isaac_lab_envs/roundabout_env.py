# Copyright (c) 2024, Autodrive Project
# SPDX-License-Identifier: BSD-3-Clause

"""
Roundabout driving environment for Isaac Lab.

This environment simulates roundabout scenarios similar to the rounD dataset,
featuring circular traffic flow with multiple entry/exit points.
"""

from __future__ import annotations

import torch
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .base_driving_env import BaseDrivingEnv, BaseDrivingEnvCfg


@dataclass
class RoundaboutEnvCfg(BaseDrivingEnvCfg):
    """Configuration for the roundabout driving environment."""

    # Environment identification
    env_name: str = "RoundaboutEnv"
    scenario_type: str = "roundabout"

    # Roundabout geometry
    inner_radius: float = 15.0  # meters (inner circle radius)
    outer_radius: float = 25.0  # meters (outer circle radius)
    num_lanes: int = 2  # lanes within roundabout
    lane_width: float = 3.5  # meters

    # Entry/Exit configuration
    num_arms: int = 4  # number of entry/exit arms
    arm_length: float = 80.0  # meters (length of approach roads)
    arm_width: float = 7.0  # meters (width of approach roads)
    entry_angle_offset: float = 0.0  # radians (rotation of entire roundabout)

    # Traffic configuration
    num_vehicles_in_roundabout: int = 4
    num_vehicles_per_arm: int = 2
    vehicle_spacing_in_roundabout: float = 15.0  # minimum spacing

    # Spawn configuration
    ego_spawn_arm: int = 0  # which arm to spawn ego (0 to num_arms-1)
    ego_target_arm: int = 2  # which arm is ego's destination

    # Yield behavior
    yield_distance: float = 20.0  # distance to check for yielding
    yield_time_gap: float = 4.0  # seconds gap required for safe entry

    # Speed limits
    roundabout_speed_limit: float = 8.0  # m/s (lower speed in roundabout)
    approach_speed_limit: float = 13.0  # m/s

    # Risk weights specific to roundabout
    yield_violation_penalty: float = 5.0
    wrong_lane_penalty: float = 3.0
    exit_miss_penalty: float = 2.0


class RoundaboutEnv(BaseDrivingEnv):
    """
    Roundabout driving environment simulating circular traffic flow.

    This environment is designed to match rounD dataset scenarios, featuring:
    - Circular roundabout with configurable geometry
    - Multiple entry/exit arms
    - Yield-at-entry traffic rules
    - Lane-keeping within roundabout
    - Exit maneuver execution

    Key behaviors modeled:
    - Approaching and yielding at roundabout entry
    - Merging into circulating traffic
    - Lane selection within roundabout
    - Exit timing and maneuver execution
    - Gap acceptance for entry decisions
    """

    cfg: RoundaboutEnvCfg

    def __init__(self, cfg: RoundaboutEnvCfg, render_mode: str | None = None, **kwargs):
        """Initialize the roundabout environment."""
        super().__init__(cfg, render_mode, **kwargs)

        # Roundabout-specific state
        self._arm_positions = []
        self._arm_headings = []
        self._ego_in_roundabout = None
        self._ego_entry_time = None
        self._circulating_vehicles = []

    def _setup_scene(self):
        """Set up the roundabout scene with circular road and approach arms."""
        super()._setup_scene()

        # Compute arm positions and headings
        self._setup_roundabout_geometry()

        # Initialize tracking variables
        self._ego_in_roundabout = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._ego_entry_time = torch.zeros(self.num_envs, device=self.device)

    def _setup_roundabout_geometry(self):
        """Define the roundabout geometry including arms."""
        # Compute arm positions (evenly distributed around roundabout)
        self._arm_positions = []
        self._arm_headings = []

        for i in range(self.cfg.num_arms):
            angle = 2 * math.pi * i / self.cfg.num_arms + self.cfg.entry_angle_offset

            # Entry point at outer radius
            entry_x = self.cfg.outer_radius * math.cos(angle)
            entry_y = self.cfg.outer_radius * math.sin(angle)

            # Arm extends outward from entry point
            arm_end_x = (self.cfg.outer_radius + self.cfg.arm_length) * math.cos(angle)
            arm_end_y = (self.cfg.outer_radius + self.cfg.arm_length) * math.sin(angle)

            self._arm_positions.append({
                "entry": torch.tensor([entry_x, entry_y], device=self.device),
                "end": torch.tensor([arm_end_x, arm_end_y], device=self.device),
                "angle": angle,
            })

            # Heading to enter roundabout (tangent to circle, counterclockwise)
            entry_heading = angle + math.pi / 2  # perpendicular to radial direction
            self._arm_headings.append(entry_heading)

        # Convert to tensors for vectorized operations
        self._arm_entries = torch.stack([arm["entry"] for arm in self._arm_positions])
        self._arm_ends = torch.stack([arm["end"] for arm in self._arm_positions])
        self._arm_angles = torch.tensor([arm["angle"] for arm in self._arm_positions], device=self.device)

    def _get_observations(self) -> Dict[str, torch.Tensor]:
        """Get observations including roundabout-specific features."""
        obs = super()._get_observations()

        # Additional roundabout-specific observations would include:
        # - Distance to roundabout entry
        # - Gap to circulating vehicles
        # - Distance to target exit
        # - Current lane within roundabout

        return obs

    def _get_rewards(self) -> torch.Tensor:
        """Compute rewards with roundabout-specific components."""
        base_rewards = super()._get_rewards()

        # Add roundabout-specific rewards
        roundabout_rewards = torch.zeros(self.num_envs, device=self.device)

        # Update roundabout status
        self._update_roundabout_status()

        # Reward for successful entry
        roundabout_rewards += self._compute_entry_reward()

        # Reward for proper lane keeping in roundabout
        roundabout_rewards += self._compute_roundabout_lane_reward()

        # Reward for successful exit
        roundabout_rewards += self._compute_exit_reward()

        # Penalty for yield violations
        roundabout_rewards -= self._compute_yield_penalty()

        # Speed compliance reward
        roundabout_rewards += self._compute_speed_compliance_reward()

        return base_rewards + roundabout_rewards

    def _update_roundabout_status(self):
        """Update whether ego is inside the roundabout."""
        ego_pos = self._ego_state[:, :2]

        # Check if within roundabout ring
        dist_from_center = torch.norm(ego_pos, dim=-1)
        in_roundabout = (dist_from_center >= self.cfg.inner_radius) & \
                        (dist_from_center <= self.cfg.outer_radius)

        # Track entry time
        just_entered = in_roundabout & ~self._ego_in_roundabout
        self._ego_entry_time[just_entered] = self._current_time

        self._ego_in_roundabout = in_roundabout

    def _compute_entry_reward(self) -> torch.Tensor:
        """Reward for safely entering the roundabout."""
        rewards = torch.zeros(self.num_envs, device=self.device)

        ego_pos = self._ego_state[:, :2]

        # Check if ego just entered roundabout
        dist_from_center = torch.norm(ego_pos, dim=-1)
        at_entry = (dist_from_center > self.cfg.outer_radius - 5) & \
                   (dist_from_center < self.cfg.outer_radius + 5)

        # Reward for being at entry with safe gap
        if at_entry.any():
            gap = self._compute_entry_gap()
            safe_entry = at_entry & (gap > self.cfg.yield_time_gap)
            rewards[safe_entry] = 2.0

        # Bonus for successfully entering
        just_entered = self._ego_in_roundabout & (self._ego_entry_time == self._current_time)
        rewards[just_entered] += 3.0

        return rewards

    def _compute_entry_gap(self) -> torch.Tensor:
        """Compute the time gap to approaching circulating vehicles."""
        gap = torch.full((self.num_envs,), float('inf'), device=self.device)

        ego_pos = self._ego_state[:, :2]

        # Find vehicles circulating in the roundabout
        for i in range(self.cfg.num_npc_vehicles):
            npc_pos = self._npc_states[:, i, :2]
            npc_vel = self._npc_states[:, i, 2:4]

            # Check if NPC is in roundabout
            npc_dist = torch.norm(npc_pos, dim=-1)
            npc_in_roundabout = (npc_dist >= self.cfg.inner_radius) & \
                                (npc_dist <= self.cfg.outer_radius)

            if npc_in_roundabout.any():
                # Compute angular position of NPC
                npc_angle = torch.atan2(npc_pos[:, 1], npc_pos[:, 0])

                # Compute ego's entry point angle
                ego_dist = torch.norm(ego_pos, dim=-1)
                ego_angle = torch.atan2(ego_pos[:, 1], ego_pos[:, 0])

                # Angular distance (NPC approaching ego's entry)
                # Assuming counterclockwise flow
                angular_diff = (ego_angle - npc_angle) % (2 * math.pi)

                # Convert to time gap
                npc_speed = torch.norm(npc_vel, dim=-1)
                arc_distance = angular_diff * (self.cfg.inner_radius + self.cfg.outer_radius) / 2
                time_gap = arc_distance / (npc_speed + 1e-6)

                # Only consider NPCs approaching (small positive angular diff)
                approaching = npc_in_roundabout & (angular_diff > 0) & (angular_diff < math.pi)
                gap = torch.where(approaching, torch.minimum(gap, time_gap), gap)

        return gap

    def _compute_roundabout_lane_reward(self) -> torch.Tensor:
        """Reward for staying in the correct lane within roundabout."""
        rewards = torch.zeros(self.num_envs, device=self.device)

        if not self._ego_in_roundabout.any():
            return rewards

        ego_pos = self._ego_state[:, :2]

        # Compute distance from center
        dist_from_center = torch.norm(ego_pos, dim=-1)

        # Ideal lane position (outer lane for entering/exiting, inner for through traffic)
        # Simplified: reward for being in valid lane range
        in_valid_lane = (dist_from_center >= self.cfg.inner_radius + self.cfg.lane_width * 0.3) & \
                        (dist_from_center <= self.cfg.outer_radius - self.cfg.lane_width * 0.3)

        rewards[self._ego_in_roundabout & in_valid_lane] = 0.5

        # Penalty for being too close to inner or outer edge
        too_inner = self._ego_in_roundabout & (dist_from_center < self.cfg.inner_radius + 1.0)
        too_outer = self._ego_in_roundabout & (dist_from_center > self.cfg.outer_radius - 1.0)

        rewards[too_inner] = -self.cfg.wrong_lane_penalty
        rewards[too_outer] = -self.cfg.wrong_lane_penalty

        return rewards

    def _compute_exit_reward(self) -> torch.Tensor:
        """Reward for successfully exiting at the target arm."""
        rewards = torch.zeros(self.num_envs, device=self.device)

        ego_pos = self._ego_state[:, :2]

        # Target exit position
        target_arm = self.cfg.ego_target_arm
        target_exit = self._arm_positions[target_arm]["entry"]

        # Distance to target exit
        dist_to_exit = torch.norm(ego_pos - target_exit, dim=-1)

        # Check if approaching correct exit
        near_exit = dist_to_exit < 10.0

        # Check if actually exiting (moving away from center)
        dist_from_center = torch.norm(ego_pos, dim=-1)
        ego_vel = self._ego_state[:, 2:4]
        radial_vel = (ego_pos[:, 0] * ego_vel[:, 0] + ego_pos[:, 1] * ego_vel[:, 1]) / (dist_from_center + 1e-6)
        exiting = radial_vel > 0.5  # Moving outward

        # Reward for correct exit
        correct_exit = near_exit & exiting
        rewards[correct_exit] = 5.0

        # Check for wrong exit
        for i in range(self.cfg.num_arms):
            if i != target_arm:
                wrong_exit = self._arm_positions[i]["entry"]
                dist_to_wrong = torch.norm(ego_pos - wrong_exit, dim=-1)
                wrong_exit_taken = (dist_to_wrong < 10.0) & exiting
                rewards[wrong_exit_taken] = -self.cfg.exit_miss_penalty

        return rewards

    def _compute_yield_penalty(self) -> torch.Tensor:
        """Penalty for failing to yield to circulating traffic."""
        penalties = torch.zeros(self.num_envs, device=self.device)

        # Only check when approaching entry
        ego_pos = self._ego_state[:, :2]
        dist_from_center = torch.norm(ego_pos, dim=-1)

        at_entry = (dist_from_center > self.cfg.outer_radius) & \
                   (dist_from_center < self.cfg.outer_radius + self.cfg.yield_distance)

        if at_entry.any():
            gap = self._compute_entry_gap()
            ego_speed = torch.norm(self._ego_state[:, 2:4], dim=-1)

            # Penalty for entering with insufficient gap while moving
            unsafe_entry = at_entry & (gap < self.cfg.yield_time_gap) & (ego_speed > 2.0)
            penalties[unsafe_entry] = self.cfg.yield_violation_penalty

        return penalties

    def _compute_speed_compliance_reward(self) -> torch.Tensor:
        """Reward for appropriate speed in roundabout vs approach."""
        rewards = torch.zeros(self.num_envs, device=self.device)

        ego_speed = torch.norm(self._ego_state[:, 2:4], dim=-1)

        # In roundabout: reward for staying under roundabout speed limit
        in_rb_good_speed = self._ego_in_roundabout & (ego_speed <= self.cfg.roundabout_speed_limit)
        rewards[in_rb_good_speed] = 0.3

        in_rb_over_speed = self._ego_in_roundabout & (ego_speed > self.cfg.roundabout_speed_limit * 1.2)
        rewards[in_rb_over_speed] = -1.0

        # On approach: reward for appropriate approach speed
        not_in_rb = ~self._ego_in_roundabout
        approach_good_speed = not_in_rb & (ego_speed > 3.0) & (ego_speed <= self.cfg.approach_speed_limit)
        rewards[approach_good_speed] = 0.2

        return rewards

    def compute_roundabout_risk_metrics(self) -> Dict[str, torch.Tensor]:
        """Compute roundabout-specific risk metrics."""
        metrics = {
            "ttc": self.compute_ttc(),
            "thw": self.compute_thw(),
            "entry_gap": self._compute_entry_gap(),
            "lane_deviation": self._compute_lane_deviation(),
            "exit_distance": self._compute_exit_distance(),
        }
        return metrics

    def _compute_lane_deviation(self) -> torch.Tensor:
        """Compute deviation from ideal lane center within roundabout."""
        deviation = torch.zeros(self.num_envs, device=self.device)

        if not self._ego_in_roundabout.any():
            return deviation

        ego_pos = self._ego_state[:, :2]
        dist_from_center = torch.norm(ego_pos, dim=-1)

        # Ideal radius (center of outer lane)
        ideal_radius = self.cfg.outer_radius - self.cfg.lane_width / 2

        deviation = torch.abs(dist_from_center - ideal_radius)
        deviation[~self._ego_in_roundabout] = 0.0

        return deviation

    def _compute_exit_distance(self) -> torch.Tensor:
        """Compute distance to target exit."""
        ego_pos = self._ego_state[:, :2]
        target_exit = self._arm_positions[self.cfg.ego_target_arm]["entry"]
        return torch.norm(ego_pos - target_exit, dim=-1)

    def get_scenario_metadata(self) -> Dict:
        """Get metadata about the current scenario for data export."""
        metadata = super().get_scenario_metadata() if hasattr(super(), 'get_scenario_metadata') else {}
        metadata.update({
            "scenario_type": "roundabout",
            "inner_radius": self.cfg.inner_radius,
            "outer_radius": self.cfg.outer_radius,
            "num_arms": self.cfg.num_arms,
            "num_lanes": self.cfg.num_lanes,
            "ego_spawn_arm": self.cfg.ego_spawn_arm,
            "ego_target_arm": self.cfg.ego_target_arm,
        })
        return metadata

    def _compute_circular_heading_error(self) -> torch.Tensor:
        """Compute heading error relative to tangent direction in roundabout."""
        heading_error = torch.zeros(self.num_envs, device=self.device)

        if not self._ego_in_roundabout.any():
            return heading_error

        ego_pos = self._ego_state[:, :2]
        ego_heading = self._ego_state[:, 4]

        # Compute tangent direction (counterclockwise)
        ego_angle = torch.atan2(ego_pos[:, 1], ego_pos[:, 0])
        tangent_heading = ego_angle + math.pi / 2  # perpendicular to radial

        # Normalize heading difference
        diff = tangent_heading - ego_heading
        diff = torch.atan2(torch.sin(diff), torch.cos(diff))

        heading_error[self._ego_in_roundabout] = torch.abs(diff[self._ego_in_roundabout])

        return heading_error
