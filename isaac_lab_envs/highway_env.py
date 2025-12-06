# Copyright (c) 2024, Autodrive Project
# SPDX-License-Identifier: BSD-3-Clause

"""
Highway driving environment for Isaac Lab.

This environment simulates highway scenarios similar to the exiD dataset,
featuring high-speed multi-lane driving with merge/exit ramps.
"""

from __future__ import annotations

import torch
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from enum import IntEnum

from .base_driving_env import BaseDrivingEnv, BaseDrivingEnvCfg


class LaneChangeDirection(IntEnum):
    """Lane change direction enumeration."""
    NONE = 0
    LEFT = 1
    RIGHT = 2


@dataclass
class HighwayEnvCfg(BaseDrivingEnvCfg):
    """Configuration for the highway driving environment."""

    # Environment identification
    env_name: str = "HighwayEnv"
    scenario_type: str = "highway"

    # Highway geometry
    num_lanes: int = 3
    lane_width: float = 3.7  # meters (standard highway lane)
    highway_length: float = 500.0  # meters
    highway_curvature: float = 0.0  # 1/radius, 0 for straight

    # Merge/Exit ramp configuration
    has_on_ramp: bool = True
    has_off_ramp: bool = True
    on_ramp_position: float = 100.0  # meters from start
    off_ramp_position: float = 400.0  # meters from start
    ramp_length: float = 150.0  # meters
    ramp_lane_width: float = 3.5  # meters
    merge_taper_length: float = 50.0  # meters

    # Speed configuration
    speed_limit: float = 33.0  # m/s (~120 km/h)
    min_speed: float = 22.0  # m/s (~80 km/h) minimum highway speed
    ramp_speed_limit: float = 15.0  # m/s for ramps

    # Traffic configuration
    traffic_density: float = 0.05  # vehicles per meter per lane
    truck_ratio: float = 0.15  # percentage of trucks
    aggressive_driver_ratio: float = 0.1  # percentage of aggressive drivers

    # Spawn configuration
    ego_spawn_lane: int = 1  # middle lane
    ego_spawn_position: float = 50.0  # meters from start
    ego_spawn_on_ramp: bool = False  # spawn on ramp instead of highway

    # Lane change parameters
    lane_change_duration: float = 3.0  # seconds
    safe_lane_change_gap: float = 30.0  # meters front and rear
    lane_change_check_distance: float = 50.0  # meters to check

    # Risk weights
    tailgating_penalty: float = 3.0
    unsafe_lane_change_penalty: float = 5.0
    merge_violation_penalty: float = 4.0


class HighwayEnv(BaseDrivingEnv):
    """
    Highway driving environment simulating multi-lane high-speed scenarios.

    This environment is designed to match exiD dataset scenarios, featuring:
    - Multi-lane highway with configurable geometry
    - On-ramp and off-ramp merge zones
    - High-speed traffic with various vehicle types
    - Lane change maneuvers
    - Car-following behavior at highway speeds

    Key behaviors modeled:
    - Lane keeping at high speeds
    - Safe lane change execution
    - Merge from on-ramp into traffic
    - Exit via off-ramp
    - Maintaining safe following distances
    """

    cfg: HighwayEnvCfg

    def __init__(self, cfg: HighwayEnvCfg, render_mode: str | None = None, **kwargs):
        """Initialize the highway environment."""
        super().__init__(cfg, render_mode, **kwargs)

        # Highway-specific state
        self._lane_positions = None
        self._ego_current_lane = None
        self._ego_target_lane = None
        self._lane_change_progress = None
        self._lane_change_direction = None

    def _setup_scene(self):
        """Set up the highway scene with lanes, ramps, and traffic."""
        super()._setup_scene()

        # Compute lane center positions
        self._setup_lane_positions()

        # Initialize lane tracking
        self._ego_current_lane = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._ego_target_lane = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._lane_change_progress = torch.zeros(self.num_envs, device=self.device)
        self._lane_change_direction = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

    def _setup_lane_positions(self):
        """Compute lane center positions."""
        # Lane 0 is rightmost (closest to shoulder/ramp)
        total_width = self.cfg.num_lanes * self.cfg.lane_width
        lane_centers = []

        for i in range(self.cfg.num_lanes):
            # Y position of lane center (0 is rightmost lane center)
            y_pos = i * self.cfg.lane_width
            lane_centers.append(y_pos)

        self._lane_positions = torch.tensor(lane_centers, device=self.device)

    def _get_observations(self) -> Dict[str, torch.Tensor]:
        """Get observations including highway-specific features."""
        obs = super()._get_observations()

        # Highway-specific observations would include:
        # - Current lane index
        # - Distance to lane centers
        # - Vehicles in adjacent lanes (for lane change decisions)
        # - Distance to on-ramp/off-ramp
        # - Current speed relative to traffic flow

        return obs

    def _get_rewards(self) -> torch.Tensor:
        """Compute rewards with highway-specific components."""
        base_rewards = super()._get_rewards()

        # Add highway-specific rewards
        highway_rewards = torch.zeros(self.num_envs, device=self.device)

        # Update lane tracking
        self._update_lane_tracking()

        # Lane keeping reward
        highway_rewards += self._compute_lane_keeping_reward()

        # Speed maintenance reward
        highway_rewards += self._compute_speed_reward()

        # Safe following distance reward
        highway_rewards += self._compute_following_distance_reward()

        # Lane change rewards/penalties
        highway_rewards += self._compute_lane_change_reward()

        # Merge zone behavior (if applicable)
        if self.cfg.has_on_ramp or self.cfg.has_off_ramp:
            highway_rewards += self._compute_merge_reward()

        return base_rewards + highway_rewards

    def _update_lane_tracking(self):
        """Update ego's current lane based on position."""
        ego_y = self._ego_state[:, 1]

        # Find closest lane
        distances = torch.abs(ego_y.unsqueeze(1) - self._lane_positions.unsqueeze(0))
        self._ego_current_lane = torch.argmin(distances, dim=1)

    def _compute_lane_keeping_reward(self) -> torch.Tensor:
        """Reward for staying centered in lane."""
        rewards = torch.zeros(self.num_envs, device=self.device)

        ego_y = self._ego_state[:, 1]
        current_lane_center = self._lane_positions[self._ego_current_lane]

        # Distance from lane center
        deviation = torch.abs(ego_y - current_lane_center)

        # Reward for being centered (max reward at center, decreasing with deviation)
        centered = deviation < 0.5
        rewards[centered] = 0.5

        slightly_off = (deviation >= 0.5) & (deviation < 1.5)
        rewards[slightly_off] = 0.2

        # Penalty for being too far from center (straddling lanes)
        straddling = deviation >= self.cfg.lane_width / 2
        rewards[straddling] = -1.0

        return rewards

    def _compute_speed_reward(self) -> torch.Tensor:
        """Reward for maintaining appropriate highway speed."""
        rewards = torch.zeros(self.num_envs, device=self.device)

        ego_speed = torch.norm(self._ego_state[:, 2:4], dim=-1)
        ego_x = self._ego_state[:, 0]

        # Check if in ramp zone
        in_on_ramp = self.cfg.has_on_ramp & (ego_x >= self.cfg.on_ramp_position) & \
                     (ego_x < self.cfg.on_ramp_position + self.cfg.ramp_length)
        in_off_ramp = self.cfg.has_off_ramp & (ego_x >= self.cfg.off_ramp_position) & \
                      (ego_x < self.cfg.off_ramp_position + self.cfg.ramp_length)
        in_ramp = in_on_ramp | in_off_ramp

        # Highway speed rewards
        highway_mask = ~in_ramp

        # Good speed range
        good_speed = highway_mask & (ego_speed >= self.cfg.min_speed) & (ego_speed <= self.cfg.speed_limit)
        rewards[good_speed] = 0.5

        # Slightly over limit (small penalty)
        over_limit = highway_mask & (ego_speed > self.cfg.speed_limit) & (ego_speed <= self.cfg.speed_limit * 1.1)
        rewards[over_limit] = -0.2

        # Significantly over limit
        way_over = highway_mask & (ego_speed > self.cfg.speed_limit * 1.1)
        rewards[way_over] = -1.0

        # Too slow (dangerous on highway)
        too_slow = highway_mask & (ego_speed < self.cfg.min_speed * 0.8)
        rewards[too_slow] = -2.0

        # Ramp speed rewards (lower limits)
        ramp_good_speed = in_ramp & (ego_speed <= self.cfg.ramp_speed_limit)
        rewards[ramp_good_speed] = 0.3

        return rewards

    def _compute_following_distance_reward(self) -> torch.Tensor:
        """Reward for maintaining safe following distance (avoid tailgating)."""
        rewards = torch.zeros(self.num_envs, device=self.device)

        ego_pos = self._ego_state[:, :2]
        ego_vel = self._ego_state[:, 2:4]
        ego_speed = torch.norm(ego_vel, dim=-1)

        # Find vehicle directly ahead in same lane
        min_front_dist = torch.full((self.num_envs,), float('inf'), device=self.device)

        for i in range(self.cfg.num_npc_vehicles):
            npc_pos = self._npc_states[:, i, :2]
            npc_vel = self._npc_states[:, i, 2:4]

            # Check if NPC is ahead (positive x difference)
            dx = npc_pos[:, 0] - ego_pos[:, 0]
            dy = npc_pos[:, 1] - ego_pos[:, 1]

            # In same lane (small y difference)
            same_lane = torch.abs(dy) < self.cfg.lane_width * 0.7

            # Ahead of ego
            ahead = dx > 0

            # Update minimum front distance
            valid = same_lane & ahead
            dist = torch.where(valid, dx, torch.full_like(dx, float('inf')))
            min_front_dist = torch.minimum(min_front_dist, dist)

        # Safe following distance is speed-dependent (2-second rule)
        safe_distance = ego_speed * 2.0  # 2 second gap

        # Good following distance
        safe = min_front_dist >= safe_distance
        rewards[safe] = 0.3

        # Getting close (warning)
        close = (min_front_dist < safe_distance) & (min_front_dist >= safe_distance * 0.5)
        rewards[close] = -0.5

        # Tailgating
        tailgating = min_front_dist < safe_distance * 0.5
        rewards[tailgating] = -self.cfg.tailgating_penalty

        return rewards

    def _compute_lane_change_reward(self) -> torch.Tensor:
        """Reward/penalty for lane change behavior."""
        rewards = torch.zeros(self.num_envs, device=self.device)

        # Detect lane change in progress
        ego_y = self._ego_state[:, 1]
        ego_vy = self._ego_state[:, 3]

        # Significant lateral velocity indicates lane change
        changing_lanes = torch.abs(ego_vy) > 0.5

        if changing_lanes.any():
            # Check if lane change is safe
            safe = self._check_lane_change_safety()

            # Reward safe lane changes
            safe_change = changing_lanes & safe
            rewards[safe_change] = 1.0

            # Penalize unsafe lane changes
            unsafe_change = changing_lanes & ~safe
            rewards[unsafe_change] = -self.cfg.unsafe_lane_change_penalty

        return rewards

    def _check_lane_change_safety(self) -> torch.Tensor:
        """Check if current lane change is safe."""
        safe = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)

        ego_pos = self._ego_state[:, :2]
        ego_vel = self._ego_state[:, 2:4]
        ego_vy = ego_vel[:, 1]

        # Determine target lane based on lateral velocity
        changing_left = ego_vy > 0.5
        changing_right = ego_vy < -0.5

        for i in range(self.cfg.num_npc_vehicles):
            npc_pos = self._npc_states[:, i, :2]
            npc_vel = self._npc_states[:, i, 2:4]

            dx = npc_pos[:, 0] - ego_pos[:, 0]
            dy = npc_pos[:, 1] - ego_pos[:, 1]

            # Check if NPC is in target lane
            in_left_lane = dy > self.cfg.lane_width * 0.3
            in_right_lane = dy < -self.cfg.lane_width * 0.3

            # Check longitudinal gap
            too_close = torch.abs(dx) < self.cfg.safe_lane_change_gap

            # Unsafe if NPC in target lane and too close
            unsafe_left = changing_left & in_left_lane & too_close
            unsafe_right = changing_right & in_right_lane & too_close

            safe = safe & ~unsafe_left & ~unsafe_right

        return safe

    def _compute_merge_reward(self) -> torch.Tensor:
        """Reward for proper merge zone behavior."""
        rewards = torch.zeros(self.num_envs, device=self.device)

        ego_pos = self._ego_state[:, :2]
        ego_x = ego_pos[:, 0]
        ego_y = ego_pos[:, 1]

        # On-ramp merge zone
        if self.cfg.has_on_ramp:
            in_merge_zone = (ego_x >= self.cfg.on_ramp_position) & \
                            (ego_x < self.cfg.on_ramp_position + self.cfg.merge_taper_length)

            if in_merge_zone.any():
                # Check if successfully merged (in rightmost lane)
                in_right_lane = ego_y < self.cfg.lane_width
                merged = in_merge_zone & in_right_lane

                # Check merge safety (gap to other vehicles)
                safe_merge = self._check_merge_safety()

                # Reward safe merge completion
                rewards[merged & safe_merge] = 3.0

                # Penalty for forced merge (unsafe)
                rewards[merged & ~safe_merge] = -self.cfg.merge_violation_penalty

        # Off-ramp exit zone
        if self.cfg.has_off_ramp:
            approaching_exit = (ego_x >= self.cfg.off_ramp_position - 50) & \
                               (ego_x < self.cfg.off_ramp_position)

            # Reward for being in right lane when approaching exit
            if approaching_exit.any():
                in_right_lane = ego_y < self.cfg.lane_width
                preparing_exit = approaching_exit & in_right_lane
                rewards[preparing_exit] = 0.5

        return rewards

    def _check_merge_safety(self) -> torch.Tensor:
        """Check if merge maneuver is safe."""
        safe = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)

        ego_pos = self._ego_state[:, :2]

        for i in range(self.cfg.num_npc_vehicles):
            npc_pos = self._npc_states[:, i, :2]

            # Check if NPC is in merge target area
            dx = npc_pos[:, 0] - ego_pos[:, 0]
            dy = npc_pos[:, 1] - ego_pos[:, 1]

            # NPC in right lane
            in_right_lane = npc_pos[:, 1] < self.cfg.lane_width

            # Too close longitudinally
            too_close = torch.abs(dx) < 20.0

            unsafe = in_right_lane & too_close
            safe = safe & ~unsafe

        return safe

    def compute_highway_risk_metrics(self) -> Dict[str, torch.Tensor]:
        """Compute highway-specific risk metrics."""
        metrics = {
            "ttc": self.compute_ttc(),
            "thw": self.compute_thw(),
            "drac": self._compute_drac(),  # Deceleration Rate to Avoid Crash
            "lane_change_risk": self._compute_lane_change_risk(),
            "merge_gap": self._compute_merge_gap(),
        }
        return metrics

    def _compute_drac(self) -> torch.Tensor:
        """
        Compute Deceleration Rate to Avoid Crash (DRAC).
        DRAC = (v_ego - v_lead)^2 / (2 * gap) when approaching
        """
        drac = torch.zeros(self.num_envs, device=self.device)

        ego_pos = self._ego_state[:, :2]
        ego_vel = self._ego_state[:, 2:4]
        ego_vx = ego_vel[:, 0]

        for i in range(self.cfg.num_npc_vehicles):
            npc_pos = self._npc_states[:, i, :2]
            npc_vel = self._npc_states[:, i, 2:4]
            npc_vx = npc_vel[:, 0]

            dx = npc_pos[:, 0] - ego_pos[:, 0]
            dy = npc_pos[:, 1] - ego_pos[:, 1]

            # Same lane and ahead
            same_lane = torch.abs(dy) < self.cfg.lane_width * 0.7
            ahead = dx > 0

            # Approaching (ego faster than lead)
            approaching = ego_vx > npc_vx

            valid = same_lane & ahead & approaching
            if valid.any():
                speed_diff = ego_vx - npc_vx
                drac_val = (speed_diff ** 2) / (2 * dx + 1e-6)
                drac = torch.where(valid, torch.maximum(drac, drac_val), drac)

        return drac

    def _compute_lane_change_risk(self) -> torch.Tensor:
        """Compute risk score for potential lane changes."""
        risk = torch.zeros(self.num_envs, device=self.device)

        ego_pos = self._ego_state[:, :2]
        ego_vel = self._ego_state[:, 2:4]

        # Check both left and right lane risks
        for direction in [-1, 1]:  # -1 = right, 1 = left
            target_y = ego_pos[:, 1] + direction * self.cfg.lane_width

            for i in range(self.cfg.num_npc_vehicles):
                npc_pos = self._npc_states[:, i, :2]
                npc_vel = self._npc_states[:, i, 2:4]

                # Check if NPC in target lane
                in_target = torch.abs(npc_pos[:, 1] - target_y) < self.cfg.lane_width * 0.5

                # Longitudinal gap
                dx = torch.abs(npc_pos[:, 0] - ego_pos[:, 0])

                # Risk increases as gap decreases
                lane_risk = torch.where(
                    in_target,
                    self.cfg.safe_lane_change_gap / (dx + 1.0),
                    torch.zeros_like(dx)
                )
                risk = torch.maximum(risk, lane_risk)

        return risk

    def _compute_merge_gap(self) -> torch.Tensor:
        """Compute available gap for merging."""
        gap = torch.full((self.num_envs,), float('inf'), device=self.device)

        ego_pos = self._ego_state[:, :2]

        # Only compute for vehicles in merge zone
        in_merge = (ego_pos[:, 0] >= self.cfg.on_ramp_position) & \
                   (ego_pos[:, 0] < self.cfg.on_ramp_position + self.cfg.ramp_length)

        if not in_merge.any():
            return gap

        for i in range(self.cfg.num_npc_vehicles):
            npc_pos = self._npc_states[:, i, :2]

            # NPC in right lane (merge target)
            in_right_lane = npc_pos[:, 1] < self.cfg.lane_width

            # Longitudinal distance
            dx = torch.abs(npc_pos[:, 0] - ego_pos[:, 0])

            # Update minimum gap
            valid = in_merge & in_right_lane
            gap = torch.where(valid, torch.minimum(gap, dx), gap)

        return gap

    def get_scenario_metadata(self) -> Dict:
        """Get metadata about the current scenario for data export."""
        metadata = super().get_scenario_metadata() if hasattr(super(), 'get_scenario_metadata') else {}
        metadata.update({
            "scenario_type": "highway",
            "num_lanes": self.cfg.num_lanes,
            "highway_length": self.cfg.highway_length,
            "speed_limit": self.cfg.speed_limit,
            "has_on_ramp": self.cfg.has_on_ramp,
            "has_off_ramp": self.cfg.has_off_ramp,
            "on_ramp_position": self.cfg.on_ramp_position if self.cfg.has_on_ramp else None,
            "off_ramp_position": self.cfg.off_ramp_position if self.cfg.has_off_ramp else None,
        })
        return metadata
