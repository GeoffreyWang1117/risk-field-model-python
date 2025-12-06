# Copyright (c) 2024, Autodrive Project
# SPDX-License-Identifier: BSD-3-Clause

"""
Intersection driving environment for Isaac Lab.

This environment simulates urban intersection scenarios similar to the inD dataset,
featuring 4-way intersections with traffic from multiple directions.
"""

from __future__ import annotations

import torch
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .base_driving_env import BaseDrivingEnv, BaseDrivingEnvCfg


@dataclass
class IntersectionEnvCfg(BaseDrivingEnvCfg):
    """Configuration for the intersection driving environment."""

    # Environment identification
    env_name: str = "IntersectionEnv"
    scenario_type: str = "intersection"

    # Intersection geometry
    intersection_size: float = 40.0  # meters (width/height of intersection area)
    road_width: float = 7.0  # meters (single direction road width)
    lane_width: float = 3.5  # meters
    num_lanes_per_direction: int = 2

    # Approach lengths
    north_approach_length: float = 100.0
    south_approach_length: float = 100.0
    east_approach_length: float = 100.0
    west_approach_length: float = 100.0

    # Traffic configuration
    num_vehicles_per_approach: int = 3
    traffic_density: float = 0.3  # vehicles per meter

    # Spawn configuration
    ego_spawn_approach: str = "south"  # south, north, east, west
    ego_spawn_lane: int = 0  # 0 = rightmost lane

    # Turn probabilities for NPC vehicles
    turn_left_prob: float = 0.25
    turn_right_prob: float = 0.25
    go_straight_prob: float = 0.50

    # Traffic light configuration (optional)
    use_traffic_lights: bool = False
    green_light_duration: float = 30.0  # seconds
    yellow_light_duration: float = 3.0
    red_light_duration: float = 30.0

    # Risk assessment specific to intersections
    crossing_conflict_weight: float = 2.0  # Higher weight for crossing conflicts


class IntersectionEnv(BaseDrivingEnv):
    """
    Intersection driving environment simulating urban 4-way intersections.

    This environment is designed to match inD dataset scenarios, featuring:
    - 4-way intersection with configurable approach lengths
    - Multiple lanes per direction
    - NPC vehicles with turning behaviors
    - Optional traffic light control
    - Comprehensive risk metrics for intersection scenarios

    The observation space includes:
    - Ego vehicle state (position, velocity, heading)
    - Relative states of nearby vehicles
    - Lane and intersection geometry
    - Traffic light states (if enabled)

    The action space is:
    - Continuous acceleration [-1, 1] mapped to [max_decel, max_accel]
    - Continuous steering [-1, 1] mapped to [max_steer_left, max_steer_right]
    """

    cfg: IntersectionEnvCfg

    def __init__(self, cfg: IntersectionEnvCfg, render_mode: str | None = None, **kwargs):
        """Initialize the intersection environment."""
        super().__init__(cfg, render_mode, **kwargs)

        # Intersection-specific state
        self._approach_zones = {}
        self._conflict_zones = []
        self._traffic_light_state = {}
        self._traffic_light_timer = 0.0
        self._vehicle_intentions = {}  # Track intended maneuvers

    def _setup_scene(self):
        """Set up the intersection scene with roads, vehicles, and optional traffic lights."""
        super()._setup_scene()

        # Define intersection geometry
        self._setup_intersection_geometry()

        # Set up conflict zones for risk assessment
        self._setup_conflict_zones()

        # Initialize traffic lights if enabled
        if self.cfg.use_traffic_lights:
            self._setup_traffic_lights()

    def _setup_intersection_geometry(self):
        """Define the intersection road geometry."""
        center = torch.tensor([0.0, 0.0], device=self.device)
        half_size = self.cfg.intersection_size / 2

        # Define approach zones (where vehicles wait before entering intersection)
        self._approach_zones = {
            "north": {
                "entry": torch.tensor([0.0, half_size + 5.0], device=self.device),
                "exit": torch.tensor([0.0, -(half_size + self.cfg.south_approach_length)], device=self.device),
                "heading": -math.pi / 2,  # Pointing south
                "lanes": self._compute_lane_positions("north"),
            },
            "south": {
                "entry": torch.tensor([0.0, -(half_size + 5.0)], device=self.device),
                "exit": torch.tensor([0.0, half_size + self.cfg.north_approach_length], device=self.device),
                "heading": math.pi / 2,  # Pointing north
                "lanes": self._compute_lane_positions("south"),
            },
            "east": {
                "entry": torch.tensor([half_size + 5.0, 0.0], device=self.device),
                "exit": torch.tensor([-(half_size + self.cfg.west_approach_length), 0.0], device=self.device),
                "heading": math.pi,  # Pointing west
                "lanes": self._compute_lane_positions("east"),
            },
            "west": {
                "entry": torch.tensor([-(half_size + 5.0), 0.0], device=self.device),
                "exit": torch.tensor([half_size + self.cfg.east_approach_length, 0.0], device=self.device),
                "heading": 0.0,  # Pointing east
                "lanes": self._compute_lane_positions("west"),
            },
        }

    def _compute_lane_positions(self, approach: str) -> torch.Tensor:
        """Compute lane center positions for an approach."""
        num_lanes = self.cfg.num_lanes_per_direction
        lane_width = self.cfg.lane_width

        # Lane positions relative to road center
        lane_offsets = torch.arange(num_lanes, device=self.device) * lane_width
        lane_offsets = lane_offsets - (num_lanes - 1) * lane_width / 2

        return lane_offsets

    def _setup_conflict_zones(self):
        """Define conflict zones within the intersection for risk assessment."""
        half_size = self.cfg.intersection_size / 2

        # Main conflict zones (crossing paths)
        self._conflict_zones = [
            # North-South crossing with East-West
            {
                "type": "crossing",
                "center": torch.tensor([0.0, 0.0], device=self.device),
                "radius": half_size * 0.7,
                "approaches": ["north", "south", "east", "west"],
            },
            # Left turn conflict zones
            {
                "type": "left_turn",
                "center": torch.tensor([-half_size/2, half_size/2], device=self.device),
                "radius": 5.0,
                "approaches": ["south", "east"],
            },
            {
                "type": "left_turn",
                "center": torch.tensor([half_size/2, half_size/2], device=self.device),
                "radius": 5.0,
                "approaches": ["west", "north"],
            },
            {
                "type": "left_turn",
                "center": torch.tensor([half_size/2, -half_size/2], device=self.device),
                "radius": 5.0,
                "approaches": ["north", "east"],
            },
            {
                "type": "left_turn",
                "center": torch.tensor([-half_size/2, -half_size/2], device=self.device),
                "radius": 5.0,
                "approaches": ["east", "south"],
            },
        ]

    def _setup_traffic_lights(self):
        """Initialize traffic light states."""
        self._traffic_light_state = {
            "north_south": "green",
            "east_west": "red",
        }
        self._traffic_light_timer = 0.0

    def _pre_physics_step(self, actions: torch.Tensor):
        """Pre-physics processing including traffic light updates."""
        super()._pre_physics_step(actions)

        if self.cfg.use_traffic_lights:
            self._update_traffic_lights()

    def _update_traffic_lights(self):
        """Update traffic light states based on timing."""
        self._traffic_light_timer += self.cfg.dt

        current_ns = self._traffic_light_state["north_south"]

        if current_ns == "green":
            if self._traffic_light_timer >= self.cfg.green_light_duration:
                self._traffic_light_state["north_south"] = "yellow"
                self._traffic_light_timer = 0.0
        elif current_ns == "yellow":
            if self._traffic_light_timer >= self.cfg.yellow_light_duration:
                self._traffic_light_state["north_south"] = "red"
                self._traffic_light_state["east_west"] = "green"
                self._traffic_light_timer = 0.0
        elif current_ns == "red":
            if self._traffic_light_timer >= self.cfg.red_light_duration:
                self._traffic_light_state["north_south"] = "green"
                self._traffic_light_state["east_west"] = "red"
                self._traffic_light_timer = 0.0

    def _get_observations(self) -> Dict[str, torch.Tensor]:
        """Get observations including intersection-specific features."""
        obs = super()._get_observations()

        # Add intersection-specific observations
        if self.cfg.use_traffic_lights:
            # Encode traffic light state
            light_state = torch.zeros(4, device=self.device)  # [ns_green, ns_yellow, ns_red, timer]
            if self._traffic_light_state["north_south"] == "green":
                light_state[0] = 1.0
            elif self._traffic_light_state["north_south"] == "yellow":
                light_state[1] = 1.0
            else:
                light_state[2] = 1.0
            light_state[3] = self._traffic_light_timer / self.cfg.green_light_duration

            # This would be concatenated to the observation in a full implementation

        return obs

    def _get_rewards(self) -> torch.Tensor:
        """Compute rewards with intersection-specific components."""
        base_rewards = super()._get_rewards()

        # Add intersection-specific rewards
        intersection_rewards = torch.zeros(self.num_envs, device=self.device)

        # Reward for safely crossing the intersection
        intersection_rewards += self._compute_crossing_reward()

        # Penalty for conflict zone violations
        intersection_rewards -= self._compute_conflict_penalty()

        # Traffic light compliance reward
        if self.cfg.use_traffic_lights:
            intersection_rewards += self._compute_traffic_light_reward()

        return base_rewards + intersection_rewards

    def _compute_crossing_reward(self) -> torch.Tensor:
        """Reward for successfully crossing the intersection."""
        rewards = torch.zeros(self.num_envs, device=self.device)

        # Check if ego has crossed the intersection
        ego_pos = self._ego_state[:, :2]
        half_size = self.cfg.intersection_size / 2

        # Reward for being past the intersection (based on spawn direction)
        if self.cfg.ego_spawn_approach == "south":
            crossed = ego_pos[:, 1] > half_size
        elif self.cfg.ego_spawn_approach == "north":
            crossed = ego_pos[:, 1] < -half_size
        elif self.cfg.ego_spawn_approach == "west":
            crossed = ego_pos[:, 0] > half_size
        else:  # east
            crossed = ego_pos[:, 0] < -half_size

        rewards[crossed] = 5.0

        return rewards

    def _compute_conflict_penalty(self) -> torch.Tensor:
        """Compute penalty for being too close to other vehicles in conflict zones."""
        penalties = torch.zeros(self.num_envs, device=self.device)

        ego_pos = self._ego_state[:, :2]

        for zone in self._conflict_zones:
            zone_center = zone["center"]
            zone_radius = zone["radius"]

            # Check if ego is in conflict zone
            dist_to_zone = torch.norm(ego_pos - zone_center, dim=-1)
            in_zone = dist_to_zone < zone_radius

            if in_zone.any():
                # Check proximity to other vehicles in the zone
                for i in range(self.cfg.num_npc_vehicles):
                    npc_pos = self._npc_states[:, i, :2]
                    npc_in_zone = torch.norm(npc_pos - zone_center, dim=-1) < zone_radius

                    both_in_zone = in_zone & npc_in_zone
                    if both_in_zone.any():
                        dist_to_npc = torch.norm(ego_pos - npc_pos, dim=-1)
                        # Penalty increases as vehicles get closer
                        close_mask = both_in_zone & (dist_to_npc < 10.0)
                        penalties[close_mask] += (10.0 - dist_to_npc[close_mask]) * self.cfg.crossing_conflict_weight

        return penalties

    def _compute_traffic_light_reward(self) -> torch.Tensor:
        """Reward for traffic light compliance."""
        rewards = torch.zeros(self.num_envs, device=self.device)

        ego_pos = self._ego_state[:, :2]
        ego_vel = self._ego_state[:, 2:4]
        ego_speed = torch.norm(ego_vel, dim=-1)

        half_size = self.cfg.intersection_size / 2

        # Determine which light applies to ego based on approach
        if self.cfg.ego_spawn_approach in ["north", "south"]:
            light_state = self._traffic_light_state["north_south"]
        else:
            light_state = self._traffic_light_state["east_west"]

        # Check if ego is approaching the intersection
        approaching = False
        if self.cfg.ego_spawn_approach == "south":
            approaching = (ego_pos[:, 1] < -half_size) & (ego_pos[:, 1] > -half_size - 20)
        elif self.cfg.ego_spawn_approach == "north":
            approaching = (ego_pos[:, 1] > half_size) & (ego_pos[:, 1] < half_size + 20)
        elif self.cfg.ego_spawn_approach == "west":
            approaching = (ego_pos[:, 0] < -half_size) & (ego_pos[:, 0] > -half_size - 20)
        else:
            approaching = (ego_pos[:, 0] > half_size) & (ego_pos[:, 0] < half_size + 20)

        # Reward for stopping at red light
        if light_state == "red":
            stopped_at_red = approaching & (ego_speed < 0.5)
            rewards[stopped_at_red] = 2.0
            # Penalty for running red light
            running_red = approaching & (ego_speed > 2.0)
            rewards[running_red] = -10.0
        elif light_state == "yellow":
            # Reward for slowing down
            slowing = approaching & (ego_speed < 5.0)
            rewards[slowing] = 1.0

        return rewards

    def compute_intersection_risk_metrics(self) -> Dict[str, torch.Tensor]:
        """Compute intersection-specific risk metrics."""
        metrics = {
            "ttc": self.compute_ttc(),
            "thw": self.compute_thw(),
            "pet": self._compute_pet(),  # Post-Encroachment Time
            "gap_acceptance": self._compute_gap_acceptance(),
        }
        return metrics

    def _compute_pet(self) -> torch.Tensor:
        """
        Compute Post-Encroachment Time (PET) for intersection conflicts.
        PET measures the time between when one vehicle leaves a conflict point
        and another vehicle arrives at the same point.
        """
        pet = torch.full((self.num_envs,), float('inf'), device=self.device)

        # Simplified PET computation based on conflict zone occupancy
        # Full implementation would track actual crossing times

        return pet

    def _compute_gap_acceptance(self) -> torch.Tensor:
        """
        Compute gap acceptance metrics for turning maneuvers.
        This measures whether the ego vehicle is accepting safe gaps in traffic.
        """
        gap = torch.full((self.num_envs,), float('inf'), device=self.device)

        ego_pos = self._ego_state[:, :2]
        ego_vel = self._ego_state[:, 2:4]

        # Find the closest approaching vehicle from conflicting directions
        for i in range(self.cfg.num_npc_vehicles):
            npc_pos = self._npc_states[:, i, :2]
            npc_vel = self._npc_states[:, i, 2:4]

            # Compute time for NPC to reach ego's projected path
            rel_pos = npc_pos - ego_pos
            rel_vel = npc_vel - ego_vel

            # Simple gap computation (time to collision if paths cross)
            speed = torch.norm(npc_vel, dim=-1)
            distance = torch.norm(rel_pos, dim=-1)

            time_gap = distance / (speed + 1e-6)
            gap = torch.minimum(gap, time_gap)

        return gap

    def get_scenario_metadata(self) -> Dict:
        """Get metadata about the current scenario for data export."""
        metadata = super().get_scenario_metadata() if hasattr(super(), 'get_scenario_metadata') else {}
        metadata.update({
            "scenario_type": "intersection",
            "intersection_size": self.cfg.intersection_size,
            "num_lanes": self.cfg.num_lanes_per_direction,
            "traffic_lights_enabled": self.cfg.use_traffic_lights,
            "ego_approach": self.cfg.ego_spawn_approach,
        })
        return metadata
