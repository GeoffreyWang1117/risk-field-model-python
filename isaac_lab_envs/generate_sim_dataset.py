#!/usr/bin/env python3
"""
Generate large-scale simulation dataset for autodrive experiments.

This script generates synthetic trajectory data for:
- Intersection scenarios (matching inD format)
- Roundabout scenarios (matching rounD format)
- Highway merge scenarios (matching exiD format)

The generated data can be used for:
- Training and testing risk field models
- Long-tail scenario mining experiments
- LLM decision enhancement evaluation
"""

import sys
import os
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional
import random
import json

# Add the autodrive module path
AUTODRIVE_PATH = Path("/home/coder-gw/Projects/ISSAC/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/direct/autodrive")
sys.path.insert(0, str(AUTODRIVE_PATH))

from data_exporter import DataExporter

# Output directory
OUTPUT_DIR = Path("/home/coder-gw/Projects/autodrive/sim_datasets")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class SimConfig:
    """Configuration for simulation generation."""
    num_recordings: int = 10
    frames_per_recording: int = 500
    frame_rate: float = 25.0

    # Vehicle behavior variation
    speed_variation: float = 0.2  # 20% speed variation
    path_noise: float = 0.1  # meters

    # Risk scenarios
    include_near_misses: bool = True
    near_miss_ratio: float = 0.1  # 10% of recordings

    # Scenario complexity
    min_vehicles: int = 3
    max_vehicles: int = 8


def generate_vehicle_behavior(
    base_trajectory: np.ndarray,
    variation: float = 0.2,
) -> np.ndarray:
    """Add realistic variations to a base trajectory."""
    trajectory = base_trajectory.copy()

    # Speed variation
    speed_factor = 1.0 + np.random.uniform(-variation, variation)
    trajectory[:, 2:4] *= speed_factor  # velocities

    # Path noise (smooth random walk)
    n_frames = len(trajectory)
    noise = np.cumsum(np.random.randn(n_frames) * 0.02, axis=0)
    noise = noise - np.linspace(noise[0], noise[-1], n_frames)  # Detrend
    trajectory[:, 1] += noise * 0.5  # Apply to y position

    return trajectory


def generate_intersection_recording(
    exporter: DataExporter,
    num_vehicles: int,
    include_conflict: bool = False,
) -> int:
    """Generate a single intersection scenario recording."""
    frames = []
    dt = 1.0 / 25.0

    # Duration varies by scenario
    if include_conflict:
        duration = 15.0  # Longer for conflict scenarios
    else:
        duration = 10.0 + np.random.uniform(-2, 2)

    num_frames = int(duration / dt)

    # Ego vehicle: approaching from south, going north
    ego_start_y = -60.0 - np.random.uniform(0, 20)
    ego_speed = 10.0 + np.random.uniform(-2, 2)

    # Create NPC vehicles
    npcs = []

    # NPC from east (potential conflict)
    if num_vehicles >= 2:
        npc1_start_x = 60.0 + np.random.uniform(0, 20)
        npc1_speed = 11.0 + np.random.uniform(-2, 2)
        if include_conflict:
            npc1_speed *= 1.3  # Faster for conflict
        npcs.append({
            'start': [npc1_start_x, 0.0],
            'velocity': [-npc1_speed, 0.0],
            'heading': np.pi,
        })

    # NPC from north (same direction, different lane)
    if num_vehicles >= 3:
        npc2_start_y = 60.0 + np.random.uniform(0, 20)
        npc2_speed = 9.0 + np.random.uniform(-2, 2)
        npcs.append({
            'start': [3.5, npc2_start_y],
            'velocity': [0.0, -npc2_speed],
            'heading': -np.pi/2,
        })

    # Additional NPCs
    for i in range(num_vehicles - 3):
        direction = np.random.choice(['north', 'south', 'east', 'west'])
        lane_offset = np.random.choice([-3.5, 0, 3.5])
        start_dist = 50.0 + np.random.uniform(0, 30)
        speed = 9.0 + np.random.uniform(-2, 3)

        if direction == 'north':
            npcs.append({
                'start': [lane_offset, start_dist],
                'velocity': [0.0, -speed],
                'heading': -np.pi/2,
            })
        elif direction == 'south':
            npcs.append({
                'start': [lane_offset, -start_dist],
                'velocity': [0.0, speed],
                'heading': np.pi/2,
            })
        elif direction == 'east':
            npcs.append({
                'start': [start_dist, lane_offset],
                'velocity': [-speed, 0.0],
                'heading': np.pi,
            })
        else:
            npcs.append({
                'start': [-start_dist, lane_offset],
                'velocity': [speed, 0.0],
                'heading': 0.0,
            })

    exporter.start_recording()

    for frame in range(num_frames):
        t = frame * dt

        # Ego state
        ego_y = ego_start_y + ego_speed * t

        # Slow down when approaching intersection
        approach_factor = 1.0
        if ego_y > -30 and ego_y < -10:
            approach_factor = 0.6 + 0.4 * (ego_y + 30) / 20

        ego_vy = ego_speed * approach_factor
        ego_state = torch.tensor([0.0, ego_y, 0.0, ego_vy, np.pi/2, 0.0])

        # NPC states
        npc_states = []
        for npc in npcs:
            npc_x = npc['start'][0] + npc['velocity'][0] * t
            npc_y = npc['start'][1] + npc['velocity'][1] * t
            npc_states.append(torch.tensor([
                npc_x, npc_y,
                npc['velocity'][0], npc['velocity'][1],
                npc['heading'], 0.0
            ]))

        if npc_states:
            npc_tensor = torch.stack(npc_states)
        else:
            npc_tensor = torch.zeros(1, 6)

        exporter.record_frame(
            ego_state=ego_state,
            npc_states=npc_tensor,
            ego_id=0,
        )

    return num_frames


def generate_roundabout_recording(
    exporter: DataExporter,
    num_vehicles: int,
    include_yield_conflict: bool = False,
) -> int:
    """Generate a single roundabout scenario recording."""
    dt = 1.0 / 25.0
    radius = 20.0

    if include_yield_conflict:
        duration = 18.0
    else:
        duration = 12.0 + np.random.uniform(-2, 3)

    num_frames = int(duration / dt)

    # Ego: approach, enter, circulate, exit
    ego_entry_arm = np.random.randint(0, 4)
    ego_exit_arm = (ego_entry_arm + np.random.randint(1, 4)) % 4

    arm_angles = [0, np.pi/2, np.pi, 3*np.pi/2]
    entry_angle = arm_angles[ego_entry_arm]
    exit_angle = arm_angles[ego_exit_arm]

    # NPCs circulating or approaching
    npcs = []
    for i in range(num_vehicles - 1):
        npc_type = np.random.choice(['circulating', 'approaching'])
        if npc_type == 'circulating':
            start_angle = np.random.uniform(0, 2*np.pi)
            angular_speed = np.random.uniform(0.3, 0.5)
            npcs.append({
                'type': 'circulating',
                'start_angle': start_angle,
                'angular_speed': angular_speed,
                'radius': radius + np.random.choice([-2, 2]),
            })
        else:
            arm = np.random.randint(0, 4)
            if arm != ego_entry_arm:
                npcs.append({
                    'type': 'approaching',
                    'arm': arm,
                    'start_dist': 40.0 + np.random.uniform(0, 20),
                    'speed': 8.0 + np.random.uniform(-1, 2),
                })

    exporter.start_recording()

    for frame in range(num_frames):
        t = frame * dt

        # Ego trajectory (simplified)
        if t < 2.0:  # Approaching
            dist = 40.0 - 10.0 * t
            ego_x = (radius + dist) * np.cos(entry_angle)
            ego_y = (radius + dist) * np.sin(entry_angle)
            heading = entry_angle + np.pi
        elif t < 2.0 + abs(exit_angle - entry_angle) / 0.4:  # Circulating
            circ_time = t - 2.0
            angle = entry_angle + circ_time * 0.4
            if exit_angle < entry_angle:
                angle = entry_angle - circ_time * 0.4
            ego_x = radius * np.cos(angle)
            ego_y = radius * np.sin(angle)
            heading = angle + np.pi/2
        else:  # Exiting
            exit_time = t - (2.0 + abs(exit_angle - entry_angle) / 0.4)
            dist = 10.0 * exit_time
            ego_x = (radius + dist) * np.cos(exit_angle)
            ego_y = (radius + dist) * np.sin(exit_angle)
            heading = exit_angle

        # Compute velocities (approximate)
        ego_vx = -radius * 0.4 * np.sin(heading)
        ego_vy = radius * 0.4 * np.cos(heading)

        ego_state = torch.tensor([ego_x, ego_y, ego_vx, ego_vy, heading, 0.0])

        # NPC states
        npc_states = []
        for npc in npcs:
            if npc['type'] == 'circulating':
                angle = npc['start_angle'] - npc['angular_speed'] * t
                npc_x = npc['radius'] * np.cos(angle)
                npc_y = npc['radius'] * np.sin(angle)
                npc_vx = npc['radius'] * npc['angular_speed'] * np.sin(angle)
                npc_vy = -npc['radius'] * npc['angular_speed'] * np.cos(angle)
                npc_heading = angle + np.pi/2
            else:
                arm_angle = arm_angles[npc['arm']]
                dist = npc['start_dist'] - npc['speed'] * t
                if dist < radius:
                    dist = radius
                npc_x = dist * np.cos(arm_angle)
                npc_y = dist * np.sin(arm_angle)
                npc_vx = -npc['speed'] * np.cos(arm_angle)
                npc_vy = -npc['speed'] * np.sin(arm_angle)
                npc_heading = arm_angle + np.pi

            npc_states.append(torch.tensor([npc_x, npc_y, npc_vx, npc_vy, npc_heading, 0.0]))

        if npc_states:
            npc_tensor = torch.stack(npc_states)
        else:
            npc_tensor = torch.zeros(1, 6)

        exporter.record_frame(
            ego_state=ego_state,
            npc_states=npc_tensor,
            ego_id=0,
        )

    return num_frames


def generate_highway_recording(
    exporter: DataExporter,
    num_vehicles: int,
    include_cut_in: bool = False,
) -> int:
    """Generate a single highway merge scenario recording."""
    dt = 1.0 / 25.0

    if include_cut_in:
        duration = 20.0
    else:
        duration = 16.0 + np.random.uniform(-2, 4)

    num_frames = int(duration / dt)

    # Lane positions
    lane_y = {0: -3.7, 1: 0.0, 2: 3.7}  # Right, middle, left

    # Ego: on-ramp merge or lane change
    ego_scenario = np.random.choice(['merge', 'lane_change', 'follow'])
    ego_initial_speed = 20.0 + np.random.uniform(-3, 5)

    # NPCs on highway
    npcs = []
    for i in range(num_vehicles - 1):
        lane = np.random.randint(0, 3)
        start_x = np.random.uniform(-50, 100)
        speed = 25.0 + np.random.uniform(-5, 8)
        npcs.append({
            'lane': lane,
            'start_x': start_x,
            'speed': speed,
            'lane_change_time': None,
            'lane_change_target': None,
        })

        # Add lane change behavior to some NPCs
        if np.random.random() < 0.3 and lane < 2:
            npcs[-1]['lane_change_time'] = np.random.uniform(5, duration - 5)
            npcs[-1]['lane_change_target'] = lane + 1

    exporter.start_recording()

    for frame in range(num_frames):
        t = frame * dt

        # Ego trajectory
        if ego_scenario == 'merge':
            if t < 4.0:  # On ramp
                ego_x = t * ego_initial_speed
                ego_y = -15.0 + t * 3.0  # Moving toward highway
                ego_vy = 3.0
            elif t < 6.0:  # Merging
                ego_x = 4.0 * ego_initial_speed + (t - 4.0) * (ego_initial_speed + 5)
                merge_progress = (t - 4.0) / 2.0
                ego_y = -3.0 + merge_progress * 3.0
                ego_vy = 1.5
            else:  # On highway
                ego_x = 4.0 * ego_initial_speed + 2.0 * (ego_initial_speed + 5) + (t - 6.0) * 28.0
                ego_y = 0.0
                ego_vy = 0.0
            ego_vx = ego_initial_speed + t * 0.5
        elif ego_scenario == 'lane_change':
            ego_x = t * 28.0
            lane_change_start = 5.0
            lane_change_duration = 3.0
            if t < lane_change_start:
                ego_y = 0.0
                ego_vy = 0.0
            elif t < lane_change_start + lane_change_duration:
                progress = (t - lane_change_start) / lane_change_duration
                ego_y = 3.7 * progress
                ego_vy = 3.7 / lane_change_duration
            else:
                ego_y = 3.7
                ego_vy = 0.0
            ego_vx = 28.0
        else:  # Follow
            ego_x = t * 26.0
            ego_y = 0.0
            ego_vx = 26.0
            ego_vy = 0.0

        ego_state = torch.tensor([ego_x, ego_y, ego_vx, ego_vy, 0.0, 0.0])

        # NPC states
        npc_states = []
        for npc in npcs:
            npc_x = npc['start_x'] + npc['speed'] * t

            # Handle lane changes
            if npc['lane_change_time'] is not None:
                lc_time = npc['lane_change_time']
                lc_duration = 2.5
                if t < lc_time:
                    npc_y = lane_y[npc['lane']]
                    npc_vy = 0.0
                elif t < lc_time + lc_duration:
                    progress = (t - lc_time) / lc_duration
                    start_y = lane_y[npc['lane']]
                    end_y = lane_y[npc['lane_change_target']]
                    npc_y = start_y + (end_y - start_y) * progress
                    npc_vy = (end_y - start_y) / lc_duration
                else:
                    npc_y = lane_y[npc['lane_change_target']]
                    npc_vy = 0.0
            else:
                npc_y = lane_y[npc['lane']]
                npc_vy = 0.0

            npc_states.append(torch.tensor([npc_x, npc_y, npc['speed'], npc_vy, 0.0, 0.0]))

        if npc_states:
            npc_tensor = torch.stack(npc_states)
        else:
            npc_tensor = torch.zeros(1, 6)

        exporter.record_frame(
            ego_state=ego_state,
            npc_states=npc_tensor,
            ego_id=0,
        )

    return num_frames


def generate_dataset(config: SimConfig):
    """Generate complete dataset for all scenario types."""
    print("="*60)
    print("Generating Simulation Dataset")
    print("="*60)
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Recordings per scenario: {config.num_recordings}")
    print(f"Frame rate: {config.frame_rate} Hz")
    print()

    scenarios = [
        ('intersection', 'simInD', generate_intersection_recording),
        ('roundabout', 'simRounD', generate_roundabout_recording),
        ('highway', 'simExiD', generate_highway_recording),
    ]

    stats = {}

    for scenario_type, dataset_name, generator in scenarios:
        print(f"\n--- Generating {dataset_name} ({scenario_type}) ---")

        scenario_dir = OUTPUT_DIR / dataset_name
        scenario_dir.mkdir(parents=True, exist_ok=True)

        total_frames = 0
        total_vehicles = 0

        for rec_idx in range(config.num_recordings):
            recording_id = f"{rec_idx:02d}"

            exporter = DataExporter(
                output_dir=str(scenario_dir),
                recording_id=recording_id,
                scenario_type=scenario_type,
                frame_rate=config.frame_rate,
            )

            num_vehicles = np.random.randint(config.min_vehicles, config.max_vehicles + 1)
            include_risk = np.random.random() < config.near_miss_ratio

            if scenario_type == 'intersection':
                num_frames = generator(exporter, num_vehicles, include_conflict=include_risk)
            elif scenario_type == 'roundabout':
                num_frames = generator(exporter, num_vehicles, include_yield_conflict=include_risk)
            else:
                num_frames = generator(exporter, num_vehicles, include_cut_in=include_risk)

            results = exporter.end_recording()

            total_frames += num_frames
            total_vehicles += num_vehicles

            if (rec_idx + 1) % 5 == 0:
                print(f"  Generated {rec_idx + 1}/{config.num_recordings} recordings")

        stats[dataset_name] = {
            'recordings': config.num_recordings,
            'total_frames': total_frames,
            'avg_vehicles': total_vehicles / config.num_recordings,
            'duration_hours': total_frames / config.frame_rate / 3600,
        }

        print(f"  Complete: {total_frames} frames, ~{total_frames/config.frame_rate/60:.1f} min of data")

    # Save statistics
    stats_file = OUTPUT_DIR / 'dataset_stats.json'
    with open(stats_file, 'w') as f:
        json.dump(stats, f, indent=2)

    print("\n" + "="*60)
    print("Dataset Generation Complete")
    print("="*60)

    # List generated files
    for scenario_type, dataset_name, _ in scenarios:
        dataset_dir = OUTPUT_DIR / dataset_name
        files = list(dataset_dir.glob('*.csv'))
        total_size = sum(f.stat().st_size for f in files)
        print(f"\n{dataset_name}:")
        print(f"  Files: {len(files)}")
        print(f"  Total size: {total_size / 1024 / 1024:.2f} MB")
        print(f"  Recordings: {stats[dataset_name]['recordings']}")
        print(f"  Duration: {stats[dataset_name]['duration_hours']*60:.1f} min")

    return stats


if __name__ == "__main__":
    # Configuration for dataset generation
    config = SimConfig(
        num_recordings=20,  # 20 recordings per scenario type
        frames_per_recording=500,
        frame_rate=25.0,
        include_near_misses=True,
        near_miss_ratio=0.15,  # 15% contain risky scenarios
        min_vehicles=3,
        max_vehicles=8,
    )

    stats = generate_dataset(config)

    print("\n\nDataset ready for use with autodrive framework!")
    print(f"Data location: {OUTPUT_DIR}")
