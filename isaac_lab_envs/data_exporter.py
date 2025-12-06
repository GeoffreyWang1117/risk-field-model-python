# Copyright (c) 2024, Autodrive Project
# SPDX-License-Identifier: BSD-3-Clause

"""
Data export interface for Isaac Lab driving environments.

This module provides utilities to export simulation trajectory data in formats
compatible with the inD, rounD, and exiD datasets for use with the autodrive
framework's analysis and visualization tools.
"""

from __future__ import annotations

import torch
import pandas as pd
import numpy as np
import json
import os
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime
from pathlib import Path


@dataclass
class TrackRecord:
    """Single track (vehicle trajectory) record compatible with drone datasets."""
    track_id: int
    frame: int
    timestamp_ms: int
    x_center: float
    y_center: float
    heading: float
    width: float
    length: float
    x_velocity: float
    y_velocity: float
    x_acceleration: float
    y_acceleration: float
    lon_velocity: float
    lat_velocity: float
    lon_acceleration: float
    lat_acceleration: float
    class_type: str = "car"  # car, truck, pedestrian, bicycle


@dataclass
class TrackMeta:
    """Metadata for a single track."""
    track_id: int
    initial_frame: int
    final_frame: int
    num_frames: int
    class_type: str
    driving_direction: int  # 1 or 2 depending on road direction
    traveled_distance: float
    avg_x_velocity: float
    avg_y_velocity: float
    min_ttc: float
    min_thw: float


@dataclass
class RecordingMeta:
    """Metadata for an entire recording session."""
    recording_id: str
    location_id: int
    scenario_type: str  # intersection, roundabout, highway
    frame_rate: float
    duration_seconds: float
    num_tracks: int
    num_frames: int
    num_vehicles: int
    num_pedestrians: int = 0
    num_bicycles: int = 0

    # Coordinate system info
    utm_zone: str = "32N"
    x_utm_origin: float = 0.0
    y_utm_origin: float = 0.0

    # Scene info
    orthopx_to_meter: float = 0.025  # pixels to meters conversion

    # Additional metadata
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    simulator: str = "IsaacLab"
    simulator_version: str = "2.3.0"


class DataExporter:
    """
    Export simulation data to inD/rounD/exiD compatible formats.

    This exporter creates CSV files and metadata JSON that can be directly
    used with the autodrive framework's data loaders and visualization tools.
    """

    def __init__(
        self,
        output_dir: str,
        recording_id: Optional[str] = None,
        scenario_type: str = "intersection",
        frame_rate: float = 25.0,
    ):
        """
        Initialize the data exporter.

        Args:
            output_dir: Directory to save exported data
            recording_id: Unique identifier for this recording
            scenario_type: Type of scenario (intersection, roundabout, highway)
            frame_rate: Simulation frame rate in Hz
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.recording_id = recording_id or f"sim_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.scenario_type = scenario_type
        self.frame_rate = frame_rate
        self.dt = 1.0 / frame_rate

        # Data storage
        self._tracks: Dict[int, List[TrackRecord]] = {}
        self._current_frame = 0
        self._start_time = None

        # Vehicle dimensions (default car)
        self._default_length = 4.5
        self._default_width = 1.8

        # Previous states for acceleration computation
        self._prev_velocities: Dict[int, Tuple[float, float]] = {}

    def start_recording(self):
        """Start a new recording session."""
        self._tracks = {}
        self._current_frame = 0
        self._start_time = datetime.now()
        self._prev_velocities = {}

    def record_frame(
        self,
        ego_state: torch.Tensor,
        npc_states: torch.Tensor,
        ego_id: int = 0,
        timestamp_offset: float = 0.0,
    ):
        """
        Record a single simulation frame.

        Args:
            ego_state: Ego vehicle state tensor [x, y, vx, vy, heading, ...]
            npc_states: NPC states tensor [num_npc, state_dim]
            ego_id: Track ID for ego vehicle
            timestamp_offset: Additional time offset in seconds
        """
        timestamp_ms = int((self._current_frame * self.dt + timestamp_offset) * 1000)

        # Record ego vehicle
        self._record_vehicle(
            track_id=ego_id,
            state=ego_state,
            frame=self._current_frame,
            timestamp_ms=timestamp_ms,
            class_type="car",
        )

        # Record NPC vehicles
        num_npcs = npc_states.shape[0] if len(npc_states.shape) > 1 else 0
        for i in range(num_npcs):
            npc_state = npc_states[i] if len(npc_states.shape) > 1 else npc_states
            self._record_vehicle(
                track_id=ego_id + 1 + i,
                state=npc_state,
                frame=self._current_frame,
                timestamp_ms=timestamp_ms,
                class_type="car",
            )

        self._current_frame += 1

    def _record_vehicle(
        self,
        track_id: int,
        state: torch.Tensor,
        frame: int,
        timestamp_ms: int,
        class_type: str = "car",
    ):
        """Record a single vehicle's state."""
        # Convert to numpy for processing
        if isinstance(state, torch.Tensor):
            state = state.cpu().numpy()

        # Extract state components
        x = float(state[0])
        y = float(state[1])
        vx = float(state[2])
        vy = float(state[3])
        heading = float(state[4]) if len(state) > 4 else np.arctan2(vy, vx)

        # Compute velocities in vehicle frame
        cos_h = np.cos(heading)
        sin_h = np.sin(heading)
        lon_velocity = vx * cos_h + vy * sin_h
        lat_velocity = -vx * sin_h + vy * cos_h

        # Compute accelerations
        ax, ay = 0.0, 0.0
        lon_acc, lat_acc = 0.0, 0.0

        if track_id in self._prev_velocities:
            prev_vx, prev_vy = self._prev_velocities[track_id]
            ax = (vx - prev_vx) / self.dt
            ay = (vy - prev_vy) / self.dt
            lon_acc = ax * cos_h + ay * sin_h
            lat_acc = -ax * sin_h + ay * cos_h

        self._prev_velocities[track_id] = (vx, vy)

        # Get vehicle dimensions
        length = self._default_length
        width = self._default_width

        # Create record
        record = TrackRecord(
            track_id=track_id,
            frame=frame,
            timestamp_ms=timestamp_ms,
            x_center=x,
            y_center=y,
            heading=heading,
            width=width,
            length=length,
            x_velocity=vx,
            y_velocity=vy,
            x_acceleration=ax,
            y_acceleration=ay,
            lon_velocity=lon_velocity,
            lat_velocity=lat_velocity,
            lon_acceleration=lon_acc,
            lat_acceleration=lat_acc,
            class_type=class_type,
        )

        # Store record
        if track_id not in self._tracks:
            self._tracks[track_id] = []
        self._tracks[track_id].append(record)

    def end_recording(self) -> Dict[str, str]:
        """
        End recording and export all data to files.

        Returns:
            Dictionary with paths to exported files
        """
        # Generate file paths
        base_name = f"{self.recording_id:02d}" if isinstance(self.recording_id, int) else self.recording_id
        tracks_path = self.output_dir / f"{base_name}_tracks.csv"
        tracks_meta_path = self.output_dir / f"{base_name}_tracksMeta.csv"
        recording_meta_path = self.output_dir / f"{base_name}_recordingMeta.csv"

        # Export tracks
        self._export_tracks(tracks_path)

        # Export track metadata
        track_metas = self._compute_track_metadata()
        self._export_track_metadata(track_metas, tracks_meta_path)

        # Export recording metadata
        recording_meta = self._compute_recording_metadata()
        self._export_recording_metadata(recording_meta, recording_meta_path)

        return {
            "tracks": str(tracks_path),
            "tracks_meta": str(tracks_meta_path),
            "recording_meta": str(recording_meta_path),
        }

    def _export_tracks(self, path: Path):
        """Export all tracks to CSV file."""
        records = []
        for track_id in sorted(self._tracks.keys()):
            for record in self._tracks[track_id]:
                records.append(asdict(record))

        df = pd.DataFrame(records)

        # Rename columns to match dataset format
        column_mapping = {
            "track_id": "trackId",
            "timestamp_ms": "timestamp",
            "x_center": "xCenter",
            "y_center": "yCenter",
            "x_velocity": "xVelocity",
            "y_velocity": "yVelocity",
            "x_acceleration": "xAcceleration",
            "y_acceleration": "yAcceleration",
            "lon_velocity": "lonVelocity",
            "lat_velocity": "latVelocity",
            "lon_acceleration": "lonAcceleration",
            "lat_acceleration": "latAcceleration",
            "class_type": "class",
        }
        df = df.rename(columns=column_mapping)

        df.to_csv(path, index=False)

    def _compute_track_metadata(self) -> List[TrackMeta]:
        """Compute metadata for each track."""
        metas = []

        for track_id, records in self._tracks.items():
            if not records:
                continue

            frames = [r.frame for r in records]
            x_vels = [r.x_velocity for r in records]
            y_vels = [r.y_velocity for r in records]

            # Compute traveled distance
            xs = [r.x_center for r in records]
            ys = [r.y_center for r in records]

            traveled_distance = 0.0
            for i in range(1, len(xs)):
                traveled_distance += np.sqrt((xs[i] - xs[i-1])**2 + (ys[i] - ys[i-1])**2)

            # Determine driving direction based on net x movement
            driving_direction = 1 if xs[-1] > xs[0] else 2

            meta = TrackMeta(
                track_id=track_id,
                initial_frame=min(frames),
                final_frame=max(frames),
                num_frames=len(frames),
                class_type=records[0].class_type,
                driving_direction=driving_direction,
                traveled_distance=traveled_distance,
                avg_x_velocity=np.mean(x_vels),
                avg_y_velocity=np.mean(y_vels),
                min_ttc=float('inf'),  # Would need to compute from interaction data
                min_thw=float('inf'),
            )
            metas.append(meta)

        return metas

    def _export_track_metadata(self, metas: List[TrackMeta], path: Path):
        """Export track metadata to CSV file."""
        records = [asdict(m) for m in metas]
        df = pd.DataFrame(records)

        column_mapping = {
            "track_id": "trackId",
            "initial_frame": "initialFrame",
            "final_frame": "finalFrame",
            "num_frames": "numFrames",
            "class_type": "class",
            "driving_direction": "drivingDirection",
            "traveled_distance": "traveledDistance",
            "avg_x_velocity": "avgXVelocity",
            "avg_y_velocity": "avgYVelocity",
            "min_ttc": "minTTC",
            "min_thw": "minTHW",
        }
        df = df.rename(columns=column_mapping)

        df.to_csv(path, index=False)

    def _compute_recording_metadata(self) -> RecordingMeta:
        """Compute metadata for the entire recording."""
        all_frames = []
        num_vehicles = 0

        for track_id, records in self._tracks.items():
            if records:
                all_frames.extend([r.frame for r in records])
                if records[0].class_type == "car":
                    num_vehicles += 1

        num_frames = max(all_frames) - min(all_frames) + 1 if all_frames else 0
        duration = num_frames / self.frame_rate if self.frame_rate > 0 else 0

        return RecordingMeta(
            recording_id=str(self.recording_id),
            location_id=1,
            scenario_type=self.scenario_type,
            frame_rate=self.frame_rate,
            duration_seconds=duration,
            num_tracks=len(self._tracks),
            num_frames=num_frames,
            num_vehicles=num_vehicles,
        )

    def _export_recording_metadata(self, meta: RecordingMeta, path: Path):
        """Export recording metadata to CSV file."""
        df = pd.DataFrame([asdict(meta)])

        column_mapping = {
            "recording_id": "recordingId",
            "location_id": "locationId",
            "scenario_type": "scenarioType",
            "frame_rate": "frameRate",
            "duration_seconds": "duration",
            "num_tracks": "numTracks",
            "num_frames": "numFrames",
            "num_vehicles": "numVehicles",
            "num_pedestrians": "numPedestrians",
            "num_bicycles": "numBicycles",
            "utm_zone": "utmZone",
            "x_utm_origin": "xUtmOrigin",
            "y_utm_origin": "yUtmOrigin",
            "orthopx_to_meter": "orthoPxToMeter",
            "created_at": "createdAt",
        }
        df = df.rename(columns=column_mapping)

        df.to_csv(path, index=False)


class BatchDataExporter:
    """
    Export data from multiple parallel environments in Isaac Lab.

    This class handles the vectorized nature of Isaac Lab environments,
    where multiple environments run in parallel on the GPU.
    """

    def __init__(
        self,
        num_envs: int,
        output_dir: str,
        scenario_type: str = "intersection",
        frame_rate: float = 25.0,
    ):
        """
        Initialize batch exporter for multiple environments.

        Args:
            num_envs: Number of parallel environments
            output_dir: Base directory for output
            scenario_type: Type of scenario
            frame_rate: Simulation frame rate
        """
        self.num_envs = num_envs
        self.output_dir = Path(output_dir)
        self.scenario_type = scenario_type
        self.frame_rate = frame_rate

        # Create exporters for each environment
        self._exporters = []
        for i in range(num_envs):
            env_dir = self.output_dir / f"env_{i:04d}"
            exporter = DataExporter(
                output_dir=str(env_dir),
                recording_id=f"env{i:04d}",
                scenario_type=scenario_type,
                frame_rate=frame_rate,
            )
            self._exporters.append(exporter)

    def start_recording(self, env_indices: Optional[List[int]] = None):
        """Start recording for specified environments (or all if None)."""
        indices = env_indices if env_indices is not None else range(self.num_envs)
        for i in indices:
            self._exporters[i].start_recording()

    def record_frame(
        self,
        ego_states: torch.Tensor,
        npc_states: torch.Tensor,
        env_indices: Optional[List[int]] = None,
    ):
        """
        Record frames from multiple environments.

        Args:
            ego_states: Ego states [num_envs, state_dim]
            npc_states: NPC states [num_envs, num_npc, state_dim]
            env_indices: Which environments to record (all if None)
        """
        indices = env_indices if env_indices is not None else range(self.num_envs)

        for i in indices:
            self._exporters[i].record_frame(
                ego_state=ego_states[i],
                npc_states=npc_states[i],
                ego_id=0,
            )

    def end_recording(self, env_indices: Optional[List[int]] = None) -> Dict[int, Dict[str, str]]:
        """
        End recording for specified environments.

        Returns:
            Dictionary mapping env index to exported file paths
        """
        indices = env_indices if env_indices is not None else range(self.num_envs)
        results = {}

        for i in indices:
            results[i] = self._exporters[i].end_recording()

        return results


def export_episode_data(
    env,
    output_dir: str,
    num_steps: int = 500,
    recording_id: Optional[str] = None,
) -> Dict[str, str]:
    """
    Convenience function to export data from a running environment.

    Args:
        env: Isaac Lab driving environment instance
        output_dir: Directory to save exported data
        num_steps: Number of simulation steps to record
        recording_id: Optional recording identifier

    Returns:
        Dictionary with paths to exported files
    """
    exporter = DataExporter(
        output_dir=output_dir,
        recording_id=recording_id,
        scenario_type=env.cfg.scenario_type if hasattr(env.cfg, 'scenario_type') else "unknown",
        frame_rate=1.0 / env.cfg.dt,
    )

    exporter.start_recording()

    # Reset environment
    obs, _ = env.reset()

    for step in range(num_steps):
        # Get zero actions (or could use trained policy)
        actions = torch.zeros(env.num_envs, env.action_space.shape[-1], device=env.device)

        # Step environment
        obs, rewards, terminated, truncated, info = env.step(actions)

        # Record frame (for first environment only in this example)
        exporter.record_frame(
            ego_state=env._ego_state[0],
            npc_states=env._npc_states[0],
            ego_id=0,
        )

        # Check for termination
        if terminated[0] or truncated[0]:
            break

    return exporter.end_recording()
