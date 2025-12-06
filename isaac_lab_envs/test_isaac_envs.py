#!/usr/bin/env python3
"""
Test script for Isaac Lab autodrive environments.
Tests the environments in mock mode without requiring Isaac Sim.
"""

import sys
import os
import torch
import numpy as np
from pathlib import Path
from datetime import datetime

# Add the autodrive module directly to path (bypass Isaac Lab package structure)
AUTODRIVE_PATH = Path("/home/coder-gw/Projects/ISSAC/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/direct/autodrive")
sys.path.insert(0, str(AUTODRIVE_PATH.parent.parent.parent))

# Output directory for test data
OUTPUT_DIR = Path("/home/coder-gw/Projects/autodrive/isaac_sim_data")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def test_data_exporter():
    """Test the data exporter functionality."""
    print("\n" + "="*60)
    print("Testing DataExporter")
    print("="*60)

    # Direct import from the module path
    sys.path.insert(0, str(AUTODRIVE_PATH))
    from data_exporter import DataExporter

    # Create exporter
    exporter = DataExporter(
        output_dir=str(OUTPUT_DIR / "test_export"),
        recording_id="test_recording_001",
        scenario_type="intersection",
        frame_rate=25.0,
    )

    # Start recording
    exporter.start_recording()

    # Simulate 100 frames
    num_frames = 100
    num_npcs = 5

    print(f"Recording {num_frames} frames with {num_npcs} NPCs...")

    for frame in range(num_frames):
        # Create mock ego state: [x, y, vx, vy, heading, ...]
        t = frame * 0.04  # 25 Hz

        ego_state = torch.tensor([
            50.0 + 10.0 * t,  # x position (moving forward)
            0.0 + 0.5 * np.sin(t),  # y position (slight weaving)
            10.0,  # vx
            0.5 * np.cos(t),  # vy
            0.0,  # heading
            0.0,  # extra
        ])

        # Create mock NPC states
        npc_states = torch.zeros(num_npcs, 6)
        for i in range(num_npcs):
            npc_states[i] = torch.tensor([
                30.0 + 15.0 * i + 8.0 * t,  # x
                3.5 * (i - 2),  # y (different lanes)
                8.0 + i * 0.5,  # vx
                0.0,  # vy
                0.0,  # heading
                0.0,
            ])

        exporter.record_frame(
            ego_state=ego_state,
            npc_states=npc_states,
            ego_id=0,
        )

    # End recording and export
    results = exporter.end_recording()

    print(f"\nExported files:")
    for key, path in results.items():
        print(f"  {key}: {path}")
        # Check file size
        if os.path.exists(path):
            size = os.path.getsize(path)
            print(f"    Size: {size} bytes")

    # Read and display sample data
    import pandas as pd
    tracks_df = pd.read_csv(results["tracks"])
    print(f"\nTrack data sample (first 5 rows):")
    print(tracks_df.head())
    print(f"\nTotal records: {len(tracks_df)}")
    print(f"Unique tracks: {tracks_df['trackId'].nunique()}")

    return True


def test_mock_training():
    """Test the training script in mock mode."""
    print("\n" + "="*60)
    print("Testing Mock Training Loop")
    print("="*60)

    # Simple mock environment
    class MockDrivingEnv:
        def __init__(self, num_envs=8):
            self.num_envs = num_envs
            self.device = "cpu"
            self.obs_dim = 45
            self.action_dim = 2
            self._ego_state = torch.zeros(num_envs, 6)
            self._npc_states = torch.zeros(num_envs, 8, 6)
            self._step_count = 0

        def reset(self):
            self._step_count = 0
            self._ego_state = torch.randn(self.num_envs, 6) * 10
            self._npc_states = torch.randn(self.num_envs, 8, 6) * 10
            obs = torch.randn(self.num_envs, self.obs_dim)
            return obs, {}

        def step(self, actions):
            self._step_count += 1

            # Update states based on actions
            # actions: [acceleration, steering]
            dt = 0.04

            # Simple kinematics
            self._ego_state[:, 0] += self._ego_state[:, 2] * dt  # x += vx * dt
            self._ego_state[:, 1] += self._ego_state[:, 3] * dt  # y += vy * dt
            self._ego_state[:, 2] += actions[:, 0] * 3.0 * dt  # vx += accel * dt
            self._ego_state[:, 3] += actions[:, 1] * 1.0 * dt  # vy += steer * dt

            # Update NPCs (simple constant velocity)
            self._npc_states[:, :, 0] += self._npc_states[:, :, 2] * dt
            self._npc_states[:, :, 1] += self._npc_states[:, :, 3] * dt

            # Compute observations
            obs = torch.randn(self.num_envs, self.obs_dim)

            # Compute rewards
            # Reward for forward progress, penalty for lateral deviation
            progress_reward = self._ego_state[:, 2] * 0.1  # Forward velocity
            lane_penalty = -torch.abs(self._ego_state[:, 1]) * 0.1  # Lateral position
            comfort_penalty = -torch.abs(actions[:, 0]) * 0.01 - torch.abs(actions[:, 1]) * 0.01

            rewards = progress_reward + lane_penalty + comfort_penalty

            # Random termination
            terminated = torch.rand(self.num_envs) < 0.01
            truncated = self._step_count > 200

            if isinstance(truncated, bool):
                truncated = torch.full((self.num_envs,), truncated, dtype=torch.bool)

            return obs, rewards, terminated, truncated, {}

        def close(self):
            pass

    # Simple policy network
    class SimplePolicy(torch.nn.Module):
        def __init__(self, obs_dim, action_dim):
            super().__init__()
            self.net = torch.nn.Sequential(
                torch.nn.Linear(obs_dim, 128),
                torch.nn.ReLU(),
                torch.nn.Linear(128, 64),
                torch.nn.ReLU(),
                torch.nn.Linear(64, action_dim),
                torch.nn.Tanh(),
            )

        def forward(self, x):
            return self.net(x)

    # Create environment and policy
    num_envs = 16
    env = MockDrivingEnv(num_envs)
    policy = SimplePolicy(env.obs_dim, env.action_dim)
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)

    print(f"Environment: {num_envs} parallel envs")
    print(f"Observation dim: {env.obs_dim}")
    print(f"Action dim: {env.action_dim}")
    print(f"Policy parameters: {sum(p.numel() for p in policy.parameters()):,}")

    # Training loop
    num_iterations = 50
    steps_per_iteration = 64

    total_rewards = []
    episode_lengths = []

    obs, _ = env.reset()
    episode_reward = torch.zeros(num_envs)
    episode_length = torch.zeros(num_envs)

    print(f"\nTraining for {num_iterations} iterations...")

    for iteration in range(num_iterations):
        iteration_rewards = []

        for step in range(steps_per_iteration):
            # Get actions
            with torch.no_grad():
                actions = policy(obs)

            # Step environment
            next_obs, rewards, terminated, truncated, info = env.step(actions)

            episode_reward += rewards
            episode_length += 1

            # Handle terminations
            done = terminated | truncated
            for i in range(num_envs):
                if done[i]:
                    total_rewards.append(episode_reward[i].item())
                    episode_lengths.append(episode_length[i].item())
                    episode_reward[i] = 0
                    episode_length[i] = 0

            iteration_rewards.append(rewards.mean().item())
            obs = next_obs

        # Simple policy update (just for testing)
        actions = policy(obs)
        loss = -actions.mean()  # Dummy loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (iteration + 1) % 10 == 0:
            avg_reward = np.mean(total_rewards[-100:]) if total_rewards else 0
            avg_length = np.mean(episode_lengths[-100:]) if episode_lengths else 0
            print(f"Iteration {iteration+1}/{num_iterations} | "
                  f"Avg Reward: {avg_reward:.2f} | "
                  f"Avg Length: {avg_length:.1f} | "
                  f"Episodes: {len(total_rewards)}")

    print(f"\nTraining complete!")
    print(f"Total episodes: {len(total_rewards)}")
    print(f"Final avg reward: {np.mean(total_rewards[-50:]) if total_rewards else 0:.2f}")

    env.close()
    return True


def test_scenario_generation():
    """Test generating different scenario types with data export."""
    print("\n" + "="*60)
    print("Testing Scenario Generation")
    print("="*60)

    # Direct import from the module path
    sys.path.insert(0, str(AUTODRIVE_PATH))
    from data_exporter import DataExporter

    scenarios = [
        ("intersection", generate_intersection_scenario),
        ("roundabout", generate_roundabout_scenario),
        ("highway", generate_highway_scenario),
    ]

    for scenario_type, generator_func in scenarios:
        print(f"\nGenerating {scenario_type} scenario...")

        exporter = DataExporter(
            output_dir=str(OUTPUT_DIR / scenario_type),
            recording_id=f"{scenario_type}_001",
            scenario_type=scenario_type,
            frame_rate=25.0,
        )

        exporter.start_recording()

        # Generate scenario data
        num_frames = generator_func(exporter)

        results = exporter.end_recording()
        print(f"  Generated {num_frames} frames")
        print(f"  Output: {results['tracks']}")

    return True


def generate_intersection_scenario(exporter, num_frames=200):
    """Generate an intersection crossing scenario."""
    for frame in range(num_frames):
        t = frame * 0.04

        # Ego approaching intersection from south
        if t < 3.0:  # Approaching
            ego_x = 0.0
            ego_y = -50.0 + 10.0 * t
            ego_vx = 0.0
            ego_vy = 10.0
        elif t < 5.0:  # Slowing at intersection
            ego_x = 0.0
            ego_y = -20.0 + 5.0 * (t - 3.0)
            ego_vx = 0.0
            ego_vy = 5.0
        else:  # Crossing
            ego_x = 0.0
            ego_y = -10.0 + 8.0 * (t - 5.0)
            ego_vx = 0.0
            ego_vy = 8.0

        ego_state = torch.tensor([ego_x, ego_y, ego_vx, ego_vy, np.pi/2, 0.0])

        # NPC from east (crossing path)
        npc1_x = 50.0 - 12.0 * t
        npc1_y = 0.0
        npc1 = torch.tensor([npc1_x, npc1_y, -12.0, 0.0, np.pi, 0.0])

        # NPC from north (same direction, different lane)
        npc2_y = 50.0 - 11.0 * t
        npc2 = torch.tensor([3.5, npc2_y, 0.0, -11.0, -np.pi/2, 0.0])

        npc_states = torch.stack([npc1, npc2])

        exporter.record_frame(ego_state=ego_state, npc_states=npc_states, ego_id=0)

    return num_frames


def generate_roundabout_scenario(exporter, num_frames=300):
    """Generate a roundabout navigation scenario."""
    radius = 20.0  # roundabout radius

    for frame in range(num_frames):
        t = frame * 0.04

        if t < 2.0:  # Approaching
            ego_x = 30.0 - 10.0 * t
            ego_y = 0.0
            ego_vx = -10.0
            ego_vy = 0.0
            heading = np.pi
        elif t < 8.0:  # Circulating
            angle = np.pi - (t - 2.0) * 0.5  # counterclockwise
            ego_x = radius * np.cos(angle)
            ego_y = radius * np.sin(angle)
            ego_vx = -radius * 0.5 * (-np.sin(angle))
            ego_vy = radius * 0.5 * np.cos(angle)
            heading = angle + np.pi/2
        else:  # Exiting
            exit_t = t - 8.0
            ego_x = -radius - 10.0 * exit_t
            ego_y = 0.0
            ego_vx = -10.0
            ego_vy = 0.0
            heading = np.pi

        ego_state = torch.tensor([ego_x, ego_y, ego_vx, ego_vy, heading, 0.0])

        # NPC circulating
        npc_angle = np.pi/2 - t * 0.4
        npc_x = (radius + 3.5) * np.cos(npc_angle)
        npc_y = (radius + 3.5) * np.sin(npc_angle)
        npc = torch.tensor([npc_x, npc_y,
                           -(radius+3.5) * 0.4 * (-np.sin(npc_angle)),
                           (radius+3.5) * 0.4 * np.cos(npc_angle),
                           npc_angle + np.pi/2, 0.0])

        npc_states = npc.unsqueeze(0)

        exporter.record_frame(ego_state=ego_state, npc_states=npc_states, ego_id=0)

    return num_frames


def generate_highway_scenario(exporter, num_frames=400):
    """Generate a highway merge scenario."""
    for frame in range(num_frames):
        t = frame * 0.04

        # Ego on ramp then merging
        if t < 4.0:  # On ramp
            ego_x = t * 15.0
            ego_y = -10.0 + t * 2.5  # Moving toward highway
            ego_vx = 15.0 + t * 2.0
            ego_vy = 2.5
            heading = np.arctan2(ego_vy, ego_vx)
        elif t < 6.0:  # Merging
            ego_x = 60.0 + (t - 4.0) * 25.0
            ego_y = 0.0
            ego_vx = 25.0
            ego_vy = 0.0
            heading = 0.0
        else:  # Highway driving
            ego_x = 110.0 + (t - 6.0) * 30.0
            ego_y = 0.0
            ego_vx = 30.0
            ego_vy = 0.0
            heading = 0.0

        ego_state = torch.tensor([ego_x, ego_y, ego_vx, ego_vy, heading, 0.0])

        # NPC vehicles on highway
        npcs = []
        for lane in range(3):
            lane_y = lane * 3.7 - 3.7  # -3.7, 0, 3.7
            npc_x = 20.0 + lane * 30.0 + t * (28.0 + lane)
            npcs.append(torch.tensor([npc_x, lane_y, 28.0 + lane, 0.0, 0.0, 0.0]))

        npc_states = torch.stack(npcs)

        exporter.record_frame(ego_state=ego_state, npc_states=npc_states, ego_id=0)

    return num_frames


def run_all_tests():
    """Run all tests."""
    print("="*60)
    print("Isaac Lab Autodrive Environment Tests")
    print("="*60)
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Timestamp: {datetime.now().isoformat()}")

    tests = [
        ("Data Exporter", test_data_exporter),
        ("Mock Training", test_mock_training),
        ("Scenario Generation", test_scenario_generation),
    ]

    results = {}
    for test_name, test_func in tests:
        try:
            success = test_func()
            results[test_name] = "PASSED" if success else "FAILED"
        except Exception as e:
            results[test_name] = f"ERROR: {e}"
            import traceback
            traceback.print_exc()

    print("\n" + "="*60)
    print("Test Results Summary")
    print("="*60)
    for test_name, result in results.items():
        status = "✓" if result == "PASSED" else "✗"
        print(f"  {status} {test_name}: {result}")

    # List generated files
    print("\n" + "="*60)
    print("Generated Data Files")
    print("="*60)
    for path in OUTPUT_DIR.rglob("*.csv"):
        size = os.path.getsize(path)
        print(f"  {path.relative_to(OUTPUT_DIR)}: {size} bytes")

    return all(r == "PASSED" for r in results.values())


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
