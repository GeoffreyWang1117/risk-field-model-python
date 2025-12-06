#!/usr/bin/env python3
# Copyright (c) 2024, Autodrive Project
# SPDX-License-Identifier: BSD-3-Clause

"""
Training script for autonomous driving agents using Isaac Lab environments.

This script demonstrates how to:
1. Create and configure driving environments
2. Train RL agents using RSL-RL or Stable-Baselines3
3. Export trajectory data in inD/rounD/exiD format
4. Evaluate trained policies

Usage:
    # Train on intersection environment
    python train_driving_agent.py --env intersection --num_envs 256 --max_iterations 1000

    # Train on roundabout with data export
    python train_driving_agent.py --env roundabout --export_data --output_dir ./sim_data

    # Train on highway
    python train_driving_agent.py --env highway --num_envs 512 --max_iterations 2000
"""

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

import torch
import numpy as np

# Isaac Lab imports
try:
    from omni.isaac.lab.app import AppLauncher

    # Parse arguments before launching app
    parser = argparse.ArgumentParser(description="Train driving agents in Isaac Lab")
    parser.add_argument("--env", type=str, default="intersection",
                        choices=["intersection", "roundabout", "highway"],
                        help="Environment type to train on")
    parser.add_argument("--num_envs", type=int, default=256,
                        help="Number of parallel environments")
    parser.add_argument("--max_iterations", type=int, default=1000,
                        help="Maximum training iterations")
    parser.add_argument("--export_data", action="store_true",
                        help="Export trajectory data during training")
    parser.add_argument("--output_dir", type=str, default="./sim_output",
                        help="Output directory for exported data")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--headless", action="store_true",
                        help="Run in headless mode")

    # Append AppLauncher CLI args
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    # Launch omniverse app
    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app

except ImportError:
    print("Isaac Lab not available. Running in mock mode for testing.")
    simulation_app = None

    parser = argparse.ArgumentParser(description="Train driving agents")
    parser.add_argument("--env", type=str, default="intersection")
    parser.add_argument("--num_envs", type=int, default=4)
    parser.add_argument("--max_iterations", type=int, default=10)
    parser.add_argument("--export_data", action="store_true")
    parser.add_argument("--output_dir", type=str, default="./sim_output")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()


def create_environment(env_type: str, num_envs: int):
    """Create the specified driving environment."""

    if simulation_app is None:
        # Mock environment for testing
        print(f"Creating mock {env_type} environment with {num_envs} envs")
        return MockEnvironment(num_envs)

    # Import environment classes
    from isaaclab_tasks.direct.autodrive import (
        IntersectionEnv, IntersectionEnvCfg,
        RoundaboutEnv, RoundaboutEnvCfg,
        HighwayEnv, HighwayEnvCfg,
    )

    if env_type == "intersection":
        cfg = IntersectionEnvCfg()
        cfg.num_envs = num_envs
        cfg.episode_length_s = 20.0
        cfg.use_traffic_lights = True
        env = IntersectionEnv(cfg)

    elif env_type == "roundabout":
        cfg = RoundaboutEnvCfg()
        cfg.num_envs = num_envs
        cfg.episode_length_s = 30.0
        cfg.num_arms = 4
        env = RoundaboutEnv(cfg)

    elif env_type == "highway":
        cfg = HighwayEnvCfg()
        cfg.num_envs = num_envs
        cfg.episode_length_s = 40.0
        cfg.has_on_ramp = True
        cfg.has_off_ramp = True
        env = HighwayEnv(cfg)

    else:
        raise ValueError(f"Unknown environment type: {env_type}")

    return env


class MockEnvironment:
    """Mock environment for testing without Isaac Lab."""

    def __init__(self, num_envs: int):
        self.num_envs = num_envs
        self.device = "cpu"
        self.action_dim = 2
        self.obs_dim = 45

        # Mock state tensors
        self._ego_state = torch.zeros(num_envs, 6)
        self._npc_states = torch.zeros(num_envs, 8, 6)

    def reset(self):
        obs = torch.randn(self.num_envs, self.obs_dim)
        return obs, {}

    def step(self, actions):
        obs = torch.randn(self.num_envs, self.obs_dim)
        rewards = torch.randn(self.num_envs)
        terminated = torch.zeros(self.num_envs, dtype=torch.bool)
        truncated = torch.zeros(self.num_envs, dtype=torch.bool)

        # Random termination
        terminated = torch.rand(self.num_envs) < 0.01

        # Update mock states
        self._ego_state += torch.randn_like(self._ego_state) * 0.1
        self._npc_states += torch.randn_like(self._npc_states) * 0.1

        return obs, rewards, terminated, truncated, {}

    def close(self):
        pass


class SimplePolicy(torch.nn.Module):
    """Simple MLP policy for demonstration."""

    def __init__(self, obs_dim: int, action_dim: int, hidden_dims: list = [256, 256]):
        super().__init__()

        layers = []
        prev_dim = obs_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                torch.nn.Linear(prev_dim, hidden_dim),
                torch.nn.ReLU(),
            ])
            prev_dim = hidden_dim

        self.encoder = torch.nn.Sequential(*layers)
        self.action_mean = torch.nn.Linear(prev_dim, action_dim)
        self.action_log_std = torch.nn.Parameter(torch.zeros(action_dim))

    def forward(self, obs):
        features = self.encoder(obs)
        action_mean = self.action_mean(features)
        action_mean = torch.tanh(action_mean)  # Bound to [-1, 1]
        return action_mean

    def get_action(self, obs, deterministic: bool = False):
        action_mean = self.forward(obs)
        if deterministic:
            return action_mean
        else:
            std = torch.exp(self.action_log_std)
            noise = torch.randn_like(action_mean) * std
            return torch.clamp(action_mean + noise, -1, 1)


def train_agent(
    env,
    policy: SimplePolicy,
    num_iterations: int,
    data_exporter=None,
    device: str = "cuda",
):
    """
    Simple training loop for demonstration.

    For production use, consider using RSL-RL or Stable-Baselines3.
    """
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)

    # Training metrics
    episode_rewards = []
    episode_lengths = []

    obs, _ = env.reset()
    if isinstance(obs, torch.Tensor):
        obs = obs.to(device)

    total_steps = 0
    current_rewards = torch.zeros(env.num_envs, device=device)
    current_lengths = torch.zeros(env.num_envs, device=device)

    print(f"\nStarting training for {num_iterations} iterations...")
    print(f"Number of environments: {env.num_envs}")

    for iteration in range(num_iterations):
        # Collect rollout
        rollout_obs = []
        rollout_actions = []
        rollout_rewards = []
        rollout_dones = []

        for step in range(128):  # Steps per rollout
            with torch.no_grad():
                actions = policy.get_action(obs)

            next_obs, rewards, terminated, truncated, info = env.step(actions)

            if isinstance(next_obs, torch.Tensor):
                next_obs = next_obs.to(device)
            if isinstance(rewards, torch.Tensor):
                rewards = rewards.to(device)

            # Store rollout data
            rollout_obs.append(obs)
            rollout_actions.append(actions)
            rollout_rewards.append(rewards)
            rollout_dones.append(terminated | truncated)

            # Track episode stats
            current_rewards += rewards
            current_lengths += 1

            # Handle episode termination
            done_mask = terminated | truncated
            if done_mask.any():
                for i in range(env.num_envs):
                    if done_mask[i]:
                        episode_rewards.append(current_rewards[i].item())
                        episode_lengths.append(current_lengths[i].item())
                        current_rewards[i] = 0
                        current_lengths[i] = 0

            # Export data if enabled
            if data_exporter is not None:
                data_exporter.record_frame(
                    ego_states=env._ego_state,
                    npc_states=env._npc_states,
                )

            obs = next_obs
            total_steps += env.num_envs

        # Simple policy gradient update
        rollout_obs = torch.stack(rollout_obs)
        rollout_actions = torch.stack(rollout_actions)
        rollout_rewards = torch.stack(rollout_rewards)

        # Compute returns (simple discounted sum)
        returns = compute_returns(rollout_rewards, gamma=0.99)

        # Normalize returns
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)

        # Policy loss
        predicted_actions = policy(rollout_obs.view(-1, rollout_obs.shape[-1]))
        action_diff = (predicted_actions - rollout_actions.view(-1, rollout_actions.shape[-1])) ** 2
        loss = (action_diff.mean(dim=-1) * returns.view(-1)).mean()

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()

        # Logging
        if (iteration + 1) % 10 == 0:
            avg_reward = np.mean(episode_rewards[-100:]) if episode_rewards else 0
            avg_length = np.mean(episode_lengths[-100:]) if episode_lengths else 0
            print(f"Iteration {iteration + 1}/{num_iterations} | "
                  f"Steps: {total_steps} | "
                  f"Avg Reward: {avg_reward:.2f} | "
                  f"Avg Length: {avg_length:.1f}")

    return policy, episode_rewards


def compute_returns(rewards: torch.Tensor, gamma: float = 0.99) -> torch.Tensor:
    """Compute discounted returns."""
    returns = torch.zeros_like(rewards)
    running_return = torch.zeros(rewards.shape[1], device=rewards.device)

    for t in reversed(range(rewards.shape[0])):
        running_return = rewards[t] + gamma * running_return
        returns[t] = running_return

    return returns


def export_trained_policy_data(
    env,
    policy: SimplePolicy,
    output_dir: str,
    num_episodes: int = 100,
    max_steps_per_episode: int = 500,
):
    """
    Export trajectory data using a trained policy.
    """
    from isaaclab_tasks.direct.autodrive import BatchDataExporter

    output_path = Path(output_dir) / f"trained_policy_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    exporter = BatchDataExporter(
        num_envs=env.num_envs,
        output_dir=str(output_path),
        scenario_type=args.env,
        frame_rate=25.0,
    )

    print(f"\nExporting trajectory data to {output_path}")
    print(f"Recording {num_episodes} episodes...")

    episodes_recorded = 0
    exporter.start_recording()

    obs, _ = env.reset()

    while episodes_recorded < num_episodes:
        with torch.no_grad():
            actions = policy.get_action(obs, deterministic=True)

        obs, rewards, terminated, truncated, info = env.step(actions)

        exporter.record_frame(
            ego_states=env._ego_state,
            npc_states=env._npc_states,
        )

        done_mask = terminated | truncated
        if done_mask.any():
            episodes_recorded += done_mask.sum().item()
            print(f"Episodes recorded: {episodes_recorded}/{num_episodes}")

    results = exporter.end_recording()
    print(f"Data exported successfully!")

    return results


def main():
    """Main training entry point."""
    # Set random seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Determine device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Create environment
    print(f"\nCreating {args.env} environment...")
    env = create_environment(args.env, args.num_envs)

    # Create policy
    obs_dim = 45  # From BaseDrivingEnvCfg
    action_dim = 2  # [acceleration, steering]
    policy = SimplePolicy(obs_dim, action_dim).to(device)
    print(f"Policy parameters: {sum(p.numel() for p in policy.parameters()):,}")

    # Setup data exporter if requested
    data_exporter = None
    if args.export_data and simulation_app is not None:
        from isaaclab_tasks.direct.autodrive import BatchDataExporter
        data_exporter = BatchDataExporter(
            num_envs=env.num_envs,
            output_dir=str(output_dir / "training_data"),
            scenario_type=args.env,
            frame_rate=25.0,
        )
        data_exporter.start_recording()

    # Train agent
    trained_policy, rewards = train_agent(
        env=env,
        policy=policy,
        num_iterations=args.max_iterations,
        data_exporter=data_exporter,
        device=device,
    )

    # End data export
    if data_exporter is not None:
        results = data_exporter.end_recording()
        print(f"\nTraining data exported to: {results}")

    # Save trained policy
    policy_path = output_dir / f"policy_{args.env}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pt"
    torch.save(trained_policy.state_dict(), policy_path)
    print(f"\nPolicy saved to: {policy_path}")

    # Export evaluation data with trained policy
    if args.export_data and simulation_app is not None:
        export_trained_policy_data(
            env=env,
            policy=trained_policy,
            output_dir=str(output_dir),
            num_episodes=50,
        )

    # Cleanup
    env.close()

    if simulation_app is not None:
        simulation_app.close()

    print("\nTraining complete!")


if __name__ == "__main__":
    main()
