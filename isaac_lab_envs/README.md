# Isaac Lab Driving Simulation Environments

This module provides GPU-accelerated driving simulation environments built on NVIDIA Isaac Lab for autonomous driving research. The environments are designed to generate trajectory data compatible with the inD/rounD/exiD dataset format.

## Overview

Three scenario-specific environments are provided:

| Environment | Scenario Type | Dataset Compatible |
|-------------|---------------|-------------------|
| `IntersectionEnv` | Urban 4-way intersections | inD |
| `RoundaboutEnv` | Circular traffic flow | rounD |
| `HighwayEnv` | Multi-lane highway with ramps | exiD |

## Features

- **GPU-Accelerated Simulation**: Leverages Isaac Lab for parallel environment execution
- **Kinematic Bicycle Model**: Realistic vehicle dynamics
- **Risk Metrics**: Built-in computation of TTC, THW, DRAC, PET
- **Data Export**: Compatible with inD/rounD/exiD CSV format
- **Configurable Scenarios**: Traffic density, vehicle counts, road geometry

## Installation

### Prerequisites

- NVIDIA Isaac Lab v2.3.0+
- Python 3.10+
- PyTorch 2.0+
- CUDA 12.0+

### Setup

```bash
# Clone the repository
git clone https://github.com/GeoffreyWang1117/risk-field-model-python.git
cd risk-field-model-python

# Copy environments to Isaac Lab
cp -r isaac_lab_envs/* /path/to/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/direct/autodrive/
```

## Usage

### Basic Environment Usage

```python
from isaac_lab_envs import IntersectionEnv, IntersectionEnvCfg

# Create environment configuration
cfg = IntersectionEnvCfg(
    num_envs=64,
    num_npc_vehicles=10,
    use_traffic_lights=True
)

# Initialize environment
env = IntersectionEnv(cfg)

# Run simulation
obs = env.reset()
for _ in range(1000):
    actions = policy(obs)  # Your policy here
    obs, rewards, dones, infos = env.step(actions)
```

### Data Export

```python
from isaac_lab_envs import DataExporter

exporter = DataExporter(
    output_dir="./simulation_data",
    scenario_type="intersection"
)

# Export episode data
exporter.export_episode(
    recording_id=1,
    ego_trajectory=ego_traj,
    npc_trajectories=npc_trajs
)
```

### Generate Simulation Dataset

```bash
python isaac_lab_envs/generate_sim_dataset.py \
    --output_dir ./sim_datasets \
    --num_recordings 100 \
    --scenario intersection
```

## Environment Details

### Observation Space (45 dimensions)

| Component | Dimensions | Description |
|-----------|------------|-------------|
| Ego State | 6 | x, y, vx, vy, heading, speed |
| NPC Relative States | 6 × N | Relative position, velocity, heading per NPC |
| Road Geometry | 3 | Lane offset, distance to intersection, road curvature |

### Action Space (2 dimensions)

| Action | Range | Description |
|--------|-------|-------------|
| Acceleration | [-1, 1] | Maps to [-8, 4] m/s² |
| Steering | [-1, 1] | Maps to [-0.5, 0.5] rad |

### Risk Metrics

- **TTC (Time-To-Collision)**: Time until potential collision
- **THW (Time Headway)**: Following distance in time
- **DRAC (Deceleration Rate to Avoid Crash)**: Required braking intensity
- **PET (Post-Encroachment Time)**: Intersection conflict measure

## File Structure

```
isaac_lab_envs/
├── __init__.py              # Module exports
├── base_driving_env.py      # Base environment class
├── intersection_env.py      # Intersection scenarios (inD)
├── roundabout_env.py        # Roundabout scenarios (rounD)
├── highway_env.py           # Highway scenarios (exiD)
├── data_exporter.py         # Dataset export utilities
├── test_isaac_envs.py       # Unit tests
├── generate_sim_dataset.py  # Dataset generation script
├── scripts/
│   └── train_driving_agent.py  # Training example
└── README.md
```

## Generated Data Format

The exported data follows the inD/rounD/exiD format:

| Column | Description |
|--------|-------------|
| trackId | Unique vehicle identifier |
| frame | Frame number |
| timestamp | Simulation time (ms) |
| xCenter, yCenter | Position (m) |
| xVelocity, yVelocity | Velocity (m/s) |
| heading | Heading angle (rad) |
| width, length | Vehicle dimensions (m) |
| class | Vehicle type |

## Citation

If you use these environments in your research, please cite:

```bibtex
@inproceedings{wang2025riskfield,
  title={Risk Field Model for Autonomous Driving},
  author={Wang, Geoffrey},
  booktitle={IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  year={2025}
}
```

## License

BSD-3-Clause License
