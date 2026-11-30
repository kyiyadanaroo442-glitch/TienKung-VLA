
# TienKung-VLA

## Overview

This repository contains the robot learning implementation for the TienKung humanoid robot, focusing on autonomous manipulation using imitation learning and Vision-Language-Action (VLA) models.

The project uses apple pick-and-place as the initial manipulation task for model training, simulation evaluation and physical robot integration.

## Models

| Model | Description | Documentation |
|---|---|---|
| ACT | Action Chunking Transformer for imitation learning | Documentation in progress |
| π0.5 | Vision-Language-Action model for language-conditioned manipulation | [PI05 Documentation](PI05/README.md) |

## Repository Structure

```text
TienKung-VLA/
├── README.md
├── ACT/
├── PI05/
│   ├── README.md
│   ├── environment/
│   ├── dataset/
│   ├── training/
│   ├── simulation/
│   ├── real_robot/
│   ├── configs/
│   └── images/
├── shared/
│   ├── ubt_IL/
│   └── ubt_sim/
└── docs/
```

### ACT

Contains the Action Chunking Transformer implementation, training configurations and deployment procedures.

### PI05

Contains the π0.5 implementation, including:

- Python environment setup.
- Language-conditioned dataset preparation.
- Model fine-tuning.
- Single and batch simulation rollouts.
- Physical robot communication and deployment development.

### Shared

Contains source code and configurations shared between ACT and π0.5:

- Isaac Sim Docker configurations.
- LeRobot Docker configurations.
- TienKung robot integration package.
- Simulation controllers.
- Dataset collection and conversion scripts.
- Dataset preprocessing scripts.
- Camera communication utilities.
- Modified upstream source files.

### Docs

Contains the original repository versions and modified source-file records.

## Original Repository

This project builds upon the following repository:

[TienKung-IL-LAB](https://github.com/liuqingxiang2020/TienKung-IL-LAB)

The original repository and submodule revisions are recorded in [upstream_versions.txt](docs/upstream_versions.txt).

This repository supplements the original implementation rather than replacing it entirely.

## Getting Started

Select the relevant model documentation:

- [π0.5 — Complete Technical Guide](PI05/README.md)
- ACT — Documentation in progress.

The individual model documentation provides step-by-step instructions, commands and explanations.

## Datasets and Model Checkpoints

Training datasets and model checkpoints are not included in this repository.

These artifacts are maintained separately in authorized company storage.

Dataset metadata, training configurations and checkpoint location references are provided where applicable.

## Development Status

The robot learning workflow and simulation manipulation have been demonstrated.

Physical robot integration remains under development. Successful autonomous physical apple pick-and-place has not yet been validated.

Physical execution requires appropriate hardware calibration, safety validation and approval.

## Project Purpose

This repository serves as a technical handover for engineers and future interns to reproduce existing implementations, understand the system architecture and continue developing humanoid manipulation capabilities.
