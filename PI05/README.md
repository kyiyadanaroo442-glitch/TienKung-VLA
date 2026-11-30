# TienKung π0.5 Vision-Language-Action Model

## 1. Introduction

This directory contains the implementation and technical
documentation for the π0.5 Vision-Language-Action (VLA)
model on the TienKung 2.0 Pro humanoid robot.

The project focuses on developing robotic manipulation
capabilities for hospitality and housekeeping applications.

The initial task involves picking up an apple using the
robot's right hand and placing it on a plate.

## 2. Task Instruction

> Pick up the apple with your right hand and place it on the plate.

## 3. Hardware Requirements

- TienKung 2.0 Pro humanoid robot
- NVIDIA RTX 5090 workstation
- NVIDIA Jetson Orin 1
- Robot x86 controller
- Orbbec head camera
- Inspire dexterous hand
- Developer laptop
- Ethernet connection

## 4. Software Requirements

- Ubuntu 22.04
- ROS 2 Humble
- Docker
- Conda
- Python
- PyTorch and CUDA
- Hugging Face LeRobot
- NVIDIA Isaac Sim and Isaac Lab
- ZeroMQ (ZMQ)
- Tailscale

## 5. Project Workflow

1. Environment setup
2. Dataset preparation
3. Pretrained model setup
4. Model fine-tuning
5. Simulation environment setup
6. Single simulation rollout
7. Batch simulation evaluation
8. Physical robot communication
9. Physical robot deployment

## 6. Development Status

| Component | Status |
| --- | --- |
| Dataset preparation | Completed |
| PI05 model fine-tuning | Completed |
| Simulation rollout | Completed |
| Batch simulation evaluation | Completed |
| Physical camera communication | Verified |
| Physical joint feedback | Verified |
| Action communication | Verified without motor execution |
| Combined ROS 2 bridge | Under validation |
| Physical pick-and-place | Pending validation |

## 7. Documentation

This documentation is intended for research staff,
developers and incoming interns to understand, reproduce,
maintain and extend the existing implementation.

Detailed setup instructions, commands, configurations
and source code are organized into their respective
directories.

## 8. Safety

Simulation and physical robot deployment use different
ROS 2 domains.

Physical robot operation must follow approved hardware
configurations and robot safety procedures.

## 9. Project Information

Research Centre: RRIC

Application: Hospitality and Housekeeping Robotics

Robot: TienKung 2.0 Pro

Model: PI05
