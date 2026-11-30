
# TienKung Humanoid — π0.5 Vision-Language-Action Model

## 1. Introduction

This project implements the π0.5 Vision-Language-Action (VLA) model for the TienKung humanoid robot to perform an apple pick-and-place task.

Unlike the Action Chunking Transformer (ACT), π0.5 incorporates natural language instructions alongside visual observations and robot joint states to predict robot actions.

The π0.5 implementation builds upon the existing TienKung simulation environment, LeRobot integration and demonstration dataset developed during the ACT implementation.

Therefore, this documentation focuses specifically on the additional procedures required to prepare, train, evaluate and deploy π0.5.

The original simulation setup, demonstration collection, dataset preprocessing and HDF5-to-LeRobot conversion procedures are shared with ACT and are not repeated in this documentation.

### Project objectives

- Fine-tune a pretrained π0.5 model using the existing TienKung dataset.
- Integrate language instructions into the manipulation task.
- Perform autonomous apple pick-and-place in simulation.
- Evaluate the model through single and multiple simulation trials.
- Develop communication between the GPU workstation and the physical TienKung robot.

### Implementation status

| Component | Status |
|---|---|
| Dataset preparation | Completed |
| π0.5 environment setup | Completed |
| Model fine-tuning | Completed |
| Simulation inference | Tested |
| Simulation pick-and-place | Demonstrated |
| Batch simulation evaluation | Tested |
| Physical camera communication | Verified |
| Physical joint feedback | Verified |
| Physical model inference preview | Verified |
| Physical action communication | Earlier dry-run verified |
| Combined physical deployment bridge | Pending validation |
| Autonomous physical pick-and-place | Pending validation |

---

## 2. Table of Contents

1. [Introduction](#1-introduction)
2. [Table of Contents](#2-table-of-contents)
3. [Prerequisites](#3-prerequisites)
4. [System Architecture](#4-system-architecture)
5. [PI05 Environment Setup](#5-pi05-environment-setup)
6. [PI05 Dataset Preparation](#6-pi05-dataset-preparation)
7. [Model Training](#7-model-training)
8. [Model Checkpoint](#8-model-checkpoint)
9. [Simulation Rollout](#9-simulation-rollout)
10. [Batch Simulation Evaluation](#10-batch-simulation-evaluation)
11. [Physical Robot Architecture](#11-physical-robot-architecture)
12. [Physical Robot Communication](#12-physical-robot-communication)
13. [Physical Robot Deployment Implementation](#13-physical-robot-deployment-implementation)
14. [Troubleshooting](#14-troubleshooting)
15. [Current Limitations and Future Development](#15-current-limitations-and-future-development)

---

## 3. Prerequisites

Before proceeding with the π0.5 implementation, ensure that the existing TienKung simulation and dataset preparation environment is available.

The following components are reused from the ACT implementation:

- TienKung-IL-LAB repository.
- Isaac Sim and Isaac Lab environment.
- Isaac Sim Docker container.
- LeRobot Docker container.
- TienKung LeRobot robot plugin.
- ROS 2 and ZeroMQ communication.
- Scripted apple pick-and-place demonstrations.
- Pause-cleaned 13-dimensional LeRobot dataset at 15 Hz.

The shared source files and configurations are available in:

```text
TienKung-VLA/shared/
```

The original repository versions are recorded in:

[Upstream repository versions](../docs/upstream_versions.txt)

The shared setup and dataset generation procedures will be documented in the ACT section of this repository.

If the existing environment and processed dataset are already available, there is no need to repeat the ACT data collection, preprocessing or training procedures.

A trained ACT model is not required for π0.5 training.

### 3.1 Hardware configuration

| Machine | Responsibility |
|---|---|
| RTX 5090 GPU workstation | π0.5 training, inference and simulation |
| Laptop | Development, remote access and network forwarding |
| TienKung x86 | Physical robot ROS 2 communication |
| Orin 1 | Physical head-camera acquisition |

### 3.2 Existing workstation directory structure

The following directory structure was used during development:

```text
/home/rric/YadanarModel/
├── TienKung-IL-LAB/
│   ├── ubt_IL/
│   ├── ubt_sim/
│   ├── run_pi05_sim_rollout.py
│   ├── run_pi05_batch_rollouts.py
│   └── run_pi05_real_rollout.py
└── tienkung_runs/
    └── pi05_apple_baseline/
```

The runtime scripts use paths based on this structure.

If a different workstation username or directory is used, update the corresponding paths in the rollout scripts.

---

## 4. System Architecture

The π0.5 model receives three types of input:

1. RGB head-camera observations.
2. Robot joint-state observations.
3. A natural language instruction.

The model predicts joint action targets for the right arm and right hand.

```mermaid
flowchart TD
    A[RGB Head Camera] --> D[Observation Preprocessing]
    B[13D Joint State] --> D
    C[Language Instruction] --> D
    D --> E[PI05 Policy]
    E --> F[Action Postprocessing]
    F --> G[13D Joint Targets]
    G --> H[Robot Communication Bridge]
    H --> I[TienKung Robot]
    I --> B
```

### 4.1 Observation and action dimensions

The model uses 13-dimensional observations and actions.

Seven dimensions represent the right arm, and six dimensions represent the right hand.

| Index | Joint |
|---|---|
| 0 | Right shoulder pitch |
| 1 | Right shoulder roll |
| 2 | Right shoulder yaw |
| 3 | Right elbow pitch |
| 4 | Right wrist yaw |
| 5 | Right wrist pitch |
| 6 | Right wrist roll |
| 7 | Right little finger |
| 8 | Right ring finger |
| 9 | Right middle finger |
| 10 | Right index finger |
| 11 | Right thumb bend |
| 12 | Right thumb rotation |

The observation and action ordering must remain consistent with the training dataset.

Physical motor mappings and calibration must be verified separately from the simulation joint definitions.

### 4.2 Language instruction

The task instruction used for training is:

> Pick up the apple with your right hand and place it on the plate.

This instruction is associated with the demonstrations during dataset preparation.

---

## 5. PI05 Environment Setup

**Machine: GPU workstation**

The π0.5 model uses a separate Conda environment instead of being installed directly into the existing LeRobot Docker environment.

This allows the model's dependencies to remain independent from the simulation and TienKung robot integration dependencies.

### 5.1 Create the Conda environment

```bash
conda create -y -n tienkung-pi05 \
-c conda-forge python=3.12 ffmpeg
```

This command creates a new Conda environment named `tienkung-pi05` with Python 3.12 and FFmpeg.

FFmpeg is used for video processing and dataset-related operations.

### 5.2 Activate the environment

```bash
conda activate tienkung-pi05
```

The terminal should display:

```text
(tienkung-pi05)
```

Activate this environment whenever performing π0.5 training or inference.

### 5.3 Install LeRobot

```bash
python -m pip install 'lerobot[pi,training]'
```

This installs LeRobot together with the dependencies required for PI models and model training.

This was the original installation command used during development.

For exact reproduction, refer to the recorded dependency versions instead of assuming that the latest LeRobot release remains compatible.

### 5.4 Install ZeroMQ

```bash
python -m pip install pyzmq
```

ZeroMQ is used for communication between the π0.5 inference process and the robot communication components.

### 5.5 Verify the environment

Check the Python version:

```bash
python --version
```

Check the installed LeRobot version:

```bash
python -c "from importlib.metadata import version; print(version('lerobot'))"
```

Check the required Python modules:

```bash
python -c "import torch, cv2, zmq, numpy, pandas; print('Dependencies OK')"
```

Expected output:

```text
Dependencies OK
```

Check whether PyTorch can access the GPU:

```bash
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
```

Expected output:

```text
CUDA available: True
```

Check the GPU name:

```bash
python -c "import torch; print(torch.cuda.get_device_name(0))"
```

Verify that the π0.5 policy can be imported:

```bash
python -c "from lerobot.policies.pi05.modeling_pi05 import PI05Policy; print('PI05 import OK')"
```

Expected output:

```text
PI05 import OK
```

### 5.6 Environment reference files

The original environment configurations are provided below:

- [Conda environment configuration](environment/environment_pi05.yml)
- [Installed Python packages](environment/requirements_pi05.txt)
- [Workstation system information](environment/pi05_system_info.txt)

Alternatively, the environment can be recreated using the exported Conda configuration.

```bash
conda env create -f environment_pi05.yml
```

Run this command from the directory containing the exported YAML file.

This is an alternative installation method. It is not necessary to execute both methods.

Review the exported configuration for machine-specific paths and package references before recreating it on another workstation.

### 5.7 Environment separation

| Environment | Purpose |
|---|---|
| Isaac Sim environment | Robot simulation and demonstration collection |
| LeRobot Docker environment | TienKung robot integration and simulator communication |
| `tienkung-pi05` Conda environment | π0.5 training and inference |

The existing simulation and LeRobot environments should remain unchanged unless a specific dependency modification is required.

---

## 6. PI05 Dataset Preparation

**Machine: GPU workstation — host Conda environment**

The π0.5 implementation reuses the pause-cleaned dataset originally prepared for ACT.

There is no need to collect new demonstrations solely for π0.5.

### 6.1 Existing dataset

The processed dataset is located at:

```text
/home/rric/YadanarModel/TienKung-IL-LAB/ubt_IL/dataset/sim_pick_place_right13_pauseclean_15hz
```

This dataset already contains synchronized camera observations, robot joint states and action targets.

The original HDF5 collection, end trimming, placement pause trimming and 15 Hz conversion procedures are part of the shared ACT dataset preparation workflow.

### 6.2 Activate the environment

```bash
conda activate tienkung-pi05

cd ~/YadanarModel/TienKung-IL-LAB
```

### 6.3 Define the source dataset path

```bash
export DATASET="/home/rric/YadanarModel/TienKung-IL-LAB/ubt_IL/dataset/sim_pick_place_right13_pauseclean_15hz"
```

This environment variable specifies the location of the existing processed dataset.

Verify that the dataset exists:

```bash
ls -lh "$DATASET"
```

The directory should contain the LeRobot dataset files and metadata.

### 6.4 Define the PI05 dataset path

```bash
export PI_DATASET="${DATASET}_pi05"
```

The resulting destination is:

```text
/home/rric/YadanarModel/TienKung-IL-LAB/ubt_IL/dataset/sim_pick_place_right13_pauseclean_15hz_pi05
```

A separate copy is created so that modifying the language instruction does not affect the existing ACT dataset.

### 6.5 Copy the existing dataset

For a new dataset preparation run:

```bash
mkdir "$PI_DATASET" && \
cp -RL --reflink=auto "$DATASET/." "$PI_DATASET/"
```

The command creates the π0.5 dataset directory and copies the existing dataset into it.

The `--reflink=auto` option uses copy-on-write cloning when the filesystem supports it.

If the destination dataset already exists, skip this step rather than overwriting the original prepared π0.5 dataset.

### 6.6 Modify the language instruction

```bash
lerobot-edit-dataset \
--repo_id=local/tienkung_apple_pi05 \
--root="$PI_DATASET" \
--operation.type=modify_tasks \
--operation.new_task="Pick up the apple with your right hand and place it on the plate." \
--push_to_hub=false
```

This command updates the task instruction associated with the dataset.

| Argument | Explanation |
|---|---|
| `--repo_id` | Specifies the local dataset identifier. |
| `--root` | Specifies the dataset directory. |
| `--operation.type=modify_tasks` | Selects the task modification operation. |
| `--operation.new_task` | Defines the language instruction. |
| `--push_to_hub=false` | Prevents uploading the dataset to Hugging Face. |

The visual observations, robot states and action trajectories are reused from the existing dataset.

### 6.7 Verify the language instruction

```bash
python - <<'PY'
import os
from pathlib import Path
import pandas as pd

path = Path(os.environ["PI_DATASET"]) / "meta/tasks.parquet"

tasks = pd.read_parquet(path)

print(tasks.to_string())
PY
```

Expected output:

```text
                                                         task_index
task
Pick up the apple with your right hand and place it on the plate.    0
```

The formatting may differ, but the task instruction and task index should match.

### 6.8 Verify dataset metadata

```bash
cat "$PI_DATASET/meta/info.json"
```

Check the dataset size:

```bash
du -sh "$PI_DATASET"
```

The final dataset contains:

| Property | Value |
|---|---|
| Dataset format | LeRobot v3.0 |
| Total episodes | 118 |
| Total frames | 47,154 |
| Frequency | 15 Hz |
| Dataset size | Approximately 111 MiB |
| Robot type | tiangong |
| Camera feature | observation.images.head |
| Camera dimensions | [3, 360, 640] |
| State dimensions | 13 |
| Action dimensions | 13 |
| Video codec | H.264 |
| Number of tasks | 1 |

The verified metadata is included in:

[PI05 dataset metadata](dataset/dataset_info.json)

The actual dataset is stored on the company workstation and is not included in this GitHub repository.

---

## 7. Model Training

**Machine: GPU workstation — host Conda environment**

The pretrained `lerobot/pi05_base` model is fine-tuned using the language-conditioned TienKung dataset.

### 7.1 Camera feature mapping

The original TienKung dataset uses the following camera feature:

```text
observation.images.head
```

However, the pretrained π0.5 policy uses:

```text
observation.images.base_0_rgb
```

A feature rename map is therefore required.

```json
{
    "observation.images.head": "observation.images.base_0_rgb"
}
```

This allows the existing TienKung dataset to be used without changing the original camera data.

The model uses one real camera input and two configured empty camera slots.

### 7.2 Training configuration

The original training configuration is available here:

[train_config.json](training/train_config.json)

| Parameter | Value |
|---|---|
| Pretrained model | lerobot/pi05_base |
| PaliGemma variant | gemma_2b |
| Action expert variant | gemma_300m |
| Training steps | 5000 |
| Batch size | 1 |
| Learning rate | 2.5e-5 |
| Optimizer | AdamW |
| Weight decay | 0.01 |
| Gradient clipping | 1.0 |
| Scheduler | Cosine decay with warmup |
| Warmup steps | 1000 |
| Scheduler decay steps | 30000 |
| Device | CUDA |
| Model dtype | bfloat16 |
| Gradient checkpointing | Enabled |
| Freeze vision encoder | Enabled |
| Train action expert only | Enabled |
| Chunk size | 50 |
| Action steps | 50 |
| Inference steps | 10 |
| Model image resolution | 224 × 224 |
| Empty camera slots | 2 |
| State normalization | Quantiles |
| Action normalization | Quantiles |
| Image augmentation | Disabled |
| Random seed | 1000 |
| Checkpoint save frequency | 2500 steps |

### 7.3 Activate the training environment

```bash
conda activate tienkung-pi05

cd ~/YadanarModel/TienKung-IL-LAB
```

Check the GPU status:

```bash
nvidia-smi
```

Ensure sufficient GPU memory and disk storage are available.

If authentication is required to access the pretrained model or tokenizer, authenticate using an authorized Hugging Face account.

```bash
hf auth login
```

Do not store authentication tokens in the repository.

### 7.4 Perform a short training check

Before starting the full training run, a five-step training check was used to verify that the dataset, model and training environment were compatible.

```bash
lerobot-train \
--dataset.repo_id=local/tienkung_apple_pi05 \
--dataset.root="$PI_DATASET" \
--policy.type=pi05 \
--policy.pretrained_path=lerobot/pi05_base \
--rename_map='{"observation.images.head":"observation.images.base_0_rgb"}' \
--policy.empty_cameras=2 \
--policy.train_expert_only=true \
--policy.freeze_vision_encoder=true \
--policy.gradient_checkpointing=true \
--policy.dtype=bfloat16 \
--policy.device=cuda \
--policy.push_to_hub=false \
--batch_size=1 \
--num_workers=0 \
--steps=5 \
--log_freq=1 \
--save_checkpoint=false \
--output_dir="$HOME/tienkung_runs/pi05_apple_check"
```

If the output directory already exists, select a new output directory.

This check verifies that:

- The pretrained model can be loaded.
- The dataset can be loaded.
- Camera features are correctly mapped.
- Training can execute on the GPU.
- The model can calculate a training loss.

The five-step check is only a compatibility test and does not produce the final trained checkpoint.

### 7.5 Start full model training

Create the training output parent directory:

```bash
mkdir -p /home/rric/YadanarModel/tienkung_runs
```

Run the following command:

```bash
lerobot-train \
--policy.type=pi05 \
--policy.pretrained_path=lerobot/pi05_base \
--dataset.repo_id=local/tienkung_apple_pi05 \
--dataset.root="/home/rric/YadanarModel/TienKung-IL-LAB/ubt_IL/dataset/sim_pick_place_right13_pauseclean_15hz_pi05" \
--rename_map='{"observation.images.head":"observation.images.base_0_rgb"}' \
--policy.empty_cameras=2 \
--policy.train_expert_only=true \
--policy.freeze_vision_encoder=true \
--policy.gradient_checkpointing=true \
--policy.dtype=bfloat16 \
--policy.device=cuda \
--policy.push_to_hub=false \
--batch_size=1 \
--num_workers=0 \
--steps=5000 \
--log_freq=100 \
--save_checkpoint=true \
--save_freq=2500 \
--output_dir="/home/rric/YadanarModel/tienkung_runs/pi05_apple_baseline"
```

This is the original training command recovered from the workstation's terminal history.

For a new training run, use a different output directory if `pi05_apple_baseline` already exists.

### 7.6 Training argument explanations

| Argument | Purpose |
|---|---|
| `--policy.type=pi05` | Selects the π0.5 policy architecture. |
| `--policy.pretrained_path` | Loads the pretrained base model. |
| `--dataset.repo_id` | Defines the local dataset identifier. |
| `--dataset.root` | Specifies the training dataset location. |
| `--rename_map` | Maps the TienKung camera feature to the model's expected input. |
| `--policy.empty_cameras=2` | Configures two unused camera slots. |
| `--policy.train_expert_only=true` | Restricts training to the action expert. |
| `--policy.freeze_vision_encoder=true` | Freezes the vision encoder parameters. |
| `--policy.gradient_checkpointing=true` | Reduces activation memory usage. |
| `--policy.dtype=bfloat16` | Uses bfloat16 model precision. |
| `--policy.device=cuda` | Executes training on the NVIDIA GPU. |
| `--policy.push_to_hub=false` | Prevents uploading the policy to Hugging Face. |
| `--batch_size=1` | Uses one sample per training batch. |
| `--num_workers=0` | Loads data without additional worker processes. |
| `--steps=5000` | Performs 5000 training steps. |
| `--log_freq=100` | Reports training information every 100 steps. |
| `--save_checkpoint=true` | Enables checkpoint saving. |
| `--save_freq=2500` | Saves a checkpoint every 2500 steps. |
| `--output_dir` | Specifies the training output location. |

### 7.7 Monitor GPU utilization

Open another workstation terminal:

```bash
watch -n 1 nvidia-smi
```

This displays GPU utilization, memory usage and temperature during training.

Press `Ctrl+C` to stop monitoring.

### 7.8 Verify the training output

After training completes:

```bash
cd ~/YadanarModel/tienkung_runs/pi05_apple_baseline

ls -lh
```

Check the available checkpoints:

```bash
ls -lh checkpoints/
```

The final checkpoint used in this implementation is:

```text
checkpoints/005000/pretrained_model/
```

---

## 8. Model Checkpoint

The trained π0.5 checkpoint is stored at:

```text
/home/rric/YadanarModel/tienkung_runs/pi05_apple_baseline/checkpoints/005000/pretrained_model
```

### 8.1 Inspect the checkpoint

```bash
cd ~/YadanarModel/tienkung_runs/pi05_apple_baseline/checkpoints/005000/pretrained_model

ls -lh
```

Check the total size:

```bash
du -sh .
```

The original checkpoint is approximately 8.8 GiB.

### 8.2 Checkpoint structure

```text
pretrained_model/
├── config.json
├── model.safetensors
├── policy_preprocessor.json
├── policy_postprocessor.json
├── policy_preprocessor_step_3_normalizer_processor.safetensors
├── policy_postprocessor_step_0_unnormalizer_processor.safetensors
├── tokenizer/
│   ├── tokenizer.json
│   └── tokenizer_config.json
└── train_config.json
```

### 8.3 Checkpoint file explanations

| File | Purpose |
|---|---|
| `config.json` | Model architecture and policy configuration. |
| `model.safetensors` | Trained model weights. |
| `policy_preprocessor.json` | Observation preprocessing configuration. |
| `policy_postprocessor.json` | Action postprocessing configuration. |
| Normalizer processor weights | State normalization statistics. |
| Unnormalizer processor weights | Action denormalization statistics. |
| `tokenizer/` | Language instruction tokenization. |
| `train_config.json` | Original training configuration. |

The configuration files are available in the following repository directories:

- [Model configurations](configs/)
- [Training configuration](training/train_config.json)
- [Checkpoint storage information](training/checkpoint_info.txt)

The full checkpoint is not uploaded to GitHub due to its size.

Retrieve the complete pretrained model directory from the authorized company storage location when performing inference.

The model weights alone are insufficient to reproduce the original inference pipeline.

---

## 9. Simulation Rollout

**Machine: GPU workstation**

Unlike ACT, the π0.5 policy is loaded directly into the workstation's Conda environment.

The existing LeRobot Docker container is reused for TienKung simulation communication.

```mermaid
flowchart TD
    A[Isaac Sim Container] -->|Camera and Joint Feedback| B[LeRobot Docker Container]
    B --> C[PI05 Conda Environment]
    C -->|Predicted 13D Actions| B
    B --> A
```

### 9.1 Verify the existing simulation environment

Ensure the Isaac Sim environment and LeRobot Docker environment have already been configured using the shared TienKung setup.

Check the running Docker containers:

```bash
sudo docker ps
```

The simulation rollout implementation expects the following container names:

```text
ubt-sim
lerobot-tienkung
```

The Isaac Sim environment must be running with the TienKung manipulation scene.

The simulation communication uses ROS domain 146.

Do not connect simulation control scripts to the physical robot's ROS domain.

### 9.2 Install the PI05 rollout scripts

The π0.5 simulation scripts are provided in:

[Simulation source files](simulation/)

Copy them into the root of the existing TienKung-IL-LAB repository.

Assuming the handover repository has been cloned into `~/YadanarModel/TienKung-VLA`:

```bash
export HANDOVER="$HOME/YadanarModel/TienKung-VLA"

export PROJECT="$HOME/YadanarModel/TienKung-IL-LAB"
```

```bash
cp "$HANDOVER/PI05/simulation/run_pi05_sim_rollout.py" \
"$PROJECT/"
```

```bash
cp "$HANDOVER/PI05/simulation/run_pi05_batch_rollouts.py" \
"$PROJECT/"
```

The scripts are stored together at runtime because the batch rollout implementation imports the single rollout module.

The required simulation helper scripts should also be available in the runtime repository:

```bash
cp "$HANDOVER/shared/ubt_sim/teleoperation/control/prepare_apple_trial.sh" \
"$PROJECT/ubt_sim/teleoperation/control/"
```

```bash
cp "$HANDOVER/shared/ubt_sim/teleoperation/control/monitor_apple_trial.py" \
"$PROJECT/ubt_sim/teleoperation/control/"
```

Review existing local files before overwriting them.

These helper scripts prepare the simulation trial and monitor its outcome.

### 9.3 Activate the PI05 environment

```bash
conda activate tienkung-pi05

cd ~/YadanarModel/TienKung-IL-LAB
```

### 9.4 Verify the rollout configuration

```bash
grep -nE 'ROOT|MODEL|DATA|OUTPUT|FPS|DURATION' \
run_pi05_sim_rollout.py
```

The current configuration uses:

```python
FPS, DURATION = 15, 40
```

This specifies a target action frequency of 15 Hz and a simulation rollout duration of 40 seconds.

The script also defines the locations of the trained model, prepared dataset and rollout output directory.

Update these paths if the project is installed in a different location.

### 9.5 Perform an observation and inference check

```bash
python run_pi05_sim_rollout.py --check-only
```

The `--check-only` option loads the trained policy and performs a prediction using live simulation observations without sending predicted policy targets.

This verifies:

- Model checkpoint loading.
- Camera observation reception.
- Joint-state reception.
- Observation preprocessing.
- Policy prediction.
- Action postprocessing.

Use this command only with the isolated simulation environment.

### 9.6 Perform a complete simulation rollout

```bash
python run_pi05_sim_rollout.py
```

The rollout script performs the following operations:

1. Loads the trained π0.5 model.
2. Loads the saved preprocessing and postprocessing pipelines.
3. Initializes the TienKung simulator communication.
4. Prepares the apple pick-and-place trial.
5. Receives camera and robot joint observations.
6. Applies the language instruction.
7. Predicts action targets.
8. Sends the predicted actions to the simulated robot.
9. Monitors the manipulation outcome.
10. Saves trial information.

The model predicts 13-dimensional actions for the right arm and right hand.

### 9.7 Verify simulation results

The single rollout results are stored under:

```text
/home/rric/YadanarModel/tienkung_runs/pi05_apple_baseline/sim_trials/
```

Inspect the generated trial directories:

```bash
cd ~/YadanarModel/tienkung_runs/pi05_apple_baseline/sim_trials

ls -lt
```

Review the generated logs and task-monitoring information.

The model has demonstrated successful apple pick-and-place in simulation.

However, successful action prediction alone does not indicate successful manipulation. The actual grasping, lifting, release and placement outcome must also be evaluated.

---

## 10. Batch Simulation Evaluation

**Machine: GPU workstation — host Conda environment**

The batch rollout script was developed to evaluate the π0.5 model across multiple simulation trials without manually restarting the inference procedure for every trial.

### 10.1 Activate the environment

```bash
conda activate tienkung-pi05

cd ~/YadanarModel/TienKung-IL-LAB
```

### 10.2 Run the default batch evaluation

```bash
python run_pi05_batch_rollouts.py
```

The default number of trials is five.

### 10.3 Specify the number of trials

Run five trials:

```bash
python run_pi05_batch_rollouts.py 5
```

Run ten trials:

```bash
python run_pi05_batch_rollouts.py 10
```

Run twenty trials:

```bash
python run_pi05_batch_rollouts.py 20
```

The positional argument specifies the number of trials to execute.

### 10.4 Batch rollout configuration

The current batch rollout script uses:

```python
FPS = 15

DURATION = 40

RETREAT_DURATION = 3.0

MONITOR_TIMEOUT = DURATION + 25
```

| Parameter | Explanation |
|---|---|
| `FPS` | Target action execution frequency. |
| `DURATION` | Duration of each policy rollout. |
| `RETREAT_DURATION` | Duration allocated to the simulated retreat procedure. |
| `MONITOR_TIMEOUT` | Maximum task-monitoring duration. |

The resulting monitoring timeout is 65 seconds.

### 10.5 Evaluation criteria

Each simulation trial should be evaluated based on:

- Whether the robot reaches the apple.
- Whether the robot successfully grasps the apple.
- Whether the apple is lifted.
- Whether the apple is transported towards the plate.
- Whether the apple is released onto the plate.
- Whether the apple remains successfully placed.

Record the number of successful trials, unsuccessful trials and timeouts.

Different object placements and execution configurations can affect the results.

Only compare trials conducted under equivalent evaluation conditions.

---

## 11. Physical Robot Architecture

The physical deployment implementation uses the GPU workstation for π0.5 inference instead of running the model directly on the robot's onboard computers.

![PI05 Physical Robot Deployment Architecture](images/pi05_real_robot_architecture.png)

*Figure: Proposed π0.5 physical robot deployment architecture.*

### 11.1 Machine responsibilities

| Machine | Responsibility |
|---|---|
| Orin 1 | Acquires and transmits head-camera images. |
| x86 | Receives joint feedback and communicates with ROS 2 motor-control interfaces. |
| GPU workstation | Loads the π0.5 checkpoint and generates predicted actions. |
| Laptop | Provides remote access and network forwarding when necessary. |

The laptop does not perform model inference.

It is only required as a network intermediary when the GPU workstation cannot directly access the robot's network.

### 11.2 Physical deployment source files

```text
PI05/
├── real_robot/
│   ├── orin1/
│   │   └── image_server_ros2_tienkung.py
│   ├── x86/
│   │   ├── pi05_ros2_bridge.py
│   │   ├── real_reset.py
│   │   ├── inspect_arm_feedback.py
│   │   └── inspect_joint_limits.py
│   └── workstation/
│       └── run_pi05_real_rollout.py
└── configs/
    └── pi05_config_draft.json
```

### 11.3 Communication ports

The implementation uses three separate communication channels.

| Channel | Robot port | Workstation port |
|---|---:|---:|
| Camera images | 5558 | 15558 |
| Joint feedback | 5560 | 15560 |
| Action commands | 5559 | 15559 |

These ports are manually specified in the project source code and SSH forwarding configuration.

They are not fixed requirements of ROS 2 or π0.5.

### 11.4 Communication protocols

| Channel | ZeroMQ pattern |
|---|---|
| Camera | PUB/SUB |
| Joint feedback | PUB/SUB |
| Action commands | REQ/REP |

The camera and joint feedback channels continuously provide observations to the inference process.

The action channel is designed to transmit predicted actions and receive acknowledgments from the physical bridge.

---

## 12. Physical Robot Communication

The following network addresses were used during development.

### 12.1 Network addresses

| Machine | Wi-Fi / Tailscale address | Ethernet address |
|---|---|---|
| GPU workstation | 100.108.103.21 | — |
| x86 | 10.1.130.71 | 192.168.41.1 |
| Orin 1 | 10.1.95.18 | 192.168.41.2 |

The Wi-Fi addresses may change.

Verify the current addresses before establishing communication.

### 12.2 Camera server on Orin 1

Connect to Orin 1 from the laptop:

```bash
ssh nvidia@10.1.95.18
```

Navigate to the deployment directory:

```bash
cd ~/np_workspace/int_deploytest_kyi
```

The camera server source code is available here:

[image_server_ros2_tienkung.py](real_robot/orin1/image_server_ros2_tienkung.py)

Check whether the head-camera topic exists:

```bash
ros2 topic list | grep -Ei 'camera|image'
```

The camera server subscribes to:

```text
/ob_camera_head/color/image_raw/compressed
```

Check whether camera messages are being received:

```bash
ros2 topic hz /ob_camera_head/color/image_raw/compressed
```

Press `Ctrl+C` after inspecting the camera frequency.

Check whether port 5558 is already occupied:

```bash
ss -lntp | grep ':5558'
```

If the authorized camera server is not already running, start the existing implementation:

```bash
/usr/bin/python3.10 -u image_server_ros2_tienkung.py
```

The server receives ROS 2 camera observations and publishes JPEG frames through ZeroMQ TCP port 5558.

The published image dimensions are 640 × 360.

Keep the camera server terminal running during camera communication testing.

### 12.3 Forward the camera to the GPU workstation

The GPU workstation must receive the camera observations because π0.5 inference runs there.

When the laptop is connected to the robot network through Wi-Fi, run the following command on the laptop:

```bash
ssh -N -o ExitOnForwardFailure=yes \
-R 127.0.0.1:15558:10.1.95.18:5558 \
rric@100.108.103.21
```

This creates a listening port on the GPU workstation.

The resulting communication route is:

```text
Orin 1:5558
    ↓
Laptop network connection
    ↓
GPU Workstation:15558
```

The π0.5 inference process can receive camera observations through:

```text
tcp://127.0.0.1:15558
```

The Wi-Fi forwarding variant must be checked against the current network configuration.

The earlier Ethernet-based architecture used `192.168.41.2` instead of the Orin Wi-Fi address.

### 12.4 Inspect physical joint feedback

Connect to x86:

```bash
ssh ubuntu@10.1.130.71
```

Source the existing ROS 2 environment:

```bash
source /opt/ros/humble/setup.bash

source ~/ros2ws/install/setup.bash
```

Verify the ROS configuration:

```bash
echo "$ROS_DOMAIN_ID"

echo "$RMW_IMPLEMENTATION"
```

The physical robot uses ROS domain 0 and the FastDDS implementation.

Inspect the arm feedback:

```bash
timeout 8s ros2 topic echo /arm/status --once
```

Inspect the right-hand feedback:

```bash
timeout 8s ros2 topic echo /inspire_hand/state/right_hand --once
```

Inspect the head motor status:

```bash
timeout 8s ros2 topic echo /head/status --once
```

Inspect the right-hand error status:

```bash
timeout 8s ros2 topic echo /inspire_hand/error/right_hand --once
```

These commands are read-only diagnostics.

They do not send motor commands.

### 12.5 Joint-feedback forwarding architecture

The joint-feedback service is designed to publish feedback locally on x86 through port 5560.

The corresponding workstation endpoint is port 15560.

When the laptop is used as the intermediary, the communication pathway is:

```text
x86:5560
    ↓
Laptop:15660
    ↓
GPU Workstation:15560
```

For an independently running, authorized read-only feedback server, the forwarding pathway can be established using two laptop terminals.

Terminal 1:

```bash
ssh -N -o ExitOnForwardFailure=yes \
-L 127.0.0.1:15660:127.0.0.1:5560 \
ubuntu@10.1.130.71
```

This forwards the x86 feedback port to the laptop.

Terminal 2:

```bash
ssh -N -o ExitOnForwardFailure=yes \
-R 127.0.0.1:15558:10.1.95.18:5558 \
-R 127.0.0.1:15560:127.0.0.1:15660 \
rric@100.108.103.21
```

This makes both camera and joint feedback available to the GPU workstation.

If the camera-only tunnel from Section 12.3 is already running, close it before establishing another tunnel using the same workstation camera port.

Do not start or arm the combined physical deployment bridge solely to perform an observation check.

The current combined bridge requires an approved hardware configuration and an arming confirmation before it starts publishing feedback.

An independent read-only feedback service must therefore be available for routine joint observation diagnostics.

### 12.6 Check camera reception on the GPU workstation

Activate the π0.5 environment:

```bash
conda activate tienkung-pi05
```

Verify that the forwarded camera port exists:

```bash
ss -lnt | grep ':15558'
```

The presence of a listening port does not prove that camera frames are being received.

The following supplementary diagnostic can be used to verify actual frame reception without sending motor commands:

```bash
python - <<'PY'
import cv2
import zmq
import numpy as np

ctx = zmq.Context()

sock = ctx.socket(zmq.SUB)

sock.setsockopt(zmq.SUBSCRIBE, b"")
sock.setsockopt(zmq.CONFLATE, 1)
sock.setsockopt(zmq.RCVTIMEO, 5000)
sock.setsockopt(zmq.LINGER, 0)

sock.connect("tcp://127.0.0.1:15558")

try:
    data = sock.recv()

    frame = cv2.imdecode(
        np.frombuffer(data, dtype=np.uint8),
        cv2.IMREAD_COLOR
    )

    if frame is None:
        raise RuntimeError("Invalid camera frame")

    if frame.shape != (360, 640, 3):
        raise RuntimeError(
            f"Unexpected frame shape: {frame.shape}"
        )

    if not cv2.imwrite("test_pi05_camera.jpg", frame):
        raise RuntimeError("Failed to save image")

    print("CAMERA PASS")
    print("Image shape:", frame.shape)
    print("Saved: test_pi05_camera.jpg")

except zmq.Again:
    raise SystemExit("FAIL: Camera reception timed out")

finally:
    sock.close()
    ctx.term()
PY
```

Expected output:

```text
CAMERA PASS
Image shape: (360, 640, 3)
Saved: test_pi05_camera.jpg
```

This diagnostic verifies the camera transport to the workstation.

It does not establish that the trained model has consumed the observation correctly.

The original shared laptop camera-checking utility is also available under:

[Camera diagnostic utility](../shared/ubt_IL/scripts/deploy/camera/check_zmq_camera_orin1.py)

### 12.7 Action communication architecture

The physical action bridge is designed to receive predicted actions through x86 port 5559.

The workstation action endpoint is port 15559.

The intended pathway when using the laptop as an intermediary is:

```text
GPU Workstation:15559
    ↓
Laptop:15659
    ↓
x86:5559
    ↓
ROS 2 motor-control interfaces
```

Unlike camera and joint feedback, this communication channel can transmit commands that eventually affect physical robot movement.

The action endpoint is intentionally not required during read-only observation testing.

Physical action communication must only be enabled after the deployment implementation and hardware configuration have been approved.

### 12.8 Direct workstation communication

If the GPU workstation can directly access x86 and Orin 1, the laptop intermediary may be unnecessary.

Check network connectivity from the workstation:

```bash
ping -c 4 10.1.130.71

ping -c 4 10.1.95.18
```

Check SSH connectivity:

```bash
ssh -o ConnectTimeout=5 ubuntu@10.1.130.71
```

Exit the SSH session:

```bash
exit
```

Check Orin connectivity:

```bash
ssh -o ConnectTimeout=5 nvidia@10.1.95.18
```

A successful SSH connection indicates that a direct forwarding architecture may be possible.

This alternative architecture has not yet been validated during the project.

---

## 13. Physical Robot Deployment Implementation

The physical π0.5 deployment implementation is retained for further development.

Successful autonomous physical manipulation has not yet been validated.

### 13.1 Combined ROS 2 bridge

Source file:

[pi05_ros2_bridge.py](real_robot/x86/pi05_ros2_bridge.py)

The combined bridge is designed to run on the robot's x86 computer.

Its responsibilities include:

- Receiving ROS 2 arm and hand feedback.
- Constructing joint-feedback messages.
- Publishing feedback through ZeroMQ port 5560.
- Receiving action requests through ZeroMQ port 5559.
- Checking the configured joint limits.
- Checking feedback freshness.
- Checking reported motor faults.
- Monitoring communication and action timeouts.
- Translating accepted actions into physical robot commands.

The feedback and action sockets bind to the x86 localhost interface.

The bridge requires a separately approved physical hardware configuration.

### 13.2 Physical rollout script

Source file:

[run_pi05_real_rollout.py](real_robot/workstation/run_pi05_real_rollout.py)

This script is designed to run in the `tienkung-pi05` Conda environment on the GPU workstation.

It imports the policy-loading and inference implementation from:

```python
import run_pi05_sim_rollout as sim
```

Therefore, both scripts must be available in the same runtime Python import path.

The physical rollout script defines:

```python
FPS = 15

DURATION = 40

CAMERA = "tcp://127.0.0.1:15558"

STATUS = "tcp://127.0.0.1:15560"

ACTION = "tcp://127.0.0.1:15559"
```

The script receives camera and joint observations, performs π0.5 inference and prepares the predicted actions for communication with the physical bridge.

### 13.3 Observation processing

The physical inference implementation performs the following steps:

1. Receives a JPEG camera frame.
2. Decodes the image using OpenCV.
3. Verifies the expected image dimensions.
4. Receives robot joint feedback.
5. Verifies the arm motor IDs.
6. Checks reported arm motor faults.
7. Checks the reported feedback age.
8. Reorders the right-hand feedback.
9. Applies configured joint-state calibration.
10. Converts the camera image from BGR to RGB.
11. Constructs the camera and joint-state tensors.
12. Performs model inference.

The predicted actions are then reordered according to the physical joint mapping.

### 13.4 Physical hardware configuration

The configuration draft is available here:

[pi05_config_draft.json](configs/pi05_config_draft.json)

The configuration is intended to define parameters such as:

- Joint limits.
- State scaling and offsets.
- Action scaling and offsets.
- Maximum incremental joint movements.
- Maximum tracking errors.
- Arm speed and current settings.
- Hand transformations.
- Feedback freshness limits.
- Communication watchdog settings.
- Approved stopping and retreat procedures.

The current configuration is incomplete.

Do not rename the draft configuration to `approved_pi05.json` without completing the required hardware validation and receiving approval.

### 13.5 Physical reset procedure

Source file:

[real_reset.py](real_robot/x86/real_reset.py)

This script contains the candidate physical robot reset procedure.

Unlike the simulator reset script, this file can command physical robot motors.

The complete reset trajectory and motor configuration require additional review before reuse.

### 13.6 Physical inspection utilities

The following utilities are provided for continued hardware investigation:

- [Arm feedback inspection](real_robot/x86/inspect_arm_feedback.py)
- [Joint-limit inspection](real_robot/x86/inspect_joint_limits.py)

These utilities support investigation of the physical feedback and motor configuration.

Inspect their implementation before execution.

### 13.7 Physical deployment validation

The physical deployment work has demonstrated:

- Camera transmission from Orin 1.
- Reception of physical robot joint feedback.
- GPU-based π0.5 inference preview.
- Earlier dry-run action communication.

The earlier camera reception test measured approximately 10.58 FPS.

The earlier physical-observation inference preview produced 481 predictions over approximately 40 seconds, achieving approximately 12 Hz.

These measurements were obtained during separate development tests.

They do not represent a successfully completed autonomous physical manipulation rollout.

The current combined bridge and live physical execution implementation remain pending validation.

---

## 14. Troubleshooting

### 14.1 PI05 model cannot be imported

Verify the active environment:

```bash
conda activate tienkung-pi05

which python

python --version
```

Check the LeRobot version:

```bash
python -c "from importlib.metadata import version; print(version('lerobot'))"
```

Compare the installed dependencies against the environment reference files.

### 14.2 CUDA is unavailable

```bash
nvidia-smi
```

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

Verify the GPU driver and PyTorch installation.

### 14.3 Dataset cannot be found

Check the environment variables:

```bash
echo "$DATASET"

echo "$PI_DATASET"
```

Check the dataset directory:

```bash
ls -lh "$PI_DATASET"
```

If the processed dataset is unavailable, retrieve it from company storage or reproduce it using the shared ACT dataset preparation workflow.

### 14.4 Camera feature mismatch

Verify the feature mapping:

```text
observation.images.head
    ↓
observation.images.base_0_rgb
```

Check the training configuration and saved policy preprocessor configuration.

### 14.5 Model checkpoint cannot be found

```bash
ls -lh ~/YadanarModel/tienkung_runs/pi05_apple_baseline/checkpoints/005000/pretrained_model
```

Ensure that the complete checkpoint directory is available.

### 14.6 Simulation rollout cannot import the single rollout module

Ensure that the rollout files are located together in the runtime repository:

```text
TienKung-IL-LAB/
├── run_pi05_sim_rollout.py
├── run_pi05_batch_rollouts.py
└── run_pi05_real_rollout.py
```

The GitHub handover directory organizes the scripts by functionality, while the runtime installation must preserve their Python import dependencies.

### 14.7 Simulator communication fails

Check the running containers:

```bash
sudo docker ps
```

Verify that the expected Isaac Sim and LeRobot containers are running.

Check the simulation ROS domain and ensure that duplicate communication bridges are not running.

### 14.8 Physical camera reception fails

Check:

- Orin 1 network connectivity.
- ROS 2 head-camera topic availability.
- Camera server process.
- Port 5558 on Orin 1.
- SSH port forwarding.
- Port 15558 on the workstation.

Check actual frame reception rather than relying only on network connectivity.

### 14.9 SSH forwarding fails

Check whether the required listening port is already occupied:

```bash
ss -lntp
```

Verify the current robot IP addresses:

```bash
ip -br addr
```

Ensure another SSH forwarding session is not already using the same listening port.

### 14.10 Physical joint feedback is invalid

Inspect the joint-feedback topics, motor IDs, reported motor faults, feedback freshness and hand joint names.

Do not substitute missing or invalid feedback with arbitrary joint values for physical execution.

---

## 15. Current Limitations and Future Development

The π0.5 implementation has demonstrated apple pick-and-place in simulation using the existing TienKung demonstration dataset.

The physical deployment architecture has also been developed, and the observation and inference communication components have been tested separately.

However, further development is required before autonomous physical execution can be considered validated.

The remaining work includes:

- Validate the physical joint-state and action calibration.
- Verify the Inspire hand transformation.
- Confirm exclusive upper-body command ownership.
- Investigate previously observed motor faults.
- Validate camera and joint-feedback freshness.
- Complete the independent workstation observation diagnostic.
- Approve the physical hardware configuration.
- Validate communication-loss and watchdog behavior.
- Validate the physical reset and retreat procedures.
- Introduce suitable collision and movement safety protections.
- Perform supervised physical manipulation testing.
- Evaluate successful physical pick-and-place performance.

The physical robot execution procedure must only be enabled after approval by the responsible robotics engineer.

The existing source files are provided as a foundation for continued development rather than a production-ready physical deployment system.
