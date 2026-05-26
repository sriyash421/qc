# RoboTwin Put Object Cabinet + QC

This is the QC workflow for RoboTwin `put_object_cabinet` using the existing QC/FQL algorithm code. The integration code only handles RoboTwin collection, HDF5 loading, visualization, normalized action boundaries, and W&B logging. QC's existing action chunking and flow implementation in `agents/acfql.py` are left unchanged.

References:

- RoboTwin install: https://robotwin-platform.github.io/doc/usage/robotwin-install.html
- RoboTwin data collection: https://robotwin-platform.github.io/doc/usage/collect-data.html
- RoboTwin configuration: https://robotwin-platform.github.io/doc/usage/configurations.html
- Task page: https://robotwin-platform.github.io/doc/tasks/put_object_cabinet.html

## Default Setup

Use RoboTwin task `put_object_cabinet` and default embodiment `[franka-panda, franka-panda, 0.8]`. RoboTwin reports a higher data-generation success rate for this task with Franka-Panda than Aloha-AgileX. Use `aloha-agilex` only if you specifically need the canonical Aloha bimanual action layout.

Install RoboTwin into QC's existing `.venv`:

```bash
cd /home/sriyash/Projects/qc
source .venv/bin/activate
git clone https://github.com/RoboTwin-Platform/RoboTwin.git
cd RoboTwin
bash script/_install.sh
bash script/_download_assets.sh
```

If cuRobo fails to build, make PyTorch match the CUDA toolkit used by `nvcc`, then rebuild `RoboTwin/envs/curobo` in the same `.venv`.

## Low-Randomization Config

Create `RoboTwin/task_config/idql_lowrand.yml` from `demo_clean` or with RoboTwin's helper:

```bash
cd /home/sriyash/Projects/qc/RoboTwin
bash task_config/create_task_config.sh idql_lowrand
```

Use this baseline:

```yaml
render_freq: 0
episode_num: 50
use_seed: false
save_freq: 15
embodiment:
  - franka-panda
  - franka-panda
  - 0.8
language_num: 100
domain_randomization:
  random_background: false
  cluttered_table: false
  clean_background_rate: 1.0
  random_head_camera_dis: 0
  random_table_height: 0.0
  random_light: false
  crazy_random_light_rate: 0.0
  random_embodiment: false
camera:
  head_camera_type: D435
  wrist_camera_type: D435
  collect_head_camera: true
  collect_wrist_camera: true
data_type:
  rgb: true
  third_view: false
  depth: false
  pointcloud: false
  observer: false
  endpose: true
  qpos: true
  mesh_segmentation: false
  actor_segmentation: false
pcd_down_sample_num: 1024
pcd_crop: true
save_path: ./data
clear_cache_freq: 5
collect_data: true
eval_video_log: true
```

For a smoke test, set `episode_num: 2` first.

## Collect Data

From QC:

```bash
cd /home/sriyash/Projects/qc
source .venv/bin/activate
scripts/collect_robotwin_data.sh put_object_cabinet idql_lowrand 0
```

Expected RoboTwin output:

```text
RoboTwin/data/put_object_cabinet/idql_lowrand/
```

## Visualize Data

```bash
python scripts/visualize_robotwin_data.py \
  --data_path /home/sriyash/Projects/qc/RoboTwin/data/put_object_cabinet/idql_lowrand \
  --camera_names=head,left,right \
  --episode_index 0 \
  --image_size 128 \
  --output_dir robotwin_viz \
  --log_wandb \
  --project_name qc_robotwin
```

The visualizer decodes RoboTwin HDF5 byte-stream images with OpenCV, concatenates selected cameras channel-wise for QC, writes an MP4 preview, and optionally logs metrics/video to W&B.

## Data Loader

The loader lives in `envs/robotwin_utils.py`. It returns QC-style datasets with:

- `observations`, `next_observations`: RGB image tensors, with selected cameras concatenated on the channel axis.
- `actions`: min/max normalized to `[-1, 1]` for QC policy training and evaluation.
- `rewards`, `masks`, `terminals`: QC transition fields.

For QC action chunking, no special RoboTwin code is needed. `utils.datasets.Dataset.sample_sequence(...)` already creates `(batch, horizon_length, action_dim)` action chunks, and `agents/acfql.py` flattens them when `agent.action_chunking=True`.

## Offline Training

Run offline QC on the converted RoboTwin HDF5 dataset:

```bash
python main.py \
  --run_group=robotwin_put_object_cabinet \
  --env_name=robotwin-put_object_cabinet \
  --robotwin_data_path=/home/sriyash/Projects/qc/RoboTwin/data/put_object_cabinet/idql_lowrand \
  --robotwin_root=/home/sriyash/Projects/qc/RoboTwin \
  --robotwin_task_config=idql_lowrand \
  --robotwin_camera_names=head,left,right \
  --robotwin_image_size=128 \
  --horizon_length=5 \
  --offline_steps=100000 \
  --online_steps=0 \
  --eval_interval=0 \
  --video_episodes=0 \
  --agent.encoder=resnet10_pretrained \
  --agent.freeze_pretrained_encoder=True \
  --agent.actor_type=best-of-n \
  --agent.actor_num_samples=32 --horizon_length=8 --sparse
```

Use `--eval_interval=0` for quick offline smoke tests. Set `--eval_interval` and `--video_episodes` when RoboTwin is installed and you want in-loop simulator evaluation.

## Evaluation and Online Fine-Tuning

QC creates a Gymnasium-style RoboTwin environment directly from `--robotwin_root` and `--robotwin_task_config`. Actions stay normalized to `[-1, 1]` inside QC; `envs.robotwin_utils.NormalizedActionWrapper` unnormalizes them before calling RoboTwin `take_action(..., action_type="qpos")`.

```bash
python main.py \
  --run_group=robotwin_put_object_cabinet \
  --env_name=robotwin-put_object_cabinet \
  --robotwin_data_path=/home/sriyash/Projects/qc/RoboTwin/data/put_object_cabinet/idql_lowrand \
  --robotwin_root=/home/sriyash/Projects/qc/RoboTwin \
  --robotwin_task_config=idql_lowrand \
  --robotwin_camera_names=head,left,right \
  --robotwin_image_size=128 \
  --horizon_length=5 \
  --offline_steps=50000 \
  --online_steps=50000 \
  --eval_interval=5000 \
  --video_episodes=5 \
  --agent.encoder=resnet10_pretrained \
  --agent.freeze_pretrained_encoder=False --horizon_length=8 --sparse
```

Evaluation videos are logged to W&B as `eval/video` when `--video_episodes > 0`.

For checkpoint-only evaluation without entering the online training loop:

```bash
python scripts/eval_robotwin_policy.py \
  --checkpoint_path exp/qc/robotwin_put_object_cabinet/robotwin-put_object_cabinet/<run>/params_<step>.pkl \
  --env_name=robotwin-put_object_cabinet \
  --robotwin_data_path=/home/sriyash/Projects/qc/RoboTwin/data/put_object_cabinet/idql_lowrand \
  --robotwin_root=/home/sriyash/Projects/qc/RoboTwin \
  --robotwin_task_config=idql_lowrand \
  --robotwin_camera_names=head,left,right \
  --robotwin_image_size=128 \
  --horizon_length=5 \
  --eval_episodes=20 \
  --video_episodes=3 \
  --agent.encoder=resnet10_pretrained \
  --agent.freeze_pretrained_encoder=False \
  --log_wandb=True \
  --project_name=qc_robotwin
```

The live RoboTwin env emits observations with the same shape as the dataset loader. With `--robotwin_camera_names=head,left,right --robotwin_image_size=128`, that is `uint8[128, 128, 9]` where the three RGB cameras are concatenated on the channel axis. `--agent.encoder=resnet10_pretrained` splits those channels into RGB views, runs a shared ResNet-10 initialized from SERL's ImageNet-1K weights cached at `~/.serl/resnet10_params.pkl`, and concatenates the view embeddings. Use `--agent.freeze_pretrained_encoder=True` to stop gradients through the ResNet backbone and train only the downstream projection and policy/value heads. Scalar `info` entries, including nested scalar entries, are logged to W&B by `main.py` and `main_online.py`.

## Smoke Tests

1. Collect `episode_num: 2` RoboTwin episodes.
2. Run `scripts/visualize_robotwin_data.py` and inspect the MP4.
3. Run the local integration tests:

```bash
python test_robotwin.py
```

4. Run `main.py` with `--offline_steps=10 --online_steps=0 --eval_interval=0` and confirm finite losses.
5. Add `--eval_interval=10 --video_episodes=1` and confirm W&B evaluation videos.
