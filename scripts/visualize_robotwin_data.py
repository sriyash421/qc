#! /usr/bin/env python
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import wandb
from absl import app, flags

from envs.robotwin_utils import find_hdf5_files, load_robotwin_episode, make_camera_grid, resolve_robotwin_keys

FLAGS = flags.FLAGS
flags.DEFINE_string('data_path', None, 'RoboTwin HDF5 file or directory.')
flags.DEFINE_string('output_dir', 'robotwin_viz', 'Directory for rendered previews.')
flags.DEFINE_integer('episode_index', 0, 'Episode index when data_path is a directory.')
flags.DEFINE_integer('image_size', 128, 'Optional square resize for each camera.')
flags.DEFINE_integer('fps', 20, 'Output video FPS.')
flags.DEFINE_bool('log_wandb', False, 'Log trajectory summary and video to W&B.')
flags.DEFINE_string('project_name', 'qc_robotwin', 'W&B project name.')
flags.DEFINE_string('run_name', None, 'Optional W&B run name.')
flags.DEFINE_list('image_keys', None, 'Comma-separated HDF5 image keys to visualize.')
flags.DEFINE_list('camera_names', None, 'Comma-separated camera name filters, e.g. head,left,right.')
flags.DEFINE_string('action_key', None, 'HDF5 action key override.')
flags.DEFINE_string('reward_key', None, 'HDF5 reward key override.')
flags.DEFINE_string('success_key', None, 'HDF5 success key override.')
flags.mark_flag_as_required('data_path')


def _stats(array):
    return {
        'shape': list(array.shape),
        'mean': float(np.mean(array)),
        'std': float(np.std(array)),
        'min': float(np.min(array)),
        'max': float(np.max(array)),
    }


def _prepare_video_frame(frame):
    return frame[..., ::-1]


def main(_):
    files = find_hdf5_files(FLAGS.data_path)
    if not files:
        raise FileNotFoundError(f'No HDF5 files found under {FLAGS.data_path}.')
    if FLAGS.episode_index >= len(files):
        raise IndexError(f'episode_index={FLAGS.episode_index} but only found {len(files)} files.')

    hdf5_path = files[FLAGS.episode_index]
    output_dir = Path(FLAGS.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    resolved = resolve_robotwin_keys(
        str(hdf5_path),
        image_keys=FLAGS.image_keys,
        camera_names=FLAGS.camera_names,
        action_key=FLAGS.action_key,
        reward_key=FLAGS.reward_key,
        success_key=FLAGS.success_key,
    )
    print(json.dumps({'file': str(hdf5_path), **resolved}, indent=2, default=str))

    episode = load_robotwin_episode(
        str(hdf5_path),
        image_keys=FLAGS.image_keys,
        camera_names=FLAGS.camera_names,
        action_key=FLAGS.action_key,
        reward_key=FLAGS.reward_key,
        success_key=FLAGS.success_key,
        image_size=FLAGS.image_size,
    )
    num_cameras = len(resolved['image_keys'])
    frames = [
        _prepare_video_frame(make_camera_grid(episode['observations'], i, num_cameras=num_cameras))
        for i in range(len(episode['actions']))
    ]
    video_path = output_dir / f'{hdf5_path.stem}_cameras.mp4'
    imageio.mimsave(video_path, frames, fps=FLAGS.fps, macro_block_size=1)

    metrics = {
        'transitions': int(len(episode['actions'])),
        'return': float(np.sum(episode['rewards'])),
        'terminal_reward': float(episode['rewards'][-1]),
        'action': _stats(episode['actions']),
        'observation': {'shape': list(episode['observations'].shape)},
    }
    summary_path = output_dir / f'{hdf5_path.stem}_summary.json'
    summary_path.write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    print(json.dumps({'video': str(video_path), 'summary': str(summary_path), **metrics}, indent=2))

    if FLAGS.log_wandb:
        wandb.init(project=FLAGS.project_name, name=FLAGS.run_name)
        wandb.config.update({
            'data_path': FLAGS.data_path,
            'hdf5_path': str(hdf5_path),
            'image_keys': list(resolved['image_keys']),
            'camera_names': FLAGS.camera_names,
            'action_key': resolved['action_key'],
            'reward_key': resolved['reward_key'],
            'success_key': resolved['success_key'],
        })
        wandb.log({
            'data/transitions': metrics['transitions'],
            'data/return': metrics['return'],
            'data/terminal_reward': metrics['terminal_reward'],
            'data/action_mean': metrics['action']['mean'],
            'data/action_std': metrics['action']['std'],
            'data/video': wandb.Video(str(video_path), fps=FLAGS.fps, format='mp4'),
        })


if __name__ == '__main__':
    app.run(main)
