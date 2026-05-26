#! /usr/bin/env python
import os
import time

import jax
import numpy as np
import wandb
from absl import app, flags
from ml_collections import config_flags

from agents import agents
from envs.env_utils import make_env_and_datasets
from evaluation import evaluate
from log_utils import get_wandb_video
from utils.flax_utils import restore_agent_with_file


FLAGS = flags.FLAGS

flags.DEFINE_integer('seed', 0, 'Random seed.')
flags.DEFINE_string('env_name', 'robotwin-put_object_cabinet', 'RoboTwin environment name.')
flags.DEFINE_string('checkpoint_path', None, 'Path to params_*.pkl checkpoint.')
flags.DEFINE_string('robotwin_data_path', None, 'RoboTwin HDF5 file or dataset directory used for action bounds.')
flags.DEFINE_string('robotwin_task_config', 'idql_lowrand', 'RoboTwin task_config YAML name.')
flags.DEFINE_string('robotwin_root', 'RoboTwin', 'Path to the RoboTwin checkout.')
flags.DEFINE_list('robotwin_image_keys', None, 'Optional comma-separated RoboTwin HDF5 image keys.')
flags.DEFINE_list('robotwin_camera_names', None, 'Optional comma-separated camera name filters, e.g. head,left,right.')
flags.DEFINE_string('robotwin_action_key', None, 'Optional RoboTwin HDF5 action key override.')
flags.DEFINE_string('robotwin_reward_key', None, 'Optional RoboTwin HDF5 reward key override.')
flags.DEFINE_string('robotwin_success_key', None, 'Optional RoboTwin HDF5 success key override.')
flags.DEFINE_integer('robotwin_image_size', 128, 'Square image size for RoboTwin observations.')
flags.DEFINE_integer('robotwin_limit_episodes', None, 'Optional cap on RoboTwin HDF5 episodes loaded.')
flags.DEFINE_integer('horizon_length', 5, 'Action chunking length.')
flags.DEFINE_integer('eval_episodes', 20, 'Number of evaluation episodes.')
flags.DEFINE_integer('video_episodes', 3, 'Number of video episodes.')
flags.DEFINE_integer('video_frame_skip', 3, 'Frame skip for videos.')
flags.DEFINE_bool('log_wandb', True, 'Log metrics and videos to W&B.')
flags.DEFINE_string('project_name', 'qc_robotwin', 'W&B project name.')
flags.DEFINE_string('run_name', None, 'Optional W&B run name.')
config_flags.DEFINE_config_file('agent', 'agents/acfql.py', lock_config=False)

flags.mark_flag_as_required('checkpoint_path')
flags.mark_flag_as_required('robotwin_data_path')


def main(_):
    config = FLAGS.agent
    config['horizon_length'] = FLAGS.horizon_length

    env, eval_env, train_dataset, _ = make_env_and_datasets(
        FLAGS.env_name,
        robotwin_data_path=FLAGS.robotwin_data_path,
        robotwin_task_config=FLAGS.robotwin_task_config,
        robotwin_root=FLAGS.robotwin_root,
        robotwin_image_keys=FLAGS.robotwin_image_keys,
        robotwin_camera_names=FLAGS.robotwin_camera_names,
        robotwin_action_key=FLAGS.robotwin_action_key,
        robotwin_reward_key=FLAGS.robotwin_reward_key,
        robotwin_success_key=FLAGS.robotwin_success_key,
        robotwin_image_size=FLAGS.robotwin_image_size,
        robotwin_limit_episodes=FLAGS.robotwin_limit_episodes,
    )
    del env

    example_batch = train_dataset.sample(())
    agent = agents[config['agent_name']].create(
        FLAGS.seed,
        example_batch['observations'],
        example_batch['actions'],
        config,
    )
    agent = restore_agent_with_file(agent, FLAGS.checkpoint_path)

    run = None
    if FLAGS.log_wandb:
        run = wandb.init(
            project=FLAGS.project_name,
            name=FLAGS.run_name or f'robotwin_eval_{int(time.time())}',
            config={
                'checkpoint_path': FLAGS.checkpoint_path,
                'robotwin_data_path': FLAGS.robotwin_data_path,
                'env_name': FLAGS.env_name,
                'horizon_length': FLAGS.horizon_length,
                'eval_episodes': FLAGS.eval_episodes,
                'video_episodes': FLAGS.video_episodes,
            },
        )
        if hasattr(eval_env, 'robotwin_metadata'):
            for key, value in eval_env.robotwin_metadata.items():
                wandb.run.summary[f'robotwin/{key}'] = np.asarray(value).tolist()

    eval_info, _, eval_renders = evaluate(
        agent=agent,
        env=eval_env,
        action_dim=example_batch['actions'].shape[-1],
        num_eval_episodes=FLAGS.eval_episodes,
        num_video_episodes=FLAGS.video_episodes,
        video_frame_skip=FLAGS.video_frame_skip,
    )
    if eval_renders:
        eval_info['video'] = get_wandb_video(eval_renders, fps=15)

    print({key: value for key, value in eval_info.items() if key != 'video'})
    if run is not None:
        wandb.log({f'eval/{key}': value for key, value in eval_info.items()})
        run.finish()


if __name__ == '__main__':
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
    app.run(main)
