#! /usr/bin/env python
import json
import sys
from datetime import datetime
from pathlib import Path

import cv2
import gymnasium as gym
import h5py
import imageio.v2 as imageio
import jax
import numpy as np
from gymnasium import spaces

import agents.acfql as acfql
import envs.robotwin_utils as robotwin_utils
from agents.acfql import ACFQLAgent, get_config
from evaluation import evaluate
from log_utils import CsvLogger, get_wandb_video
from envs.env_utils import make_env_and_datasets
from envs.robotwin_utils import (
    NormalizedActionWrapper,
    RoboTwinGymEnv,
    _install_robotwin_alias,
    find_hdf5_files,
    load_robotwin_dataset,
    load_robotwin_episode,
    make_camera_grid,
    minmax_normalize_actions,
    resolve_robotwin_keys,
    unnormalize_actions,
)


class FakeWandb:
    def __init__(self):
        self.records = []

    def log(self, data, step=None):
        self.records.append((dict(data), step))


def _encoded_rgb(color, size=12):
    image = np.zeros((size, size, 3), dtype=np.uint8)
    image[..., :] = np.asarray(color, dtype=np.uint8)
    ok, encoded = cv2.imencode('.jpg', cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    assert ok
    return encoded.reshape(-1)


def _write_episode(path: Path, horizon=6, action_offset=0.0, action_dim=4):
    colors = {
        'head_camera': (255, 0, 0),
        'left_camera': (0, 255, 0),
        'right_camera': (0, 0, 255),
    }
    with h5py.File(path, 'w') as handle:
        for name, color in colors.items():
            variable = h5py.vlen_dtype(np.dtype('uint8'))
            dataset = handle.create_dataset(f'observations/{name}/rgb', shape=(horizon,), dtype=variable)
            for i in range(horizon):
                dataset[i] = _encoded_rgb(np.asarray(color) + i)
        actions = np.linspace(-2.0, 2.0, horizon * action_dim, dtype=np.float32).reshape(horizon, action_dim)
        handle.create_dataset('joint_action/vector', data=actions + action_offset)
        handle.create_dataset('success', data=np.asarray([0] * (horizon - 1) + [1], dtype=np.float32))
        handle.create_dataset('rewards', data=np.linspace(0.0, 1.0, horizon, dtype=np.float32))


class RecordingEnv(gym.Env):
    def __init__(self):
        self.observation_space = spaces.Box(0, 255, shape=(8, 8, 9), dtype=np.uint8)
        self.action_space = spaces.Box(-10.0, 10.0, shape=(4,), dtype=np.float32)
        self.last_action = None

    def reset(self, *, seed=None, options=None):
        return np.zeros(self.observation_space.shape, dtype=np.uint8), {}

    def step(self, action):
        self.last_action = np.asarray(action, dtype=np.float32)
        observation = np.ones(self.observation_space.shape, dtype=np.uint8)
        return observation, 1.0, True, False, {'success': 1.0, 'nested': {'metric': 2.0}}

    def render(self):
        return np.zeros((8, 8, 3), dtype=np.uint8)


class ChunkEvalEnv(gym.Env):
    def __init__(self):
        self.observation_space = spaces.Box(0, 255, shape=(8, 8, 9), dtype=np.uint8)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
        self.step_count = 0
        self.actions = []

    def reset(self, *, seed=None, options=None):
        self.step_count = 0
        self.actions = []
        return np.zeros(self.observation_space.shape, dtype=np.uint8), {'reset_seed': seed or 0}

    def step(self, action):
        self.actions.append(np.asarray(action, dtype=np.float32))
        self.step_count += 1
        observation = np.full(self.observation_space.shape, self.step_count, dtype=np.uint8)
        terminated = self.step_count >= 3
        info = {
            'success': float(terminated),
            'episode': {'return': float(self.step_count), 'length': self.step_count} if terminated else {},
        }
        return observation, 1.0, terminated, False, info

    def render(self):
        return np.full((8, 8, 3), self.step_count * 40, dtype=np.uint8)


class ChunkAgent:
    def __init__(self, action_dim=4, horizon=2):
        self.action_dim = action_dim
        self.horizon = horizon
        self.calls = 0

    def sample_actions(self, observations, rng=None):
        del observations, rng
        self.calls += 1
        action = np.linspace(-0.5, 0.5, self.action_dim * self.horizon, dtype=np.float32)
        return action


def test_find_and_resolve_keys(tmpdir: Path):
    episode_path = tmpdir / 'episode_0.hdf5'
    _write_episode(episode_path)

    files = find_hdf5_files(str(tmpdir))
    assert files == [episode_path]

    resolved = resolve_robotwin_keys(str(episode_path), camera_names=['head', 'left', 'right'])
    assert len(resolved['image_keys']) == 3
    assert resolved['action_key'] == 'joint_action/vector'
    assert resolved['reward_key'] == 'rewards'
    assert resolved['success_key'] == 'success'


def test_load_episode_and_camera_grid(tmpdir: Path):
    episode_path = tmpdir / 'episode_0.hdf5'
    _write_episode(episode_path)

    episode = load_robotwin_episode(str(episode_path), camera_names=['head', 'left', 'right'], image_size=8)
    assert episode['observations'].shape == (5, 8, 8, 9)
    assert episode['next_observations'].shape == (5, 8, 8, 9)
    assert episode['actions'].shape == (5, 4)
    assert episode['rewards'].shape == (5,)
    assert episode['terminals'][-1] == 1.0

    grid = make_camera_grid(episode['observations'], 0, num_cameras=3)
    assert grid.shape == (8, 24, 3)


def test_dataset_normalization_and_action_chunks(tmpdir: Path):
    _write_episode(tmpdir / 'episode_0.hdf5', action_offset=0.0)
    _write_episode(tmpdir / 'episode_1.hdf5', action_offset=4.0)

    dataset, metadata = load_robotwin_dataset(str(tmpdir), camera_names=['head', 'left', 'right'], image_size=8)
    assert dataset['observations'].shape == (10, 8, 8, 9)
    assert dataset['actions'].shape == (10, 4)
    assert np.max(dataset['actions']) <= 1.0
    assert np.min(dataset['actions']) >= -1.0
    assert metadata['observation_shape'].tolist() == [8, 8, 9]
    assert metadata['action_shape'].tolist() == [4]

    batch = dataset.sample_sequence(3, sequence_length=4, discount=0.99)
    assert batch['actions'].shape == (3, 4, 4)
    assert batch['full_observations'].shape == (3, 8, 8, 4, 9)
    assert batch['valid'].shape == (3, 4)


def test_minmax_roundtrip_and_wrapper(_tmpdir: Path):
    raw_actions = np.asarray([[-2.0, 0.0], [2.0, 10.0]], dtype=np.float32)
    normalized, action_min, action_max = minmax_normalize_actions(raw_actions)
    recovered = unnormalize_actions(normalized, action_min, action_max)
    assert np.allclose(recovered, raw_actions)

    env = RecordingEnv()
    wrapper = NormalizedActionWrapper(env, np.asarray([-2, -1, 0, 1]), np.asarray([2, 1, 4, 5]))
    wrapper.step(np.asarray([-1.0, 0.0, 1.0, 0.5], dtype=np.float32))
    assert np.allclose(env.last_action, np.asarray([-2.0, 0.0, 4.0, 4.0], dtype=np.float32))


def test_camera_grid_video_summary(tmpdir: Path):
    _write_episode(tmpdir / 'episode_0.hdf5')
    episode = load_robotwin_episode(str(tmpdir / 'episode_0.hdf5'), camera_names=['head', 'left', 'right'], image_size=8)
    frame = make_camera_grid(episode['observations'], 0, num_cameras=3)
    assert frame.shape == (8, 24, 3)

    video_path = tmpdir / 'preview.mp4'
    imageio.mimsave(video_path, [frame, frame], fps=2, macro_block_size=1)
    summary_path = tmpdir / 'summary.json'
    summary_path.write_text(json.dumps({'frames': 2}), encoding='utf-8')
    assert video_path.exists()
    assert json.loads(summary_path.read_text(encoding='utf-8'))['frames'] == 2


def test_robotwin_imports_are_relative(_tmpdir: Path):
    root = Path(__file__).resolve().parent / 'RoboTwin' / 'envs'
    files = [
        root / 'utils' / 'get_camera_config.py',
        root / 'robot' / 'planner.py',
        root / 'robot' / 'robot.py',
    ]
    for path in files:
        source = path.read_text(encoding='utf-8')
        assert 'from envs.' not in source
        assert 'import envs.' not in source


def test_robotwin_alias_does_not_shadow_qc_envs(_tmpdir: Path):
    sys.modules.pop('robotwin_envs', None)
    sys.modules.pop('envs._GLOBAL_CONFIGS', None)
    package_name = _install_robotwin_alias(Path(__file__).resolve().parent / 'RoboTwin')
    assert package_name == 'robotwin_envs'
    assert 'robotwin_envs' in sys.modules
    assert 'envs._GLOBAL_CONFIGS' not in sys.modules


def test_robotwin_env_creation_matches_main(_tmpdir: Path):
    robotwin_root = Path(__file__).resolve().parent / 'RoboTwin'
    data_path = robotwin_root / 'data' / 'put_object_cabinet' / 'idql_lowrand'
    assert data_path.exists(), f'Missing RoboTwin dataset: {data_path}'
    env, eval_env, train_dataset, val_dataset = make_env_and_datasets(
        'robotwin-put_object_cabinet',
        robotwin_data_path=str(data_path),
        robotwin_root=str(robotwin_root),
        robotwin_task_config='idql_lowrand',
        robotwin_camera_names=['head', 'left', 'right'],
        robotwin_image_size=128,
    )

    assert val_dataset is None
    assert train_dataset.size > 0
    assert env.observation_space.shape == (128, 128, 9)
    assert eval_env.observation_space.shape == (128, 128, 9)
    assert len(env.action_space.shape) == 1
    assert np.allclose(env.action_space.low, -1.0)
    assert np.allclose(env.action_space.high, 1.0)
    assert env.robotwin_metadata['action_shape'].tolist() == list(env.action_space.shape)


def test_acfql_one_offline_update_on_robotwin_batch(tmpdir: Path):
    _write_episode(tmpdir / 'episode_0.hdf5', horizon=8, action_dim=16)
    dataset, _metadata = load_robotwin_dataset(str(tmpdir), camera_names=['head', 'left', 'right'], image_size=8)
    batch = dataset.sample_sequence(2, sequence_length=5, discount=0.99)
    example = dataset.sample(())

    config = get_config()
    config.encoder = 'resnet10_pretrained'
    config.resnet10_public_weights = False
    config.freeze_pretrained_encoder = True
    config.horizon_length = 5
    config.batch_size = 2
    config.actor_hidden_dims = (32, 32)
    config.value_hidden_dims = (32, 32)
    config.num_qs = 2
    config.flow_steps = 1
    config.actor_type = 'best-of-n'
    config.actor_num_samples = 2
    config.layer_norm = False
    config.actor_layer_norm = False
    config.image_aug_padding = 2
    config.image_aug_prob = 1.0

    original_loader = acfql.load_resnet10_params
    acfql.load_resnet10_params = lambda params, public=True: params
    try:
        agent = ACFQLAgent.create(
            seed=0,
            ex_observations=example['observations'],
            ex_actions=example['actions'],
            config=config,
        )
        assert list(agent.config['ob_dims']) == [8, 8, 9]
        sampled_actions = agent.sample_actions(batch['next_observations'][..., -1, :], rng=jax.random.PRNGKey(1))
        assert sampled_actions.shape == (2, 80)
        agent, info = agent.update(batch)
    finally:
        acfql.load_resnet10_params = original_loader

    assert agent.network.step == 2
    assert 'actor/actor_loss' in info
    assert 'critic/critic_loss' in info
    info_values = jax.device_get(info)
    assert np.isfinite(float(info_values['actor/actor_loss']))
    assert np.isfinite(float(info_values['critic/critic_loss']))


def evaluate_for_test(agent, env, action_dim, max_steps=100, video_frame_skip=1):
    actor_fn = evaluate.__globals__['supply_rng'](
        agent.sample_actions,
        rng=jax.random.PRNGKey(np.random.randint(0, 2**32)),
    )
    observation, _info = env.reset()
    action_queue = []
    render = []
    done = False
    step = 0
    info = {}
    while not done and step < max_steps:
        action = actor_fn(observations=observation)
        if len(action_queue) == 0:
            for chunk_action in np.asarray(action).reshape(-1, action_dim):
                action_queue.append(chunk_action)
        action = action_queue.pop(0)
        observation, _reward, terminated, truncated, info = env.step(np.clip(action, -1, 1))
        done = terminated or truncated
        step += 1
        if step % video_frame_skip == 0 or done or step == max_steps:
            render.append(env.render().copy())
    return {'success': float(info.get('success', 0.0)), 'steps': step}, np.asarray(render)


def test_robotwin_put_object_cabinet_eval_path_matches_main(tmpdir: Path):
    robotwin_root = Path(__file__).resolve().parent / 'RoboTwin'
    data_path = robotwin_root / 'data' / 'put_object_cabinet' / 'idql_lowrand'
    assert data_path.exists(), f'Missing RoboTwin dataset: {data_path}'

    _env, eval_env, train_dataset, val_dataset = make_env_and_datasets(
        'robotwin-put_object_cabinet',
        robotwin_data_path=str(data_path),
        robotwin_root=str(robotwin_root),
        robotwin_task_config='idql_lowrand',
        robotwin_camera_names=['head', 'left', 'right'],
        robotwin_image_size=128,
    )
    assert val_dataset is None
    assert train_dataset.size > 0

    eval_info, render = evaluate_for_test(
        agent=ChunkAgent(action_dim=eval_env.action_space.shape[0], horizon=2),
        env=eval_env,
        max_steps=100,
        video_frame_skip=1,
        action_dim=eval_env.action_space.shape[0],
    )

    assert 'success' in eval_info
    assert eval_info['steps'] <= 100
    assert render.shape[-3:] == (128, 128, 3)
    video_path = tmpdir / 'robotwin_put_object_cabinet_eval.mp4'
    imageio.mimsave(video_path, list(render), fps=10, macro_block_size=1)
    assert video_path.exists()


def test_evaluate_action_chunking_and_video_generation(_tmpdir: Path):
    env = ChunkEvalEnv()
    agent = ChunkAgent(action_dim=4, horizon=2)

    eval_info, trajs, renders = evaluate(
        agent=agent,
        env=env,
        num_eval_episodes=1,
        num_video_episodes=1,
        video_frame_skip=1,
        action_dim=4,
    )

    assert len(trajs) == 1
    assert len(renders) == 1
    assert renders[0].shape == (3, 8, 8, 3)
    assert eval_info['success'] == 1.0
    assert eval_info['episode.return'] == 3.0
    assert agent.calls == 6

    video = get_wandb_video(renders, fps=5)
    assert video is not None


def test_csv_and_wandb_style_logging(tmpdir: Path):
    csv_logger = CsvLogger(tmpdir / 'metrics.csv')
    fake_wandb = FakeWandb()
    metrics = {'loss': 1.25, 'success': 1.0}

    csv_logger.log(metrics.copy(), step=7)
    fake_wandb.log({f'eval/{k}': v for k, v in metrics.items()}, step=7)
    csv_logger.close()

    csv_text = (tmpdir / 'metrics.csv').read_text(encoding='utf-8')
    assert 'loss,success,step' in csv_text
    assert '1.25,1.0,7' in csv_text
    assert fake_wandb.records == [({'eval/loss': 1.25, 'eval/success': 1.0}, 7)]


TESTS = [
    test_find_and_resolve_keys,
    test_load_episode_and_camera_grid,
    test_dataset_normalization_and_action_chunks,
    test_minmax_roundtrip_and_wrapper,
    test_camera_grid_video_summary,
    test_robotwin_imports_are_relative,
    test_robotwin_alias_does_not_shadow_qc_envs,
    test_robotwin_env_creation_matches_main,
    test_acfql_one_offline_update_on_robotwin_batch,
    test_robotwin_put_object_cabinet_eval_path_matches_main,
    test_evaluate_action_chunking_and_video_generation,
    test_csv_and_wandb_style_logging,
]


def main():
    log_root = Path(__file__).resolve().parent / 'logs' / 'test_robotwin'
    run_dir = log_root / datetime.now().strftime('%Y%m%d_%H%M%S')
    run_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for test in TESTS:
        try:
            test_dir = run_dir / test.__name__
            test_dir.mkdir(parents=True, exist_ok=True)
            test(test_dir)
            results.append((test.__name__, 'PASS', ''))
        except Exception as exc:
            results.append((test.__name__, 'FAIL', repr(exc)))

    summary = [
        {'name': name, 'status': status, 'detail': detail}
        for name, status, detail in results
    ]
    (run_dir / 'results.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    markdown = ['# test_robotwin results', '', f'Log dir: `{run_dir}`', '']
    markdown.extend(
        f'- {status}: `{name}`{f" - `{detail}`" if detail else ""}'
        for name, status, detail in results
    )
    (run_dir / 'results.md').write_text('\n'.join(markdown) + '\n', encoding='utf-8')

    for name, status, detail in results:
        suffix = f' - {detail}' if detail else ''
        print(f'{status}: {name}{suffix}')
    print(f'Logs: {run_dir}')

    failed = [name for name, status, _ in results if status != 'PASS']
    if failed:
        raise SystemExit(f'{len(failed)} tests failed: {failed}')


if __name__ == '__main__':
    main()
