import importlib
import os
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import cv2
import gymnasium as gym
import h5py
import numpy as np
import yaml
from gymnasium import spaces


IMAGE_KEY_HINTS = (
    'head_camera',
    'left_camera',
    'right_camera',
    'wrist',
    'camera',
    'rgb',
    'color',
    'image',
)
ACTION_KEY_HINTS = ('action', 'joint_action', 'endpose', 'qpos_action')
SUCCESS_KEY_HINTS = ('success', 'is_success', 'succeed')
REWARD_KEY_HINTS = ('reward', 'rewards')


class ArrayDataset(dict):
    @classmethod
    def create(cls, **fields):
        return cls(fields)

    def __init__(self, fields):
        super().__init__(fields)
        self.size = len(fields['observations'])
        terminals = np.asarray(fields.get('terminals', np.zeros(self.size)))
        self.terminal_locs = np.nonzero(terminals > 0)[0]
        self.initial_locs = np.concatenate([[0], self.terminal_locs[:-1] + 1]) if len(self.terminal_locs) else np.array([0])

    def sample(self, batch_size, idxs=None):
        if idxs is None:
            idxs = np.random.randint(self.size, size=batch_size)
        return {key: value[idxs] for key, value in self.items()}

    def sample_sequence(self, batch_size, sequence_length, discount):
        idxs = np.random.randint(self.size - sequence_length + 1, size=batch_size)
        all_idxs = (idxs[:, None] + np.arange(sequence_length)[None, :]).reshape(-1)
        observations = self['observations'][all_idxs].reshape(batch_size, sequence_length, *self['observations'].shape[1:])
        next_observations = self['next_observations'][all_idxs].reshape(batch_size, sequence_length, *self['next_observations'].shape[1:])
        actions = self['actions'][all_idxs].reshape(batch_size, sequence_length, *self['actions'].shape[1:])
        rewards = self['rewards'][all_idxs].reshape(batch_size, sequence_length)
        masks = self['masks'][all_idxs].reshape(batch_size, sequence_length)
        terminals = self['terminals'][all_idxs].reshape(batch_size, sequence_length)
        next_actions = self['actions'][np.minimum(all_idxs + 1, self.size - 1)].reshape(batch_size, sequence_length, *self['actions'].shape[1:])
        valid = np.ones((batch_size, sequence_length), dtype=np.float32)
        for i in range(1, sequence_length):
            valid[:, i] = 1.0 - np.maximum.accumulate(terminals[:, :i], axis=1)[:, -1]
        if observations.ndim == 5:
            full_observations = observations.transpose(0, 2, 3, 1, 4)
            next_observations = next_observations.transpose(0, 2, 3, 1, 4)
        else:
            full_observations = observations
        return {
            'observations': self['observations'][idxs].copy(),
            'full_observations': full_observations,
            'actions': actions,
            'masks': masks,
            'rewards': rewards,
            'terminals': terminals,
            'valid': valid,
            'next_observations': next_observations,
            'next_actions': next_actions,
        }

    def copy(self, add_or_replace=None):
        data = dict(self)
        if add_or_replace:
            data.update(add_or_replace)
        return ArrayDataset(data)


def find_hdf5_files(path: str) -> List[Path]:
    root = Path(path).expanduser()
    if root.is_file():
        return [root]
    return sorted([*root.rglob('*.hdf5'), *root.rglob('*.h5')])


def flatten_hdf5_keys(handle: h5py.File) -> List[str]:
    keys = []

    def visit(name, obj):
        if isinstance(obj, h5py.Dataset):
            keys.append(name)

    handle.visititems(visit)
    return keys


def decode_image(value) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype == np.uint8 and array.ndim >= 2 and array.shape[-1] in (1, 3, 4):
        image = array
    else:
        image = cv2.imdecode(np.frombuffer(array.tobytes(), np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError('Could not decode image byte stream with cv2.imdecode.')
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if image.ndim == 2:
        image = np.repeat(image[..., None], 3, axis=-1)
    if image.shape[-1] == 4:
        image = image[..., :3]
    return image.astype(np.uint8)


def _read_timestep_dataset(dataset: h5py.Dataset, index: int):
    if dataset.shape:
        return dataset[index]
    return dataset[()]


def _score_key(key: str, hints: Sequence[str]) -> int:
    lowered = key.lower()
    return sum((len(hints) - i) for i, hint in enumerate(hints) if hint in lowered)


def _first_matching_key(keys: Iterable[str], hints: Sequence[str]) -> Optional[str]:
    candidates = [key for key in keys if _score_key(key, hints) > 0]
    return max(candidates, key=lambda key: _score_key(key, hints), default=None)


def _action_key(keys: Sequence[str]) -> Optional[str]:
    for preferred in ('joint_action/vector', 'action/vector', 'actions/vector'):
        if preferred in keys:
            return preferred
    vector_matches = [key for key in keys if key.endswith('/vector')]
    if vector_matches:
        return vector_matches[0]
    return _first_matching_key(keys, ACTION_KEY_HINTS)


def infer_robotwin_keys(path: str) -> Dict[str, object]:
    with h5py.File(path, 'r') as handle:
        keys = flatten_hdf5_keys(handle)
        image_keys = []
        for key in keys:
            if _score_key(key, IMAGE_KEY_HINTS) <= 0:
                continue
            try:
                decode_image(_read_timestep_dataset(handle[key], 0))
            except Exception:
                continue
            image_keys.append(key)
        return {
            'image_keys': image_keys,
            'action_key': _action_key(keys),
            'reward_key': _first_matching_key(keys, REWARD_KEY_HINTS),
            'success_key': _first_matching_key(keys, SUCCESS_KEY_HINTS),
            'all_keys': keys,
        }


def _select_image_keys(inferred: Sequence[str], requested: Optional[Sequence[str]], camera_names: Optional[Sequence[str]]):
    if requested:
        return tuple(requested)
    if camera_names:
        selected = []
        for camera_name in camera_names:
            matches = [key for key in inferred if camera_name.lower() in key.lower()]
            if not matches:
                raise ValueError(f'Could not find camera {camera_name!r} in inferred image keys: {inferred}')
            selected.append(matches[0])
        return tuple(selected)
    preferred = []
    for camera_name in ('head', 'left', 'right'):
        matches = [key for key in inferred if camera_name in key.lower()]
        if matches:
            preferred.append(matches[0])
    return tuple(preferred or inferred[:1])


def resolve_robotwin_keys(
    path: str,
    image_keys: Optional[Sequence[str]] = None,
    camera_names: Optional[Sequence[str]] = None,
    action_key: Optional[str] = None,
    reward_key: Optional[str] = None,
    success_key: Optional[str] = None,
) -> Dict[str, object]:
    inferred = infer_robotwin_keys(path)
    return {
        **inferred,
        'image_keys': _select_image_keys(inferred['image_keys'], image_keys, camera_names),
        'action_key': action_key or inferred['action_key'],
        'reward_key': reward_key or inferred['reward_key'],
        'success_key': success_key or inferred['success_key'],
    }


def load_robotwin_episode(
    path: str,
    image_keys: Optional[Sequence[str]] = None,
    camera_names: Optional[Sequence[str]] = None,
    action_key: Optional[str] = None,
    reward_key: Optional[str] = None,
    success_key: Optional[str] = None,
    image_size: Optional[int] = 128,
) -> Dict[str, np.ndarray]:
    with h5py.File(path, 'r') as handle:
        resolved = resolve_robotwin_keys(path, image_keys, camera_names, action_key, reward_key, success_key)
        image_keys = resolved['image_keys']
        action_key = resolved['action_key']
        reward_key = resolved['reward_key']
        success_key = resolved['success_key']

        if not image_keys:
            raise ValueError(f'No decodable image keys found in {path}.')
        if action_key is None:
            raise ValueError(f'No action key found in {path}; pass action_key explicitly.')

        actions = np.asarray(handle[action_key], dtype=np.float32)
        horizon = len(actions)
        if horizon < 2:
            raise ValueError(f'Episode {path} has fewer than two actions.')

        frames = []
        for i in range(horizon):
            camera_frames = []
            for key in image_keys:
                image = decode_image(_read_timestep_dataset(handle[key], i))
                if image_size is not None:
                    image = cv2.resize(image, (image_size, image_size), interpolation=cv2.INTER_AREA)
                camera_frames.append(image)
            frames.append(np.concatenate(camera_frames, axis=-1))
        observations = np.stack(frames).astype(np.uint8)

        transition_count = horizon - 1
        if reward_key is not None:
            rewards = np.asarray(handle[reward_key], dtype=np.float32)[:transition_count]
        else:
            rewards = np.zeros((transition_count,), dtype=np.float32)
            terminal_success = 1.0
            if success_key is not None:
                success = np.asarray(handle[success_key])
                terminal_success = float(np.asarray(success).reshape(-1)[-1])
            rewards[-1] = terminal_success

        terminals = np.zeros((transition_count,), dtype=np.float32)
        terminals[-1] = 1.0
        masks = 1.0 - terminals

        return {
            'observations': observations[:-1],
            'next_observations': observations[1:],
            'actions': actions[:-1].astype(np.float32),
            'rewards': rewards.astype(np.float32),
            'masks': masks.astype(np.float32),
            'terminals': terminals.astype(np.float32),
        }


def concatenate_episodes(episodes: Sequence[Mapping[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    if not episodes:
        raise ValueError('No episodes provided.')
    return {key: np.concatenate([episode[key] for episode in episodes], axis=0) for key in episodes[0]}


def minmax_normalize_actions(actions: np.ndarray, action_min=None, action_max=None, eps: float = 1e-6):
    if action_min is None:
        action_min = actions.min(axis=0)
    if action_max is None:
        action_max = actions.max(axis=0)
    action_min = np.asarray(action_min, dtype=np.float32)
    action_max = np.asarray(action_max, dtype=np.float32)
    denom = np.maximum(action_max - action_min, eps)
    normalized = 2.0 * (actions - action_min) / denom - 1.0
    return np.clip(normalized, -1.0, 1.0).astype(np.float32), action_min, action_max


def unnormalize_actions(actions: np.ndarray, action_min: np.ndarray, action_max: np.ndarray):
    actions = np.clip(actions, -1.0, 1.0)
    return 0.5 * (actions + 1.0) * (action_max - action_min) + action_min


@contextmanager
def _pushd(path: Path):
    old_cwd = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old_cwd)


def load_robotwin_dataset(
    data_path: str,
    image_keys: Optional[Sequence[str]] = None,
    camera_names: Optional[Sequence[str]] = None,
    action_key: Optional[str] = None,
    reward_key: Optional[str] = None,
    success_key: Optional[str] = None,
    image_size: Optional[int] = 128,
    limit_episodes: Optional[int] = None,
    normalize_actions: bool = True,
) -> Tuple[object, Dict[str, np.ndarray]]:
    try:
        from utils.datasets import Dataset
    except Exception:
        Dataset = ArrayDataset

    files = find_hdf5_files(data_path)
    if not files:
        raise FileNotFoundError(f'No HDF5 files found under {data_path}.')
    if limit_episodes is not None:
        files = files[:limit_episodes]
    if not files:
        raise FileNotFoundError(f'No HDF5 files selected from {data_path}.')
    resolved = resolve_robotwin_keys(str(files[0]), image_keys, camera_names, action_key, reward_key, success_key)
    episodes = [
        load_robotwin_episode(
            str(file),
            image_keys=image_keys,
            camera_names=camera_names,
            action_key=action_key,
            reward_key=reward_key,
            success_key=success_key,
            image_size=image_size,
        )
        for file in files
    ]
    dataset_dict = concatenate_episodes(episodes)
    metadata = {
        'num_episodes': np.array(len(episodes), dtype=np.int32),
        'num_transitions': np.array(len(dataset_dict['actions']), dtype=np.int32),
        'raw_action_min': dataset_dict['actions'].min(axis=0),
        'raw_action_max': dataset_dict['actions'].max(axis=0),
        'image_keys': np.asarray(resolved['image_keys'], dtype=object),
        'action_key': np.asarray(resolved['action_key'] or '', dtype=object),
        'reward_key': np.asarray(resolved['reward_key'] or '', dtype=object),
        'success_key': np.asarray(resolved['success_key'] or '', dtype=object),
        'observation_shape': np.asarray(dataset_dict['observations'].shape[1:], dtype=np.int32),
        'action_shape': np.asarray(dataset_dict['actions'].shape[1:], dtype=np.int32),
    }
    if normalize_actions:
        dataset_dict['actions'], action_min, action_max = minmax_normalize_actions(dataset_dict['actions'])
        metadata['action_min'] = action_min
        metadata['action_max'] = action_max
    else:
        metadata['action_min'] = metadata['raw_action_min']
        metadata['action_max'] = metadata['raw_action_max']
    return Dataset.create(**dataset_dict), metadata


class NormalizedActionWrapper(gym.Wrapper):
    def __init__(self, env, action_min, action_max):
        super().__init__(env)
        self.action_min = np.asarray(action_min, dtype=np.float32)
        self.action_max = np.asarray(action_max, dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=self.action_min.shape, dtype=np.float32)

    def step(self, action):
        return self.env.step(unnormalize_actions(np.asarray(action, dtype=np.float32), self.action_min, self.action_max))

    def unnormalize_action(self, action):
        return unnormalize_actions(np.asarray(action, dtype=np.float32), self.action_min, self.action_max)


def _install_robotwin_alias(robotwin_root: Path):
    package_name = 'robotwin_envs'
    if package_name in sys.modules:
        return package_name
    package = types.ModuleType(package_name)
    package.__path__ = [str(robotwin_root / 'envs')]
    sys.modules[package_name] = package
    return package_name


def _load_robotwin_task(robotwin_root: Path, task_name: str):
    package_name = _install_robotwin_alias(robotwin_root)
    with _pushd(robotwin_root):
        module = importlib.import_module(f'{package_name}.{task_name}')
    return getattr(module, task_name)()


def _get_embodiment_config(robot_file: str):
    with open(Path(robot_file) / 'config.yml', 'r', encoding='utf-8') as f:
        return yaml.load(f.read(), Loader=yaml.FullLoader)


def _build_robotwin_args(robotwin_root: Path, task_name: str, task_config: str):
    config_path = robotwin_root / 'task_config' / f'{task_config}.yml'
    with open(config_path, 'r', encoding='utf-8') as f:
        args = yaml.load(f.read(), Loader=yaml.FullLoader)

    args['task_name'] = task_name
    args['task_config'] = task_config
    args['eval_mode'] = True
    args['need_plan'] = False
    args['save_data'] = False
    args['collect_data'] = False
    args['render_freq'] = 0

    embodiment_type = args.get('embodiment')
    with open(robotwin_root / 'task_config' / '_embodiment_config.yml', 'r', encoding='utf-8') as f:
        embodiment_types = yaml.load(f.read(), Loader=yaml.FullLoader)

    def get_embodiment_file(embodiment):
        robot_file = embodiment_types[embodiment]['file_path']
        if robot_file is None:
            raise ValueError(f'Missing embodiment file for {embodiment}.')
        return robot_file

    if len(embodiment_type) == 1:
        args['left_robot_file'] = get_embodiment_file(embodiment_type[0])
        args['right_robot_file'] = get_embodiment_file(embodiment_type[0])
        args['dual_arm_embodied'] = True
        args['embodiment_name'] = str(embodiment_type[0])
    elif len(embodiment_type) == 3:
        args['left_robot_file'] = get_embodiment_file(embodiment_type[0])
        args['right_robot_file'] = get_embodiment_file(embodiment_type[1])
        args['embodiment_dis'] = embodiment_type[2]
        args['dual_arm_embodied'] = False
        args['embodiment_name'] = f'{embodiment_type[0]}+{embodiment_type[1]}'
    else:
        raise ValueError('RoboTwin embodiment must contain one or three entries.')

    args['left_embodiment_config'] = _get_embodiment_config(robotwin_root / args['left_robot_file'])
    args['right_embodiment_config'] = _get_embodiment_config(robotwin_root / args['right_robot_file'])
    return args


class RoboTwinGymEnv(gym.Env):
    metadata = {'render_modes': ['rgb_array']}

    def __init__(
        self,
        task_name: str,
        task_config: str,
        robotwin_root: str,
        camera_names: Optional[Sequence[str]],
        image_size: Optional[int],
        action_shape: Sequence[int],
        seed: int = 0,
    ):
        self.task_name = task_name
        self.task_config = task_config
        self.robotwin_root = Path(robotwin_root).expanduser().resolve()
        self.camera_names = tuple(camera_names or ('head', 'left', 'right'))
        self.image_size = image_size
        self.base_seed = seed
        self.episode_id = 0
        self.episode_return = 0.0
        self.episode_length = 0
        self.task = None
        self.last_observation = None
        self.args = _build_robotwin_args(self.robotwin_root, task_name, task_config)
        channels = 3 * len(self.camera_names)
        if image_size is None:
            raise ValueError('RoboTwinGymEnv requires robotwin_image_size for observation_space.')
        self.observation_space = spaces.Box(0, 255, shape=(image_size, image_size, channels), dtype=np.uint8)
        self.action_space = spaces.Box(-np.inf, np.inf, shape=tuple(action_shape), dtype=np.float32)

    def _camera_key(self, observation: Mapping[str, object], camera_name: str):
        if camera_name in observation:
            return camera_name
        candidate = camera_name if camera_name.endswith('_camera') else f'{camera_name}_camera'
        if candidate in observation:
            return candidate
        matches = [key for key in observation if camera_name.lower() in key.lower()]
        if matches:
            return matches[0]
        raise KeyError(f'Camera {camera_name!r} not found in RoboTwin observation keys: {list(observation)}')

    def _convert_obs(self, raw_obs: Mapping[str, object]):
        observation = raw_obs['observation']
        frames = []
        for camera_name in self.camera_names:
            key = self._camera_key(observation, camera_name)
            image = np.asarray(observation[key]['rgb'], dtype=np.uint8)
            if self.image_size is not None and image.shape[:2] != (self.image_size, self.image_size):
                image = cv2.resize(image, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)
            frames.append(image[..., :3])
        return np.concatenate(frames, axis=-1).astype(np.uint8)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.task is not None:
            with _pushd(self.robotwin_root):
                self.task.close_env()
        now_seed = self.base_seed + self.episode_id if seed is None else seed
        self.task = _load_robotwin_task(self.robotwin_root, self.task_name)
        with _pushd(self.robotwin_root):
            self.task.setup_demo(now_ep_num=self.episode_id, seed=now_seed, is_test=True, **self.args)
            raw_obs = self.task.get_obs()
        self.last_observation = self._convert_obs(raw_obs)
        self.episode_return = 0.0
        self.episode_length = 0
        self.episode_id += 1
        return self.last_observation, {'seed': now_seed}

    def step(self, action):
        if self.task is None:
            raise RuntimeError('Call reset() before step().')
        with _pushd(self.robotwin_root):
            self.task.take_action(np.asarray(action, dtype=np.float32), action_type='qpos')
            raw_obs = self.task.get_obs()
            success = bool(self.task.eval_success or self.task.check_success())
        self.last_observation = self._convert_obs(raw_obs)
        self.episode_length += 1
        reward = float(success)
        self.episode_return += reward
        truncated = bool(self.task.step_lim is not None and self.task.take_action_cnt >= self.task.step_lim)
        terminated = success
        info = {
            'success': float(success),
            'robotwin_step': int(self.task.take_action_cnt),
        }
        if terminated or truncated:
            info['episode'] = {
                'return': self.episode_return,
                'length': self.episode_length,
                'success': float(success),
            }
            with _pushd(self.robotwin_root):
                self.task.close_env()
            self.task = None
        return self.last_observation, reward, terminated, truncated, info

    def render(self):
        if self.last_observation is None:
            return np.zeros(self.observation_space.shape[:2] + (3,), dtype=np.uint8)
        return self.last_observation[..., :3]

    def close(self):
        if self.task is not None:
            with _pushd(self.robotwin_root):
                self.task.close_env()
            self.task = None


def make_robotwin_env_and_datasets(
    data_path: str,
    task_name: str,
    task_config: str,
    robotwin_root: str,
    image_keys: Optional[Sequence[str]] = None,
    camera_names: Optional[Sequence[str]] = None,
    action_key: Optional[str] = None,
    reward_key: Optional[str] = None,
    success_key: Optional[str] = None,
    image_size: Optional[int] = 128,
    limit_episodes: Optional[int] = None,
    seed: int = 0,
):
    train_dataset, metadata = load_robotwin_dataset(
        data_path,
        image_keys=image_keys,
        camera_names=camera_names,
        action_key=action_key,
        reward_key=reward_key,
        success_key=success_key,
        image_size=image_size,
        limit_episodes=limit_episodes,
        normalize_actions=True,
    )
    val_dataset = None

    env = RoboTwinGymEnv(
        task_name=task_name,
        task_config=task_config,
        robotwin_root=robotwin_root,
        camera_names=camera_names,
        image_size=image_size,
        action_shape=metadata['action_shape'],
        seed=seed,
    )
    eval_env = RoboTwinGymEnv(
        task_name=task_name,
        task_config=task_config,
        robotwin_root=robotwin_root,
        camera_names=camera_names,
        image_size=image_size,
        action_shape=metadata['action_shape'],
        seed=seed + 42,
    )
    env = NormalizedActionWrapper(env, metadata['action_min'], metadata['action_max'])
    eval_env = NormalizedActionWrapper(eval_env, metadata['action_min'], metadata['action_max'])

    env.robotwin_metadata = metadata
    eval_env.robotwin_metadata = metadata
    return env, eval_env, train_dataset, val_dataset


def make_camera_grid(observations: np.ndarray, index: int = 0, num_cameras: Optional[int] = None) -> np.ndarray:
    frame = observations[index]
    if num_cameras is None:
        num_cameras = max(frame.shape[-1] // 3, 1)
    cameras = [frame[..., 3 * i: 3 * (i + 1)] for i in range(num_cameras)]
    return np.concatenate(cameras, axis=1)
