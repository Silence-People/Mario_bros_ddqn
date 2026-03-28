import numpy as np
import gym
from gym.spaces import Box
import torch
import torchvision.transforms as T
from gym.wrappers.frame_stack import FrameStack


# -------------------------------
# Skip Frames
# -------------------------------
class SkipFrame(gym.Wrapper):
    def __init__(self, env, skip):
        super().__init__(env)
        self._skip = skip

    def step(self, action):
        total_reward = 0.0
        done = False

        for _ in range(self._skip):
            obs, reward, done, info = self.env.step(action)
            total_reward += reward
            if done:
                break

        return obs, total_reward, done, info


# -------------------------------
# Grayscale
# -------------------------------
class GrayScaleObservation(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        h, w, _ = self.observation_space.shape

        self.observation_space = Box(
            low=0,
            high=255,
            shape=(h, w),
            dtype=np.uint8
        )

    def observation(self, observation):
        observation = torch.tensor(observation.copy(), dtype=torch.float32)
        observation = observation.permute(2, 0, 1)  # HWC → CHW
        observation = T.Grayscale()(observation)
        observation = observation.squeeze(0)  # remove channel dim

        return observation.numpy()


# -------------------------------
# Resize + Normalize
# -------------------------------
class ResizeObservation(gym.ObservationWrapper):
    def __init__(self, env, shape):
        super().__init__(env)

        self.shape = (shape, shape) if isinstance(shape, int) else tuple(shape)

        self.observation_space = Box(
            low=0.0,
            high=1.0,
            shape=self.shape,
            dtype=np.float32
        )

        self.transform = T.Compose([
            T.Resize(self.shape, antialias=True),
            T.Lambda(lambda x: x / 255.0)
        ])

    def observation(self, observation):
        observation = torch.tensor(observation, dtype=torch.float32).unsqueeze(0)
        observation = self.transform(observation)
        observation = observation.squeeze(0)

        return observation.numpy()


# -------------------------------
# Apply all wrappers
# -------------------------------
def apply_wrappers(env):
    env = SkipFrame(env, skip=4)
    env = GrayScaleObservation(env)
    env = ResizeObservation(env, shape=84)
    env = FrameStack(env, num_stack=4)
    return env