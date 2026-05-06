import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecFrameStack, DummyVecEnv,VecNormalize
from stable_baselines3.common.env_util import make_atari_env
import ale_py
import imageio
import numpy as np

env = make_atari_env("ALE/MsPacman-v5", n_envs=1, seed=None,env_kwargs={"render_mode": "rgb_array"})
env = VecNormalize(env, norm_obs=False, norm_reward=True, clip_reward=10.)
env = VecFrameStack(env, n_stack=4) 

model = PPO.load("./500k/mspacman_500k", env=env)


images = []
obs = env.reset()


for i in range(300):

    action, _states = model.predict(obs, deterministic=True)
    obs, rewards, dones, info = env.step(action)
        
    # 抓取畫面 (Render 出來的是 RGB 陣列)
    img = env.render()
    images.append(img)
        
    if dones:
        obs = env.reset()

    env.close()

# 5. 儲存為 GIF
print(f"錄製結束。正在轉換 GIF...")
imageio.mimsave("mspacman_replay.gif", [np.array(img) for img in images], fps=11)
print("儲存成功: mspacman_replay.gif")