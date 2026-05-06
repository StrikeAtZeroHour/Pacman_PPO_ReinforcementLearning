import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecFrameStack, DummyVecEnv,VecNormalize
from stable_baselines3.common.env_util import make_atari_env
import ale_py
# 1. 建立一個專門用來渲染的環境
# render_mode="human" 會直接跳出視窗顯示畫面
env = make_atari_env("ALE/MsPacman-v5", n_envs=1, seed=None,env_kwargs={"render_mode": "human"})
env = VecNormalize(env, norm_obs=False, norm_reward=True, clip_reward=10.)
env = VecFrameStack(env, n_stack=4) 

# 2. 載入你模型
model = PPO.load("./500k/mspacman_500k", env=env)

# 3. 運行測試
obs = env.reset()
print("開始測試，請觀察視窗...")

try:
    for i in range(2000): # 跑 2000 步
        # deterministic=True 讓模型採取它認為最優的動作，而不是隨機嘗試
        action, _states = model.predict(obs, deterministic=True)
        obs, rewards, dones, info = env.step(action)
        
        env.render()
        
        if dones:
            print(f"回合結束，得分情況請參考 info: {info}")
            obs = env.reset()
except KeyboardInterrupt:
    print("手動停止測試")
finally:
    env.close()