from stable_baselines3 import PPO
from f1_env import F1Env

env = F1Env(render_mode="human")
model = PPO.load("f1_ppo")

obs, info = env.reset()

while True:
    action, _ = model.predict(obs, deterministic=True)

    obs, reward, terminated, truncated, info = env.step(action)

    if terminated or truncated:
        print(info)
        obs, info = env.reset()