from stable_baselines3 import PPO
from f1_env import F1Env

# Create environment
env = F1Env()

# Create PPO agent
# model = PPO(
#     "MlpPolicy",
#     env,
#     verbose=1,
#     learning_rate=0.0003,
#     n_steps=2048,
#     batch_size=64,
#     gamma=0.99
# )

#loading the existing ppo agent
model = PPO.load("f1_ppo", env=env)

# Train
model.learn(total_timesteps=100_000)

# Save
model.save("f1_ppo")

env.close()