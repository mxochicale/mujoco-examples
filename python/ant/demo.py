"""
PPO Demo for Ant-v5
-----------------------------------------------
Demo the PPO agent for Ant Robot.
   
TRAINING EXAMPLES:
    python ant_demo.py
       
Author: Calin Dragos George
Updated: March 2026
"""
 
import gymnasium as gym
from stable_baselines3 import PPO
 
# Load the environment with visual
env = gym.make('Ant-v5', render_mode='human')
 
# Load the model 
model = PPO.load("ppo_ant_model")
 
obs, info = env.reset()
for _ in range(1000):
    # The model decides the next move based on the observation
    action, _states = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
     
    env.render()
    if terminated or truncated:
        obs, info = env.reset()
 
env.close()

