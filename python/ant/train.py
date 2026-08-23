"""
PPO Training for Ant-v5
-----------------------------------------------
Train a PPO agent using Stable Baselines3.
   
TRAINING EXAMPLES:
    python train_ant.py
       
Author: Calin Dragos George
Updated: March 2026
"""
 
import gymnasium as gym
from stable_baselines3 import PPO
import os
 
# 1. Create the environment withotu render_mode='human' to speed up the training
env = gym.make('Ant-v5', render_mode=None)
 
# 2. For logs (TensorBoard)
logdir = "logs"
if not os.path.exists(logdir):
    os.makedirs(logdir)
 
# 3. Initializaing the PPO model
#We use 'MlpPolicy' for vector data (positions, velocities)
model = PPO("MlpPolicy", env, verbose=1, tensorboard_log=logdir, device="cuda")
 
# 4. Training the agent
print("Start training... check TensorBoard for progress!")
model.learn(total_timesteps=100000, tb_log_name="PPO_Ant_First_Run")
 
# 5. Save the model
model.save("ppo_ant_model")
print("Model saved successfully!")
 
env.close()
