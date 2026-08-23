# Reference
# https://www.kaggle.com/code/stpeteishii/mujoco-ant-v4-ppo

import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import gymnasium as gym
import matplotlib.pyplot as plt
from matplotlib import animation
#from IPython.display import clear_output, display, HTML
import time
# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Neural network for Actor-Critic
class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim, action_std_init):
        super(ActorCritic, self).__init__()
        
        self.action_dim = action_dim
        self.action_std = action_std_init
        
        # Actor Network (Policy)
        self.actor = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.Tanh(),
            nn.Linear(256, 256),
            nn.Tanh(),
            nn.Linear(256, action_dim),
        )
        
        # Critic Network (Value function)
        self.critic = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.Tanh(),
            nn.Linear(256, 256),
            nn.Tanh(),
            nn.Linear(256, 1)
        )
        
        self.action_var = torch.full((action_dim,), action_std_init * action_std_init).to(device)
        
    def set_action_std(self, new_action_std):
        self.action_std = new_action_std
        self.action_var = torch.full((self.action_dim,), new_action_std * new_action_std).to(device)
    
    def forward(self):
        raise NotImplementedError
    
    def act(self, state):
        action_mean = self.actor(state)
        cov_mat = torch.diag(self.action_var).unsqueeze(0)
        dist = Normal(action_mean, torch.sqrt(self.action_var))
        
        action = dist.sample()
        action_logprob = dist.log_prob(action).sum(dim=-1)
        
        return action, action_logprob
    
    def evaluate(self, state, action):
        action_mean = self.actor(state)
        
        action_var = self.action_var.expand_as(action_mean)
        dist = Normal(action_mean, torch.sqrt(action_var))
        
        action_logprobs = dist.log_prob(action).sum(dim=-1)
        dist_entropy = dist.entropy().sum(dim=-1)
        state_values = self.critic(state)
        
        return action_logprobs, state_values, dist_entropy

class PPO:
    def __init__(self, state_dim, action_dim, action_std_init=0.6, lr=0.0003, gamma=0.99, K_epochs=80, eps_clip=0.2):
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs
        
        self.buffer = RolloutBuffer()
        
        self.policy = ActorCritic(state_dim, action_dim, action_std_init).to(device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)
        
        self.policy_old = ActorCritic(state_dim, action_dim, action_std_init).to(device)
        self.policy_old.load_state_dict(self.policy.state_dict())
        
        self.MSE_loss = nn.MSELoss()
        
    def set_action_std(self, new_action_std):
        self.policy.set_action_std(new_action_std)
        self.policy_old.set_action_std(new_action_std)
    
    def decay_action_std(self, action_std_decay_rate, min_action_std):
        new_action_std = self.policy.action_std - action_std_decay_rate
        new_action_std = round(new_action_std, 4)
        if new_action_std <= min_action_std:
            new_action_std = min_action_std
        self.set_action_std(new_action_std)
    
    def select_action(self, state):
        with torch.no_grad():
            state = torch.FloatTensor(state).to(device)
            action, action_logprob = self.policy_old.act(state)
        
        self.buffer.states.append(state)
        self.buffer.actions.append(action)
        self.buffer.logprobs.append(action_logprob)
        
        return action.detach().cpu().numpy().flatten()
    
    def update(self):
        # Monte Carlo estimate of returns
        rewards = []
        discounted_reward = 0
        for reward, is_terminal in zip(reversed(self.buffer.rewards), reversed(self.buffer.is_terminals)):
            if is_terminal:
                discounted_reward = 0
            discounted_reward = reward + (self.gamma * discounted_reward)
            rewards.insert(0, discounted_reward)
            
        # Normalize the rewards
        rewards = torch.tensor(rewards, dtype=torch.float32).to(device)
        rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-7)
        
        # Convert list to tensor
        old_states = torch.squeeze(torch.stack(self.buffer.states, dim=0)).detach().to(device)
        old_actions = torch.squeeze(torch.stack(self.buffer.actions, dim=0)).detach().to(device)
        old_logprobs = torch.squeeze(torch.stack(self.buffer.logprobs, dim=0)).detach().to(device)
        
        # Optimize policy for K epochs
        for _ in range(self.K_epochs):
            # Evaluate old actions and values
            logprobs, state_values, dist_entropy = self.policy.evaluate(old_states, old_actions)
            
            # Match dimensions for rewards and state_values
            state_values = torch.squeeze(state_values)
            
            # Finding the ratio (pi_theta / pi_theta__old)
            ratios = torch.exp(logprobs - old_logprobs.detach())
            
            # Finding Surrogate Loss
            advantages = rewards - state_values.detach()
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1-self.eps_clip, 1+self.eps_clip) * advantages
            
            # Final loss of clipped objective PPO
            loss = -torch.min(surr1, surr2) + 0.5*self.MSE_loss(state_values, rewards) - 0.01*dist_entropy
            
            # Take gradient step
            self.optimizer.zero_grad()
            loss.mean().backward()
            self.optimizer.step()
            
        # Copy new weights into old policy
        self.policy_old.load_state_dict(self.policy.state_dict())
        
        # Clear buffer
        self.buffer.clear()

class RolloutBuffer:
    def __init__(self):
        self.actions = []
        self.states = []
        self.logprobs = []
        self.rewards = []
        self.is_terminals = []
    
    def clear(self):
        self.actions = []
        self.states = []
        self.logprobs = []
        self.rewards = []
        self.is_terminals = []

def train_ant_ppo():
    # Create environment without render_mode to avoid OpenGL dependencies during training
    env_name = "Ant-v4"
    env = gym.make(env_name)
    
    # Get environment dimensions
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    print(f"State Dimension: {state_dim}")
    print(f"Action Dimension: {action_dim}")
    
    # Hyperparameters
    action_std = 0.6  # starting action standard deviation
    action_std_decay_rate = 0.05  # linearly decay action_std
    min_action_std = 0.1  # minimum action_std
    
    max_ep_len = 1000  # max timesteps in one episode
    #max_training_timesteps = 1_000_000  # break training loop if timesteps > max_training_timesteps
    max_training_timesteps = 1_000  # break training loop if timesteps > max_training_timesteps
    update_timestep = 4000  # update policy every n timesteps
    K_epochs = 80  # update policy for K epochs
    eps_clip = 0.2  # clip parameter for PPO
    gamma = 0.99  # discount factor
    
    lr = 0.0003  # learning rate
    
    # Initialize PPO agent
    ppo_agent = PPO(state_dim, action_dim, action_std, lr, gamma, K_epochs, eps_clip)
    
    # Logging variables
    print_freq = 10  # print avg reward every print_freq episodes
    log_freq = 100  # log avg reward in tensorboard every log_freq episodes
    save_model_freq = 100  # save model every save_model_freq episodes
    
    # Track rewards
    time_step = 0
    i_episode = 0
    
    # Lists to store metrics for plotting
    episode_rewards = []
    avg_rewards = []
    episodes = []
    
    # Create directory for saving models and logs
    os.makedirs('ant_models', exist_ok=True)
    os.makedirs('ant_logs', exist_ok=True)
    
    # Main training loop
    while time_step <= max_training_timesteps:
        state, _ = env.reset()
        current_ep_reward = 0
        
        for t in range(max_ep_len):
            # Select action with policy
            action = ppo_agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # Saving reward and terminal status
            ppo_agent.buffer.rewards.append(reward)
            ppo_agent.buffer.is_terminals.append(done)
            
            time_step += 1
            current_ep_reward += reward
            
            # Update if its time
            if time_step % update_timestep == 0:
                ppo_agent.update()
                
                # Decay action standard deviation
                ppo_agent.decay_action_std(action_std_decay_rate, min_action_std)
            
            # Save model if it's time
            if i_episode % save_model_freq == 0 and t == 0:  # Save at the beginning of designated episodes
                print(f"Saving model at episode {i_episode}")
                torch.save(ppo_agent.policy_old.state_dict(), f'ant_models/{env_name}_{i_episode}.pth')
            
            # Break if done
            if done:
                break
                
            # Update state
            state = next_state
        
        # Store episode reward
        episode_rewards.append(current_ep_reward)
        
        # Log episode reward
        if i_episode % print_freq == 0:
            avg_reward = np.mean(episode_rewards[-print_freq:])
            print(f"Episode: {i_episode}, Timestep: {time_step}, Avg Reward: {avg_reward:.2f}")
        
        # Plot progress periodically
        if i_episode % log_freq == 0:
            avg_rewards.append(np.mean(episode_rewards[-log_freq:]))
            episodes.append(i_episode)
            
            # Plot learning curve
            plt.figure(figsize=(10, 5))
            plt.plot(episodes, avg_rewards, 'b-')
            plt.title('PPO Training Progress for Ant-v4')
            plt.xlabel('Episode')
            plt.ylabel('Average Reward')
            plt.grid(True)
            plt.savefig(f'ant_logs/training_progress_{i_episode}.png')
            #display(plt.gcf())
            plt.close()
        
        i_episode += 1
    
    # Save final model
    torch.save(ppo_agent.policy_old.state_dict(), f'ant_models/{env_name}_final.pth')
    env.close()
    
    # Final plot
    plt.figure(figsize=(12, 6))
    plt.plot(range(len(episode_rewards)), episode_rewards, 'b-', alpha=0.3)
    plt.plot(episodes, avg_rewards, 'r-')
    plt.title('PPO Training Progress for Ant-v4')
    plt.xlabel('Episode')
    plt.ylabel('Reward')
    plt.legend(['Episode Reward', 'Average Reward'])
    plt.grid(True)
    plt.savefig('ant_logs/ant_training_curve.png')
    plt.show()
    
    return ppo_agent, episode_rewards

def log_ant_metrics(rewards, velocities, positions, joint_angles, episode):
    """Log metrics about the Ant's performance"""
    # Create a figure with multiple subplots
    fig, axes = plt.subplots(4, 1, figsize=(12, 20))
    
    # Plot rewards
    axes[0].plot(rewards)
    axes[0].set_title('Rewards over time')
    axes[0].set_xlabel('Step')
    axes[0].set_ylabel('Reward')
    axes[0].grid(True)
    
    # Plot velocity
    time_steps = range(len(velocities))
    axes[1].plot(time_steps, [v[0] for v in velocities], label='X Velocity')
    axes[1].plot(time_steps, [v[1] for v in velocities], label='Y Velocity')
    axes[1].plot(time_steps, [v[2] for v in velocities], label='Z Velocity')
    axes[1].set_title('Ant Velocity')
    axes[1].set_xlabel('Step')
    axes[1].set_ylabel('Velocity')
    axes[1].legend()
    axes[1].grid(True)
    
    # Plot xy position trajectory
    axes[2].plot([p[0] for p in positions], [p[1] for p in positions])
    axes[2].set_title('Ant XY Trajectory')
    axes[2].set_xlabel('X Position')
    axes[2].set_ylabel('Y Position')
    axes[2].grid(True)
    
    # Plot joint angles (first 4 joints for visibility)
    # Ant has 8 joints corresponding to the 4 legs (hip and ankle for each leg)
    if len(joint_angles) > 0 and len(joint_angles[0]) >= 8:
        for i in range(8):
            axes[3].plot(time_steps, [angle[i] for angle in joint_angles], label=f'Joint {i+1}')
        axes[3].set_title('Ant Joint Angles')
        axes[3].set_xlabel('Step')
        axes[3].set_ylabel('Joint Angle (rad)')
        axes[3].legend(loc='upper right', bbox_to_anchor=(1.1, 1.05))
        axes[3].grid(True)
    
    plt.tight_layout()
    plt.savefig(f'ant_logs/ant_metrics_episode_{episode}.png')
    plt.close()

def collect_trajectory_data(model_path, episode_num):
    """Collect trajectory data from a single episode without relying on direct rendering"""
    # Load the environment without rendering
    env = gym.make('Ant-v4')
    
    # Get environment dimensions
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    
    # Create a policy and load trained weights
    trained_policy = ActorCritic(state_dim, action_dim, action_std_init=0.1).to(device)
    trained_policy.load_state_dict(torch.load(model_path, map_location=device))
    trained_policy.eval()
    
    state, _ = env.reset()
    done = False
    
    rewards = []
    velocities = []
    positions = []
    joint_angles = []
    # Instead of storing rendered frames, we'll store state information
    state_history = []
    
    # Collect data
    while not done:
        # Store the state
        state_history.append(state.copy())
        
        # Select action
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).to(device)
            action, _ = trained_policy.act(state_tensor)
            action = action.detach().cpu().numpy().flatten()
        
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        
        # Store metrics
        rewards.append(reward)
        
        # Extract velocity from state (depends on specific indices for Ant-v4)
        # For Ant-v4 the velocity is at indices 13-15
        velocities.append(state[13:16])
        
        # Extract position from state (For Ant-v4 the xyz position is at indices 0-2)
        positions.append(state[0:2])  # Just x,y for the trajectory plot
        
        # Extract joint angles - in Ant-v4 the joint angles start around index 7 
        # and there are 8 joints (2 per leg: hip and ankle)
        joint_angles.append(state[7:15])
        
        state = next_state
    
    # Log the collected data
    log_ant_metrics(rewards, velocities, positions, joint_angles, episode_num)
    
    # Instead of saving a video animation, create a visualization of the trajectory
    create_trajectory_visualization(positions, rewards, episode_num)
    
    env.close()
    return state_history, sum(rewards)

def create_trajectory_visualization(positions, rewards, episode_num):
    """Create a visualization of the ant's trajectory as an alternative to animation"""
    plt.figure(figsize=(12, 10))
    
    # Create a colormap based on rewards
    norm = plt.Normalize(min(rewards), max(rewards))
    colors = plt.cm.jet(norm(rewards))
    
    # Plot the trajectory with colors representing rewards
    for i in range(len(positions) - 1):
        plt.plot(
            [positions[i][0], positions[i+1][0]], 
            [positions[i][1], positions[i+1][1]], 
            color=colors[i], 
            linewidth=2
        )
    
    # Add start and end markers
    plt.scatter(positions[0][0], positions[0][1], color='green', s=100, label='Start')
    plt.scatter(positions[-1][0], positions[-1][1], color='red', s=100, label='End')
    
    # Add a colorbar
    sm = plt.cm.ScalarMappable(cmap=plt.cm.jet, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=plt.gca())  # Specify the current axes
    cbar.set_label('Reward')
    
    # Add title and labels
    plt.title(f'Ant Trajectory (Episode {episode_num})')
    plt.xlabel('X Position')
    plt.ylabel('Y Position')
    plt.grid(True)
    plt.legend()
    
    # Save the visualization
    plt.savefig(f'ant_logs/trajectory_ep_{episode_num}.png')
    plt.close()

def create_interactive_animation(model_path):
    """Create an alternative to animation for Kaggle notebooks"""
    # Create environment without rendering
    env = gym.make('Ant-v4')
    
    # Get environment dimensions
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    
    # Create a policy and load trained weights
    trained_policy = ActorCritic(state_dim, action_dim, action_std_init=0.1).to(device)
    trained_policy.load_state_dict(torch.load(model_path, map_location=device))
    trained_policy.eval()
    
    state, _ = env.reset()
    
    # Initialize data collection
    timesteps = []
    rewards = []
    positions = []
    velocities = []
    joint_angles = []
    
    # Run the simulation for a fixed number of steps
    max_steps = 500
    for step in range(max_steps):
        timesteps.append(step)
        
        # Get action from policy
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).to(device)
            action, _ = trained_policy.act(state_tensor)
            action = action.detach().cpu().numpy().flatten()
        
        # Take step in environment
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        
        # Store data
        rewards.append(reward)
        positions.append(state[0:2])  # x,y position
        velocities.append(state[13:16])  # velocity
        joint_angles.append(state[7:15])  # joint angles
        
        # Update state
        state = next_state
        
        # Break if done
        if done:
            break
    
    env.close()
    
    # Create dashboard visualization (static) instead of animation
    create_static_dashboard(timesteps, rewards, positions, velocities, joint_angles)
    
    return f'ant_logs/static_dashboard.png'

def create_static_dashboard(timesteps, rewards, positions, velocities, joint_angles):
    """Create a static dashboard visualization with multiple plots"""
    # Create the figure with multiple subplots
    fig = plt.figure(figsize=(20, 16))
    
    # Reward plot
    ax1 = fig.add_subplot(3, 2, 1)
    ax1.plot(timesteps, rewards, 'b-')
    ax1.set_title('Reward over time')
    ax1.set_xlabel('Step')
    ax1.set_ylabel('Reward')
    ax1.grid(True)
    
    # Trajectory plot
    ax2 = fig.add_subplot(3, 2, 2)
    # Color the trajectory based on timestep
    norm = plt.Normalize(0, len(timesteps)-1)
    colors = plt.cm.viridis(norm(range(len(timesteps))))
    
    for i in range(len(positions)-1):
        ax2.plot(
            [positions[i][0], positions[i+1][0]], 
            [positions[i][1], positions[i+1][1]], 
            color=colors[i], 
            linewidth=2
        )
    
    # Add markers for start and end
    ax2.scatter(positions[0][0], positions[0][1], color='green', s=100, label='Start')
    ax2.scatter(positions[-1][0], positions[-1][1], color='red', s=100, label='End')
    ax2.set_title('XY Trajectory')
    ax2.set_xlabel('X Position')
    ax2.set_ylabel('Y Position')
    ax2.grid(True)
    ax2.legend()
    
    # Velocity plot
    ax3 = fig.add_subplot(3, 2, 3)
    ax3.plot(timesteps, [v[0] for v in velocities], 'g-', label='X Velocity')
    ax3.plot(timesteps, [v[1] for v in velocities], 'r-', label='Y Velocity')
    ax3.plot(timesteps, [v[2] for v in velocities], 'b-', label='Z Velocity')
    ax3.set_title('Velocity Components')
    ax3.set_xlabel('Step')
    ax3.set_ylabel('Velocity')
    ax3.legend()
    ax3.grid(True)
    
    # Cumulative reward plot
    ax4 = fig.add_subplot(3, 2, 4)
    cumulative_rewards = np.cumsum(rewards)
    ax4.plot(timesteps, cumulative_rewards, 'r-')
    ax4.set_title('Cumulative Reward')
    ax4.set_xlabel('Step')
    ax4.set_ylabel('Cumulative Reward')
    ax4.grid(True)
    
    # Joint angles plot (4 joints)
    ax5 = fig.add_subplot(3, 2, 5)
    for i in range(4):  # First 4 joints
        ax5.plot(timesteps, [angle[i] for angle in joint_angles], label=f'Joint {i+1}')
    ax5.set_title('Joint Angles (Joints 1-4)')
    ax5.set_xlabel('Step')
    ax5.set_ylabel('Angle (rad)')
    ax5.legend()
    ax5.grid(True)
    
    # Joint angles plot (remaining 4 joints)
    ax6 = fig.add_subplot(3, 2, 6)
    for i in range(4, 8):  # Last 4 joints
        ax6.plot(timesteps, [angle[i-4] for angle in joint_angles], label=f'Joint {i+1}')
    ax6.set_title('Joint Angles (Joints 5-8)')
    ax6.set_xlabel('Step')
    ax6.set_ylabel('Angle (rad)')
    ax6.legend()
    ax6.grid(True)
    
    # Tight layout
    plt.tight_layout()
    
    # Save the figure
    plt.savefig('ant_logs/static_dashboard.png')
    plt.close()
    
    print("Static dashboard visualization saved to ant_logs/static_dashboard.png")


def save_animation(frames, filename, fps=30):
    """Save frames as an MP4 animation"""
    # Ensure the directory exists
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    
    # Create figure and axes
    plt.figure(figsize=(frames[0].shape[1] / 100, frames[0].shape[0] / 100), dpi=100)
    
    # Create the animation
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111)
    ax.axis('off')
    
    def animate(i):
        ax.clear()
        ax.axis('off')
        ax.imshow(frames[i])
        return [ax]
    
    anim = animation.FuncAnimation(fig, animate, frames=len(frames), interval=1000/fps)
    
    # Save the animation
    Writer = animation.writers['ffmpeg']
    writer = Writer(fps=fps, metadata=dict(artist='Ant-v4 MuJoCo Simulation'), bitrate=1800)
    anim.save(filename, writer=writer)
    
    plt.close()
    print(f"Animation saved to {filename}")
    return filename



def create_dashboard_visualization(frames, timesteps, rewards, positions, velocities):
    """Create a comprehensive dashboard visualization with multiple plots"""
    # Create the figure with multiple subplots
    fig = plt.figure(figsize=(20, 12))
    
    # Main animation plot
    ax1 = fig.add_subplot(2, 2, 1)
    ax1.axis('off')
    img = ax1.imshow(frames[0])
    
    # Reward plot
    ax2 = fig.add_subplot(2, 2, 2)
    reward_line, = ax2.plot([], [], 'b-')
    ax2.set_xlim(0, len(frames))
    ax2.set_ylim(min(rewards) - 0.5, max(rewards) + 0.5)
    ax2.set_title('Reward over time')
    ax2.set_xlabel('Step')
    ax2.set_ylabel('Reward')
    ax2.grid(True)
    
    # Trajectory plot
    ax3 = fig.add_subplot(2, 2, 3)
    trajectory, = ax3.plot([], [], 'r-')
    pos_x = [p[0] for p in positions]
    pos_y = [p[1] for p in positions]
    ax3.set_xlim(min(pos_x) - 0.5, max(pos_x) + 0.5)
    ax3.set_ylim(min(pos_y) - 0.5, max(pos_y) + 0.5)
    ax3.set_title('XY Trajectory')
    ax3.set_xlabel('X Position')
    ax3.set_ylabel('Y Position')
    ax3.grid(True)
    
    # Velocity plot
    ax4 = fig.add_subplot(2, 2, 4)
    vel_x, = ax4.plot([], [], 'g-', label='X Velocity')
    vel_y, = ax4.plot([], [], 'r-', label='Y Velocity')
    vel_z, = ax4.plot([], [], 'b-', label='Z Velocity')
    ax4.set_xlim(0, len(frames))
    velocity_data = np.array(velocities)
    y_min = np.min(velocity_data) - 0.5
    y_max = np.max(velocity_data) + 0.5
    ax4.set_ylim(y_min, y_max)
    ax4.set_title('Velocity Components')
    ax4.set_xlabel('Step')
    ax4.set_ylabel('Velocity')
    ax4.legend()
    ax4.grid(True)
    
    # Tight layout
    plt.tight_layout()
    
    # Animation function
    def animate(i):
        img.set_array(frames[i])
        
        # Update reward plot
        reward_line.set_data(timesteps[:i+1], rewards[:i+1])
        
        # Update trajectory plot
        trajectory.set_data([p[0] for p in positions[:i+1]], [p[1] for p in positions[:i+1]])
        
        # Update velocity plot
        vel_x.set_data(timesteps[:i+1], [v[0] for v in velocities[:i+1]])
        vel_y.set_data(timesteps[:i+1], [v[1] for v in velocities[:i+1]])
        vel_z.set_data(timesteps[:i+1], [v[2] for v in velocities[:i+1]])
        
        return img, reward_line, trajectory, vel_x, vel_y, vel_z
    
    # Create animation
    anim = animation.FuncAnimation(fig, animate, frames=len(frames), interval=50, blit=True)
    
    # Save the animation
    Writer = animation.writers['ffmpeg']
    writer = Writer(fps=30, metadata=dict(artist='Ant-v4 Dashboard'), bitrate=1800)
    anim.save('ant_logs/ant_dashboard.mp4', writer=writer)
    
    plt.close()
    print("Dashboard animation saved to ant_logs/ant_dashboard.mp4")


def evaluate_trained_agent(model_path, num_episodes=5, render=True):
    """Evaluate a trained agent and collect performance metrics"""
    # Create directory for evaluation logs
    os.makedirs('ant_eval', exist_ok=True)
    
    # Summary metrics
    all_rewards = []
    all_frames = []
    
    for ep in range(num_episodes):
        print(f"Evaluating episode {ep+1}/{num_episodes}...")
        frames, ep_reward = collect_trajectory_data(model_path, f"eval_{ep}")
        all_rewards.append(ep_reward)
        
        # Store frames from first episode for summary animation
        if ep == 0:
            all_frames = frames
    
    # Print summary statistics
    avg_reward = np.mean(all_rewards)
    std_reward = np.std(all_rewards)
    print(f"Evaluation Results over {num_episodes} episodes:")
    print(f"Average Reward: {avg_reward:.2f} ± {std_reward:.2f}")
    print(f"Min Reward: {min(all_rewards):.2f}, Max Reward: {max(all_rewards):.2f}")
    
    # Create summary plot
    plt.figure(figsize=(10, 6))
    plt.bar(range(num_episodes), all_rewards)
    plt.axhline(avg_reward, color='r', linestyle='--', label=f'Average: {avg_reward:.2f}')
    plt.title('Evaluation Rewards')
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.grid(True)
    plt.legend()
    plt.savefig('ant_eval/evaluation_summary.png')
    
    return all_rewards, all_frames


def create_ant_trajectory_visualization(model_path, output_path="ant_trajectory.png"):
    """
    Create a visualization of the ant's trajectory and metrics without using OpenGL rendering
    
    Parameters:
        model_path (str): Path to the trained model
        output_path (str): Path to save the output visualization
    """
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    import gymnasium as gym
    from matplotlib.animation import FuncAnimation
    import matplotlib
    matplotlib.use('Agg')  # Use non-GUI backend
    
    # Create environment without rendering
    env = gym.make('Ant-v4')
    
    # Get environment dimensions
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    
    # Create a policy and load trained weights
    trained_policy = ActorCritic(state_dim, action_dim, action_std_init=0.1).to(device)
    trained_policy.load_state_dict(torch.load(model_path, map_location=device))
    trained_policy.eval()
    
    # Handle different versions of gym reset API
    try:
        # Try new API (returns state and info)
        state, _ = env.reset()
    except ValueError:
        # Fall back to old API (returns just state)
        state = env.reset()
    
    # Initialize data collection
    timesteps = []
    rewards = []
    positions_x = []
    positions_y = []
    velocities = []
    joint_angles = []
    
    # Run the simulation for a fixed number of steps
    max_steps = 500
    cumulative_reward = 0
    
    for step in range(max_steps):
        timesteps.append(step)
        
        # Get action from policy
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).to(device)
            action, _ = trained_policy.act(state_tensor)
            action = action.detach().cpu().numpy().flatten()
        
        # Take step in environment (handle different step API versions)
        try:
            # Try new API
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
        except ValueError:
            # Fall back to old API
            next_state, reward, done, _ = env.step(action)
        
        # Store data
        cumulative_reward += reward
        rewards.append(cumulative_reward)
        positions_x.append(state[0])  # x position
        positions_y.append(state[1])  # y position
        
        # Extract velocity and joint information
        velocities.append(np.linalg.norm(state[13:16]))  # velocity magnitude
        joint_angles.append(state[7:15])  # joint angles
        
        # Update state
        state = next_state
        
        # Break if done
        if done:
            break
    
    env.close()
    
    # Create multi-panel visualization
    fig = plt.figure(figsize=(15, 12))
    
    # 1. Trajectory plot
    ax1 = fig.add_subplot(2, 2, 1)
    ax1.plot(positions_x, positions_y, 'b-', linewidth=2)
    ax1.plot(positions_x[0], positions_y[0], 'go', markersize=10, label='Start')
    ax1.plot(positions_x[-1], positions_y[-1], 'ro', markersize=10, label='End')
    
    # Add direction arrows every 20 steps
    arrow_indices = range(0, len(positions_x), 20)
    for i in arrow_indices:
        if i+1 < len(positions_x):
            dx = positions_x[i+1] - positions_x[i]
            dy = positions_y[i+1] - positions_y[i]
            ax1.arrow(positions_x[i], positions_y[i], dx, dy, 
                     head_width=0.1, head_length=0.2, fc='black', ec='black')
    
    ax1.set_xlabel('X Position')
    ax1.set_ylabel('Y Position')
    ax1.set_title('Ant Trajectory')
    ax1.legend()
    ax1.grid(True)
    
    # 2. Cumulative reward over time
    ax2 = fig.add_subplot(2, 2, 2)
    ax2.plot(timesteps, rewards, 'g-')
    ax2.set_xlabel('Timesteps')
    ax2.set_ylabel('Cumulative Reward')
    ax2.set_title('Reward Accumulation')
    ax2.grid(True)
    
    # 3. Velocity over time
    ax3 = fig.add_subplot(2, 2, 3)
    ax3.plot(timesteps, velocities, 'r-')
    ax3.set_xlabel('Timesteps')
    ax3.set_ylabel('Velocity Magnitude')
    ax3.set_title('Ant Velocity')
    ax3.grid(True)
    
    # 4. Joint angles heatmap
    ax4 = fig.add_subplot(2, 2, 4)
    joint_angles_array = np.array(joint_angles)
    im = ax4.imshow(joint_angles_array.T, aspect='auto', cmap='viridis')
    ax4.set_xlabel('Timesteps')
    ax4.set_ylabel('Joint Index')
    ax4.set_title('Joint Angles Over Time')
    plt.colorbar(im, ax=ax4, label='Angle (rad)')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    print(f"Visualization saved to {output_path}")
    
    # Create animated version using matplotlib animation
    try:
        fig, ax = plt.figure(figsize=(10, 8)), plt.axes(xlim=(min(positions_x)-1, max(positions_x)+1), 
                                             ylim=(min(positions_y)-1, max(positions_y)+1))
        ax.grid(True)
        ax.set_xlabel('X Position')
        ax.set_ylabel('Y Position')
        ax.set_title('Ant Movement Animation')
        
        line, = ax.plot([], [], 'b-', linewidth=2)
        point, = ax.plot([], [], 'ro', markersize=8)
        time_text = ax.text(0.02, 0.95, '', transform=ax.transAxes)
        
        def init():
            line.set_data([], [])
            point.set_data([], [])
            time_text.set_text('')
            return line, point, time_text
        
        def animate(i):
            line.set_data(positions_x[:i+1], positions_y[:i+1])
            point.set_data(positions_x[i], positions_y[i])
            time_text.set_text(f'Step: {i}, Reward: {rewards[i]:.2f}')
            return line, point, time_text
        
        anim = FuncAnimation(fig, animate, frames=len(positions_x), 
                             init_func=init, blit=True, interval=50)
        
        # Save as MP4 (better supported than GIF in some environments)
        try:
            anim.save('ant_movement.mp4', writer='ffmpeg', fps=30, dpi=100)
            print("Animation saved as ant_movement.mp4")
        except Exception as e:
            print(f"Could not save animation as MP4: {e}")
            # Try saving as GIF instead
            try:
                anim.save('ant_movement.gif', writer='pillow', fps=15, dpi=80)
                print("Animation saved as ant_movement.gif")
            except Exception as e:
                print(f"Could not save animation as GIF: {e}")
    except Exception as e:
        print(f"Could not create animation due to: {e}")
        print("Static visualization is still available.")
    
    return output_path

if __name__ == "__main__":
    print("Starting the process...")

    # Step 1: Train a new Ant-v4 agent
    print("1. Training PPO agent for Ant-v4...")
    trained_agent, training_rewards = train_ant_ppo()
    # Save the training curve data
    np.save('ant_logs/ant_training_rewards.npy', np.array(training_rewards))
    # Save the final model
    torch.save(trained_agent.policy_old.state_dict(), 'ant_models/ant_final_model.pth')
    print("Training complete. Model saved as 'ant_models/ant_final_model.pth'")

    
    # Step 2: Evaluate the trained agent
    model_path = 'ant_models/ant_final_model.pth'  # Default path to the trained model
    print("2. Evaluating the trained agent...")
    num_episodes = 50  # Default episodes
    rewards, _ = evaluate_trained_agent(model_path, num_episodes)
    print(f"Evaluation complete. Rewards: {rewards}")

    
    # Step 3: Create a comprehensive animation
    print("3. Creating comprehensive animation...")
    animation_path = create_interactive_animation(model_path)
    print(f"Animation created successfully! Saved to {animation_path}")

    # Step 4 Create ant trajectory visualisation
    print("4. Creating ant trajectory visualization...")
    output_path = create_ant_trajectory_visualization(model_path)
    print(f"Ant trajectory visualization created successfully! Saved to {output_path}")


