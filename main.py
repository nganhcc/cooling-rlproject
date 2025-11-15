from envs import DataCenterEnv
from agents import RuleBasedAgent
from utils import run_simulation, plot_rewards

if __name__ == "__main__":
    env = DataCenterEnv(n_racks=3)
    agent = RuleBasedAgent(env=env, n_racks=3)

    rewards = run_simulation(env, agent, num_episodes=10, log_path="logs/run.csv")
    plot_rewards(rewards)
