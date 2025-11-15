import csv


def run_simulation(env, agent, num_episodes=10, log_path="logs/run.csv"):
    episode_rewards = []

    # Open CSV file for logging
    with open(log_path, mode="w", newline="") as f:
        writer = csv.writer(f)
        # header
        writer.writerow(["episode", "step", "state", "action", "reward", "done"])

        for ep in range(num_episodes):
            state, _ = env.reset()
            done = False
            total_reward = 0
            step = 0

            while not done:
                action = agent.get_action(state)  # rule-based
                next_state, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated

                # Log to file
                writer.writerow([ep, step, state, action, reward, done])

                total_reward += reward
                state = next_state
                step += 1

            episode_rewards.append(total_reward)
            print(f"Episode {ep} finished with total reward {total_reward}")

    return episode_rewards
