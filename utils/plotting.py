import matplotlib.pyplot as plt


def plot_rewards(rewards):

    plt.plot(rewards, marker="o")
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.title("Episode Rewards")
    plt.show()
