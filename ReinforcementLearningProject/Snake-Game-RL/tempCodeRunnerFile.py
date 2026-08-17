import argparse
from Graphics.SnakeGameEnv import SnakeEnv
from Agents import QLearningAgent, SarsaAgent
import pandas as pd
import pygame


def main(args):
    args.display = False
    args.episodes = 500

    pygame.init()

    # =========================
    # ENV 1: TRAINING (440)
    # =========================
    environment = SnakeEnv()
    environment.set_size(440, 440)
    environment.speed = 30

    learner = QLearningAgent(
        game_env=environment,
        learning_rate=args.learning_rate,
        discount_factor=args.discount_factor,
        exploration_rate=args.exploration_rate,
        epsilon_decay_rate=args.epsilon_decay_rate,
        min_epsilon=args.min_epsilon
    )

    q_table = learner.train(
        episodes=args.episodes,
        display_game=args.display,
        plot_scores=args.plot_scores,
        display=args.display
    )

    if q_table is None:
        print("The Q-learning method returned None. Check the implementation.")

    q_table_df = pd.DataFrame(
        [(state_action[0], state_action[1], value) for state_action, value in q_table.items()],
        columns=["State", "Action", "Value"]
    )

    print("Q-table DataFrame:\n%s", q_table_df)

    # =========================
    # ENV 2: TESTING (660)
    # =========================
    if args.final_show:
        print("Playing final game on 660x660 environment")

        test_env = SnakeEnv()
        test_env.set_size(660, 660)

        learner.env = test_env

        learner.exploration_rate = 0  # مهم: حذف random actions

        learner.play_final_game()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train or evaluate an RL agent for Snake.")
    parser.add_argument("--load_existing_policy", action="store_true", default=False, help="Load existing policy.")
    parser.add_argument("--display", action="store_true", default=True, help="Display the game during training.")
    parser.add_argument("--final_show", action="store_true", default=True, help="Play final game.")
    parser.add_argument("--plot_scores", action="store_true", default=True, help="Plot training scores.")

    parser.add_argument("--episodes", type=int, default=500, help="Number of training episodes.")
    parser.add_argument("--learning_rate", type=float, default=0.1, help="Learning rate.")
    parser.add_argument("--discount_factor", type=float, default=0.99, help="Discount factor.")
    parser.add_argument("--exploration_rate", type=float, default=1.0, help="Initial exploration rate.")
    parser.add_argument("--epsilon_decay_rate", type=float, default=0.95, help="Decay rate.")
    parser.add_argument("--min_epsilon", type=float, default=0.01, help="Minimum epsilon.")

    args = parser.parse_args()
    main(args)