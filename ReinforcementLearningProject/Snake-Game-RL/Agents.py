import numpy as np
from abc import ABC, abstractmethod
from tqdm import tqdm
import matplotlib.pyplot as plt
import pygame
import sys

class Agent(ABC):
    def __init__(self, env):
        self.env = env

    @abstractmethod
    def select_action(self, state):
        """Select an action based on the current policy or value function."""
        pass

    @abstractmethod
    def update(self, *args, **kwargs):
        """
        Update the agent's policy or value function.
        For Policy Iteration, this could include Policy Evaluation and Policy Improvement.
        For Q-Learning and SARSA, this would update the Q-values.
        """
        pass

    def train(self, episodes):
        """
        Train the agent over multiple episodes.
        The child classes can override this method to handle specific training processes.
        """
        pass


class QLearningAgent(Agent):
    def __init__(self, game_env, learning_rate, discount_factor, exploration_rate, epsilon_decay_rate=0.95,
                 min_epsilon=0.01):
        super().__init__(game_env)
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.exploration_rate = exploration_rate
        self.epsilon_decay_rate = epsilon_decay_rate
        self.min_epsilon = min_epsilon
        self.action_space = list(range(3))
        self.q_table = {}
        self.training_error = []  

    def select_action(self, state):
        """Epsilon-greedy action selection."""
        if state not in self.q_table:
            self.q_table[state] = {action: 0.0 for action in range(len(self.action_space))}

        if np.random.rand() < self.exploration_rate:
            random_action = np.random.choice(self.action_space)
            return random_action

        q_values = self.q_table[state]
        max_q = max(q_values.values())
        best_actions = [action for action, q in q_values.items() if q == max_q]
        best_action = np.random.choice(best_actions)
        return best_action

    def update(self, state, action, reward, next_state, done):
        """Update Q-table using the Q-learning formula."""
        if state not in self.q_table:
            self.q_table[state] = {a: 0.0 for a in range(len(self.action_space))}
        if next_state not in self.q_table:
            self.q_table[next_state] = {a: 0.0 for a in range(len(self.action_space))}

        if done:
            max_next_q = 0.0
        else:
            max_next_q = max(self.q_table[next_state].values())

        
        td_error = reward + (self.discount_factor * max_next_q) - self.q_table[state][action]

        
        self.training_error.append(abs(td_error))

        
        self.q_table[state][action] += self.learning_rate * td_error

    def adjust_exploration_rate(self):
        """Decay exploration rate after each episode."""
        self.exploration_rate = max(self.min_epsilon, self.exploration_rate * self.epsilon_decay_rate)

    def train(self, episodes, display_game=False, plot_scores=True, display=True):
        """Train the agent on the given environment."""
        train_scores = []

        for _ in tqdm(range(episodes), desc="Training Progress (Q-Learning)"):
            state = self.env.reset()
            done = False
            score = 0
            while not done:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        pygame.quit()
                        exit()
                if display_game:
                    self.env.render()

                action = self.select_action(state)
                next_state, reward, done = self.env.step(action)
                self.update(state, action, reward, next_state, done)

                state = next_state
                score += reward

            self.adjust_exploration_rate()
            train_scores.append(score)

        if plot_scores:
            print("Number of states:", len(self.q_table))
            self.plot_train_rewards(train_scores)
            
            self.plot_td_error()

        return self.q_table

    def plot_train_rewards(self, train_scores):
        plt.figure(figsize=(10, 5))
        smoothing_window = 20
        smoothed_train_scores = np.convolve(train_scores, np.ones(smoothing_window) / smoothing_window, mode="same")
        train_episodes = np.arange(1, len(train_scores) + 1)
        plt.plot(train_episodes, smoothed_train_scores, label="Q-Learning Training Scores", linewidth=1.5, color="blue")
        plt.xlabel("Episodes", fontsize=12)
        plt.ylabel("Average Reward", fontsize=12)
        plt.title("Q-Learning Training Rewards Over Episodes", fontsize=14)
        plt.legend(loc="best", fontsize=10)
        plt.grid(True, linestyle="--", alpha=0.7)
        plt.tight_layout()
        plt.show()

    def plot_td_error(self):
        """رسم نمودار خطای زمان‌بندی تفاضلی در طول آموزش"""
        plt.figure(figsize=(10, 5))
        
        smoothing_window = 500
        if len(self.training_error) > smoothing_window:
            smoothed_error = np.convolve(self.training_error, np.ones(smoothing_window) / smoothing_window,
                                         mode="valid")
        else:
            smoothed_error = self.training_error

        plt.plot(smoothed_error, label="TD Error (Absolute)", linewidth=1.2, color="orange")
        plt.xlabel("Steps / Transitions", fontsize=12)
        plt.ylabel("TD Error Value", fontsize=12)
        plt.title("TD Error Convergence Over Training Steps", fontsize=14)
        plt.legend(loc="best", fontsize=10)
        plt.grid(True, linestyle="--", alpha=0.7)
        plt.tight_layout()
        plt.show()

    def play_final_game(self):
        menu_options = "Press 1 to Play Game, 2 to Exit"
        self.env.final_show(self, menu_options)
        clock = pygame.time.Clock()
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    self.handle_key_press(event.key, menu_options)
            clock.tick(20)
        pygame.quit()
        sys.exit()

    def handle_key_press(self, key, menu_options):
        if key == pygame.K_1:
            self.env.final_show(self, menu_options)
        elif key == pygame.K_2:
            pygame.quit()
            sys.exit()


class SarsaAgent(Agent):
    def __init__(self, game_env, learning_rate, discount_factor, exploration_rate, epsilon_decay_rate=0.95,
                 min_epsilon=0.01):
        super().__init__(game_env)
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.exploration_rate = exploration_rate
        self.epsilon_decay_rate = epsilon_decay_rate
        self.min_epsilon = min_epsilon
        self.action_space = list(range(3))
        self.q_table = {}
        self.training_error = []  

    def select_action(self, state):
        """Epsilon-greedy action selection."""
        if state not in self.q_table:
            self.q_table[state] = {action: 0.0 for action in range(len(self.action_space))}

        if np.random.rand() < self.exploration_rate:
            random_action = np.random.choice(self.action_space)
            return random_action

        q_values = self.q_table[state]
        max_q = max(q_values.values())
        best_actions = [action for action, q in q_values.items() if q == max_q]
        best_action = np.random.choice(best_actions)
        return best_action

    def update(self, state, action, reward, next_state, next_action, done):
        """Update Q-table using the SARSA formula."""
        if state not in self.q_table:
            self.q_table[state] = {a: 0.0 for a in range(len(self.action_space))}
        if next_state not in self.q_table:
            self.q_table[next_state] = {a: 0.0 for a in range(len(self.action_space))}

        if done:
            next_q = 0.0
        else:
            next_q = self.q_table[next_state][next_action]

        
        td_error = reward + (self.discount_factor * next_q) - self.q_table[state][action]

        self.training_error.append(abs(td_error))
        self.q_table[state][action] += self.learning_rate * td_error

    def adjust_exploration_rate(self):
        """Decay exploration rate after each episode."""
        self.exploration_rate = max(self.min_epsilon, self.exploration_rate * self.epsilon_decay_rate)

    def train(self, episodes, display_game=False, plot_scores=True, display=True):
        """Train the agent using SARSA algorithm."""
        train_scores = []

        for _ in tqdm(range(episodes), desc="Training Progress (SARSA)"):
            state = self.env.reset()
            action = self.select_action(state)
            done = False
            score = 0

            while not done:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        pygame.quit()
                        exit()
                if display_game:
                    self.env.render()

                next_state, reward, done = self.env.step(action)
                next_action = self.select_action(next_state)
                self.update(state, action, reward, next_state, next_action, done)

                state = next_state
                action = next_action
                score += reward

            self.adjust_exploration_rate()
            train_scores.append(score)

        if plot_scores:
            print("Number of states (SARSA):", len(self.q_table))
            self.plot_train_rewards(train_scores)
            self.plot_td_error()  

        return self.q_table

    def plot_train_rewards(self, train_scores):
        plt.figure(figsize=(10, 5))
        smoothing_window = 20
        smoothed_train_scores = np.convolve(train_scores, np.ones(smoothing_window) / smoothing_window, mode="same")
        train_episodes = np.arange(1, len(train_scores) + 1)
        plt.plot(train_episodes, smoothed_train_scores, label="SARSA Training Scores", linewidth=1.5, color="green")
        plt.xlabel("Episodes", fontsize=12)
        plt.ylabel("Average Reward", fontsize=12)
        plt.title("SARSA Training Rewards Over Episodes", fontsize=14)
        plt.legend(loc="best", fontsize=10)
        plt.grid(True, linestyle="--", alpha=0.7)
        plt.tight_layout()
        plt.show()

    def plot_td_error(self):
        
        plt.figure(figsize=(10, 5))
        smoothing_window = 500
        if len(self.training_error) > smoothing_window:
            smoothed_error = np.convolve(self.training_error, np.ones(smoothing_window) / smoothing_window,
                                         mode="valid")
        else:
            smoothed_error = self.training_error

        plt.plot(smoothed_error, label="TD Error (SARSA - Absolute)", linewidth=1.2, color="purple")
        plt.xlabel("Steps / Transitions", fontsize=12)
        plt.ylabel("TD Error Value", fontsize=12)
        plt.title("SARSA TD Error Convergence Over Training Steps", fontsize=14)
        plt.legend(loc="best", fontsize=10)
        plt.grid(True, linestyle="--", alpha=0.7)
        plt.tight_layout()
        plt.show()

    def play_final_game(self):
        menu_options = "Press 1 to Play Game, 2 to Exit"
        self.env.final_show(self, menu_options)
        clock = pygame.time.Clock()
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    self.handle_key_press(event.key, menu_options)
            clock.tick(20)
        pygame.quit()
        sys.exit()

    def handle_key_press(self, key, menu_options):
        if key == pygame.K_1:
            self.env.final_show(self, menu_options)
        elif key == pygame.K_2:
            pygame.quit()
            sys.exit()

class PolicyIterationAgent(Agent):
    def __init__(self, game_env, discount_factor=0.99, threshold=1e-4):
        super().__init__(game_env)
        self.discount_factor = discount_factor
        self.threshold = threshold
        self.action_space = list(range(3))
        self.V = {}  
        self.policy = {}   
        self._initialize_states()

    def _initialize_states(self):
        """
        فضای حالت بازی مار بر اساس ۵ متغیر تعریف شده است:
        obs_s, obs_l, obs_r: مقادیر 0 (خالی)، 1 (غذا)، 2 (مانع)
        food_qx, food_qy: مقادیر 0، 1، 2 (موقعیت نسبی غذا)
        مجموع کل حالت‌های ممکن: 3*3*3*3*3 = 243 حالت
        """
        for obs_s in [0, 1, 2]:
            for obs_l in [0, 1, 2]:
                for obs_r in [0, 1, 2]:
                    for food_qx in [0, 1, 2]:
                        for food_qy in [0, 1, 2]:
                            state = (obs_s, obs_l, obs_r, food_qx, food_qy)
                            self.V[state] = 0.0
                            # مقداردهی اولیه سیاست به صورت کاملا تصادفی
                            self.policy[state] = np.random.choice(self.action_space)

    def select_action(self, state):
        """انتخاب اکشن صرفا بر اساس سیاست نهایی به دست آمده"""
        if state not in self.policy:
            return np.random.choice(self.action_space)
        return self.policy[state]

    def _get_transition_prob_and_reward(self, state, action):
        """
        این تابع برای مدل‌سازی دینامیک محیط در الگوریتم‌های MDP نیاز است.
        از آنجایی که ما به کد داخلی محیط (مانند موقعیت دقیق مار و سیب) برای شبیه‌سازی
        هر حالت دلخواه دسترسی مستقیم نداریم، پیاده‌سازی دقیق این بخش در این محیط امکان‌پذیر نیست.
        این دقیقاً همان دلیلی است که استاد خواسته در گزارش تحلیل کنید!
        """
        # (prob, next_state, reward)
        
        pass

    def update(self):
        """الگوریتم Policy Iteration نیازی به این متد به شکل Q-learning ندارد و در train هندل می‌شود."""
        pass

    def policy_evaluation(self):
        """مرحله ارزیابی سیاست (محاسبه ارزش حالت‌ها V(s))"""
        while True:
            delta = 0
            for state in self.V.keys():
                v_old = self.V[state]
                action = self.policy[state]

           
                
                new_v = 0.0
                """
                transitions = self._get_transition_prob_and_reward(state, action)
                for prob, next_state, reward in transitions:
                    new_v += prob * (reward + self.discount_factor * self.V[next_state])
                """
                # self.V[state] = new_v
                # delta = max(delta, abs(v_old - self.V[state]))

            

    def policy_improvement(self):
      
        policy_stable = True
        for state in self.V.keys():
            old_action = self.policy[state]

           
            best_action = old_action
            """
            best_value = float('-inf')
            for action in self.action_space:
                action_value = 0.0
                transitions = self._get_transition_prob_and_reward(state, action)
                for prob, next_state, reward in transitions:
                    action_value += prob * (reward + self.discount_factor * self.V[next_state])

                if action_value > best_value:
                    best_value = action_value
                    best_action = action
            """
            # self.policy[state] = best_action

            if old_action != best_action:
                policy_stable = False

        return policy_stable

    def train(self, episodes=None, display_game=False, plot_scores=False, display=False):
        
        print("Starting Policy Iteration...")
        iteration = 0
        while True:
            iteration += 1
            print(f"Iteration {iteration}: Policy Evaluation...")
            self.policy_evaluation()

            print(f"Iteration {iteration}: Policy Improvement...")
            is_stable = self.policy_improvement()

            if is_stable or iteration > 10:  
                break

        return self.policy