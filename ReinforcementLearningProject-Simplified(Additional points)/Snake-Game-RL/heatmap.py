import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Parameters for the 10x10 simplified environment
GRID_SIZE = 10
GAMMA = 0.9
WALL_PENALTY = -30
STEP_REWARD = 0

# Actions: 0: Up, 1: Right, 2: Down, 3: Left
ACTIONS = [(-1, 0), (0, 1), (1, 0), (0, -1)]
ACTION_ARROWS = ['↑', '→', '↓', '←']


def get_transitions(state, action):
    """
    Returns list of (probability, next_state, reward)
    Adding 10% slip chance to make wall proximity dangerous.
    """
    transitions = []
    # 80% chance to go in intended direction, 10% to slip left, 10% to slip right
    for prob, a in [(0.8, action), (0.1, (action - 1) % 4), (0.1, (action + 1) % 4)]:
        r, c = state
        dr, dc = ACTIONS[a]
        new_r, new_c = r + dr, c + dc

        if new_r < 0 or new_r >= GRID_SIZE or new_c < 0 or new_c >= GRID_SIZE:
            transitions.append((prob, state, WALL_PENALTY))
        else:
            transitions.append((prob, (new_r, new_c), STEP_REWARD))
    return transitions


def policy_iteration():
    V = np.zeros((GRID_SIZE, GRID_SIZE))
    policy = np.random.choice(4, size=(GRID_SIZE, GRID_SIZE))

    is_policy_stable = False

    while not is_policy_stable:
        # 1. Policy Evaluation
        while True:
            delta = 0
            for r in range(GRID_SIZE):
                for c in range(GRID_SIZE):
                    v = V[r, c]
                    a = policy[r, c]
                    new_v = 0
                    for prob, next_state, reward in get_transitions((r, c), a):
                        new_v += prob * (reward + GAMMA * V[next_state[0], next_state[1]])
                    V[r, c] = new_v
                    delta = max(delta, abs(v - V[r, c]))
            if delta < 1e-4:
                break

        # 2. Policy Improvement
        is_policy_stable = True
        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE):
                old_action = policy[r, c]
                action_values = []
                for a in range(4):
                    val = 0
                    for prob, next_state, reward in get_transitions((r, c), a):
                        val += prob * (reward + GAMMA * V[next_state[0], next_state[1]])
                    action_values.append(val)

                best_action = np.argmax(action_values)
                policy[r, c] = best_action
                if old_action != best_action:
                    is_policy_stable = False

    return V, policy


# Run the algorithm
V_optimal, policy_optimal = policy_iteration()

# Plotting the Heatmap and Arrows
plt.figure(figsize=(10, 8))
ax = sns.heatmap(V_optimal, annot=False, cmap="YlOrRd", cbar_kws={'label': 'State Value (V)'}, square=True)

for r in range(GRID_SIZE):
    for c in range(GRID_SIZE):
        arrow = ACTION_ARROWS[policy_optimal[r, c]]
        # Use white arrows on dark backgrounds and black arrows on light backgrounds
        text_color = 'white' if V_optimal[r, c] < np.min(V_optimal) * 0.5 else 'black'
        ax.text(c + 0.5, r + 0.5, arrow, ha='center', va='center', fontsize=20, color=text_color)

plt.title("Policy Iteration: State Values Heatmap & Optimal Policy", fontsize=16)
plt.show()