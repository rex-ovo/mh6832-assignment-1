"""Market definition, exact finite MDP, and Task 1 value iteration."""

from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# Wealth is stored in cents; holdings are in units of half a dollar.
LOW, START, HIGH, STEP = 800, 1200, 1600, 50
GRID = np.arange(LOW, HIGH, STEP)
START_STATE = (START - LOW) // STEP
ALPHA, GAMMA = 0.12, 0.94
UP_PERCENT, DOWN_PERCENT = 24, -18
UP_PROB = np.arange(42, 62, 2) / 100
NAMES = ("D5", "S5", "D8", "D10")
HOLDINGS = np.array([
    [1] * 10,
    [0] * 9 + [10],
    [0] * 2 + [2] * 8,
    [0] * 6 + [5] * 4,
])
BUDGET = 50 * HOLDINGS.sum(axis=1)
FEASIBLE = GRID[:, None] >= BUDGET
ACTIONS = tuple(np.flatnonzero(row).tolist() for row in FEASIBLE)
ETA = 1e-11
OUTPUT = Path(__file__).resolve().parent / "results"


def utility(cents):
    return -np.expm1(-ALPHA * cents / 100)


def exact_model():
    """Expected immediate rewards and transition probabilities within the grid."""
    outcomes = np.array(list(product((False, True), repeat=len(UP_PROB))))
    probability = np.prod(np.where(outcomes, UP_PROB, 1 - UP_PROB), axis=1)
    returns = np.where(outcomes, UP_PERCENT, DOWN_PERCENT)
    gains = (returns @ HOLDINGS.T) // 2
    rewards = np.zeros(FEASIBLE.shape)
    transitions = np.zeros((*FEASIBLE.shape, len(GRID)))
    for state, action in zip(*np.nonzero(FEASIBLE)):
        wealth = GRID[state] + gains[:, action]
        rewards[state, action] = probability @ utility(wealth)
        continuing = (wealth >= LOW) & (wealth < HIGH)
        successors = (wealth[continuing] - LOW) // STEP
        transitions[state, action] = np.bincount(
            successors, weights=probability[continuing], minlength=len(GRID)
        )
    return rewards, transitions


def bellman_actions(rewards, transitions, values):
    return np.where(FEASIBLE, rewards + GAMMA * (transitions @ values), -np.inf)


def value_iteration(rewards, transitions):
    values = np.zeros(len(GRID))
    history = [values[START_STATE]]
    while True:
        updated = bellman_actions(rewards, transitions, values).max(axis=1)
        history.append(updated[START_STATE])
        delta = np.max(np.abs(updated - values))
        values = updated
        if delta <= ETA:
            break
    greedy = bellman_actions(rewards, transitions, values).argmax(axis=1)
    return values, greedy, history, delta


def make_plot(x_label, y_label):
    fig, ax = plt.subplots(figsize=(6.4, 2.05), layout="constrained")
    ax.set(xlabel=x_label, ylabel=y_label)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#d9e2ec", linewidth=0.7)
    ax.set_axisbelow(True)
    return fig, ax


def save_plot(fig, filename):
    OUTPUT.mkdir(exist_ok=True)
    fig.savefig(OUTPUT / filename, metadata={"CreationDate": None})
    plt.close(fig)


def main():
    rewards, transitions = exact_model()
    values, greedy, history, delta = value_iteration(rewards, transitions)
    fig, ax = make_plot("Sweep $k$", "$v_k(x_0)$")
    ax.plot(range(len(history)), history, color="#174778", linewidth=1.8)
    save_plot(fig, "value_iteration.pdf")
    print(f"sweeps={len(history)-1}, delta={delta:.3g}, eta={ETA:g}")
    print(f"v(x0)={values[START_STATE]:.10f}, portfolio={NAMES[greedy[START_STATE]]}")


if __name__ == "__main__":
    main()
