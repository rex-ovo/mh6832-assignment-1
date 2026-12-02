"""Task 2 policy iteration and exact evaluation of frozen policies."""

import numpy as np
from matplotlib.ticker import MaxNLocator

from task1_value_iteration import (
    FEASIBLE, GAMMA, GRID, NAMES, START_STATE, bellman_actions,
    exact_model, make_plot, save_plot, value_iteration,
)


TIE_TOL = 1e-12
EVAL_TOL = 1e-12
AGREEMENT_TOL = 2e-10
INITIAL_POLICY = np.full(len(GRID), NAMES.index("D5"), dtype=int)
TABLE_WEALTH = (800, 1000, 1200, 1500)


def policy_probabilities(greedy, epsilon=0.0):
    probabilities = epsilon * FEASIBLE / FEASIBLE.sum(axis=1, keepdims=True)
    probabilities[np.arange(len(GRID)), greedy] += 1 - epsilon
    return probabilities


def evaluate(rewards, transitions, probabilities):
    reward = np.einsum("sa,sa->s", probabilities, rewards)
    transition = np.einsum("sa,sat->st", probabilities, transitions)
    system = np.eye(len(GRID)) - GAMMA * transition
    values = np.linalg.solve(system, reward)
    if np.max(np.abs(system @ values - reward)) > EVAL_TOL:
        raise ArithmeticError("Policy evaluation residual exceeds tolerance")
    return values


def policy_iteration(rewards, transitions):
    policy = INITIAL_POLICY.copy()
    rows = np.arange(len(GRID))
    policies, history = [], []
    while True:
        values = evaluate(rewards, transitions, policy_probabilities(policy))
        policies.append(policy.copy())
        history.append(values[START_STATE])
        q = bellman_actions(rewards, transitions, values)
        best = q.argmax(axis=1)
        keep = q[rows, best] - q[rows, policy] <= TIE_TOL
        improved = np.where(keep, policy, best)
        if np.array_equal(improved, policy):
            return values, policies, history
        policy = improved


def main():
    rewards, transitions = exact_model()
    values, policies, history = policy_iteration(rewards, transitions)
    vi_values, vi_greedy, _, _ = value_iteration(rewards, transitions)
    difference = np.max(np.abs(values - vi_values))
    if difference > AGREEMENT_TOL:
        raise ArithmeticError("Value iteration and policy iteration disagree")
    q = bellman_actions(rewards, transitions, values)
    distinct = np.flatnonzero(policies[-1] != vi_greedy)
    for state in distinct:
        if abs(q[state, policies[-1][state]] - q[state, vi_greedy[state]]) > AGREEMENT_TOL:
            raise ArithmeticError("Different greedy choices are not numerical ties")

    fig, ax = make_plot("Policy round $j$", r"$v_{\pi_j}(x_0)$")
    ax.plot(range(len(history)), history, "o-", color="#174778", linewidth=1.8)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    save_plot(fig, "policy_iteration.pdf")
    print("round values:", ", ".join(f"{value:.10f}" for value in history))
    print(f"maximum VI/PI value difference={difference:.6g}")
    print("wealth | initial | after first improvement | final")
    for wealth in TABLE_WEALTH:
        state = np.searchsorted(GRID, wealth)
        selected = (policies[0], policies[min(1, len(policies) - 1)], policies[-1])
        print(f"{wealth/100:g} | " + " | ".join(NAMES[p[state]] for p in selected))
    print("wealth levels with tied differing choices:", (GRID[distinct] / 100).tolist())


if __name__ == "__main__":
    main()
