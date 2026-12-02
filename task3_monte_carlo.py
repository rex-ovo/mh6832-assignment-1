"""Task 3 first-visit Monte Carlo control with two exploration schemes."""

import numpy as np
from matplotlib.ticker import StrMethodFormatter

from task1_value_iteration import (
    ACTIONS, DOWN_PERCENT, FEASIBLE, GAMMA, GRID, HIGH, HOLDINGS, LOW,
    NAMES, START_STATE, STEP, UP_PERCENT, UP_PROB, exact_model, make_plot,
    save_plot, utility,
)
from task2_policy_iteration import (
    INITIAL_POLICY, evaluate, policy_iteration, policy_probabilities,
)


CHECKPOINTS = (100, 1000, 5000, 20000, 60000)
RUNS = (("Exploring starts", None, 683201),
        ("Epsilon = 0.05", 0.05, 683202),
        ("Epsilon = 0.20", 0.20, 683203))
PILOT_EPISODES, PILOT_SEED = 1000, 683200
TEST_EPISODES = 10000
TEST_SEEDS = (683204, 683205)
PAIRS = tuple((x, a) for x, actions in enumerate(ACTIONS) for a in actions)
LOW_EXIT, HIGH_EXIT = -1, -2


def make_sampler():
    """Cache the reward and next state for each possible sampled gain."""
    table = {}
    for state, action in PAIRS:
        total = int(HOLDINGS[action].sum())
        up = np.arange(total + 1)
        gains = (DOWN_PERCENT * total + (UP_PERCENT - DOWN_PERCENT) * up) // 2
        raw_wealth = GRID[state] + gains
        successor = np.where(raw_wealth < LOW, LOW_EXIT, np.where(
            raw_wealth >= HIGH, HIGH_EXIT, (raw_wealth - LOW) // STEP
        ))
        table[state, action] = list(zip(utility(raw_wealth).tolist(), successor.tolist()))
    return table


def run_episode(rng, sampler, greedy, epsilon=0.0, exploring_start=False):
    state = START_STATE
    action = None
    if exploring_start:
        state, action = PAIRS[rng.integers(len(PAIRS))]
    episode = []
    while state >= 0:
        if action is None:
            action = greedy[state]
            if epsilon and rng.random() < epsilon:
                feasible = ACTIONS[state]
                action = feasible[rng.integers(len(feasible))]
        up = rng.random(len(UP_PROB)) < UP_PROB
        weighted_up = HOLDINGS[action] @ up
        reward, successor = sampler[state, action][weighted_up]
        episode.append((state, action, reward))
        state, action = successor, None
    return episode, state


def train(sampler, epsilon, seed):
    rng = np.random.default_rng(seed)
    greedy = INITIAL_POLICY.tolist()
    counts = np.zeros(FEASIBLE.shape, dtype=int)
    q = np.where(FEASIBLE, 0.0, -np.inf)
    frozen = []
    for n in range(1, CHECKPOINTS[-1] + 1):
        episode, _ = run_episode(rng, sampler, greedy, epsilon or 0.0, epsilon is None)
        returns = []
        future = 0.0
        for _, _, reward in reversed(episode):
            future = reward + GAMMA * future
            returns.append(future)

        # Traverse forward so the update uses the earliest occurrence of each pair.
        seen = set()
        for (state, action, _), first_return in zip(episode, reversed(returns)):
            pair = state, action
            if pair in seen:
                continue
            seen.add(pair)
            counts[pair] += 1
            q[pair] += (first_return - q[pair]) / counts[pair]
        for state in {state for state, _ in seen}:
            greedy[state] = int(q[state].argmax())
        if n in CHECKPOINTS:
            frozen.append(np.array(greedy))
    return frozen


def exit_test(sampler, greedy, epsilon, seed, episodes):
    rng = np.random.default_rng(seed)
    upper_count, lengths = 0, []
    for _ in range(episodes):
        episode, terminal = run_episode(rng, sampler, greedy, epsilon)
        upper_count += terminal == HIGH_EXIT
        lengths.append(len(episode))
    upper_fraction = upper_count / episodes
    return 1 - upper_fraction, upper_fraction, np.mean(lengths), max(lengths)


def main():
    sampler = make_sampler()
    pilot = exit_test(sampler, INITIAL_POLICY, 1.0, PILOT_SEED, PILOT_EPISODES)
    print(f"Uniform-policy pilot: mean weeks={pilot[2]:.4f}, max weeks={pilot[3]}", flush=True)
    rewards, transitions = exact_model()
    optimal, _, _ = policy_iteration(rewards, transitions)
    fig, ax = make_plot("Training episodes $n$ (log scale)", "Optimality gap")
    ax.set_xscale("log")
    ax.set_xticks(CHECKPOINTS)
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.tick_params(axis="x", which="minor", bottom=False)

    final_policies = []
    for (label, epsilon, seed), color, marker in zip(
        RUNS, ("#174778", "#ad481f", "#207263"), ("o", "s", "^")
    ):
        policies = train(sampler, epsilon, seed)
        final_policies.append(policies[-1])
        gaps = []
        for n, greedy in zip(CHECKPOINTS, policies):
            probabilities = policy_probabilities(greedy, epsilon or 0.0)
            values = evaluate(rewards, transitions, probabilities)
            gap = optimal[START_STATE] - values[START_STATE]
            gaps.append(gap)
            print(f"{label}, n={n}: gap={gap:.8f}, greedy={NAMES[greedy[START_STATE]]}", flush=True)
        ax.plot(CHECKPOINTS, gaps, color=color, marker=marker, label=label, linewidth=1.5)
    ax.legend(frameon=False, fontsize=8)
    save_plot(fig, "exploration_sensitivity.pdf")

    print(f"Fresh episodes per policy: {TEST_EPISODES}")
    for index, seed in enumerate(TEST_SEEDS):
        label, epsilon, _ = RUNS[index]
        greedy = final_policies[index]
        lower, upper, weeks, _ = exit_test(sampler, greedy, epsilon or 0.0, seed, TEST_EPISODES)
        start_mix = policy_probabilities(greedy, epsilon or 0.0)[START_STATE]
        print(f"{label}: lower={lower:.4f}, upper={upper:.4f}, mean weeks={weeks:.4f}")
        print("  x0 policy:", dict(zip(NAMES, start_mix.tolist())))


if __name__ == "__main__":
    main()
