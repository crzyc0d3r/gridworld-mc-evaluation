"""Monte Carlo policy evaluation on the 4x4 gridworld.

Estimates the state-value function v_pi of the equiprobable random policy
purely from sampled episodes -- no access to the transition model -- and
compares the estimate against the exact solution of the Bellman
expectation equation.

Both classic variants are implemented:

* first-visit MC: for each episode, a state's return counts only the
  first time the state appears in the episode.
* every-visit MC: every occurrence of the state contributes its return.

Usage:
    python mc_eval.py                       # 20k episodes, both variants
    python mc_eval.py --episodes 50000
    python mc_eval.py --gamma 0.9
    python mc_eval.py --plot                # also save mc_convergence.png
"""

from __future__ import annotations

import argparse

import numpy as np

import mdp


def mc_policy_evaluation(
    policy,
    n_episodes: int = 20000,
    gamma: float = 1.0,
    first_visit: bool = True,
    seed: int = 0,
    snapshot_every: int | None = None,
):
    """Return (value_estimate, snapshots).

    snapshots is a list of (episode_number, value_vector) pairs, recorded
    every `snapshot_every` episodes so convergence can be inspected.
    """
    rng = np.random.default_rng(seed)
    returns_sum = np.zeros(mdp.N_STATES)
    returns_cnt = np.zeros(mdp.N_STATES)
    snapshots = []

    for episode in range(1, n_episodes + 1):
        trajectory = mdp.sample_episode(policy, rng)

        # Walk backwards to compute the discounted return G_t for every step.
        G = 0.0
        returns = []
        for state, _action, reward in reversed(trajectory):
            G = gamma * G + reward
            returns.append((state, G))
        returns.reverse()  # chronological order again

        if first_visit:
            seen = set()
            for state, G in returns:
                if state in seen:
                    continue
                seen.add(state)
                returns_sum[state] += G
                returns_cnt[state] += 1
        else:
            for state, G in returns:
                returns_sum[state] += G
                returns_cnt[state] += 1

        if snapshot_every and episode % snapshot_every == 0:
            snapshots.append((episode, _safe_mean(returns_sum, returns_cnt)))

    return _safe_mean(returns_sum, returns_cnt), snapshots


def _safe_mean(total, count):
    return np.divide(total, count, out=np.zeros_like(total), where=count > 0)


def rmse(estimate: np.ndarray, exact: np.ndarray) -> float:
    nonterminal = [s for s in range(mdp.N_STATES) if s not in mdp.TERMINALS]
    diff = estimate[nonterminal] - exact[nonterminal]
    return float(np.sqrt(np.mean(diff**2)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--episodes", type=int, default=20000)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--plot", action="store_true",
                        help="save an RMSE-vs-episodes plot (needs matplotlib)")
    args = parser.parse_args()

    policy = mdp.random_policy
    exact = mdp.exact_state_values(policy, gamma=args.gamma)
    snapshot_every = max(args.episodes // 40, 1)

    print(f"Exact v_pi (Bellman linear solve, gamma={args.gamma}):")
    print(mdp.format_grid(exact))
    print()

    results = {}
    for label, first_visit in (("first-visit", True), ("every-visit", False)):
        estimate, snapshots = mc_policy_evaluation(
            policy,
            n_episodes=args.episodes,
            gamma=args.gamma,
            first_visit=first_visit,
            seed=args.seed,
            snapshot_every=snapshot_every,
        )
        results[label] = snapshots
        print(f"{label} MC estimate after {args.episodes} episodes "
              f"(RMSE vs exact: {rmse(estimate, exact):.4f}):")
        print(mdp.format_grid(estimate))
        print()

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 4.5))
        for label, snapshots in results.items():
            episodes = [ep for ep, _ in snapshots]
            errors = [rmse(v, exact) for _, v in snapshots]
            ax.plot(episodes, errors, label=f"{label} MC")
        ax.set_xlabel("episodes")
        ax.set_ylabel("RMSE vs exact v_pi")
        ax.set_title("Monte Carlo policy evaluation converges to the exact values")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig("mc_convergence.png", dpi=150)
        print("saved mc_convergence.png")


if __name__ == "__main__":
    main()
