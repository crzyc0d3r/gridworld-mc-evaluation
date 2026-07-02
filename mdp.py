"""A minimal 4x4 gridworld, expressed as the classic MDP 5-tuple.

The MDP is (S, A, P, R, gamma):

* S: 16 states laid out on a 4x4 grid, indexed 0..15 row-major.
  States 0 and 15 (top-left and bottom-right corners) are terminal.
* A: four deterministic moves -- up, down, left, right. Moving into a
  wall leaves the agent where it is.
* P: deterministic transitions induced by the moves.
* R: -1 on every transition out of a non-terminal state, so the return
  of an episode is the negative number of steps taken. Minimising steps
  is therefore equivalent to maximising return.
* gamma: discount factor, configurable (1.0 gives the undiscounted
  episodic task; every episode terminates with probability 1 under any
  policy that assigns positive probability to all actions).

This module exposes both a *sampling* view (step / sample_episode, what a
model-free agent sees) and a *model* view (transition_model /
exact_state_values, which solves the Bellman expectation equation as a
linear system to get ground-truth values).
"""

from __future__ import annotations

import numpy as np

GRID = 4
N_STATES = GRID * GRID
TERMINALS = frozenset({0, N_STATES - 1})
ACTIONS = ("up", "down", "left", "right")
_DELTAS = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
STEP_REWARD = -1.0


def step(state: int, action: str):
    """One environment transition. Returns (next_state, reward, done)."""
    if state in TERMINALS:
        return state, 0.0, True
    row, col = divmod(state, GRID)
    d_row, d_col = _DELTAS[action]
    row = min(max(row + d_row, 0), GRID - 1)
    col = min(max(col + d_col, 0), GRID - 1)
    next_state = row * GRID + col
    return next_state, STEP_REWARD, next_state in TERMINALS


def random_policy(state: int) -> np.ndarray:
    """The equiprobable random policy: pi(a|s) = 1/4 for every action."""
    return np.full(len(ACTIONS), 1.0 / len(ACTIONS))


def sample_episode(policy, rng: np.random.Generator, start=None, max_steps=1000):
    """Roll out one episode under `policy`.

    `policy` maps a state to a probability vector over ACTIONS.
    Returns a list of (state, action, reward) triples, in order.
    """
    if start is None:
        candidates = [s for s in range(N_STATES) if s not in TERMINALS]
        start = int(rng.choice(candidates))
    trajectory = []
    state = int(start)
    for _ in range(max_steps):
        probs = np.asarray(policy(state), dtype=float)
        action = ACTIONS[int(rng.choice(len(ACTIONS), p=probs))]
        next_state, reward, done = step(state, action)
        trajectory.append((state, action, reward))
        state = next_state
        if done:
            break
    return trajectory


def transition_model(policy):
    """State-to-state transition matrix P[s, s'] and expected reward r[s]
    under `policy` (the "P^pi" and "r^pi" of the Bellman expectation
    equation). Terminal states are absorbing with zero reward.
    """
    P = np.zeros((N_STATES, N_STATES))
    r = np.zeros(N_STATES)
    for s in range(N_STATES):
        if s in TERMINALS:
            P[s, s] = 1.0
            continue
        probs = np.asarray(policy(s), dtype=float)
        for action, p_a in zip(ACTIONS, probs):
            s_next, reward, _ = step(s, action)
            P[s, s_next] += p_a
            r[s] += p_a * reward
    return P, r


def exact_state_values(policy, gamma: float = 1.0) -> np.ndarray:
    """Ground-truth v_pi by solving the Bellman expectation equation.

    v = r + gamma * P v  restricted to non-terminal states (terminal
    values are 0 by definition), i.e. (I - gamma * P) v = r.
    """
    P, r = transition_model(policy)
    v = np.zeros(N_STATES)
    nonterminal = [s for s in range(N_STATES) if s not in TERMINALS]
    idx = np.ix_(nonterminal, nonterminal)
    A = np.eye(len(nonterminal)) - gamma * P[idx]
    v[nonterminal] = np.linalg.solve(A, r[nonterminal])
    return v


def format_grid(values: np.ndarray) -> str:
    """Pretty-print a length-16 value vector as a 4x4 grid."""
    rows = []
    for r in range(GRID):
        row = values[r * GRID:(r + 1) * GRID]
        rows.append("  ".join(f"{v:7.2f}" for v in row))
    return "\n".join(rows)
