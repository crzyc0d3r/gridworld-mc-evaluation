# gridworld-mc-evaluation

Markov decision processes and value functions, made concrete: a 4x4
gridworld defined as an explicit MDP 5-tuple, plus **Monte Carlo policy
evaluation** that estimates the state-value function `v_pi` of the
equiprobable random policy from sampled episodes alone -- and checks the
estimate against the exact answer obtained by solving the Bellman
expectation equation as a linear system.

## Why

Almost every RL algorithm is stated in the language of MDPs and value
functions, and Monte Carlo evaluation is the simplest bridge between the
formalism and working code:

- **MDP as a 5-tuple** `(S, A, P, R, gamma)`: 16 states, 4 actions,
  deterministic transitions, -1 reward per step, configurable discount.
- **Returns and discounting**: episode returns `G_t = R_{t+1} + gamma * G_{t+1}`
  are computed with a single backward pass over each trajectory.
- **Policies and state-value functions**: `v_pi(s) = E[G_t | S_t = s]`
  is estimated by averaging observed returns per state (first-visit and
  every-visit variants), which requires *no knowledge of the transition
  model* -- exactly the model-free setting.
- **Ground truth for free**: because the gridworld is tiny, we can also
  solve `v = r + gamma * P v` exactly and measure how the Monte Carlo
  estimate converges (RMSE vs number of episodes).

With `gamma = 1.0` the exact values reproduce the classic result for this
gridworld (corner-adjacent states around -14, the center of the far
diagonal around -22): each value is minus the expected number of random
steps to reach a terminal corner.

## Code map

| File | Responsibility |
| --- | --- |
| `mdp.py` | The 4x4 gridworld MDP: 5-tuple definition, `step` dynamics, episode sampling, exact `v_pi` via a Bellman linear solve, grid pretty-printer. |
| `mc_eval.py` | First-visit and every-visit Monte Carlo policy evaluation, RMSE comparison against the exact values, optional convergence plot. |
| `requirements.txt` | numpy (matplotlib optional, only for `--plot`). |

## Architecture

```mermaid
flowchart LR
    PI["random policy pi(a|s) = 1/4"] --> EP["sample episodes<br/>(mdp.sample_episode)"]
    EP --> RET["backward pass:<br/>G_t = R + gamma * G_(t+1)"]
    RET --> AVG["average returns per state<br/>(first-visit / every-visit)"]
    AVG --> VHAT["Monte Carlo estimate of v_pi"]
    PI --> MODEL["transition model P^pi, r^pi"]
    MODEL --> SOLVE["linear solve<br/>(I - gamma P) v = r"]
    SOLVE --> VEX["exact v_pi"]
    VHAT --> CMP["RMSE comparison + plot"]
    VEX --> CMP
```

## Run it

```bash
pip install -r requirements.txt
python mc_eval.py                 # 20k episodes, both MC variants
python mc_eval.py --episodes 50000 --gamma 0.9
python mc_eval.py --plot          # also writes mc_convergence.png
```

Expected output: the exact value grid, then the first-visit and
every-visit estimates with RMSE well under 0.5 after 20k episodes.

## Further reading

- Sutton & Barto, *Reinforcement Learning: An Introduction* (chapters on
  MDPs and Monte Carlo methods): <http://incompleteideas.net/book/the-book.html>
