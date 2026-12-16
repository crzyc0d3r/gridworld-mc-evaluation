# Monte Carlo policy evaluation in a gridworld

Estimate the value of each state in a 4×4 gridworld from sampled
episodes. The policy chooses each of four actions with equal probability.
Compare first-visit and every-visit Monte Carlo estimates against the
exact solution of the Bellman expectation equation.

## From an episode to a value estimate

The grid has 16 states, deterministic transitions and a reward of −1 per
step. Given discount $`\gamma`$, a backward pass computes each return.

```math
G_t=R_{t+1}+\gamma G_{t+1}
```

The value $`v_\pi(s)=\mathbb{E}_\pi[G_t\mid S_t=s]`$ is the expected return
starting in state $`s`$. First-visit Monte Carlo uses the first return from
each state in an episode. Every-visit Monte Carlo includes repeated visits.

For a reference, solve $`v=r_\pi+\gamma P_\pi v`$ with terminal values fixed
at zero. The demo reports root mean squared error as episode count grows.
With $`\gamma=1`$, each value is the negative expected number of steps to
reach a terminal corner.

## Code map

| File | Responsibility |
| --- | --- |
| `mdp.py` | The 4x4 gridworld MDP: 5-tuple definition, `step` dynamics, episode sampling, exact `v_pi` via a Bellman linear solve, grid pretty-printer. |
| `mc_eval.py` | First-visit and every-visit Monte Carlo policy evaluation, RMSE comparison against the exact values, optional convergence plot. |
| `requirements.txt` | numpy (matplotlib optional, only for `--plot`). |

## Architecture

![Monte Carlo policy evaluation in a gridworld workflow from random policy pi(a|s) = 1/4 to RMSE comparison + plot](docs/architecture.svg)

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
