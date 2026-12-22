# MAUITD_WZ

Infer separate rewards for two agents moving in a shared 2D space.
Each reward adds two position terms and one inter-agent distance term.
Actions are observed XY displacements. No reward labels are required.

## Train

```bash
python -m pip install -r requirements.txt
setsid --fork python -u -m mauitd_wz.train data/session.npz runs/session > session.log 2>&1
```

For a short CPU check add `--device cpu --steps 2` before redirection.
The default is 100,000 updates on CUDA. To fit independent models
sequentially, pass a directory. By default every .npz file in it is used.
Filter with a quoted filename glob to select a subset.

```bash
setsid --fork python -u -m mauitd_wz.train data runs/batch --pattern 'session*.npz' > batch.log 2>&1
```

Directory mode creates one subdirectory per filename stem, such as
`runs/batch/session`. Each run needs a fresh output directory. Check its
`run.pid` and `status.json` for startup. The selected checkpoint is
`best_model.pt`. Training history and raw reward diagnostics are written
alongside it.

## Input format

Each row is one simultaneous transition for both agents. Keep agent
identities fixed across rows. Use at least ten independent trials.

| NPZ key | Shape | Meaning |
|---|---|---|
| `s1`, `s2` | (N, 2) each | Current XY positions in [0, 1] |
| `next_s1`, `next_s2` | (N, 2) each | Arrival XY positions in the same coordinates |
| `episode_id` | (N,) | Unique integer identifier per continuous fragment |
| `step_id` | (N,) | Consecutive integers starting at zero within each fragment |
| `terminated` | (N,) | True only at a natural trial end |
| `truncated` | (N,) | True only at a recording cut or missing continuation |
| `source_trial_no` | (N,) | Integer trial identifier, defaults to episode_id |

Use the same origin and spatial scale for both agents and both axes
to preserve Euclidean distances. Mark exactly one end flag on each
fragment's last transition and neither elsewhere. If a trial has multiple
fragments, supply the same source_trial_no for all of them. Rows can be
shuffled. Within each fragment the arrival must match the next current state.
Optional a1 and a2 arrays must equal the respective displacements.

For complete, equal-length trials, start with a normalized array
`xy` of shape (trials, frames, 2 agents, 2 coordinates).

```python
import numpy as np

trials, frames, _, _ = xy.shape
step = np.tile(np.arange(frames - 1), trials)
np.savez("session.npz",
         s1=xy[:, :-1, 0].reshape(-1, 2), s2=xy[:, :-1, 1].reshape(-1, 2),
         next_s1=xy[:, 1:, 0].reshape(-1, 2), next_s2=xy[:, 1:, 1].reshape(-1, 2),
         episode_id=np.repeat(np.arange(trials), frames - 1), step_id=step,
         terminated=step == frames - 2, truncated=np.zeros_like(step, dtype=bool))
```

XY inputs use training rows for action scaling. Original WZ v3 files
with three-coordinate poses are recognized automatically and retain
their body-frame checks and historical whole-file displacement scaling.

## Read the implementation

1. [data.py](mauitd_wz/data.py) validates trajectories and computes XY
   displacement. Seed 0 splits whole source trials 90/10 for training and
   validation. QC cuts contribute to NCE only.
2. [model.py](mauitd_wz/model.py) keeps a fixed agent order.
   One shared position MLP (2→128→64→8) runs twice. A distance MLP
   (1→64→32→4) supplies the final four features. Each agent has a separate
   20-vector of reward weights and a Psi head (7→256→128→20) taking both
   positions, distance and its own scaled action. Hidden layers use
   LeakyReLU (0.01) and dropout (0.3).
3. [train.py](mauitd_wz/train.py) runs 100,000 alternating updates with
   seed 0 and batch size 256. NCE updates Psi and weights using 16 exact
   training actions per agent sampled with replacement. TD updates Phi and
   Psi using arrival Phi plus 0.99 times target Psi at the next recorded
   action. True terminals omit continuation. Eight fixed validation banks
   select the earliest minimum NCE checkpoint every 2,000 steps.
4. [plots.py](mauitd_wz/plots.py) exports raw arrival rewards, components
   in p1, p2, distance order, recorded-action Q, sampled maps and curves.

Training has no dependency on archived runs or other project packages.
