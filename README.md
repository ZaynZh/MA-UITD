# MAUITD_WZ

A standalone prototype for YC025YC026, YC041YC042, YC045YC046, YC103YC104
and YC127YC128. Run the commands below from this directory with a
CUDA-compatible PyTorch environment and the WZ v3 smooth5 dt2 files.

## Train

```bash
python -m pip install -r requirements.txt
setsid --fork python -u -m mauitd_wz.train ../data/WZ/preprocessed_qz_v3 runs/paper > paper.log 2>&1
```

Pairs run sequentially. Append `--pair YC025YC026` before redirection to
train one pair. Each pair needs a fresh output directory. Check its
`run.pid` and `status.json` for startup. The selected checkpoint is
`best_model.pt`. Training history and raw reward diagnostics are written
alongside it. WZ has no ground-truth reward labels.

## Read the implementation

1. [data.py](mauitd_wz/data.py) validates trajectories and computes neck
   displacement. Seed 0 splits whole source trials 90/10 for training and
   validation. QC cuts contribute to NCE only.
2. [model.py](mauitd_wz/model.py) keeps physical mouse order for both agents.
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

## Verify

```bash
python -m unittest discover -s tests
PYTHONPATH=. python scripts/verify.py ../data/WZ/preprocessed_qz_v3 ../irl_runs/wz_learned_itd/leader_follower
```

The optional second command checks the five local `negexpert_exact_100k`
archives, including dataset hashes, split IDs, action pools, initialization
and raw arrival predictions. It loads trusted checkpoints and requires no GPU.
Training itself has no dependency on archived runs or other project packages.
