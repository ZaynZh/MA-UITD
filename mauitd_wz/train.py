"""Train MA-UITD on two-agent XY transitions or WZ v3 trajectories."""
import argparse
import copy
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import load_data, tensor_data, train_validation_source_trials, transition_next_indices
from .model import VARIANT, WZITD, load_checkpoint
from .plots import diagnostics


def negatives(pools, size, rng):
    return [pool[torch.randint(len(pool), (size, 16), generator=rng, device=pool.device)]
            for pool in pools]


def nce(model, x, rows, bank):
    p1, p2 = x["s1"][rows], x["s2"][rows]
    labels = torch.zeros(len(rows), dtype=torch.long, device=p1.device)
    losses = []
    for i, actions in enumerate(bank):
        positive = model.q(p1, p2, x[f"a{i+1}"][rows], i)
        negative = model.q(p1.repeat_interleave(16, 0), p2.repeat_interleave(16, 0),
                           actions.flatten(0, 1), i).view(len(rows), 16)
        losses.append(F.cross_entropy(torch.cat((positive[:, None], negative), 1), labels))
    return torch.stack(losses).mean()


def td_loss(model, targets, x, rows, following):
    """QC ends are excluded before sampling. True ends have zero continuation."""
    next_rows = following[rows]
    idx = next_rows.clip(min=0)
    discount = .99 * torch.as_tensor(next_rows >= 0, device=x["s1"].device).float()[:, None]
    phi = model.phi(x["next_s1"][rows], x["next_s2"][rows])
    losses = []
    for i, target in enumerate(targets):
        actions = x[f"a{i+1}"]
        future = target(x["s1"][idx], x["s2"][idx], actions[idx])
        current = model.successors[i](x["s1"][rows], x["s2"][rows], actions[rows])
        losses.append(F.mse_loss(current, phi + discount * future))
    return torch.stack(losses).mean()


@torch.no_grad()
def validate(model, x, rows, banks):
    model.eval()
    total = 0.
    for start in range(0, len(rows), 256):
        batch = rows[start:start + 256]
        for bank in banks:
            actions = [a[start:start + len(batch)] for a in bank]
            total += float(nce(model, x, batch, actions)) * len(batch) / len(banks)
    return total / len(rows)


def train(path, out, device, steps=100_000):
    data = load_data(path)
    groups, rows = train_validation_source_trials(data, seed=0)
    training, validation = rows["training"], rows["validation"]
    following = transition_next_indices(data)
    eligible = training[~data["truncated"][training].astype(bool)]
    if not len(eligible):
        raise ValueError("No training transitions eligible for TD")
    x = tensor_data(data, device)
    torch.manual_seed(0)
    model = WZITD(data["action_low"], data["action_high"]).to(device)
    targets = copy.deepcopy(model.successors).eval().requires_grad_(False)
    pools = [x[key][training] for key in ("a1", "a2")]
    td_rng, bc_rng = np.random.default_rng(1), np.random.default_rng(2)
    rng = torch.Generator(device=device).manual_seed(3)
    val_rng = torch.Generator(device=device).manual_seed(10001)
    banks = [negatives(pools, len(validation), val_rng) for _ in range(8)]
    psi = torch.optim.AdamW(model.successors.parameters(), lr=1e-4, weight_decay=1e-5)
    phi = torch.optim.AdamW(model.phi.parameters(), lr=1e-4, weight_decay=1e-5)
    weights = torch.optim.Adam([model.weights], lr=1e-4)

    out.mkdir(parents=True, exist_ok=False)

    def write(name, value):
        (out / name).write_text(json.dumps(value, indent=2) + "\n")

    (out / "run.pid").write_text(str(os.getpid()))
    write("config.json", dict(dataset=str(path), seed=0, split_seed=0, steps=steps,
                              model=VARIANT, device=device, gamma=.99, batch_size=256,
                              negative_proposal="expert_dataset", negatives=16,
                              learning_rate=.0001, weight_l1=.05, target_tau=.0001,
                              action_low=data["action_low"].tolist(),
                              action_high=data["action_high"].tolist()))
    write("splits.json", {k: v.tolist() for k, v in groups.items()})
    write("status.json", dict(status="running", step=0))
    history = []
    best = float("inf")
    sums = torch.zeros(2, device=device)
    start = 0
    for step in range(1, steps + 1):
        model.train()
        batch = bc_rng.choice(training, 256)
        model.zero_grad(set_to_none=True)
        bc = nce(model, x, batch, negatives(pools, 256, rng))
        (bc + .05 * model.weights.abs().mean()).backward()
        torch.nn.utils.clip_grad_norm_(model.successors.parameters(), 1.)
        psi.step()
        weights.step()

        model.zero_grad(set_to_none=True)
        td = td_loss(model, targets, x, td_rng.choice(eligible, 256), following)
        td.backward()
        torch.nn.utils.clip_grad_norm_(model.successors.parameters(), 1.)
        torch.nn.utils.clip_grad_norm_(model.phi.parameters(), 1.)
        psi.step()
        phi.step()
        with torch.no_grad():
            for slow, live in zip(targets.parameters(), model.successors.parameters()):
                slow.mul_(1 - 1e-4).add_(live, alpha=1e-4)
            sums += torch.stack((bc, td))

        if step % 2000 and step != steps:
            continue
        score = validate(model, x, validation, banks)
        if not np.isfinite(score):
            raise FloatingPointError("Nonfinite validation loss")
        train_bc, train_td = (sums / (step - start)).tolist()
        sums.zero_()
        start = step
        event = dict(step=step, nce=train_bc, td=train_td, validation=score)
        history.append(event)
        print(path.stem, event, flush=True)
        if score < best:
            best, best_step = score, step
            torch.save(dict(model_variant=VARIANT, model_state_dict=model.state_dict(),
                            step=step), out / "best_model.pt")
        write("history.json", history)
        write("status.json", dict(status="running", step=step))

    selected = load_checkpoint(out / "best_model.pt", device)
    diagnostics(selected, x, data, history, out)
    result = dict(status="complete", step=steps, best_step=best_step, validation=best)
    write("result.json", result)
    write("status.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="One .npz file or a directory of datasets")
    parser.add_argument("output", type=Path, help="New run directory or parent for batch runs")
    parser.add_argument("--pattern", help="Filename glob for a directory (default *.npz)")
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.data.is_dir():
        files = sorted(p for p in args.data.iterdir() if p.is_file()
                       and p.suffix == ".npz" and p.match(args.pattern or "*.npz"))
        if not files:
            parser.error("No matching .npz datasets")
        jobs = [(p, args.output / p.stem) for p in files]
    elif args.data.is_file() and args.data.suffix == ".npz" and not args.pattern:
        jobs = [(args.data, args.output)]
    else:
        parser.error("Supply a .npz file or a directory with an optional --pattern")
    for _, out in jobs:
        if out.exists():
            parser.error(f"Output already exists: {out}")
    for path, out in jobs:
        train(path, out, args.device, args.steps)
