"""Diagnostics from the validation-selected checkpoint."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def save(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def predictions(model, x):
    p1, p2 = x["next_s1"], x["next_s2"]
    q = [model.q(x["s1"], x["s2"], x[f"a{i+1}"], i) for i in range(2)]
    return dict(learned_reward=model.rewards(p1, p2).cpu().numpy(),
                components=model.components(p1, p2).cpu().numpy(),
                q_recorded_action=torch.stack(q, 1).cpu().numpy())


@torch.no_grad()
def diagnostics(model, x, data, history, out):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3))
    for ax, keys in zip(axes, [("nce", "validation"), ("td",)]):
        for key in keys:
            ax.plot([e["step"] for e in history], [e[key] for e in history], ".-", label=key)
        ax.set_xlabel("Update")
        ax.legend()
    save(fig, out / "training_history.png")
    out = out / "reward_diagnostics"
    out.mkdir()
    arrays = predictions(model, x)
    for key in ("episode_id", "step_id", "source_trial_no", "terminated", "truncated"):
        arrays[key] = data[key]
    np.savez_compressed(out / "all_data_values.npz", **arrays)

    device = model.weights.device
    axis = (torch.arange(101, device=device) + .5) / 101
    grid = torch.cartesian_prod(axis, axis).flip(1)
    fixed = grid.new_tensor([[.5, .92], [.92, .5], [.5, .5], [0., 0.]])
    maps = []
    for moving in (0, 1):
        panels = []
        for point in fixed:
            partner = point.expand_as(grid)
            p1, p2 = (grid, partner) if moving == 0 else (partner, grid)
            panels.append(model.rewards(p1, p2))
        maps.append(torch.stack(panels))
    raw = torch.stack(maps).reshape(2, 4, 101, 101, 2).cpu().numpy()
    centered = raw - raw.mean(axis=(2, 3), keepdims=True)
    d = torch.linspace(0, 2 ** .5, 256, device=device)[:, None]
    social = (model.phi.distance(d) @ model.weights[:, 16:].T).cpu().numpy()
    position = model.phi.p1(grid)
    spatial = [(position @ w.T).reshape(101, 101, 2).cpu().numpy()
               for w in model.weights[:, :16].split(8, 1)]
    sampled = torch.quasirandom.SobolEngine(4, scramble=True, seed=40002).draw_base2(17)
    a, b = sampled.to(device).chunk(2, 1)
    distances = (a - b).norm(dim=1).cpu().numpy()
    rewards = model.rewards(a, b).cpu().numpy()
    fixed = fixed.cpu().numpy()
    np.savez_compressed(out / "queries.npz", axis=axis.cpu().numpy(), fixed=fixed,
                        raw=raw, centered=centered, position=spatial, social=social,
                        d=d.cpu().numpy(), sampled=sampled.numpy(), rewards=rewards,
                        distances=distances)
    fig_dist, axes_dist = plt.subplots(1, 2, figsize=(9, 3))
    for i in range(2):
        axes_dist[i].scatter(distances, rewards[:, i], s=.1, alpha=.15)
        axes_dist[i].set(xlabel="Inter-mouse distance", ylabel=f"Raw reward {i+1}")
        for suffix, values in [("", raw), ("_panel_centered", centered)]:
            fig, axes = plt.subplots(2, 4, figsize=(14, 6), layout="constrained")
            for (row, col), ax in np.ndenumerate(axes):
                im = ax.imshow(values[row, col, :, :, i], origin="lower", extent=(0, 1, 0, 1))
                ax.scatter(*fixed[col], marker="x", color="red", clip_on=False)
                px, py = fixed[col]
                ax.set_title(f"Move p{row+1}, fix p{2-row} at ({px:g}, {py:g})")
                fig.colorbar(im, ax=ax, shrink=.75)
            fig.suptitle(f"Reward {i+1} {suffix.strip('_')} · sampled grid may include off-support states")
            save(fig, out / f"reward_r{i+1}{suffix}.png")

        fig, axes = plt.subplots(1, 3, figsize=(11, 3), layout="constrained")
        parts = [v[..., i] for v in spatial] + [social[:, i]]
        low, high = min(v.min() for v in parts), max(v.max() for v in parts)
        for j, values in enumerate(parts[:2]):
            im = axes[j].imshow(values, origin="lower", extent=(0, 1, 0, 1), vmin=low, vmax=high)
            axes[j].set_title(f"Position {j+1}")
            fig.colorbar(im, ax=axes[j])
        axes[2].plot(d.cpu().numpy(), social[:, i])
        axes[2].set(xlabel="Inter-mouse distance", ylim=(low, high))
        fig.suptitle(f"Raw reward {i+1} components · queries may be off support")
        save(fig, out / f"reward_components_r{i+1}.png")
    fig_dist.suptitle("Sampled positions may be off support")
    save(fig_dist, out / "reward_vs_distance.png")
