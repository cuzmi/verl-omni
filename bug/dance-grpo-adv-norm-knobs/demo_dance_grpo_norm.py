"""Show whether compute_advantage honors the two advantage-normalization options.

Run from the repository root:

    python demo_dance_grpo_norm.py

It calls the repository's own ``compute_advantage`` (the dispatcher that the V1 and
legacy diffusion trainers use) and ``compute_flow_grpo_outcome_advantage`` (the
estimator that both ``flow_grpo`` and ``dance_grpo`` are registered on), so the
numbers come from whatever commit is checked out.

"expected" is the estimator called directly with the requested options, i.e. what
the trainer should produce for that configuration.
"""

import numpy as np
import torch
from verl import DataProto

from verl_omni.trainer.diffusion.diffusion_algos import compute_flow_grpo_outcome_advantage
from verl_omni.trainer.diffusion.ray_diffusion_trainer import compute_advantage

# (norm_adv_by_std_in_grpo, global_std); the first pair is the shipped default.
SETTINGS = [(True, True), (True, False), (False, True), (False, False)]
ESTIMATORS = ["flow_grpo", "dance_grpo"]


def _rewards(scores):
    return torch.tensor(scores, dtype=torch.float32).unsqueeze(-1)


def via_dispatcher(scores, uids, estimator, norm, global_std):
    data = DataProto.from_dict(
        tensors={"sample_level_rewards": _rewards(scores)},
        non_tensors={"uid": np.array(uids, dtype=object)},
    )
    data = compute_advantage(data, estimator, norm_adv_by_std_in_grpo=norm, global_std=global_std)
    return data.batch["advantages"][:, 0]


def expected(scores, uids, norm, global_std):
    advantages, _ = compute_flow_grpo_outcome_advantage(
        sample_level_rewards=_rewards(scores),
        index=np.array(uids, dtype=object),
        norm_adv_by_std_in_grpo=norm,
        global_std=global_std,
    )
    return advantages[:, 0]


def fmt(values):
    return "[" + ", ".join(f"{v:+.4f}" for v in values.tolist()) + "]"


def setting_name(norm, global_std):
    return f"norm_adv_by_std_in_grpo={str(norm):5s} global_std={str(global_std):5s}"


def csv_rows(example, source, norm, global_std, scores, uids, values):
    for row, (uid, score, value) in enumerate(zip(uids, scores, values.tolist(), strict=True), start=1):
        print(f"CSV,{example},{source},{norm},{global_std},{row},{uid},{score},{value:.6f}")


def example_tiny():
    scores = [1.0, 3.0, 10.0, 30.0]
    uids = ["a", "a", "b", "b"]
    print("=" * 100)
    print("Example 1: 2 prompts x 2 images, one timestep")
    print(f"  rewards = {scores}, uid = {uids}")
    print("=" * 100)
    matches = {}
    for norm, global_std in SETTINGS:
        want = expected(scores, uids, norm, global_std)
        print(setting_name(norm, global_std))
        print(f"  {'expected':12s} {fmt(want)}")
        csv_rows("tiny", "expected", norm, global_std, scores, uids, want)
        for estimator in ESTIMATORS:
            got = via_dispatcher(scores, uids, estimator, norm, global_std)
            ok = torch.allclose(got, want)
            matches[(estimator, norm, global_std)] = ok
            print(f"  {estimator:12s} {fmt(got)}  {'== expected' if ok else '!= expected  <-- option ignored'}")
            csv_rows("tiny", estimator, norm, global_std, scores, uids, got)
    return matches


def example_easy_hard():
    easy = [8.0, 8.1, 7.9, 8.2, 7.8, 8.0, 8.1, 7.9]
    hard = [2.0, 9.0, 4.0, 7.0, 3.0, 8.0, 5.0, 6.0]
    scores = easy + hard
    uids = ["easy"] * len(easy) + ["hard"] * len(hard)
    print()
    print("=" * 100)
    print("Example 2: 2 prompts x 8 images (rollout.n=8 as in the Wan2.2 DanceGRPO recipe), one timestep")
    print(f"  easy prompt rewards = {easy}")
    print(f"  hard prompt rewards = {hard}")
    print("  columns: mean |advantage| of the easy prompt, of the hard prompt, and their ratio hard/easy")
    print("=" * 100)
    is_easy = torch.tensor([u == "easy" for u in uids])
    for norm, global_std in SETTINGS:
        print(setting_name(norm, global_std))
        for source in ["expected", "dance_grpo"]:
            if source == "expected":
                values = expected(scores, uids, norm, global_std)
            else:
                values = via_dispatcher(scores, uids, source, norm, global_std)
            easy_mag = values[is_easy].abs().mean().item()
            hard_mag = values[~is_easy].abs().mean().item()
            print(f"  {source:12s} easy={easy_mag:.4f}  hard={hard_mag:.4f}  hard/easy={hard_mag / easy_mag:6.2f}")
            csv_rows("easy_hard", source, norm, global_std, scores, uids, values)


def summary(matches):
    print()
    print("=" * 100)
    print("Summary (example 1)")
    print("=" * 100)
    for estimator in ESTIMATORS:
        honored = sum(matches[(estimator, n, g)] for n, g in SETTINGS)
        print(f"  {estimator:12s} matches the requested setting in {honored} of {len(SETTINGS)} settings")


if __name__ == "__main__":
    tiny_matches = example_tiny()
    example_easy_hard()
    summary(tiny_matches)
