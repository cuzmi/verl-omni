"""Demo: do the rows that _balance_batch copies change the advantages of the real rows?

Run from the root of a verl-omni snapshot: python demo_pad_effect.py
"""

from types import SimpleNamespace

import numpy as np
import torch
from omegaconf import OmegaConf
from verl import DataProto

from verl_omni.trainer.diffusion.v1.trainer_base import PolicyGradientDiffusionTrainerV1


class _SyncTrainerStub(PolicyGradientDiffusionTrainerV1):
    def on_step_end(self):
        pass

    def on_sample_end(self):
        pass


# 3 prompts, 2 images each (rollout.n=2); one reward-model score per image.
PROMPTS = ["A", "A", "B", "B", "C", "C"]
SCORES = [1.0, 0.0, 0.0, 1.0, 0.5, 0.25]


def make_trainer(global_std: bool):
    trainer = object.__new__(_SyncTrainerStub)
    trainer.trainer_mode = "sync"
    # 4 GPUs (actor DP=4); mini-batch = 2 prompts x 2 images = 4 rows -> row count must be a multiple of 4.
    trainer.actor_rollout_wg = SimpleNamespace(_query_dispatch_info=lambda _mesh_name: [0, 1, 2, 3])
    trainer.config = OmegaConf.create(
        {
            "actor_rollout_ref": {"actor": {"ppo_mini_batch_size": 2}, "rollout": {"n": 2}},
            "algorithm": {"adv_estimator": "flow_grpo", "global_std": global_std, "norm_adv_by_std_in_grpo": True},
        }
    )
    return trainer


def rollout_batch():
    return DataProto.from_dict(
        tensors={"rm_scores": torch.tensor(SCORES).unsqueeze(-1), "all_timesteps": torch.zeros(len(SCORES), 2)},
        non_tensors={"uid": np.array(PROMPTS, dtype=object)},
    )


for global_std in (True, False):
    trainer = make_trainer(global_std)
    # Reference: advantages from the 6 real images only (no padding).
    reference = trainer._compute_advantage(rollout_batch()).batch["advantages"][:, 0]
    # The real training order: pad -> compute advantages -> zero the copied rows.
    padded = trainer._balance_batch(rollout_batch(), {})
    is_pad = padded.non_tensor_batch["_balance_is_pad"].copy()
    padded = trainer._zero_pad_row_advantages(trainer._compute_advantage(padded))
    got = padded.batch["advantages"][:, 0]
    uids = padded.non_tensor_batch["uid"]
    scores = padded.batch["rm_scores"][:, 0]

    print(f"\n=== global_std={global_std}: {len(reference)} real rows padded to {len(got)}")
    print("row | prompt | score | no padding (correct) | padded")
    for i in range(len(got)):
        name = f"{uids[i]}(copy)" if is_pad[i] else str(uids[i])
        ref = "-" if is_pad[i] else f"{reference[i].item():+.4f}"
        print(f"{i + 1} | {name} | {scores[i].item():.2f} | {ref} | {got[i].item():+.4f}")
    max_diff = (got[: len(reference)] - reference).abs().max().item()
    print(f"real rows match the reference: {max_diff < 1e-6} (max diff {max_diff:.4f})")
