"""Side check on the pinned verl: does compute_advantage forward norm_adv_by_std_in_grpo to grpo_vectorized?

Both estimators compute the same GRPO advantage; grpo_vectorized only vectorizes the
group statistics. With norm_adv_by_std_in_grpo=False both should return the raw
reward minus the group mean.
"""

import numpy as np
import torch
from omegaconf import OmegaConf
from verl import DataProto
from verl.trainer.ppo.ray_trainer import compute_advantage


def run(estimator, norm):
    data = DataProto.from_dict(
        tensors={
            "token_level_rewards": torch.tensor([[1.0], [3.0], [10.0], [30.0]]),
            "response_mask": torch.ones(4, 1),
        },
        non_tensors={"uid": np.array(["a", "a", "b", "b"], dtype=object)},
    )
    config = OmegaConf.create({"norm_adv_by_std_in_grpo": norm})
    data = compute_advantage(data, estimator, norm_adv_by_std_in_grpo=norm, config=config)
    return [round(v, 4) for v in data.batch["advantages"][:, 0].tolist()]


if __name__ == "__main__":
    print("rewards = [1, 3, 10, 30], uid = [a, a, b, b]")
    for norm in (True, False):
        for estimator in ("grpo", "grpo_vectorized"):
            print(f"norm_adv_by_std_in_grpo={str(norm):5s} {estimator:16s} {run(estimator, norm)}")
