# 实验结果：V1 sync 补齐行影响 GRPO advantage

分支 `bug/v1-pad-rows-advantage-stats` 的实验结果。第一次看的话，建议先读 [explainer.md](explainer.md)：用简单的例子讲问题是什么、怎么发现的、有哪些修法、改了之后有什么影响。

| | commit | 说明 |
|---|---|---|
| 修复前 | `770ebaf` | 只加了测试，训练代码与 main（`c0adf29`）相同 |
| 修复后 | `3a12723` | `_compute_advantage` 只用真实行计算 advantage |
| 审查后修复 1 | `0cd39fe` | 只有一个分数时，整批标准差改用有偏算法，避免 NaN |
| 审查后修复 2 | `776dbe8` | 补齐时保留 `reward_baselines` |

前两行的实验是在 `0bc4a9b` / `dbcdb87` 上跑的。之后这两个提交补了签名行，提交号变成上表前两行的值，代码完全相同。后两行的结果见"审查后的两处修复"一节。

## 问题

V1 sync 训练中，`_balance_batch` 为了让行数能平均分到各张显卡和各个 mini-batch，会复制最前面几行来补齐。复制行带着原来的 `uid`，在 `_compute_advantage` 里被当成真实样本，算进了组均值和标准差（`global_std=True` 时还有整批标准差），于是真实样本的 advantage 被改变了。

## 实验设置

- 3 个提示词 A、B、C，每个生成 2 张图（`rollout.n=2`），共 6 行。
- 分数：A = [1.0, 0.0]，B = [0.0, 1.0]，C = [0.5, 0.25]。
- actor DP = 4，`ppo_mini_batch_size=2`，每个 mini-batch 是 2 × 2 = 4 行，所以总行数必须是 4 的倍数：6 行补到 8 行，第 7、8 行是 A 两张图的复制。
- `adv_estimator=flow_grpo`，`norm_adv_by_std_in_grpo=True`，`global_std` 取 True（默认）和 False 各跑一次。
- 调用的是仓库里真实的 `_balance_batch`、`_compute_advantage`、`_zero_pad_row_advantages`，脚本见 `demo_pad_effect.py`。
- "不补齐（正确值）"是同一份 6 行数据不经补齐、直接计算的结果。

## 结果：每张图的 advantage

### global_std=True（默认）

| 行 | 提示词 | 分数 | 不补齐（正确值） | 修复前 | 修复后 |
|---|---|---|---|---|---|
| 1 | A | 1.00 | +1.1429 | +1.0980 | +1.1429 |
| 2 | A | 0.00 | -1.1429 | -1.0980 | -1.1429 |
| 3 | B | 0.00 | -1.1429 | -1.0980 | -1.1429 |
| 4 | B | 1.00 | +1.1429 | +1.0980 | +1.1429 |
| 5 | C | 0.50 | +0.2857 | +0.2745 | +0.2857 |
| 6 | C | 0.25 | -0.2857 | -0.2745 | -0.2857 |
| 7 | A（复制） | 1.00 | | 0 | 0 |
| 8 | A（复制） | 0.00 | | 0 | 0 |

修复前，6 行真实数据全部偏了（最大偏差 0.0450），没被复制的 B、C 也受到影响；修复后与正确值完全一致。

### global_std=False

| 行 | 提示词 | 分数 | 不补齐（正确值） | 修复前 | 修复后 |
|---|---|---|---|---|---|
| 1 | A | 1.00 | +0.8659 | +0.9352 | +0.8659 |
| 2 | A | 0.00 | -0.8659 | -0.9352 | -0.8659 |
| 3 | B | 0.00 | -0.8659 | -0.8659 | -0.8659 |
| 4 | B | 1.00 | +0.8659 | +0.8659 | +0.8659 |
| 5 | C | 0.50 | +0.8654 | +0.8654 | +0.8654 |
| 6 | C | 0.25 | -0.8654 | -0.8654 | -0.8654 |
| 7 | A（复制） | 1.00 | | 0 | 0 |
| 8 | A（复制） | 0.00 | | 0 | 0 |

修复前，只有被复制的 A 偏了（最大偏差 0.0694）；修复后完全一致。

## 结果：测试

| | 新测试 `test_sync_pad_rows_do_not_shift_real_row_advantages`（2 个用例） | `tests/trainer/diffusion/` 全部 CPU 测试 |
|---|---|---|
| 修复前 | 2 个失败 | 1069 通过，2 失败（就是这 2 个新用例） |
| 修复后 | 2 个通过 | 1071 通过 |

PR #602 原有的 `test_sync_balance_batch_zeros_duplicated_pad_row_advantages` 在修复前后都通过。

## 审查后的两处修复

PR 提交后，审查指出第一次修复（`3a12723`）带来了两处回归：

1. 去掉复印行后，如果一批只剩 1 个分数（1 条轨迹、1 个时间步），`global_std=True` 时 `torch.std` 对单个值返回 NaN，真实行的 advantage 变成 NaN。修复前因为有复印行凑数，结果是 0。
2. 只用真实行计算时，只保留了 `sample_level_rewards` 和 `uid`，丢掉了 `reward_baselines`。需要它的自定义估算器在补齐时会报 `TypeError`。

两个新测试在三个版本上的结果：

| 版本 | `test_sync_padded_single_score_has_zero_advantage[True]` | `[False]` | `test_sync_pad_rows_keep_reward_baselines` |
|---|---|---|---|
| main（`c0adf29`） | 通过 | 通过 | 通过 |
| 第一次修复（`3a12723`） | 失败（NaN） | 通过 | 失败（TypeError） |
| 审查后（`776dbe8`） | 通过 | 通过 | 通过 |

main 上通过、`3a12723` 上失败，说明两处都是这次 PR 引起的，所以在同一个 PR 里修。

审查后，`tests/trainer/diffusion/` 的全部 CPU 测试（按 CI 的方式只收集 `*_on_cpu.py`）：1074 个通过，即原来的 1071 个加上 3 个新用例。

另外，如果不写 `pytest.ini`，pytest 会把 `test_artifact_preview_dump.py`（CUDA）和 `test_artifact_preview_dump_npu.py`（NPU）也收进来，在 CPU 上有 8 个失败。这两个文件属于 GPU 冒烟脚本 `tests/gpu_smoke/run_gpu_smoke_diffusion_e2e.sh` 的第 11 步，和这次修改无关。在 1 张 L4 上按第 11 步运行，6 个全部通过：CUDA 的 4 个，加上 `tests/pipelines/test_minimax_h3_meta_output.py` 的 2 个。NPU 的 4 个没有可用的设备，没有跑。

GPU 环境：2026-12-04，Modal 上 1 张 NVIDIA L4，镜像按 `docker/Dockerfile.cuda` 搭建（CUDA 13.0.2，torch 2.14.0+cu130）。CPU 测试的环境和下面"运行环境"一节相同。

日志在 `review/` 目录：

- `review_on_main.log`：两个新测试在 main 上的结果
- `review_before_fix.log`：两个新测试在 `3a12723` 上的结果（含 NaN 警告和 TypeError）
- `review_after_fix_target.log`、`review_after_fix_suite.log`：审查后的目标用例和全部 CPU 测试
- `gpu_step11_l4.log`：GPU 冒烟第 11 步在 L4 上的结果

## 运行环境

2026-12-04，Modal 上的 Linux CPU 容器（8 vCPU、16 GiB 内存、无 GPU）：ubuntu 24.04、Python 3.12、CPU 版 torch、vLLM 0.33.0（CPU wheel），依赖安装方式与 `.github/workflows/cpu_unit_tests.yml` 一致。

## 复现

切到对应 commit 的仓库根目录，按 CI 的方式写好 `pytest.ini`（`python_files = *_on_cpu.py`），把 `demo_pad_effect.py` 放到根目录，然后运行：

```bash
python demo_pad_effect.py
pytest -q tests/trainer/diffusion/test_v1_parameter_sync_on_cpu.py -k pad_row
pytest -q -n auto --dist loadfile tests/trainer/diffusion/
```

## 文件

- `explainer.md`：入门讲解（问题、发现过程、几种修法、修改后的影响）
- `advantages.csv`：上面两张表的数据
- `before_fix.log`、`after_fix.log`：两次运行的输出（演示 + 测试）
- `demo_pad_effect.py`：生成 advantage 数字的脚本
- `review/`：审查后两处修复的日志（见"审查后的两处修复"一节）
