# 实验结果：V1 sync 补齐行影响 GRPO advantage

分支 `bug/v1-pad-rows-advantage-stats` 的实验结果。第一次看的话，建议先读 [explainer.md](explainer.md)：用简单的例子讲问题是什么、怎么发现的、有哪些修法、改了之后有什么影响。

| | commit | 说明 |
|---|---|---|
| 修复前 | `770ebaf` | 只加了测试，训练代码与 main（`c0adf29`）相同 |
| 修复后 | `3a12723` | `_compute_advantage` 只用真实行计算 advantage |

实验是在 `0bc4a9b` / `dbcdb87` 上跑的。之后这两个提交补了签名行，提交号变成上表的值，代码完全相同。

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
