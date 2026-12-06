# 实验结果：DanceGRPO 忽略两个 advantage 归一化开关

分支 `bug/dance-grpo-adv-norm-knobs` 的实验结果，对应 fork 的 [issue #2](https://github.com/cuzmi/verl-omni/issues/2)。第一次看的话，建议先读 [explainer.md](explainer.md)：用简单的例子讲问题是什么、怎么发现的、有哪些修法、改了之后有什么影响。

| | 代码 | 说明 |
|---|---|---|
| 修复前 | `a4afa2d` | 只加了测试，训练代码与 main（`c0adf29`）相同 |
| 修复后 | `2702e0c` | 调度函数 `compute_advantage` 给 `dance_grpo` 也交两个开关 |
| 修复 + 最新上游 | 上游 main `4e14018` 加上这两个提交的补丁 | 检查放到最新代码上是否还能用 |

两个提交都只在本地，还没有推送。

实验是在 `3b24406` / `5a84b6a` 上跑的。之后这两个提交补了 AI 协助声明、`Comment-Cleanup: done` 和签名行，提交号变成上表的值，代码完全相同。

## 问题

`flow_grpo` 和 `dance_grpo` 在注册表里指向同一个计算函数 `compute_flow_grpo_outcome_advantage`，它接受 `norm_adv_by_std_in_grpo` 和 `global_std` 两个参数。调度函数 `compute_advantage` 只在 `adv_estimator == flow_grpo` 时把这两个开关交给它，所以 `dance_grpo` 不管怎么设置，都按计算函数的默认值（`True`、`True`）计算，不报错也不警告。

## 实验设置

- 演示脚本 `demo_dance_grpo_norm.py` 调用仓库里真实的调度函数 `compute_advantage`（V1 和旧版训练器都用它）和计算函数 `compute_flow_grpo_outcome_advantage`。
- "应该得到"一列：直接调用计算函数并带上同样的开关，也就是这个设置本来应有的结果。
- 例 1：2 个题目 × 每题 2 张图，分数 [1, 3, 10, 30]，uid [a, a, b, b]，1 个时间步（和 issue 里的例子相同）。
- 例 2：2 个题目 × 每题 8 张图（Wan2.2 DanceGRPO 配方的 `rollout.n=8`），1 个时间步。简单题分数 [8.0, 8.1, 7.9, 8.2, 7.8, 8.0, 8.1, 7.9]，难题分数 [2, 9, 4, 7, 3, 8, 5, 6]。
- 四种开关组合 `(norm_adv_by_std_in_grpo, global_std)`：(True, True) 是默认，(True, False) 是 DanceGRPO 论文官方脚本的做法，(False, ·) 是 Dr. GRPO 的做法。

## 结果：每种设置下的 advantage

### 例 1：4 张图

| 开关设置 `(norm, global_std)` | 应该得到 | dance_grpo 修复前 | dance_grpo 修复后 |
|---|---|---|---|
| (True, True)，默认 | −0.0755、+0.0755、−0.7552、+0.7552 | 相同 | 相同 |
| (True, False) | −0.7071、+0.7071、−0.7071、+0.7071 | −0.0755、+0.0755、−0.7552、+0.7552 | 相同 |
| (False, True) | −1、+1、−10、+10 | −0.0755、+0.0755、−0.7552、+0.7552 | 相同 |
| (False, False) | −1、+1、−10、+10 | −0.0755、+0.0755、−0.7552、+0.7552 | 相同 |

"相同"表示和"应该得到"一列完全一致。修复前，dance_grpo 四种设置的结果都一样，只有默认设置是对的（1/4）；修复后 4/4 都对。flow_grpo 修复前后都是 4/4，作为对照。

### 例 2：简单题和难题各 8 张图

每题 8 张图 advantage 绝对值的平均：

| 开关设置 | 应该得到（简单题 / 难题 / 难题÷简单题） | dance_grpo 修复前 | dance_grpo 修复后 |
|---|---|---|---|
| (True, True)，默认 | 0.0473 / 0.9454 / 20.00 | 相同 | 相同 |
| (True, False) | 0.7632 / 0.8165 / 1.07 | 0.0473 / 0.9454 / 20.00 | 相同 |
| (False, True) | 0.1000 / 2.0000 / 20.00 | 0.0473 / 0.9454 / 20.00 | 相同 |
| (False, False) | 0.1000 / 2.0000 / 20.00 | 0.0473 / 0.9454 / 20.00 | 相同 |

想按 DanceGRPO 论文的做法用本组标准差（True, False）时，修复前难题的学习信号仍是简单题的 20 倍，修复后是 1.07 倍。

所有数字都在 `advantages.csv` 里；三份代码的演示输出见 `before_fix.log`、`after_fix.log`、`upstream_main_after_fix.log`。修复后和"修复 + 最新上游"两次的数字完全相同。

## 结果：测试

"相关 CPU 测试"指所有会用到调度函数 `compute_advantage` 的 CPU 测试：`tests/trainer/` 全部，加上 `tests/pipelines/test_minimax_h3_rollout_contract_on_cpu.py` 和 `tests/workers/rollout/rollout_vllm/test_vllm_omni_deploy_config_on_cpu.py`（这两个文件引用了同一个模块）。按 CI 的方式只收集 `*_on_cpu.py`，用 `-n auto --dist loadfile` 并行。

| | 新测试 `test_dance_grpo_dispatch_forwards_normalization_options`（4 个用例） | 相关 CPU 测试 |
|---|---|---|
| 修复前 | 3 个失败（3 种非默认设置），1 个通过（默认设置） | 1280 个通过、3 个失败（就是这 3 个新用例）、11 个跳过 |
| 修复后 | 4 个通过 | 1283 个通过、11 个跳过 |
| 修复 + 最新上游 main | 4 个通过 | 1316 个通过、11 个跳过（上游新增了测试，所以总数更多） |

修复后用 `ruff==0.12.2` 检查两个改动的文件：`ruff check` 和 `ruff format --check` 都通过。

### Megatron 配置测试的 8 个失败和 2 个错误（与修改无关）

第一次运行时，三份代码都有同样的 8 个失败和 2 个错误，全部来自 `tests/trainer/omni/` 下的 4 个 Megatron 配置测试文件（`test_avqa_megatron_config_on_cpu.py`、`test_avqa_video_megatron_config_on_cpu.py`、`test_geo3k_megatron_config_on_cpu.py`、`test_audiomcq_megatron_config_on_cpu.py`）。

原因是测试环境：这些测试会运行 `examples/gspo_trainer/qwen3_omni/` 下的启动脚本，脚本里有一行 `git rev-parse HEAD > "${RUN_DIR}/commit.txt"`。上传到 Modal 的代码快照不含 `.git` 目录，这行命令报 `fatal: not a git repository`（返回码 128），测试就失败了。CI 用 `actions/checkout` 拉代码，有 `.git`，不会碰到。

在容器里先建一个空的 git 仓库（`git init` 加一个空提交）再跑，这些测试全部通过，结果就是上表的数字。两次运行的日志都保留了：`before_fix.log` 等是第一次（无 `.git`），`suite_with_git/` 下是第二次，`suite_with_git/diagnosis_megatron_tests.log` 是定位原因时的输出。

## 顺带检查：verl 的 `grpo_vectorized`

在 verl-omni 固定使用的 verl（`2b4ed68`）上，用 verl 自己的 `compute_advantage`，分数 [1, 3, 10, 30]，uid [a, a, b, b]：

| `norm_adv_by_std_in_grpo` | `grpo` | `grpo_vectorized` |
|---|---|---|
| True | −0.7071、+0.7071、−0.7071、+0.7071 | 相同 |
| False | −1、+1、−10、+10 | −0.7071、+0.7071、−0.7071、+0.7071（开关被忽略） |

原因相同：verl 的调度函数只给 `grpo` 交这个开关，`grpo_vectorized` 自己也不从 config 里读。verl 最新的 main（`acaee214fc`，2026-12-04）上这几行代码没有变，只读了代码，没有跑。这是 verl 的代码，不在这次修复范围内。脚本：`side_check_verl_grpo_vectorized.py`，输出在 `before_fix.log` 的 `SIDE CHECK` 一节。

## 参考实现核对

- DanceGRPO（`XueZeyue/DanceGRPO` @ `15cc71d53c`）：`fastvideo/train_grpo_flux.py`、`train_grpo_wan_2_1.py` 在 `--use_group` 时用每组自己的均值和标准差；`scripts/finetune/finetune_flux_grpo.sh`、`finetune_wan_2_1_grpo.sh` 都传了 `--use_group`。对应 verl-omni 的 `global_std=false`。
- Flow-GRPO（`yifan123/flow_grpo` @ `879042cf57`）：`flow_grpo/stat_tracking.py` 的 `global_std=True` 是组内均值、整批标准差；`config/base.py` 默认 `sample.global_std = True`。对应 verl-omni 的默认设置。
- verl-omni 自带的三个 DanceGRPO 脚本都没有设置这两个开关，用的是默认值。

## 运行环境

2026-12-05，Modal 上的 Linux CPU 容器（8 vCPU、16 GiB 内存、无 GPU）：ubuntu 24.04、Python 3.12、torch 2.14.0+cpu、vLLM 0.33.0（CPU wheel），依赖安装方式与 `.github/workflows/cpu_unit_tests.yml` 一致，verl 为 `pyproject` 固定的 `2b4ed68`。和上一个实验用的是同一个镜像定义。

三份代码快照：修复前、修复后用 `git archive` 导出对应提交；"修复 + 最新上游"导出上游 main `4e14018`，再用 `git apply` 打上 `main..bug/dance-grpo-adv-norm-knobs` 的补丁（直接打上，没有冲突）。

## 复现

切到对应代码的仓库根目录，按 CI 的方式写好 `pytest.ini`（`python_files = *_on_cpu.py`），把两个脚本放到根目录，然后运行：

```bash
python demo_dance_grpo_norm.py
python side_check_verl_grpo_vectorized.py
pytest -v tests/trainer/diffusion/test_diffusion_core_algos_on_cpu.py::test_dance_grpo_dispatch_forwards_normalization_options
pytest -q -n auto --dist loadfile --asyncio-mode=auto tests/trainer/ \
  tests/pipelines/test_minimax_h3_rollout_contract_on_cpu.py \
  tests/workers/rollout/rollout_vllm/test_vllm_omni_deploy_config_on_cpu.py
```

在没有 `.git` 的目录里跑最后一条，会碰到上面说的 Megatron 配置测试失败。

## 文件

- `explainer.md`：入门讲解（问题、发现过程、几种修法、修改后的影响）
- `advantages.csv`：两个例子在三份代码上的全部 advantage
- `before_fix.log`、`after_fix.log`、`upstream_main_after_fix.log`：演示、新测试、相关 CPU 测试（无 `.git`）、ruff 的输出；修复前的日志里还有 verl 的顺带检查
- `suite_with_git/`：有 `.git` 时重跑相关 CPU 测试的结果，以及定位 Megatron 测试失败原因的输出
- `demo_dance_grpo_norm.py`：生成 advantage 数字的脚本
- `side_check_verl_grpo_vectorized.py`：verl `grpo_vectorized` 的顺带检查
