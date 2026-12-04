# 问题讲解：补齐时复印的样本，把真实样本的 advantage 算偏了

对应分支：`bug/v1-pad-rows-advantage-stats`。实验数据和日志见同目录的 [README.md](README.md)。

## 一句话版本

训练时，为了把图片平均分给每张显卡，代码会**复印几张图来凑数**。复印件和原图的"题目名"一样，在计算"同组平均分"和"分数波动幅度"时被当成了真图，结果**所有真图的 advantage 都被带偏了**。

这次的修改：算这两个统计量时只用真图，复印件的 advantage 直接给 0。

## 1. 先弄懂几个概念

### 1.1 模型在学什么

把正在训练的图像生成模型想象成一个**练画画的学生**：

- 每次给它一个**题目**（提示词，prompt），让它画几张图，比如 2 张。同一个题目画出来的几张图叫**一组**（group）。
- 一位**打分老师**（奖励模型，reward model）给每张图打分。
- 学生根据分数调整自己的画法。这就是强化学习（RL）。

### 1.2 advantage（优势）：这张图比同组其它图好多少

GRPO 这类算法不直接用分数，而是看**同一组里的相对好坏**：

```
advantage = (这张图的分数 − 同组平均分) ÷ 分数的波动幅度
```

- 结果是**正数**：比同组平均好，训练时"以后多这样画"。
- 结果是**负数**：比同组平均差，"以后少这样画"。
- "波动幅度"就是**标准差（std）**，作用是把分数换到统一的尺度上。默认配置 `global_std=True` 时，波动幅度用**整批所有图**一起算；设成 `False` 时，每组用自己组内的。

举个例子（就是测试里用的数据：3 个题目，每题 2 张图）：

| 题目 | 图 1 分数 | 图 2 分数 | 同组平均 |
|---|---|---|---|
| A | 1.0 | 0.0 | 0.5 |
| B | 0.0 | 1.0 | 0.5 |
| C | 0.5 | 0.25 | 0.375 |

A 的图 1 比平均高 0.5，advantage 是正的；A 的图 2 比平均低 0.5，advantage 是负的。

### 1.3 为什么要"补齐"（padding）

一张显卡训练太慢，通常用多张卡一起训练，叫**数据并行**：

1. 每张卡放一份一模一样的模型，各自拿一份数据，算出"模型该怎么改"（梯度）；
2. 所有卡**碰一次头**，把结果取平均，再一起更新模型。

每次碰头所有卡都必须到场，所以**每张卡分到的数据必须一样多**。就像 4 位老师分头批卷，每批完一轮要开会：卷子分得不均，卷子少的老师先批完走了，会就开不成。所以代码把数据分给各张卡之前会先检查，分不均就直接报错。另外，数据还要切成一样大的 **mini-batch**，每个 mini-batch 更新一次模型。

所以图的总数必须同时是"显卡数"和"mini-batch 大小"的倍数。数量不够时，代码（`_balance_batch`）会把**排在最前面的几张图复印一份**，接在后面凑数。

上面的例子里：4 张卡，每个 mini-batch 4 张图（2 个题目 × 每题 2 张），总数要是 4 的倍数。6 张不够，就把 A 的 2 张复印一份，凑成 8 张。

什么时候会数量不够？比如配置里的数字本身凑不整；或者某次生成图片（rollout）失败，某组少了几张图。默认配置 `trainer.v1.sampler.drop_incomplete_groups=false`，不完整的组会留下来继续训练。

## 2. 问题是什么

复印件上的**题目名（uid）和原图一样**。计算 advantage 的函数只认题目名，于是**把复印件当成了真图**：

- A 的两张图各被算了两次；
- `global_std=True` 时，整批的波动幅度从 0.437 变成 0.455，量分数的"尺子"变了；
- 所以**每一张真图**的 advantage 都变了，连没被复印的 B、C 也受影响。

打个比方：老师按全班的分数分布给成绩。为了方便分发，把某个同学的卷子复印了一份，统计分布时却把复印件也算了进去，结果每个人的成绩都被带偏了。

用仓库里的真实代码跑出来的数字（每组两张图的 advantage 一正一负、大小相同，表里只写大小）：

| advantage 大小（A、B、C 三组） | `global_std=True`（默认） | `global_std=False` |
|---|---|---|
| 不补齐（正确值） | 1.1429、1.1429、0.2857 | 0.8659、0.8659、0.8654 |
| 补齐后，修复前 | 1.0980、1.0980、0.2745（全部偏小约 4%） | 0.9352、0.8659、0.8654（A 组偏大约 8%） |
| 补齐后，修复后 | 和正确值完全相同 | 和正确值完全相同 |

`global_std=False` 时只有 A 组变了：A 组从 2 张变成 4 张，平均分还是 0.5；但算波动幅度时要除以"个数 − 1"，个数一变，A 组的波动幅度就从 0.577 变成了 0.535，advantage 跟着变大。

如果只复印了某一组的一部分，连**组平均分**都会被拉偏。比如 4 个题目、每题 4 张图，本来正好 16 张；有一组生成失败少了 1 张，只剩 15 张。假设要凑成 16 张，就只复印排在最前面的那 1 张。如果第一组的分数是 [1, 0, 0, 0]，复印的正好是那个 1，这组的平均分就从 0.25 变成了 0.4。

### 之前为什么没修好

之前的 PR #602 已经发现"复印件会混进训练"。它的做法是：**算完 advantage 之后**，把复印件自己的 advantage 改成 0，这样复印件对 loss 的贡献就是 0。但平均分和波动幅度在那之前已经算完了，真图的 advantage 已经偏了，改不回来。#602 的描述里也把这一点列为"留待后续修复"。

```
修复前：补齐（复印）→ 算 old log-prob 等 → 算 advantage（复印件被算进统计，错在这里）→ 复印件清零 → 更新模型
修复后：补齐（复印）→ 算 old log-prob 等 → 算 advantage（只用真图统计，复印件直接给 0）→ 复印件清零（原有步骤，保留）→ 更新模型
```

## 3. 问题是怎么发现、怎么确认的

2026-12-03 晚上，目标是在 verl-omni 里找真 bug，并且只用 CPU 或最多 2 张显卡来验证。过程是这样的：

1. **分头读代码**：用 Claude Code 把训练相关的代码分成几块，交给 4 个子代理（分出去的帮手）各读一块，专找"可能算错"的地方。
2. **帮手报来一个可疑点**：其中一个指出，V1 sync 模式补齐时复印出来的图，会参与 advantage 的平均分和波动幅度统计。
3. **自己核对代码和历史**：
   - 训练一步的顺序里，"复印件清零"排在"算 advantage"**之后**；
   - 算 advantage 的函数（`compute_flow_grpo_outcome_advantage`）只按题目名分组，分不出谁是复印件；
   - 翻提交历史，找到加入清零步骤的 PR #602，它的描述里写明"组统计被污染"是留待后续的问题；也没有找到其它 open 的 PR 或 issue 在修它。
4. **先写测试，证明问题真的存在**：同一份 6 张图，分别"不补齐"和"补齐后"算一遍 advantage。没有 bug 的话，真图的数值应该一模一样。在还没修的代码上跑（用 Modal 的 CPU 容器），两种 `global_std` 设置下都对不上，确认是真 bug（提交 `770ebaf`）。
5. **再修，再跑测试**：修完后这个测试通过，`tests/trainer/diffusion/` 下的 1071 个测试也全部通过（提交 `3a12723`）。问题记录在 fork 的 [issue #1](https://github.com/cuzmi/verl-omni/issues/1) 里。

先写一个"会失败"的测试再修，好处是：修之前能证明 bug 真的存在，修之后能证明真的修好了，以后有人改坏了还会被这个测试拦下来。

## 4. 有哪几种解决方案

| 方案 | 做法 | 能修好吗 | 代价 |
|---|---|---|---|
| **A（本次采用）** | 算 advantage 时先把复印件挑出去，只用真图算，算完给复印件填 0 | 两种设置都能修好 | 小：只改 trainer 里的 `_compute_advantage` 一个函数 |
| B | 先算 advantage，再补齐 | 能修好 | 要挪动训练流程里各步骤的顺序 |
| C | 给共享的 advantage 计算函数加一个"忽略这些行"的参数 | 能修好 | 要改所有 advantage 算法共用的接口 |
| D | 给复印件换一个新的题目名，让它们自成一组 | 只修好一半 | 默认的 `global_std=True` 下仍然算错 |
| E | 不补齐：数量不对就报错，或者扔掉多出来的图 | 能避开问题 | 训练会中断，或者浪费已经生成好的图 |

几点说明：

- **B** 可行，因为算 advantage 只需要分数和题目名，补齐之前就都有了。但要把"算 advantage"挪到"补齐"前面，每次训练的步骤顺序都会变，改动比 A 大；而且复印件会把算好的 advantage 一起复制过去，还是要清零。
- **C**：#602 写的后续方向是，让 trainer 的 `_compute_advantage` 或者共享的 `compute_advantage` 把复印件排除在外。A 选了前者，C 是后者。C 要改所有 advantage 算法共用的接口，以后新加的算法也都得支持这个参数，影响面更大。
- **D** 是个容易踩的坑：复印件自成一组以后，组内的平均分确实不受影响了，但 `global_std=True` 时，整批的波动幅度还是会把复印件算进去。
- **E**：`separate_async` 模式就是这么做的，数量不对直接报错。但 sync 模式下数量凑不整是会发生的（比如生成失败），为此让整个训练停下来代价太大；扔掉图则白白浪费了已经生成的图。

选 **A** 的理由：改动最小，两种设置都能完全修好，只在需要补齐时才起作用，也很容易写测试验证。

## 5. 修改之后会有什么影响

### 会变的

- 只在**需要补齐时**才有变化：V1 sync 模式下的 policy-gradient 训练（FlowGRPO、MixGRPO、DanceGRPO、GRPOGuard 等，advantage 用 `flow_grpo` 或 `dance_grpo` 计算），并且图的总数不能被"显卡数"和"mini-batch 大小"同时整除时。
- 这时真图的 advantage 会回到正确值，和"不补齐"时算出来的完全一样。
- 对训练的意义：学习信号的大小不再被复印件带偏。原来偏多少，取决于复印了几张、被复印的组分数怎么分布；上面的例子里是 4% 到 8%。

### 不会变的

- **不需要补齐时，结果和以前一模一样**：没有复印件标记时，代码直接走原来的路径。
- `separate_async` 模式（从不补齐），以及 DPO、DiffusionNFT 这类 direct-preference 算法（在补齐之前就走了另一条路），都不受影响。
- 没有改配置项，也没有改函数接口，不是破坏性修改（BREAKING）。
- 额外计算量几乎为零：只从分数和题目名两列里挑出几行，不会复制图片数据（latents）。

### 还没解决的（这次不涉及）

- 复印件仍会参加模型更新。它们的 advantage 是 0，对 loss 的贡献也是 0，但仍算在"求平均"的个数里，会稍微摊薄真图的梯度。#602 的测试写得很清楚：6 张真图加 2 张复印件时，loss 是真图的总和除以 8，而不是除以 6。
- 复印件仍算在 `ppo_kl`、`pg_clipfrac` 这些监控指标里，也仍要跑 old log-prob 和 ref 的计算。后者省不掉：数据必须先补齐才能分给各张卡，所以补齐没法挪到这些计算之后。以上两点 #602 都已经列出。
- 这次读代码时还看到一点（按代码推断，没有实际跑过）：如果开了 `use_kl_loss`，KL 那一项不看 advantage，复印件照样参与，等于被复印的图在 KL 项里算了两次。

### 验证情况

- 新测试 `test_sync_pad_rows_do_not_shift_real_row_advantages`（两种 `global_std` 各跑一次）：修复前 2 个都失败，修复后都通过。
- `tests/trainer/diffusion/` 下的全部 CPU 测试：修复后 1071 个全部通过；修复前只有这 2 个新测试失败，说明原有的测试都没能发现这个问题。
- 完整数据和日志见 [README.md](README.md)。

## 6. 想深入看代码的话

下面的链接指向修复后的提交 `3a12723`：

| 位置 | 作用 |
|---|---|
| [`_train_sampled_batch` 第 728、770、775 行](https://github.com/cuzmi/verl-omni/blob/3a12723c1cb14f60e0417892a03bce76e1df5574/verl_omni/trainer/diffusion/v1/trainer_base.py#L728-L775) | 训练一步的顺序：补齐 → 算 advantage → 清零 |
| [`_balance_batch`](https://github.com/cuzmi/verl-omni/blob/3a12723c1cb14f60e0417892a03bce76e1df5574/verl_omni/trainer/diffusion/v1/trainer_base.py#L1524) | 复印凑数，并给复印件打上 `_balance_is_pad` 标记 |
| [`_compute_advantage`](https://github.com/cuzmi/verl-omni/blob/3a12723c1cb14f60e0417892a03bce76e1df5574/verl_omni/trainer/diffusion/v1/trainer_base.py#L1624) | **本次修改的地方** |
| [`compute_flow_grpo_outcome_advantage`](https://github.com/cuzmi/verl-omni/blob/3a12723c1cb14f60e0417892a03bce76e1df5574/verl_omni/trainer/diffusion/diffusion_algos.py#L214) | 按 uid 分组，计算平均分和波动幅度 |

修改后的核心代码（中文注释是为了讲解加的，实际代码里没有）：

```python
is_pad = data.non_tensor_batch.get("_balance_is_pad")  # 哪些行是复印件；没补齐时为 None
advantage_data = data
if is_pad is not None:
    # 只取"分数"和"题目名"两列，并去掉复印件
    advantage_data = data.select(batch_keys=["sample_level_rewards"], non_tensor_batch_keys=["uid"])
    advantage_data = advantage_data.select_idxs(~is_pad)
advantage_data = compute_advantage(advantage_data, ...)  # 只用真图算平均分和波动幅度
if is_pad is None:
    return advantage_data  # 没补齐：和以前完全一样

# 放回原来的长度：真图填算好的值，复印件填 0
is_real = torch.from_numpy(~is_pad)
for key in ("advantages", "returns"):
    real_values = advantage_data.batch[key]
    values = real_values.new_zeros((len(data), *real_values.shape[1:]))
    values[is_real.to(values.device)] = real_values
    data.batch[key] = values
return data
```

## 7. 名词小抄

| 名词 | 意思 |
|---|---|
| RL（强化学习） | 模型做出结果，得到打分，再根据打分调整自己 |
| GRPO | 一种 RL 算法：同一个题目生成一组结果，用组内的相对好坏（advantage）来学习，不需要另外训练一个预测分数的模型 |
| policy-gradient（策略梯度） | 按 advantage 调整模型"多这样画、少这样画"的一类算法，GRPO 就属于这一类 |
| direct-preference | 另一类算法（如 DPO、DiffusionNFT），不走这里的 advantage 计算和补齐 |
| rollout | 让模型按题目生成图片的过程 |
| advantage | 这个结果比同组平均好多少（再除以波动幅度） |
| uid | 题目的编号，同一个题目生成的结果 uid 相同 |
| std / `global_std` | 标准差（波动幅度）/ 是否用整批数据来算标准差 |
| 数据并行（DP） | 多张显卡各放一份模型、各算一份数据，再合并结果 |
| mini-batch | 每次更新模型时用的一小批数据 |
| 补齐（padding） | 数量不能整除时，复制数据来凑数 |
| loss / 梯度 | 衡量"模型错了多少"的数 / 模型参数该往哪个方向改 |
| old log-prob | 更新前的模型生成这张图的概率（取对数），用来控制每次更新别改太多 |
| ref / KL | 参考模型，一般是训练开始前的模型 / 衡量现在的模型和参考模型差多远，加进 loss 里防止模型跑偏 |

## 8. 后续：审查又发现了两处问题

PR 提交后，审查指出第一次修复带来了两处新问题。这种"原来好好的，改完反而坏了"的问题叫**回归**。两处都已经修好，提交是 `0cd39fe` 和 `776dbe8`。

### 8.1 只剩一个分数时，advantage 变成 NaN

"波动幅度"衡量几个分数彼此差多少，至少要两个分数才算得出来。PyTorch 默认的公式要除以"个数 − 1"，只有 1 个分数时就成了除以 0，结果是 NaN（意思是"不是一个数"）。NaN 会"传染"：loss、梯度、模型参数都会跟着变成 NaN，训练就坏了。

| | 参与统计的分数 | 波动幅度 | advantage |
|---|---|---|---|
| 修之前（main） | [0.75, 0.75]（含复印件） | 0 | 0 |
| 第一次修复后（`3a12723`） | [0.75] | NaN | NaN |
| 现在（`776dbe8`） | [0.75] | 0 | 0 |

要同时满足三个条件才会碰到：用默认的 `global_std=True`；去掉复印件后这批只剩 1 张真图；每张图只训练 1 个时间步。

修法：只有一个分数时，改用"除以个数"的算法，结果是 0，就是"没有别人可比，所以没有波动"。同一个文件里已经有同样的写法。

### 8.2 补齐时漏掉了 `reward_baselines`

有些自定义算法除了分数，还要一条"参考线"（baseline），算法是 advantage = 分数 − 参考线。第一次修复时，给真图单独抄的那份表格只抄了"分数"和"题目名"两列，把参考线漏掉了，这些算法一遇到补齐就报错。仓库里目前没有算法用这一列，只影响用户自己注册的算法。

修法：批次里有这一列时，也一起保留真图那部分。

### 8.3 怎么确认是这次 PR 引起的

把两个新测试分别放在三个版本上跑：

| 版本 | 单个分数（`global_std=True`） | 单个分数（`global_std=False`） | 保留 `reward_baselines` |
|---|---|---|---|
| main | 通过 | 通过 | 通过 |
| 第一次修复后（`3a12723`） | 失败（NaN） | 通过 | 失败（TypeError） |
| 现在（`776dbe8`） | 通过 | 通过 | 通过 |

main 上通过、第一次修复后失败，说明问题是这次 PR 带进来的，所以在同一个 PR 里修；如果 main 上也失败，就说明是原来就有的问题，应该另开 PR。修好后，`tests/trainer/diffusion/` 的 CPU 测试 1074 个全部通过，即原来的 1071 个加上 3 个新用例。完整结果见 [README.md](README.md) 的"审查后的两处修复"一节。

## 相关链接

- PR #602（之前的半个修复）：https://github.com/verl-project/verl-omni/pull/602
- 问题记录（fork 里的 issue #1）：https://github.com/cuzmi/verl-omni/issues/1
- 修复分支：https://github.com/cuzmi/verl-omni/tree/bug/v1-pad-rows-advantage-stats
- 实验数据和日志：[README.md](README.md)

---

本文档由 AI（Claude Code）协助整理。
