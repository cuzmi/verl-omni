# 问题讲解：DanceGRPO 的两个 advantage 开关，改了也不生效

对应分支：`bug/dance-grpo-adv-norm-knobs`（目前只在本地，没有推送）。问题记录在 fork 的 [issue #2](https://github.com/cuzmi/verl-omni/issues/2)。实验数据和日志见同目录的 [README.md](README.md)。

## 一句话版本

配置里有两个开关，决定 advantage 用哪把"尺子"来换算：`algorithm.norm_adv_by_std_in_grpo` 和 `algorithm.global_std`。用 FlowGRPO 训练时，这两个开关有效；用 DanceGRPO 训练时，代码在"把开关交给计算函数"这一步把它们漏掉了。**不管怎么设，DanceGRPO 都按默认值（两个都是 true）计算，而且不报错、不提示。**

这次的修改只有一行：交开关的时候，把 DanceGRPO 也算上。

## 1. 先弄懂几个概念

### 1.1 advantage 回顾

上一个 bug 的讲解（[补齐行](../v1-pad-rows-advantage-stats/explainer.md)）里讲过：把正在训练的模型想象成一个练画画的学生。每个**题目**（prompt）让它画一组图，**打分老师**（奖励模型）给每张图打分，然后看每张图比同组平均好多少：

```
advantage = (这张图的分数 − 同组平均分) ÷ 尺子
```

- 正数：比同组平均好，训练时"以后多这样画"；负数：比平均差，"以后少这样画"。
- 绝对值越大，这一步训练对它的调整越大。

### 1.2 三把"尺子"

"除以什么"有三种选法，由两个开关决定：

| 开关设置 | 尺子（除以什么） | 谁这么用 |
|---|---|---|
| `norm_adv_by_std_in_grpo=true`、`global_std=true`（默认） | 整批所有图的分数波动幅度 | Flow-GRPO 的默认做法 |
| `norm_adv_by_std_in_grpo=true`、`global_std=false` | 本组自己的分数波动幅度 | DanceGRPO 论文官方训练脚本的做法（`--use_group`） |
| `norm_adv_by_std_in_grpo=false`（此时 `global_std` 不起作用） | 不除，直接用分差 | Dr. GRPO 论文的做法 |

"波动幅度"就是**标准差（std）**：一组分数彼此差得越多，标准差越大。

打个比方：两个班考同一场试。A 班的题简单，大家都在 80 分上下，最多差 2 分；B 班的题难，从 20 分到 90 分都有。

- 用**全年级的尺子**（整批）：A 班第一名只比班平均高 1 分左右，放到全年级看"只好了一点点"；B 班第一名高 35 分，"好很多"。
- 用**本班的尺子**（本组）：A 班第一名在 A 班里很突出，和 B 班第一名一样"突出"。
- **不换算**：直接看分差，1 分就是 1 分，35 分就是 35 分。

换成数字：2 个题目，每题画 8 张图（Wan2.2 的 DanceGRPO 配方就是每题 8 张，`rollout.n=8`）。

| | 8 张图的分数 | 组内标准差 |
|---|---|---|
| 简单题 | 8.0、8.1、7.9、8.2、7.8、8.0、8.1、7.9（几乎一样） | 0.13 |
| 难题 | 2、9、4、7、3、8、5、6（差别很大） | 2.45 |

16 张图放在一起的标准差是 2.12。三把尺子算出来的 advantage（每题 8 张图取绝对值的平均）：

| 尺子 | 简单题 | 难题 | 难题 ÷ 简单题 |
|---|---|---|---|
| 整批（默认） | 0.0473 | 0.9454 | 20 倍 |
| 本组（DanceGRPO 论文） | 0.7632 | 0.8165 | 1.07 倍 |
| 不除 | 0.1000 | 2.0000 | 20 倍 |

三把尺子没有绝对的对错：

- 整批的尺子让"分数差不多"的题目少学一点，因为那一点点差别可能只是打分老师的误差；
- 本组的尺子让每个题目学得一样多；
- Dr. GRPO 的作者认为，除以本组标准差会把"分数差不多"的题目放得太大，所以干脆不除。

**正因为各有道理，才做成开关让用户自己选。** 这次的 bug 就是：DanceGRPO 的用户选了也没用。

### 1.3 名字、注册表、调度函数

- DanceGRPO 和 FlowGRPO 算 advantage 用的是**同一个函数**（`compute_flow_grpo_outcome_advantage`），只是给它登记了两个名字：`flow_grpo` 和 `dance_grpo`。登记"名字 → 函数"的那张表叫**注册表**（registry）。
- 训练代码不直接调用这个函数，而是先调用一个"中间人"`compute_advantage`，叫**调度函数**：它按配置里的名字（`algorithm.adv_estimator`）去注册表里找到函数，再把数据和开关一起交给它。

打个比方：餐厅前台接单。A 套餐和 B 套餐其实是同一位厨师做的同一道菜。顾客在单子上写"少辣"，前台只在 A 套餐的单子上把备注转给厨房。点 B 套餐的顾客写了也白写，厨师按默认的辣度做，顾客也不知道备注被丢了。

## 2. 问题是什么

调度函数里交开关的那几行（main 上的代码，中文注释是为了讲解加的）：

```python
adv_estimator_fn = get_diffusion_adv_estimator_fn(adv_estimator)   # 按名字找到计算函数
if adv_estimator == DiffusionAdvantageEstimator.FLOW_GRPO:          # 只有名字是 flow_grpo 时……
    adv_kwargs["norm_adv_by_std_in_grpo"] = norm_adv_by_std_in_grpo  # ……才把两个开关交过去
    adv_kwargs["global_std"] = global_std
advantages, returns = adv_estimator_fn(**adv_kwargs)
```

名字是 `dance_grpo` 时，`if` 不成立，两个开关没交过去，计算函数就用自己的默认值（两个都是 `True`）。

用仓库里真实的代码算一下（4 张图：题目 a 的两张图得 1 分和 3 分，题目 b 的两张图得 10 分和 30 分）：

| 开关设置 | 应该得到 | flow_grpo | dance_grpo（修复前） |
|---|---|---|---|
| 默认（true、true） | −0.0755、+0.0755、−0.7552、+0.7552 | 相同 | 相同 |
| 本组尺子（true、false） | −0.7071、+0.7071、−0.7071、+0.7071 | 相同 | −0.0755、+0.0755、−0.7552、+0.7552 |
| 不除（false、true） | −1、+1、−10、+10 | 相同 | −0.0755、+0.0755、−0.7552、+0.7552 |
| 不除（false、false） | −1、+1、−10、+10 | 相同 | −0.0755、+0.0755、−0.7552、+0.7552 |

DanceGRPO 四种设置算出来**一模一样**，都等于默认设置的结果。修复后，dance_grpo 这一列和 flow_grpo 完全相同。

**什么时候会碰到**，两个条件同时满足：

1. 用 DanceGRPO 训练（`algorithm.adv_estimator=dance_grpo`，仓库里 Wan2.2 和 FLUX.1 的 DanceGRPO 配方）。新版（V1）和旧版（v0）训练器都一样，因为两者都通过这个调度函数计算 advantage。
2. 把 `global_std` 或 `norm_adv_by_std_in_grpo` 改成了 `false`。

仓库自带的配方都用默认值，所以**按配方原样跑不受影响**。但有一个很自然的场景会踩中：DanceGRPO 论文官方的训练脚本用的是"本组的尺子"，对应 verl-omni 的 `global_std=false`；而 verl-omni 的 DanceGRPO 配方用的是默认的"整批的尺子"。想和论文对齐的人会把 `global_std` 改成 `false`，结果改了没用，也没有任何提示。在上面简单题、难题的例子里，难题 ÷ 简单题本来应该是 1.07 倍，实际还是 20 倍。

## 3. 问题是怎么发现、怎么确认的

和上一个 bug 一样，是 2026-12-03 晚上那次找 bug 时发现的（用 Claude Code 辅助读代码）。

1. **看到可疑的组合**：在 `diffusion_algos.py` 里，同一个函数上面登记了两个名字（`flow_grpo`、`dance_grpo`）；而调度函数里只认 `flow_grpo` 一个名字。"一个东西有两个名字，某个地方却只认其中一个"，是很常见的 bug 来源。
2. **顺着配置项走一遍**：从 YAML 里的 `algorithm.global_std` 出发，看它一路怎么传：配置 → 训练器读出来（V1 的 `_compute_advantage`，以及旧版训练器）→ 交给调度函数 → 调度函数**只在 flow_grpo 时**交给计算函数。对 dance_grpo，这一环断了。
3. **想清楚为什么一直没人发现**：
   - 自带配方都用默认值，而默认值恰好等于计算函数自己的默认值，结果"看起来没问题"；
   - 原有的测试 `test_dance_grpo_advantage_return` 直接调用计算函数，绕过了调度函数；仓库里没有任何测试经过调度函数；
   - 开关被丢掉时不报错、不警告。
4. **先写一个会失败的测试**：让 `dance_grpo` 走调度函数，再直接调用计算函数，四种开关组合各比一次，结果应该相同。在没修的代码上跑（Modal 的 CPU 容器），3 种非默认组合失败，默认组合通过，和上面的分析完全吻合（提交 `a4afa2d`）。
5. **再修，再跑测试**：改一行之后，这个测试的 4 个用例全部通过，`tests/trainer/diffusion/` 下的测试也全部通过（提交 `2702e0c`）。问题记录在 fork 的 issue #2。
6. **今天（12-05）重新验证**：
   - 在 Modal 上把修复前、修复后、"修复放到最新的上游 main 上"三份代码各跑了一遍演示脚本和测试；
   - 查了 DanceGRPO 和 Flow-GRPO 两个原始仓库，确认两边默认的尺子确实不同；
   - 确认上游仓库里没有别人在修这个问题。

先写一个"会失败"的测试再修，好处和上次一样：修之前能证明 bug 真的存在，修之后能证明真的修好了，以后有人改坏了还会被这个测试拦下来。

## 4. 有哪几种解决方案

| 方案 | 做法 | 能修好吗 | 代价 |
|---|---|---|---|
| **A（本次采用）** | 把调度函数里的判断改成 `adv_estimator in (FLOW_GRPO, DANCE_GRPO)` | 能 | 1 行 |
| B | 不看名字，看找到的是不是这个函数：`adv_estimator_fn is compute_flow_grpo_outcome_advantage` | 能；以后再给这个函数登记新名字，也会自动覆盖 | 训练器要直接引用这个具体的计算函数，等于把通用的训练代码和某一个算法绑在一起 |
| C | 看计算函数"接不接受"这两个参数（检查函数签名），接受就交过去 | 能，最通用 | 规则藏在代码里，不如 A 直白；和 verl 的写法不一样 |
| D | 让计算函数自己从 `config` 里读这两个开关（verl 的 `grpo_passk` 就是这么做的） | 能 | 同一个开关有两个来源（参数和 config）；要改所有扩散模型共用的计算函数 |
| E | 开关被丢掉时报错或警告 | 不能，只是让问题看得见 | DanceGRPO 用户还是用不了这两个设置 |
| F（临时绕过，不改代码） | 配置里写 `algorithm.adv_estimator=flow_grpo`，其它保持 `dance_grpo` | 对自己的训练有效 | 每个用户都得先知道这个坑 |

几点说明：

- **A** 和 verl 自己的写法一致：verl 的调度函数里，也是用 `adv_estimator in (AdvantageEstimator.GDPO, "gdpo")` 这样的名字列表，来决定给哪些估算器多交哪些参数。仓库的贡献者文档也写着：估算器需要额外参数时，就扩展 `compute_advantage` 里 `if adv_estimator == ...` 那个分支。
- **B、C** 更"一劳永逸"，但今天的效果和 A 完全一样，因为注册表里只有这一个函数。为一个 bug 修复引入新写法，评审要多看、多讨论，可以留到以后重构时再考虑。
- **D** 会改动所有扩散模型共用的计算函数，影响面比 A 大得多。
- **F** 之所以可行，是因为 `algorithm.adv_estimator` 只被这个调度函数用到：选哪个模型适配器看 `actor_rollout_ref.model.algorithm`，选哪个 loss 看 `actor_rollout_ref.actor.diffusion_loss.loss_mode`，这两个保持 `dance_grpo` 就行。而 `flow_grpo` 和 `dance_grpo` 指向同一个函数，所以算出来的 advantage 和修复后的 dance_grpo 完全一样。仓库里 MixGRPO 的配方本来就是这么写的（`model.algorithm=mix_grpo` 加上 `algorithm.adv_estimator=flow_grpo`）。修复合并之前，这是给 DanceGRPO 用户的临时办法。

选 **A** 的理由：改动最小，和 verl、贡献者文档的写法一致；今天的效果和 B、C 完全相同；新写的测试能防止以后再坏。

## 5. 修改之后会有什么影响

### 会变的

- 只影响**用 DanceGRPO、并且改了这两个开关之一**的训练：现在设置真的生效了，结果和同样设置下的 FlowGRPO 完全相同（本来就是同一个函数）。
- 对这类训练来说，advantage 的大小会变，这正是用户想要的。比如设成 `norm_adv_by_std_in_grpo=false` 后，advantage 就是原始分差，大小取决于奖励模型的分数范围；loss 里还会把 advantage 截断在 ±`adv_clip_max`（默认 5）以内，分差超过 5 的部分会被截掉。
- 如果以前在"开关没生效"的情况下调好了学习率等参数，升级后要重新检查；正在训练的任务如果中途升级代码，前后两段的 advantage 算法会不一样。

### 不会变的

- **默认设置（两个都是 true）的结果一模一样**：修复前 dance_grpo 本来就按 true、true 算。演示里这一行的数字，修复前后完全相同。
- FlowGRPO，以及其它用 `flow_grpo` 估算器的算法（MixGRPO、GRPOGuard 等），都不受影响：这个分支对它们本来就成立。
- 仓库自带的 DanceGRPO 配方（都用默认值）不受影响。
- 没有改配置项、函数接口和 checkpoint 格式，不是破坏性修改（BREAKING）。
- 和 PR #1036（补齐行那个修复）改的是不同的文件，两个可以分别合并，不会冲突。

### 验证情况

- 新测试 `test_dance_grpo_dispatch_forwards_normalization_options`（4 个用例）：修复前 3 个失败（3 种非默认设置）、1 个通过；修复后 4 个都通过。
- 所有会用到调度函数的 CPU 测试（`tests/trainer/` 全部，加上另外两个引用了它的测试文件）：修复前 1280 个通过，失败的只有这 3 个新用例；修复后 1283 个全部通过。
- 把修复放到最新的上游 main（`4e14018`）上：补丁直接就能打上，1316 个测试全部通过。
- 第一次跑时还有 10 个 Megatron 配置测试没通过，修复前后都一样。原因在测试环境：这些测试要运行一个启动脚本，脚本会用 git 记下当前的提交号，而上传到 Modal 的代码里没有 `.git` 目录。补上一个 git 仓库再跑，就全部通过了，和这次修改无关。
- 完整的数字和日志见 [README.md](README.md)。

## 6. 想深入看代码的话

修复提交还没有推送，下面的链接指向上游 main 上还没修的代码（`c0adf29`）：

| 位置 | 作用 |
|---|---|
| [`diffusion_algos.py` 第 212–219 行](https://github.com/verl-project/verl-omni/blob/c0adf291908833e60dd2758504489a8484e821a0/verl_omni/trainer/diffusion/diffusion_algos.py#L212-L219) | 同一个计算函数登记了 `flow_grpo`、`dance_grpo` 两个名字；两个开关的默认值都是 `True` |
| [`ray_diffusion_trainer.py` 第 166 行起](https://github.com/verl-project/verl-omni/blob/c0adf291908833e60dd2758504489a8484e821a0/verl_omni/trainer/diffusion/ray_diffusion_trainer.py#L166-L213) | 调度函数 `compute_advantage`，**本次修改的地方**在第 206 行 |
| [`v1/trainer_base.py` 第 1623 行起](https://github.com/verl-project/verl-omni/blob/c0adf291908833e60dd2758504489a8484e821a0/verl_omni/trainer/diffusion/v1/trainer_base.py#L1623-L1641) | V1 训练器从配置里读出两个开关，交给调度函数 |
| [`diffusion_trainer.yaml` 第 73–79 行](https://github.com/verl-project/verl-omni/blob/c0adf291908833e60dd2758504489a8484e821a0/verl_omni/trainer/config/diffusion_trainer.yaml#L73-L79) | 两个开关的默认配置 |
| [Wan2.2 DanceGRPO 配方第 43 行](https://github.com/verl-project/verl-omni/blob/c0adf291908833e60dd2758504489a8484e821a0/examples/dancegrpo_trainer/wan22/run_wan22_5b_t2v_hpsv3_v1.sh#L43) | `algorithm.adv_estimator=dance_grpo` |

修改的就是第 206 行这一行：

```diff
-    if adv_estimator == DiffusionAdvantageEstimator.FLOW_GRPO:
+    if adv_estimator in (DiffusionAdvantageEstimator.FLOW_GRPO, DiffusionAdvantageEstimator.DANCE_GRPO):
```

新测试的思路（在 `tests/trainer/diffusion/test_diffusion_core_algos_on_cpu.py` 末尾）：同一份数据，一份走调度函数 `compute_advantage(data, "dance_grpo", ...)`，一份直接调用计算函数并带上同样的开关，两份结果必须相同。四种开关组合各测一次。

## 7. 顺带发现：verl 里也有同样的写法

verl-omni 是在 verl 之上扩展的。查 verl 的调度函数时顺便看到：verl 里的 `grpo_vectorized`（GRPO 的向量化版本，公式和 `grpo` 一样）也接受 `norm_adv_by_std_in_grpo` 这个参数，但 verl 的调度函数只给 `grpo` 交这个开关，`grpo_vectorized` 自己也不从 config 里读。在 verl-omni 固定使用的 verl 版本（`2b4ed68`）上实际跑了一下：`norm_adv_by_std_in_grpo=false` 时，`grpo` 给出原始分差，`grpo_vectorized` 仍然除以了标准差（数字见 [README.md](README.md)）。verl 最新的 main（2026-12-04）上，这几行代码还是一样（只读了代码，没有跑）。

这属于 verl 仓库，不在这次修复的范围内，记下来供以后参考。它也说明这类"开关被悄悄丢掉"的 bug 很常见：凡是"按名字决定交哪些参数"的地方，都值得顺着配置项走一遍检查。

## 8. 名词小抄

| 名词 | 意思 |
|---|---|
| GRPO | 一种 RL 算法：同一个题目生成一组结果，用组内的相对好坏（advantage）来学习 |
| FlowGRPO / DanceGRPO | 把 GRPO 用到图像、视频生成模型上的两种做法；在 verl-omni 里，它们算 advantage 用的是同一个函数 |
| Dr. GRPO | 一篇分析 GRPO 的论文，主张不除以标准差 |
| advantage | 这个结果比同组平均好多少（再除以"尺子"） |
| 标准差（std） | 一组数彼此差多少，差得越多越大 |
| `global_std` | 尺子用整批的标准差（true），还是本组的标准差（false） |
| `norm_adv_by_std_in_grpo` | 要不要除以标准差 |
| 注册表（registry） | 一张"名字 → 函数"的表，代码按配置里的名字去表里找函数 |
| 调度函数 | 按名字找到函数、再把数据和参数交给它的"中间人"，这里是 `compute_advantage` |
| `adv_clip_max` | loss 里 advantage 的上限，绝对值超过它的部分会被截掉，默认 5 |
| V1 / v0 训练器 | 新版和旧版的训练循环，旧版已标记为不推荐使用 |

## 相关链接

- 问题记录（fork 里的 issue #2）：https://github.com/cuzmi/verl-omni/issues/2
- DanceGRPO 原始仓库：https://github.com/XueZeyue/DanceGRPO（`fastvideo/train_grpo_flux.py` 里 `use_group` 那一段）
- Flow-GRPO 原始仓库：https://github.com/yifan123/flow_grpo（`flow_grpo/stat_tracking.py` 和 `config/base.py`）
- Dr. GRPO 论文：https://arxiv.org/abs/2503.20783
- 实验数据和日志：[README.md](README.md)

---

本文档由 AI（Claude Code）协助整理。
