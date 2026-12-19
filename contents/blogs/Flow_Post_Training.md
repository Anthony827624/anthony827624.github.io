---
title: "Flow Model的强化学习后训练：从反向过程到前向过程"
tldr: "梳理Flow-GRPO, DanceGRPO, MixGRPO, TempFlow-GRPO, FPO, AWM, DiffusionNFT, DiffusionART八篇工作，围绕在流模型无法拿到log-likelihood，如何拿到policy gradient里的似然比。"
date: "2026-10-30"
---

## Introduction: 为什么Flow Model的RL是个问题

### 0.1 从LLM说起

大语言模型（LLM）的强化学习后训练可以概括成三步：

1. 让模型自己生成回答
2. 用奖励（reward）给回答打分
3. 提高高分回答的概率、降低低分回答的概率

第三部依赖**策略（policy）给这个回答的对数概率$\log\pi_\theta(y\mid c)$**。对自回归（Autoregressive）模型来说，它几乎是免费的，就是每个token的log-softmax加起来，仅仅需要一次前向传播。

但是图像和视频生成的主流模型，比如SD3.5、FLUX、HunyuanVideo，已经从扩散模型（Diffusion Model）转向了流匹配（Flow Matching/Rectified Flow/FlowMap）。同样的三步流程如果直接套用，会在以下几个地方卡住：

1. 没有Exploration：Flow Model常用确定性常微分方程（ODE）采样，模型自身没有随机性可供探索。
2. 没有likelihood：生成一张图要沿ODE积分几十步，这张图的精确对数概率就需要沿整条轨迹去积分速度场的散度，代价非常高，无法放进训练循环。
3. 没有Efficiency：每个样本都要几十次前向传播，在线RL又需要大量rollout，采样成本极高无比。

所以就有一些针对Flow Model的后训练方法出来了！

### 0.2 全文的Main Problem

PPO、GRPO这类policy gradient方法的核心是一个**似然比（likelihood ratio）**：
$$
r(\theta)=\frac{\pi_\theta(x\mid c)}{\pi_{\theta_{\text{old}}}(x\mid c)}
$$
本文讨论的8篇工作，其实都可以看成在回答同一个问题：

> Flow Model拿不到$\log\pi_\theta$，那么这个比值从哪里来？

目前有两条主要路线，外加一个试图融合两者的方法：

- 路线A：反向过程RL。把去噪链拆成几十个小步，每一步人为注入高斯噪声，也就是把ODE改造成等价的SDE。这样子每一步都是一个高斯分布，比值就有了闭式解。代表工作为Flow-GRPO, DanceGRPO, MixGRPO, TempFlow-GRPO。
- 路线B：前向过程RL。不碰采样过程，而是用训练时就在用的Flow Matching损失作为对数似然的ELBO。采样器可以是任意黑盒。代表工作为FPO, AWM, Diffusion NFT。
- 融合：DiffusionART同时诊断了两条路线的弱点，A 的信用分配差，B 的训练不稳定，并尝试取两者之长。

| 论文          | 路线    | TLDR                                                         |
| ------------- | ------- | ------------------------------------------------------------ |
| Flow-GRPO     | Reverse | 开山之作：ODE2SDE，让每一步都有高斯似然；训练时使用更少去噪步 |
| DanceGRPO     | Reverse | 统一Diffusion和Rectified Flow，扩展到视频，关注规模化稳定性  |
| MixGRPO       | Reverse | 只在一个滑动窗口内用SDE并优化，窗口外用ODE，大幅降低开销     |
| TempFlow-GRPO | Reverse | 轨迹分叉给中间步做credit assignment，按噪声水平给每一步加权  |
| FPO           | Forward | 用Flow Matching损失之差近似对数似然比，将采样器视为黑盒      |
| AWM           | Forward | 证明Reverse Process RL等价于“带噪声目标”的Flow Matching，因而方差更大 |
| DiffusionNFT  | Forward | 正负样本对比，直接在前向过程上做策略改进，跳出Policy Gradient框架 |
| DiffusionART  | Mixture | 先聚合Reward再施加到Reverse Process上，配合信赖域式的恢复更新 |

本文先在第1节把所需的背景知识讲清楚：Flow Matching、Policy Gradient，以及"似然比从哪来"这个问题的两种标准答案。之后的章节逐条路线展开。

## 1. 预备知识

### 1.1 Flow Matching：学一个速度场

本文统一采用Rectified Flow的约定（与Flow-GRPO一致）：

- $x_0\sim p_{\text{data}}$是真实数据，$x_1\sim\mathcal{N}(0,I)$是纯噪声
- $t\in[0,1]$，其中$t=0$是数据端，$t=1$是噪声端。

Rectified Flow在数据和噪声之间拉一条直线：
$$
x_t=(1-t)x_0+tx_1\label{interp}
$$
沿这条直线的速度是$u=\frac{dx_t}{dt}=x_1-x_0$，也就是由噪声端指向数据端。网络$v_\theta(x_t,t)$被训练去回归这个速度，这就是条件流匹配（Conditional Flow Matching, CFM）：
$$
\mathcal{L}_{\text{CFM}}(\theta)=\mathbb{E}_{t,x_0,x_1}\left[ \| v_\theta(x_t,t)-(x_1-x_0) \|^2 \right] \label{cfm}
$$
训练好之后，从噪声出发，沿着ODE一路从$t=1$积分到$t=0$，即$dx_t=v_\theta(x_t,t)$，就得到一个样本。最简单的Euler离散化是：
$$
x_{t-\Delta t}=x_t-v_{\theta}(x_t,t)\Delta t \label{euler}
$$
一个点$x_t$可能来自很多不同的（数据，噪声）配对，每个配对给出的“目标速度”$x_1-x_0$都不一样。网路学到的是这些目标速度的**平均值**，也就是边缘速度场$v_t(x)=\mathbb{E}[x_1-x_0\mid x_t=x]$。用单个配对的速度当监督信号看起来很粗糙，但下面的证明说明，它和直接回归边缘速度场的梯度完全一样，代价只是多了一项与参数无关的“目标噪声”。

<details>
<summary>展开证明：Conditional Flow Matching与Marginal Flow Matching的梯度相同。</summary>

记$u=x_1-x_0$，边缘速度场为$v_t(x) = \mathbb E[u \mid x_t = x]$。把条件损失按$v_t$拆开：
$$
\begin{aligned}
\mathbb E\big\|v_\theta(x_t,t) - u\big\|^2 = {}& \mathbb E\big\|v_\theta(x_t,t)-v_t(x_t)\big\|^2 + \mathbb E\big\|v_t(x_t) - u\big\|^2 \\

& + 2\,\mathbb E\big[\langle v_\theta(x_t,t) - v_t(x_t),\; v_t(x_t) - u\rangle\big]
\end{aligned}\notag
$$
交叉项是$\mathbb{E}\big[ \langle a,b \rangle \big]$，其中：

- $a=v_\theta(x_t,t) - v_t(x_t)$：网络输出减去边缘速度场。两者都是$x_t$和$t$的函数，所以$a$只依赖$x_t$
- $b=v_t(x_t) - u$：其中$u=x_1-x_0$，因此$b$就依赖于$x_t$具体是由哪一对$(x_0,x_1)$所构成的

这里的关键是，同一个$x_t$可以由很多不同的$(x_0,x_1)$配对插值得到。所以固定$x_t$后，$a$就定下来了，而$u$（因此$b$）仍然是随机的。

**分两层求期望**：我们可以把总期望拆成“外层对$x_t$、内层对给定$x_t$时的$(x_0,x_1)$”：
$$
\mathbb{E}\big[ \langle a,b \rangle \big]=\mathbb{E}_{x_t}\big[\mathbb{E}[\langle a,b \rangle]\mid x_t\big] \notag
$$
对于内层$\mathbb{E}[\cdot\mid x_t]$：

- $a$是常数：因此可以提到期望外面，即$\mathbb{E}[\langle a,b \rangle\mid x_t]=\langle a,\mathbb{E}[b\mid x_t]\rangle$。
- $\mathbb{E}[b\mid x_t]$为零：由于$v_t(x_t)$在给定$x_t$时是常数，所以$\mathbb{E}[b\mid x_t]=v_t(x_t)-\mathbb{E}[u\mid x_t]=v_t(x_t)-v_t(x_t)=0$。

所以内层是$\langle a,0 \rangle=0$，外层再取期望还是0，交叉项消失！
$$
\mathcal L_{\text{CFM}}(\theta) = \underbrace{\mathbb E\big\|v_\theta(x_t,t) - v_t(x_t)\big\|^2}_{\text{边缘 FM 损失}} + \underbrace{\mathbb E\big\|v_t(x_t) - u\big\|^2}_{\text{与 }\theta\text{ 无关的目标噪声}} \notag
$$

第二项不依赖 $\theta$，所以两种损失有相同的最优解和相同的梯度。但用单个样本估计梯度时，第二项代表的目标波动会进入随机梯度，使梯度估计的方差更大。

</details>

### 1.2 为什么拿不到似然

对确定性ODE采样得到的样本$x_0$，其精确对数概率满足（瞬时变量替换公式）：
$$
\log p_0(x_0) = \log p_1(x_0) + \int_{0}^{1}\nabla\cdot v_t(x_t)dt \label{cov}
$$
其中积分沿着生成这个样本的整条ODE轨迹进行。

速度场在某处“发散”（散度为正），概率质量就被摊薄；“汇聚”（散度为负）则被压缩。如果要知道终点的概率密度，就需要把沿途每一处的摊薄或者压缩全都累加起来。这有两个麻烦：

1. 散度$\nabla\cdot v$是雅可比矩阵的trace，维度等于latent的维度（图像latent动辄数万维），只能用Hutchinson之类的随机估计，方差很大。
2. 要对$\theta$求梯度，就得穿过整条轨迹反向传播。在Flow-GRPO中也明确指出，确定性动力学下计算$p(x_{t-1}\mid x_t,c)$需要做散度估计，代价很高。

此外还有一个更根本的问题：确定性采样除了初始噪声没有任何随机性，RL赖以学习的**探索**无从谈起。

<details>

<summary>展开证明：瞬时变量替换公式</summary>

在ODE，即$\frac{dx_t}{dt}=v_t(x_t)$下，边缘密度满足连续性方程：
$$
\partial_t p_t(x) + \nabla\cdot(p_t(x)v_t(x))=0 \notag
$$
沿一条轨迹$x_t$对$\log p_t(x_t)$求全导数：
$$
\frac{\mathrm d}{\mathrm dt}\log p_t(x_t) = \frac{1}{p_t}\Big(\partial_t p_t + \nabla p_t \cdot v_t\Big) = \frac{1}{p_t}\Big(-\nabla\cdot(p_t v_t) + \nabla p_t\cdot v_t\Big) = -\nabla\cdot v_t(x_t) \notag
$$

最后一步用了 $\nabla\cdot(p_t v_t) = \nabla p_t\cdot v_t + p_t\,\nabla\cdot v_t$。从 $t=1$ 积分到 $t=0$：
$$
\log p_0(x_0) - \log p_1(x_1) = \int_1^0 -\nabla\cdot v_t(x_t)\,\mathrm dt = \int_0^1 \nabla\cdot v_t(x_t)\,\mathrm dt \notag
$$
即得结论。

</details>

### 1.3 Policy Gradient、PPO和GRPO

给定提示词$c$，策略$\pi_\theta(\cdot\mid c)$生成样本$x$，奖励为$r(x,c)$。目标是最大化期望奖励$J(\theta) = \mathbb E_{c}\,\mathbb E_{x\sim\pi_\theta(\cdot\mid c)}[r(x,c)]$，其梯度为：
$$
\nabla_\theta J(\theta) = \mathbb E_{c,\,x\sim\pi_\theta}\Big[\big(r(x,c) - b(c)\big)\,\nabla_\theta \log \pi_\theta(x\mid c)\Big] \label{pg}
$$
其中$b(c)$是任意只依赖$c$的基线（Baseline），不改变梯度的期望，但能降低方差。$A = r - b$称为**优势**（advantage）。这个公式的意思很简单：把高于平均分的样本的对数概率往上推，低于平均分的往下压。

**PPO** 在此基础上做了两件事：用旧策略$\pi_{\theta_{\text{old}}}$采集的样本做多轮更新（因此需要重要性比值 $r(\theta)$ 修正），并把比值截断在$[1-\varepsilon, 1+\varepsilon]$内，防止一步走得太远：
$$
\mathcal J_{\text{PPO}}(\theta) = \mathbb E\Big[\min\big(r(\theta)\,A,\; \operatorname{clip}(r(\theta), 1-\varepsilon, 1+\varepsilon)\,A\big)\Big],\qquad r(\theta) = \frac{\pi_\theta(x\mid c)}{\pi_{\theta_{\text{old}}}(x\mid c)} \label{ppo}
$$
**GRPO** 去掉了 PPO 的价值网络。对同一个 prompt 采样一组 $G$ 个样本，用组内统计量归一化奖励作为优势：
$$
A_i = \frac{r(x^i, c) - \operatorname{mean}\big(\{r(x^j, c)\}_{j=1}^G\big)}{\operatorname{std}\big(\{r(x^j, c)\}_{j=1}^G\big)} \label{grpo}
$$
很多实现还会加一项 $-\beta\,D_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})$，让模型不要离预训练模型太远。图像生成天然适合GRPO：对同一个prompt生成一组图，“比同组平均好多少”就是最自然的优势估计，不需要额外训练一个价值网络。

注意：式 $\eqref{pg}$ 和式 $\eqref{ppo}$ 里都出现了$\pi_\theta(x\mid c)$，这正是上文说拿不到的东西。

<details>
<summary>展开证明：对数导数技巧与基线不变性</summary>

**对数导数技巧**：对固定$c$：
$$
\begin{aligned}
\nabla_\theta \mathbb E_{x\sim\pi_\theta}[r(x)] &= \int r(x)\,\nabla_\theta \pi_\theta(x)\,\mathrm dx \\
&= \int r(x)\,\pi_\theta(x)\,\nabla_\theta\log\pi_\theta(x)\,\mathrm dx \\
&= \mathbb E_{x\sim\pi_\theta}\big[r(x)\,\nabla_\theta\log\pi_\theta(x)\big]
\end{aligned}\notag
$$
这里用了$\nabla_\theta\pi_\theta = \pi_\theta\nabla_\theta\log\pi_\theta$。注意奖励$r$只以数值的形式出现，不需要对它求导，所以奖励可以是检测器、OCR、VLM 打分等任意黑盒。

**基线不变性**：对任意不依赖$x$的$b$：
$$
\mathbb E_{x\sim\pi_\theta}\big[b\,\nabla_\theta\log\pi_\theta(x)\big] = b\int\nabla_\theta\pi_\theta(x)\,\mathrm dx = b\,\nabla_\theta\!\int\pi_\theta(x)\,\mathrm dx = b\,\nabla_\theta 1 = 0 \notag
$$
所以减去基线不改变梯度期望。GRPO 的组内均值就是对$b(c)$的一个蒙特卡洛估计；除以组内标准差则是一种额外的尺度归一化，严格来说会改变梯度的尺度，但实践中能稳定训练。

</details>

### 1.4 似然比从哪里来？

#### 1.4.1 答案一：把去噪链看成多步MDP

把采样过程离散到时间网格$1 = t_K > t_{K-1} > \dots > t_0 = 0$上，简记$x_k:=x_{t_k}$。DDPO 提出可以把去噪过程看成一个马尔可夫决策过程（MDP）：

- 状态$s_k = (c, t_k, x_k)$，动作$a_k=x_{k-1}$
- 策略$\pi_\theta(a_k\mid s_k) = p_\theta(x_{k-1}\mid x_k, c)$
- 只有最后一步有奖励：$r(x_0, c)$

整条轨迹$\tau = (x_K, \dots, x_0)$的概率可以分解为$p_\theta(\tau\mid c) = p(x_K)\prod_{k=1}^{K} p_\theta(x_{k-1}\mid x_k, c)$，于是策略梯度就变成了：
$$
\nabla_\theta J(\theta) = \mathbb E_{\tau\sim p_\theta}\Big[A(x_0, c)\sum_{k=1}^{K}\nabla_\theta\log p_\theta(x_{k-1}\mid x_k, c)\Big] \label{mdp-pg}
$$
这一步的精妙之处在于"换掉了要算的东西"：终点的边缘似然$\log p_\theta(x_0)$很难算，但轨迹似然可以拆成每一步的转移似然之和，而每一步只要是个简单分布（比如高斯）就很好算。PPO 的比值也相应地变成逐步的比值，即：
$$
r_k(\theta) = \frac{p_\theta(x_{k-1}\mid x_k, c)}{p_{\theta_{\text{old}}}(x_{k-1}\mid x_k, c)}
$$
但对于Flow Model，问题马上就来了：在确定性ODE下，式$\eqref{euler}$意味着$p_\theta(x_{k-1}\mid x_k)$是一个狄拉克$\delta$函数，没有可用的密度，也没有随机性。因此针对Reverse Process的后训练工作，就是**把每一步变成一个有随机性、有闭式密度的高斯转移**，同时尽量不改变模型原本的生成分布。

这个表述还埋下了两个后续工作要处理的问题：

1. **信用分配（Credit Assignment）**：式$\eqref{mdp-pg}$中所有步共享同一个终点优势$A(x_0, c)$，哪一步真正贡献了好结果是分不清的。
2. **采样器绑定**：训练时必须使用这个特定的随机采样器，否则就没有逐步的似然。

<details>
<summary>展开证明：轨迹形式的策略梯度</summary>

奖励只依赖终点$x_0$，而$x_0$的边缘分布由轨迹分布边缘化得到，所以
$$
J(\theta) = \mathbb E_{x_0\sim p_\theta}[r(x_0)] = \mathbb E_{\tau\sim p_\theta}[r(x_0)] \notag
$$
对轨迹分布使用对数导数技巧（见1.3节证明详情）：
$$
\nabla_\theta J = \mathbb E_{\tau\sim p_\theta}\big[r(x_0)\,\nabla_\theta\log p_\theta(\tau)\big] \notag
$$
轨迹似然的对数为
$$
\log p_\theta(\tau) = \log p(x_K) + \sum_{k=1}^{K}\log p_\theta(x_{k-1}\mid x_k, c) \notag
$$
初始噪声分布$p(x_K) = \mathcal N(0, I)$与$\theta$无关，求梯度后消失，于是
$$
\nabla_\theta J = \mathbb E_{\tau}\Big[r(x_0)\sum_{k=1}^{K}\nabla_\theta\log p_\theta(x_{k-1}\mid x_k, c)\Big] \notag
$$
再按1.3节减去基线，$r$换成$A$，即得式$\eqref{mdp-pg}$。

</details>

#### 1.4.2 答案二：用ELBO代替似然

Diffusion Model和Flow Model的训练损失本身就和似然有关：在合适的加权下，单个干净样本$x_0$上的去噪损失等于负的证据下界（ELBO）加一个与参数无关的常数：
$$
\mathcal L_\theta(x_0) = -\operatorname{ELBO}_\theta(x_0) + \text{const},\qquad \operatorname{ELBO}_\theta(x_0) \le \log \pi_\theta(x_0) \label{elbo}
$$
于是可以用ELBO之比代替似然之比：
$$
\hat r(\theta) = \frac{\exp\big(\operatorname{ELBO}_\theta(x_0)\big)}{\exp\big(\operatorname{ELBO}_{\theta_{\text{old}}}(x_0)\big)} = \exp\big(\mathcal L_{\theta_{\text{old}}}(x_0) - \mathcal L_\theta(x_0)\big) \label{fpo-ratio}
$$
实践中，$\mathcal L_\theta(x_0)$用若干组随机抽取的$(t, x_1)$做蒙特卡洛估计，新旧两个模型共用同一组随机数。

Flow Matching的损失小，说明模型“很擅长把噪声推向$x_0$”，也就意味着$x_0$在这个模型下更可能被生成。所以“让高优势样本的Flow Matching损失变小”就近似于“提高高优势样本的似然”。这条路线有几个吸引人的地方：

- **完全不碰采样器**：样本可以由任意ODE/SDE求解器、任意步数生成，训练时只需要终点$x_0$。
- **没有长链信用分配**：整张图被当作一个“动作”，MDP的时间跨度只有1步。
- **和预训练目标一致**：RL阶段优化的仍是Flow Matching损失，只是按优势重新加权。这和LLM里“预训练与RL都在优化对数似然”的对称性是一致的。

代价也很清楚：ELBO只是似然的下界，式$\eqref{fpo-ratio}$里混进了“ELBO与真实似然的差距”这一项，并且只用少量$(t,x_1)$估计时，比值本身也有偏差。

### 1.6 小结

|              | 路线 A：反向过程（MDP）     | 路线 B：前向过程（ELBO）       |
| ------------ | --------------------------- | ------------------------------ |
| “动作”是什么 | 每一步去噪$x_k \to x_{k-1}$ | 整个终点样本$x_0$              |
| 似然从哪来   | 每步高斯转移的闭式密度      | Flow Matching损失（ELBO 代理） |
| 是否精确     | 对所用的SDE采样器是精确的   | 近似（下界+蒙特卡洛估计）      |
| 采样器       | 必须是特定的随机采样器      | 任意黑盒                       |
| 信用分配     | $K$ 步共享一个终点优势      | 单步，无此问题                 |
| 训练目标     | 与预训练目标不同            | 与预训练目标一致               |

## 2. 路线A：反向过程RL

在1.4.1节说过，路线A的核心思路是把去噪链看成一个多步的MDP，每一步都是一个有闭式密度的高斯转移。只要能做到这一点，PPO和GRPO就可以原封不动地进行套用。这一节的四篇论文都建立在这个框架上，他们的区别可以归结为四个设计选择：

1. **在哪些步注入噪声**：哪些步是“随机动作”，哪些步是确定性的ODE；
2. **在哪些步计算梯度**：哪些步的比值进入损失；
3. **每一步的梯度权重是多少**；
4. **组怎么分**：同一组样本是否共享初始噪声，优势在哪个范围内归一化；

### 2.1 Flow-GRPO：让每一步都变成高斯

#### 2.1.1 ODE $\to$ SDE：注入噪声，但不改变分布

对任意的噪声强度$\sigma_t\ge0$，下面这个随机采样步与原来的ODE有**相同的边缘分布**$p_t$（在步长趋于零的连续时间极限下）：
$$
x_{t-\Delta t}=x_t-\left[ v_\theta(x_t,t)-\frac{\sigma_t^2}{2t}(x_t+(1-t)v_\theta(x_t,t))\right]\Delta t+\sigma_t\sqrt{\Delta t}\,\epsilon,\quad \epsilon\sim\mathcal{N}(0,I)\label{sde}
$$
$\sigma_t=0$时它就退化为普通的Euler ODE步，即式$\eqref{euler}$。Flow-GRPO取$\sigma_t=a\sqrt{\frac{t}{1-t}}$，默认$a=0.7$：噪声端（$t$大）注入的噪声多，数据端（$t$小）注入的少。

在式$\eqref{sde}$中括号里多出来的那一项，其实有很直观的含义。在Rectified Flow中，$x_t+(1-t)v_\theta(x_t,t)$正好是模型对**初始噪声**$x_t$的预测，记为$\hat{x}_1$。所以式$\eqref{sde}$可以改写为：
$$
x_{t-\Delta t}=\underbrace{x_t-v_\theta\Delta t}_{\text{原来的ODE步}}-\underbrace{\frac{\sigma_t^2}{2t}\hat{x}_1\Delta t}_{\text{多去掉一点预测噪声}}+\underbrace{\sigma_t\sqrt{\Delta t}\,\epsilon}_{\text{再加一点新噪声}} \label{sde-intuition}
$$

也就是说：**要额外加多少新噪声，就先额外去掉多少旧噪声**。一减一加之后，样本的分布保持不变，但每一步都有了随机性。这里$-\frac{\hat{x}_1}{t}$正是边缘分布的得分函数$\nabla{\log{p_t(x_t)}}$，所以这个修正项本质上是“沿得分方向多走一小步”，用来抵消扩散项把分布摊开的效果。

<details>

<summary>展开证明：为什么这个SDE步保持边缘分布</summary>

**第一步：换成“生成时间”**。为了只用正向时间的Fokker-Planck方程，令$\tau=1-t$，$y_\tau:=x_{1-\tau}$，于是生成过程变成$\tau$从0到1的正向演化。原来的ODE变成了$\frac{dy_\tau}{d\tau}=-v_{1-\tau}(y_\tau)$，$y_{\tau}$的边缘密度为$q_\tau:=p_{1-\tau}$。由连续性方程：
$$
\partial_{\tau}q_\tau=\nabla\cdot(v_{1-\tau}q_{\tau})
$$
**第二步：构造同边缘的SDE**。考虑SDE $dy_{\tau}=f(y_\tau,\tau)d\tau+\sigma dW_r$，它的Fokker-Planck方程为：
$$
\partial_\tau q_\tau=-\nabla\cdot(f\;q_\tau)+\frac{\sigma^2}{2}\Delta q_\tau=-\nabla\cdot(f\;q_\tau)+\frac{\sigma^2}{2}\nabla\cdot(q_\tau\nabla{\log{q_\tau}})
$$
这里用了$\Delta q=\nabla\cdot(\nabla q)=\nabla(q\nabla{\log{q}})$。要让两个方程的右侧相同，只需要括号内的通量相等，即：
$$
-f\;q_\tau+\frac{\sigma^2}{2}q_\tau\nabla{\log{q_\tau}}=v_{1-\tau} q_\tau
$$
注意$\sigma$是任意的，所以有一整族 SDE 与原 ODE 同边缘。用 Euler–Maruyama 离散，步长$\Delta t$，并换回$x$和$t$的记号：
$$
x_{t-\Delta t} = x_t - v_t(x_t)\,\Delta t + \frac{\sigma_t^2}{2}\nabla\log p_t(x_t)\,\Delta t + \sigma_t\sqrt{\Delta t}\,\epsilon \notag
$$
**第三步：用速度场表示得分函数**。给定$x_0$时$x_t \sim \mathcal N\big((1-t)x_0,\, t^2 I\big)$，条件得分为$\nabla\log p_t(x_t\mid x_0) = -\frac{x_t - (1-t)x_0}{t^2} = -\frac{x_1}{t}$。边缘得分是条件得分的后验均值（因为$\nabla p_t(x) = \int p(x\mid x_0)\,\nabla\log p(x\mid x_0)\,p(x_0)\,\mathrm dx_0$，两边除以$p_t(x)$即得）：
$$
\nabla\log p_t(x_t) = \mathbb E\Big[-\frac{x_1}{t}\,\Big|\,x_t\Big] = -\frac{\mathbb E[x_1\mid x_t]}{t} \notag
$$
另一方面，由$x_0 = \frac{x_t - t\,x_1}{1-t}$，边缘速度场为：
$$
v_t(x_t) = \mathbb E[x_1 - x_0\mid x_t] = \mathbb E[x_1\mid x_t] - \frac{x_t - t\,\mathbb E[x_1\mid x_t]}{1-t} = \frac{\mathbb E[x_1\mid x_t] - x_t}{1-t} \notag
$$
所以$\mathbb E[x_1\mid x_t] = x_t + (1-t)\,v_t(x_t) =: \hat x_1$，从而$\nabla\log p_t(x_t) = -\frac{x_t + (1-t)v_t(x_t)}{t}$。代入上面的离散化，并用网络$v_\theta$代替$v_t$，即得式$\eqref{sde}$。

需要注意的是，“同边缘”只在连续时间下严格成立，离散化总是会带来误差。

</details>

#### 2.1.2 每一步的策略、比值与KL

由式$\eqref{sde}$，每一步的策略是一个各向同性高斯：
$$
\begin{aligned}
\pi_\theta(x_{t-\Delta t}\mid x_t, c) &= \mathcal N\big(\mu_\theta(x_t, t),\; \sigma_t^2\,\Delta t\, I\big),\\
\mu_\theta(x_t,t) &= x_t - \Big[v_\theta + \frac{\sigma_t^2}{2t}\big(x_t + (1-t)v_\theta\big)\Big]\Delta t
\end{aligned} \label{s2-policy}
$$
新旧策略的方差相同，所以逐步比值只取决于均值之差：
$$
\log r_t(\theta) = -\frac{\|x_{t-\Delta t} - \mu_\theta\|^2 - \|x_{t-\Delta t} - \mu_{\theta_{\text{old}}}\|^2}{2\sigma_t^2\,\Delta t} \label{s2-ratio}
$$
与参考模型之间的 KL 散度也有闭式解：
$$
D_{\text{KL}}\big(\pi_\theta\,\|\,\pi_{\text{ref}}\big) = \frac{\Delta t}{2}\Big(\frac{\sigma_t(1-t)}{2t} + \frac{1}{\sigma_t}\Big)^2\big\|v_\theta(x_t,t) - v_{\text{ref}}(x_t,t)\big\|^2 \label{s2-kl}
$$
Flow-GRPO 的目标就是把这些逐步量代入 GRPO：对一组$G$张图、每张图的$T$个去噪步，计算截断后的$r_t^i(\theta)\,A_i$并求平均，再减去$\beta D_{\text{KL}}$。

对于“用这个 SDE 采样”这件事，似然比是**精确**的，没有任何近似。代价是训练时必须使用这个随机采样器。式$\eqref{s2-kl}$还说明，KL 惩罚本质上就是一个按时间加权的速度场 MSE，实现起来很简单。

<details>
<summary>展开证明：KL的闭式解</summary>

两个协方差相同的高斯$\mathcal N(\mu_1, s^2 I)$与$\mathcal N(\mu_2, s^2 I)$之间的 KL 散度为$\frac{\|\mu_1 - \mu_2\|^2}{2s^2}$。这里$s^2 = \sigma_t^2\Delta t$，而由式$\eqref{s2-policy}$：
$$
\mu_\theta - \mu_{\text{ref}} = -\Big(1 + \frac{\sigma_t^2(1-t)}{2t}\Big)\Delta t\,\big(v_\theta - v_{\text{ref}}\big) \notag
$$
所以
$$
D_{\text{KL}} = \frac{\big(1 + \frac{\sigma_t^2(1-t)}{2t}\big)^2\Delta t^2}{2\sigma_t^2\Delta t}\,\|v_\theta - v_{\text{ref}}\|^2 = \frac{\Delta t}{2}\Big(\frac{1}{\sigma_t} + \frac{\sigma_t(1-t)}{2t}\Big)^2\|v_\theta - v_{\text{ref}}\|^2 \notag
$$
即式$\eqref{s2-kl}$。

</details>

### 2.2 DanceGRPO：统一框架、规模化与工程细节

DanceGRPO 与 Flow-GRPO 几乎同时出现，核心思路相同：把采样过程写成 SDE，再套 GRPO。它的贡献主要不在新的数学，而在于**统一**和**规模化**。

**统一 diffusion 与 rectified flow**。DanceGRPO 指出，两种范式的采样步可以写成同一个形式：
$$
\tilde z_s = \tilde z_t + \text{网络输出}\cdot(\eta_s - \eta_t) \label{s2-dance-unify}
$$
对Rectified Flow，$\tilde z = z$，$\eta_t = t$；对$\epsilon$-预测的扩散模型，$\tilde z_t = \frac{z_t}{\alpha_t}$，$\eta_t = \frac{\sigma_t}{\alpha_t}$。它使用的SDE是$\mathrm dz_t = \big(u_t - \tfrac12\varepsilon_t^2\nabla\log p_t(z_t)\big)\mathrm dt + \varepsilon_t\,\mathrm dw$，得分函数由预测的干净样本给出。对Rectified Flow，这和式$\eqref{sde}$是同一个东西，只是噪声强度的参数化不同（DanceGRPO 默认$\varepsilon_t = 0.3$）。TempFlow-GRPO 的附录也指出了这一等价性。

在这个统一框架下，DanceGRPO在Stable Diffusion、FLUX、HunyuanVideo、SkyReels-I2V四个模型上，覆盖了文生图、文生视频、图生视频三类任务，训练用的 prompt 都在一万条以上。之前的 DDPO、DPOK 一旦超出小数据集（例如不到 100 条 prompt）就不稳定，这是 DanceGRPO 想解决的问题。

**最值得关注的是一些工程上的细节**：

1.  **组内共享初始噪声**。这与Flow-GRPO相反。DanceGRPO发现，在视频生成中给同一prompt的样本分配不同的初始噪声，总会导致reward hacking和训练不稳定，所以默认让同组样本共享初始噪声。

2. **只在部分timestep上算梯度**。随机抽取60%的步参与优化。消融实验发现，**最初30%的步**（高噪声段）对学习贡献最大，但只训练这一段又不如全程训练，说明后期的精修也需要照顾到。

3. **多奖励时聚合优势，而不是聚合奖励**。不同奖励模型的尺度不同，DanceGRPO对每个奖励分别归一化后再相加：
   $$
   A_i = \sum_{k=1}^{K}\frac{r_i^k - \mu^k}{\sigma^k} \label{s2-multi-adv}
   $$
   只用HPS-v2.1训练会让图像变得“油腻”、不自然，加上CLIP score之后更自然。

4. **不加KL**。作者发现去掉KL正则对性能影响不大，因此默认不用；同时截断范围$\epsilon$设得非常小（$10^{-4}$）。

5. **CFG 的处理**。对FLUX、HunyuanVideo这类本身质量够高的模型，采样时直接关掉CFG；对SkyReels-I2V、Stable Diffusion 这类离不开 CFG 的模型，则必须同时优化条件和无条件两路输出，显存翻倍，并且每轮只做一次参数更新以保持稳定。

6. **Best-of-N选样**。从更大的候选池（16、64、256 个）中选出奖励最高的8个和最低的8个来训练，能明显加快收敛，但采样成本也更高。

**为什么要共享初始噪声？** 回到 1.4.1 节轨迹策略梯度的推导。轨迹似然里，初始噪声那一项$p(x_K)$与$\theta$无关，求梯度时就消失了。也就是说，**初始噪声造成的奖励差异，策略梯度是"解释不了"的**，它只会被错误地记到后面每一步的动作头上，变成梯度噪声。共享初始噪声之后，组内的奖励差异只来自 SDE 注入的随机性，信用分配干净得多。不过代价是组内的样本更相似，探索的范围变小了。

### 2.3 MixGRPO：只在一个窗口内探索

**问题**。Flow-GRPO 和 DanceGRPO 都在**每一步**使用 SDE。计算比值时，每个参与优化的步都要用$\pi_\theta$再做一次前向，开销与参与优化的步数成正比。DanceGRPO 的随机子集是一种折中，但 MixGRPO 发现，单纯减少子集大小会明显损害性能。

**做法**。MixGRPO 定义一个区间$S$（一个连续的时间窗口），窗口内用 SDE 采样并参与优化，窗口外用 ODE 采样、不参与优化：
$$
x_{t-\Delta t} = \begin{cases} x_t - \Big[v_\theta + \dfrac{\sigma_t^2}{2t}\big(x_t + (1-t)v_\theta\big)\Big]\Delta t + \sigma_t\sqrt{\Delta t}\,\epsilon, & t\in S \\[2mm] x_t - v_\theta\,\Delta t, & t\notin S \end{cases} \label{s2-mix}
$$
GRPO 的目标也只在窗口内求平均：$\frac{1}{|S|}\sum_{t\in S}\min\big(r_t^i A_i,\ \operatorname{clip}(r_t^i)A_i\big)$。

**为什么分布不变？** 有了 2.1.1 节的结论，这一点就很容易得到了：式$\eqref{sde}$对**任意** $\sigma_t \ge 0$都保持边缘分布，所以 MixGRPO 的混合采样器就等于取了一个分段的噪声强度：窗口内$\sigma_t = a\sqrt{t/(1-t)}$，窗口外$\sigma_t = 0$。窗口外的步是狄拉克转移，没有密度，自然也不进入比值和 KL 的计算。

MixGRPO 也沿用了组内共享初始噪声。于是一组样本在窗口之前的轨迹完全相同，**所有差异都来自窗口内注入的噪声**。奖励差异因此只需要归因到窗口里的几步，而不是摊到全部几十步上。这和后面TempFlow-GRPO的"轨迹分叉"是同一个思想：**把随机性集中起来，信用分配就变干净了**。

**滑动窗口**。窗口$W(l) = \{t_l, \dots, t_{l+w-1}\}$随训练推进而移动，由三个超参数控制：窗口大小$w$、每隔多少次迭代移动一次$\tau$、每次移动几步$s$。默认$w=4$、$\tau=25$、$s=1$。窗口从低信噪比（高噪声）端出发，逐渐滑向高信噪比端，相当于一个先定全局结构、再修局部细节的课程学习，作者把它类比为 RL 中的时间折扣。消融实验中，渐进式移动优于随机位置；而把窗口固定在最早几步也相当有竞争力，再次说明早期去噪步对优化的贡献不成比例得大。

**MixGRPO-Flash：窗口外可以随便加速**。窗口外的步不需要算概率，所以可以换成高阶 ODE 求解器（二阶 DPM-Solver++）来减少采样步数。但有一个细节：**只能加速窗口之后的部分**。如果连窗口之前的 ODE 也一起加速，图像会丢失高频细节、颜色过饱和，而且随训练越来越严重。原因是窗口之前的那段 ODE 决定了进入窗口时的状态分布，这部分的误差会直接污染RL优化的对象。Flash版本把窗口固定在最开始（$l\equiv 0$），这样窗口之后几乎全部可以加速。

除此以外还有两个实现细节：

1. MixGRPO 的最新版本在窗口内用Coefficients-Preserving Sampling（CPS）替代式$\eqref{sde}$的 Euler–Maruyama离散：标准SDE离散在每一步注入的独立噪声偏多，会产生颗粒感的伪影，奖励模型可能因此偏爱低层纹理，CPS消除了这种伪影，各项指标都略有提升。
2. 为了缓解后期的reward hacking，作者在推理时采用“混合推理”：前80%的去噪步（高噪声段）用RL后的模型，剩下的步换回原模型。

### 2.4 TempFlow-GRPO：给每一步单独算

TempFlow-GRPO先做了一个很有说服力的实验：沿ODE轨迹采样，**只在某一步**换成SDE，其余步都是确定性的。这样同组样本的奖励差异就只能归因于这一步。在SD3.5-M上统计PickScore的组内标准差，结果在最早几步（第0\~2步）最大，到最后几步（第6\~8步）几乎为零。

也就是说，不同步的“探索价值”差别极大，而Flow-GRPO对所有步一视同仁。作者把这称为**时间均匀性**（temporal uniformity）假设，认为它是flow-based GRPO的主要瓶颈。TempFlow-GRPO针对它提出了三个改动：

1. 轨迹分叉（trajectory branching）。上面那个实验本身就变成了训练方法：先用 ODE 走到第$k$步，在这一步做一次 SDE 采样，然后用 ODE 走完剩下的步。这个样本的奖励只归给第$k$步：
   $$
   R_k^i = R\Big(\operatorname{ODE}_{k-1}\big(\operatorname{SDE}(x_k^i, \epsilon^i)\big),\; c\Big) \label{s2-branch}
   $$
   因为所有随机性都集中在分叉点，奖励的方差、以及策略在这里的改进，都可以完全归因到第$k$步的动作上。这相当于**不训练任何过程奖励模型，就拿到了逐步的过程奖励**：用的仍然是终点奖励模型，只是把它的分数精确地记到了某一步上。

2. 按噪声水平加权。作者发现，单步分叉得到的奖励标准差与该步的噪声水平$\sigma_t\sqrt{\Delta t}$高度相关。于是把每一步的策略损失乘以归一化后的噪声水平（权重的均值为 1）：
   $$
   \begin{aligned}
   \mathcal J_{\text{policy}}(\theta) = \frac1G\sum_{i=1}^{G}\frac1T\sum_{t}\;&\operatorname{Norm}\big(\sigma_t\sqrt{\Delta t}\big)\\
   &\cdot\min\Big(r_t^i(\theta)A_t^i,\;\operatorname{clip}\big(r_t^i(\theta), 1-\varepsilon, 1+\varepsilon\big)A_t^i\Big)
   \end{aligned} \label{s2-temp-weight}
   $$
   我们把策略梯度展开会发现，**原版 Flow-GRPO 的梯度其实严重偏向低噪声的后期步**：
   $$
   \nabla_\theta\mathcal J = \sum_t \mathbb E\Big[\underbrace{\Big(\frac1a + \frac a2\Big)\sqrt{\frac{\Delta t\,(1-t)}{t}}}_{\text{尺度项}}\cdot\,\epsilon\, A_t\cdot\nabla_\theta v_\theta(x_t,t)\Big] \label{s2-scale}
   $$
   当$t\to 0$（数据端，后期步）时，$\sqrt{\frac{1-t}{t}}\to\infty$。也就是说，那些对图像内容影响最小的精修步，反而贡献了最大的梯度。乘上$\sigma_t\sqrt{\Delta t}\propto\sqrt{\frac{t}{1-t}}\,\sqrt{\Delta t}$之后，尺度项变成只与步长$\Delta t$成正比，各步的贡献就平衡了。

   从直觉上来讲，后期步的梯度之所以会这么大，是因为后期步注入的噪声$\sigma_t\sqrt{\Delta t}$很小，策略是一个**方差极小的高斯**。对于这样的高斯，均值哪怕只移动一点点，样本的对数似然也会剧烈变化，所以$\nabla\log\pi$的量级$\propto \frac{1}{\sigma_t\sqrt{\Delta t}}$非常大。按噪声水平加权，恰好把这个$1/\sigma_t$抵消掉。

   <details>

   <summary>展开证明：逐步梯度的尺度项</summary>

   由式$\eqref{s2-policy}$，$x_{t-\Delta t} = \mu_\theta + \sigma_t\sqrt{\Delta t}\,\epsilon$，所以
   $$
   \nabla_\theta\log\pi_\theta(x_{t-\Delta t}\mid x_t) = \frac{(x_{t-\Delta t} - \mu_\theta)^\top}{\sigma_t^2\Delta t}\nabla_\theta\mu_\theta = \frac{\epsilon^\top}{\sigma_t\sqrt{\Delta t}}\nabla_\theta\mu_\theta \notag
   $$
   而$\mu_\theta$对$\theta$的依赖只通过$v_\theta$：
   $$
   \nabla_\theta\mu_\theta = -\Big(1 + \frac{\sigma_t^2(1-t)}{2t}\Big)\Delta t\;\nabla_\theta v_\theta \notag
   $$
   （负号只改变方向记号，不影响尺度分析，下面省略。）两者相乘：
   $$
   \frac{\Delta t}{\sigma_t\sqrt{\Delta t}}\Big(1 + \frac{\sigma_t^2(1-t)}{2t}\Big) = \frac{\sqrt{\Delta t}}{\sigma_t} + \frac{\sigma_t\sqrt{\Delta t}\,(1-t)}{2t} \notag
   $$

   代入$\sigma_t = a\sqrt{\frac{t}{1-t}}$：
   $$
   \frac{\sqrt{\Delta t}}{\sigma_t} = \frac1a\sqrt{\frac{\Delta t(1-t)}{t}},\qquad \frac{\sigma_t\sqrt{\Delta t}(1-t)}{2t} = \frac a2\sqrt{\frac{\Delta t(1-t)}{t}} \notag
   $$
   相加即得式$\eqref{s2-scale}$中的尺度项$\big(\frac1a + \frac a2\big)\sqrt{\frac{1-t}{t}\Delta t}$。乘以权重$\sigma_t\sqrt{\Delta t} = a\sqrt{\frac{t}{1-t}}\sqrt{\Delta t}$后，尺度项变为$\big(1 + \frac{a^2}{2}\big)\Delta t$，只与步长有关。

   **还剩下$\epsilon A_t$这一项**。TempFlow-GRPO进一步说明，在分叉设置下它在各步之间的量级也是一样的。设第$t$步注入的扰动$\delta = \sigma_t\sqrt{\Delta t}\,\epsilon$很小，对奖励做一阶展开$R(\delta)\approx R(0) + \delta^\top g_t$。于是组内均值约为$R(0)$，标准差约为$\sigma_t\sqrt{\Delta t}\,\|g_t\|$，归一化优势为
   $$
   A_t \approx \frac{\sigma_t\sqrt{\Delta t}\,\epsilon^\top g_t}{\sigma_t\sqrt{\Delta t}\,\|g_t\|} = \frac{\epsilon^\top g_t}{\|g_t\|},\qquad \mathbb E_\epsilon\big[\epsilon A_t\big] = \frac{\mathbb E[\epsilon\epsilon^\top]\,g_t}{\|g_t\|} = \frac{g_t}{\|g_t\|} \notag
   $$
   它的范数恒为 1，与$t$无关。所以加权之后，各步对总梯度的贡献只由$\Delta t$决定；若时间网格均匀（flow shift为1），各步贡献完全相等。

   </details>

3. 按种子分组（seed group）。分叉要求每一步有多次探索。TempFlow-GRPO让同一个prompt使用4个初始噪声，每个噪声分出6个分支，总组大小仍是24，与Flow-GRPO保持一致。优势在**共享同一初始噪声的6个分支内部**归一化。这正好是Flow-GRPO与DanceGRPO之争的折中：组里有多个种子，保留了探索的多样性；但优势只在同种子内比较，排除了初始噪声带来的干扰。

**和 MixGRPO 的关系**。两者都是“把随机性集中到少数几步”。MixGRPO 在**训练时间**维度上推进：每个阶段在一个宽度为$w$的窗口里探索，窗口随训练逐渐后移。TempFlow-GRPO在**同一批样本**里展开：每个分支只在一个点上探索，但不同分支覆盖不同的步，再用噪声水平统一各步的梯度尺度。可以把 TempFlow-GRPO的分叉看成“宽度为 1、同时放在所有位置上”的窗口。

### 2.5 小结：路线A的设计空间与天花板

回到本节开头的四个设计选择，四篇工作的差异可以总结成一张表：

|                  | Flow-GRPO         | DanceGRPO                        | MixGRPO                  | TempFlow-GRPO                   |
| ---------------- | ----------------- | -------------------------------- | ------------------------ | ------------------------------- |
| 在哪些步注入噪声 | 所有步            | 所有步                           | 滑动窗口内               | 每个分支只在一个分叉点          |
| 在哪些步算梯度   | 所有步            | 随机 60% 的步                    | 窗口内的步               | 所有分叉点                      |
| 每步的梯度权重   | 均匀              | 均匀                             | 均匀                     | 正比于噪声水平                  |
| 组内初始噪声     | 各不相同          | 共享                             | 共享                     | 多种子 × 多分支，同种子内归一化 |
| KL 正则          | 有                | 无                               | 有                       | 有                              |
| 主要贡献         | 让路线 A 能跑起来 | 统一范式，扩展到视频与大规模训练 | 效率：少算步、高阶求解器 | 信用分配与梯度平衡              |

这条演进线的主题很清楚：**从"每一步都随机、每一步都优化"，走向"把随机性和优化集中到真正重要的步上"**。MixGRPO和TempFlow-GRPO从不同方向证明了这件事，而且两者都发现，早期的高噪声步才是最值得优化的地方。

不过，路线A有几个问题是这些改进解决不了的，我认为它们来自“去噪链 = MDP”这个表述本身：

1. **绑定采样器**。训练时必须用特定的随机采样器，而SDE的离散化会引入额外的噪声伪影。MixGRPO不得不换用CPS，正说明了这一点。
2. **似然比的尺度问题**。每一步都是方差很小的高斯，逐步的对数似然对参数非常敏感。TempFlow-GRPO揭示的梯度失衡只是其中一个表现。
3. **与预训练目标脱节**。预训练优化的是FM损失，而路线A的RL阶段优化的是逐步的高斯似然，两者在形式上完全不同。

第三点看起来只是形式上的差别，但AWM证明了它会带来实实在在的代价：路线A的目标**等价于在带噪声的目标上做FM**，因此梯度方差更大、收敛更慢。这就是下一节路线B的出发点。




---

## 参考文献

**本文讨论的工作**

1. Jie Liu, Gongye Liu, Jiajun Liang, Yangguang Li, Jiaheng Liu, Xintao Wang, Pengfei Wan, Di Zhang, Wanli Ouyang. *Flow-GRPO: Training Flow Matching Models via Online RL.* NeurIPS 2025. [arXiv:2505.05470](https://arxiv.org/abs/2505.05470)
2. Zeyue Xue, Jie Wu, Yu Gao, Fangyuan Kong, Lingting Zhu, Mengzhao Chen, Zhiheng Liu, Wei Liu, Qiushan Guo, Weilin Huang, Ping Luo. *DanceGRPO: Unleashing GRPO on Visual Generation.* arXiv 2025. [arXiv:2505.07818](https://arxiv.org/abs/2505.07818)
3. Junzhe Li, Yutao Cui, Tao Huang, Weijie Kong, Chuxuan Zeng, Yiming Cheng, Yinping Ma, Chun Fan, Miles Yang, Zhao Zhong, Liefeng Bo. *MixGRPO: Unlocking Flow-based GRPO Efficiency with Mixed ODE-SDE.* arXiv 2025. [arXiv:2507.21802](https://arxiv.org/abs/2507.21802)
4. Xiaoxuan He, Siming Fu, Yuke Zhao, Wanli Li, Jian Yang, Dacheng Yin, Fengyun Rao, Bo Zhang. *TempFlow-GRPO: When Timing Matters for GRPO in Flow Models.* arXiv 2025. [arXiv:2508.04324](https://arxiv.org/abs/2508.04324)
5. David McAllister, Songwei Ge, Brent Yi, Chung Min Kim, Ethan Weber, Hongsuk Choi, Haiwen Feng, Angjoo Kanazawa. *Flow Matching Policy Gradients.* ICLR 2026. [arXiv:2507.21053](https://arxiv.org/abs/2507.21053)
6. Shuchen Xue, Chongjian Ge, Shilong Zhang, Yichen Li, Zhi-Ming Ma. *Advantage Weighted Matching: Aligning RL with Pretraining in Diffusion Models.* ICML 2026. [arXiv:2509.25050](https://arxiv.org/abs/2509.25050)
7. Kaiwen Zheng, Huayu Chen, Haotian Ye, Haoxiang Wang, Qinsheng Zhang, Kai Jiang, Hang Su, Stefano Ermon, Jun Zhu, Ming-Yu Liu. *DiffusionNFT: Online Diffusion Reinforcement with Forward Process.* ICLR 2026. [arXiv:2509.16117](https://arxiv.org/abs/2509.16117)
8. Zhenglin Wan, Jiayu Chen, Zhengfeiyang Zhang, Pengfei Zhou, Wangbo Zhao, Fangyuan Kong, Pengfei Wan, Kun Gai, Yang You. *DiffusionART: Efficient, Stable and Scalable Reinforcement of Diffusion Models.* arXiv 2026. [arXiv:2610.12572](https://arxiv.org/abs/2610.12572)

**背景与相关工作**

9. Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, Matt Le. *Flow Matching for Generative Modeling.* ICLR 2023. [arXiv:2210.02747](https://arxiv.org/abs/2210.02747)
10. Xingchao Liu, Chengyue Gong, Qiang Liu. *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow.* ICLR 2023. [arXiv:2209.03003](https://arxiv.org/abs/2209.03003)
11. Ricky T. Q. Chen, Yulia Rubanova, Jesse Bettencourt, David Duvenaud. *Neural Ordinary Differential Equations.* NeurIPS 2018. [arXiv:1806.07366](https://arxiv.org/abs/1806.07366)
12. Yang Song, Jascha Sohl-Dickstein, Diederik P. Kingma, Abhishek Kumar, Stefano Ermon, Ben Poole. *Score-Based Generative Modeling through Stochastic Differential Equations.* ICLR 2021. [arXiv:2011.13456](https://arxiv.org/abs/2011.13456)
13. Diederik P. Kingma, Ruiqi Gao. *Understanding Diffusion Objectives as the ELBO with Simple Data Augmentation.* NeurIPS 2023. [arXiv:2303.00848](https://arxiv.org/abs/2303.00848)
14. John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, Oleg Klimov. *Proximal Policy Optimization Algorithms.* arXiv 2017. [arXiv:1707.06347](https://arxiv.org/abs/1707.06347)
15. Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, Y. K. Li, Y. Wu, Daya Guo. *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models.* arXiv 2024. [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)
16. Kevin Black, Michael Janner, Yilun Du, Ilya Kostrikov, Sergey Levine. *Training Diffusion Models with Reinforcement Learning.* ICLR 2024. [arXiv:2305.13301](https://arxiv.org/abs/2305.13301)
17. Ying Fan, Olivia Watkins, Yuqing Du, Hao Liu, Moonkyung Ryu, Craig Boutilier, Pieter Abbeel, Mohammad Ghavamzadeh, Kangwook Lee, Kimin Lee. *DPOK: Reinforcement Learning for Fine-tuning Text-to-Image Diffusion Models.* NeurIPS 2023. [arXiv:2305.16381](https://arxiv.org/abs/2305.16381)
18. Feng Wang, Zihao Yu. *Coefficients-Preserving Sampling for Reinforcement Learning with Flow Matching.* arXiv 2025. [arXiv:2509.05952](https://arxiv.org/abs/2509.05952)
19. Cheng Lu, Yuhang Zhou, Fan Bao, Jianfei Chen, Chongxuan Li, Jun Zhu. *DPM-Solver++: Fast Solver for Guided Sampling of Diffusion Probabilistic Models.* arXiv 2022. [arXiv:2211.01095](https://arxiv.org/abs/2211.01095)
