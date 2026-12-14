## 人工智能任务

### 预测型任务

- 根据数据预测所需输出（有监督学习）
- 生成数据实例（无监督学习）

### 决策型任务

在动态环境中采取行动（强化学习）
- 转变到新的状态
- 获得即时奖励
- 随着时间的推移最大化累计奖励
- Learning from interaction in a trial-and-error manner

## Reinforcement learning

解决序贯决策问题（Sequential Decision Making）

### What is reinforcement learning?

- Mathematical formalism for learning-based decision making
- Approach for learning decision making and control from experience

通过从交互中学习来实现目标的计算方法

- 感知：在某种程度上感知环境的状态
- 行动：可以采取行动来影响状态或者达到目标
- 目标：随着时间推移最大化累积奖励

### 交互过程

在每一步 t，智能体：
- 获得观察 $O_t$
- 获得奖励 $R_t$
- 执行行动 $A_t$

环境：
- 获得行动 $A_t$
- 给出观察 $O_{t+1}$
- 给出奖励 $R_{t+1}$

t 在环境这一步增加

### 系统要素

1. **历史**（History）是观察、行动和奖励的序列
$$
H_t = O_1, R_1, A_1, O_2, R_2, A_2, \dots, O_{t-1}, R_{t-1}, A_{t-1}, O_t, R_t
$$
即，一直到时间 t 为止的所有可观测变量

根据这个历史可以决定接下来会发生什么
- 智能体选择行动
- 环境选择观察和奖励

2. **状态**（state）是描述环境的所有信息，可用于确定接下来会发生的事情（行动、观察、奖励）
状态是关于历史的函数
$$
S_t = f(H_t)
$$

3. **策略**（Policy）是学习智能体在特定时间的行为方式
$$
\pi: \mathcal{S} \to \Delta(\mathcal{A})
$$

- 确定性策略（Deterministic Policy）
$$
a = \pi(s)
$$
- 随机策略（Stochastic Policy）
$$
\pi(a|s) = P(A_t = a | S_t = s)
$$

4. **奖励**（Reward）：$R(s, a, s')$
- 一个定义强化学习目标的标量
- 能立即感知到什么是“好”的

5. **价值函数**（Value Function）：状态价值是一个标量，用于定义对于长期来说什么是“好”的。价值函数是对于未来累积奖励的预测，用于评估在给定的策略下，状态的好坏。
$$
\begin{align*}
Q_\pi(s, a) &= \mathbb{E}_\pi\left[ R_{t+1} + \gamma R_{t+2} + \gamma^2 R_{t+3} + \cdots \mid S_t = s, A_t = a \right] \\
&= \mathbb{E}_\pi\left[ R_{t+1} + \gamma Q_\pi(s', a') \mid S_t = s, A_t = a \right]
\end{align*}
$$

6. **环境的模型**（Model）用于模拟环境的行为
- 预测下一个状态
$$
\mathcal{P}_{ss'}^{a} = \mathbb{P}\left[S_{t+1} = s' \mid S_t = s, A_t = a\right]
$$
- 预测下一个（immediate 立即）奖励
$$
\mathcal{R}_{s}^{a} = \mathbb{E}\left[R_{t+1} \mid S_t = s, A_t = a\right]
$$

### 方法分类

#### 基于价值：知道什么是好的什么是坏的

- 没有策略（隐含）
- 价值函数

$$
\nabla_{\theta_i} L_i(\theta_i) = \mathbb{E}_{s,a \sim \rho(\cdot); s' \sim \varepsilon} \left[ \left( r + \gamma \max_{a'} Q(s', a'; \theta_{i-1}) - Q(s, a; \theta_i) \right) \nabla_{\theta_i} Q(s, a; \theta_i) \right]
$$

### 序列决策任务中的一个基本问题

基于目前策略获取已知最优收益还是尝试不同的决策
- Exploitation：执行能够获得已知最优收益的决策
- Exploration：尝试更多可能的决策，不一定会是最优收益，可能发现更好的策略
$$
\mathcal{E}_t = \left\{ \pi_t^i \mid i = 1, \dots, n \right\} \xrightarrow{\text{探索}} \mathcal{E}_{t+1} = \left\{ \pi_t^i \mid i = 1, \dots, n \right\} \cup \left\{ \pi_e^j \mid j = 1, \dots, m \right\} \\
\exists\ V^{\star}\left( \cdot \mid \pi_t^i \sim \mathcal{E}_t \right) \leq V^{\star}\left( \cdot \mid \pi_{t+1}^i \sim \mathcal{E}_{t+1} \right) \qquad \pi_{t+1}^i \sim \left\{ \pi_e^i \mid i = 1, \dots, m \right\}
$$

#### 策略探索的一些原则

- 朴素方法（Naïve Exploration）：添加策略噪声 $\epsilon$-greedy
- 积极初始化（Optimistic Initialization）
- 基于不确定性的度量（Uncertainty Measurement）：尝试具有不确定收益的策略，可能带来更高的收益
- 概率匹配（Probability Matching）：基于概率选择最佳策略
- 状态搜索（State Searching）：探索后续状态可能带来更高收益的策略

### 多臂老虎机（multi-armed bandit）

#### 形式化描述

动作集合：$a^i \in \mathcal{A},\ i = 1, \dots, K$
收益（反馈）函数分布：$\mathcal{R}(r \mid a^i) = \mathbb{P}(r \mid a^i)$
最大化累积时间的收益：$\max \sum_{t=1}^T r_t,\ r_t \sim \mathcal{R}(\cdot \mid a_t)$

多臂老虎机问题是无状态（state-less）的强化学习问题

不确定的反馈函数，如何估计？

#### 收益估计

期望收益和采样次数的关系：
$$
Q_n(a^i) = \frac{r_1 + r_2 + \cdots + r_{n-1}}{n-1}
$$
缺点：每次更新的空间复杂度是$O(n)$

增量实现：
$$
Q_{n+1}(a^i) := \frac{1}{n} \sum_{i=1}^n r_i = \frac{1}{n} \left( r_n + \frac{n-1}{n-1} \sum_{i=1}^{n-1} r_i \right) = \frac{1}{n} r_n + \frac{n-1}{n} Q_n = Q_n(a^i) + \frac{1}{n} \underbrace{\left( r_n - Q_n \right)}_{\text{误差项：} \Delta_n^i}
$$
空间复杂度为$O(1)$

#### 算法

初始化：$Q(a^i) := c^i,\ N(a^i) = 0,\ i = 1, \dots, n$
主循环 $t = 1:T$
1. 利用策略 $\pi$ 选取某个动作 $a$
2. 获取收益：$r_t = Bandit(a)$
3. 更新计数器：$N(a):=N(a)+1$
4. 更新估值：$Q(a) := Q(a) + \frac{1}{N(a)} [r_t - Q(a)]$

#### Regret函数

决策的期望收益：$Q(a^i) = \mathbb{E}_{r \sim \mathbb{P}(r \mid a^i)}[r]$
最优收益：$Q^\star = \max_{a^i \in \mathcal{A}} Q(a^i)$
决策与最优决策的收益差：$R(a^i) = Q^\star - Q(a^i)$
Total Regret 函数：$\sigma_R = \mathbb{E}_{a \sim \pi}\left[ \sum_{t=1}^T R(a_t^i) \right]$
等价性：$\min \sigma_R = \max \mathbb{E}_{a \sim \pi}\left[ \sum_{t=1}^T Q(a_t^i) \right]$

如果一直探索新决策：$\sigma_R \propto T \cdot R$，total regret 将线性递增，无法收敛
如果一直不探索新决策：$\sigma_R \propto T \cdot R$，total regret 仍将线性递增

算法收敛：
$$
\sigma_R / T \to 0 \implies a^i \to a^*
$$

##### Lai & Robbins 下界

使用 $\Delta_a = Q^* - Q(a)$ 和反馈函数分布相似性 $D_{\text{KL}}\left( \mathcal{R}(r \mid a) \parallel \mathcal{R}^\star(r \mid a) \right)$ 描述

$$
\lim_{T \to \infty} \sigma_R \ge \log T \sum_{a | \Delta_a > 0} \frac{\Delta_a}{D_{\text{KL}}\left( \mathcal{R}(r \mid a) \parallel \mathcal{R}^\star(r \mid a) \right)} \sim \log T \sum_{a | \Delta_a > 0} \frac{1}{\Delta_a}
$$

#### 贪心策略

$$
\hat{Q}(a^i) = \frac{1}{N(a^i)} \sum_{t=1}^T r_t \cdot \mathbf{1}(a_t = a^i) \implies \text{exploitation} \\
a^\star = \arg\max_{a^i} \hat{Q}(a^i) \\
\sigma_R \propto T \cdot \left[ Q^\star - Q(a^i) \right]
$$

线性增长的 Total regret

#### $\epsilon$-greedy 策略

$$
a_t = 
\begin{cases} 
\arg\max_{a} \hat{Q}(a) & \text{采样概率: } 1-\epsilon \implies \text{exploitation} \\
U(0, |\mathcal{A}|) & \text{采样概率: } \epsilon \implies \text{exploration}
\end{cases}
$$

常量 $\epsilon$ 使得 total regret 满足

$$
\sigma_R \ge T \cdot \frac{\epsilon}{|\mathcal{A}|} \sum_{a \in \mathcal{A}} \Delta_a
$$

Total regret 仍然是线性递增的，只是增长率比贪心策略小

#### 衰减贪心策略

$\epsilon$-greedy 的变种，$\epsilon$ 随着时间衰减
理论上对数渐进收敛！
最优的衰减方式：regret $R(T) = O\left( \frac{L}{\Delta} \log T \right)$
$$
c \ge 0,\quad \Delta = \min_{a: \Delta_a > 0} \Delta_a,\quad \epsilon_t = \min\left\{1, \frac{c|\mathcal{A}|}{\Delta^2 t}\right\}
$$

缺点：很难找到合适的衰减规划

#### 乐观初始化

给 $Q(a^i)$ 一个较高的初始化值
增量式蒙特卡洛估计更新 $Q(a^i)$
有偏估计，但是随着采样增加，这个偏差带来的影响会越来越小
但是仍然可能陷入局部最优

#### UCB（Upper Confidence Bounds）：置信上界算法

为每个动作收益估值估计一个上置信界：$\hat{U}(a)$

$Q_t(a) \le \hat{Q}_t(a) + \hat{U}_t(a)$ 以高概率p成立 (Hoeffding 不等式：$\mathbb{P}\left[ \mathbb{E}[x] > \bar{x}_t + u \right] \le e^{-2 t u^2} \quad \text{for } x \in [0,1]$)

依据以下原则挑选进行决策：

$$
a = \arg\max_{a \in \mathcal{A}} \hat{Q}_t(a) + \hat{U}_t(a)
$$

$$
e^{-2N_t(a)U_t(a)^2} = p \quad \Rightarrow \quad \hat{U}_t(a) = \sqrt{-\frac{\log p}{2N_t(a)}}
$$

$N(a)$ 小，不确定性越大，$U(a)$ 就越大，算法越有可能探索；$N(a)$ 大，不确定性越小，$U(a)$ 就越小，算法会慢慢转向利用。

收敛性：

$$
\lim_{t \to \infty} \sigma_R \le 8 \log T \sum_{a: \Delta_a > 0} \Delta_a
$$

#### Thompson Sampling

Assume each arm has prior Gaussian(0,1)

Then posterior distribution for $\alpha_a$ is
$$
\mathrm{Gaussian}\left( \hat{Q}_a(t), \frac{1}{1 + T_a(t)} \right)
$$

Sample
$$
\tilde{Q}_a(t) \sim \mathrm{Gaussian}\left( \hat{Q}_a(t), \frac{1}{1 + T_a(t)} \right)
$$

and select
$$
a_t = \arg\max_{a} \tilde{Q}_a(t)
$$

### Markov Decision Processes

#### 基于模型的动态规划

##### Example: Grid World

![grid_world](imgs/grid_world.png)

- A maze-like problem
  - The agent lives in a grid
  - Walls block the agent’s path
- Noisy movement: actions do not always go as planned
  - 80% of the time, the action North takes the agent North (if there is no wall there)
  - 10% of the time, North takes the agent West; 10% East
  - If there is a wall in the direction the agent would have been taken, the agent stays put
- The agent receives rewards
  - Small“living” reward each step (can be negative)
  - Big rewards come at the end (good or bad)
- Goal: maximize sum of rewards

##### MDP

An MDP is defined by:
- A set of states $s \in S$
- A set of actions $a \in A$
- A transition function $T(s, a, s’)$
  - Probability that $a$ from $s$ leads to $s’$, i.e ., $P(s’|s, a)$
  - Also called the model or the dynamics
- A reward function $R(s, a, s’)$
  - Sometimes just $R(s)$ or $R(s’)$
- A start state
- Maybe a terminal state

**What is Markov about MDPs?**

“Markov” generally means that given the present state, the future and the past are independent. For Markov decision processes, “Markov” means action outcomes depend only on the current state:

$$
P(S_{t+1} = s' \mid S_t = s_t, A_t = a_t, S_{t-1} = s_{t-1}, A_{t-1}, \dots, S_0 = s_0) = P(S_{t+1} = s' \mid S_t = s_t, A_t = a_t)
$$

This is just like search, where the successor function could only depend on the current state (not the history).

##### Policies

For MDPs, we want an optimal policy $\pi^*: S \to A$

- A policy $\pi$ gives an action for each state
- An optimal policy is one that maximizes expected utility if followed
- An explicit policy defines a reflex agent

##### MDP Search Trees

Each MDP state projects an expectimax-like search tree

![MDP_search_tree](imgs/MDP_search_tree.png)

- The value (utility) of a state $s$: $V^*(s)$ = expected utility starting in $s$ and acting optimally
- The value (utility) of a q-state $(s, a)$: $Q^*(s,a)$ = expected utility starting out having taken action $a$ from state $s$ and (thereafter) acting optimally
- The optimal policy: $\pi^*(s)$ = optimal action from state $s$

The Bellman Equations
$$
\begin{align*}
V^{*}(s) &= \max_{a} Q^{*}(s,a) \\
Q^{*}(s,a) &= \sum_{s'} T(s,a,s') \left[ R(s,a,s') + \gamma V^{*}(s') \right] \\
V^{*}(s) &= \max_{a} \sum_{s'} T(s,a,s') \left[ R(s,a,s') + \gamma V^{*}(s') \right]
\end{align*}
$$

**What if the game lasts forever? Do we get infinite rewards?**

- Finite horizon: (similar to depth-limited search)
  - Terminate episodes after a fixed T steps (e.g. life )
  - Gives nonstationary policies ($\pi$ depends on time left)
- Discounting: use $0 < \gamma < 1$
  $$
  U([r_0, \dots, r_\infty]) = \sum_{t=0}^{\infty} \gamma^t r_t \leq \frac{R_{\max}}{1 - \gamma}
  $$
  - Smaller $\gamma$ means smaller “horizon” – shorter term focus
- Absorbing state: guarantee that for every policy, a terminal state will eventually be reached (like “overheated” for racing)

Time-Limited Values: Define $V_k(s)$ to be the optimal value of $s$ if the game ends in k more time steps. Equivalently, it’s what a depth-k expectimax would give from $s$.

##### Value Iteration

1. Start with $V_0(s) = 0$: no time steps left means an expected reward sum of zero
2. Given vector of $V_k(s)$ values, do one ply of expectimax from each state:
$$
V_{k+1}(s) \leftarrow \max_{a} \sum_{s'} T(s,a,s') \left[ R(s,a,s') + \gamma V_k(s') \right]
$$
3. Repeat until convergence, which yields $V^*$

Complexity of each iteration: $O(S^2 A)$

###### Example: Racing

- A robot car wants to travel far, quickly
- Three states: Cool, Warm, Overheated
- Two actions: Slow, Fast
- Going faster gets double reward

![racing](imgs/racing.png)

###### Policy Extraction

Let’s imagine we have the optimal values $V^*(s)$ or q-values $Q^*(s,a)$

We need to do a mini-expectimax (one step)
$$
\pi^{*}(s) = \arg\max_{a} Q^*(s,a) = \arg\max_{a} \sum_{s'} T(s,a,s') \left[ R(s,a,s') + \gamma V^{*}(s') \right]
$$

**Problems with Value Iteration:**
1. It’s slow – $O(S^2 A)$ per iteration
2. The “max” at each state rarely changes
3. The policy often converges long before the values

##### Policy Iteration

the utility of a state $s$, under a fixed policy $\pi$: $V^\pi(s)$ = expected total discounted rewards starting in $s$ and following $\pi$

$$
V^{\pi}(s) = \sum_{s'} T\big(s, \pi(s), s'\big) \left[ R\big(s, \pi(s), s'\big) + \gamma V^{\pi}(s') \right]
$$

1. **Policy Evaluation:** calculate utilities for some fixed policy (not optimal utilities!) until convergence
$$
V_{k+1}^{\pi_i}(s) \leftarrow \sum_{s'} T\big(s, \pi_i(s), s'\big) \left[ R\big(s, \pi_i(s), s'\big) + \gamma V_k^{\pi_i}(s') \right]
$$
2. **Policy Improvement:** update policy using one-step look-ahead with resulting converged (but not optimal!) utilities as future values
$$
\pi_{i+1}(s) = \arg\max_{a} \sum_{s'} T(s,a,s') \left[ R(s,a,s') + \gamma V^{\pi_i}(s') \right]
$$
3. Repeat steps until policy converges

**Policy Improvement Theorem**

对于两个策略 $\pi$，$\pi'$，如果满足如下性质，$\pi'$ 是 $\pi$ 的策略提升：对于任何状态 $s$，有 $Q^{\pi'}(s, \pi'(s)) \ge V^\pi(s) = Q^\pi(s, \pi(s))$，因此有 $V^{\pi'}(s) \ge V^{\pi}(s)$

##### Value Iteration vs. Policy Iteration

Both value iteration and policy iteration compute the same thing (all optimal values)

In value iteration:
- Every iteration updates both the values and (implicitly) the policy
- We don’t track the policy, but taking the max over actions implicitly recomputes it

In policy iteration:
- We do several passes that update utilities with fixed policy (each pass is fast because we consider only one action, not all of them)
- After the policy is evaluated, a new policy is chosen (slow like a value iteration pass)
- The new policy will be better (or we’re done) 

Both are dynamic programs for solving MDPs

#### 模型未知

在实际问题中，状态转移和奖励函数一般不是明确给出的。比如，我们只看到了一些片段（episodes）：

![episodes](imgs/episodes.png)

从“经验”中学习一个MDP模型
- 学习状态转移概率 $P_{sa}(s')$
$$
P_{sa}(s') = \frac{\text{在s下采取动作a并转移到s'的次数}}{\text{在s下采取动作a的次数}}
$$
- 学习奖励函数 $R(s)$，也就是立即奖赏期望
$$
R(s) = \text{average}\left\{ R(s)^{(i)} \right\}
$$

##### 值函数估计

###### 蒙特卡洛价值估计

累计奖励（return）是总折扣奖励
$$
G_t = R_{t+1} + \gamma R_{t+2} + \dots + \gamma^{T-1} R_T
$$

值函数（value function）是期望累计奖励
$$
\begin{align*}
V^\pi(s) &= \mathbb{E}\left[ R(s_0) + \gamma R(s_1) + \gamma^2 R(s_2) + \dots \,\bigg|\, s_0 = s, \pi \right] \\
&= \mathbb{E}\left[ G_t \,\bigg|\, s_t = s, \pi \right] \\
&\approx \frac{1}{N} \sum_{i=1}^N G_t^{(i)}
\end{align*}
$$

使用策略 $\pi$ 从状态 $s$ 采样 $N$ 个片段，计算平均累计奖励

蒙特卡洛策略评估使用经验均值累计奖励而不是期望累计奖励

**增量蒙特卡洛更新**

每个片段结束后逐步更新 $V(s)$

对于每个状态 $S_t$ 和对应累计奖励 $G_t$

$$
\begin{align*}
N(S_t) &\leftarrow N(S_t) + 1 \\
V(S_t) &\leftarrow V(S_t) + \frac{1}{N(S_t)} \left( G_t - V(S_t) \right)
\end{align*}
$$

- 蒙特卡洛方法直接从经验片段进行学习。
- 蒙特卡洛是模型无关的：未知马尔可夫决策过程的状态转移/奖励。
- 只能将蒙特卡洛方法应用于有限长度的马尔可夫决策过程中，即，所有的片段都有终止状态。

###### 时序差分学习（Temporal Difference Learning）

$$
\begin{align*}
G_t &= R_{t+1} + \gamma R_{t+2} + \gamma^2 R_{t+3} + \cdots \approx R_{t+1} + \gamma V(S_{t+1}) \\
V(S_t) &\leftarrow V(S_t) + \alpha \left( R_{t+1} + \gamma V(S_{t+1}) - V(S_t) \right)
\end{align*}
$$

$\alpha$ is the learning rate to make recent samples more important and forget about the past.

###### MC vs TD

- 时序差分能够无需知道最后结果地进行学习；蒙特卡洛必须等待片段结束，直到累计奖励已知
- 时序差分能够从不完整的序列中学习；蒙特卡洛只能从完整序列中学习
- 时序差分可以在连续（无终止的）环境下工作；蒙特卡洛只能在片段化的（有终止的）环境下工作
- 时序差分低方差，有偏；蒙特卡洛高方差，无偏

##### 控制方法

###### SARSA（on-policy TD control）

对于当前策略执行的每个（状态-动作-奖励-状态-动作）元组，SARSA更新状态-动作值函数为
$$
Q(s,a) \leftarrow Q(s,a) + \alpha \left( r + \gamma Q(s',a') - Q(s,a) \right)
$$

使用当前策略进行动作采样。即，SARSA算法中的两个“A”都是由当前策略选择的。

SARSA是在线策略算法。为了得到更好的策略，必须提升⾏为策略。

###### Q-learning

**离线策略学习（off-policy）**

- 目标策略 $\pi(a|s)$ 进行值函数评估（$V^\pi(s)$ 或 $Q^\pi(s, a)$）
- 行为策略 $\mu(a|s)$ 收集数据：$\{s_1, a_1, r_2, s_2, a_2, \dots, s_T\} \sim \mu$

目标策略 $\pi$ 是关于 $Q(s, a)$ 的贪心策略
$$
\pi(s_{t+1}) = \arg\max_{a'} Q(s_{t+1}, a')
$$

行为策略 $\mu$ 是关于 $Q(s, a)$ 的 $\epsilon$-贪心策略

1. 根据行为策略选择动作 $a_t \sim \mu(\cdot \mid s_t)$
2. 根据目标策略选择后续动作 $a'_{t+1} \sim \pi(\cdot \mid s_t)$
  目标 
  $$
  \begin{align*}
  Q^\star(s_t, a_t) &= r_t + \gamma Q(s_{t+1}, a'_{t+1}) \\ &= r_t + \gamma Q\left(s_{t+1}, \arg\max_{a'_{t+1}} Q(s_{t+1}, a'_{t+1})\right) \\ &= r_t + \gamma \max_{a'_{t+1}} Q(s_{t+1}, a'_{t+1})
  \end{align*}
  $$
3. 更新 $Q(s_t, a_t)$ 的值以逼近目标状态-动作值
$$
Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \left( r_t + \gamma \max_{a'_{t+1}} Q(s_{t+1}, a'_{t+1}) - Q(s_t, a_t) \right)
$$

Q-learning 是离线策略算法。只要⾏为策略探索⾜够，就能学习到 $Q^*$。

### 规划与学习

1. 模型 (Model)

给定一个状态和动作，模型能够预测下一个状态和奖励的分布: 即 $p(s',r|s,a)$

- 分布模型(distribution model) ：描述了轨迹的所有可能性及其概率
- 样本模型(sample model)：根据概率进行采样，只产生一条可能的轨迹

得到模拟的经验数据（simulated experiences）${(s,a,r,s')}$

2. 规划（Planning）

输入一个模型，输出一个策略的搜索过程

- 状态空间的规划（state-space planning）：在状态空间搜索最佳策略
- 规划空间的规划（plan-space planning）：在规划空间搜索最佳策略，包括遗传算法和偏序规划。这时，一个规划就是一个动作集合以及动作顺序的约束。这时的状态就是一个规划，目标状态就是能完成任务的规划。

通过模型采样得到模拟数据，利用模拟数据更新值函数从而改进策略

3. Dyna (集成规划、决策和学习)

经验的不同用途：
- 更新模型：
  - 模型学习, 或间接强化学习
  - 对经验数据的需求少
- 更新值函数和策略：
  - 直接强化学习（无模型强化学习）
  - 简单且不受模型偏差的影响

![dyna](imgs/dyna.png)

对于所有的 $s \in S$ 和 $a \in \mathcal{A}(S)$，初始化值函数 $Q(s,a)$ 和模型 $Model(s,a)$

重复以下步骤:
1.  令 $S \leftarrow$ 当前（非终止）状态
2.  令 $A \leftarrow \epsilon\text{-greedy}(S, Q)$
3.  做动作 $A$；得到奖励 $R$ 和状态 $S'$
4.  令 $Q(S,A) \leftarrow Q(S,A) + \alpha \left[ R + \gamma \max_{a} Q(S',a) - Q(S,A) \right]$
5.  令 $Model(S,A) \leftarrow R, S'$（假设是确定性环境）
6.  重复以下步骤$n$次:
    a.  令 $S \leftarrow$ 随机采样之前见过的状态
    b.  令 $A \leftarrow$ 随机采样之前在状态$S$做过的动作
    c.  令 $R, S' \leftarrow Model(S,A)$
    d.  $Q(S,A) \leftarrow Q(S,A) + \alpha \left[ R + \gamma \max_{a} Q(S',a) - Q(S,A) \right]$

#### 大规模马尔可夫决策过程

之前所有模型的做法都是基于创建一个查询表，在表中维护状态值函数 $V(s)$ 或状态-动作值函数 $Q(s,a)$

##### 对状态/动作进行离散化

对于连续状态马尔可夫决策过程，我们可以对状态空间进行离散化。例如，如果用2维连续值 $(s_1, s_2)$ 表示状态，可以使用网格对状态空间进行切分，从而转化为离散的状态值 $\bar{S}$。

![离散化](imgs/离散化.png)

对于一个大型的离散状态马尔可夫决策过程，我们可以对状态值进一步分桶以进行采样聚合，使用先验知识将相似的离散状态归类到一起。

##### 参数化价值函数

构建参数化（可学习的）函数来近似值函数

$$
\begin{aligned}
V_\theta(s) &\approx V^\pi(s) \\
Q_\theta(s,a) &\approx Q^\pi(s,a)
\end{aligned}
$$

$\theta$ 是近似函数的参数，可以通过强化学习进行更新

参数化的方法将现有可见的状态泛化到没有见过的状态上

###### 基于随机梯度下降（SGD）的值函数近似

目标：找到参数向量 $\theta$ 最小化值函数近似值与真实值之间的均方误差

$$
J(\theta) = \mathbb{E}_\pi \left[ \frac{1}{2} \left( V^\pi(s) - V_\theta(s) \right)^2 \right]
$$

误差减小的梯度方向

$$
-\frac{\partial J(\theta)}{\partial \theta} = \mathbb{E}_\pi \left[ \left( V^\pi(s) - V_\theta(s) \right) \frac{\partial V_\theta(s)}{\partial \theta} \right]
$$

单次采样进行随机梯度下降

$$
\begin{aligned}
\theta &\leftarrow \theta - \alpha \frac{\partial J(\theta)}{\partial \theta} \\
&= \theta + \alpha \left( V^\pi(s) - V_\theta(s) \right) \frac{\partial V_\theta(s)}{\partial \theta}
\end{aligned}
$$

###### 价值函数近似算法

用一个特征向量表示状态

$$
x(s) = \begin{bmatrix} x_1(s) \\ \vdots \\ x_k(s) \end{bmatrix}
$$

1. 线性状态值函数近似

用特征的线性组合表示价值函数

$$
V_\theta(s) = \theta^T x(s)
$$

目标函数是参数 $\theta$ 的二次函数

$$
J(\theta) = \mathbb{E}_\pi \left[ \frac{1}{2} \left( V^\pi(s) - \theta^T x(s) \right)^2 \right]
$$

因而随机梯度下降能够收敛到全局最优解上

$$
\begin{aligned}
\theta &\leftarrow \theta - \alpha \frac{\partial J(\theta)}{\partial \theta} \\
&= \theta + \alpha \left( V^\pi(s) - V_\theta(s) \right) x(s)
\end{aligned}
$$

**蒙特卡洛状态值函数近似：**

在“训练数据”上运用监督学习对价值函数进行预测

$$
\langle s_1, G_1 \rangle, \langle s_2, G_2 \rangle, \dots, \langle s_T, G_T \rangle
$$

对于每个数据样本 $\langle s_t, G_t \rangle$

$$
\theta \leftarrow \theta + \alpha \left( G_t - V_\theta(s_t) \right) x(s_t)
$$

**时序差分状态值函数近似：**

在“训练数据”上运用监督学习

$$
\langle s_1, r_2 + \gamma V_\theta(s_2) \rangle, \langle s_2, r_3 + \gamma V_\theta(s_3) \rangle, \dots, \langle s_T, r_T \rangle
$$

对于每个数据样本 $\langle s_t, r_{t+1} + \gamma V_\theta(s_{t+1}) \rangle$

$$
\theta \leftarrow \theta + \alpha \left( r_{t+1} + \gamma V_\theta(s_{t+1}) - V_\theta(s_t) \right) x(s_t)
$$

状态-动作值函数的近似算法类似。

##### 参数化策略

我们能够将策略参数化

$$
\pi_\theta(a|s)
$$

策略可以是确定性的

$$
a = \pi_\theta(s)
$$

也可以是随机的

$$
\pi_\theta(a|s) = P(a|s;\theta)
$$

###### 策略梯度

考虑一个简单的单步马尔可夫决策过程。起始状态为 $s \sim d(s)$，决策过程在进行一步决策后结束，获得奖励值为 $r_{sa}$

策略的价值期望

$$
J(\theta) = \mathbb{E}_{\pi_\theta}[r] = \sum_{s \in S} d(s) \sum_{a \in A} \pi_\theta(a|s) r_{sa}
$$

$$
\frac{\partial J(\theta)}{\partial \theta} = \sum_{s \in S} d(s) \sum_{a \in A} \frac{\partial \pi_\theta(a|s)}{\partial \theta} r_{sa}
$$

似然比利用下列特性

$$
\begin{align*}
\frac{\partial \pi_\theta(a|s)}{\partial \theta} = \pi_\theta(a|s) \frac{1}{\pi_\theta(a|s)} \frac{\partial \pi_\theta(a|s)}{\partial \theta} = \pi_\theta(a|s) \frac{\partial \log \pi_\theta(a|s)}{\partial \theta}
\end{align*}
$$

所以策略的价值期望可以写成

$$
\begin{align*}
\frac{\partial J(\theta)}{\partial \theta} &= \sum_{s \in S} d(s) \sum_{a \in A} \frac{\partial \pi_\theta(a|s)}{\partial \theta} r_{sa} \\
&= \sum_{s \in S} d(s) \sum_{a \in A} \pi_\theta(a|s) \frac{\partial \log \pi_\theta(a|s)}{\partial \theta} r_{sa} \\
&= \mathbb{E}_{\pi_\theta} \left[ \frac{\partial \log \pi_\theta(a|s)}{\partial \theta} r_{sa} \right]
\end{align*}
$$

这一结果可以通过从 $d(s)$ 中采样状态s和从 $\pi_\theta$ 中采样动作a来近似估计。

策略梯度定理把似然比的推导过程泛化到多步马尔可夫决策过程，用长期的价值函数 $Q^{\pi_\theta}(s,a)$ 代替前面的瞬时奖励 $r_{sa}$。

设起始状态目标函数 $J_1$，平均奖励目标函数 $J_{avR}$，和平均价值目标函数 $J_{avV}$。对任意可微的策略 $\pi_\theta(a|s)$，任意策略的目标函数 $J = J_1, J_{avR}, J_{avV}$，其策略梯度是

$$
\frac{\partial J(\theta)}{\partial \theta} = \mathbb{E}_{\pi_\theta} \left[ \frac{\partial \log \pi_\theta(a|s)}{\partial \theta} Q^{\pi_\theta}(s,a) \right]
$$

###### 蒙特卡洛策略梯度

利用随机梯度上升更新参数，利用策略梯度定理，利用累计奖励值 $G_t$ 作为 $Q^{\pi_\theta}(s,a)$ 的无偏采样

$$
\Delta \theta_t = \alpha \frac{\partial \log \pi_\theta(a_t|s_t)}{\partial \theta} G_t
$$

###### Softmax随机策略

$$
\pi_\theta(a|s) = \frac{e^{f_\theta(s,a)}}{\sum_{a'} e^{f_\theta(s,a')}}
$$

式中，$f_\theta(s,a)$ 是用 $\theta$ 参数化的状态-动作对得分函数，可以预先定义

其对数似然的梯度是

$$
\begin{align*}
\frac{\partial \log \pi_\theta(a|s)}{\partial \theta} &= \frac{\partial f_\theta(s,a)}{\partial \theta} - \frac{1}{\sum_{a'} e^{f_\theta(s,a')}} \sum_{a''} e^{f_\theta(s,a'')} \frac{\partial f_\theta(s,a'')}{\partial \theta} \\
&= \frac{\partial f_\theta(s,a)}{\partial \theta} - \mathbb{E}_{a' \sim \pi_\theta(a'|s)} \left[ \frac{\partial f_\theta(s,a')}{\partial \theta} \right]
\end{align*}
$$

举线性得分函数为例，则有

$$
f_\theta(s,a) = \theta^T x(s,a)
$$

$$
\frac{\partial \log \pi_\theta(a|s)}{\partial \theta} = x(s,a) - \mathbb{E}_{a' \sim \pi_\theta(a'|s)} \left[ x(s,a') \right]
$$

**缺点：** 采集到的数据的分布会随策略的更新而变化，步长难以确定

###### Actor-Critic

- 任务需要有终止状态，REINFORCE才能直接计算累计折扣奖励
- REINFORCE需要大量的训练数据
- 从单个或多个片段中采样到的值函数具有很高的方差

评论家Critic：$Q_\Phi(s,a)$

学会准确估计当前演员策略（actor policy）的动作价值

$$
Q_\Phi(s,a) \approx r(s,a) + \gamma \mathbb{E}_{\substack{s' \sim p(s'|s,a), \\ a' \sim \pi_\theta(a'|s')}} \left[ Q_\Phi(s',a') \right]
$$

演员Actor：$\pi_\theta(a|s)$

学会采取使critic满意的动作

$$
J(\theta) = \mathbb{E}_{s \sim p, \pi_\theta} \left[ \pi_\theta(a|s) Q_\Phi(s,a) \right]
$$

$$
\frac{\partial J(\theta)}{\partial \theta} = \mathbb{E}_{\pi_\theta} \left[ \frac{\partial \log \pi_\theta(a|s)}{\partial \theta} Q_\Phi(s,a) \right]
$$

###### A2C

通过减去一个基线函数来标准化评论家的打分

优势函数（Advantage Function）

$$
A^\pi(s,a) = Q^\pi(s,a) - V^\pi(s)
$$

状态-动作值和状态值函数

$$
\begin{align*}
Q^\pi(s,a) &= r(s,a) + \gamma \mathbb{E}_{\substack{s' \sim p(s'|s,a), \\ a' \sim \pi_\theta(a'|s')}} \left[ Q_\Phi(s',a') \right] \\
&= r(s,a) + \gamma \mathbb{E}_{s' \sim p(s'|s,a)} \left[ V^\pi(s') \right]
\end{align*}
$$

因此我们只需要拟合状态值函数来拟合优势函数

$$
\begin{align*}
A^\pi(s,a) &= Q^\pi(s,a) - V^\pi(s) \\
&= r(s,a) + \gamma \mathbb{E}_{s' \sim p(s'|s,a)} \left[ V^\pi(s') \right] - V^\pi(s) \\
&\approx r(s,a) + \gamma V^\pi(s') - V^\pi(s)
\end{align*}
$$

###### Asynchronous Advantage Actor Critic (A3C)

#### 深度强化学习

##### Deep Q-Network (DQN)

使用深度神经网络表示Q函数

**经验回放：** 存储训练过程中的每一步 $e_t = (s_t, a_t, s_{t+1}, r_t)$ 于数据库 D 中，采样时服从均匀分布。

**优先经验回放：**

以Q函数的值与Target值的差异来衡量学习的价值，即

$$
p_t = \left| r_t + \gamma \max_{a'} Q_\theta(s_{t+1}, a') - Q_\theta(s_t, a_t) \right|
$$

为了使各样本都有机会被采样，存储 $e_t = (s_t, a_t, s_{t+1}, r_t, p_t + \epsilon)$

样本 $e(t)$ 被选中的概率为 $P(t) = \frac{p_t^\alpha}{\sum_k p_k^\alpha}$

**使用双网络结构：** 评估网络（evaluation network）和目标网络（target network）

目标网络：$Q_{\theta^{-}}(s, a)$

使用较旧的参数，记为 $\theta^{-}$，每隔C步和训练网络的参数同步一次。

第i轮迭代中更新的Q-学习损失函数

$$
L_i(\theta_i) = \mathbb{E}_{(s,a,r,s') \sim U(D)} \left[ \left( r + \gamma \max_{a'} Q(s',a';\theta_i^-) - Q(s,a;\theta_i) \right)^2 \right]
$$

###### 算法流程

1. 收集数据：使用 $\epsilon$−greedy 策略进行探索利用，将得到的状态动作组 $(s_t, a_t, s_{t+1}, r_t)$ 放入经验池（replay-buffer）
2. 采样：从数据库中采样 k 个动作状态组
3. 更新网络：
  - 用采样得到的数据计算 Loss。
  - 更新Q函数网络 $\theta$。
  - 每C次迭代更新一次目标网络 $\theta^-$。

##### Double DQN

Q-learning中的过估计

Target值 $y_t = r_t + \gamma \max_{a'} Q_\theta(s_{t+1}, a')$

max操作使得Q函数的值越来越大，甚至高于真实值

$$
r_t + \gamma Q_{\theta'}\left(s_{t+1}, \arg\max_{a'} Q_\theta\left(s_{t+1}, a'\right)\right)
$$

##### Dueling DQN

$$
Q(s,a;\theta,\alpha,\beta) = V(s;\theta,\beta) + A(s,a;\theta,\alpha) - \frac{1}{|A|}\sum_{a'} A(s,a';\theta,\alpha)
$$

##### 深度确定性策略梯度（DDPG）

对于确定性策略的梯度

$$
\nabla_\theta J(\pi_\theta) = \mathbb{E}_{s \sim p^\pi} \left[ \nabla_\theta \pi_\theta(s) \cdot \nabla_a Q^w(s, a) \big|_{a = \pi_\theta(s)} \right]
$$

##### 信任区域策略优化（TRPO）

使用KL散度约束策略更新的幅度

$$
\theta' \leftarrow \arg\max_{\theta'} \sum_{t} \mathbb{E}_{s_t \sim p_\theta(s_t)} \left[ \mathbb{E}_{a_t \sim \pi_\theta(a_t|s_t)} \left[ \frac{\pi_{\theta'}(a_t|s_t)}{\pi_\theta(a_t|s_t)} \gamma^t A^{\pi_\theta}(s_t, a_t) \right] \right]
$$

$$
\text{s.t.} \quad \mathbb{E}_{s_t \sim p(s_t)} \left[ D_{KL}\left( \pi_{\theta'}(a_t|s_t) \parallel \pi_\theta(a_t|s_t) \right) \right] \le \epsilon
$$

使用 constraint violate as penalty

$$
\theta' \leftarrow \arg\max_{\theta'} \sum_{t} \mathbb{E}_{s_t \sim p_\theta(s_t)} \left[ \mathbb{E}_{a_t \sim \pi_\theta(a_t|s_t)} \left[ \frac{\pi_{\theta'}(a_t|s_t)}{\pi_\theta(a_t|s_t)} \gamma^t A^{\pi_\theta}(s_t, a_t) \right] \right] - \lambda\left( D_{KL}\left( \pi_{\theta'}(a_t|s_t) \parallel \pi_\theta(a_t|s_t) \right) - \epsilon \right)
$$

1. 优化上式，更新 $\theta'$;
2. 更新 $\lambda \leftarrow \lambda + \alpha \left( D_{KL}\left( \pi_{\theta'}(a_t|s_t) \parallel \pi_\theta(a_t|s_t) \right) - \epsilon \right)$

**不足：**
- 重要性比例带来的大方差
- 求解约束优化问题的困难

##### Proximal Policy Optimization (PPO)

$$
L^{CPI}(\theta) = \hat{\mathbb{E}}_t \left[ \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{\text{old}}}(a_t|s_t)} \hat{A}_t \right] = \hat{\mathbb{E}}_t \left[ r_t(\theta) \hat{A}_t \right]
$$

$$
L^{CLIP}(\theta) = \hat{\mathbb{E}}_t \left[ \min\left( r_t(\theta), \text{clip}\left( r_t(\theta), 1-\epsilon, 1+\epsilon \right) \right) \hat{A}_t \right]
$$

自适应的KL惩罚项参数

$$
L^{KLPEN}(\theta) = \hat{\mathbb{E}}_t \left[ \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{\text{old}}}(a_t|s_t)} \hat{A}_t - \beta \, \text{KL}\left[ \pi_{\theta_{\text{old}}}(\cdot|s_t) \parallel \pi_\theta(\cdot|s_t) \right] \right]
$$

动态调整 $\beta$ 方法

计算KL值 $d = \hat{\mathbb{E}}_t \left[ \text{KL}\left[ \pi_{\theta_{\text{old}}}(\cdot|s_t) \parallel \pi_\theta(\cdot|s_t) \right] \right]$

- 如果 $d < d_{\text{targ}} / 1.5$，更新 $\beta \leftarrow \beta / 2$
- 如果 $d > d_{\text{targ}} \times 1.5$，更新 $\beta \leftarrow \beta \times 2$