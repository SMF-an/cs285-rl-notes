## LLM Agent

### Agent loop

![loop](imgs/agent/loop.png)

Policy: LLM + Prompt + Tool Router
Action: 回复、搜索、编辑、运行命令、调用API
Observation: 用户输入、网页、文件、命令输出
Feedback: 测试结果、工具返回、用户评价

### Architecture

![architecture](imgs/agent/architecture.png)

#### Controller

![controller](imgs/agent/controller.png)

#### Perception

- 文本：用户指令、网页、文档
- 结构化数据：表格、JSON、数据库
- 视觉：截图、图像、视频
- 执行反馈：命令输出、测试结果、错误日志

#### Memory

- 当前上下文：正在处理的任务状态
- 会话摘要：多轮任务的压缩记录
- 长期记忆：用户偏好、项目知识
- 经验记忆：过去失败和成功轨迹

#### Planning

![planning](imgs/agent/planning.png)

#### Action

![action](imgs/agent/action.png)

#### Evaluation

反馈让 Agent 闭环

### Prompt Engineering

#### Prompt Spec

Role: 你是谁
Task: 要完成什么
Context: 已知信息
Constraints: 限制条件
Output format: 输出格式
Tool instructions: 工具说明

##### 角色设定

- 能力范围：明确智能体可以做什么，不能做什么
- 责任边界：界定责任归属与风险边界
- 交互风格：定义沟通语气、表达方式与协作习惯

##### 约束与输出格式

输出格式让结果可解析，约束减少歧义和越界

#### In-Context Learning（上下文学习）

通过在上下文中提供任务相关信息，引导模型在当前输入中学习并完成任务。

##### Few-shot 示例如何影响 Agent

- 定义任务格式：示例展示期望的输入输出结构与字段
- 暗示评价标准：示例隐含质量要求，影响 Agent 自我判断
- 传递工具调用习惯：示例塑造何时、如何、以何种参数调用工具

不当或片面的示例会导致系统性偏差。

#### Chain-of-thought

生成中间推理步骤

#### 风险

- 对提示词过拟合：过度依赖特定提示模板，一旦场景变化，性能显著下降
- 指令冲突：多条指令不一致，导致模型行为不可预测
- 上下文污染：外部信息干扰上下文，影响模型理解和决策

### ReAct: Reasoning + Acting

![ReAct](imgs/agent/ReAct.png)

### Reflextion

![Reflextion](imgs/agent/Reflextion.png)

#### Reflection memory

- 失败发生在哪里
- 为什么失败
- 下次避免什么
- 下次优先尝试什么
- 哪些信息需要保留

### 记忆

#### 类型

- Working Memory: 当前任务状态（当前目标、当前假设、已读材料、正在等待的工具结果、下一步计划）
- Short-term Memory: 会话摘要
- Long-term Memory（跨会话保留）: 长期偏好（用户偏好、项目规范、常用命令、历史决策、已知失败模式）
- Episodic Memory: 任务经历
- Semantic Memory: 事实知识
- Procedural Memory: 操作方法

#### 核心操作

- Write 写入：将新的信息写入记忆系统
- Retrieve 检索：根据需要检索相关记忆
- Summarize 压缩：将冗长信息压缩为摘要
- Update 更新：修改或补充已有记忆
- Forget 遗忘：删除过时或无用的记忆

记忆不是无限保存，而是选择性管理

### RAG

1. 文档收集
2. 切分 chunk：决定检索颗粒度
   - 保留标题、层级和引用
   - 技术文档需要结构化切分
3. Embedding 与向量检索：把文本映射到向量空间，相似问题靠得更近
4. Rerank 与 Context Packing
   - 初检索返回候选片段
   - Rerank 排序相关性
   - Context Packing 组织进 Prompt
5. 生成回答
6. 引用与追溯

### Tool

#### Tool Specification

- Name: 工具名称
- Description: 工具说明
- Parameters: 参数模式
- Required: 必填字段
- Return: 返回结果
- Permission: 权限边界

#### 工具类型

- 信息工具：搜索、数据库、文档
- 计算工具：Python、计算器、统计
- 执行工具：代码、文件、浏览器
- 业务工具：邮件、日历、工单

#### 调用链路

1. 工具注册
2. 工具选择：工具路由器(Tool Router)
3. 参数生成
4. 调用执行
5. 结果解析
6. 错误恢复

#### Tool learning

![tool_learning](imgs/agent/tool_learning.png)

#### 安全边界

- 权限最小化
- 高风险动作确认
- 沙箱执行
- 日志审计
- 敏感信息保护

### 多模态 Agent

![GUI_Agent](imgs/agent/GUI_Agent.png)

## 大模型训练

### Pretraining

训练数据：大规模文本/代码/多模态数据
损失函数：next token prediction
学习能力：语言、知识、模式、基础推理

不天然服从指令

### SFT：指令跟随

训练数据：instruction-response数据
损失函数：目标token交叉熵
学习能力：格式、语气、任务习惯

不直接优化最终成功率

### RLHF

1. SFT 初始策略
2. 偏好数据训练 Reward Model
   ![reward_model](imgs/agent/reward_model.png)
3. PPO 优化策略
   $$
   \max_{\pi} \mathbb{E}[r] - \beta \, D_{\text{KL}}(\pi_\theta \parallel \pi_{\text{ref}})
   $$

### DPO

无显式 Reward Model，偏好对直接训练

$$
\text{DPO Loss} = -\log \sigma\left( \beta \cdot \left[ \log \frac{\pi_\theta(y^+|x)}{\pi_{\text{ref}}(y^+|x)} - \log \frac{\pi_\theta(y^-|x)}{\pi_{\text{ref}}(y^-|x)} \right] \right)
$$

### RLVR：可验证奖励强化学习

![RLVR](imgs/agent/RLVR.png)

### GRPO

1. 同一 prompt 生成 G 条候选
2. 验证器打分
3. 组内归一化得到相对优势 $ A_i $
4. 策略优化：提升高于平均的回答，抑制低于平均的回答

无需独立的 Value Model

### DAPO：在 GRPO 上修补大规模训练痛点

- Dynamic sampling: 动态调整每个提示的采样规模，将更多计算分配给高方差样本
- Clip higher: 采用更高的裁剪上限，保留积极信号，增强优化信号，减少过度保守更新
- Token-level PG: 将策略梯度从序列级拓展到 token 级，获得更细粒度的学习信号
- Overlong shaping: 对过长输出进行长度塑形惩罚，抑制冗长，提升可读性与效率

### Agentic RL

#### Agent 动作空间

- 自然语言
- 工具调用
- 代码执行
- 浏览器操作
- 记忆写入
- 停止并回答

#### Agent 奖励信号

- 任务成功：最终目标是否达成
- 过程检查点：中间步骤的进展与正确性
- 成本与延迟：资源消耗与时间效率
- 安全约束：安全、合规与风险约束
- 人类偏好：质量、风格与用户满意度

最终奖励是多个信号的加权组合：
$$
R = w_{\text{succ}} R_{\text{succ}} + w_{\text{chk}} R_{\text{chk}} - w_{\text{cost}} C - w_{\text{safety}} P_{\text{safety}} + w_{\text{pref}} R_{\text{pref}}
$$

### 树搜索 + LLM

![树搜索](imgs/agent/树搜索.png)

#### Search-to-Train: 把搜索结果变成训练数据

1. 搜索轨迹：通过搜索生成多条候选轨迹
2. 筛选：基于质量评估筛选高质量轨迹
3. 蒸馏：将轨迹与答案蒸馏为监督信号/训练数据
4. 策略训练：使用蒸馏数据训练/更新策略
5. 迭代改进：评估表现，发现不足，反馈到搜索与数据

### OPD：对齐最优策略分布

![OPD](imgs/agent/OPD.png)

### 总结

![总结](imgs/agent/总结.png)

### 多智能体 

单 Agent 性能瓶颈：
- 超长上下文输入
- 任务与子任务堆积
- 审视与评判角色冲突
- 缺少高质量挑战与负反馈信号

多 Agent 收益：
- 专业分工
- 并行加速
- 互相审查
- 多视角思考
- 鲁棒容错

多 Agent 代价：
- 通信成本
- 协调开销
- 错误传播
- 责任不清
- 安全复杂

判断是否需要多 Agent：
- 能否自然拆分：若大多为“容易拆分” -- 单 Agent
- 是否需要完整上下文：若大多为“部分需要” -- 多 Agent
- 合并错误成本多高：若大多为“成本高” -- 混合架构

多 Agent 系统的效果，主要取决于组织设计而非单个模型的大小。设计决定上限，组织成就智能体社会。

### MARL

多个 Agent 在共享环境中通过“观测-动作-奖励”闭环学习最优策略，以实现各自（或团队）的长期目标。

- 合作：共同目标，收益共享
- 竞争：目标冲突，零和或负和
- 混合动机：合作与竞争并存

#### Markov Game

- N: 智能体集合
- S: 全局状态空间
- $A_i$: 智能体i的动作空间
- ${a_t^1, ..., a_t^n}$: 联合动作
- T: 状态转移函数
- $R_i$: 智能体i的奖励函数
- $\gamma$: 折扣因子

目标：每个智能体i最大化自己的期望累积奖励 $\mathbb{E}\left[\sum_{t=0}^{\infty}\gamma^t r_t^i\right],\quad i=1,\dots,n$

状态转移和奖励都由联合行动决定，每个智能体都有自己的目标。

#### Credit Assignment

团队成功归因于谁

#### Non-stationary

其他 Agent 也在变

### LLM-MAS

多 Agent 共享状态：目标 (goals)、证据 (evidence)、中间产物 (artifacts)、决策日志 (decision log)、权限边界 (access & boundary)

通过共享状态仓库沉淀“目标-证据-产物-决策”全链路信息，让多个 Agent 在同一事实基础上协同决策与执行。

### LLM 多智能体架构模式

#### 链式 Pipeline

串行协作，信息逐步细化与加工，适合强依赖、逐步推进的任务

![pipeline](imgs/agent/pipeline.png)

用“顺序依赖”换取“简单可控”，但要防止错误逐级放大，通过校验、回溯和备选机制提升鲁棒性

#### 并行 Experts

多个专家并行从不同视角独立生成，聚合后得到更全面、更可靠的答案

![experts](imgs/agent/experts.png)

#### Supervisor/Manager

由 Supervisor/Manager 统筹规划、分配任务、跟踪进度与质量，确保多 Agent 协同完成目标

![manager](imgs/agent/manager.png)

#### Debate

通过多轮观点陈述与反驳，逼近更可靠的结论

![debate](imgs/agent/debate.png)

#### Critic/Reviewer

先生成，再审查，最后修订：用独立的静态审查能力提升输出质量与可信度

![reviewer](imgs/agent/reviewer.png)

#### Market/Auction

通过市场机制，将任务分配给出价最优的 Agent，实现资源高效配置与自适应协同

![market](imgs/agent/market.png)

#### 层级团队

分层决策，上下文隔离，信息压缩，兼顾全局最优与局部高效

![层级团队](imgs/agent/层级团队.png)

### 多 Agent 上下文工程

让每个 Agent 只看到它“必须且足够”的世界，减少噪音，提高效果，保护安全，控制成本。

### 多 Agent 系统案例

#### CAMEL

通过角色扮演与结构化对话，激发互补能力，完成复杂任务。

#### AgentVerse

在模拟环境中，多个 Agent 以不同角色协作、竞争与演化，产生涌现行为

#### MetaGPT

把 SOP 写进多 Agent 流程

#### ChatDev

多个角色 Agent 在自然语言对话中协同完成软件项目，从需求到交付

### 智能体通信协议

#### MCP: Agent 连接工具与资源

- Tools: Agent 可调用的外部能力与函数
- Resources: Agent 可读取的结构化或非结构化数据
- Prompts: 复用的对话模板与指令结构

#### A2A: Agent 与 Agent 之间的互操作

1. Agent Card: 智能体卡片
2. Task: 任务
3. Messages/Parts: 消息/内容块
4. Artifact: 产物/结果

#### ANP: 开放网络中的 Agent 身份与寻址

### 决策模型

#### 决策数据的核心单位：Trajectory

一次从开始到结束的完整交互序列，记录了决策与结果的因果链

$\tau = (s_1, a_1, r_1, s_2, a_2, r_2, ..., s_T)$

奖励：
- 即时奖励：每步给出 $r_t$
- 稀疏奖励：仅在终止时给出 $R$
- 延迟奖励：通过潜在回报或信用分配传播

#### 行为克隆

用专家示范数据，直接学习“在状态s下该采取什么动作a”

数据集 $\mathcal{D} = \{(s_t, a_t^*)\}$ i.i.d. 样本对（来自多条轨迹）

训练目标：最大化专家动作的似然 

$$
L_{BC} = -\sum_{t=1}^{T} \log \pi_{\theta}(a_t^* | s_t)
$$

缺点：误差累积 -- 单步小误差在闭环执行中不断累积，导致分布外状态，性能急剧下降

#### 条件行为克隆

用“目标条件”来约束模型的行为分布，学习“在给定目标下该怎么做”

条件：
- 当前状态 $s_t$
- 目标描述 $g$
- 期望回报 $R_t$
- 剩余时间 $\tau_t$

训练目标：

$$
\mathcal{L}_{BC} = -\mathbb{E}\left[\log \pi_{\theta}(a_t \mid s_{\leq t}, g, R_t, \tau_t)\right]
$$

#### Trajectory Transformer

输入历史轨迹前缀，自回归式生成下一个 (S, A, R) 三元组

1. 轨迹离散化：连续轨迹 -> 量化 + 编码 -> 离散 token
2. 生成候选未来：从当前状态出发，生成多条可能的未来轨迹，利用价值评估筛选最佳路径，实现规划式决策
3. 滚动执行：只执行最优轨迹的第一个动作，然后更新历史，重新规划

#### 离线RL

在固定数据集上学习策略 $\pi_\theta$，提高期望回报

数据来源：
- 专家演示（离线数据）
- 模拟器（合成数据）
- 机器人日志（真实数据）
- 历史策略（自生成数据）

#### 在线RL

由当前策略 $\pi_\theta$ 与环境交互，收集新数据 $\tau_t$，计算优势与损失，然后更新策略 $\pi_{\theta'}$