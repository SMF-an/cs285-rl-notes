# CS285 Deep RL

强化学习学习笔记、课程作业与实验代码。

## 目录结构

| 路径 | 内容 |
| --- | --- |
| `RL_Theory.md` | 强化学习理论基础笔记（MDP、值函数、策略梯度等） |
| `cs285.md` | [Berkeley CS 285 Fall 2023](https://rail.eecs.berkeley.edu/deeprlcourse-fa23/) 深度强化学习课程笔记 |
| `LLM_Agent.md` | LLM Agent 相关笔记（架构、规划、记忆、工具调用等） |
| `hw1.ipynb` | 马尔可夫决策过程与动态规划练习 |
| `imgs/` | 笔记中引用的图片 |
| `homework_fall2023/` | CS 285 Fall 2023 作业（hw1–hw5）实现与报告 |
| `final_lab/` | 期末大作业报告（NeurIPS 模板）与任务说明 |

## 环境

依赖由 [uv](https://docs.astral.sh/uv/) 管理，Python 版本见 `.python-version`（3.13）。

```bash
uv sync
```

主要依赖：PyTorch、Gymnasium、MuJoCo、Hydra、TensorBoard 等，详见 `pyproject.toml`。

## 说明

`homework_fall2023/` 基于 [berkeleydeeprlcourse/homework_fall2023](https://github.com/berkeleydeeprlcourse/homework_fall2023)（MIT License，版权归 Berkeley RAIL Lab），其中包含个人完成的作业代码、训练图表与报告。训练日志（`data/`、TensorBoard 事件文件）和模型权重未纳入版本控制。

## 参考

- [CS 285: Deep Reinforcement Learning, Decision Making, and Control (Fall 2023)](https://rail.eecs.berkeley.edu/deeprlcourse-fa23/)
