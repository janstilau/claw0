# 启动上下文

此文件提供智能体启动时加载的额外上下文。

## 项目背景

该智能体属于 claw0 教学框架的一部分，用于演示如何从零搭建
AI 智能体网关。workspace 目录中包含会影响智能体行为的配置文件：

- SOUL.md：人格与沟通风格
- IDENTITY.md：角色定义与边界
- TOOLS.md：可用工具与使用指引
- MEMORY.md：长期事实与偏好
- HEARTBEAT.md：主动行为说明
- BOOTSTRAP.md：本文件，提供额外启动上下文
- AGENTS.md：多智能体协作说明
- CRON.json：定时任务定义

## 工作区结构

```text
workspace/
  *.md          -- 启动文件（会加载到系统提示中）
  CRON.json     -- Cron 任务定义
  memory/       -- 每日记忆日志
  skills/       -- 技能定义
  .sessions/    -- 会话记录（自动管理）
  .agents/      -- 每个智能体的状态（自动管理）
```
