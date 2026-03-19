"""
第09节: 弹性
"当一次调用失败时，轮换并重试。"

三层重试洋葱包裹每次 agent 执行. 每一层处理不同类别的失败:

    第1层 -- 认证轮换: 在 API key 配置之间轮转, 跳过冷却中的配置.
    第2层 -- 溢出恢复: 上下文溢出时压缩消息.
    第3层 -- 工具调用循环: 标准的 while True + stop_reason 分发.

    配置: [main-key, backup-key, emergency-key]
         |
    遍历每个未冷却配置:                     第1层: 鉴权轮换
         |
    create client(profile.api_key)
         |
    compact_attempt 在 0..2:               第2层: 溢出恢复
         |
    _run_attempt(client, model, ...)        第3层: 工具调用循环
         |              |
       成功           异常
         |              |
    mark_success    classify_failure()
    返回结果            |
                   overflow? --> 压缩后重试第2层
                   auth/rate? -> mark_failure，跳回第1层
                   timeout?  --> mark_failure(60s)，跳回第1层
                        |
                   所有配置耗尽?
                        |
                   尝试回退模型

用法:
    cd claw0
    python zh/s09_resilience.py

需要在 .env 中配置:
    ANTHROPIC_API_KEY=sk-ant-xxxxx
    MODEL_ID=claude-sonnet-4-20250514
"""

# ---------------------------------------------------------------------------
# 导入
# ---------------------------------------------------------------------------
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from anthropic import Anthropic
import logtool

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------

load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env", override=True)

MODEL_ID = os.getenv("MODEL_ID", "claude-sonnet-4-20250514")

SYSTEM_PROMPT = (
    "你是一个有用且可使用工具的 AI 助手。\n"
    "请使用工具帮助用户处理文件操作和 shell 命令。\n"
    "请简洁回答。"
)

WORKSPACE_DIR = Path(__file__).resolve().parent.parent.parent / "workspace"

# 重试限制
BASE_RETRY = 24
PER_PROFILE = 8
MAX_OVERFLOW_COMPACTION = 3

# 上下文保护设置
CONTEXT_SAFE_LIMIT = 180000
MAX_TOOL_OUTPUT = 50000
logger = logtool.get_logger()

# ---------------------------------------------------------------------------
# ANSI 颜色
# ---------------------------------------------------------------------------
CYAN = "\033[36m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
DIM = "\033[2m"
RESET = "\033[0m"
BOLD = "\033[1m"
MAGENTA = "\033[35m"
RED = "\033[31m"
BLUE = "\033[34m"
ORANGE = "\033[38;5;208m"


def colored_prompt() -> str:
    return f"{CYAN}{BOLD}你 > {RESET}"


def print_assistant(text: str) -> None:
    print(f"\n{GREEN}{BOLD}助手:{RESET} {text}\n")


def print_info(text: str) -> None:
    print(f"{DIM}{text}{RESET}")


def print_resilience(text: str) -> None:
    print(f"  {MAGENTA}[resilience]{RESET} {text}")


def print_warn(text: str) -> None:
    print(f"  {YELLOW}[warn]{RESET} {text}")


def print_error(text: str) -> None:
    print(f"  {RED}[error]{RESET} {text}")


def print_tool(name: str, detail: str) -> None:
    print(f"  {DIM}[tool: {name}] {detail}{RESET}")


# ---------------------------------------------------------------------------
# 1. FailoverReason -- 对 API 调用失败原因进行分类
# ---------------------------------------------------------------------------

# 这是 PYthon 里面的枚举定义.
class FailoverReason(Enum):
    """每种原因对应不同的重试策略."""
    rate_limit = "rate_limit"
    auth = "auth"
    timeout = "timeout"
    billing = "billing"
    overflow = "overflow"
    unknown = "unknown"


def classify_failure(exc: Exception) -> FailoverReason:
    """检查异常字符串以确定失败类别.

    分类驱动重试行为:
      - overflow   -> 压缩消息后用相同配置重试
      - auth       -> 跳过此配置, 尝试下一个
      - rate_limit -> 带冷却跳过此配置, 尝试下一个
      - timeout    -> 短冷却后尝试下一个配置
      - billing    -> 跳过此配置, 尝试下一个
      - unknown    -> 跳过此配置, 尝试下一个
    """
    msg = str(exc).lower()

    if "rate" in msg or "429" in msg:
        return FailoverReason.rate_limit
    if "auth" in msg or "401" in msg or "key" in msg:
        return FailoverReason.auth
    if "timeout" in msg or "timed out" in msg:
        return FailoverReason.timeout
    if "billing" in msg or "quota" in msg or "402" in msg:
        return FailoverReason.billing
    if "context" in msg or "token" in msg or "overflow" in msg:
        return FailoverReason.overflow

    return FailoverReason.unknown


# ---------------------------------------------------------------------------
# 2. AuthProfile -- 单个 API key 及其冷却追踪
# ---------------------------------------------------------------------------


@dataclass
class AuthProfile:
    """表示一个可轮换使用的 API key.

    字段:
      name            -- 可读标签
      provider        -- LLM 提供商 (如 "anthropic")
      api_key         -- 实际的 API key 字符串
      cooldown_until  -- unix 时间戳; 在此之前跳过该配置
      failure_reason  -- 上次失败原因字符串, 健康时为 None
      last_good_at    -- 上次成功调用的 unix 时间戳
    """
    name: str
    provider: str
    api_key: str
    cooldown_until: float = 0.0
    failure_reason: str | None = None
    last_good_at: float = 0.0


# ---------------------------------------------------------------------------
# 3. ProfileManager -- 选择、标记和列出配置
# ---------------------------------------------------------------------------


class ProfileManager:
    """管理 AuthProfile 池, 支持冷却感知的选择."""

    def __init__(self, profiles: list[AuthProfile]):
        self.profiles = profiles

    def select_profile(self) -> AuthProfile | None:
        """返回第一个冷却已过期的配置.

        按顺序检查配置. 当 time.time() >= cooldown_until 时可用.
        所有配置都在冷却中则返回 None.
        """
        now = time.time()
        for profile in self.profiles:
            if now >= profile.cooldown_until:
                return profile
        return None

    def select_all_available(self) -> list[AuthProfile]:
        """按顺序返回所有未冷却的配置."""
        now = time.time()
        return [p for p in self.profiles if now >= p.cooldown_until]

    def mark_failure(
        self,
        profile: AuthProfile,
        reason: FailoverReason,
        cooldown_seconds: float = 300.0,
    ) -> None:
        """在失败后将配置置入冷却.

        默认冷却 5 分钟. 超时失败使用更短的冷却
        (调用方传入 cooldown_seconds=60).
        """
        profile.cooldown_until = time.time() + cooldown_seconds
        profile.failure_reason = reason.value
        print_resilience(
            f"Profile '{profile.name}' -> cooldown {cooldown_seconds:.0f}s "
            f"(reason: {reason.value})"
        )

    def mark_success(self, profile: AuthProfile) -> None:
        """清除失败状态并记录上次成功时间."""
        profile.failure_reason = None
        profile.last_good_at = time.time()

    def list_profiles(self) -> list[dict[str, Any]]:
        """返回所有配置的状态用于展示."""
        now = time.time()
        result = []
        for p in self.profiles:
            remaining = max(0, p.cooldown_until - now)
            status = "available" if remaining == 0 else f"cooldown ({remaining:.0f}s)"
            result.append({
                "name": p.name,
                "provider": p.provider,
                "status": status,
                "failure_reason": p.failure_reason,
                "last_good": (
                    time.strftime("%H:%M:%S", time.localtime(p.last_good_at))
                    if p.last_good_at > 0 else "never"
                ),
            })
        return result


# ---------------------------------------------------------------------------
# 4. 简化的 ContextGuard (内联, 来自 s03 模式)
# ---------------------------------------------------------------------------
# 提供 token 估算和消息压缩. 完整的 ContextGuard 在 s03_sessions.py 中;
# 这里只需要 Layer 2 重试洋葱在溢出错误时使用的压缩路径.
# ---------------------------------------------------------------------------


class ContextGuard:
    """轻量级上下文溢出保护, 用于弹性运行器."""

    def __init__(self, max_tokens: int = CONTEXT_SAFE_LIMIT):
        self.max_tokens = max_tokens

    @staticmethod
    def estimate_tokens(text: str) -> int:
        """粗略估算: 每 4 个字符约 1 个 token."""
        return len(text) // 4

    def estimate_messages_tokens(self, messages: list[dict]) -> int:
        total = 0
        for msg in messages:
            content = msg.get("content", "")
            if isinstance(content, str):
                total += self.estimate_tokens(content)
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict):
                        if "text" in block:
                            total += self.estimate_tokens(block["text"])
                        elif block.get("type") == "tool_result":
                            rc = block.get("content", "")
                            if isinstance(rc, str):
                                total += self.estimate_tokens(rc)
                        elif block.get("type") == "tool_use":
                            total += self.estimate_tokens(
                                json.dumps(block.get("input", {}))
                            )
                    elif hasattr(block, "text"):
                        total += self.estimate_tokens(block.text)
                    elif hasattr(block, "input"):
                        total += self.estimate_tokens(json.dumps(block.input))
        return total

    def truncate_tool_results(self, messages: list[dict]) -> list[dict]:
        """截断过大的 tool_result 块以减少上下文占用."""
        max_chars = int(self.max_tokens * 4 * 0.3)
        result = []
        for msg in messages:
            content = msg.get("content", "")
            if isinstance(content, list):
                new_blocks = []
                for block in content:
                    if (isinstance(block, dict)
                            and block.get("type") == "tool_result"
                            and isinstance(block.get("content"), str)
                            and len(block["content"]) > max_chars):
                        block = dict(block)
                        original_len = len(block["content"])
                        block["content"] = (
                            block["content"][:max_chars]
                            + f"\n\n[... truncated ({original_len} chars total, "
                            f"showing first {max_chars}) ...]"
                        )
                    new_blocks.append(block)
                result.append({"role": msg["role"], "content": new_blocks})
            else:
                result.append(msg)
        return result

    def compact_history(
        self,
        messages: list[dict],
        api_client: Anthropic,
        model: str,
    ) -> list[dict]:
        """将前 50% 的消息压缩为 LLM 生成的摘要.

        保留最后 20% (至少 4 条) 的消息不变, 以保持近期上下文.
        """
        total = len(messages)
        if total <= 4:
            return messages

        keep_count = max(4, int(total * 0.2))
        compress_count = max(2, int(total * 0.5))
        compress_count = min(compress_count, total - keep_count)

        if compress_count < 2:
            return messages

        old_messages = messages[:compress_count]
        recent_messages = messages[compress_count:]

        # Flatten old messages to plain text for summarization
        parts: list[str] = []
        for msg in old_messages:
            role = msg["role"]
            content = msg.get("content", "")
            if isinstance(content, str):
                parts.append(f"[{role}]: {content}")
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict):
                        if block.get("type") == "text":
                            parts.append(f"[{role}]: {block['text']}")
                        elif block.get("type") == "tool_use":
                            parts.append(
                                f"[{role} called {block.get('name', '?')}]: "
                                f"{json.dumps(block.get('input', {}), ensure_ascii=False)}"
                            )
                        elif block.get("type") == "tool_result":
                            rc = block.get("content", "")
                            preview = rc[:500] if isinstance(rc, str) else str(rc)[:500]
                            parts.append(f"[tool_result]: {preview}")
                    elif hasattr(block, "text"):
                        parts.append(f"[{role}]: {block.text}")
        old_text = "\n".join(parts)

        summary_prompt = (
            "请简洁总结以下对话，"
            "保留关键事实与决策。"
            "只输出摘要，不要前言。\n\n"
            f"{old_text}"
        )

        try:
            summary_resp = api_client.messages.create(
                model=model,
                max_tokens=2048,
                system="你是对话摘要助手。请简洁且客观。",
                messages=[{"role": "user", "content": summary_prompt}],
            )
            logtool.log_api_interaction(
                model=model,
                system="你是对话摘要助手。请简洁且客观。",
                messages=[{"role": "user", "content": summary_prompt}],
                response=summary_resp,
                logger=logger,
            )
            summary_text = ""
            for block in summary_resp.content:
                if hasattr(block, "text"):
                    summary_text += block.text

            print_resilience(
                f"已压缩 {len(old_messages)} 条消息 -> 摘要 "
                f"({len(summary_text)} 字符)"
            )
        except Exception as exc:
            print_warn(f"摘要失败 ({exc}), 将丢弃旧消息")
            return recent_messages

        compacted = [
            {
                "role": "user",
                "content": "[此前对话摘要]\n" + summary_text,
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "好的，我已掌握此前对话上下文。"}
                ],
            },
        ]
        compacted.extend(recent_messages)
        return compacted


# ---------------------------------------------------------------------------
# 5. 工具定义 (简化的 bash + read_file, 来自 s02)
# ---------------------------------------------------------------------------


WORKDIR = Path.cwd()


def safe_path(raw: str) -> Path:
    """解析路径, 阻止遍历到 WORKDIR 之外."""
    target = (WORKDIR / raw).resolve()
    if not str(target).startswith(str(WORKDIR)):
        raise ValueError(f"路径越界已拦截: {raw} (超出 WORKDIR)")
    return target


def truncate(text: str, limit: int = MAX_TOOL_OUTPUT) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [已截断，总计 {len(text)} 字符]"


def tool_bash(command: str, timeout: int = 30) -> str:
    """执行 shell 命令并返回输出。"""
    dangerous = ["rm -rf /", "mkfs", "> /dev/sd", "dd if="]
    for pattern in dangerous:
        if pattern in command:
            return f"错误: 拒绝执行包含危险片段的命令: '{pattern}'"

    print_tool("bash", command)
    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=str(WORKDIR),
        )
        output = ""
        if result.stdout:
            output += result.stdout
        if result.stderr:
            output += ("\n--- stderr ---\n" + result.stderr) if output else result.stderr
        if result.returncode != 0:
            output += f"\n[exit code: {result.returncode}]"
        return truncate(output) if output else "[no output]"
    except subprocess.TimeoutExpired:
        return f"错误: 命令执行超时 ({timeout}s)"
    except Exception as exc:
        return f"错误: {exc}"


def tool_read_file(file_path: str) -> str:
    """读取文件内容。"""
    print_tool("read_file", file_path)
    try:
        target = safe_path(file_path)
        if not target.exists():
            return f"错误: 文件不存在: {file_path}"
        if not target.is_file():
            return f"错误: 不是文件: {file_path}"
        content = target.read_text(encoding="utf-8")
        return truncate(content)
    except ValueError as exc:
        return str(exc)
    except Exception as exc:
        return f"错误: {exc}"


TOOLS = [
    {
        "name": "bash",
        "description": (
            "Run a shell command and return its output. "
            "Use for system commands, git, package managers, etc."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The shell command to execute.",
                },
                "timeout": {
                    "type": "integer",
                    "description": "Timeout in seconds. Default 30.",
                },
            },
            "required": ["command"],
        },
    },
    {
        "name": "read_file",
        "description": "Read the contents of a file.",
        "input_schema": {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Path to the file (relative to working directory).",
                },
            },
            "required": ["file_path"],
        },
    },
]

TOOL_HANDLERS: dict[str, Any] = {
    "bash": tool_bash,
    "read_file": tool_read_file,
}


def process_tool_call(tool_name: str, tool_input: dict) -> str:
    """按名称查找处理器, 用输入参数调用."""
    handler = TOOL_HANDLERS.get(tool_name)
    if handler is None:
        return f"错误: 未知工具 '{tool_name}'"
    try:
        return handler(**tool_input)
    except TypeError as exc:
        return f"错误: 参数无效 {tool_name}: {exc}"
    except Exception as exc:
        return f"错误: {tool_name} 执行失败: {exc}"


# ---------------------------------------------------------------------------
# 6. SimulatedFailure -- 让用户触发特定错误类型
# ---------------------------------------------------------------------------
# REPL 命令 /simulate-failure <reason> 设置此标志, 使下次 API 调用
# 抛出模拟错误. 这让用户无需真实故障即可观察三层洋葱如何处理各类失败.
# ---------------------------------------------------------------------------


class SimulatedFailure:
    """持有一个待触发的模拟失败, 在下次 API 调用时触发."""

    TEMPLATES: dict[str, str] = {
        "rate_limit": "错误码: 429 -- 触发速率限制",
        "auth": "错误码: 401 -- 鉴权失败，API key 无效",
        "timeout": "请求 30s 后超时",
        "billing": "错误码: 402 -- 计费配额已耗尽",
        "overflow": "错误: 上下文窗口 token 溢出，token 过多",
        "unknown": "错误: 未预期的内部服务错误",
    }

    def __init__(self) -> None:
        self._pending: str | None = None

    def arm(self, reason: str) -> str:
        """为下次 API 调用装备一个失败. 返回确认消息."""
        if reason not in self.TEMPLATES:
            return (
                f"未知原因 '{reason}'. "
                f"可选值: {', '.join(self.TEMPLATES.keys())}"
            )
        self._pending = reason
        return f"已装载: 下一次 API 调用将以 '{reason}' 失败"

    def check_and_fire(self) -> None:
        """如果已装备, 抛出模拟错误并解除装备."""
        if self._pending is not None:
            reason = self._pending
            self._pending = None
            raise RuntimeError(self.TEMPLATES[reason])

    @property
    def is_armed(self) -> bool:
        return self._pending is not None

    @property
    def pending_reason(self) -> str | None:
        return self._pending


# ---------------------------------------------------------------------------
# 7. ResilienceRunner -- 三层重试洋葱
# ---------------------------------------------------------------------------
# 这是弹性系统的核心. 它用三层嵌套的重试包裹每次 agent 执行:
#
#   Layer 1 (最外层): 遍历 API key 配置, 跳过冷却中的配置.
#           如果配置因 auth/rate/timeout 失败, 标记后尝试下一个.
#
#   Layer 2 (中间层): 上下文溢出错误时, 压缩消息历史并重试,
#           最多 MAX_OVERFLOW_COMPACTION 次.
#
#   Layer 3 (最内层): 标准的工具调用循环 (while True + stop_reason).
#           这是 s01/s02 教授的内容 -- 运行直到 end_turn 或报错.
#
# 如果所有配置耗尽, 尝试备选模型. 如果全部失败, 抛出 RuntimeError.
# ---------------------------------------------------------------------------


class ResilienceRunner:
    """执行 agent 回合, 带自动故障转移、压缩和重试."""

    def __init__(
        self,
        profile_manager: ProfileManager,
        model_id: str,
        fallback_models: list[str] | None = None,
        context_guard: ContextGuard | None = None,
        simulated_failure: SimulatedFailure | None = None,
    ):
        # Layer 1 依赖: 配置池(含冷却状态/失败原因)
        self.profile_manager = profile_manager
        # 主模型: 正常路径优先使用
        self.model_id = model_id
        # 回退模型链: 主模型与主配置失败后依次尝试
        self.fallback_models = fallback_models or []
        # Layer 2 依赖: 负责上下文截断与摘要压缩
        self.guard = context_guard or ContextGuard()
        # 演示/测试注入点: 可在真实请求前抛出指定失败
        self.simulated_failure = simulated_failure

        # Layer 3 的最大循环次数与配置数量相关:
        # 配置越多, 允许的工具调用轮次上限越高, 避免过早中止。
        num_profiles = len(profile_manager.profiles)
        self.max_iterations = min(
            max(BASE_RETRY + PER_PROFILE * num_profiles, 32),
            160,
        )

        # Stats
        self.total_attempts = 0
        self.total_successes = 0
        self.total_failures = 0
        self.total_compactions = 0
        self.total_rotations = 0

    def run(
        self,
        system: str,
        messages: list[dict],
        tools: list[dict],
    ) -> tuple[Any, list[dict]]:
        """执行三层重试洋葱.

        返回 (final_response, updated_messages).
        所有配置和备选模型都耗尽时抛出 RuntimeError.
        """
        # current_messages 是本次调用的工作副本;
        # 不直接改传入 messages, 避免中途失败污染上层状态。
        current_messages = list(messages)
        # 记录本次 run 已尝试过的 profile 名称,
        # 防止在同一次执行中反复命中同一配置造成死循环。
        profiles_tried: set[str] = set()

        # ---- LAYER 1: Auth Rotation ----
        # 在可用配置之间轮转:
        # 1) 跳过冷却中的配置
        # 2) 若 auth/rate/timeout/billing 等失败, 打冷却并尝试下一个
        # 3) 每次 run 最多遍历 profile 数量次, 保证有界结束
        for _rotation in range(len(self.profile_manager.profiles)):
            profile = self.profile_manager.select_profile()
            if profile is None:
                # 没有可用配置(全部在冷却), 直接退出 Layer 1 转入回退模型逻辑
                print_warn("All profiles on cooldown")
                break
            if profile.name in profiles_tried:
                # 理论兜底: 即使 select_profile 返回重复项,
                # 也确保本轮不重复尝试同一配置。
                break
            profiles_tried.add(profile.name)

            if len(profiles_tried) > 1:
                # 从第二个配置起计为一次“轮换”
                self.total_rotations += 1
                print_resilience(
                    f"正在轮换到配置 '{profile.name}'"
                )

            # 每个 profile 构造独立 client, 避免认证态串扰。
            api_client = Anthropic(
                api_key=profile.api_key,
                base_url=os.getenv("ANTHROPIC_BASE_URL") or None,
            )

            # ---- 第2层: 溢出恢复 ----
            # 上下文溢出时在同一 profile 内进行“渐进式恢复”:
            # 先截断工具输出, 再摘要压缩历史, 每次压缩后重试 Layer 3。
            layer2_messages = list(current_messages)
            for compact_attempt in range(MAX_OVERFLOW_COMPACTION):
                try:
                    # attempts 代表一次“外层可见”的 API 执行尝试,
                    # 包括主模型/回退模型路径。
                    self.total_attempts += 1

                    # 在真实 API 调用前检查模拟失败
                    if self.simulated_failure:
                        self.simulated_failure.check_and_fire()

                    # ---- 第3层: 工具调用循环 ----
                    result, layer2_messages = self._run_attempt(
                        api_client, self.model_id, system,
                        layer2_messages, tools,
                    )
                    # 走到这里表示本次 profile + 当前消息状态下执行成功,
                    # 清除失败状态并立即返回结果(短路成功路径)。
                    self.profile_manager.mark_success(profile)
                    self.total_successes += 1
                    return result, layer2_messages

                except Exception as exc:
                    # 所有异常统一先分类, 再路由到不同恢复策略。
                    reason = classify_failure(exc)
                    self.total_failures += 1

                    if reason == FailoverReason.overflow:
                        if compact_attempt < MAX_OVERFLOW_COMPACTION - 1:
                            self.total_compactions += 1
                            print_resilience(
                                f"Context overflow (attempt {compact_attempt + 1}/"
                                f"{MAX_OVERFLOW_COMPACTION}), compacting..."
                            )
                            # 第一步: 截断过大的 tool_result 内容,
                            # 快速削减最容易暴涨的上下文部分。
                            layer2_messages = self.guard.truncate_tool_results(
                                layer2_messages
                            )
                            # 第二步: 对历史消息做摘要压缩,
                            # 用短摘要替代旧长对话, 保留近期消息。
                            layer2_messages = self.guard.compact_history(
                                layer2_messages, api_client, self.model_id,
                            )
                            # 压缩后继续在同 profile 下重试 Layer 3。
                            continue
                        else:
                            # 压缩次数耗尽仍溢出: 认为该配置在当前负载下不可用,
                            # 标记较长冷却并切换 profile。
                            print_error(
                                f"Overflow not resolved after "
                                f"{MAX_OVERFLOW_COMPACTION} compaction attempts"
                            )
                            self.profile_manager.mark_failure(
                                profile, reason, cooldown_seconds=600
                            )
                            break

                    elif reason in (FailoverReason.auth, FailoverReason.billing):
                        # 认证/计费问题通常不会立即自愈, 冷却更长。
                        self.profile_manager.mark_failure(
                            profile, reason, cooldown_seconds=300
                        )
                        break  # try next profile

                    elif reason == FailoverReason.rate_limit:
                        # 限流一般短时间可恢复, 使用中等冷却。
                        self.profile_manager.mark_failure(
                            profile, reason, cooldown_seconds=120
                        )
                        break  # try next profile

                    elif reason == FailoverReason.timeout:
                        # 超时通常是瞬态网络问题, 冷却最短。
                        self.profile_manager.mark_failure(
                            profile, reason, cooldown_seconds=60
                        )
                        break  # try next profile

                    else:
                        # 未知失败: 保守处理, 短冷却后切换配置。
                        self.profile_manager.mark_failure(
                            profile, reason, cooldown_seconds=120
                        )
                        break

        # ---- 回退模型 ----
        # 所有主配置耗尽后，尝试回退模型与可用配置
        # （重试过程中部分配置可能已结束冷却）。
        if self.fallback_models:
            print_resilience("主配置已耗尽，开始尝试回退模型...")
            for fallback_model in self.fallback_models:
                # 回退模型也沿用当前 profile 池;
                # 先拿一个可用 profile, 再执行回退尝试。
                profile = self.profile_manager.select_profile()
                if profile is None:
                    # 若暂时无可用 profile, 为了提高回退成功率,
                    # 仅对“可能已恢复”的故障(限流/超时)清空冷却。
                    for p in self.profile_manager.profiles:
                        if p.failure_reason in (
                            FailoverReason.rate_limit.value,
                            FailoverReason.timeout.value,
                        ):
                            p.cooldown_until = 0.0
                    profile = self.profile_manager.select_profile()
                if profile is None:
                    # 仍无可用 profile, 直接试下一个回退模型。
                    continue

                print_resilience(
                    f"回退尝试: model='{fallback_model}', profile='{profile.name}'"
                )

                api_client = Anthropic(
                    api_key=profile.api_key,
                    base_url=os.getenv("ANTHROPIC_BASE_URL") or None,
                )

                try:
                    self.total_attempts += 1
                    if self.simulated_failure:
                        self.simulated_failure.check_and_fire()

                    # 回退路径复用同一 Layer 3 循环,
                    # 区别仅在 model 从主模型切到 fallback_model。
                    result, updated = self._run_attempt(
                        api_client, fallback_model, system,
                        current_messages, tools,
                    )
                    self.profile_manager.mark_success(profile)
                    self.total_successes += 1
                    return result, updated

                except Exception as exc:
                    reason = classify_failure(exc)
                    self.total_failures += 1
                    print_warn(
                        f"回退模型 '{fallback_model}' 失败: "
                        f"{reason.value} -- {exc}"
                    )
                    # 单个回退模型失败不立即终止, 继续尝试回退链后续模型。
                    continue

        raise RuntimeError(
            "所有配置与回退模型均已耗尽。"
            f"已尝试 {len(profiles_tried)} 个配置，"
            f"{len(self.fallback_models)} 个回退模型。"
        )

    def _run_attempt(
        self,
        api_client: Anthropic,
        model: str,
        system: str,
        messages: list[dict],
        tools: list[dict],
    ) -> tuple[Any, list[dict]]:
        """Layer 3: 标准工具调用循环.

        运行 s01/s02 中的 while True + stop_reason 模式.
        end_turn 时返回 (final_response, updated_messages).
        任何 API 异常都向外层传播.
        """
        # 使用副本确保调用方可控地接收“成功后的完整消息历史”。
        current_messages = list(messages)
        iteration = 0

        # 这是标准 agent 运行环:
        # assistant 可能先请求 tool_use, 再根据 tool_result 继续推理,
        # 直到 stop_reason=end_turn。
        while iteration < self.max_iterations:
            iteration += 1

            # 一次真实模型调用, 可能产出 text 或 tool_use 块。
            response = api_client.messages.create(
                model=model,
                max_tokens=8096,
                system=system,
                tools=tools,
                messages=current_messages,
            )
            # 全量记录请求与响应, 便于排障和教学回放。
            logtool.log_api_interaction(
                model=model,
                system=system,
                messages=current_messages,
                tools=tools,
                response=response,
                logger=logger,
            )

            # 兼容性处理：将对象转为字典列表
            assistant_content = []
            for block in response.content:
                if block.type == "text":
                    assistant_content.append({"type": "text", "text": block.text})
                elif block.type == "tool_use":
                    # tool_use 需要保留 id/name/input,
                    # 以便下一条 user(tool_result)正确回填。
                    assistant_content.append({
                        "type": "tool_use",
                        "id": block.id,
                        "name": block.name,
                        "input": block.input,
                    })
            current_messages.append({
                "role": "assistant",
                "content": assistant_content,
            })

            if response.stop_reason == "end_turn":
                # 模型确认本轮结束, 将完整历史返回上层。
                return response, current_messages

            elif response.stop_reason == "tool_use":
                # 模型请求工具: 串行执行所有 tool_use, 收集结果后回喂。
                tool_results = []
                for block in response.content:
                    if block.type != "tool_use":
                        continue
                    result = process_tool_call(block.name, block.input)
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result,
                    })
                current_messages.append({
                    "role": "user",
                    "content": tool_results,
                })
                # 继续下一轮, 让模型消费 tool_result。
                continue

            else:
                # 兜底策略: 对未知 stop_reason(如 max_tokens)按“本轮结束”处理,
                # 避免陷入不可预期分支。
                return response, current_messages

        raise RuntimeError(
            # 防止 tool_use 循环无界增长导致资源耗尽。
            f"Tool-use loop exceeded {self.max_iterations} iterations"
        )

    def get_stats(self) -> dict[str, Any]:
        return {
            "total_attempts": self.total_attempts,
            "total_successes": self.total_successes,
            "total_failures": self.total_failures,
            "total_compactions": self.total_compactions,
            "total_rotations": self.total_rotations,
            "max_iterations": self.max_iterations,
        }


# ---------------------------------------------------------------------------
# 8. REPL 命令
# ---------------------------------------------------------------------------


def handle_repl_command(
    cmd: str,
    profile_manager: ProfileManager,
    runner: ResilienceRunner,
    sim_failure: SimulatedFailure,
) -> bool:
    """处理 REPL 命令. 返回 True 表示命令已处理."""
    parts = cmd.strip().split(maxsplit=1)
    command = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if command == "/profiles":
        profiles = profile_manager.list_profiles()
        print_info("  Profiles:")
        for p in profiles:
            status_color = GREEN if p["status"] == "available" else YELLOW
            print_info(
                f"    {p['name']:16s} "
                f"{status_color}{p['status']:20s}{RESET} "
                f"last_good={p['last_good']}"
                + (f"  failure={p['failure_reason']}" if p["failure_reason"] else "")
            )
        return True

    if command == "/cooldowns":
        now = time.time()
        any_active = False
        print_info("  活跃冷却:")
        for p in profile_manager.profiles:
            remaining = max(0, p.cooldown_until - now)
            if remaining > 0:
                any_active = True
                print_info(
                    f"    {p.name}: 剩余 {remaining:.0f}s "
                    f"(原因: {p.failure_reason or 'unknown'})"
                )
        if not any_active:
            print_info("    无活跃冷却。")
        return True

    if command == "/simulate-failure":
        if not arg:
            valid = ", ".join(SimulatedFailure.TEMPLATES.keys())
            print_info(f"  用法: /simulate-failure <reason>")
            print_info(f"  可选原因: {valid}")
            if sim_failure.is_armed:
                print_info(f"  当前已装载: {sim_failure.pending_reason}")
            return True
        result = sim_failure.arm(arg)
        print_resilience(result)
        return True

    if command == "/fallback":
        if runner.fallback_models:
            print_info("  回退模型链:")
            for i, model in enumerate(runner.fallback_models, 1):
                print_info(f"    {i}. {model}")
        else:
            print_info("  未配置回退模型。")
        print_info(f"  主模型: {runner.model_id}")
        return True

    if command == "/stats":
        stats = runner.get_stats()
        print_info("  弹性统计:")
        print_info(f"    尝试次数:    {stats['total_attempts']}")
        print_info(f"    成功次数:    {stats['total_successes']}")
        print_info(f"    失败次数:    {stats['total_failures']}")
        print_info(f"    压缩次数:    {stats['total_compactions']}")
        print_info(f"    轮转次数:    {stats['total_rotations']}")
        print_info(f"    最大迭代:    {stats['max_iterations']}")
        return True

    if command == "/context":
        # Display is handled via guard; we don't have messages here, so
        # this is a no-op hint. The actual context display is in the main loop.
        return False

    if command == "/help":
        print_info("  命令:")
        print_info("    /profiles               显示全部配置及状态")
        print_info("    /cooldowns              显示活跃冷却")
        print_info("    /simulate-failure <r>   为下一次调用装载模拟失败")
        print_info("    /fallback               显示回退模型链")
        print_info("    /stats                  显示弹性统计")
        print_info("    /help                   显示帮助")
        print_info("    quit / exit             退出 REPL")
        return True

    return False


# ---------------------------------------------------------------------------
# 9. Agent 循环 + REPL
# ---------------------------------------------------------------------------


def agent_loop() -> None:
    """带弹性运行器的主 agent 循环."""

    api_key = os.getenv("ANTHROPIC_API_KEY", "")
    base_url = os.getenv("ANTHROPIC_BASE_URL") or None

    # 创建演示配置。生产环境下每个配置应使用不同的 key。
    # 这里为了演示自包含，三个配置复用同一个 key。
    profiles = [
        AuthProfile(
            name="main-key",
            provider="anthropic",
            api_key=api_key,
        ),
        AuthProfile(
            name="backup-key",
            provider="anthropic",
            api_key=api_key,
        ),
        AuthProfile(
            name="emergency-key",
            provider="anthropic",
            api_key=api_key,
        ),
    ]

    profile_manager = ProfileManager(profiles)
    sim_failure = SimulatedFailure()
    guard = ContextGuard()

    # 回退模型：当主模型失败时，尝试更小/更便宜的模型
    fallback_models = [
        "claude-haiku-4-20250514",
    ]

    runner = ResilienceRunner(
        profile_manager=profile_manager,
        model_id=MODEL_ID,
        fallback_models=fallback_models,
        context_guard=guard,
        simulated_failure=sim_failure,
    )

    messages: list[dict] = []

    print_info("=" * 64)
    print_info("  claw0  |  第09节: 弹性")
    print_info(f"  模型: {MODEL_ID}")
    print_info(f"  配置: {', '.join(p.name for p in profiles)}")
    print_info(f"  回退: {', '.join(fallback_models) or 'none'}")
    print_info(f"  工具: {', '.join(TOOL_HANDLERS.keys())}")
    print_info("  命令:")
    print_info("    /profiles               显示全部配置")
    print_info("    /cooldowns              显示活跃冷却")
    print_info("    /simulate-failure <r>   装载模拟失败")
    print_info("    /fallback               显示回退链")
    print_info("    /stats                  弹性统计")
    print_info("    /help                   全部命令")
    print_info("  输入 'quit' 或 'exit' 退出。")
    print_info("=" * 64)
    print()

    while True:
        try:
            user_input = input(colored_prompt()).strip()
        except (KeyboardInterrupt, EOFError):
            print(f"\n{DIM}再见。{RESET}")
            break

        if not user_input:
            continue

        if user_input.lower() in ("quit", "exit"):
            print(f"{DIM}再见。{RESET}")
            break

        # REPL 命令
        if user_input.startswith("/"):
            if handle_repl_command(
                user_input, profile_manager, runner, sim_failure
            ):
                continue
            print_info(f"  未知命令: {user_input}")
            continue

        # 追加用户消息
        messages.append({"role": "user", "content": user_input})

        # 通过三层重试洋葱执行
        try:
            response, messages = runner.run(
                system=SYSTEM_PROMPT,
                messages=messages,
                tools=TOOLS,
            )

            # 提取并打印助手文本
            assistant_text = ""
            for block in response.content:
                if hasattr(block, "text"):
                    assistant_text += block.text
            if assistant_text:
                print_assistant(assistant_text)

        except RuntimeError as exc:
            print_error(str(exc))
            # 回滚失败的用户消息
            while messages and messages[-1]["role"] != "user":
                messages.pop()
            if messages:
                messages.pop()

        except Exception as exc:
            print(f"\n{YELLOW}意外错误: {exc}{RESET}\n")
            while messages and messages[-1]["role"] != "user":
                messages.pop()
            if messages:
                messages.pop()


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------

def main() -> None:
    if not os.getenv("ANTHROPIC_API_KEY"):
        print(f"{YELLOW}错误: 未设置 ANTHROPIC_API_KEY。{RESET}")
        print(f"{DIM}将 .env.example 复制为 .env 并填入你的 key。{RESET}")
        sys.exit(1)

    agent_loop()


if __name__ == "__main__":
    main()
