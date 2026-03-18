"""
第03节: 会话与上下文保护
"会话是 JSONL 文件。写入时追加, 读取时重放。过大时进行摘要压缩。"

围绕同一 agent 循环的两层机制:

  SessionStore -- JSONL 持久化 (写入时追加, 读取时重放)
  ContextGuard -- 三阶段溢出重试:
    先正常调用 -> 截断工具结果 -> 压缩历史 (50%) -> 失败

    用户输入
        |
    load_session() --> 从 JSONL 重建 messages[]
        |
    guard_api_call() --> 尝试 -> 截断 -> 压缩 -> 抛异常
        |
    save_turn() --> 追加到 JSONL
        |
    打印响应

用法:
    cd claw0
    python zh/s03_sessions.py

需要在 .env 中配置:
    ANTHROPIC_API_KEY=sk-ant-xxxxx
    MODEL_ID=claude-sonnet-4-20250514
"""

# ---------------------------------------------------------------------------
# 导入
# ---------------------------------------------------------------------------
import os
import sys
import json
import uuid
import time
from pathlib import Path
from datetime import datetime, timezone
from typing import Any

from dotenv import load_dotenv
from anthropic import Anthropic
import logtool

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------

load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env", override=True)

MODEL_ID = os.getenv("MODEL_ID", "claude-sonnet-4-20250514")
client = Anthropic(
    api_key=os.getenv("ANTHROPIC_API_KEY"),
    base_url=os.getenv("ANTHROPIC_BASE_URL") or None,
)
logger = logtool.get_logger()

SYSTEM_PROMPT = (
    "你是一个有用的 AI 助手，可以使用工具。\n"
    "请使用工具帮助用户处理文件与时间查询。\n"
    "回答简洁；如果会话里有历史上下文，请加以利用。"
)

WORKSPACE_DIR = Path(__file__).resolve().parent.parent.parent / "workspace"

CONTEXT_SAFE_LIMIT = 180000

MAX_TOOL_OUTPUT = 50000

# ---------------------------------------------------------------------------
# ANSI 颜色
# ---------------------------------------------------------------------------
CYAN = "\033[36m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
RED = "\033[31m"
DIM = "\033[2m"
RESET = "\033[0m"
BOLD = "\033[1m"
MAGENTA = "\033[35m"


def colored_prompt() -> str:
    return f"{CYAN}{BOLD}你 > {RESET}"


def print_assistant(text: str) -> None:
    print(f"\n{GREEN}{BOLD}助手:{RESET} {text}\n")


def print_tool(name: str, detail: str) -> None:
    print(f"  {DIM}[tool: {name}] {detail}{RESET}")


def print_info(text: str) -> None:
    print(f"{DIM}{text}{RESET}")


def print_warn(text: str) -> None:
    print(f"{YELLOW}{text}{RESET}")


def print_session(text: str) -> None:
    print(f"{MAGENTA}{text}{RESET}")


# ---------------------------------------------------------------------------
# 安全路径辅助函数
# ---------------------------------------------------------------------------

def safe_path(raw: str) -> Path:
    """解析路径, 阻止逃逸到 WORKSPACE_DIR 之外。"""
    target = (WORKSPACE_DIR / raw).resolve()
    if not str(target).startswith(str(WORKSPACE_DIR.resolve())):
        raise ValueError(f"路径越界已拦截: {raw}")
    return target


# ---------------------------------------------------------------------------
# SessionStore -- 基于 JSONL 的会话持久化
# ---------------------------------------------------------------------------


class SessionStore:
    """管理 agent 会话的持久化存储。"""

    # 作用: 初始化会话存储根目录与索引加载状态。
    # 效果: 准备好 sessions 目录与内存中的 _index/current_session_id。
    # JSON 文件变化: 仅确保目录存在并读取 sessions.json；不会新增/修改 JSON 内容。
    def __init__(self, agent_id: str = "default"):
        self.agent_id = agent_id
        self.base_dir = WORKSPACE_DIR / ".sessions" / "agents" / agent_id / "sessions"
        self.base_dir.mkdir(parents=True, exist_ok=True)
        # 会话索引文件：保存所有会话的元数据（标签、创建时间、最后活跃时间、消息数）
        #         {
        #   "5389dd18fca9": {
        #     "label": "initial",
        #     "created_at": "2026-03-18T02:40:47.372881+00:00",
        #     "last_active": "2026-03-18T02:44:46.771992+00:00",
        #     "message_count": 21
        #   }
        # }
        self.index_path = self.base_dir.parent / "sessions.json"
        self._index: dict[str, dict] = self._load_index()
        self.current_session_id: str | None = None

    # 作用: 从 sessions.json 载入会话元数据索引。
    # 效果: 返回内存索引字典；文件缺失或损坏时返回空字典。
    # JSON 文件变化: 不会改文件，只读取 sessions.json。
    def _load_index(self) -> dict[str, dict]:
        if self.index_path.exists():
            try:
                return json.loads(self.index_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                return {}
        return {}

    # 作用: 将内存中的 _index 持久化到 sessions.json。
    # 效果: 当前会话元数据（label/last_active/message_count）落盘。
    # JSON 文件变化: 重写 sessions.json 全量内容（漂亮缩进格式）。
    def _save_index(self) -> None:
        self.index_path.write_text(
            json.dumps(self._index, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    # 作用: 计算某个 session_id 对应的 JSONL 文件路径。
    # 效果: 返回路径对象，供创建/读取/追加时复用。
    # JSON 文件变化: 无，纯路径计算。
    def _session_path(self, session_id: str) -> Path:
        return self.base_dir / f"{session_id}.jsonl"

    # 作用: 新建一个会话并注册到索引。
    # 效果: 生成 session_id，创建空的 <session_id>.jsonl，并设置为当前会话。
    # JSON 文件变化: sessions.json 新增一条元数据；对应 jsonl 文件被 touch 创建为空文件。
    def create_session(self, label: str = "") -> str:
        session_id = uuid.uuid4().hex[:12]
        now = datetime.now(timezone.utc).isoformat()
        self._index[session_id] = {
            "label": label,
            "created_at": now,
            "last_active": now,
            "message_count": 0,
        }
        self._save_index()
        self._session_path(session_id).touch()
        self.current_session_id = session_id
        return session_id

    # 作用: 加载某个会话并重建 API messages[]。
    # 效果: 若会话文件存在则切换 current_session_id 并返回重建后的消息历史。
    # JSON 文件变化: 无，仅读取 <session_id>.jsonl。
    def load_session(self, session_id: str) -> list[dict]:
        """从 JSONL 重建 API 格式的 messages[]。"""
        path = self._session_path(session_id)
        if not path.exists():
            return []
        self.current_session_id = session_id
        return self._rebuild_history(path)

    # 作用: 记录一次普通 user/assistant 回合消息。
    # 效果: 向当前会话 JSONL 追加一条记录，并刷新 sessions.json 的活跃时间与计数。
    # JSON 文件变化: 当前 <session_id>.jsonl 追加 1 行；sessions.json 的对应 message_count +1。
    def save_turn(self, role: str, content: Any) -> None:
        if not self.current_session_id:
            return
        self.append_transcript(self.current_session_id, {
            "type": role,
            "content": content,
            "ts": time.time(),
        })

    # 作用: 记录一次工具调用及其返回结果（成对写入）。
    # 效果: 连续追加 tool_use 与 tool_result 两条记录，保持调用链可回放。
    # JSON 文件变化: 当前 <session_id>.jsonl 追加 2 行；sessions.json 的对应 message_count +2。
    def save_tool_result(self, tool_use_id: str, name: str,
                         tool_input: dict, result: str) -> None:
        if not self.current_session_id:
            return
        ts = time.time()
        self.append_transcript(self.current_session_id, {
            "type": "tool_use",
            "tool_use_id": tool_use_id,
            "name": name,
            "input": tool_input,
            "ts": ts,
        })
        self.append_transcript(self.current_session_id, {
            "type": "tool_result",
            "tool_use_id": tool_use_id,
            "content": result,
            "ts": ts,
        })

    # 作用: 向指定会话 JSONL 追加一条 transcript 记录。
    # 效果: 统一封装“追加 + 更新索引计数/活跃时间”的写路径。
    # JSON 文件变化: <session_id>.jsonl 末尾追加 1 行；sessions.json 对应元数据会被重写更新。
    def append_transcript(self, session_id: str, record: dict) -> None:
        path = self._session_path(session_id)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        if session_id in self._index:
            self._index[session_id]["last_active"] = (
                datetime.now(timezone.utc).isoformat()
            )
            self._index[session_id]["message_count"] += 1
            self._save_index()

    # 作用: 将扁平 JSONL 记录重建为 Anthropic API 需要的 messages[] 结构。
    # 效果: 合并 tool_use/tool_result 到正确 role，恢复可继续对话的上下文。
    # JSON 文件变化: 无，仅读取与解析 JSONL，不写回文件。
    def _rebuild_history(self, path: Path) -> list[dict]:
        """
        从 JSONL 行重建 API 格式的消息列表。

        Anthropic API 规则决定了这种重建方式:
          - 消息必须 user/assistant 交替
          - tool_use 块属于 assistant 消息
          - tool_result 块属于 user 消息
        """
        messages: list[dict] = []
        lines = path.read_text(encoding="utf-8").strip().split("\n")

        for line in lines:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue

            rtype = record.get("type")

            if rtype == "user":
                messages.append({
                    "role": "user",
                    "content": record["content"],
                })

            elif rtype == "assistant":
                content = record["content"]
                if isinstance(content, str):
                    content = [{"type": "text", "text": content}]
                messages.append({
                    "role": "assistant",
                    "content": content,
                })

            elif rtype == "tool_use":
                block = {
                    "type": "tool_use",
                    "id": record["tool_use_id"],
                    "name": record["name"],
                    "input": record["input"],
                }
                if messages and messages[-1]["role"] == "assistant":
                    content = messages[-1]["content"]
                    if isinstance(content, list):
                        content.append(block)
                    else:
                        messages[-1]["content"] = [
                            {"type": "text", "text": str(content)},
                            block,
                        ]
                else:
                    messages.append({
                        "role": "assistant",
                        "content": [block],
                    })

            elif rtype == "tool_result":
                result_block = {
                    "type": "tool_result",
                    "tool_use_id": record["tool_use_id"],
                    "content": record["content"],
                }
                # 将连续的 tool_result 合并到同一个 user 消息中
                if (messages and messages[-1]["role"] == "user"
                        and isinstance(messages[-1]["content"], list)
                        and messages[-1]["content"]
                        and isinstance(messages[-1]["content"][0], dict)
                        and messages[-1]["content"][0].get("type") == "tool_result"):
                    messages[-1]["content"].append(result_block)
                else:
                    messages.append({
                        "role": "user",
                        "content": [result_block],
                    })

        return messages

    # 作用: 按 last_active 倒序列出所有会话元数据。
    # 效果: 返回可用于 REPL 展示/切换的 (session_id, meta) 列表。
    # JSON 文件变化: 无，仅使用内存中的 _index（来源于 sessions.json）。
    def list_sessions(self) -> list[tuple[str, dict]]:
        items = list(self._index.items())
        items.sort(key=lambda x: x[1].get("last_active", ""), reverse=True)
        return items


def _serialize_messages_for_summary(messages: list[dict]) -> str:
    """将消息列表扁平化为纯文本, 用于 LLM 摘要。"""
    parts: list[str] = []
    for msg in messages:
        role = msg["role"]
        content = msg.get("content", "")
        if isinstance(content, str):
            parts.append(f"[{role}]: {content}")
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict):
                    btype = block.get("type", "")
                    if btype == "text":
                        parts.append(f"[{role}]: {block['text']}")
                    elif btype == "tool_use":
                        parts.append(
                            f"[{role} called {block.get('name', '?')}]: "
                            f"{json.dumps(block.get('input', {}), ensure_ascii=False)}"
                        )
                    elif btype == "tool_result":
                        rc = block.get("content", "")
                        preview = rc[:500] if isinstance(rc, str) else str(rc)[:500]
                        parts.append(f"[tool_result]: {preview}")
                elif hasattr(block, "text"):
                    parts.append(f"[{role}]: {block.text}")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# ContextGuard -- 上下文溢出保护
# ---------------------------------------------------------------------------
# 三个阶段:
#   1. 截断过大的工具结果 (在换行边界处只保留头部)
#   2. 将旧消息压缩为 LLM 生成的摘要 (固定 50% 比例)
#   3. 仍然溢出则抛出异常
# ---------------------------------------------------------------------------


class ContextGuard:
    """保护 agent 免受上下文窗口溢出。"""

    def __init__(self, max_tokens: int = CONTEXT_SAFE_LIMIT):
        self.max_tokens = max_tokens

    @staticmethod
    def estimate_tokens(text: str) -> int:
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
                    else:
                        if hasattr(block, "text"):
                            total += self.estimate_tokens(block.text)
                        elif hasattr(block, "input"):
                            total += self.estimate_tokens(
                                json.dumps(block.input)
                            )
        return total

# [
#     {"role": "user", "content": "帮我看下日志里报错原因"},
#     {"role": "assistant", "content": [
#         {"type": "tool_use", "id": "toolu_1", "name": "read_file", "input": {"file_path": "huge.log"}}
#     ]},
#     {"role": "user", "content": [
#         {
#             "type": "tool_result",
#             "tool_use_id": "toolu_1",
#             "content": "line1...\nline2...\n...保留前部...\n\n[... truncated (120000 chars total, showing first 21600) ...]"
#         }
#     ]}
# ]
    def truncate_tool_result(self, result: str, max_fraction: float = 0.3) -> str:
        """在换行边界处只保留头部进行截断。"""
        max_chars = int(self.max_tokens * 4 * max_fraction)
        if len(result) <= max_chars:
            return result
        cut = result.rfind("\n", 0, max_chars)
        if cut <= 0:
            cut = max_chars
        head = result[:cut]
        return head + f"\n\n[... truncated ({len(result)} chars total, showing first {len(head)}) ...]"

    def compact_history(self, messages: list[dict],
                        api_client: Anthropic, model: str) -> list[dict]:
        """
        将前 50% 的消息压缩为 LLM 生成的摘要。
        保留最后 N 条消息 (N = max(4, 总数的 20%)) 不变。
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

        # 将前半部分的消息序列化为文本, 在压缩之前, 还专门对原本的 json 格式, 进行了转化
        old_text = _serialize_messages_for_summary(old_messages)

        summary_prompt = (
            "请简洁总结以下对话，"
            "保留关键事实与决策。"
            "只输出摘要，不要前言。\n\n"
            f"{old_text}"
        )
# 其实就是调用了大模型进行压缩. 
        try:
            summary_resp = api_client.messages.create(
                model=model,
                max_tokens=2048,
                system="你是对话摘要助手。请简洁、客观。",
                messages=[{"role": "user", "content": summary_prompt}],
            )
            logtool.log_api_interaction(
                model=model,
                system="你是对话摘要助手。请简洁、客观。",
                messages=[{"role": "user", "content": summary_prompt}],
                response=summary_resp,
                logger=logger,
            )
            summary_text = ""
            for block in summary_resp.content:
                if hasattr(block, "text"):
                    summary_text += block.text

            print_session(
                f"  [压缩] {len(old_messages)} 条消息 -> 摘要 "
                f"({len(summary_text)} 字符)"
            )
        except Exception as exc:
            print_warn(f"  [压缩] 摘要失败 ({exc})，将丢弃旧消息")
            return recent_messages

        compacted = [
            {
                "role": "user",
                "content": "[此前对话摘要]\n" + summary_text,
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "好的，我已掌握此前对话上下文。"}],
            },
        ]
        # 将压缩后的摘要与后半部分消息合并
        compacted.extend(recent_messages)
        return compacted

    def _truncate_large_tool_results(self, messages: list[dict]) -> list[dict]:
        """遍历消息列表, 截断过大的 tool_result 块。"""
        result = []
        for msg in messages:
            content = msg.get("content", "")
            if isinstance(content, list):
                new_blocks = []
                for block in content:
                    if (isinstance(block, dict)
                            and block.get("type") == "tool_result"
                            and isinstance(block.get("content"), str)):
                        block = dict(block)
                        block["content"] = self.truncate_tool_result(
                            block["content"]
                        )
                    new_blocks.append(block)
                result.append({"role": msg["role"], "content": new_blocks})
            else:
                result.append(msg)
        return result

    def guard_api_call(
        self,
        api_client: Anthropic,
        model: str,
        system: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        max_retries: int = 2,
    ) -> Any:
        """
        三阶段重试:
          第0次尝试: 正常调用
          第1次尝试: 截断过大的工具结果
          第2次尝试: 通过 LLM 摘要压缩历史
        """
        current_messages = messages

        for attempt in range(max_retries + 1):
            try:
                kwargs: dict[str, Any] = {
                    "model": model,
                    "max_tokens": 8096,
                    "system": system,
                    "messages": current_messages,
                }
                if tools:
                    kwargs["tools"] = tools
                    
                    # 真正的大模型调用, 在 guard 只能够触发的. 
                result = api_client.messages.create(**kwargs)
                logtool.log_api_interaction(
                    model=kwargs["model"],
                    system=kwargs["system"],
                    messages=kwargs["messages"],
                    tools=kwargs.get("tools"),
                    response=result,
                    logger=logger,
                )
                if current_messages is not messages:
                    messages.clear()
                    messages.extend(current_messages)
                return result
            # 先是正常的请求, 失败了之后, 才会触发压缩
            # 然后再带着“处理后的 messages”重试下一轮请求。 
            except Exception as exc:
                error_str = str(exc).lower()
                is_overflow = ("context" in error_str or "token" in error_str)

                if not is_overflow or attempt >= max_retries:
                    raise

                if attempt == 0:
                    print_warn(
                        "  [guard] Context overflow detected, "
                        "truncating large tool results..."
                    )
                    current_messages = self._truncate_large_tool_results(
                        current_messages
                    )
                elif attempt == 1:
                    print_warn(
                        "  [guard] Still overflowing, "
                        "compacting conversation history..."
                    )
                    current_messages = self.compact_history(
                        current_messages, api_client, model
                    )

        raise RuntimeError("guard_api_call: exhausted retries")


# ---------------------------------------------------------------------------
# 工具实现
# ---------------------------------------------------------------------------


def tool_read_file(file_path: str) -> str:
    print_tool("read_file", file_path)
    try:
        target = safe_path(file_path)
        if not target.exists():
            return f"错误: 文件不存在: {file_path}"
        if not target.is_file():
            return f"错误: 不是文件: {file_path}"
        content = target.read_text(encoding="utf-8")
        if len(content) > MAX_TOOL_OUTPUT:
            return content[:MAX_TOOL_OUTPUT] + f"\n... [已截断，总计 {len(content)} 字符]"
        return content
    except ValueError as exc:
        return str(exc)
    except Exception as exc:
        return f"错误: {exc}"


def tool_list_directory(directory: str = ".") -> str:
    print_tool("list_directory", directory)
    try:
        target = safe_path(directory)
        if not target.exists():
            return f"错误: 目录不存在: {directory}"
        if not target.is_dir():
            return f"错误: 不是目录: {directory}"
        entries = sorted(target.iterdir())
        lines = []
        for entry in entries:
            prefix = "[dir]  " if entry.is_dir() else "[file] "
            lines.append(prefix + entry.name)
        return "\n".join(lines) if lines else "[空目录]"
    except ValueError as exc:
        return str(exc)
    except Exception as exc:
        return f"错误: {exc}"


def tool_get_current_time() -> str:
    print_tool("get_current_time", "")
    now = datetime.now(timezone.utc)
    return now.strftime("%Y-%m-%d %H:%M:%S UTC")


# ---------------------------------------------------------------------------
# 工具 schema + 分发表
# ---------------------------------------------------------------------------

TOOLS = [
    {
        "name": "read_file",
        "description": "Read the contents of a file under the workspace directory.",
        "input_schema": {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Path relative to workspace directory.",
                },
            },
            "required": ["file_path"],
        },
    },
    {
        "name": "list_directory",
        "description": "List files and subdirectories in a directory under workspace.",
        "input_schema": {
            "type": "object",
            "properties": {
                "directory": {
                    "type": "string",
                    "description": "Path relative to workspace directory. Default is root.",
                },
            },
            "required": [],
        },
    },
    {
        "name": "get_current_time",
        "description": "Get the current date and time in UTC.",
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
]

TOOL_HANDLERS: dict[str, Any] = {
    "read_file": tool_read_file,
    "list_directory": tool_list_directory,
    "get_current_time": tool_get_current_time,
}


def process_tool_call(tool_name: str, tool_input: dict) -> str:
    handler = TOOL_HANDLERS.get(tool_name)
    if handler is None:
        return f"错误: 未知工具 '{tool_name}'"
    try:
        return handler(**tool_input)
    except TypeError as exc:
        return f"错误: {tool_name} 参数无效: {exc}"
    except Exception as exc:
        return f"错误: {tool_name} 执行失败: {exc}"


# ---------------------------------------------------------------------------
# REPL 命令
# ---------------------------------------------------------------------------

def handle_repl_command(
    command: str,
    store: SessionStore,
    guard: ContextGuard,
    messages: list[dict],
) -> tuple[bool, list[dict]]:
    """
    处理以 / 开头的命令。
    返回 (是否已处理, messages)。
    """
    parts = command.strip().split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1] if len(parts) > 1 else ""

    if cmd == "/new":
        label = arg or ""
        sid = store.create_session(label)
        print_session(f"  已创建新会话: {sid}" + (f" ({label})" if label else ""))
        return True, []

    elif cmd == "/list":
        sessions = store.list_sessions()
        if not sessions:
            print_info("  未找到会话。")
            return True, messages

        print_info("  会话列表:")
        for sid, meta in sessions:
            active = " <-- 当前" if sid == store.current_session_id else ""
            label = meta.get("label", "")
            label_str = f" ({label})" if label else ""
            count = meta.get("message_count", 0)
            last = meta.get("last_active", "?")[:19]
            print_info(
                f"    {sid}{label_str}  "
                f"消息={count}  最近={last}{active}"
            )
        return True, messages

    elif cmd == "/switch":
        if not arg:
            print_warn("  用法: /switch <session_id>")
            return True, messages
        target_id = arg.strip()
        matched = [
            sid for sid in store._index if sid.startswith(target_id)
        ]
        if len(matched) == 0:
            print_warn(f"  未找到会话: {target_id}")
            return True, messages
        if len(matched) > 1:
            print_warn(f"  前缀不唯一，匹配到: {', '.join(matched)}")
            return True, messages
        # 在这里, 将内存中的消息列表, 变为从 store 里面, 读取到的消息列表 .
        sid = matched[0]
        new_messages = store.load_session(sid)
        print_session(f"  已切换到会话: {sid} ({len(new_messages)} 条消息)")
        return True, new_messages

    elif cmd == "/context":
        estimated = guard.estimate_messages_tokens(messages)
        pct = (estimated / guard.max_tokens) * 100
        bar_len = 30
        filled = int(bar_len * min(pct, 100) / 100)
        bar = "#" * filled + "-" * (bar_len - filled)
        color = GREEN if pct < 50 else (YELLOW if pct < 80 else RED)
        print_info(f"  上下文使用: ~{estimated:,} / {guard.max_tokens:,} tokens")
        print(f"  {color}[{bar}] {pct:.1f}%{RESET}")
        print_info(f"  消息数: {len(messages)}")
        return True, messages

    elif cmd == "/compact":
        if len(messages) <= 4:
            print_info("  消息太少，无法压缩 (需要 > 4 条)。")
            return True, messages
        print_session("  正在压缩历史...")
        new_messages = guard.compact_history(messages, client, MODEL_ID)
        print_session(f"  {len(messages)} -> {len(new_messages)} 条消息")
        return True, new_messages

    elif cmd == "/help":
        print_info("  命令:")
        print_info("    /new [label]       创建新会话")
        print_info("    /list              列出所有会话")
        print_info("    /switch <id>       切换会话 (支持前缀匹配)")
        print_info("    /context           显示上下文 token 使用情况")
        print_info("    /compact           手动压缩会话历史")
        print_info("    /help              显示本帮助")
        print_info("    quit / exit        退出 REPL")
        return True, messages

    return False, messages


# ---------------------------------------------------------------------------
# 核心: Agent 循环
# ---------------------------------------------------------------------------
# 与 s01/s02 相同的 while True 循环, 加入了 SessionStore + ContextGuard。
# ---------------------------------------------------------------------------


def agent_loop() -> None:
    """带会话持久化和上下文保护的主 agent 循环。"""

    store = SessionStore(agent_id="claw0")
    guard = ContextGuard()

    # 恢复最近的会话或创建新会话
    sessions = store.list_sessions()
    if sessions:
        sid = sessions[0][0]
        messages = store.load_session(sid)
        print_session(f"  已恢复会话: {sid} ({len(messages)} 条消息)")
    else:
        sid = store.create_session("initial")
        messages = []
        print_session(f"  已创建初始会话: {sid}")

    print_info("=" * 60)
    print_info("  claw0  |  第03节: 会话与上下文保护")
    print_info(f"  模型: {MODEL_ID}")
    print_info(f"  会话: {store.current_session_id}")
    print_info(f"  工具: {', '.join(TOOL_HANDLERS.keys())}")
    print_info("  输入 /help 查看命令，quit/exit 退出。")
    print_info("=" * 60)
    print()

    while True:
        # --- 获取用户输入 ---
        try:
            user_input = input(colored_prompt()).strip()
        except (KeyboardInterrupt, EOFError):
            print(f"\n{DIM}再见.{RESET}")
            break

        if not user_input:
            continue

        if user_input.lower() in ("quit", "exit"):
            print(f"{DIM}再见.{RESET}")
            break

        # --- REPL 命令 ---
        if user_input.startswith("/"):
            handled, messages = handle_repl_command(
                user_input, store, guard, messages
            )
            if handled:
                continue

        # --- 追加用户消息 ---
        messages.append({
            "role": "user",
            "content": user_input,
        })
        store.save_turn("user", user_input)

        # --- 内层循环: 工具调用链 ---
        while True:
            try:
                response = guard.guard_api_call(
                    api_client=client,
                    model=MODEL_ID,
                    system=SYSTEM_PROMPT,
                    messages=messages,
                    tools=TOOLS,
                )
            except Exception as exc:
                print(f"\n{YELLOW}API 错误: {exc}{RESET}\n")
                while messages and messages[-1]["role"] != "user":
                    messages.pop()
                if messages:
                    messages.pop()
                break

            # 兼容性处理：将对象转为字典列表
            serialized_content = []
            for block in response.content:
                if block.type == "text":
                    serialized_content.append({"type": "text", "text": block.text})
                elif block.type == "tool_use":
                    serialized_content.append({
                        "type": "tool_use",
                        "id": block.id,
                        "name": block.name,
                        "input": block.input,
                    })
            
            # 追加 assistant 回复到历史 (使用序列化后的字典)
            messages.append({
                "role": "assistant",
                "content": serialized_content,
            })
            
            store.save_turn("assistant", serialized_content)

            if response.stop_reason == "end_turn":
                assistant_text = ""
                for block in response.content:
                    if hasattr(block, "text"):
                        assistant_text += block.text
                if assistant_text:
                    print_assistant(assistant_text)
                break

            elif response.stop_reason == "tool_use":
                tool_results = []
                for block in response.content:
                    if block.type != "tool_use":
                        continue
                    result = process_tool_call(block.name, block.input)
                    store.save_tool_result(
                        block.id, block.name, block.input, result
                    )
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result,
                    })

                messages.append({
                    "role": "user",
                    "content": tool_results,
                })
                continue

            else:
                print_info(f"[stop_reason={response.stop_reason}]")
                assistant_text = ""
                for block in response.content:
                    if hasattr(block, "text"):
                        assistant_text += block.text
                if assistant_text:
                    print_assistant(assistant_text)
                break


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------

def main() -> None:
    if not os.getenv("ANTHROPIC_API_KEY"):
        print(f"{YELLOW}错误: 未设置 ANTHROPIC_API_KEY.{RESET}")
        print(f"{DIM}将 .env.example 复制为 .env 并填入你的 key.{RESET}")
        sys.exit(1)

    agent_loop()


if __name__ == "__main__":
    main()
