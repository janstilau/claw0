#!/usr/bin/env python3
"""sessions logtool"""

import json
import os
import threading
from datetime import datetime
from typing import Any


class Colors:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    BLACK = "\033[30m"
    RED = "\033[31m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    BLUE = "\033[34m"
    MAGENTA = "\033[35m"
    CYAN = "\033[36m"
    WHITE = "\033[37m"
    ORANGE = "\033[38;5;208m"
    GRAY = "\033[90m"


class Logger:
    def __init__(self, log_dir: str = "logs/sessions"):
        self.log_dir = os.path.join(os.getcwd(), log_dir)
        os.makedirs(self.log_dir, exist_ok=True)
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file = os.path.join(self.log_dir, f"agent_trace_{self.session_id}.jsonl")
        self._lock = threading.Lock()
        print(f"{Colors.GRAY}Logging trace to: {self.log_file}{Colors.RESET}")

    def log_interaction(self, request_data: dict, response_data: dict):
        interaction_log = {
            "timestamp": datetime.now().isoformat(),
            "type": "interaction",
            "request": request_data,
            "response": response_data,
        }
        with self._lock:
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(interaction_log, ensure_ascii=False, indent=2) + "\n,\n")


_logger = None


def get_logger():
    global _logger
    if _logger is None:
        _logger = Logger()
    return _logger


def _dump_content_blocks(content_blocks: Any) -> list:
    dumped: list = []
    for block in content_blocks:
        if hasattr(block, "model_dump"):
            dumped.append(block.model_dump())
        elif isinstance(block, dict):
            dumped.append(block)
        elif hasattr(block, "type"):
            item = {"type": getattr(block, "type", "unknown")}
            if hasattr(block, "text"):
                item["text"] = getattr(block, "text")
            if hasattr(block, "id"):
                item["id"] = getattr(block, "id")
            if hasattr(block, "name"):
                item["name"] = getattr(block, "name")
            if hasattr(block, "input"):
                item["input"] = getattr(block, "input")
            dumped.append(item)
        else:
            dumped.append({"type": "unknown", "raw": str(block)})
    return dumped


def log_api_interaction(
    model: str,
    system: str,
    messages: list[dict],
    response: Any,
    tools: list[dict] | None = None,
    logger: Logger | None = None,
):
    req = {
        "model": model,
        "system": system,
        "messages": messages,
        "tools": tools or [],
    }
    usage = None
    if hasattr(response, "usage") and hasattr(response.usage, "model_dump"):
        usage = response.usage.model_dump()
    res = {
        "stop_reason": getattr(response, "stop_reason", None),
        "content": _dump_content_blocks(getattr(response, "content", [])),
        "usage": usage,
    }
    (logger or get_logger()).log_interaction(req, res)
