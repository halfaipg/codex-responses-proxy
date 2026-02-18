import time
import logging
import requests
from typing import Dict, Any, Optional, List

from ..utils import json_dumps, json_loads

logger = logging.getLogger(__name__)

# Tool names that the Codex CLI binary maps to local_shell_call
SHELL_TOOL_NAMES = frozenset({
    "shell", "container.exec", "shell_command", "exec_command",
})

# Argument key names models use for the shell command
_CMD_KEYS = ("command", "cmd", "args")


def _extract_command(arguments: str) -> list:
    """Parse tool call arguments JSON and extract the shell command as a list."""
    args = json_loads(arguments)
    # Models use different key names for the command
    cmd = None
    for key in _CMD_KEYS:
        cmd = args.get(key)
        if cmd:
            break
    if not cmd:
        return ["echo", "no command found in arguments"]
    if isinstance(cmd, str):
        return ["bash", "-lc", cmd]
    if isinstance(cmd, list):
        return ["bash", "-lc", cmd[0]] if len(cmd) == 1 else cmd
    return ["echo", "unexpected command type"]


class ZAIStreamHandler:
    """Translates Chat Completions SSE stream to Codex Responses API events."""

    def __init__(
        self,
        handler: Any,
        model: str,
        created_ts: int,
        request_metadata: Optional[Dict[str, Any]] = None,
    ):
        self.handler = handler
        self.model = model
        self.created_ts = created_ts
        self.request_metadata = request_metadata or {}
        self.resp_id = f"resp_{created_ts}"
        self.seq_num = 0

        self.full_content = ""
        self.message: Optional[Dict[str, Any]] = None
        self.message_idx: int = -1
        self.idx: int = 0

        self.tool_calls: Dict[int, Dict[str, Any]] = {}

    def _send_event(self, evt_type: str, data: Dict[str, Any]) -> None:
        self.seq_num += 1
        event = {
            "id": f"evt_{int(time.time() * 1000)}_{self.seq_num}",
            "object": "response.event",
            "type": evt_type,
            "created_at": int(time.time()),
            "sequence_number": self.seq_num,
            **data,
        }
        payload = (
            b"event: " + evt_type.encode() + b"\ndata: " + json_dumps(event) + b"\n\n"
        )
        self.handler.wfile.write(payload)
        self.handler.wfile.flush()

    def process_stream(self, resp: requests.Response) -> None:
        response_obj = {
            "id": self.resp_id,
            "object": "response",
            "created_at": self.created_ts,
            "model": self.model,
            "status": "in_progress",
            "temperature": self.request_metadata.get("temperature", 1.0),
            "top_p": self.request_metadata.get("top_p", 1.0),
            "tool_choice": self.request_metadata.get("tool_choice", "auto"),
            "tools": self.request_metadata.get("tools", []),
            "parallel_tool_calls": True,
            "store": self.request_metadata.get("store", True),
            "metadata": self.request_metadata.get("metadata", {}),
            "output": [],
        }

        self._send_event("response.created", {"response": response_obj})

        try:
            for line in resp.iter_lines():
                if not line or not line.startswith(b"data: "):
                    continue
                if line == b"data: [DONE]":
                    break
                self._handle_line(line[6:])
        except Exception as e:
            logger.error(f"Stream processing error: {e}")
        finally:
            self._finalize(response_obj)

    def _handle_line(self, json_data: bytes) -> None:
        try:
            data = json_loads(json_data)
            choices = data.get("choices", [])
            if not choices:
                return
            delta = choices[0].get("delta", {})

            # 1. Tool Calls
            if "tool_calls" in delta:
                for tc_delta in delta["tool_calls"]:
                    self._handle_tool_delta(tc_delta)

            # 2. Content (assistant text)
            content = delta.get("content", "")
            if content:
                self._handle_content(content)

        except Exception as e:
            logger.debug(f"Failed to parse stream line: {e}")

    def _handle_tool_delta(self, tc_delta: Dict[str, Any]) -> None:
        idx = tc_delta.get("index", 0)
        fn_delta = tc_delta.get("function", {})

        if idx not in self.tool_calls:
            # New tool call
            output_idx = self.idx
            self.idx += 1
            call_id = tc_delta.get("id") or f"call_{int(time.time() * 1000)}_{output_idx}"
            name = fn_delta.get("name", "")
            is_shell = name in SHELL_TOOL_NAMES

            tool_call = {
                "id": call_id,
                "type": "local_shell_call" if is_shell else "function_call",
                "status": "in_progress",
                "name": name,
                "arguments": "",
                "call_id": call_id,
                "_is_shell": is_shell,
            }
            self.tool_calls[idx] = {"item": tool_call, "index": output_idx}

            # Non-shell calls stream incrementally; shell calls are buffered
            if not is_shell:
                self._send_event(
                    "response.output_item.added",
                    {
                        "response_id": self.resp_id,
                        "output_index": output_idx,
                        "item": {k: v for k, v in tool_call.items() if not k.startswith("_")},
                    },
                )
        else:
            tc = self.tool_calls[idx]["item"]
            if "name" in fn_delta:
                tc["name"] += fn_delta["name"]
                if not tc.get("_is_shell") and tc["name"] in SHELL_TOOL_NAMES:
                    tc["_is_shell"] = True
                    tc["type"] = "local_shell_call"

        # Accumulate arguments
        tc = self.tool_calls[idx]["item"]
        if "arguments" in fn_delta:
            args_part = fn_delta["arguments"]
            if isinstance(args_part, dict):
                raw = json_dumps(args_part)
                args_part = raw.decode("utf-8") if isinstance(raw, bytes) else raw
            tc["arguments"] += args_part

            # Stream argument deltas for non-shell calls only
            if not tc.get("_is_shell"):
                self._send_event(
                    "response.function_call_arguments.delta",
                    {
                        "response_id": self.resp_id,
                        "item_id": tc["id"],
                        "output_index": self.tool_calls[idx]["index"],
                        "delta": args_part,
                    },
                )

    def _handle_content(self, content: str) -> None:
        self.full_content += content
        if self.message is None:
            self._init_message()

        self._send_event(
            "response.output_text.delta",
            {
                "response_id": self.resp_id,
                "item_id": self.item_id,
                "output_index": self.message_idx,
                "content_index": 0,
                "delta": content,
            },
        )
        if self.message:
            self.message["content"][0]["text"] = self.full_content

    def _init_message(self) -> None:
        self.message_idx = self.idx
        self.idx += 1
        self.item_id = f"msg_{int(time.time() * 1000)}_{self.message_idx}"
        self.message = {
            "id": self.item_id,
            "type": "message",
            "role": "assistant",
            "status": "in_progress",
            "content": [{"type": "output_text", "text": ""}],
        }
        self._send_event(
            "response.output_item.added",
            {
                "response_id": self.resp_id,
                "output_index": self.message_idx,
                "item": self.message,
            },
        )

    def _finalize(self, response_obj: Dict[str, Any]) -> None:
        items_to_close = []
        if self.message:
            items_to_close.append((self.message_idx, self.message))
        for tc_data in self.tool_calls.values():
            items_to_close.append((tc_data["index"], tc_data["item"]))
        items_to_close.sort(key=lambda x: x[0])

        final_output = []
        for out_idx, item in items_to_close:
            item["status"] = "completed"
            is_shell = item.pop("_is_shell", False)

            if item.get("type") == "function_call":
                self._send_event(
                    "response.function_call_arguments.done",
                    {
                        "response_id": self.resp_id,
                        "item_id": item["id"],
                        "output_index": out_idx,
                        "arguments": item.get("arguments", ""),
                    },
                )

            elif item.get("type") == "local_shell_call":
                try:
                    item["action"] = {"type": "exec", "command": _extract_command(item["arguments"])}
                except Exception as e:
                    logger.error(f"Shell arg parse failed: {e}")
                    item["action"] = {"type": "exec", "command": ["echo", "parse error"]}

                item.pop("arguments", None)
                item.pop("name", None)

                self._send_event(
                    "response.output_item.added",
                    {
                        "response_id": self.resp_id,
                        "output_index": out_idx,
                        "item": item,
                    },
                )

            self._send_event(
                "response.output_item.done",
                {"response_id": self.resp_id, "output_index": out_idx, "item": item},
            )
            final_output.append(item)

        response_obj.update({
            "status": "completed",
            "completed_at": int(time.time()),
            "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
            "output": final_output,
        })
        self._send_event("response.completed", {"response": response_obj})


def stream_responses_loop(
    resp: requests.Response,
    handler: Any,
    model: str,
    created_ts: int,
    request_metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """Entry point — translates a Chat Completions stream to Codex Responses API."""
    ZAIStreamHandler(handler, model, created_ts, request_metadata).process_stream(resp)
