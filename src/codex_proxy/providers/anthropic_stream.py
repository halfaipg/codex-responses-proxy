import time
import logging
import requests
from typing import Dict, Any, Optional, List

from ..utils import json_dumps, json_loads

logger = logging.getLogger(__name__)


class AnthropicStreamHandler:
    """Maps Anthropic SSE stream to Codex Responses API events."""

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
        self.output_items: List[Dict[str, Any]] = []
        self.final_usage: Optional[Dict[str, Any]] = None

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

        # Track active content blocks by index
        active_blocks: Dict[int, Dict[str, Any]] = {}

        try:
            for line in resp.iter_lines():
                if not line:
                    continue

                line_str = line.decode("utf-8", errors="replace").strip()

                # Parse event type
                if line_str.startswith("event: "):
                    current_event = line_str[7:]
                    continue

                if not line_str.startswith("data: "):
                    continue

                try:
                    data = json_loads(line_str[6:].encode())
                except Exception:
                    continue

                evt_type = data.get("type", "")

                if evt_type == "message_start":
                    msg = data.get("message", {})
                    usage = msg.get("usage", {})
                    self.final_usage = {
                        "input_tokens": usage.get("input_tokens", 0),
                        "output_tokens": usage.get("output_tokens", 0),
                        "total_tokens": usage.get("input_tokens", 0)
                        + usage.get("output_tokens", 0),
                    }

                elif evt_type == "content_block_start":
                    block_idx = data.get("index", 0)
                    block = data.get("content_block", {})
                    block_type = block.get("type", "")

                    if block_type == "text":
                        # Start a text message item
                        if self.message is None:
                            self._init_message()
                        active_blocks[block_idx] = {"type": "text"}

                    elif block_type == "tool_use":
                        # Start a tool call item
                        out_idx = self.idx
                        self.idx += 1
                        call_id = block.get("id", f"call_{int(time.time() * 1000)}_{out_idx}")
                        tool_item = {
                            "id": call_id,
                            "type": "function_call",
                            "status": "in_progress",
                            "name": block.get("name", ""),
                            "arguments": "",
                            "call_id": call_id,
                        }
                        self.tool_calls[block_idx] = {
                            "item": tool_item,
                            "index": out_idx,
                        }
                        active_blocks[block_idx] = {"type": "tool_use"}

                        self._send_event(
                            "response.output_item.added",
                            {
                                "response_id": self.resp_id,
                                "output_index": out_idx,
                                "item": tool_item,
                            },
                        )

                elif evt_type == "content_block_delta":
                    block_idx = data.get("index", 0)
                    delta = data.get("delta", {})
                    delta_type = delta.get("type", "")

                    if delta_type == "text_delta":
                        text = delta.get("text", "")
                        if text:
                            self.full_content += text
                            if self.message is None:
                                self._init_message()
                            self.message["content"][0]["text"] = self.full_content
                            self._send_event(
                                "response.output_text.delta",
                                {
                                    "response_id": self.resp_id,
                                    "item_id": self.item_id,
                                    "output_index": self.message_idx,
                                    "content_index": 0,
                                    "delta": text,
                                },
                            )

                    elif delta_type == "input_json_delta":
                        partial = delta.get("partial_json", "")
                        if partial and block_idx in self.tool_calls:
                            self.tool_calls[block_idx]["item"]["arguments"] += partial

                elif evt_type == "message_delta":
                    delta = data.get("delta", {})
                    usage = data.get("usage", {})
                    if usage:
                        out_tokens = usage.get("output_tokens", 0)
                        if self.final_usage:
                            self.final_usage["output_tokens"] = out_tokens
                            self.final_usage["total_tokens"] = (
                                self.final_usage["input_tokens"] + out_tokens
                            )

                elif evt_type == "message_stop":
                    break

        except Exception as e:
            logger.error(f"Error in Anthropic stream processing: {e}")
        finally:
            self._finalize(response_obj)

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

            if item.get("type") == "function_call":
                if item["name"] in ("shell", "container.exec", "shell_command"):
                    item["type"] = "local_shell_call"
                    try:
                        args = json_loads(item["arguments"])
                        item["action"] = {
                            "type": "exec",
                            "command": args.get("command", []),
                        }
                    except (ValueError, TypeError, KeyError):
                        pass

            self._send_event(
                "response.output_item.done",
                {"response_id": self.resp_id, "output_index": out_idx, "item": item},
            )
            final_output.append(item)

        response_obj.update(
            {
                "status": "completed",
                "completed_at": int(time.time()),
                "usage": self.final_usage
                or {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
                "output": final_output,
            }
        )

        self._send_event("response.completed", {"response": response_obj})


def stream_responses_loop(
    resp: requests.Response,
    handler: Any,
    model: str,
    created_ts: int,
    request_metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """Wrapper function matching the existing provider interface."""
    stream_handler = AnthropicStreamHandler(handler, model, created_ts, request_metadata)
    stream_handler.process_stream(resp)
