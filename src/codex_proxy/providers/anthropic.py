import json
import time
import logging
import requests
from typing import Dict, Any, List

from .base import BaseProvider
from ..utils import create_session, json_loads, json_dumps
from ..config import config
from .anthropic_stream import stream_responses_loop

logger = logging.getLogger(__name__)

ANTHROPIC_API_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"


class AnthropicProvider(BaseProvider):
    """Provider for Anthropic Claude models."""

    def __init__(self):
        self.session = create_session()

    def handle_request(self, data: Dict[str, Any], handler: Any) -> None:
        payload = self._prepare_payload(data)
        self._execute_request(payload, data, handler)

    def _prepare_payload(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Convert OpenAI-style messages to Anthropic format."""
        messages = data.get("messages", [])

        # Extract system message (Anthropic uses top-level 'system' field)
        system_text = None
        anthropic_messages = []

        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")

            if role in ("system", "developer"):
                if system_text:
                    system_text += "\n\n" + content
                else:
                    system_text = content
            elif role == "assistant":
                # Build content blocks array for Anthropic
                blocks: List[Dict[str, Any]] = []
                if content:
                    blocks.append({"type": "text", "text": content})

                # Convert OpenAI tool_calls to Anthropic tool_use blocks
                tool_calls = m.get("tool_calls", [])
                for tc in tool_calls:
                    fn = tc.get("function", {})
                    args = fn.get("arguments", "{}")
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except (json.JSONDecodeError, ValueError):
                            args = {"raw": args}
                    blocks.append({
                        "type": "tool_use",
                        "id": tc.get("id", ""),
                        "name": fn.get("name", ""),
                        "input": args,
                    })

                anthropic_messages.append({
                    "role": "assistant",
                    "content": blocks if blocks else [{"type": "text", "text": ""}],
                })
            elif role == "tool":
                # Tool result — merge into last user message if it's also tool results
                tool_result_block = {
                    "type": "tool_result",
                    "tool_use_id": m.get("tool_call_id", ""),
                    "content": content,
                }
                if (anthropic_messages
                        and anthropic_messages[-1]["role"] == "user"
                        and isinstance(anthropic_messages[-1]["content"], list)
                        and anthropic_messages[-1]["content"]
                        and anthropic_messages[-1]["content"][0].get("type") == "tool_result"):
                    # Merge with previous tool_result user message
                    anthropic_messages[-1]["content"].append(tool_result_block)
                else:
                    anthropic_messages.append({
                        "role": "user",
                        "content": [tool_result_block],
                    })
            else:
                anthropic_messages.append({"role": "user", "content": content})

        stream = data.get("stream", True)

        payload = {
            "model": data.get("model"),
            "messages": anthropic_messages,
            "max_tokens": data.get("max_tokens", 4096),
            "stream": stream,
        }

        # Debug: log message structure for troubleshooting
        for i, msg in enumerate(anthropic_messages):
            content = msg.get("content", "")
            if isinstance(content, list):
                types = [b.get("type") for b in content]
                logger.info(f"  msg[{i}] role={msg['role']} blocks={types}")
            else:
                logger.info(f"  msg[{i}] role={msg['role']} content_len={len(str(content))}")

        if system_text:
            payload["system"] = system_text

        if "temperature" in data:
            payload["temperature"] = data["temperature"]
        if "top_p" in data:
            payload["top_p"] = data["top_p"]

        # Map OpenAI-style tools to Anthropic format
        if "tools" in data and data["tools"]:
            anthropic_tools = []
            for tool in data["tools"]:
                if tool.get("type") == "function":
                    fn = tool.get("function", tool)
                    anthropic_tools.append({
                        "name": fn.get("name", ""),
                        "description": fn.get("description", ""),
                        "input_schema": fn.get("parameters", {"type": "object"}),
                    })
                elif "name" in tool:
                    anthropic_tools.append({
                        "name": tool["name"],
                        "description": tool.get("description", ""),
                        "input_schema": tool.get("parameters", {"type": "object"}),
                    })
            if anthropic_tools:
                payload["tools"] = anthropic_tools

        return payload

    def _get_api_key(self, handler: Any) -> str:
        """Get Anthropic API key from auth header or config."""
        auth_header = handler.headers.get("Authorization", "")
        if auth_header.startswith("Bearer "):
            return auth_header[7:]
        if config.anthropic_api_key:
            return config.anthropic_api_key
        return ""

    def _execute_request(
        self, payload: Dict[str, Any], original_data: Dict[str, Any], handler: Any
    ) -> None:
        api_key = self._get_api_key(handler)
        if not api_key:
            handler.send_error(401, "No Anthropic API key configured")
            return

        headers = {
            "x-api-key": api_key,
            "anthropic-version": ANTHROPIC_VERSION,
            "Content-Type": "application/json",
        }

        stream = payload.get("stream", True)

        try:
            with self.session.post(
                ANTHROPIC_API_URL,
                json=payload,
                headers=headers,
                stream=stream,
                timeout=(config.request_timeout_connect, config.request_timeout_read),
            ) as resp:
                if resp.status_code != 200:
                    error_body = resp.text
                    logger.error(
                        f"Anthropic API error {resp.status_code}: {error_body}"
                    )
                    is_responses = original_data.get("_is_responses_api", False)
                    if is_responses and stream:
                        handler.send_response(200)
                        handler.send_header(
                            "Content-Type", "text/event-stream; charset=utf-8"
                        )
                        handler.end_headers()
                        fail_evt = {
                            "type": "response.failed",
                            "response": {
                                "status": "failed",
                                "error": {
                                    "code": "provider_error",
                                    "message": f"Anthropic API error {resp.status_code}: {error_body}",
                                },
                            },
                        }
                        handler.wfile.write(
                            b"data: " + json_dumps(fail_evt) + b"\n\n"
                        )
                        handler.wfile.flush()
                    else:
                        handler.send_error(resp.status_code, error_body)
                    return

                if stream:
                    handler.send_response(200)
                    handler.send_header(
                        "Content-Type", "text/event-stream; charset=utf-8"
                    )
                    handler.send_header("Connection", "keep-alive")
                    handler.end_headers()

                    created_ts = int(time.time())
                    stream_responses_loop(
                        resp, handler, payload["model"], created_ts, original_data
                    )
                else:
                    self._handle_sync_response(resp, original_data, handler)

        except Exception as e:
            logger.error(f"Anthropic request failed: {e}")
            raise e

    def _handle_sync_response(
        self, resp, original_data: Dict[str, Any], handler: Any
    ) -> None:
        """Map a non-streaming Anthropic Messages API response to Responses API JSON."""
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.end_headers()

        a_data = resp.json()
        usage = a_data.get("usage", {})

        # Build output items
        output_items = []
        content_blocks = []
        for block in a_data.get("content", []):
            if block.get("type") == "text":
                content_blocks.append({
                    "type": "text",
                    "text": block.get("text", ""),
                })
            elif block.get("type") == "tool_use":
                output_items.append({
                    "id": block.get("id"),
                    "type": "function_call",
                    "status": "completed",
                    "name": block.get("name", ""),
                    "arguments": json_dumps(block.get("input", {})).decode("utf-8")
                        if isinstance(json_dumps(block.get("input", {})), bytes)
                        else json_dumps(block.get("input", {})),
                    "call_id": block.get("id"),
                })

        if content_blocks:
            output_items.append({
                "id": f"msg_{int(time.time() * 1000)}",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": content_blocks,
            })

        resp_obj = {
            "id": f"anthropic_{a_data.get('id', '')}",
            "object": "response",
            "created": int(time.time()),
            "model": a_data.get("model"),
            "status": "completed",
            "usage": {
                "input_tokens": usage.get("input_tokens", 0),
                "output_tokens": usage.get("output_tokens", 0),
            },
            "output": output_items,
        }
        handler.wfile.write(json_dumps(resp_obj))

    def handle_compact(self, data: Dict[str, Any], handler: Any) -> None:
        """Handle context compaction using Anthropic."""
        api_key = self._get_api_key(handler)
        if not api_key:
            handler.send_error(401, "No Anthropic API key configured")
            return

        messages = data.get("input", [])
        compaction_prompt = data.get(
            "instructions", "Summarize the conversation history concisely."
        )

        # Convert to Anthropic format
        anthropic_messages = []
        for m in messages:
            role = m.get("role", "user")
            if role in ("system", "developer"):
                continue
            anthropic_messages.append({
                "role": "assistant" if role == "assistant" else "user",
                "content": m.get("content", ""),
            })

        anthropic_messages.append({
            "role": "user",
            "content": f"Perform context compaction. Instructions: {compaction_prompt}",
        })

        payload = {
            "model": data.get("model", "claude-haiku-4-5-20251001"),
            "messages": anthropic_messages,
            "max_tokens": 4096,
            "temperature": 0.1,
        }

        headers = {
            "x-api-key": api_key,
            "anthropic-version": ANTHROPIC_VERSION,
            "Content-Type": "application/json",
        }

        try:
            resp = self.session.post(
                ANTHROPIC_API_URL,
                json=payload,
                headers=headers,
                timeout=(config.request_timeout_connect, config.request_timeout_read),
            )

            if resp.status_code != 200:
                logger.error(f"Compaction request failed: {resp.status_code}")
                handler.send_error(resp.status_code, resp.text)
                return

            resp_data = resp.json()
            content = resp_data.get("content", [])
            final_text = ""
            for block in content:
                if block.get("type") == "text":
                    final_text += block.get("text", "")

            result = {
                "output": [{"type": "compaction", "encrypted_content": final_text}]
            }

            handler.send_response(200)
            handler.send_header("Content-Type", "application/json")
            handler.end_headers()
            handler.wfile.write(json_dumps(result))

        except Exception as e:
            logger.error(f"Compaction failed: {e}")
            handler.send_error(500, str(e))
