import time
import logging
import requests
from typing import Dict, Any
from .base import BaseProvider
from ..utils import create_session, json_loads, json_dumps
from ..config import config
from .zai_stream import stream_responses_loop

logger = logging.getLogger(__name__)

VLLM_DEFAULT_URL = "http://172.22.22.220:11434/v1/chat/completions"


class VLLMProvider(BaseProvider):
    """Provider for local vLLM with gpt-oss models.

    Uses Chat Completions API (NOT Responses API) because vLLM's
    Responses API streaming does not support function/tool calling.
    Chat Completions streaming works correctly for tool calls.
    """

    def __init__(self):
        self.session = create_session()

    def handle_request(self, data: Dict[str, Any], handler: Any) -> None:
        payload = self._prepare_payload(data)
        self._transform_payload(payload)
        self._execute_request(payload, data, handler)

    def _prepare_payload(self, data: Dict[str, Any]) -> Dict[str, Any]:
        payload = {
            "model": data.get("model"),
            "messages": data.get("messages", []),
            "stream": data.get("stream", False),
        }
        if "tools" in data:
            payload["tools"] = data["tools"]
        if "tool_choice" in data:
            payload["tool_choice"] = data["tool_choice"]
        if "temperature" in data:
            payload["temperature"] = data["temperature"]
        if "top_p" in data:
            payload["top_p"] = data["top_p"]

        # Extract reasoning config from Responses API format
        reasoning = data.get("reasoning", {})
        if isinstance(reasoning, dict) and reasoning.get("effort"):
            payload["reasoning_effort"] = reasoning["effort"]
        elif "reasoning_effort" in data:
            payload["reasoning_effort"] = data["reasoning_effort"]

        return payload

    def _transform_payload(self, payload: Dict[str, Any]) -> None:
        """Clean up payload for vLLM compatibility."""
        # Medium reasoning — low is insufficient for complex prompts with many tools
        if "reasoning_effort" not in payload:
            payload["reasoning_effort"] = "medium"

        # Ensure sufficient output budget for reasoning + tool calls
        if "max_completion_tokens" not in payload:
            payload["max_completion_tokens"] = 32768

        # Fix roles: developer -> system
        for m in payload.get("messages", []):
            if m.get("role") == "developer":
                m["role"] = "system"
            # Strip reasoning_content — vLLM may reject it
            m.pop("reasoning_content", None)
            m.pop("thought_signature", None)

        # Filter tools — keep only essential execution tools.
        # gpt-oss-120b tends to call update_plan/request_user_input instead of
        # exec_command if given too many tools, so strip non-essential ones.
        ESSENTIAL_TOOLS = {"exec_command", "write_stdin"}
        if "tools" in payload and payload["tools"]:
            cleaned = []
            for tool in payload["tools"]:
                tool_type = tool.get("type")
                if tool_type == "function":
                    fn = tool.get("function", {})
                    name = fn.get("name", "")
                    if name not in ESSENTIAL_TOOLS:
                        logger.debug(f"Stripping non-essential tool: {name}")
                        continue
                    if "strict" in tool:
                        del tool["strict"]
                    cleaned.append(tool)
                elif tool_type == "custom":
                    fn_tool = {
                        "type": "function",
                        "function": {
                            "name": tool.get("name", "custom_tool"),
                            "description": tool.get("description", ""),
                            "parameters": tool.get("schema")
                            or tool.get("input_schema")
                            or tool.get("parameters")
                            or {"type": "object", "properties": {}},
                        },
                    }
                    cleaned.append(fn_tool)
                else:
                    logger.debug(f"Stripping unsupported tool type: {tool_type}")
            payload["tools"] = cleaned or None
            if payload["tools"] is None:
                del payload["tools"]
                payload.pop("tool_choice", None)

        tool_count = len(payload.get("tools", []))
        msg_count = len(payload.get("messages", []))
        tool_names = [t.get("function", {}).get("name", "?") for t in payload.get("tools", [])]
        logger.info(
            f"vLLM payload: model={payload.get('model')} msgs={msg_count} "
            f"tools={tool_count} tool_names={tool_names} "
            f"reasoning_effort={payload.get('reasoning_effort')} "
            f"stream={payload.get('stream')}"
        )
        # Log first message role/content length for debugging
        for i, m in enumerate(payload.get("messages", [])[:3]):
            role = m.get("role", "?")
            content_len = len(str(m.get("content", "")))
            has_tc = "tool_calls" in m
            logger.info(f"  msg[{i}]: role={role} content_len={content_len} has_tool_calls={has_tc}")

    def _get_url(self) -> str:
        return getattr(config, "vllm_url", VLLM_DEFAULT_URL)

    def _execute_request(
        self, payload: Dict[str, Any], original_data: Dict[str, Any], handler: Any
    ) -> None:
        stream = payload.get("stream", False)

        try:
            with self.session.post(
                self._get_url(),
                json=payload,
                headers={"Content-Type": "application/json"},
                stream=stream,
                timeout=(config.request_timeout_connect, 300),
            ) as resp:
                logger.info(f"vLLM response status: {resp.status_code}")
                if stream:
                    self._handle_stream_response(resp, payload, handler)
                else:
                    self._handle_sync_response(resp, original_data, handler)
        except Exception as e:
            logger.error(f"vLLM request failed: {e}")
            raise e

    def _handle_stream_response(
        self, resp: requests.Response, payload: Dict[str, Any], handler: Any
    ) -> None:
        handler.send_response(resp.status_code)
        handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
        handler.send_header("Connection", "keep-alive")
        handler.end_headers()

        created_ts = int(time.time())
        stream_responses_loop(resp, handler, payload["model"], created_ts, payload)

    def _handle_sync_response(
        self, resp: requests.Response, original_data: Dict[str, Any], handler: Any
    ) -> None:
        handler.send_response(resp.status_code)
        handler.send_header("Content-Type", "application/json")
        handler.end_headers()

        if original_data.get("_is_responses_api") and resp.status_code == 200:
            try:
                self._write_mapped_response(resp, handler)
                return
            except Exception as e:
                logger.warning(f"Failed to map vLLM response: {e}")

        handler.wfile.write(resp.content)

    def _write_mapped_response(self, resp: requests.Response, handler: Any) -> None:
        """Map Chat Completions response to Codex Responses API format."""
        data = resp.json()
        choice = data["choices"][0]
        message = choice["message"]
        usage = data.get("usage", {})

        output_items = []
        if "tool_calls" in message:
            for tc in message["tool_calls"]:
                item = {
                    "id": tc.get("id"),
                    "type": "function_call",
                    "status": "completed",
                    "name": tc["function"]["name"],
                    "arguments": json_dumps(tc["function"]["arguments"]),
                    "call_id": tc.get("id"),
                }
                # Keep as function_call — Codex SDK handles exec_command natively
                output_items.append(item)

        if message.get("content"):
            output_items.append(
                {
                    "id": f"msg_{int(time.time() * 1000)}",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "text", "text": message["content"]}],
                }
            )

        resp_obj = {
            "id": f"vllm_{data.get('id')}",
            "object": "response",
            "created": data.get("created"),
            "model": data.get("model"),
            "status": "completed",
            "usage": {
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "total_tokens": usage.get("total_tokens", 0),
            },
            "output": output_items,
        }
        handler.wfile.write(json_dumps(resp_obj))

    def handle_compact(self, data: Dict[str, Any], handler: Any) -> None:
        """Forward compaction to vLLM as a Chat Completions call."""
        compaction_model = data.get("model", "gpt-oss-120b")
        messages = data.get("messages", data.get("input", []))
        compaction_prompt = data.get(
            "instructions", "Summarize the conversation history concisely."
        )

        # Ensure messages are in Chat Completions format
        if messages and isinstance(messages[0], dict) and "role" not in messages[0]:
            messages = [{"role": "user", "content": str(m)} for m in messages]

        messages.append(
            {
                "role": "user",
                "content": f"Perform context compaction. instructions: {compaction_prompt}",
            }
        )

        payload = {
            "model": compaction_model,
            "messages": messages,
            "stream": False,
        }

        try:
            with self.session.post(
                self._get_url(),
                json=payload,
                headers={"Content-Type": "application/json"},
                timeout=(config.request_timeout_connect, 120),
            ) as resp:
                if resp.status_code != 200:
                    logger.error(f"vLLM compaction failed: {resp.status_code}")
                    handler.send_error(resp.status_code, resp.text)
                    return

                result_data = resp.json()
                choice = result_data.get("choices", [{}])[0]
                final_text = choice.get("message", {}).get("content", "")

                result = {
                    "output": [
                        {"type": "compaction", "encrypted_content": final_text}
                    ]
                }

                handler.send_response(200)
                handler.send_header("Content-Type", "application/json")
                handler.end_headers()
                handler.wfile.write(json_dumps(result))

        except Exception as e:
            logger.error(f"vLLM compaction failed: {e}")
            handler.send_error(500, str(e))
