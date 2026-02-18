import time
import logging
import requests
from typing import Dict, Any
from .base import BaseProvider
from ..utils import create_session, json_loads, json_dumps
from ..config import config
from .zai_stream import stream_responses_loop

logger = logging.getLogger(__name__)

GROQ_DEFAULT_URL = "https://api.groq.com/openai/v1/chat/completions"


class GroqProvider(BaseProvider):
    """Provider for Groq-hosted models (OpenAI-compatible Chat Completions)."""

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
        # Extract reasoning config from Responses API format (reasoning: {effort: "low"})
        reasoning = data.get("reasoning", {})
        if isinstance(reasoning, dict) and reasoning.get("effort"):
            payload["reasoning_effort"] = reasoning["effort"]
        elif "reasoning_effort" in data:
            payload["reasoning_effort"] = data["reasoning_effort"]
        return payload

    def _transform_payload(self, payload: Dict[str, Any]) -> None:
        """Clean up payload for Groq compatibility."""
        # oss-120b uses max_completion_tokens (NOT max_tokens) per Groq API
        max_ct = payload.pop("max_tokens", None)
        if "max_completion_tokens" not in payload:
            payload["max_completion_tokens"] = min(max_ct or 65536, 65536)

        # Minimize reasoning: low effort + exclude reasoning tokens from response
        if "reasoning_effort" not in payload:
            payload["reasoning_effort"] = "low"
        payload["include_reasoning"] = False

        for m in payload.get("messages", []):
            if m.get("role") == "developer":
                m["role"] = "system"

        # Debug: log incoming tool types
        if "tools" in payload and payload["tools"]:
            tool_types = [(t.get("type"), t.get("name", t.get("function", {}).get("name", "?"))) for t in payload["tools"]]
            logger.info(f"Incoming tools: {tool_types}")

        if "tools" in payload and payload["tools"]:
            cleaned = []
            for tool in payload["tools"]:
                tool_type = tool.get("type")
                if tool_type == "function":
                    if "strict" in tool:
                        del tool["strict"]
                    cleaned.append(tool)
                elif tool_type == "custom":
                    # Convert Codex SDK custom tools to function format for Groq
                    fn_tool = {
                        "type": "function",
                        "function": {
                            "name": tool.get("name", "custom_tool"),
                            "description": tool.get("description", ""),
                            "parameters": tool.get("schema") or tool.get("input_schema") or tool.get("parameters") or {"type": "object", "properties": {}},
                        },
                    }
                    cleaned.append(fn_tool)
                # Drop web_search, retrieval, etc. — Groq doesn't support them
            payload["tools"] = cleaned or None
            if payload["tools"] is None:
                del payload["tools"]
                payload.pop("tool_choice", None)

    def _get_url(self) -> str:
        return getattr(config, "groq_url", GROQ_DEFAULT_URL)

    def _get_auth(self, handler: Any) -> str:
        auth = handler.headers.get("Authorization")
        if not auth:
            key = getattr(config, "groq_api_key", "")
            if key:
                auth = f"Bearer {key}"
        return auth

    def _execute_request(
        self, payload: Dict[str, Any], original_data: Dict[str, Any], handler: Any
    ) -> None:
        auth_header = self._get_auth(handler)
        stream = payload.get("stream", False)

        # Debug: log key payload params
        msg_count = len(payload.get("messages", []))
        msg_chars = sum(len(str(m.get("content", ""))) for m in payload.get("messages", []))
        tool_count = len(payload.get("tools", []))
        logger.info(f"Groq payload: model={payload.get('model')} msgs={msg_count} chars={msg_chars} tools={tool_count} max_tokens={payload.get('max_tokens')} reasoning_effort={payload.get('reasoning_effort')} stream={stream}")

        try:
            with self.session.post(
                self._get_url(),
                json=payload,
                headers={"Authorization": auth_header} if auth_header else {},
                stream=stream,
                timeout=(config.request_timeout_connect, config.request_timeout_read),
            ) as resp:
                if stream:
                    self._handle_stream_response(resp, payload, handler)
                else:
                    self._handle_sync_response(resp, original_data, handler)
        except Exception as e:
            logger.error(f"Groq request failed: {e}")
            raise e

    def _handle_stream_response(
        self, resp: requests.Response, payload: Dict[str, Any], handler: Any
    ) -> None:
        logger.info(f"Groq stream response status: {resp.status_code}")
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
                logger.warning(f"Failed to map Groq response: {e}")

        handler.wfile.write(resp.content)

    def _write_mapped_response(self, resp: requests.Response, handler: Any) -> None:
        """Map Groq Chat Completions response to Codex Responses API format."""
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
            "id": f"groq_{data.get('id')}",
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
        compaction_model = data.get("model", "llama-3.1-8b-instant")

        messages = data.get("input", [])
        compaction_prompt = data.get(
            "instructions", "Summarize the conversation history concisely."
        )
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
            "temperature": config.compaction_temperature,
            "max_tokens": 2048,
        }

        auth_header = self._get_auth(handler)

        try:
            with self.session.post(
                self._get_url(),
                json=payload,
                headers={"Authorization": auth_header} if auth_header else {},
                timeout=(config.request_timeout_connect, config.request_timeout_read),
            ) as resp:
                if resp.status_code != 200:
                    logger.error(f"Groq compaction failed: {resp.status_code}")
                    handler.send_error(resp.status_code, resp.text)
                    return

                g_data = resp.json()
                choice = g_data.get("choices", [{}])[0]
                final_text = choice.get("message", {}).get("content", "")

                result = {
                    "output": [{"type": "compaction", "encrypted_content": final_text}]
                }

                handler.send_response(200)
                handler.send_header("Content-Type", "application/json")
                handler.end_headers()
                handler.wfile.write(json_dumps(result))

        except Exception as e:
            logger.error(f"Groq compaction failed: {e}")
            handler.send_error(500, str(e))
