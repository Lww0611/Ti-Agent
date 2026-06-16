"""Qwen API 客户端（OpenAI 兼容模式，DashScope）。"""

from __future__ import annotations

import json
from typing import Any

import httpx

from config import get_settings


class QwenClientError(Exception):
    """Qwen API 调用失败。"""


class QwenClient:
    """httpx 同步客户端，对接 /v1/chat/completions。"""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
    ) -> None:
        settings = get_settings()
        self.api_key = api_key if api_key is not None else settings.qwen_api_key
        self.base_url = (base_url or settings.qwen_api_base_url).rstrip("/")
        self.model = model or settings.qwen_model
        self.timeout = timeout if timeout is not None else settings.qwen_timeout_seconds

    def _headers(self) -> dict[str, str]:
        if not self.api_key:
            raise QwenClientError(
                "未配置 QWEN_API_KEY。请在 .env 中设置后重试。"
            )
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def chat_completion(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] = "auto",
        temperature: float | None = None,
    ) -> dict[str, Any]:
        """
        调用 chat/completions，返回 assistant message 字典：
        {role, content?, tool_calls?}
        """
        settings = get_settings()
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": (
                temperature if temperature is not None else settings.qwen_temperature
            ),
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = tool_choice

        url = f"{self.base_url}/chat/completions"
        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(url, headers=self._headers(), json=payload)
        except httpx.HTTPError as e:
            raise QwenClientError(f"无法连接 Qwen API: {e}") from e

        if resp.status_code >= 400:
            detail = resp.text[:500]
            try:
                detail = resp.json()
            except Exception:
                pass
            raise QwenClientError(f"Qwen API 错误 {resp.status_code}: {detail}")

        data = resp.json()
        try:
            message = data["choices"][0]["message"]
        except (KeyError, IndexError) as e:
            raise QwenClientError(f"Qwen 响应格式异常: {data}") from e
        return message


def tool_result_message(tool_call_id: str, name: str, result: Any) -> dict[str, Any]:
    """OpenAI 格式 tool 结果消息。"""
    content = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
    return {
        "role": "tool",
        "tool_call_id": tool_call_id,
        "name": name,
        "content": content,
    }
