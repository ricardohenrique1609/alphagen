# backend/services/llm_chat_service.py
"""
LLMChatService (DESATIVADO)
==========================
Arquivo mantido apenas para compatibilidade com imports antigos.

Motivo:
- O projeto agora é 100% determinístico (sem LLM local / llama_cpp).

Se algum módulo ainda tentar usar este serviço, ele levantará erro explícito.
"""

from __future__ import annotations

from typing import Any, Dict, Optional


class LLMChatService:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise RuntimeError(
            "LLMChatService está desativado. Use o AssistantService (determinístico)."
        )

    def chat(self, *args: Any, **kwargs: Any) -> Dict[str, Any]:
        raise RuntimeError(
            "LLMChatService está desativado. Use o AssistantService (determinístico)."
        )


def get_llm_disabled_payload(message: Optional[str] = None) -> Dict[str, Any]:
    return {
        "ok": False,
        "error": "llm_disabled",
        "message": message
        or "LLM desativado neste ambiente. Use as skills determinísticas do assistente.",
    }
