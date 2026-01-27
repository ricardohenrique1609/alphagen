# backend/services/llm_chat_service.py
from __future__ import annotations

from typing import Any, Dict, List, Optional


class LLMChatService:
    """
    Chat generativo desativado.

    O projeto agora roda 100% determinístico (AssistantService + AlertService),
    sem dependência de modelos locais (llama-cpp / GGUF).
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.enabled = False

    def chat(
        self,
        user_text: str,
        context_bundle: Dict[str, Any],
        history: Optional[List[Dict[str, str]]] = None,
        max_tokens: int = 256,
    ) -> Dict[str, Any]:
        return {
            "ok": False,
            "error": "llm_disabled",
            "title": "Assistente IA",
            "answer": "O chat generativo está desativado nesta versão. Pergunte sobre ocupação, previsões, riscos, melhores horários, melhores dias, andares mais vazios e comparação entre torres.",
            "bullets": [],
            "confidence": None,
            "meta": {"enabled": False},
            "suggestions": ["exec_summary", "best_time", "best_day", "forecast_outlook", "best_building"],
        }
