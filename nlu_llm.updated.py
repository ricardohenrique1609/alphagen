# backend/services/nlu_llm.py
"""
NLU (LLM-FREE)
==============
Este módulo substitui o antigo NLU por LLM local.

Objetivo:
- Deixar o backend 100% determinístico (sem llama_cpp).
- Manter compatibilidade com imports antigos (LLMInterpreter).

OBS:
O roteamento principal hoje acontece no AssistantService.answer(), então este módulo
vira um "fallback" opcional para quem quiser interpretar intents fora do service.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional

ALLOWED_INTENTS = {
    # base
    "auto",
    "unknown",
    "help",
    "chat",
    "exec_summary",
    "best_time",
    "top_risks",
    "why_peak",
    "best_floor",
    "best_day",
    "headroom",
    "floor_forecast",
    # upgrades
    "floor_status",
    "best_building",
    "compare_buildings",
    "month_trend",
    "daily_curve",
    "at_hour",
}

GREETINGS_RE = re.compile(
    r"^\s*(oi|ol[aá]|bom dia|boa tarde|boa noite|fala|salve|opa|eae)\b",
    flags=re.I,
)

HELP_RE = re.compile(
    r"\b(ajuda|help|o que (?:consigo|posso) perguntar|exemplos|comandos|como funciona)\b",
    flags=re.I,
)

CURVE_RE = re.compile(
    r"\b(curva|tend[eê]ncia\s+do\s+dia|subindo|descendo|caiu|subiu)\b",
    flags=re.I,
)

COMPARE_RE = re.compile(r"\b(vs\.?|versus|comparar|compare|diferen[cç]a)\b", flags=re.I)
FLOOR_RE = re.compile(r"\b(andar|piso|mezanino|t[eé]rreo|\d{1,2}[º°])\b", flags=re.I)
FORECAST_RE = re.compile(r"\b(previs[aã]o|forecast)\b", flags=re.I)
HOUR_RE = re.compile(r"\b(\d{1,2})(?::\d{2})?\s*h\b|\bàs\s+\d{1,2}\b", flags=re.I)
OCC_RE = re.compile(r"\b(ocupac[aã]o|lotad|pico|vazio|cheio|pessoas)\b", flags=re.I)


class RulesInterpreter:
    def __init__(self) -> None:
        pass

    def interpret(self, text: str, predictions_data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        t = (text or "").strip().lower()

        if not t or GREETINGS_RE.search(t):
            return {"intent": "chat", "confidence": 0.95}

        if HELP_RE.search(t):
            return {"intent": "help", "confidence": 0.92}

        if COMPARE_RE.search(t):
            return {"intent": "compare_buildings", "confidence": 0.82}

        if CURVE_RE.search(t):
            return {"intent": "daily_curve", "confidence": 0.78}

        if HOUR_RE.search(t) and re.search(r"\b(se eu for|se eu ir|como fica)\b", t):
            return {"intent": "at_hour", "confidence": 0.8}

        if FLOOR_RE.search(t) and OCC_RE.search(t) and not FORECAST_RE.search(t):
            return {"intent": "floor_status", "confidence": 0.76}

        if FORECAST_RE.search(t) and FLOOR_RE.search(t):
            return {"intent": "floor_forecast", "confidence": 0.78}

        if re.search(r"\b(melhor\s*hor(a|ário)|janela|evitar|pico)\b", t):
            return {"intent": "best_time", "confidence": 0.78}

        if re.search(r"\b(risco|alerta|cr[ií]tico|aten[cç][aã]o)\b", t):
            return {"intent": "top_risks", "confidence": 0.78}

        if re.search(r"\b(melhor\s*dia|qual\s*dia)\b", t) and re.search(r"\b(previs|forecast|semana|dias)\b", t):
            return {"intent": "best_day", "confidence": 0.76}

        if re.search(r"\b(andar|piso).*(vazio|cheio|melhor|menos|mais)\b", t):
            return {"intent": "best_floor", "confidence": 0.76}

        if re.search(r"\b(cabe|falt(a|am)|capacidade|limite)\b", t):
            return {"intent": "headroom", "confidence": 0.74}

        if re.search(r"\b(melhor\s*torre|melhor\s*pr[eé]dio|qual\s*torre)\b", t):
            return {"intent": "best_building", "confidence": 0.75}

        if re.search(r"\b(tend[eê]ncia\s+do\s+m[eê]s|m[eê]s)\b", t):
            return {"intent": "month_trend", "confidence": 0.74}

        # fallback
        if OCC_RE.search(t) or FLOOR_RE.search(t):
            return {"intent": "exec_summary", "confidence": 0.65}

        return {"intent": "unknown", "confidence": 0.55}


# Compatibilidade com código legado
LLMInterpreter = RulesInterpreter
