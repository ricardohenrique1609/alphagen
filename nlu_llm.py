# backend/services/nlu_llm.py
from __future__ import annotations

import re
from typing import Any, Dict, Optional


ALLOWED_INTENTS = {
    "auto",
    "chat",
    "exec_summary",
    "best_time",
    "top_risks",
    "why_peak",
    "best_floor",
    "best_day",
    "headroom",
    "floor_forecast",
    "best_building",
    "compare_buildings",
    "month_trend",
    "forecast_outlook",
    "at_time",
    "unknown",
}

GREETINGS_RE = re.compile(
    r"^\s*(oi|ol[aá]|bom dia|boa tarde|boa noite|e a[ií]|tudo bem|fala|salve|opa|eae)\b",
    flags=re.I,
)

SMALLTALK_RE = re.compile(
    r"\b(quem é você|o que você faz|pode conversar|vamos conversar|me ajuda|me ajude|como funciona|o que consigo perguntar|ajuda)\b",
    flags=re.I,
)

DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/(?:20\d{2}|\d{2})|\d{1,2}/\d{1,2})\b")
FLOOR_RE = re.compile(r"\b(andar|piso|mezanino|t[eé]rreo|\d{1,2}\s*(?:andar|º|°))\b", flags=re.I)
HOUR_RE = re.compile(r"\b(\d{1,2})\s*h\b", flags=re.I)


class RulesInterpreter:
    """
    Interpretador determinístico (sem LLM).
    Ele NÃO calcula nada e não precisa estar perfeito: o AssistantService faz o roteamento final.
    """

    def interpret(self, text: str, context: Dict[str, Any]) -> Dict[str, Any]:
        t = (text or "").strip()
        tl = t.lower()

        if not t or GREETINGS_RE.search(t) or SMALLTALK_RE.search(t):
            return {"intent": "chat", "mode": "today", "date": None, "floor": None, "confidence": 0.95}

        # dica de horário específico
        if HOUR_RE.search(tl) and re.search(r"\b(se eu for|como fica|por volta|às|as)\b", tl):
            return {"intent": "at_time", "mode": context.get("mode") or "today", "date": None, "floor": None, "confidence": 0.78}

        # tendência / horizonte
        if re.search(r"\btend[eê]ncia\b", tl) and re.search(r"\bm[eê]s\b", tl):
            return {"intent": "month_trend", "mode": "history", "date": None, "floor": None, "confidence": 0.8}

        if re.search(r"\b(pr[oó]ximos?|pr[oó]xima)\b", tl) and re.search(r"\b(dias?|semana)\b", tl):
            return {"intent": "forecast_outlook", "mode": "forecast", "date": None, "floor": None, "confidence": 0.78}

        # previsão por andar
        if DATE_RE.search(tl) and FLOOR_RE.search(tl) and re.search(r"\b(previs[aã]o|forecast|ocupac[aã]o)\b", tl):
            return {"intent": "floor_forecast", "mode": "forecast", "date": None, "floor": None, "confidence": 0.86}

        if re.search(r"\b(melhor\s*hor(a|ário)|janela|evitar|pico)\b", tl):
            return {"intent": "best_time", "mode": context.get("mode") or "today", "date": None, "floor": None, "confidence": 0.8}

        if re.search(r"\b(risco|alerta|cr[ií]tico|aten[cç][aã]o)\b", tl):
            return {"intent": "top_risks", "mode": context.get("mode") or "today", "date": None, "floor": None, "confidence": 0.8}

        if re.search(r"\b(andar|piso).*(vazio|cheio|melhor|menos|mais)\b", tl) or re.search(r"\bqual\s*andar\b", tl):
            return {"intent": "best_floor", "mode": context.get("mode") or "today", "date": None, "floor": None, "confidence": 0.78}

        if re.search(r"\b(melhor\s*dia|qual\s*dia|menos\s*cheio|mais\s*vazio)\b", tl):
            # por padrão, melhor dia faz sentido em forecast
            return {"intent": "best_day", "mode": "forecast", "date": None, "floor": None, "confidence": 0.76}

        if re.search(r"\b(melhor\s*torre|qual\s*torre|mais\s*vazi[ao]|mais\s*chei[ao])\b", tl):
            return {"intent": "best_building", "mode": context.get("mode") or "today", "date": None, "floor": None, "confidence": 0.76}

        return {"intent": "exec_summary", "mode": context.get("mode") or "today", "date": None, "floor": None, "confidence": 0.7}
