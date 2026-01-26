# backend/services/nlu_llm.py
from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional
from llama_cpp import Llama


ALLOWED_INTENTS = {
    "chat",
    "exec_summary",
    "best_time",
    "top_risks",
    "why_peak",
    "best_floor",
    "best_day",
    "headroom",
    "floor_forecast",
    # ✅ novos
    "best_building",
    "month_trend",
}

GREETINGS_RE = re.compile(
    r"^\s*(oi|ol[aá]|bom dia|boa tarde|boa noite|e a[ií]|tudo bem|fala|salve|opa|eae)\b",
    flags=re.I,
)

SMALLTALK_RE = re.compile(
    r"\b(quem é você|o que você faz|pode conversar|vamos conversar|me ajuda|me ajude|como funciona|o que consigo perguntar|quem somos n[oó]s|quem somos)\b",
    flags=re.I,
)

# dashboard-ish
DASH_RE = re.compile(
    r"\b(ocupa[cç][aã]o|lot[aá]d|pico|andar|piso|torre|pr[eé]dio|alerta|risco|capacidade|melhor hor[aá]rio|headroom|previs[aã]o|forecast|tend[eê]ncia)\b",
    flags=re.I,
)

DATE_ANY_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2}|\d{2}/\d{2}/20\d{2})\b")
FLOOR_ANY_RE = re.compile(
    r"\b(andar|piso|mezanino|t[eé]rreo|\d{1,2}\s*(?:andar|º|°))\b", flags=re.I
)


def _try_extract_json(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    text = text.strip()

    try:
        return json.loads(text)
    except Exception:
        pass

    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def _cheap_intent(text: str) -> Optional[Dict[str, Any]]:
    """
    Heurísticas baratas para evitar o LLM errar coisa óbvia.
    Retorna dict no formato final ou None para cair no LLM.
    """
    t = (text or "").strip().lower()
    if not t:
        return {
            "intent": "chat",
            "mode": "today",
            "date": None,
            "floor": None,
            "confidence": 0.95,
        }

    # smalltalk => chat
    if GREETINGS_RE.search(t) or SMALLTALK_RE.search(t):
        return {
            "intent": "chat",
            "mode": "today",
            "date": None,
            "floor": None,
            "confidence": 0.95,
        }

    # "como estamos hoje" => exec_summary
    if re.search(r"\bcomo\s+estamos\s+hoje\b", t) or re.search(r"\bresumo\b", t):
        return {
            "intent": "exec_summary",
            "mode": "today",
            "date": None,
            "floor": None,
            "confidence": 0.92,
        }

    # "melhor torre hoje" => best_building (comparação)
    if re.search(r"\bmelhor\s+torre\b", t) or re.search(
        r"\bqual\s+a\s+melhor\s+torre\b", t
    ):
        return {
            "intent": "best_building",
            "mode": "today",
            "date": None,
            "floor": None,
            "confidence": 0.86,
        }

    # "tendência do mês" => month_trend
    if re.search(r"\btend[eê]ncia\b", t) and re.search(r"\bm[eê]s\b", t):
        return {
            "intent": "month_trend",
            "mode": "history",
            "date": None,
            "floor": None,
            "confidence": 0.82,
        }

    # floor_forecast se tem data+andar e linguagem de previsão/ocupação
    has_date = bool(DATE_ANY_RE.search(t))
    has_floor = bool(FLOOR_ANY_RE.search(t))
    looks_like_forecast = bool(
        re.search(
            r"\b(previs[aã]o|forecast|ocupac[aã]o|vai ter|ter[aá]|quantas pessoas|pessoas)\b",
            t,
        )
    )
    if has_date and has_floor and looks_like_forecast:
        return {
            "intent": "floor_forecast",
            "mode": "forecast",
            "date": None,
            "floor": None,
            "confidence": 0.9,
        }

    # perguntas claras de dashboard => nem precisa do LLM muitas vezes, mas aqui só rotula quando bem óbvio:
    if re.search(r"\bmelhor\s*hor(a|ário)|evitar|pico|janela\b", t):
        return {
            "intent": "best_time",
            "mode": "today",
            "date": None,
            "floor": None,
            "confidence": 0.82,
        }
    if re.search(r"\balerta|risco|cr[ií]tico|aten[cç][aã]o\b", t):
        return {
            "intent": "top_risks",
            "mode": "today",
            "date": None,
            "floor": None,
            "confidence": 0.82,
        }
    if re.search(
        r"\bqual\s*andar|andares.*(vazio|cheio)|mais\s*vazio|mais\s*cheio\b", t
    ):
        return {
            "intent": "best_floor",
            "mode": "today",
            "date": None,
            "floor": None,
            "confidence": 0.8,
        }
    if re.search(r"\bmelhor\s*dia|menos\s*cheio|mais\s*vazio\b", t) and re.search(
        r"\bprevis[aã]o|forecast\b", t
    ):
        return {
            "intent": "best_day",
            "mode": "forecast",
            "date": None,
            "floor": None,
            "confidence": 0.78,
        }

    return None


class LLMInterpreter:
    """
    NLU com LLM local: dado um texto, devolve intent/mode/date/floor/confidence.
    Saída SEMPRE em JSON.
    """

    def __init__(
        self,
        model_path: str,
        n_threads: int = 8,
        n_ctx: int = 1024,
        n_batch: int = 256,
    ):
        self.model_path = model_path
        self.llm = Llama(
            model_path=model_path,
            n_threads=n_threads,
            n_ctx=n_ctx,
            n_batch=n_batch,
        )

    def interpret(self, text: str, context: Dict[str, Any]) -> Dict[str, Any]:
        user_text = (text or "").strip()
        ctx = {
            "building_key": context.get("building_key"),
            "mode": context.get("mode"),
            "date": context.get("date"),
            "filterKey": context.get("filterKey"),
        }

        # ✅ Heurística rápida antes do LLM
        cheap = _cheap_intent(user_text)
        if cheap:
            return cheap

        # Se nem parece dashboard, mas também não é smalltalk, cai em chat (evita inventar intent)
        if not DASH_RE.search(user_text):
            return {
                "intent": "chat",
                "mode": "today",
                "date": None,
                "floor": None,
                "confidence": 0.8,
            }

        system = (
            "Você é um classificador NLU para um dashboard de ocupação de prédios.\n"
            "Retorne APENAS um JSON válido (sem markdown e sem texto extra) com as chaves:\n"
            '{ "intent": str, "mode": "today|history|forecast", "date": "YYYY-MM-DD|null", '
            '"floor": "01|02|Mezanino|00|null", "confidence": number }\n\n'
            "INTENTS permitidos:\n"
            "- chat\n"
            "- exec_summary\n"
            "- best_time\n"
            "- top_risks\n"
            "- why_peak\n"
            "- best_floor\n"
            "- best_day\n"
            "- headroom\n"
            "- floor_forecast\n"
            "- best_building\n"
            "- month_trend\n\n"
            "REGRAS IMPORTANTES:\n"
            "- Se o usuário pedir ocupação/previsão de um ANDAR em uma DATA => intent='floor_forecast' e mode='forecast'.\n"
            "- Se o usuário pedir melhor dia => intent='best_day' e mode='forecast'.\n"
            "- Se o usuário pedir melhor torre hoje => intent='best_building' e mode='today'.\n"
            "- Se o usuário pedir tendência do mês => intent='month_trend' (use history/forecast conforme pedir).\n"
            "- date só quando o usuário mencionar explicitamente (YYYY-MM-DD ou DD/MM/AAAA).\n"
            "- floor só quando o usuário mencionar explicitamente.\n"
            "- Se estiver incerto, use exec_summary com confidence baixa.\n"
        )

        messages = [
            {"role": "system", "content": system},
            {
                "role": "system",
                "content": f"CONTEXTO:{json.dumps(ctx, ensure_ascii=False)}",
            },
            {"role": "user", "content": user_text},
        ]

        out = self.llm.create_chat_completion(
            messages=messages,
            max_tokens=128,
            temperature=0.0,
            top_p=0.9,
        )

        raw = ""
        try:
            raw = (out["choices"][0]["message"]["content"] or "").strip()
        except Exception:
            raw = str(out)

        parsed = _try_extract_json(raw)

        # fallback se o LLM não retornou JSON decente
        if not isinstance(parsed, dict):
            return {
                "intent": "exec_summary",
                "mode": ctx.get("mode") or "today",
                "date": None,
                "floor": None,
                "confidence": 0.45,
            }

        intent = str(parsed.get("intent") or "exec_summary").strip()
        mode = str(parsed.get("mode") or (ctx.get("mode") or "today")).strip()
        date = parsed.get("date") or None
        floor = parsed.get("floor") or None

        try:
            conf = float(parsed.get("confidence", 0.6))
        except Exception:
            conf = 0.6

        # ✅ TRAVA anti-“unknown”
        if intent not in ALLOWED_INTENTS:
            intent = "exec_summary"
            conf = min(conf, 0.55)

        if mode not in ("today", "history", "forecast"):
            mode = ctx.get("mode") or "today"

        # ajustes coerentes
        if intent == "best_day":
            mode = "forecast"
            date = None
        if intent == "best_building":
            mode = "today"
            date = None

        return {
            "intent": intent,
            "mode": mode,
            "date": date,
            "floor": floor,
            "confidence": max(0.0, min(1.0, conf)),
        }
