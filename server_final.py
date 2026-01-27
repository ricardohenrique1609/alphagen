# backend/server.py
from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from flask import Flask, jsonify, request
from flask_cors import CORS

from backend.services.alert_service import AlertService
from backend.services.assistant_service import AssistantService


# ============================================================
# Config
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
PREDICTIONS_FILE = os.getenv("PREDICTIONS_FILE", str(DATA_DIR / "predicoes.json"))

SERVER_HOST = os.getenv("HOST", "0.0.0.0")
SERVER_PORT = int(os.getenv("PORT", "8000"))
DEBUG_MODE = os.getenv("DEBUG", "false").lower() == "true"

# "markdown" (recomendado) ou "plain"
ASSISTANT_RENDER_FORMAT = os.getenv("ASSISTANT_RENDER_FORMAT", "markdown")

app = Flask(__name__)
CORS(app)

alert_service = AlertService()
assistant_service = AssistantService(alert_service=alert_service, render_format=ASSISTANT_RENDER_FORMAT)


# ============================================================
# Helpers
# ============================================================

GREETINGS_RE = re.compile(
    r"^\s*(oi|ol[aá]|bom dia|boa tarde|boa noite|e a[ií]|tudo bem|fala|salve|opa|eae)\b",
    flags=re.I,
)

SMALLTALK_RE = re.compile(
    r"\b(quem é você|o que você faz|pode conversar|vamos conversar|me ajuda|me ajude|como funciona|o que consigo perguntar|ajuda)\b",
    flags=re.I,
)

def _is_smalltalk(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return True
    return bool(GREETINGS_RE.search(t) or SMALLTALK_RE.search(t))


def _load_predictions() -> Dict[str, Any]:
    with open(PREDICTIONS_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def _first_building_key(predictions_data: Dict[str, Any]) -> Optional[str]:
    buildings = (predictions_data or {}).get("buildings", {}) or {}
    return next(iter(buildings.keys()), None)


def resolve_building_key_from_text(predictions_data: Dict[str, Any], text: str) -> Optional[str]:
    buildings = (predictions_data or {}).get("buildings", {}) or {}
    if not buildings:
        return None

    t = (text or "").lower()
    best_key = None
    best_len = 0

    for k, b in buildings.items():
        name = (b.get("name") or k).strip().lower()
        if not name:
            continue

        # match nome completo e sem "torre "
        candidates = [name]
        if name.startswith("torre "):
            candidates.append(name.replace("torre ", "", 1).strip())

        for cand in candidates:
            if cand and cand in t and len(cand) > best_len:
                best_len = len(cand)
                best_key = k

    return best_key


def _fast_smalltalk_response(
    predictions_data: Dict[str, Any],
    building_key: str,
    mode: str,
    date: Optional[str],
    filterKey: Optional[str],
    nlu_debug: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    b = (predictions_data.get("buildings") or {}).get(building_key) or {}
    bname = b.get("name") or building_key

    title = "Assistente IA"
    answer = f"Olá! Como posso ajudar você hoje em {bname}?"
    bullets = [
        "Exemplos de perguntas:",
        "- Como estamos hoje?",
        "- Qual melhor horário?",
        "- Quais andares mais vazios?",
        "- Qual melhor torre agora?",
        "- Compare torres",
        "- Curva diária",
        "- Se eu for às 10h, como fica?",
        "- Próximos dias / próxima semana",
    ]

    resp = {
        "ok": True,
        "intent": "chat",
        "title": title,
        "answer": answer,
        "bullets": bullets,
        "confidence": 0.95,
        "context": {
            "building_key": building_key,
            "building_name": bname,
            "mode": mode,
            "date": date,
            "filterKey": filterKey,
        },
        "suggestions": ["exec_summary", "best_time", "best_floor", "best_day", "forecast_outlook"],
    }
    if nlu_debug:
        resp["llm"] = nlu_debug  # compat com frontend
    return resp


def check_data_files() -> None:
    if not os.path.exists(PREDICTIONS_FILE):
        raise FileNotFoundError(f"Arquivo não encontrado: {PREDICTIONS_FILE}")


# ============================================================
# Routes
# ============================================================

@app.get("/health")
def health():
    return jsonify(
        {
            "ok": True,
            "service": "apice-assistant",
            "version": "4.0.0",
            "predictions_file": PREDICTIONS_FILE,
            "server_time": datetime.now().isoformat(timespec="seconds"),
        }
    )


@app.post("/api/assistant")
def assistant_api():
    body = request.get_json(silent=True) or {}

    # entrada básica
    text = (body.get("text") or "").strip()
    intent = (body.get("intent") or "auto").strip()  # auto = roteamento interno
    mode = (body.get("mode") or "today").strip()
    date = body.get("date")
    filterKey = body.get("filterKey")
    include_context_pack = bool(body.get("include_context_pack"))
    dashboard_context = body.get("dashboard_context") if isinstance(body.get("dashboard_context"), dict) else None

    if mode not in ("today", "history", "forecast"):
        mode = "today"

    predictions_data = _load_predictions()

    # building_key: se não vier, tenta resolver do texto; se ainda não, pega o 1º do JSON
    building_key = body.get("building_key") or body.get("buildingKey")
    if not building_key:
        building_key = resolve_building_key_from_text(predictions_data, text) or _first_building_key(predictions_data)

    if not building_key:
        return jsonify({"ok": False, "error": "no_buildings", "message": "Nenhum prédio encontrado no JSON."}), 500

    # override do prédio se o texto citou outra torre explicitamente
    override_key = resolve_building_key_from_text(predictions_data, text)
    if override_key:
        building_key = override_key

    # smalltalk rápido
    if intent in ("auto", "chat") and _is_smalltalk(text):
        nlu_debug = {"intent": "chat", "mode": "today", "date": None, "floor": None, "confidence": 0.95}
        resp = _fast_smalltalk_response(
            predictions_data, building_key, mode, date, filterKey, nlu_debug=nlu_debug
        )
        if include_context_pack or dashboard_context:
            resp["context_pack"] = assistant_service.build_context_pack(
                predictions_data=predictions_data,
                building_key=building_key,
                mode=mode,
                date=date,
                filterKey=filterKey,
                dashboard_context=dashboard_context,
                max_days=14,
                include_floor_forecast=True,
            )
        return jsonify(resp)

    # tudo passa pelo motor determinístico
    routed_intent = "auto" if intent in ("auto", "chat") else intent
    resp = assistant_service.answer(
        predictions_data=predictions_data,
        intent=routed_intent,
        building_key=building_key,
        mode=mode,
        date=date,
        filterKey=filterKey,
        text=text,
        dashboard_context=dashboard_context,
    )

    # Debug (mantém a chave "llm" só por compat com o frontend)
    resp["llm"] = {
        "intent": resp.get("intent"),
        "mode": resp.get("context", {}).get("mode", mode),
        "date": resp.get("context", {}).get("date", date),
        "confidence": resp.get("confidence", 0.75),
        "floor": resp.get("meta", {}).get("floor") if isinstance(resp.get("meta"), dict) else None,
    }

    if include_context_pack or dashboard_context:
        resp["context_pack"] = assistant_service.build_context_pack(
            predictions_data=predictions_data,
            building_key=building_key,
            mode=resp.get("context", {}).get("mode", mode),
            date=resp.get("context", {}).get("date", date),
            filterKey=filterKey,
            dashboard_context=dashboard_context,
            max_days=14,
            include_floor_forecast=True,
        )

    return jsonify(resp)


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("🏦 ÁPICE - SERVIDOR DE WORKPLACE INTELLIGENCE")
    print("=" * 70)
    print("Versão: 4.0.0 - determinístico (sem LLM)")
    print(f"📂 Base: {BASE_DIR}")
    print("=" * 70)

    check_data_files()
    app.run(host=SERVER_HOST, port=SERVER_PORT, debug=DEBUG_MODE)
