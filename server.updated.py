# backend/server.py
"""
========================================
ÁPICE SERVER - ITAÚ WORKPLACE INTELLIGENCE
========================================
Servidor Flask que serve dados para o frontend.

VERSÃO (LLM-FREE):
- ✅ Smalltalk fast path
- ✅ Assistente 100% determinístico (AssistantService)
- ✅ Interpretação de texto via regras (dentro do AssistantService)
========================================
"""

from flask import Flask, jsonify, request
from flask_cors import CORS
import json
import os
import unicodedata
import re
from datetime import datetime
from pathlib import Path
from typing import Optional

from config import PREDICTIONS_FILE, SERVER_HOST, SERVER_PORT, DEBUG_MODE, BASE_DIR
from services.alert_service import AlertService
from services.assistant_service import AssistantService

app = Flask(__name__)
CORS(app)

alert_service = AlertService()
assistant_service = AssistantService(alert_service)

# =========================
# Heurísticas: smalltalk x dashboard
# =========================
GREETINGS_RE = re.compile(
    r"^\s*(oi|ol[aá]|bom dia|boa tarde|boa noite|e a[ií]|tudo bem|fala|salve|opa|eae)\b",
    flags=re.I,
)
SMALLTALK_RE = re.compile(
    r"\b(quem é você|o que você faz|pode conversar|vamos conversar|me ajuda|me ajude|como funciona|o que consigo perguntar|exemplos|comandos|help|ajuda)\b",
    flags=re.I,
)
DASH_RE = re.compile(
    r"\b(ocupa[cç][aã]o|lot[aá]d|pico|andar|piso|torre|pr[eé]dio|alerta|risco|capacidade|melhor hor[aá]rio|previs[aã]o|forecast|tend[eê]ncia|resumo|curva)\b",
    flags=re.I,
)


def _is_smalltalk(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return True
    return bool(GREETINGS_RE.search(t) or SMALLTALK_RE.search(t))


def _looks_dashboard(text: str) -> bool:
    t = (text or "").strip()
    return bool(DASH_RE.search(t))


def _norm(s: str) -> str:
    s = (s or "").strip().lower()
    s = unicodedata.normalize("NFKD", s)
    s = "".join([c for c in s if not unicodedata.combining(c)])
    s = s.replace("-", " ").replace("_", " ")
    s = " ".join(s.split())
    return s


def resolve_building_key_from_text(predictions_data: dict, text: str) -> Optional[str]:
    t = _norm(text)
    if not t:
        return None

    buildings = (predictions_data or {}).get("buildings", {}) or {}
    best_key = None
    best_len = 0
    for k, b in buildings.items():
        name = _norm((b or {}).get("name", ""))
        if not name:
            continue
        if name in t and len(name) > best_len:
            best_key = k
            best_len = len(name)
        name2 = name.replace("torre ", "")
        if name2 and name2 in t and len(name2) > best_len:
            best_key = k
            best_len = len(name2)
    return best_key


def _get_building_name(predictions_data: dict, building_key: str) -> str:
    b = ((predictions_data or {}).get("buildings", {}) or {}).get(building_key) or {}
    return b.get("name", building_key)


def _fast_smalltalk_response(
    predictions_data: dict,
    building_key: str,
    mode: str,
    date: Optional[str],
    filterKey: Optional[str],
):
    building_name = _get_building_name(predictions_data, building_key)
    answer = f"Olá! 👋 Como posso ajudar você hoje na **{building_name}**?"
    bullets = [
        "Exemplos: **Como estamos hoje?**, **Qual melhor horário?**, **Quais andares mais vazios?**",
        "Você também pode pedir: **Qual melhor torre agora?**, **Compare torres**, **Curva diária**, **Se eu for às 10h...**",
    ]
    return {
        "ok": True,
        "title": "Assistente IA",
        "answer": answer,
        "bullets": bullets,
        "confidence": 0.95,
        "meta": {"fast_path": "smalltalk"},
        "intent": "chat",
        "context": {
            "building_key": building_key,
            "mode": mode,
            "date": date,
            "filterKey": filterKey,
        },
        "llm": {
            "intent": "rules",
            "mode": mode,
            "date": date,
            "confidence": 0.95,
        },
    }


def check_data_files():
    if not PREDICTIONS_FILE.exists():
        print("\n" + "=" * 70)
        print("⚠️  AVISO: Arquivo de previsões não encontrado")
        print("=" * 70)
        print(f"   Esperado em: {PREDICTIONS_FILE}")
        print("\n💡 Execute o pipeline primeiro:")
        print("   1. python pipeline/data_processor.py")
        print("   2. python pipeline/train_model.py")
        print("   3. python pipeline/generate_predictions.py")
        print("=" * 70)
        return False
    return True


@app.route("/api/health", methods=["GET"])
def health():
    predictions_available = PREDICTIONS_FILE.exists()
    metadata = {}
    if predictions_available:
        try:
            with open(PREDICTIONS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                metadata = data.get("metadata", {})
        except Exception:
            pass

    return jsonify(
        {
            "status": "online",
            "version": "3.4.0-llmfree",
            "predictions_available": predictions_available,
            "timestamp": datetime.now().isoformat(),
            "data_reference_date": metadata.get("reference_date", "N/A"),
            "data_source": metadata.get("data_source", "N/A"),
            "llm_loaded": False,
            "llm_model": None,
            "nlu_loaded": False,
        }
    )


@app.route("/api/predicoes.json", methods=["GET"])
def get_predictions():
    if not PREDICTIONS_FILE.exists():
        return (
            jsonify({"error": "Arquivo de previsões não encontrado", "buildings": {}}),
            503,
        )
    with open(PREDICTIONS_FILE, "r", encoding="utf-8") as f:
        return jsonify(json.load(f))


@app.route("/api/alertas.json", methods=["GET"])
def get_alerts():
    if not PREDICTIONS_FILE.exists():
        return jsonify(alert_service._empty_response())
    with open(PREDICTIONS_FILE, "r", encoding="utf-8") as f:
        predictions_data = json.load(f)
    return jsonify(alert_service.generate_alerts(predictions_data))


@app.route("/api/assistant", methods=["POST"])
def assistant():
    if not PREDICTIONS_FILE.exists():
        return (
            jsonify(
                {
                    "ok": False,
                    "error": "predictions_not_found",
                    "message": "Arquivo de previsões não encontrado.",
                }
            ),
            503,
        )

    body = request.get_json(silent=True) or {}

    intent = (body.get("intent") or "").strip() or "exec_summary"
    text = body.get("text") or ""
    building_key = (body.get("building_key") or "").strip()
    mode = (body.get("mode") or "today").strip()
    date = body.get("date")
    filterKey = body.get("filterKey")

    dashboard_context = body.get("dashboard_context")
    include_context_pack = bool(body.get("include_context_pack", False))

    if not building_key:
        return (
            jsonify(
                {
                    "ok": False,
                    "error": "bad_request",
                    "message": "Campos obrigatórios: building_key",
                }
            ),
            400,
        )

    if mode not in ("today", "history", "forecast"):
        mode = "today"

    with open(PREDICTIONS_FILE, "r", encoding="utf-8") as f:
        predictions_data = json.load(f)

    override_key = resolve_building_key_from_text(predictions_data, text)
    if override_key and override_key != building_key:
        building_key = override_key

    # =========================
    # 1) Smalltalk: sempre rápido
    # =========================
    if intent in ("auto", "chat") and _is_smalltalk(text):
        resp = _fast_smalltalk_response(predictions_data, building_key, mode, date, filterKey)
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

    # =========================
    # 2) Tudo vai para skills determinísticas
    # =========================
    # - intent auto/chat => roteador por texto dentro do AssistantService
    # - intent específico (chips) => executa direto
    effective_intent = "auto" if intent in ("auto", "chat") else intent

    resp = assistant_service.answer(
        predictions_data=predictions_data,
        intent=effective_intent,
        building_key=building_key,
        mode=mode,
        date=date,
        filterKey=filterKey,
        text=text,
        dashboard_context=dashboard_context,
    )

    # debug leve (compatível com UI existente)
    resp["llm"] = {
        "intent": resp.get("intent") or effective_intent,
        "mode": resp.get("context", {}).get("mode", mode),
        "date": resp.get("context", {}).get("date", date),
        "confidence": resp.get("confidence", 0.75),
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
    print("Versão: 3.4.0-llmfree")
    print(f"📂 Base: {BASE_DIR}")
    print("=" * 70)

    check_data_files()
    app.run(host=SERVER_HOST, port=SERVER_PORT, debug=DEBUG_MODE)
