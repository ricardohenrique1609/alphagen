# backend/server.py
"""
========================================
ÁPICE SERVER - ITAÚ WORKPLACE INTELLIGENCE
========================================
Servidor Flask que serve dados para o frontend.
Versão: 3.3.2 - Roteamento híbrido (smalltalk fast + dashboard skills)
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

try:
    from services.nlu_llm import LLMInterpreter
except Exception as e:
    LLMInterpreter = None
    print(f"⚠️ Falha ao importar LLMInterpreter: {e}")

try:
    from services.llm_chat_service import LLMChatService
except Exception as e:
    LLMChatService = None
    print(f"⚠️ Falha ao importar LLMChatService: {e}")


app = Flask(__name__)
CORS(app)

alert_service = AlertService()
assistant_service = AssistantService(alert_service)

MODEL_PATH = Path(BASE_DIR) / "data" / "models" / "qwen2.5-3b-instruct-q4_k_m.gguf"

llm_interpreter = None
llm_chat = None

# =========================
# Heurísticas: smalltalk x dashboard
# =========================
GREETINGS_RE = re.compile(
    r"^\s*(oi|ol[aá]|bom dia|boa tarde|boa noite|e a[ií]|tudo bem|fala|salve|opa|eae)\b",
    flags=re.I,
)
SMALLTALK_RE = re.compile(
    r"\b(quem é você|o que você faz|pode conversar|vamos conversar|me ajuda|me ajude|como funciona|o que consigo perguntar|quem somos n[oó]s|quem somos)\b",
    flags=re.I,
)
DASH_RE = re.compile(
    r"\b(ocupa[cç][aã]o|lot[aá]d|pico|andar|piso|torre|pr[eé]dio|alerta|risco|capacidade|melhor hor[aá]rio|previs[aã]o|forecast|tend[eê]ncia|resumo)\b",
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


def _should_load_model_once() -> bool:
    if not DEBUG_MODE:
        return True
    return os.environ.get("WERKZEUG_RUN_MAIN") == "true"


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
    llm_debug: Optional[dict] = None,
):
    building_name = _get_building_name(predictions_data, building_key)
    answer = f"Bom dia! 👋 Como posso ajudar você hoje na **{building_name}**?"
    bullets = [
        "Exemplos: **Como estamos hoje?**, **Qual melhor horário?**, **Quais andares mais vazios?**",
        "Você também pode pedir: **Qual melhor torre hoje?** ou **Tendência do mês**.",
    ]
    resp = {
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
    }
    if llm_debug:
        resp["llm"] = llm_debug
    return resp


def _should_chat_use_llm(text: str) -> bool:
    # se não é dashboard e não é smalltalk, aí sim pode usar LLM (perguntas gerais)
    return (not _looks_dashboard(text)) and (not _is_smalltalk(text))


if _should_load_model_once():
    if MODEL_PATH.exists():
        if LLMInterpreter:
            try:
                llm_interpreter = LLMInterpreter(str(MODEL_PATH), n_threads=8)
                print(f"🧠 NLU (LLMInterpreter) carregado: {MODEL_PATH.name}")
            except Exception as e:
                llm_interpreter = None
                print(f"⚠️ Não consegui carregar o NLU: {e}")

        if LLMChatService:
            try:
                llm_chat = LLMChatService(
                    str(MODEL_PATH),
                    n_threads=8,
                    n_ctx=2048,
                    n_batch=256,
                    temperature=0.2,
                    top_p=0.9,
                )
                print(f"🤖 IA (LLMChatService) carregada: {MODEL_PATH.name}")
            except Exception as e:
                llm_chat = None
                print(f"⚠️ Não consegui carregar a IA (chat): {e}")
    else:
        print(f"⚠️ LLM não encontrado em: {MODEL_PATH} (IA desativada)")
else:
    print("ℹ️ Flask reloader: pulando load do modelo no processo pai.")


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
            "version": "3.3.2",
            "predictions_available": predictions_available,
            "timestamp": datetime.now().isoformat(),
            "data_reference_date": metadata.get("reference_date", "N/A"),
            "data_source": metadata.get("data_source", "N/A"),
            "llm_loaded": bool(llm_chat),
            "llm_model": MODEL_PATH.name if llm_chat else None,
            "nlu_loaded": bool(llm_interpreter),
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
    history = body.get("history")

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
    # 1) Smalltalk: sempre rápido e bom
    # =========================
    if (intent in ("auto", "chat")) and _is_smalltalk(text):
        llm_debug = {
            "intent": "chat",
            "mode": "today",
            "date": None,
            "floor": None,
            "confidence": 0.95,
        }
        resp = _fast_smalltalk_response(
            predictions_data, building_key, mode, date, filterKey, llm_debug=llm_debug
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

    # =========================
    # 2) Se parece dashboard, NUNCA vai para chat LLM
    # =========================
    if intent in ("auto", "chat") and _looks_dashboard(text):
        # deixa o AssistantService roteador por texto decidir (exec_summary, best_time, best_floor, best_building, month_trend etc.)
        resp = assistant_service.answer(
            predictions_data=predictions_data,
            intent="auto",
            building_key=building_key,
            mode=mode,
            date=date,
            filterKey=filterKey,
            text=text,
            dashboard_context=dashboard_context,
        )
        resp["llm"] = {
            "intent": resp.get("intent"),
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

    # =========================
    # 3) AUTO normal (não-dashboard): NLU decide. Se virar chat, pode usar LLM.
    # =========================
    llm_debug = None
    if intent == "auto":
        if llm_interpreter:
            parsed = llm_interpreter.interpret(
                text=text,
                context={
                    "building_key": building_key,
                    "mode": mode,
                    "date": date,
                    "filterKey": filterKey,
                },
            )
            llm_debug = parsed
            intent = parsed.get("intent", "exec_summary") or "exec_summary"
            mode = parsed.get("mode", mode) or mode
            date = parsed.get("date", date) or date
        else:
            # sem NLU: cai em chat/skills fallback
            intent = "chat"

    # =========================
    # 4) CHAT (não-dashboard, não-smalltalk): usa LLM (opcional)
    # =========================
    if intent == "chat" and _should_chat_use_llm(text):
        if not llm_chat:
            return (
                jsonify(
                    {
                        "ok": False,
                        "error": "llm_not_available",
                        "message": "IA local não carregada.",
                    }
                ),
                503,
            )

        # contexto mínimo para chat genérico
        bundle = {
            "assistant": "ÁPICE",
            "scope": "Workplace Intelligence",
            "building": _get_building_name(predictions_data, building_key),
        }

        resp = llm_chat.chat(
            user_text=text,
            context_bundle=bundle,
            history=history if isinstance(history, list) else None,
            max_tokens=180,
        )
        resp["ok"] = True
        resp["intent"] = "chat"
        if llm_debug:
            resp["llm"] = llm_debug
        resp["context"] = {
            "building_key": building_key,
            "mode": mode,
            "date": date,
            "filterKey": filterKey,
        }
        return jsonify(resp)

    # =========================
    # 5) Skills diretas (chips)
    # =========================
    resp = assistant_service.answer(
        predictions_data=predictions_data,
        intent=intent,
        building_key=building_key,
        mode=mode,
        date=date,
        filterKey=filterKey,
        text=text,
        dashboard_context=dashboard_context,
    )
    if llm_debug:
        resp["llm"] = llm_debug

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
    print("Versão: 3.3.2 - Roteamento híbrido")
    print(f"📂 Base: {BASE_DIR}")
    print("=" * 70)

    check_data_files()
    app.run(host=SERVER_HOST, port=SERVER_PORT, debug=DEBUG_MODE)
