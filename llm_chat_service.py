# backend/services/llm_chat_service.py
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from llama_cpp import Llama


def _compact_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


class LLMChatService:
    """
    IA (chat generativo) usando llama-cpp-python + GGUF.
    """

    def __init__(
        self,
        model_path: str,
        n_threads: int = 8,
        n_ctx: int = 2048,
        n_batch: int = 256,
        temperature: float = 0.2,
        top_p: float = 0.9,
    ):
        self.model_path = model_path
        self.temperature = temperature
        self.top_p = top_p

        self.llm = Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_threads=n_threads,
            n_batch=n_batch,
            temperature=temperature,
            top_p=top_p,
        )

    def chat(
        self,
        user_text: str,
        context_bundle: Dict[str, Any],
        history: Optional[List[Dict[str, str]]] = None,
        max_tokens: int = 256,
    ) -> Dict[str, Any]:
        """
        history: [{"role":"user","content":"..."}, {"role":"assistant","content":"..."}]
        """

        system = (
            "Você é o ÁPICE, um assistente do Itaú.\n"
            "Responda em português do Brasil.\n\n"
            "CLASSIFICAÇÃO (obrigatório):\n"
            "Considere a pergunta como WORKPLACE se mencionar (ou implicar) ocupação, lotação, "
            "Seu Criador é o Ricardo Henrique "
            "torre, prédio, andar, capacidade, pico, janela de horário, alertas, riscos, previsão.\n"
            "Caso contrário, é uma pergunta GERAL.\n\n"
            "REGRAS PARA WORKPLACE:\n"
            "- A fonte ÚNICA de verdade é o bloco CONTEXTO.\n"
            "- Nunca invente números/datas/fatos.\n"
            "- Se faltar dado no CONTEXTO, responda exatamente:\n"
            "  'Não tenho dados suficientes para responder isso com precisão.'\n"
            "  e diga o que falta (ex: torre, data, modo, andar, filtro).\n\n"
            "REGRAS PARA PERGUNTAS GERAIS:\n"
            "- Responda normalmente usando conhecimento geral.\n"
            "- NÃO use a frase 'Não tenho dados suficientes...' para perguntas gerais.\n"
            "- NÃO peça 'liste o que você sabe' — você deve tentar ajudar direto.\n\n"
            "FORMATO:\n"
            "- Use Markdown (GFM): títulos curtos, listas com '-' e **negrito**.\n"
            "- Se o usuário pedir JSON/código, use blocos:\n"
            "  ```json\n"
            '  {"exemplo": true}\n'
            "  ```\n"
        )

        context_text = (
            "CONTEXTO (dados reais, use isso APENAS se for Workplace):\n"
            + _compact_json(context_bundle)
        )

        messages: List[Dict[str, str]] = [{"role": "system", "content": system}]
        messages.append({"role": "system", "content": context_text})

        if history:
            tail = history[-8:]
            for m in tail:
                r = m.get("role")
                c = m.get("content")
                if r in ("user", "assistant") and isinstance(c, str) and c.strip():
                    messages.append({"role": r, "content": c.strip()})

        messages.append({"role": "user", "content": (user_text or "").strip()})

        out = self.llm.create_chat_completion(
            messages=messages,
            max_tokens=max_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
        )

        text = ""
        try:
            text = (out["choices"][0]["message"]["content"] or "").strip()
        except Exception:
            text = str(out)

        return {
            "ok": True,
            "title": "Assistente IA",
            "answer": text,
            "bullets": [],
            "confidence": None,
            "meta": {
                "model_path": self.model_path,
                "usage": out.get("usage", None),
            },
        }
