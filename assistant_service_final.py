# backend/services/assistant_service.py
"""
AssistantService
================
Motor determinístico de respostas (sem LLM) usando:
- predicoes.json (buildings/floors/historical/forecast/stats/hierarchy_ratios)
- AlertService (riscos/ações)
Gera respostas estruturadas para o frontend.

UPGRADES:
- ✅ "unknown": quando for fora de escopo ou sem dados, NÃO responde resumo genérico.
- ✅ "compare_buildings": compara 2+ torres citadas no texto.
- ✅ "month_trend": tendência do mês com dados (histórico do mês; fallback forecast).
"""

from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple
import re

SEVERITY_ORDER = {"critical": 0, "warning": 1, "info": 2}

DEFAULT_HOURLY_WEIGHTS = [
    0.28,  # 07
    0.42,  # 08
    0.60,  # 09
    0.82,  # 10
    0.78,  # 11
    0.60,  # 12
    0.68,  # 13
    0.80,  # 14
    0.74,  # 15
    0.62,  # 16
    0.48,  # 17
    0.34,  # 18
    0.26,  # 19
]

HOURS = list(range(7, 20))

SCOPE_HINT_RE = re.compile(
    r"\b(ocupac[aã]o|lota[cç][aã]o|pessoas|andar|piso|torre|pr[eé]dio|predio|pico|janela|hor[aá]rio|forecast|previs[aã]o|alerta|risco|capacidade|headroom|tend[eê]ncia|tendencia|trend|ranking)\b",
    flags=re.I,
)

COMPARE_SIGNAL_RE = re.compile(
    r"\b(compare|comparar|versus|vs|\bx\b)\b",
    flags=re.I,
)

COMPARATIVE_ADJ_RE = re.compile(
    r"\b(mais\s+vazi\w*|mais\s+chei\w*|menos\s+chei\w*|mais\s+lotad\w*|menos\s+lotad\w*|mais\s+ocupad\w*|menos\s+ocupad\w*)\b",
    flags=re.I,
)

BEST_BUILDING_RE = re.compile(
    r"\b(melhor\s+(?:torre|pr[eé]dio|predio)|pior\s+(?:torre|pr[eé]dio|predio)|qual\s+(?:torre|pr[eé]dio|predio)|ranking|top\s*\d*\s*(?:torres|pr[eé]dios|predios))\b",
    flags=re.I,
)

MONTH_TREND_RE = re.compile(
    r"\b(tend[eê]ncia|tendencia|trend).*(m[eê]s|mes)\b|\b(m[eê]s|mes).*(tend[eê]ncia|tendencia|trend)\b",
    flags=re.I,
)


FORECAST_OUTLOOK_RE = re.compile(
    r"\b(pr[oó]xim\w*\s*(?:\d{1,2}\s*)?(?:dias?|semanas?)|pr[oó]xima\s+semana|semana\s+(?:que\s+vem|seguinte)|dias\s+seguintes|horizonte|outlook)\b",
    flags=re.I,
)


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def safe_div(a: float, b: float) -> float:
    return a / b if b else 0.0


def pct(value: float, capacity: float) -> float:
    return safe_div(value, capacity) * 100.0


def round_int(x: float) -> int:
    return int(round(x))


def parse_date_ymd(date_str: str) -> Optional[datetime]:
    try:
        return datetime.strptime(date_str, "%Y-%m-%d")
    except Exception:
        return None


def parse_date_dmy(date_str: str) -> Optional[datetime]:
    try:
        return datetime.strptime(date_str, "%d/%m/%Y")
    except Exception:
        return None



MONTHS_PT = {
    "jan": 1, "janeiro": 1,
    "fev": 2, "fevereiro": 2,
    "mar": 3, "marco": 3, "março": 3,
    "abr": 4, "abril": 4,
    "mai": 5, "maio": 5,
    "jun": 6, "junho": 6,
    "jul": 7, "julho": 7,
    "ago": 8, "agosto": 8,
    "set": 9, "setembro": 9,
    "out": 10, "outubro": 10,
    "nov": 11, "novembro": 11,
    "dez": 12, "dezembro": 12,
}

WEEKDAY_PT = {
    "segunda": 0, "segunda-feira": 0,
    "terca": 1, "terça": 1, "terça-feira": 1,
    "quarta": 2, "quarta-feira": 2,
    "quinta": 3, "quinta-feira": 3,
    "sexta": 4, "sexta-feira": 4,
    "sabado": 5, "sábado": 5,
    "domingo": 6,
}


def _ref_dt(reference_date: Optional[str]) -> Optional[datetime]:
    if not reference_date:
        return None
    return parse_date_ymd(reference_date)


def _infer_year_for_dm(day: int, month: int, reference_date: Optional[str]) -> int:
    """Infere o ano quando o usuário manda DD/MM sem ano."""
    ref = _ref_dt(reference_date) or datetime.now()
    year = ref.year
    try:
        candidate = datetime(year, month, day)
    except Exception:
        return year

    # Se cair muito no passado em relação ao reference_date, assume próximo ano.
    if (ref - candidate).days > 120:
        year += 1
    return year


def _date_to_ymd(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d")


def normalize_date_any(text_or_date: str, reference_date: Optional[str] = None) -> Optional[str]:
    """
    Aceita:
    - 'YYYY-MM-DD'
    - 'DD/MM/YYYY'
    - 'DD/MM' (infere ano via reference_date)
    - também tenta achar essas datas dentro de um texto.
    """
    s = (text_or_date or "").strip()
    if not s:
        return None

    # 1) formato direto
    dt = parse_date_ymd(s)
    if dt:
        return _date_to_ymd(dt)

    dt = parse_date_dmy(s)
    if dt:
        return _date_to_ymd(dt)

    # 2) achados no texto: YYYY-MM-DD
    m1 = re.search(r"\b(20\d{2})-(\d{2})-(\d{2})\b", s)
    if m1:
        return f"{m1.group(1)}-{m1.group(2)}-{m1.group(3)}"

    # 3) achados no texto: DD/MM/YYYY
    m2 = re.search(r"\b(\d{1,2})/(\d{1,2})/(20\d{2})\b", s)
    if m2:
        dd = int(m2.group(1))
        mm = int(m2.group(2))
        yyyy = int(m2.group(3))
        try:
            return _date_to_ymd(datetime(yyyy, mm, dd))
        except Exception:
            return None

    # 3b) achados no texto: DD/MM/YY (ano com 2 dígitos)
    m2b = re.search(r"\b(\d{1,2})/(\d{1,2})/(\d{2})\b", s)
    if m2b:
        dd = int(m2b.group(1))
        mm = int(m2b.group(2))
        yy = int(m2b.group(3))
        yyyy = 2000 + yy
        try:
            return _date_to_ymd(datetime(yyyy, mm, dd))
        except Exception:
            return None

    # 4) achados no texto: DD/MM (sem ano)
    m3 = re.search(r"\b(\d{1,2})/(\d{1,2})\b", s)
    if m3:
        dd = int(m3.group(1))
        mm = int(m3.group(2))
        yyyy = _infer_year_for_dm(dd, mm, reference_date)
        try:
            return _date_to_ymd(datetime(yyyy, mm, dd))
        except Exception:
            return None

    # 5) 'dia 2' ou 'dia 2 de fevereiro'
    m4 = re.search(r"\bdia\s*(\d{1,2})(?:\s*de\s*([a-zçãéêíóôú]+))?\b", s.lower())
    if m4:
        dd = int(m4.group(1))
        mname = (m4.group(2) or "").strip().lower()
        ref = _ref_dt(reference_date) or datetime.now()
        mm = MONTHS_PT.get(mname) if mname else ref.month
        yyyy = _infer_year_for_dm(dd, mm, reference_date)
        try:
            return _date_to_ymd(datetime(yyyy, mm, dd))
        except Exception:
            return None

    return None


def extract_relative_date(text: str, reference_date: Optional[str]) -> Optional[str]:
    """Resolve hoje/ontem/amanhã/anteontem/depois de amanhã e dias da semana."""
    t = (text or "").strip().lower()
    if not t:
        return None
    ref = _ref_dt(reference_date) or datetime.now()

    if re.search(r"\b(hoje|agora)\b", t):
        return _date_to_ymd(ref)

    if re.search(r"\b(anteontem)\b", t):
        return _date_to_ymd(ref - timedelta(days=2))

    if re.search(r"\b(ontem)\b", t):
        return _date_to_ymd(ref - timedelta(days=1))

    if re.search(r"\b(depois\s+de\s+amanh[aã])\b", t):
        return _date_to_ymd(ref + timedelta(days=2))

    if re.search(r"\b(amanh[aã])\b", t):
        return _date_to_ymd(ref + timedelta(days=1))

    # dia da semana
    for name, w in WEEKDAY_PT.items():
        if re.search(rf"\b{name}\b", t):
            want_next = bool(re.search(r"\b(pr[oó]xim[ao]|que\s+vem|seguinte)\b", t))
            want_prev = bool(re.search(r"\b(passad[ao]|anterior)\b", t))

            cur_w = ref.weekday()
            if want_prev:
                delta = (cur_w - w) % 7
                delta = 7 if delta == 0 else delta
                return _date_to_ymd(ref - timedelta(days=delta))

            # padrão: próximo ocorrência; se for 'próxima', pula 7 se cair hoje
            delta = (w - cur_w) % 7
            if delta == 0 and want_next:
                delta = 7
            return _date_to_ymd(ref + timedelta(days=delta))

    return None


def strip_markdown(s: str) -> str:
    """Remove marcações comuns de markdown (**, __, _, `, [x](y))."""
    if not s:
        return ""
    out = str(s)

    # links
    out = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", out)

    # negrito/itálico
    out = re.sub(r"\*\*(.+?)\*\*", r"\1", out)
    out = re.sub(r"__(.+?)__", r"\1", out)
    out = re.sub(r"(?<!\w)_(.+?)_(?!\w)", r"\1", out)

    # code
    out = out.replace("`", "")

    # limpa múltiplos espaços
    out = re.sub(r"[ \t]{2,}", " ", out).strip()
    return out


def normalize_floor_number(floor_number: Any) -> str:
    s = str(floor_number).strip()
    if s.isdigit():
        return f"{int(s):02d}"
    return s


def normalize_floor_any(text: str) -> Optional[str]:
    """
    Pega coisas como:
    - "1 andar", "1º", "01", "andar 12"
    - "mezanino", "térreo/terreo"
    e devolve label que casa com o JSON (ex: "01", "Mezanino", "00").
    """
    t = (text or "").strip().lower()
    if not t:
        return None

    if re.search(r"\b(mezanino|mez)\b", t):
        return "Mezanino"

    if re.search(r"\b(t[eé]rreo|terreo)\b", t):
        return "00"

    m = re.search(r"\b(?:andar|piso)\s*(\d{1,2})\b", t)
    if not m:
        m = re.search(r"\b(\d{1,2})\s*(?:andar|piso)\b", t)
    if not m:
        m = re.search(r"\b(\d{1,2})\s*(?:º|°)\b", t)
    if not m:
        m = re.search(r"\bpro\s*(\d{1,2})\b", t)

    if m:
        n = int(m.group(1))
        if 0 <= n <= 99:
            return f"{n:02d}"

    return None


def extract_hour_any(text: str) -> Optional[int]:
    """Extrai um horário (0-23) de frases como '10h', 'às 10h', 'por volta de 10h'."""
    t = (text or "").lower()
    m = re.search(r"\b(\d{1,2})\s*h\b", t)
    if not m:
        return None
    h = int(m.group(1))
    if 0 <= h <= 23:
        return h
    return None



def best_two_hour_window(series: List[Dict[str, Any]]) -> Tuple[int, int, float]:
    if len(series) < 2:
        h = series[0]["hour"] if series else 10
        return h, h + 1, series[0]["pct"] if series else 0.0

    best = None
    for i in range(len(series) - 1):
        avg = (series[i]["pct"] + series[i + 1]["pct"]) / 2.0
        if best is None or avg < best[2]:
            best = (series[i]["hour"], series[i + 1]["hour"], avg)
    return best  # type: ignore


def local_peaks(series: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    peaks = []
    for i in range(1, len(series) - 1):
        if (
            series[i]["pct"] >= series[i - 1]["pct"]
            and series[i]["pct"] >= series[i + 1]["pct"]
        ):
            peaks.append(series[i])
    peaks.sort(key=lambda x: x["pct"], reverse=True)
    return peaks


def _linreg_slope(xs: List[float], ys: List[float]) -> float:
    """
    slope da regressão linear simples (y = a + b x).
    Retorna b.
    """
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den else 0.0


@dataclass
class Snapshot:
    building_key: str
    building_name: str
    mode: str  # today/history/forecast
    date: Optional[str]  # YYYY-MM-DD
    filterKey: Optional[str]

    total_people: int
    total_capacity: int
    total_pct: float

    floors: List[Dict[str, Any]]  # [{floor_number, people, capacity, pct}]
    hourly: List[Dict[str, Any]]  # [{hour, people, pct}]

    data_source: str
    reference_date: Optional[str]


class AssistantService:
    def __init__(self, alert_service, *, render_format: str = "markdown"):
        self.alert_service = alert_service
        # render_format:
        # - "markdown": mantém marcações (ex: **negrito**) para o frontend renderizar bonito
        # - "plain": remove marcações de markdown (fallback)
        self.render_format = render_format

    def _meta_reference_date(self, predictions_data: Dict[str, Any]) -> Optional[str]:
        meta = (predictions_data or {}).get("metadata", {}) or {}
        ref = meta.get("reference_date")
        return ref if isinstance(ref, str) else None

    def _infer_mode_from_date(
        self,
        date_ymd: str,
        reference_date: Optional[str],
        fallback_mode: str,
        text: str = "",
    ) -> str:
        """Decide today/history/forecast a partir de date_ymd e reference_date."""
        ref = _ref_dt(reference_date)
        dt = parse_date_ymd(date_ymd)
        if not dt or not ref:
            return fallback_mode

        t = (text or "").lower()
        wants_forecast = bool(re.search(r"\b(previs[aã]o|forecast)\b", t))
        if dt.date() == ref.date():
            # se o usuário explicitamente pediu previsão, mantém forecast; senão, today.
            return "forecast" if wants_forecast else "today"
        return "history" if dt < ref else "forecast"

    def _default_forecast_date(
        self,
        predictions_data: Dict[str, Any],
        building_key: str,
    ) -> Optional[str]:
        """Pega a menor data disponível em forecast para o prédio."""
        buildings = (predictions_data or {}).get("buildings", {}) or {}
        b = buildings.get(building_key) or {}
        floors_dict = b.get("floors", {}) or {}

        dates = set()
        for _, fl in floors_dict.items():
            for d in fl.get("forecast", []) or []:
                if d.get("date"):
                    dates.add(d["date"])
        return min(dates) if dates else None

    def _available_forecast_dates(
        self,
        predictions_data: Dict[str, Any],
        building_key: str,
    ) -> List[str]:
        """Lista ordenada de datas disponíveis em forecast para o prédio."""
        buildings = (predictions_data or {}).get("buildings", {}) or {}
        b = buildings.get(building_key) or {}
        floors_dict = b.get("floors", {}) or {}

        dates = set()
        for _, fl in floors_dict.items():
            for d in fl.get("forecast", []) or []:
                if d.get("date"):
                    dates.add(d["date"])
        return sorted(list(dates))


    def _postprocess_payload(self, payload: Dict[str, Any]) -> Dict[str, Any]:
            """Normaliza strings do payload.

            - Se render_format == "plain": remove markdown (**negrito**, _itálico_, etc.)
            - Caso contrário: mantém markdown para o frontend renderizar e estilizar.
            """
            if not payload or not isinstance(payload, dict):
                return payload

            def _deep(x: Any) -> Any:
                if isinstance(x, str):
                    return strip_markdown(x) if self.render_format == "plain" else x
                if isinstance(x, list):
                    out = []
                    for it in x:
                        v = _deep(it)
                        # mantém items vazios apenas se forem relevantes (ex: 0)
                        if v is None:
                            continue
                        if isinstance(v, str) and not v.strip():
                            continue
                        out.append(v)
                    return out
                if isinstance(x, dict):
                    return {k: _deep(v) for k, v in x.items()}
                return x

            cleaned = _deep(payload)

            # informa ao frontend como renderizar strings (markdown vs plain)
            if isinstance(cleaned, dict):
                cleaned.setdefault("render_format", self.render_format)

            # garantia mínima de campos esperados
            if cleaned.get("suggestions") is None:
                cleaned["suggestions"] = []

            return cleaned

    # Compat: algumas rotas chamam build_context_pack
    def build_context_pack(
        self,
        predictions_data: Dict[str, Any],
        building_key: str,
        mode: str,
        date: Optional[str],
        filterKey: Optional[str],
        dashboard_context: Optional[Dict[str, Any]] = None,
        max_days: int = 14,
        include_floor_forecast: bool = True,
    ) -> Dict[str, Any]:
        pack = self.build_context_bundle(
            predictions_data=predictions_data,
            building_key=building_key,
            mode=mode,
            date=date,
            filterKey=filterKey,
        )

        # Ajusta tamanho do horizonte
        if isinstance(pack.get("forecast_days"), list):
            pack["forecast_days"] = pack["forecast_days"][: max(0, int(max_days or 0))]

        if dashboard_context:
            pack["dashboard_context"] = dashboard_context

        return pack


    # ============================================================
    # CONTEXT (compact) - para o chat
    # ============================================================
    def build_context_bundle(
        self,
        predictions_data: Dict[str, Any],
        building_key: str,
        mode: str,
        date: Optional[str],
        filterKey: Optional[str],
    ) -> Dict[str, Any]:
        """
        UPGRADE: inclui mais "dados úteis" sem explodir o prompt:
        - floors_rank (top 5 vazios/cheios)
        - forecast_days (até 14 dias) quando disponível
        """
        snap = self._build_snapshot(
            predictions_data, building_key, mode, date, filterKey
        )
        if snap is None:
            return {"error": "building_not_found", "building_key": building_key}

        alerts_payload = self.alert_service.generate_alerts(predictions_data)
        building_alerts = self._filter_alerts_for_building(
            alerts_payload.get("alerts", []), snap.building_name
        )

        top_alerts = []
        for a in building_alerts[:5]:
            top_alerts.append(
                {
                    "severity": a.get("severity"),
                    "message": a.get("message"),
                    "target_date": a.get("target_date"),
                    "floor_id": a.get("floor_id"),
                }
            )

        floors_top = [
            {"floor": f["floor_number"], "pct": f["pct"], "people": f["people"]}
            for f in (snap.floors[:5] or [])
        ]

        floors_sorted_by_pct = sorted(snap.floors, key=lambda x: x["pct"])
        floors_empty_top = [
            {"floor": f["floor_number"], "pct": f["pct"], "people": f["people"]}
            for f in floors_sorted_by_pct[:5]
        ]
        floors_full_top = [
            {"floor": f["floor_number"], "pct": f["pct"], "people": f["people"]}
            for f in floors_sorted_by_pct[-5:][::-1]
        ]

        hourly = [{"h": x["hour"], "pct": x["pct"]} for x in (snap.hourly or [])]

        exec_payload = self._intent_exec_summary(
            predictions_data, snap, building_alerts
        )
        best_time_payload = self._intent_best_time(snap, building_alerts)

        # forecast days (se existir)
        forecast_days: List[Dict[str, Any]] = []
        try:
            buildings = (predictions_data or {}).get("buildings", {})
            b = (buildings or {}).get(building_key, {}) or {}
            floors_dict = b.get("floors", {}) or {}
            dates = set()
            for _, fl in floors_dict.items():
                for d in fl.get("forecast", []) or []:
                    if d.get("date"):
                        dates.add(d["date"])
            for dt in sorted(list(dates))[:14]:
                s = self._build_snapshot(
                    predictions_data, building_key, "forecast", dt, filterKey
                )
                if s and s.total_capacity > 0:
                    forecast_days.append(
                        {
                            "date": dt,
                            "people": s.total_people,
                            "pct": round(s.total_pct, 1),
                        }
                    )
        except Exception:
            forecast_days = []

        return {
            "building": snap.building_name,
            "building_key": snap.building_key,
            "mode": snap.mode,
            "date": snap.date,
            "filterKey": snap.filterKey,
            "totals": {
                "people": snap.total_people,
                "capacity": snap.total_capacity,
                "pct": round(snap.total_pct, 1),
            },
            "hourly_pct": hourly,
            "floors_top": floors_top,
            "floors_rank": {"emptiest": floors_empty_top, "fullest": floors_full_top},
            "forecast_days": forecast_days,
            "alerts_top": top_alerts,
            "skills_truth": {
                "exec_summary": exec_payload.get("answer"),
                "best_time": best_time_payload.get("answer"),
            },
            "metadata": {
                "data_source": snap.data_source,
                "reference_date": snap.reference_date,
            },
        }

    # ============================================================
    # Public entry
    # ============================================================
    def answer(
        self,
        predictions_data: Dict[str, Any],
        intent: str,
        building_key: str,
        mode: str,
        date: Optional[str] = None,
        filterKey: Optional[str] = None,
        text: Optional[str] = None,
        dashboard_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        text = text or ""
        at_time_hour = extract_hour_any(text)

        # 0a) Inferir data/modo a partir do texto (corrige DD/MM sem ano e termos como hoje/amanhã)
        reference_date = self._meta_reference_date(predictions_data)

        inferred_date = None
        if text:
            inferred_date = normalize_date_any(text, reference_date=reference_date)
            if not inferred_date:
                inferred_date = extract_relative_date(text, reference_date)

        if inferred_date:
            date = inferred_date
            mode = self._infer_mode_from_date(
                inferred_date, reference_date=reference_date, fallback_mode=mode, text=text
            )
        else:
            # se o usuário pediu "previsão" mas não mandou data, entra no modo forecast e usa a próxima data disponível
            if text and re.search(r"\b(previs[aã]o|forecast)\b", text.lower()) and mode != "forecast":
                mode = "forecast"
                date = (
                    date
                    or self._default_forecast_date(predictions_data, building_key)
                    or reference_date
                )


        # 0) rotas determinísticas especiais por texto
        if text and MONTH_TREND_RE.search(text):
            intent = "month_trend"

        if text and FORECAST_OUTLOOK_RE.search(text):
            intent = "forecast_outlook"
            mode = "forecast"

        if text and COMPARE_SIGNAL_RE.search(text):
            intent = "compare_buildings"

        # 1) Se veio texto livre e intent é genérico, roteia
        if text and intent in ("exec_summary", "free_text", "auto", ""):
            intent = self._detect_intent_from_text(text, predictions_data)

        # 2) Se o texto contém “previsão + andar + data”, força floor_forecast
        if text:
            maybe_floor = normalize_floor_any(text)
            maybe_date = normalize_date_any(text, reference_date=reference_date)

            wants_floor_date_value = (
                maybe_floor
                and maybe_date
                and re.search(
                    r"\b(previs[aã]o|forecast|ocupac[aã]o|lotac[aã]o|qtd|quantas?\s+pessoas|pessoas)\b",
                    text.lower(),
                )
            )
            if wants_floor_date_value:
                intent = "floor_forecast"
                mode = "forecast"
                date = maybe_date

        # 3) Fora de escopo => unknown (não devolve resumo genérico)
        if (
            text
            and not SCOPE_HINT_RE.search(text)
            and intent not in ("chat", "unknown")
        ):
            intent = "unknown"

        snap = self._build_snapshot(
            predictions_data, building_key, mode, date, filterKey
        )
        if snap is None:
            return {
                "ok": False,
                "error": "building_not_found",
                "message": "Prédio não encontrado nos dados.",
            }

        alerts_payload = self.alert_service.generate_alerts(predictions_data)
        building_alerts = self._filter_alerts_for_building(
            alerts_payload.get("alerts", []), snap.building_name
        )

        if intent == "best_time":
            payload = self._intent_best_time(snap, building_alerts)
        elif intent == "top_risks":
            payload = self._intent_top_risks(snap, building_alerts)
        elif intent == "at_time":
            payload = self._intent_at_time(predictions_data, snap, at_time_hour)
        elif intent == "forecast_outlook":
            payload = self._intent_forecast_outlook(predictions_data, snap, building_alerts, text)
        elif intent == "why_peak":
            payload = self._intent_why_peak(snap)
        elif intent == "exec_summary":
            payload = self._intent_exec_summary(predictions_data, snap, building_alerts)
        elif intent == "best_floor":
            payload = self._intent_best_floor(snap)
        elif intent == "best_day":
            payload = self._intent_best_day(predictions_data, snap)
        elif intent == "headroom":
            payload = self._intent_headroom(snap)
        elif intent == "floor_forecast":
            payload = self._intent_floor_forecast(
                predictions_data, building_key, filterKey, text, date
            )
            payload["context"] = {
                "building_key": building_key,
                "building_name": snap.building_name,
                "mode": "forecast",
                "date": payload.get("meta", {}).get("date") or date,
                "filterKey": filterKey,
            }
            payload["ok"] = True
            payload["intent"] = "floor_forecast"
            payload = self._postprocess_payload(payload)
            return payload
        elif intent == "best_building":
            payload = self._intent_best_building(predictions_data, snap, text)
        elif intent == "compare_buildings":
            payload = self._intent_compare_buildings(predictions_data, snap, text)
        elif intent == "month_trend":
            payload = self._intent_month_trend(predictions_data, snap)
        elif intent == "unknown":
            payload = self._intent_unknown(snap, text)
        else:
            payload = self._intent_fallback(snap)

        payload["ok"] = True
        payload["intent"] = intent
        ctx_mode = snap.mode
        ctx_date = snap.date
        if intent in ("best_day", "forecast_outlook"):
            ctx_mode = "forecast"
            ctx_date = (
                ctx_date
                or self._default_forecast_date(predictions_data, snap.building_key)
                or self._meta_reference_date(predictions_data)
            )

        payload["context"] = {
            "building_key": snap.building_key,
            "building_name": snap.building_name,
            "mode": ctx_mode,
            "date": ctx_date,
            "filterKey": snap.filterKey,
        }
        payload = self._postprocess_payload(payload)
        return payload

    # ============================================================
    # NLU determinístico (keywords)
    # ============================================================
    # ============================================================
    # ============================================================
    def _find_buildings_in_text(
        self, predictions_data: Dict[str, Any], text_lower: str
    ) -> List[str]:
        """
        Retorna lista de building_keys citados no texto (ordem por match mais longo).
        """
        buildings = (predictions_data or {}).get("buildings", {}) or {}
        if not buildings:
            return []

        t = (text_lower or "").lower()
        matches: List[Tuple[str, int]] = []
        for k, b in buildings.items():
            name = (b.get("name") or k).strip().lower()
            if not name:
                continue

            if name in t:
                matches.append((k, len(name)))

            if name.startswith("torre "):
                n2 = name.replace("torre ", "", 1).strip()
                if n2 and n2 in t:
                    matches.append((k, len(n2)))

        matches.sort(key=lambda x: x[1], reverse=True)
        out: List[str] = []
        seen = set()
        for k, _ in matches:
            if k not in seen:
                seen.add(k)
                out.append(k)
        return out

    def _detect_intent_from_text(
        self, text: str, predictions_data: Optional[Dict[str, Any]] = None
    ) -> str:
        t = (text or "").strip().lower()
        if not t:
            return "exec_summary"

        # 1) tendências / ranking do mês
        if MONTH_TREND_RE.search(t):
            return "month_trend"

        # 1b) horizonte / próximos dias
        if FORECAST_OUTLOOK_RE.search(t):
            return "forecast_outlook"

        # 2) previsão por andar (date+andar + forecast/previsão é tratado antes no answer)
        if re.search(r"\b(previs[aã]o|forecast)\b", t) and re.search(
            r"\b(andar|piso|º|°|mezanino|t[eé]rreo)\b", t
        ):
            return "floor_forecast"

        # 3) skills clássicas

        # 3a) ponto de horário (ex: "se eu for às 10h", "como fica 14h?")
        h = extract_hour_any(t)
        if h is not None and re.search(r"\b(se\s*eu\s*for|como\s*f(i|í)ca|e\s*se|se\s*eu\s*chegar|por\s*volta|a\s*s?|a\s*s)\b", t) and re.search(
            r"\b(ocupa[cç][aã]o|lot[aá]d|pico|pessoas?|cheio|vazio)\b", t
        ):
            return "at_time"

        if re.search(
            r"\b(melhor\s*hor(a|ário)|que\s*hor(a|ário)|janela|evitar|pico)\b", t
        ):
            return "best_time"

        if re.search(r"\b(risco|alerta|cr[ií]tico|aten[cç][aã]o)\b", t):
            return "top_risks"

        if re.search(r"\b(por\s*qu[eê]|motivo|raz[aã]o).*(pico|10h|lotad)\b", t):
            return "why_peak"

        # andares
        if re.search(
            r"\b(andar|piso).*(vazio|cheio|melhor|menos|mais)\b", t
        ) or re.search(r"\b(qual\s*andar)\b", t):
            return "best_floor"

        # melhor dia (previsão por padrão)
        if re.search(r"\b(qual\s*dia|melhor\s*dia|menos\s*cheio|mais\s*vazio)\b", t):
            return "best_day"

        if re.search(
            r"\b(cabe|falt(a|am)|quant(as|os)\s*pessoas|limite|capacidade)\b", t
        ):
            return "headroom"

        # 4) torres/prédios: comparação vs ranking (best_building)
        mentions_building_word = bool(re.search(r"\b(torre|pr[eé]dio|predio)\b", t))
        explicit_compare = bool(COMPARE_SIGNAL_RE.search(t))
        comparative_adj = bool(COMPARATIVE_ADJ_RE.search(t))

        found_buildings = (
            self._find_buildings_in_text(predictions_data or {}, t)
            if predictions_data
            else []
        )
        has_two_buildings = len(found_buildings) >= 2

        # comparação só quando há 2+ torres citadas ou compare/vs explícito
        if mentions_building_word and (
            explicit_compare or (has_two_buildings and comparative_adj)
        ):
            return "compare_buildings"

        # ranking / melhor torre (inclusive "qual torre mais vazia/cheia" sem citar 2 torres)
        if mentions_building_word and (BEST_BUILDING_RE.search(t) or comparative_adj):
            return "best_building"

        # 5) fora do escopo do dashboard => unknown
        if not SCOPE_HINT_RE.search(t):
            return "unknown"

        return "exec_summary"

    def _build_snapshot(
        self,
        predictions_data: Dict[str, Any],
        building_key: str,
        mode: str,
        date: Optional[str],
        filterKey: Optional[str],
    ) -> Optional[Snapshot]:
        buildings = (predictions_data or {}).get("buildings", {})
        b = buildings.get(building_key)
        if not b:
            return None

        meta = (predictions_data or {}).get("metadata", {})
        data_source = meta.get("data_source", "N/A")
        reference_date = meta.get("reference_date")

        floors_dict = b.get("floors", {}) or {}
        floors_list: List[Dict[str, Any]] = []
        total_people = 0
        total_capacity = 0

        for floor_key, floor in floors_dict.items():
            floor_number = normalize_floor_number(floor.get("floor_number", floor_key))
            stats = floor.get("stats", {}) or {}
            cap = int(stats.get("capacity", 0) or 0)

            if cap <= 0:
                continue

            people = 0

            if mode == "history":
                if not date:
                    continue
                hist_list = floor.get("historical", []) or []
                hist = next((h for h in hist_list if h.get("date") == date), None)
                if not hist:
                    people = 0
                else:
                    if not filterKey:
                        people = int(hist.get("ocupacao", 0) or 0)
                    else:
                        hier = hist.get("hierarchy", {}) or {}
                        people = int(hier.get(filterKey, 0) or 0)

            elif mode == "forecast":
                if not date:
                    continue
                fc_list = floor.get("forecast", []) or []
                fc = next((d for d in fc_list if d.get("date") == date), None)
                base = int((fc or {}).get("predictedCount", 0) or 0)
                if filterKey:
                    ratios = stats.get("hierarchy_ratios", {}) or {}
                    r = float(ratios.get(filterKey, 0) or 0)
                    people = int(round(base * r))
                else:
                    people = base

            else:  # today
                base = int(floor.get("current_ocupacao", 0) or 0)
                if filterKey:
                    ratios = stats.get("hierarchy_ratios", {}) or {}
                    r = float(ratios.get(filterKey, 0) or 0)
                    people = int(round(base * r))
                else:
                    people = base

            p = pct(people, cap)
            floors_list.append(
                {
                    "floor_number": floor_number,
                    "people": people,
                    "capacity": cap,
                    "pct": round(p, 1),
                }
            )
            total_people += people
            total_capacity += cap

        total_pct = pct(total_people, total_capacity)
        hourly = self._make_hourly_curve(
            total_people, total_capacity, building_key=building_key
        )
        floors_list.sort(key=lambda x: x["people"], reverse=True)

        return Snapshot(
            building_key=building_key,
            building_name=b.get("name", building_key),
            mode=mode,
            date=date,
            filterKey=filterKey,
            total_people=total_people,
            total_capacity=total_capacity,
            total_pct=total_pct,
            floors=floors_list,
            hourly=hourly,
            data_source=data_source,
            reference_date=reference_date,
        )

    def _make_hourly_curve(
        self, total_people: int, total_capacity: int, building_key: str
    ) -> List[Dict[str, Any]]:
        w = DEFAULT_HOURLY_WEIGHTS
        avg_w = sum(w) / len(w)
        w_norm = [x / avg_w for x in w]

        base_pct = pct(total_people, total_capacity)
        series = []
        for hour, mult in zip(HOURS, w_norm):
            p = clamp(base_pct * mult, 0.0, 120.0)
            ppl = round_int((p / 100.0) * total_capacity)
            series.append({"hour": hour, "pct": round(p, 1), "people": ppl})
        return series

    # ============================================================
    # Alerts filtering
    # ============================================================
    def _filter_alerts_for_building(
        self, alerts: List[Dict[str, Any]], building_name: str
    ) -> List[Dict[str, Any]]:
        if not alerts:
            return []
        out = []
        name_lower = (building_name or "").lower()
        for a in alerts:
            floor_id = (a.get("floor_id") or "").lower()
            if name_lower and name_lower in floor_id:
                out.append(a)
        out.sort(
            key=lambda x: (
                SEVERITY_ORDER.get(x.get("severity", ""), 9),
                x.get("target_date", ""),
            )
        )
        return out

    # ============================================================
    # Confidence
    # ============================================================
    def _confidence(
        self, snap: Snapshot, building_alerts: List[Dict[str, Any]]
    ) -> float:
        c = 0.72
        if snap.mode == "history":
            c += 0.06
        if snap.mode == "forecast":
            c -= 0.06
        if snap.filterKey and snap.total_people <= 3:
            c -= 0.18
        if len(snap.floors) < 4:
            c -= 0.12
        if snap.data_source == "FORECAST" and snap.mode in ("forecast", "today"):
            c -= 0.08

        crit = sum(1 for a in building_alerts if a.get("severity") == "critical")
        if crit >= 3:
            c -= 0.08

        return float(clamp(c, 0.35, 0.92))

    # ============================================================
    # Intents
    # ============================================================
    def _intent_best_time(
        self, snap: Snapshot, building_alerts: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        series = snap.hourly
        peaks = local_peaks(series)
        peak = peaks[0] if peaks else max(series, key=lambda x: x["pct"])
        win_start, win_end, win_avg = best_two_hour_window(series)

        avoid_start = max(7, peak["hour"] - 1)
        avoid_end = min(19, peak["hour"] + 1)

        has_critical = any(a.get("severity") == "critical" for a in building_alerts)

        bullets = [
            f"Janela mais confortável: **{win_start}h–{win_end}h** (média ~{win_avg:.0f}%).",
            f"Pico estimado: **{peak['hour']}h** (~{peak['pct']:.0f}%). Evite **{avoid_start}h–{avoid_end}h**.",
        ]

        if snap.filterKey:
            bullets.append(
                "Filtro por hierarquia ativo: números consideram apenas o recorte selecionado."
            )

        if has_critical:
            bullets.append(
                "⚠️ Existem alertas **críticos** no prédio — veja “Top riscos” antes de decidir."
            )

        answer = f"Melhor janela: {win_start}h–{win_end}h (~{win_avg:.0f}%). Evite {avoid_start}h–{avoid_end}h (pico {peak['hour']}h)."

        return {
            "title": "Melhor horário para ir",
            "answer": answer,
            "bullets": bullets,
            "confidence": self._confidence(snap, building_alerts),
            "meta": {
                "peak_hour": peak["hour"],
                "peak_pct": peak["pct"],
                "best_window": {
                    "start": win_start,
                    "end": win_end,
                    "avg_pct": round(win_avg, 1),
                },
            },
            "suggestions": [
                "top_risks",
                "why_peak",
                "exec_summary",
                "best_floor",
                "headroom",
            ],
        }


    def _intent_at_time(
        self,
        predictions_data: Dict[str, Any],
        snap: Snapshot,
        hour: Optional[int],
    ) -> Dict[str, Any]:
        """Estimativa pontual: 'se eu for às 10h' (usa a curva horária do snapshot)."""
        if hour is None:
            return {
                "title": "Ocupação por horário",
                "answer": "Eu identifiquei que você quer um horário específico, mas não encontrei o horário (ex: 10h).",
                "bullets": [],
                "confidence": 0.72,
                "suggestions": ["best_time", "exec_summary"],
            }

        series = snap.hourly or []
        if not series:
            return {
                "title": f"Ocupação às {hour}h",
                "answer": "Não encontrei a curva horária para este prédio/recorte.",
                "bullets": [],
                "confidence": 0.65,
                "suggestions": ["exec_summary", "best_time"],
            }

        # ponto do horário (ou o mais próximo)
        best = min(series, key=lambda x: abs(int(x.get("hour", hour)) - hour))
        h0 = int(best.get("hour", hour))
        pct = float(best.get("pct", snap.total_pct))
        ppl = int(best.get("people", snap.total_people))
        cap = int(snap.total_capacity or 0)

        peak = max(series, key=lambda x: x.get("pct", 0)) if series else {"hour": h0, "pct": pct}
        win_start, win_end, win_avg = best_two_hour_window(series) if series else (h0, h0 + 1, pct)

        # contexto rápido: dia anterior / próximo dia (forecast)
        ctx = []
        if snap.mode == "forecast" and snap.date:
            bkey = snap.building_key
            dates = self._available_forecast_dates(predictions_data, bkey)
            if dates:
                try:
                    i = dates.index(snap.date)
                except ValueError:
                    i = -1
                if i > 0:
                    prev_d = dates[i - 1]
                    prev = self._build_snapshot(predictions_data, bkey, mode="forecast", date=prev_d, filterKey=snap.filterKey)
                    if prev:
                        ctx.append(f"Dia anterior ({prev_d}): {prev.total_pct:.0f}%")
                if i >= 0 and i + 1 < len(dates):
                    next_d = dates[i + 1]
                    nxt = self._build_snapshot(predictions_data, bkey, mode="forecast", date=next_d, filterKey=snap.filterKey)
                    if nxt:
                        ctx.append(f"Próximo dia ({next_d}): {nxt.total_pct:.0f}%")

        bullets = [
            f"Prédio: {snap.building_name} • Modo: {snap.mode} • Data: {snap.date or 'N/A'}.",
            f"Estimativa às {h0}h: {pct:.0f}% ({ppl:,}/{cap:,}).",
            f"Pico do dia: {int(peak.get('hour', h0))}h (~{float(peak.get('pct', pct)):.0f}%).",
            f"Melhor janela (2h): {win_start}h–{win_end}h (~{win_avg:.0f}%).",
        ]
        bullets.extend(ctx)

        if snap.filterKey:
            bullets.append("Resultado considera apenas o recorte hierárquico selecionado (filterKey).")

        answer = f"Às {h0}h, a estimativa é ~{pct:.0f}% no {snap.building_name}. Pico do dia tende a ser {int(peak.get('hour', h0))}h; melhor janela é {win_start}h–{win_end}h."

        return {
            "title": f"Ocupação às {h0}h",
            "answer": answer,
            "bullets": bullets,
            "confidence": 0.74,
            "meta": {"hour": h0, "pct": pct, "people": ppl, "capacity": cap},
            "suggestions": ["best_time", "best_floor", "top_risks", "exec_summary"],
        }

    def _intent_top_risks(
        self, snap: Snapshot, building_alerts: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        top = building_alerts[:3]
        if not top:
            return {
                "title": "Maiores riscos do dia",
                "answer": "Nenhum alerta relevante encontrado para este prédio no horizonte disponível.",
                "bullets": [
                    "Sem alertas críticos/atenção no momento.",
                    "Sugestão: verifique “Resumo executivo” para números gerais.",
                ],
                "confidence": self._confidence(snap, building_alerts),
                "meta": {"count": 0},
                "suggestions": [
                    "exec_summary",
                    "best_building",
                    "best_time",
                    "why_peak",
                    "headroom",
                ],
            }

        bullets = []
        for a in top:
            sev = a.get("severity", "info").upper()
            msg = a.get("message", "")
            actions = (a.get("suggested_actions", []) or [])[:2]
            action_txt = " | ".join(actions) if actions else "Sem ação recomendada"
            bullets.append(f"**{sev}** — {msg} • _{action_txt}_")

        return {
            "title": "Maiores riscos do dia",
            "answer": f"{len(top)} risco(s) prioritário(s) para {snap.building_name}.",
            "bullets": bullets,
            "confidence": self._confidence(snap, building_alerts),
            "meta": {"count": len(building_alerts), "top": [a.get("id") for a in top]},
            "suggestions": ["exec_summary", "best_time", "why_peak", "best_floor"],
        }

    def _intent_why_peak(self, snap: Snapshot) -> Dict[str, Any]:
        series = snap.hourly
        peaks = local_peaks(series)
        peak1 = peaks[0] if peaks else max(series, key=lambda x: x["pct"])
        peak2 = peaks[1] if len(peaks) > 1 else None

        top_floors = snap.floors[:3]
        top1 = snap.floors[:1]
        share3 = (
            safe_div(sum(f["people"] for f in top_floors), snap.total_people) * 100.0
            if snap.total_people
            else 0.0
        )
        share1 = (
            safe_div(sum(f["people"] for f in top1), snap.total_people) * 100.0
            if snap.total_people
            else 0.0
        )

        bullets = [
            f"O pico aparece em **{peak1['hour']}h** por padrão de entrada corporativa (meio da manhã).",
            "Seus maiores contribuintes (proxy): "
            + ", ".join([f"{f['floor_number']}º ({f['pct']:.0f}%)" for f in top_floors])
            + ".",
            f"Concentração: top 1 andar ~**{share1:.0f}%** • top 3 andares ~**{share3:.0f}%** das pessoas.",
        ]

        if peak2:
            bullets.append(
                f"2º pico: **{peak2['hour']}h** (~{peak2['pct']:.0f}%) — geralmente pós-almoço/volta de reuniões."
            )

        if snap.filterKey:
            bullets.append(
                "Filtro por hierarquia ativo: o pico pode refletir o comportamento específico dessa área."
            )

        answer = f"Pico em {peak1['hour']}h (~{peak1['pct']:.0f}%) por concentração de presença no período da manhã + distribuição por andares."

        return {
            "title": "Por que o pico acontece?",
            "answer": answer,
            "bullets": bullets,
            "confidence": clamp(self._confidence(snap, []) - 0.05, 0.3, 0.9),
            "meta": {
                "peak_hour": peak1["hour"],
                "peak_pct": peak1["pct"],
                "peak2": peak2,
                "top_floors": top_floors,
            },
            "suggestions": ["best_time", "top_risks", "exec_summary", "best_floor"],
        }

    def _intent_exec_summary(
        self,
        predictions_data: Dict[str, Any],
        snap: Snapshot,
        building_alerts: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        series = snap.hourly
        peak = (
            max(series, key=lambda x: x["pct"])
            if series
            else {"hour": 10, "pct": snap.total_pct}
        )
        win_start, win_end, win_avg = (
            best_two_hour_window(series) if series else (14, 16, snap.total_pct)
        )

        crit = sum(1 for a in building_alerts if a.get("severity") == "critical")
        warn = sum(1 for a in building_alerts if a.get("severity") == "warning")
        info = sum(1 for a in building_alerts if a.get("severity") == "info")

        status = "Confortável"
        if peak["pct"] >= 100:
            status = "Crítico"
        elif peak["pct"] >= 90:
            status = "Atenção (alto)"
        elif peak["pct"] >= 80:
            status = "Atenção"

        bullets = [
            f"**{snap.building_name}** — {snap.total_people:,} pessoas • Capacidade {snap.total_capacity:,} • **{snap.total_pct:.0f}%** ({status}).",
            f"Pico estimado: **{peak['hour']}h** (~{peak['pct']:.0f}%). Melhor janela: **{win_start}h–{win_end}h** (~{win_avg:.0f}%).",
            f"Alertas: **{crit} críticos**, **{warn} atenção**, **{info} info**.",
        ]

        if snap.mode in ("history", "forecast"):
            today_snap = self._build_snapshot(
                predictions_data,
                snap.building_key,
                mode="today",
                date=None,
                filterKey=snap.filterKey,
            )
            if today_snap and today_snap.total_capacity > 0:
                dp = snap.total_people - today_snap.total_people
                dpp = snap.total_pct - today_snap.total_pct
                signp = "+" if dp >= 0 else ""
                signpp = "+" if dpp >= 0 else ""
                bullets.append(
                    f"Variação vs Hoje: **{signp}{dp:,} pessoas** • **{signpp}{dpp:.1f} p.p.**"
                )

        if snap.filterKey:
            bullets.append("Resumo considera apenas o recorte hierárquico selecionado.")

        text = (
            f"{snap.building_name}: {snap.total_pct:.0f}% ({snap.total_people:,}/{snap.total_capacity:,}). "
            f"Pico {peak['hour']}h (~{peak['pct']:.0f}%). Melhor janela {win_start}h–{win_end}h (~{win_avg:.0f}%). "
            f"Alertas: {crit} críticos, {warn} atenção."
        )

        return {
            "title": "Resumo executivo",
            "answer": text,
            "bullets": bullets,
            "confidence": self._confidence(snap, building_alerts),
            "meta": {"alerts": {"critical": crit, "warning": warn, "info": info}},
            "suggestions": [
                "top_risks",
                "best_time",
                "why_peak",
                "best_floor",
                "best_day",
                "headroom",
            ],
        }

    def _intent_best_floor(self, snap: Snapshot) -> Dict[str, Any]:
        if not snap.floors:
            return {
                "title": "Andares",
                "answer": "Não encontrei andares com capacidade válida para esse recorte.",
                "bullets": [],
                "confidence": clamp(self._confidence(snap, []) - 0.1, 0.3, 0.9),
                "meta": {},
                "suggestions": ["exec_summary", "best_time", "headroom"],
            }

        floors_sorted_by_pct = sorted(snap.floors, key=lambda x: x["pct"])
        best = floors_sorted_by_pct[0]
        worst = floors_sorted_by_pct[-1]
        top3 = floors_sorted_by_pct[:3]
        bot3 = floors_sorted_by_pct[-3:][::-1]

        bullets = [
            f"Mais vazio: **{best['floor_number']}º** — {best['people']} pessoas • {best['pct']:.0f}%.",
            f"Mais cheio: **{worst['floor_number']}º** — {worst['people']} pessoas • {worst['pct']:.0f}%.",
            "Top 3 mais vazios: "
            + ", ".join([f"{f['floor_number']}º ({f['pct']:.0f}%)" for f in top3]),
            "Top 3 mais cheios: "
            + ", ".join([f"{f['floor_number']}º ({f['pct']:.0f}%)" for f in bot3]),
        ]

        if snap.filterKey:
            bullets.append(
                "Filtro por hierarquia ativo: ranking considera apenas esse recorte."
            )

        return {
            "title": "Quais andares estão mais vazios?",
            "answer": f"Melhor escolha agora: {best['floor_number']}º (~{best['pct']:.0f}%). Evite {worst['floor_number']}º (~{worst['pct']:.0f}%).",
            "bullets": bullets,
            "confidence": clamp(self._confidence(snap, []) - 0.02, 0.35, 0.92),
            "meta": {"best": best, "worst": worst},
            "suggestions": ["best_time", "exec_summary", "headroom"],
        }

    def _intent_best_day(
        self, predictions_data: Dict[str, Any], snap: Snapshot
    ) -> Dict[str, Any]:
        buildings = (predictions_data or {}).get("buildings", {})
        b = buildings.get(snap.building_key) or {}
        floors_dict = b.get("floors", {}) or {}

        dates = set()
        for _, floor in floors_dict.items():
            for d in floor.get("forecast", []) or []:
                if d.get("date"):
                    dates.add(d["date"])
        dates = sorted(list(dates))

        if not dates:
            return {
                "title": "Melhor dia (previsão)",
                "answer": "Não encontrei datas de previsão para este prédio.",
                "bullets": [],
                "confidence": 0.6,
                "meta": {},
                "suggestions": ["exec_summary", "best_time"],
            }

        day_rows = []
        for dt in dates[:14]:
            s = self._build_snapshot(
                predictions_data, snap.building_key, "forecast", dt, snap.filterKey
            )
            if s and s.total_capacity > 0:
                day_rows.append(
                    {"date": dt, "pct": s.total_pct, "people": s.total_people}
                )

        if not day_rows:
            return {
                "title": "Melhor dia (previsão)",
                "answer": "Não consegui calcular a previsão por dia para esse recorte.",
                "bullets": [],
                "confidence": 0.55,
                "meta": {},
                "suggestions": ["exec_summary"],
            }

        best = min(day_rows, key=lambda x: x["pct"])
        worst = max(day_rows, key=lambda x: x["pct"])

        bullets = [
            f"Melhor dia: **{best['date']}** — ~{best['pct']:.0f}% ({best['people']:,} pessoas).",
            f"Pior dia: **{worst['date']}** — ~{worst['pct']:.0f}% ({worst['people']:,} pessoas).",
            "Top 5 dias (menor → maior): "
            + ", ".join(
                [
                    f"{r['date']} ({r['pct']:.0f}%)"
                    for r in sorted(day_rows, key=lambda x: x["pct"])[:5]
                ]
            ),
        ]

        return {
            "title": "Melhor dia para ir (previsão)",
            "answer": f"O dia mais “leve” é {best['date']} (~{best['pct']:.0f}%). O mais carregado é {worst['date']} (~{worst['pct']:.0f}%).",
            "bullets": bullets,
            "confidence": clamp(self._confidence(snap, []) - 0.02, 0.35, 0.9),
            "meta": {"best": best, "worst": worst, "rows": len(day_rows)},
            "suggestions": ["best_time", "exec_summary", "headroom"],
        }

    
    def _intent_forecast_outlook(
        self,
        predictions_data: Dict[str, Any],
        snap: Snapshot,
        building_alerts: List[Dict[str, Any]],
        text: str,
    ) -> Dict[str, Any]:
        """Resumo estratégico do horizonte (próximos dias/semana) para o prédio."""
        meta = (predictions_data or {}).get("metadata", {}) or {}
        reference_date = meta.get("reference_date")
        data_source = meta.get("data_source")

        t = (text or "").lower()

        m_days = re.search(r"\bpr[oó]xim\w*\s*(\d{1,2})\s*(?:dias|dia)\b", t)
        days = int(m_days.group(1)) if m_days else 7
        days = max(3, min(days, 14))

        # base date: se o usuário citou uma data, começamos nela; senão, reference_date (ou hoje)
        base_date = (
            normalize_date_any(text, reference_date=reference_date)
            or extract_relative_date(text, reference_date)
            or (reference_date if isinstance(reference_date, str) else None)
        )
        base_dt = parse_date_ymd(base_date) if base_date else None
        if not base_dt:
            base_dt = datetime.now()
            base_date = base_dt.strftime("%Y-%m-%d")

        # datas de forecast disponíveis para o prédio
        buildings = (predictions_data or {}).get("buildings", {}) or {}
        b = buildings.get(snap.building_key, {}) or {}
        floors_dict = b.get("floors", {}) or {}

        all_dates = set()
        for _, fl in floors_dict.items():
            for d in fl.get("forecast", []) or []:
                if d.get("date"):
                    all_dates.add(d["date"])
        dates = sorted(list(all_dates))

        # filtra >= base_date
        dates = [d for d in dates if d >= base_date][:days]

        if not dates:
            return {
                "title": "Próximos dias (previsão)",
                "answer": "Não encontrei datas de forecast suficientes para montar um horizonte (próximos dias).",
                "bullets": [
                    f"Prédio: {snap.building_name}.",
                    f"Ref do JSON: {reference_date or 'N/A'} • Fonte: {data_source or 'N/A'}.",
                ],
                "confidence": 0.6,
                "meta": {"building": snap.building_key, "base_date": base_date},
                "suggestions": ["best_day", "exec_summary", "best_time"],
            }

        # mapa de alertas por data
        alert_by_date = {}
        for a in building_alerts or []:
            d = a.get("target_date")
            if not d:
                continue
            s = a.get("severity")
            if d not in alert_by_date:
                alert_by_date[d] = {"critical": 0, "warning": 0, "info": 0}
            if s in alert_by_date[d]:
                alert_by_date[d][s] += 1

        rows = []
        for d in dates:
            s = self._build_snapshot(
                predictions_data, snap.building_key, mode="forecast", date=d, filterKey=snap.filterKey
            )
            if not s or s.total_capacity <= 0:
                continue

            peak = max(s.hourly, key=lambda x: x["pct"]) if s.hourly else {"hour": 10, "pct": s.total_pct}
            crit = (alert_by_date.get(d) or {}).get("critical", 0)
            warn = (alert_by_date.get(d) or {}).get("warning", 0)

            rows.append(
                {
                    "date": d,
                    "pct": float(round(s.total_pct, 2)),
                    "people": int(s.total_people),
                    "peak_h": int(peak["hour"]),
                    "peak_pct": float(round(peak["pct"], 1)),
                    "crit": int(crit),
                    "warn": int(warn),
                }
            )

        if not rows:
            return {
                "title": "Próximos dias (previsão)",
                "answer": "Não consegui calcular a previsão por dia para esse prédio/recorte.",
                "bullets": [],
                "confidence": 0.58,
                "meta": {"building": snap.building_key, "dates": dates},
                "suggestions": ["best_day", "exec_summary", "best_time"],
            }

        # métricas do horizonte
        best = min(rows, key=lambda r: r["pct"])
        worst = max(rows, key=lambda r: r["pct"])
        xs = list(range(len(rows)))
        ys = [r["pct"] for r in rows]
        slope = _linreg_slope([float(x) for x in xs], [float(y) for y in ys])

        direction = "estável"
        if slope > 0.05:
            direction = "subindo"
        elif slope < -0.05:
            direction = "descendo"

        # bullets (curto + utilitário)
        # contagem de dias por severidade (usando pico do dia)
        n_critical = sum(1 for r in rows if r.get("peak_pct", 0) >= 100.0)
        n_high = sum(1 for r in rows if 90.0 <= r.get("peak_pct", 0) < 100.0)
        n_ok = len(rows) - n_critical - n_high

        days_list = ", ".join([f"{r['date']} ({r['pct']:.0f}%)" for r in rows])

        bullets = [
            f"Horizonte: {rows[0]['date']} → {rows[-1]['date']} ({len(rows)} dias).",
            f"Tendência no horizonte: {direction} (slope≈{slope:.2f}).",
            f"Risco no horizonte: {n_critical} dia(s) críticos (pico >=100%), {n_high} dia(s) altos (90–99%), {n_ok} dia(s) confortáveis.",
            f"Melhor dia: {best['date']} (~{best['pct']:.0f}%, {best['people']:,} pessoas).",
            f"Pior dia: {worst['date']} (~{worst['pct']:.0f}%, {worst['people']:,} pessoas).",
            f"Dias: {days_list}.",
        ]

        # adiciona 1 linha por dia com pico + alertas se houver
        for r in rows:
            if r["crit"] or r["warn"]:
                bullets.append(
                    f"{r['date']}: pico {r['peak_h']}h (~{r['peak_pct']:.0f}%). Alertas: {r['crit']} críticos, {r['warn']} atenção."
                )

        if snap.filterKey:
            bullets.append("Horizon considera o recorte hierárquico selecionado (filterKey).")

        if reference_date or data_source:
            bullets.append(f"Ref do JSON: {reference_date or 'N/A'} • Fonte: {data_source or 'N/A'}.")

        return {
            "title": "Próximos dias (previsão)",
            "answer": f"Nos próximos {len(rows)} dias, o cenário está {direction}. Melhor dia: {best['date']} (~{best['pct']:.0f}%). Pior dia: {worst['date']} (~{worst['pct']:.0f}%).",
            "bullets": bullets,
            "confidence": 0.72,
            "meta": {"rows": rows, "slope": slope, "direction": direction},
            "suggestions": ["best_day", "exec_summary", "best_time", "top_risks", "headroom"],
        }

    def _intent_headroom(self, snap: Snapshot) -> Dict[str, Any]:
        cap = snap.total_capacity or 0
        ppl = snap.total_people or 0
        if cap <= 0:
            return {
                "title": "Capacidade disponível",
                "answer": "Não encontrei capacidade válida para este prédio/recorte.",
                "bullets": [],
                "confidence": 0.55,
                "meta": {},
                "suggestions": ["exec_summary"],
            }

        def to_people(target_pct: float) -> int:
            return max(0, round_int((target_pct / 100.0) * cap) - ppl)

        p80 = to_people(80)
        p90 = to_people(90)
        p100 = to_people(100)

        bullets = [
            f"Agora: **{snap.total_pct:.0f}%** ({ppl:,}/{cap:,}).",
            f"Até **80%** faltam ~**{p80:,}** pessoas.",
            f"Até **90%** faltam ~**{p90:,}** pessoas.",
            f"Até **100%** faltam ~**{p100:,}** pessoas.",
        ]

        if snap.filterKey:
            bullets.append("Valores são do recorte hierárquico selecionado.")

        return {
            "title": "Capacidade disponível",
            "answer": f"No ritmo atual, faltam ~{p90:,} pessoas para bater 90% e ~{p100:,} para lotar (100%).",
            "bullets": bullets,
            "confidence": clamp(self._confidence(snap, []) + 0.03, 0.35, 0.92),
            "meta": {"headroom": {"80": p80, "90": p90, "100": p100}},
            "suggestions": ["best_time", "best_floor", "exec_summary"],
        }

    # ============================================================
    # floor_forecast (ANDAR + DATA)
    # ============================================================
    def _intent_floor_forecast(
        self,
        predictions_data: Dict[str, Any],
        building_key: str,
        filterKey: Optional[str],
        text: str,
        date: Optional[str],
    ) -> Dict[str, Any]:
        buildings = (predictions_data or {}).get("buildings", {})
        b = buildings.get(building_key) or {}
        bname = b.get("name", building_key)

        meta = (predictions_data or {}).get("metadata", {})
        reference_date = meta.get("reference_date")
        data_source = meta.get("data_source")

        floor = normalize_floor_any(text)
        req_date = normalize_date_any(date or text)

        if not floor:
            return {
                "title": "Previsão por andar",
                "answer": "Não consegui identificar o andar na sua pergunta (ex: “1º andar”, “andar 12”, “Mezanino”).",
                "bullets": ["Exemplo: “previsão pro 01º andar em 27/01/2026”."],
                "confidence": 0.55,
                "meta": {"building": bname, "date": req_date, "floor": None},
                "suggestions": ["exec_summary", "best_time", "best_floor"],
            }

        if not req_date:
            return {
                "title": "Previsão por andar",
                "answer": f"Identifiquei o andar **{floor}**, mas faltou a data. Envie no formato YYYY-MM-DD ou DD/MM/AAAA.",
                "bullets": ["Exemplo: “previsão pro 01º andar em 2026-01-27”."],
                "confidence": 0.55,
                "meta": {"building": bname, "date": None, "floor": floor},
                "suggestions": ["exec_summary", "best_time"],
            }

        floors_dict = b.get("floors", {}) or {}
        floor_obj = floors_dict.get(floor) or floors_dict.get(
            normalize_floor_number(floor)
        )

        # fallback extra: procura por floor_number dentro do objeto
        if not floor_obj:
            for _, fl in floors_dict.items():
                if normalize_floor_number(
                    fl.get("floor_number")
                ) == normalize_floor_number(floor):
                    floor_obj = fl
                    break

        if not floor_obj:
            available = sorted(list(floors_dict.keys()))[:30]
            return {
                "title": "Previsão por andar",
                "answer": f"Não encontrei o andar **{floor}** dentro do prédio {bname}.",
                "bullets": [f"Andares encontrados (amostra): {', '.join(available)}"],
                "confidence": 0.5,
                "meta": {"building": bname, "date": req_date, "floor": floor},
                "suggestions": ["best_floor", "exec_summary"],
            }

        stats = floor_obj.get("stats", {}) or {}
        cap = int(stats.get("capacity", 0) or 0)

        fc_list = floor_obj.get("forecast", []) or []
        available_dates = [d.get("date") for d in fc_list if d.get("date")]
        fc = next((d for d in fc_list if d.get("date") == req_date), None)

        if not fc:
            bullets = [
                f"Data pedida: **{req_date}**.",
                f"Esse andar tem forecast para: {', '.join(available_dates[:10]) if available_dates else 'nenhuma data'}",
                f"Data de referência do JSON: **{reference_date}** • Fonte: **{data_source}**.",
            ]
            return {
                "title": "Previsão por andar",
                "answer": f"Não tenho previsão disponível para **{req_date}** no andar **{floor}** ({bname}).",
                "bullets": bullets,
                "confidence": 0.62,
                "meta": {
                    "building": bname,
                    "floor": floor,
                    "date": req_date,
                    "available_dates": available_dates,
                    "reference_date": reference_date,
                    "data_source": data_source,
                },
                "suggestions": ["best_day", "exec_summary", "best_time"],
            }

        base = int((fc or {}).get("predictedCount", 0) or 0)

        ppl = base
        if filterKey:
            ratios = stats.get("hierarchy_ratios", {}) or {}
            r = float(ratios.get(filterKey, 0) or 0)
            ppl = int(round(base * r))

        p = pct(ppl, cap) if cap else 0.0

        bullets = [
            f"Prédio: **{bname}** • Andar: **{floor}** • Data: **{req_date}**.",
            f"Previsão: **{ppl:,} pessoas** • Capacidade: **{cap:,}** • **{p:.1f}%**.",
        ]
        if filterKey:
            bullets.append(
                "Filtro por hierarquia ativo: previsão considera apenas esse recorte."
            )

        return {
            "title": "Previsão por andar",
            "answer": f"{bname} — Andar {floor} em {req_date}: ~{ppl:,} pessoas ({p:.1f}% de {cap:,}).",
            "bullets": bullets,
            "confidence": 0.8 if data_source == "REAL" else 0.74,
            "meta": {
                "building": bname,
                "building_key": building_key,
                "floor": floor,
                "date": req_date,
                "people": ppl,
                "capacity": cap,
                "pct": round(p, 2),
                "filterKey": filterKey,
                "reference_date": reference_date,
                "data_source": data_source,
            },
            "suggestions": ["best_time", "exec_summary", "best_day", "headroom"],
        }

    # ============================================================
    # ============================================================
    # ============================================================
    def _intent_best_building(
        self, predictions_data: Dict[str, Any], snap: Snapshot, text: str
    ) -> Dict[str, Any]:
        buildings = (predictions_data or {}).get("buildings", {}) or {}
        if not buildings:
            return {
                "title": "Ranking de torres",
                "answer": "Não encontrei prédios nos dados para ranquear.",
                "bullets": [],
                "confidence": 0.55,
                "meta": {},
                "suggestions": ["exec_summary"],
            }

        t = (text or "").lower()

        # direção: por padrão, "melhor" = mais vazia (melhor para ir)
        direction = "emptiest"  # or "fullest"
        if re.search(r"\b(pior|mais\s+chei\w*|mais\s+lotad\w*|mais\s+ocupad\w*)\b", t):
            direction = "fullest"
        if re.search(r"\b(mais\s+vazi\w*|menos\s+chei\w*|menos\s+lotad\w*)\b", t):
            direction = "emptiest"

        m_top = re.search(r"\btop\s*(\d{1,2})\b", t)
        top_n = int(m_top.group(1)) if m_top else 5
        top_n = max(2, min(top_n, 10))

        rows = []
        for k, b in buildings.items():
            s = self._build_snapshot(
                predictions_data, k, snap.mode, snap.date, snap.filterKey
            )
            if not s or s.total_capacity <= 0:
                continue
            rows.append(
                {
                    "key": k,
                    "name": s.building_name,
                    "people": s.total_people,
                    "capacity": s.total_capacity,
                    "pct": float(round(s.total_pct, 2)),
                }
            )

        if not rows:
            return {
                "title": "Ranking de torres",
                "answer": "Não consegui calcular torres com capacidade válida.",
                "bullets": [],
                "confidence": 0.6,
                "meta": {},
                "suggestions": ["exec_summary"],
            }

        rows.sort(key=lambda r: r["pct"], reverse=(direction == "fullest"))
        best = rows[0]

        bullets = []
        for i, r in enumerate(rows[:top_n], 1):
            bullets.append(
                f"{i}) **{r['name']}**: {r['pct']:.0f}% ({r['people']:,}/{r['capacity']:,})"
            )

        if snap.filterKey:
            bullets.append(
                "Filtro por hierarquia ativo: ranking considera apenas esse recorte."
            )
        if snap.mode in ("history", "forecast") and snap.date:
            bullets.append(f"Modo: **{snap.mode}** • Data: **{snap.date}**.")

        if direction == "fullest":
            title = "Torre mais cheia"
            answer = f"Mais cheia agora: **{best['name']}** ({best['pct']:.0f}%)."
        else:
            title = "Melhor torre para ir"
            answer = f"Mais vazia agora: **{best['name']}** ({best['pct']:.0f}%)."

        return {
            "title": title,
            "answer": answer,
            "bullets": bullets,
            "confidence": clamp(self._confidence(snap, []) - 0.03, 0.35, 0.92),
            "meta": {
                "direction": direction,
                "rows": rows,
                "best": best,
                "top_n": top_n,
            },
            "suggestions": [
                "exec_summary",
                "best_time",
                "best_floor",
                "compare_buildings",
                "headroom",
            ],
        }

    # compare_buildings (torres/prédios)
    # ============================================================
    def _intent_compare_buildings(
        self, predictions_data: Dict[str, Any], snap: Snapshot, text: str
    ) -> Dict[str, Any]:
        buildings = (predictions_data or {}).get("buildings", {}) or {}
        if not buildings:
            return {
                "title": "Comparação de torres",
                "answer": "Não encontrei prédios nos dados para comparar.",
                "bullets": [],
                "confidence": 0.55,
                "meta": {},
                "suggestions": ["exec_summary"],
            }

        t = (text or "").lower()
        matches: List[Tuple[str, str, int]] = []
        for k, b in buildings.items():
            name = (b.get("name") or k).strip()
            nlow = name.lower()

            if nlow and nlow in t:
                matches.append((k, name, len(nlow)))

            if nlow.startswith("torre "):
                n2 = nlow.replace("torre ", "", 1).strip()
                if n2 and n2 in t:
                    matches.append((k, name, len(n2)))

        matches.sort(key=lambda x: x[2], reverse=True)
        seen = set()
        keys: List[str] = []
        names: List[str] = []
        for k, name, _ in matches:
            if k not in seen:
                seen.add(k)
                keys.append(k)
                names.append(name)
            if len(keys) >= 3:
                break

        if len(keys) < 2:
            return {
                "title": "Comparação de torres",
                "answer": "Para comparar, preciso que você cite **duas torres** no texto. Ex: “Compare a Torre Jabaquara e a Torre Conceição”.",
                "bullets": [
                    "Dica: use o nome oficial da torre.",
                    "Exemplo: “Qual torre é mais vazia, Torre Jabaquara ou Torre Alfredo Egydio?”",
                ],
                "confidence": 0.78,
                "meta": {"found": names},
                "suggestions": ["exec_summary", "best_time", "best_floor"],
            }

        rows = []
        for k, nm in zip(keys, names):
            s = self._build_snapshot(
                predictions_data, k, snap.mode, snap.date, snap.filterKey
            )
            if not s or s.total_capacity <= 0:
                continue

            series = s.hourly
            peak = (
                max(series, key=lambda x: x["pct"])
                if series
                else {"hour": 10, "pct": s.total_pct}
            )
            win_start, win_end, win_avg = (
                best_two_hour_window(series) if series else (14, 16, s.total_pct)
            )

            rows.append(
                {
                    "key": k,
                    "name": nm,
                    "people": s.total_people,
                    "capacity": s.total_capacity,
                    "pct": round(s.total_pct, 1),
                    "peak_h": int(peak["hour"]),
                    "peak_pct": float(round(peak["pct"], 1)),
                    "best_window": f"{win_start}h–{win_end}h",
                    "best_window_avg": float(round(win_avg, 1)),
                }
            )

        if len(rows) < 2:
            return {
                "title": "Comparação de torres",
                "answer": "Não consegui calcular duas torres com capacidade válida para comparar.",
                "bullets": [],
                "confidence": 0.6,
                "meta": {"found": names},
                "suggestions": ["exec_summary"],
            }

        a, b = rows[0], rows[1]
        emptier = a if a["pct"] <= b["pct"] else b
        fuller = b if emptier is a else a

        diff_pp = round(fuller["pct"] - emptier["pct"], 1)
        diff_people = fuller["people"] - emptier["people"]

        bullets = [
            f"**{a['name']}**: {a['pct']:.0f}% ({a['people']:,}/{a['capacity']:,}) • pico {a['peak_h']}h (~{a['peak_pct']:.0f}%) • melhor janela {a['best_window']} (~{a['best_window_avg']:.0f}%).",
            f"**{b['name']}**: {b['pct']:.0f}% ({b['people']:,}/{b['capacity']:,}) • pico {b['peak_h']}h (~{b['peak_pct']:.0f}%) • melhor janela {b['best_window']} (~{b['best_window_avg']:.0f}%).",
            f"Mais vazia agora: **{emptier['name']}** (diferença ~{diff_pp:.1f} p.p. / {diff_people:+,} pessoas).",
        ]

        if snap.filterKey:
            bullets.append(
                "Comparação considera o recorte hierárquico selecionado (filterKey)."
            )
        if snap.mode in ("history", "forecast") and snap.date:
            bullets.append(f"Modo: **{snap.mode}** • Data: **{snap.date}**.")

        return {
            "title": "Comparação de torres",
            "answer": f"Entre {a['name']} e {b['name']}, a mais vazia é **{emptier['name']}** ({emptier['pct']:.0f}%).",
            "bullets": bullets,
            "confidence": clamp(self._confidence(snap, []) - 0.02, 0.35, 0.92),
            "meta": {"rows": rows, "emptier": emptier, "fuller": fuller},
            "suggestions": ["best_time", "best_floor", "headroom", "exec_summary"],
        }

    # ============================================================
    # month_trend (tendência do mês)
    # ============================================================
    def _intent_month_trend(
        self, predictions_data: Dict[str, Any], snap: Snapshot
    ) -> Dict[str, Any]:
        meta = (predictions_data or {}).get("metadata", {}) or {}
        ref = meta.get("reference_date")

        if ref and isinstance(ref, str) and len(ref) >= 7:
            target_month = ref[:7]  # YYYY-MM
        else:
            target_month = datetime.now().strftime("%Y-%m")

        buildings = (predictions_data or {}).get("buildings", {}) or {}
        b = buildings.get(snap.building_key, {}) or {}
        floors_dict = b.get("floors", {}) or {}

        # histórico do mês
        hist_dates = set()
        for _, fl in floors_dict.items():
            for h in fl.get("historical", []) or []:
                d = h.get("date")
                if d and isinstance(d, str) and d.startswith(target_month):
                    hist_dates.add(d)

        hist_rows = []
        for d in sorted(list(hist_dates)):
            s = self._build_snapshot(
                predictions_data, snap.building_key, "history", d, snap.filterKey
            )
            if s and s.total_capacity > 0:
                hist_rows.append(
                    {
                        "date": d,
                        "pct": float(round(s.total_pct, 2)),
                        "people": int(s.total_people),
                    }
                )

        # fallback forecast
        if len(hist_rows) < 4:
            fc_dates = set()
            for _, fl in floors_dict.items():
                for f in fl.get("forecast", []) or []:
                    d = f.get("date")
                    if d:
                        fc_dates.add(d)

            fc_rows = []
            for d in sorted(list(fc_dates))[:14]:
                s = self._build_snapshot(
                    predictions_data, snap.building_key, "forecast", d, snap.filterKey
                )
                if s and s.total_capacity > 0:
                    fc_rows.append(
                        {
                            "date": d,
                            "pct": float(round(s.total_pct, 2)),
                            "people": int(s.total_people),
                        }
                    )

            if len(fc_rows) < 4:
                return {
                    "title": "Tendência do mês",
                    "answer": "Não tenho dados suficientes (histórico do mês ou forecast consistente) para calcular uma tendência com segurança.",
                    "bullets": [
                        "Sugestão: verifique se o JSON tem 'historical' com datas do mês atual, ou forecast para os próximos dias.",
                        "Você também pode pedir: “Resumo executivo”, “Melhor horário”, “Melhor dia (previsão)”.",
                    ],
                    "confidence": 0.62,
                    "meta": {
                        "target_month": target_month,
                        "hist_rows": len(hist_rows),
                        "fc_rows": len(fc_rows),
                    },
                    "suggestions": ["exec_summary", "best_time", "best_day"],
                }

            xs = list(range(len(fc_rows)))
            ys = [r["pct"] for r in fc_rows]
            slope = _linreg_slope([float(x) for x in xs], [float(y) for y in ys])

            avg = sum(ys) / len(ys)
            mn = min(fc_rows, key=lambda r: r["pct"])
            mx = max(fc_rows, key=lambda r: r["pct"])
            first, last = fc_rows[0], fc_rows[-1]
            delta = round(last["pct"] - first["pct"], 2)

            direction = "estável"
            if slope > 0.05:
                direction = "subindo"
            elif slope < -0.05:
                direction = "descendo"

            bullets = [
                f"Base: **forecast** (até {len(fc_rows)} dias). Fonte: **{meta.get('data_source', 'N/A')}** • Ref: **{meta.get('reference_date', 'N/A')}**.",
                f"Média do horizonte: **{avg:.1f}%** • Mín: **{mn['date']}** ({mn['pct']:.1f}%) • Máx: **{mx['date']}** ({mx['pct']:.1f}%).",
                f"Variação do início→fim do horizonte: **{delta:+.2f} p.p.**.",
            ]
            if snap.filterKey:
                bullets.append(
                    "Tendência considera o recorte hierárquico selecionado (filterKey)."
                )

            return {
                "title": "Tendência do mês",
                "answer": f"No horizonte disponível, a ocupação está **{direction}** (slope≈{slope:.2f}). Média ~{avg:.1f}%.",
                "bullets": bullets,
                "confidence": 0.72,
                "meta": {
                    "mode": "forecast",
                    "rows": fc_rows,
                    "slope": slope,
                    "target_month": target_month,
                },
                "suggestions": ["best_day", "best_time", "exec_summary", "headroom"],
            }

        # histórico do mês (suficiente)
        xs = list(range(len(hist_rows)))
        ys = [r["pct"] for r in hist_rows]
        slope = _linreg_slope([float(x) for x in xs], [float(y) for y in ys])

        avg = sum(ys) / len(ys)
        mn = min(hist_rows, key=lambda r: r["pct"])
        mx = max(hist_rows, key=lambda r: r["pct"])
        first, last = hist_rows[0], hist_rows[-1]
        delta = round(last["pct"] - first["pct"], 2)

        direction = "estável"
        if slope > 0.05:
            direction = "subindo"
        elif slope < -0.05:
            direction = "descendo"

        bullets = [
            f"Base: **histórico do mês {target_month}** ({len(hist_rows)} dias com dados).",
            f"Média do mês (dados disponíveis): **{avg:.1f}%**.",
            f"Mín: **{mn['date']}** ({mn['pct']:.1f}%) • Máx: **{mx['date']}** ({mx['pct']:.1f}%).",
            f"Variação início→fim (dados disponíveis): **{delta:+.2f} p.p.**.",
        ]
        if snap.filterKey:
            bullets.append(
                "Tendência considera o recorte hierárquico selecionado (filterKey)."
            )

        return {
            "title": "Tendência do mês",
            "answer": f"A ocupação no mês {target_month} está **{direction}** (slope≈{slope:.2f}). Média ~{avg:.1f}%.",
            "bullets": bullets,
            "confidence": 0.78,
            "meta": {
                "mode": "history",
                "rows": hist_rows,
                "slope": slope,
                "target_month": target_month,
            },
            "suggestions": ["exec_summary", "best_time", "best_floor", "headroom"],
        }

    # ============================================================
    # unknown (fora de escopo / não sei)
    # ============================================================
    def _intent_unknown(self, snap: Snapshot, text: str) -> Dict[str, Any]:
        bullets = [
            "Não tenho dados suficientes para responder isso com precisão dentro do escopo do ÁPICE.",
            "Eu consigo ajudar com: ocupação por torre/andar, melhor horário, alertas, capacidade disponível, **melhor torre (ranking)**, melhor dia (previsão), previsão por andar, comparação entre torres e tendência do mês.",
        ]

        if text and text.strip():
            bullets.append(
                "Dica: cite a **torre/prédio** e, se for previsão/histórico, a **data** (YYYY-MM-DD)."
            )

        return {
            "title": "Não tenho dados suficientes",
            "answer": "Não tenho dados suficientes para responder isso com precisão. Posso te ajudar com ocupação/torres/andares/alertas do Workplace.",
            "bullets": bullets,
            "confidence": 0.86,
            "meta": {"building": snap.building_name},
            "suggestions": [
                "exec_summary",
                "best_time",
                "best_building",
                "best_floor",
                "top_risks",
                "best_day",
                "floor_forecast",
                "compare_buildings",
                "month_trend",
            ],
        }

    def _intent_fallback(self, snap: Snapshot) -> Dict[str, Any]:
        return {
            "title": "Assistente",
            "answer": "Ainda não reconheci essa intenção. Tente: Melhor torre, Melhor horário, Top riscos, Por que pico, Resumo, Andares, Capacidade, Melhor dia, Previsão por andar, Comparar torres, Tendência do mês.",
            "bullets": [],
            "confidence": 0.55,
            "suggestions": [
                "best_time",
                "best_building",
                "top_risks",
                "why_peak",
                "exec_summary",
                "best_floor",
                "headroom",
                "best_day",
                "floor_forecast",
                "compare_buildings",
                "month_trend",
            ],
        }
