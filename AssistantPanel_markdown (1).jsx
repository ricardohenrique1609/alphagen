import React, { useMemo, useState, useEffect, useRef } from "react";
import {
    Sparkles,
    MessageSquare,
    Send,
    Clock,
    AlertTriangle,
    Building2,
    CalendarDays,
    ChevronRight,
    Loader2,
} from "lucide-react";

import { LinearCard } from "../design/LinearCard";
import { Pill } from "../design/Pill";
import { Badge } from "../design/badge";

import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

function cn(...classes) {
    return classes.filter(Boolean).join(" ");
}

// Estado de "Pensando" com animação fluida
function ThinkingLoader() {
    return (
        <div className="flex items-center gap-3 px-2 py-3 animate-in fade-in slide-in-from-left-2 duration-500">
            <div className="relative flex h-8 w-8 items-center justify-center shrink-0">
                <div className="absolute inset-0 rounded-full bg-orange-400/20 animate-ping" />
                <div className="relative flex h-7 w-7 items-center justify-center rounded-xl bg-gradient-to-tr from-orange-500 to-amber-400 text-white shadow-sm">
                    <Sparkles className="h-4 w-4 animate-[spin_3s_linear_infinite]" />
                </div>
            </div>
            <div className="flex flex-col gap-1">
                <span className="text-sm font-medium bg-gradient-to-r from-orange-600 to-amber-500 bg-clip-text text-transparent animate-pulse">
                    Pensando...
                </span>
                <div className="flex gap-1">
                    <div className="h-1 w-1 rounded-full bg-orange-400 animate-bounce [animation-delay:-0.3s]" />
                    <div className="h-1 w-1 rounded-full bg-orange-400 animate-bounce [animation-delay:-0.15s]" />
                    <div className="h-1 w-1 rounded-full bg-orange-400 animate-bounce" />
                </div>
            </div>
        </div>
    );
}

/**
 * Render:
 * - PlainText: mantém texto puro (sem markdown)
 * - MarkdownText: renderiza **negrito** e permite estilizar palavras importantes
 */
function PlainText({ children }) {
    const text = typeof children === "string" ? children : "";
    return (
        <div className="whitespace-pre-wrap text-sm leading-relaxed text-slate-800">
            {text}
        </div>
    );
}

function MarkdownText({ children, className }) {
    const text = typeof children === "string" ? children : "";
    return (
        <ReactMarkdown
            remarkPlugins={[remarkGfm]}
            components={{
                // evita <p> block dentro de cards/listas
                p: ({ children }) => (
                    <span className={cn("whitespace-pre-wrap leading-relaxed", className)}>
                        {children}
                    </span>
                ),
                strong: ({ children }) => (
                    <strong className="text-orange-600 font-semibold">{children}</strong>
                ),
                em: ({ children }) => (
                    <em className="text-slate-600">{children}</em>
                ),
                code: ({ children }) => (
                    <code className="rounded bg-slate-100 px-1 py-0.5 text-[12px] text-slate-800">
                        {children}
                    </code>
                ),
            }}
        >
            {text}
        </ReactMarkdown>
    );
}

function TypingCursor() {
    return (
        <span className="inline-block align-baseline ml-0.5 text-orange-500 animate-pulse">
            ▍
        </span>
    );
}

function AssistantPayload({ payload, typedAnswer, isTyping }) {
    if (!payload) return null;

    const title = payload.title || "Resposta";
    const bullets = Array.isArray(payload.bullets) ? payload.bullets : [];
    const confidence =
        typeof payload.confidence === "number"
            ? Math.round(payload.confidence * 100)
            : null;
    const llm = payload.llm || null;

    const answerToRender =
        typeof typedAnswer === "string" ? typedAnswer : payload.answer || "";

    return (
        <div className="w-full">
            <div className="flex items-start justify-between gap-3">
                <div className="min-w-0">
                    <div className="text-sm font-semibold text-slate-900">{title}</div>

                    {answerToRender ? (
                        <div className="mt-1 text-sm text-slate-700 leading-relaxed">
                            {/* Enquanto digita, renderiza em texto puro para evitar markdown "quebrado" no meio do typing */}
                            {(() => {
                                const fmt = payload?.render_format || "markdown";
                                const canMarkdown = fmt !== "plain";
                                return canMarkdown && !isTyping ? (
                                    <MarkdownText className="text-slate-700">{answerToRender}</MarkdownText>
                                ) : (
                                    <PlainText>{answerToRender}</PlainText>
                                );
                            })()}
                            {isTyping ? <TypingCursor /> : null}
                        </div>
                    ) : isTyping ? (
                        <div className="mt-2 text-sm text-slate-500">
                            <TypingCursor />
                        </div>
                    ) : null}
                </div>

                {confidence !== null ? (
                    <span className="shrink-0 inline-flex items-center rounded-full border border-slate-200 bg-white px-2 py-1 text-[11px] font-semibold text-slate-600">
                        Conf. {confidence}%
                    </span>
                ) : null}
            </div>

            {bullets.length ? (
                <ul className="mt-3 space-y-2">
                    {bullets.map((b, i) => (
                        <li key={i} className="flex gap-2">
                            <span className="mt-[6px] h-1.5 w-1.5 rounded-full bg-orange-500 shrink-0" />
                            <div className="text-xs text-slate-600 leading-relaxed">
                                {(() => {
                                    const fmt = payload?.render_format || "markdown";
                                    const canMarkdown = fmt !== "plain";
                                    return canMarkdown ? (
                                        <MarkdownText className="text-xs text-slate-600">{b}</MarkdownText>
                                    ) : (
                                        <span className="whitespace-pre-wrap">{b}</span>
                                    );
                                })()}
                            </div>
                        </li>
                    ))}
                </ul>
            ) : null}

            {llm ? (
                <div className="mt-3 rounded-xl border border-slate-200 bg-white/60 p-3">
                    <div className="text-[10px] font-bold uppercase tracking-widest text-slate-400">
                        NLU (debug)
                    </div>
                    <div className="mt-1 text-[11px] text-slate-600">
                        intent: <b>{llm.intent}</b> • mode: <b>{llm.mode}</b> • date:{" "}
                        <b>{llm.date ?? "null"}</b> • conf:{" "}
                        <b>{Math.round((llm.confidence ?? 0) * 100)}%</b>{" "}
                        {llm.floor ? (
                            <>
                                {" "}
                                • floor: <b>{llm.floor}</b>{" "}
                            </>
                        ) : null}
                    </div>
                </div>
            ) : null}
        </div>
    );
}

function Bubble({ role = "assistant", message }) {
    const isUser = role === "user";
    const content = message?.content ?? "";
    const payload = message?.payload ?? null;

    return (
        <div className={cn("flex mb-3", isUser ? "justify-end" : "justify-start")}>
            <div
                className={cn(
                    "max-w-[88%] rounded-2xl px-4 py-2.5 text-sm leading-relaxed shadow-sm",
                    isUser
                        ? "bg-orange-500 text-white whitespace-pre-wrap"
                        : "bg-white border border-slate-200/70 text-slate-700"
                )}
            >
                {isUser ? (
                    <div className="whitespace-pre-wrap">{content}</div>
                ) : payload ? (
                    <AssistantPayload
                        payload={payload}
                        typedAnswer={message?.typedAnswer ?? null}
                        isTyping={!!message?.isTyping}
                    />
                ) : (
                    <div className="whitespace-pre-wrap">{content}</div>
                )}
            </div>
        </div>
    );
}

function EmptyState() {
    return (
        <div className="flex h-full flex-col items-center justify-center p-6 text-center animate-in fade-in duration-700">
            <div className="relative mb-6">
                <div className="absolute inset-0 bg-orange-200 blur-3xl opacity-30 rounded-full animate-pulse" />
                <div className="relative inline-flex h-20 w-20 items-center justify-center rounded-3xl bg-gradient-to-tr from-orange-500 to-amber-400 text-white shadow-xl shadow-orange-200">
                    <Sparkles className="h-10 w-10" />
                </div>
            </div>

            <h3 className="text-xl font-bold text-slate-900 mb-2 tracking-tight">
                Olá! Como posso ajudar?
            </h3>
            <p className="text-sm text-slate-500 max-w-[280px] leading-relaxed mb-6">
                Tenho acesso aos dados do edifício para te dar insights em tempo real.
            </p>

            <div className="text-[11px] text-slate-400 pt-4 border-t border-slate-100 w-full max-w-[220px]">
                NLU determinístico + motor de insights do dashboard.
            </div>
        </div>
    );
}

function buildHistoryForApi(messages, maxTurns = 10) {
    if (!Array.isArray(messages) || messages.length === 0) return null;

    const cleaned = messages
        .map((m) => ({
            role: m?.role,
            content: (m?.content ?? "").trim(),
        }))
        .filter(
            (m) =>
                (m.role === "user" || m.role === "assistant") &&
                typeof m.content === "string" &&
                m.content.length > 0
        );

    const tail = cleaned.slice(-maxTurns * 2);
    return tail.length ? tail : null;
}

export function AssistantPanel({
    buildingName = "Centro Tecnológico",
    modeLabel = "Previsão",
    dateLabel = "Hoje",
    scopeLabel = "Todas Diretorias",
    buildingKey,
    mode = "today",
    date = null,
    filterKey = null,
    dashboardContext = null,
    suggestions,
    messages: externalMessages,
    onIntent,
    className,
    apiBaseUrl = "http://127.0.0.1:5000",
}) {
    const defaultSuggestions = useMemo(
        () => [
            { id: "best_building", label: "Melhor torre agora", icon: Building2 },
            { id: "best_time", label: "Melhor horário", icon: Clock },
            { id: "best_floor", label: "Andares mais vazios", icon: ChevronRight },
            { id: "top_risks", label: "Top riscos", icon: AlertTriangle },
            { id: "best_day", label: "Melhor dia (previsão)", icon: CalendarDays },
            { id: "month_trend", label: "Tendência do mês", icon: Sparkles },
            { id: "exec_summary", label: "Resumo executivo", icon: MessageSquare },
        ],
        []
    );

    const chips = suggestions?.length ? suggestions : defaultSuggestions;

    const [messages, setMessages] = useState(
        (externalMessages ?? []).map((m) => ({
            role: m.role,
            content: (m.content ?? "").trim(),
            payload: m.payload ?? null,

            typedAnswer: null,
            isTyping: false,
            _fullAnswer: null,
        }))
    );

    const [input, setInput] = useState("");
    const [loading, setLoading] = useState(false);
    const scrollerRef = useRef(null);

    const [includeContextPack, setIncludeContextPack] = useState(false);

    // ✅ typing controller (impede travar e garante finalizar msg anterior)
    const typingRef = useRef({ timer: null, idx: null });

    function stopTimerOnly() {
        if (typingRef.current.timer) {
            clearInterval(typingRef.current.timer);
            typingRef.current.timer = null;
        }
    }

    function finalizeTypingIfNeeded(prev) {
        const idx = typingRef.current.idx;
        if (idx === null || idx === undefined) return prev;

        const next = [...prev];
        const m = next[idx];
        if (m && m.isTyping && typeof m._fullAnswer === "string") {
            next[idx] = {
                ...m,
                typedAnswer: m._fullAnswer,
                isTyping: false,
            };
        }
        typingRef.current.idx = null;
        stopTimerOnly();
        return next;
    }

    function startTypingForMessageIndex(idx, fullText, speedMs = 12) {
        stopTimerOnly();
        typingRef.current.idx = idx;

        let i = 0;
        typingRef.current.timer = setInterval(() => {
            i += 1;

            setMessages((prev) => {
                if (!prev[idx]) return prev;
                const next = [...prev];
                const m = next[idx];
                const slice = fullText.slice(0, i);

                next[idx] = { ...m, typedAnswer: slice, isTyping: i < fullText.length };
                return next;
            });

            if (i >= fullText.length) {
                stopTimerOnly();
                typingRef.current.idx = null;
            }
        }, speedMs);
    }

    useEffect(() => {
        const el = scrollerRef.current;
        if (!el) return;
        el.scrollTop = el.scrollHeight;
    }, [messages, loading]);

    useEffect(() => {
        // inicia typing do último assistant payload
        if (!messages.length) return;
        const lastIdx = messages.length - 1;
        const last = messages[lastIdx];

        if (
            last?.role === "assistant" &&
            last?.payload &&
            typeof last._fullAnswer === "string" &&
            last._fullAnswer.length > 0 &&
            last.typedAnswer === "" &&
            last.isTyping === true
        ) {
            startTypingForMessageIndex(lastIdx, last._fullAnswer, 12);
        }
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [messages.length]);

    useEffect(() => {
        return () => {
            stopTimerOnly();
        };
    }, []);

    function push(role, content, payload = null) {
        const safeContent = (content ?? "").toString();

        setMessages((prev) => {
            // ✅ se existe typing em andamento, finaliza antes de adicionar nova msg
            const base = finalizeTypingIfNeeded(prev);

            // ✅ payload do assistant: salva fullAnswer e começa vazio para digitar
            if (role === "assistant" && payload) {
                const title = payload.title ? `${payload.title}` : "";
                const answer = payload.answer ? `${payload.answer}` : "";
                const combined = [title, answer].filter(Boolean).join(" — ").trim();

                const fullAnswer = (payload.answer ?? "").toString();
                const payloadUi = { ...payload, answer: "" };

                return [
                    ...base,
                    {
                        role,
                        content: combined || fullAnswer || "Resposta",
                        payload: payloadUi,
                        typedAnswer: "",
                        isTyping: fullAnswer.length > 0,
                        _fullAnswer: fullAnswer,
                    },
                ];
            }

            return [
                ...base,
                {
                    role,
                    content: safeContent,
                    payload,
                    typedAnswer: null,
                    isTyping: false,
                    _fullAnswer: null,
                },
            ];
        });
    }

    async function callAssistant({ intent = "auto", text = "", ui_intent = null } = {}) {
        if (!buildingKey) {
            push("assistant", "⚠️ Não recebi o buildingKey.");
            return;
        }

        setLoading(true);
        try {
            const history = buildHistoryForApi(messages, 10);

            const res = await fetch(`${apiBaseUrl}/api/assistant`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    intent,
                    text,
                    ui_intent,
                    building_key: buildingKey,
                    mode,
                    date,
                    filterKey,
                    dashboard_context: dashboardContext,
                    include_context_pack: includeContextPack,
                    history,
                }),
            });

            const json = await res.json();

            if (!json || json.ok === false) {
                push("assistant", json?.message || "Erro na geração.");
            } else {
                push("assistant", "", json);
            }
        } catch (e) {
            push("assistant", "❌ Falha de conexão.");
        } finally {
            setLoading(false);
        }
    }

    function handleChipClick(chip) {
        push("user", chip.label);
        onIntent?.(chip.id);
        callAssistant({ intent: chip.id, text: "", ui_intent: null });
    }

    function handleSend() {
        const txt = input.trim();
        if (!txt) return;
        push("user", txt);
        setInput("");
        onIntent?.("auto");
        callAssistant({ intent: "auto", text: txt });
    }

    return (
        <LinearCard
            variant="elevated"
            className={cn("p-0 overflow-hidden flex flex-col h-full", className)}
        >
            {/* Header */}
            <div className="px-5 py-4 border-b border-slate-200/70 bg-white shrink-0">
                <div className="flex items-start justify-between gap-3">
                    <div className="flex items-start gap-3 min-w-0">
                        <div className="inline-flex h-10 w-10 items-center justify-center rounded-2xl bg-orange-500 text-white shadow-sm shrink-0">
                            <Sparkles className="h-5 w-5" />
                        </div>

                        <div className="min-w-0">
                            <div className="flex flex-wrap items-center gap-2 mb-1">
                                <h3 className="text-sm font-semibold text-slate-900">
                                    Assistente
                                </h3>
                                <Badge variant="warning" size="sm" className="font-bold">
                                    1.0
                                </Badge>
                                <Badge
                                    variant="default"
                                    size="sm"
                                    className="bg-slate-50 border-slate-100"
                                >
                                    <Building2 className="mr-1 h-3.5 w-3.5 text-orange-600" />
                                    {buildingName}
                                </Badge>
                                <Badge
                                    variant="default"
                                    size="sm"
                                    className="bg-slate-50 border-slate-100"
                                >
                                    <CalendarDays className="mr-1 h-3.5 w-3.5 text-orange-600" />
                                    {dateLabel}
                                </Badge>
                            </div>
                            <div className="text-[11px] text-slate-500 font-medium">
                                Contexto:{" "}
                                <span className="text-slate-700 font-semibold">
                                    {modeLabel}
                                </span>{" "}
                                •{" "}
                                <span className="text-slate-700 font-semibold">
                                    {scopeLabel}
                                </span>
                            </div>
                        </div>
                    </div>

                    <button
                        type="button"
                        onClick={() => setIncludeContextPack((v) => !v)}
                        className={cn(
                            "inline-flex items-center gap-1 rounded-full border px-3 py-2 text-xs font-semibold transition shrink-0",
                            includeContextPack
                                ? "border-orange-200 bg-orange-50 text-orange-700"
                                : "border-slate-200 bg-white text-slate-600 hover:bg-orange-50"
                        )}
                        title="Quando ligado, o backend também devolve context_pack (mais dados)."
                    >
                        Ver mais <ChevronRight className="h-4 w-4" />
                    </button>
                </div>
            </div>

            {/* Sugestões */}
            <div className="px-5 pt-4 bg-white shrink-0">
                <div className="mb-2 text-[11px] font-bold uppercase tracking-wider text-slate-400">
                    Perguntas rápidas
                </div>
                <div className="flex flex-wrap gap-2">
                    {chips.map((c) => (
                        <Pill
                            key={c.id}
                            onClick={() => handleChipClick(c)}
                            icon={c.icon}
                            active={false}
                        >
                            {c.label}
                        </Pill>
                    ))}
                </div>
            </div>

            {/* Conversa */}
            <div className="flex-1 min-h-0 px-5 pt-4">
                <div className="mb-2 text-[11px] font-bold uppercase tracking-wider text-slate-400">
                    Conversa
                </div>
                <div
                    ref={scrollerRef}
                    className="h-[320px] overflow-auto rounded-2xl border border-slate-200 bg-gradient-to-b from-white to-orange-50/20 p-4 shadow-inner"
                >
                    {messages.length === 0 ? (
                        <EmptyState />
                    ) : (
                        <div className="flex flex-col">
                            {messages.map((m, idx) => (
                                <Bubble key={idx} role={m.role} message={m} />
                            ))}
                            {loading && <ThinkingLoader />}
                        </div>
                    )}
                </div>

                {includeContextPack ? (
                    <div className="mt-2 text-[11px] text-slate-400">
                        “Ver mais” ligado: requests enviam{" "}
                        <span className="font-semibold text-slate-600">
                            include_context_pack=true
                        </span>
                        .
                    </div>
                ) : null}
            </div>

            {/* Input */}
            <div className="p-5 bg-white shrink-0">
                <div className="flex items-center gap-2">
                    <div className="relative flex-1 group">
                        <input
                            value={input}
                            onChange={(e) => setInput(e.target.value)}
                            placeholder="Pergunte algo…"
                            className="w-full rounded-2xl border border-slate-200 bg-slate-50/50 px-4 py-3 text-sm text-slate-800 outline-none transition-all placeholder:text-slate-400
                            focus:bg-white focus:border-orange-200 focus:ring-4 focus:ring-orange-100/50"
                            onKeyDown={(e) => e.key === "Enter" && handleSend()}
                            disabled={loading}
                        />
                    </div>

                    <button
                        type="button"
                        onClick={handleSend}
                        disabled={loading || !input.trim()}
                        className={cn(
                            "inline-flex h-11 items-center justify-center gap-2 rounded-2xl px-5 text-sm font-semibold shadow-sm transition-all active:scale-95",
                            loading || !input.trim()
                                ? "bg-slate-100 text-slate-400 cursor-not-allowed"
                                : "bg-orange-500 text-white hover:bg-orange-600 shadow-orange-200/50"
                        )}
                    >
                        {loading ? (
                            <Loader2 className="h-4 w-4 animate-spin" />
                        ) : (
                            <Send className="h-4 w-4" />
                        )}
                        Enviar
                    </button>
                </div>
            </div>
        </LinearCard>
    );
}
