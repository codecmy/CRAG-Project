import { useEffect, useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { Send, Sparkles } from 'lucide-react'
import { ApiError, getMessages, getRun, streamChat } from '../lib/api'
import type { ChatMessage, Trace } from '../types'

interface Props {
  threadId: string | null
  onThreadCreated: (id: string) => void
  onTrace: (trace: Trace | null) => void
  onLangSmithUrl: (url: string | null) => void
  onRateLimit: (retryAfter?: number) => void
  onBusyChange: (busy: boolean) => void
}

const verdictColor = (v: string) =>
  v === 'CORRECT'
    ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30'
    : v === 'INCORRECT'
      ? 'bg-rose-500/15 text-rose-300 border-rose-500/30'
      : 'bg-amber-500/15 text-amber-300 border-amber-500/30'

export default function ChatWindow({
  threadId,
  onThreadCreated,
  onTrace,
  onLangSmithUrl,
  onRateLimit,
  onBusyChange,
}: Props) {
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState(false)
  const bottomRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    let cancelled = false
    setMessages([])
    onTrace(null)
    if (!threadId) return
    ;(async () => {
      try {
        const stored = await getMessages(threadId)
        const hydrated = await Promise.all(
          stored.map(async (m) => {
            if (m.role !== 'assistant' || !m.run_id) {
              return { role: m.role as 'user' | 'assistant', content: m.content }
            }
            try {
              const run = await getRun(m.run_id)
              return {
                role: 'assistant' as const,
                content: m.content,
                trace: run.trace as Trace,
                runId: m.run_id,
                langsmithRunUrl: run.langsmith_run_url,
                latencyMs: run.latency_ms,
              }
            } catch {
              return { role: 'assistant' as const, content: m.content, runId: m.run_id }
            }
          }),
        )
        if (!cancelled) {
          setMessages(hydrated)
          const lastLink = [...hydrated]
            .reverse()
            .find((m) => m.langsmithRunUrl)?.langsmithRunUrl
          onLangSmithUrl(lastLink ?? null)
        }
      } catch (e) {
        console.error('Failed to load thread', e)
      }
    })()
    return () => {
      cancelled = true
    }
  }, [threadId, onTrace, onLangSmithUrl])

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  const send = async () => {
    const question = input.trim()
    if (!question || busy) return
    setInput('')
    setBusy(true)
    onBusyChange(true)
    setMessages((prev) => [
      ...prev,
      { role: 'user', content: question },
      { role: 'assistant', content: '' },
    ])

    const updateAssistant = (fn: (m: ChatMessage) => ChatMessage) => {
      setMessages((prev) => {
        const next = [...prev]
        next[next.length - 1] = fn(next[next.length - 1])
        return next
      })
    }

    try {
      await streamChat(question, threadId, ({ event, data }) => {
        const payload = data as Record<string, unknown>
        if (event === 'status') {
          onTrace((payload.trace as Trace) || null)
        } else if (event === 'token') {
          const text = String(payload.text || '')
          updateAssistant((m) => ({ ...m, content: m.content + text }))
        } else if (event === 'rate_limit' || event === 'error') {
          const err = {
            error: String(payload.error || event),
            message: String(payload.message || 'Request failed'),
            retry_after: payload.retry_after ? Number(payload.retry_after) : undefined,
          }
          updateAssistant((m) => ({ ...m, error: err }))
          if (event === 'rate_limit') onRateLimit(err.retry_after)
        } else if (event === 'done') {
          const trace = payload.trace as Trace
          const result: ChatMessage = {
            role: 'assistant',
            content: String(payload.answer || ''),
            trace,
            runId: String(payload.run_id || ''),
            langsmithRunUrl: (payload.langsmith_run_url as string | null) || null,
            latencyMs: Number(payload.latency_ms || 0),
          }
          updateAssistant(() => result)
          onTrace(trace)
          onLangSmithUrl(result.langsmithRunUrl ?? null)
          if (payload.thread_id) onThreadCreated(String(payload.thread_id))
        }
      })
    } catch (e) {
      const retryAfter = e instanceof ApiError ? e.retryAfter : undefined
      if (e instanceof ApiError && e.status === 429) onRateLimit(retryAfter)
      updateAssistant((m) => ({
        ...m,
        content: m.content || 'I couldn’t complete that request.',
        error: {
          error: e instanceof ApiError && e.status === 429 ? 'rate_limit_exceeded' : 'api_error',
          message: e instanceof Error ? e.message : 'Request failed',
          retry_after: retryAfter,
        },
      }))
    } finally {
      setBusy(false)
      onBusyChange(false)
    }
  }

  return (
    <section className="flex h-full flex-1 flex-col bg-ink">
      <div className="flex-1 overflow-y-auto px-6 py-6">
        <div className="mx-auto max-w-3xl space-y-6">
          {messages.length === 0 && (
            <div className="flex flex-col items-center justify-center py-24 text-center">
              <Sparkles size={32} className="text-sky-400" />
              <h2 className="mt-4 text-xl font-semibold">Corrective RAG</h2>
              <p className="mt-2 max-w-md text-sm text-slate-400">
                Ask a question grounded in your uploaded PDFs. When retrieval is weak or ambiguous,
                the graph rewrites the query, searches the web, and refines context sentence by
                sentence before answering.
              </p>
            </div>
          )}

          {messages.map((m, idx) => (
            <div key={idx} className={`flex ${m.role === 'user' ? 'justify-end' : 'justify-start'}`}>
              <div
                className={`max-w-[85%] rounded-xl px-4 py-3 text-sm ${
                  m.role === 'user'
                    ? 'bg-sky-600 text-white'
                    : 'border border-edge bg-panel text-slate-100'
                }`}
              >
                {m.role === 'assistant' && m.trace?.verdict && (
                  <div className="mb-2 flex flex-wrap items-center gap-2">
                    <span
                      className={`rounded border px-2 py-0.5 text-[10px] font-semibold tracking-wide ${verdictColor(
                        m.trace.verdict,
                      )}`}
                    >
                      {m.trace.verdict}
                    </span>
                    {m.latencyMs ? (
                      <span className="text-[11px] text-slate-500">{m.latencyMs} ms</span>
                    ) : null}
                  </div>
                )}
                <div className="prose prose-invert prose-sm max-w-none">
                  <ReactMarkdown remarkPlugins={[remarkGfm]}>{m.content}</ReactMarkdown>
                </div>
                {m.error && (
                  <p className="mt-2 rounded bg-rose-500/10 px-2 py-1 text-xs text-rose-300">
                    {m.error.message}
                    {m.error.retry_after ? ` (retry in ${m.error.retry_after}s)` : ''}
                  </p>
                )}
                {m.role === 'assistant' && m.trace?.web_sources?.length ? (
                  <div className="mt-3 border-t border-edge pt-2">
                    <div className="mb-1 text-[11px] font-semibold uppercase text-slate-400">
                      Web sources
                    </div>
                    <div className="flex flex-wrap gap-1.5">
                      {m.trace.web_sources.map((s, i) => (
                        <a
                          key={i}
                          href={s.url}
                          target="_blank"
                          rel="noreferrer"
                          className="rounded border border-edge px-2 py-0.5 text-[11px] text-sky-300 hover:bg-white/5"
                        >
                          {s.title || s.url}
                        </a>
                      ))}
                    </div>
                  </div>
                ) : null}
                {m.role === 'assistant' && m.langsmithRunUrl && (
                  <a
                    href={m.langsmithRunUrl}
                    target="_blank"
                    rel="noreferrer"
                    className="mt-2 inline-block text-[11px] text-slate-400 underline hover:text-sky-300"
                  >
                    View LangSmith trace
                  </a>
                )}
              </div>
            </div>
          ))}
          <div ref={bottomRef} />
        </div>
      </div>

      <div className="border-t border-edge bg-panel p-4">
        <form
          onSubmit={(e) => {
            e.preventDefault()
            void send()
          }}
          className="mx-auto flex max-w-3xl gap-2"
        >
          <input
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ask anything about your documents…"
            maxLength={2000}
            className="flex-1 rounded-lg border border-edge bg-ink px-4 py-2.5 text-sm text-slate-100 outline-none focus:border-sky-500"
          />
          <button
            type="submit"
            disabled={!input.trim() || busy}
            className="flex items-center gap-2 rounded-lg bg-sky-500 px-4 py-2.5 text-sm font-medium text-white hover:bg-sky-400 disabled:opacity-50"
          >
            <Send size={15} /> {busy ? 'Running…' : 'Ask'}
          </button>
        </form>
      </div>
    </section>
  )
}
