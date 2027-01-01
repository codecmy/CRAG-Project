import { useEffect, useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { ArrowUp, BookOpenCheck, FileUp, Globe, ShieldCheck, Sparkles } from 'lucide-react'
import { ApiError, getMessages, getRun, streamChat } from '../lib/api'
import type { ChatMessage, ImageResult, Trace } from '../types'
import { AuthImage, ImageLightbox } from './AuthImage'

interface Props {
  threadId: string | null
  hasDocuments: boolean
  onThreadCreated: (id: string) => void
  onTrace: (trace: Trace | null) => void
  onRateLimit: (retryAfter?: number) => void
  onBusyChange: (busy: boolean) => void
  onOpenUpload: () => void
}

function friendlyStatus(raw?: string) {
  if (!raw) return 'Working on itâ€¦'
  const s = raw.toLowerCase()
  if (s.includes('retriev')) return 'Searching your documentsâ€¦'
  if (s.includes('verdict') || s.includes('evaluat') || s.includes('scor')) return 'Checking relevanceâ€¦'
  if (s.includes('rewrit')) return 'Looking for a better angleâ€¦'
  if (s.includes('web')) return 'Checking the web for contextâ€¦'
  if (s.includes('refin')) return 'Picking the most useful evidenceâ€¦'
  if (s.includes('generat') || s.includes('answer')) return 'Writing your answerâ€¦'
  return raw
}

function verdictMeta(v?: string) {
  if (v === 'CORRECT') return { label: 'Grounded', cls: 'bg-emerald-50 text-emerald-700 border-emerald-200', dot: 'bg-emerald-500', note: 'Found strong support in your documents.' }
  if (v === 'INCORRECT') return { label: 'Used web', cls: 'bg-rose-50 text-rose-700 border-rose-200', dot: 'bg-rose-500', note: 'Your documents did not answer this, so web sources were used.' }
  if (v === 'AMBIGUOUS') return { label: 'Mixed evidence', cls: 'bg-amber-50 text-amber-700 border-amber-200', dot: 'bg-amber-500', note: 'Used the best available document and web evidence.' }
  return null
}

export default function ChatWindow({
  threadId,
  hasDocuments,
  onThreadCreated,
  onTrace,
  onRateLimit,
  onBusyChange,
  onOpenUpload,
}: Props) {
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState(false)
  const [liveStatus, setLiveStatus] = useState<string | null>(null)
  const bottomRef = useRef<HTMLDivElement>(null)
  const inputRef = useRef<HTMLTextAreaElement>(null)

  useEffect(() => {
    let cancelled = false
    setMessages([])
    setLiveStatus(null)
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
                latencyMs: run.latency_ms,
              }
            } catch {
              return { role: 'assistant' as const, content: m.content, runId: m.run_id }
            }
          }),
        )
        if (!cancelled) {
          setMessages(hydrated)
          const last = [...hydrated].reverse().find((m) => m.trace)
          if (last?.trace) onTrace(last.trace)
        }
      } catch (e) {
        console.error('Failed to load thread', e)
      }
    })()
    return () => { cancelled = true }
  }, [threadId, onTrace])

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, liveStatus])

  const resizeInput = () => {
    const el = inputRef.current
    if (!el) return
    el.style.height = '0px'
    el.style.height = Math.min(el.scrollHeight, 160) + 'px'
  }

  const send = async (text?: string) => {
    const question = (text ?? input).trim()
    if (!question || busy) return
    setInput('')
    if (inputRef.current) inputRef.current.style.height = 'auto'
    setBusy(true)
    onBusyChange(true)
    setLiveStatus('Searching your documentsâ€¦')
    setMessages((prev) => [...prev, { role: 'user', content: question }, { role: 'assistant', content: '' }])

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
          const trace = payload.trace as Trace | undefined
          if (trace) onTrace(trace)
          setLiveStatus(friendlyStatus(String(payload.message || trace?.status || '')))
        } else if (event === 'token') {
          setLiveStatus('Writing your answerâ€¦')
          updateAssistant((m) => ({ ...m, content: m.content + String(payload.text || '') }))
        } else if (event === 'rate_limit' || event === 'error') {
          const err = {
            error: String(payload.error || event),
            message: String(payload.message || 'Something went wrong. Please try again.'),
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
            latencyMs: Number(payload.latency_ms || 0),
          }
          updateAssistant(() => result)
          onTrace(trace)
          setLiveStatus(null)
          if (payload.thread_id) onThreadCreated(String(payload.thread_id))
        }
      })
    } catch (e) {
      const retryAfter = e instanceof ApiError ? e.retryAfter : undefined
      if (e instanceof ApiError && e.status === 429) onRateLimit(retryAfter)
      updateAssistant((m) => ({
        ...m,
        content: m.content || "Sorry â€” I couldn't finish that answer.",
        error: {
          error: e instanceof ApiError && e.status === 429 ? 'rate_limit_exceeded' : 'api_error',
          message: e instanceof Error ? e.message : 'Something went wrong. Please try again.',
          retry_after: retryAfter,
        },
      }))
    } finally {
      setBusy(false)
      onBusyChange(false)
      setLiveStatus(null)
    }
  }

  const suggestions = [
    'What is ReLU function?',
    'Summarize the key ideas from my document',
    'What does this document say about consistency?',
  ]

  return (
    <section className="flex min-w-0 flex-1 flex-col">
      <div className="flex-1 overflow-y-auto px-4 py-6 sm:px-8">
        <div className="mx-auto flex max-w-3xl flex-col gap-6">
          {messages.length === 0 && (
            <div className="py-10 fade-up sm:py-16">
              <div className="mx-auto max-w-2xl text-center">
                <div className="mx-auto mb-5 flex h-14 w-14 items-center justify-center rounded-2xl bg-white text-brand shadow-soft ring-1 ring-edge">
                  <Sparkles size={26} />
                </div>
                <h2 className="font-display text-3xl font-semibold tracking-tight text-slate-900 sm:text-4xl">
                  Ask your documents anything
                </h2>
                <p className="mx-auto mt-3 max-w-lg text-[15px] leading-relaxed text-subtle">
                  I search your PDFs, check whether the evidence is actually useful, and only then answer.
                  If your documents don&apos;t cover it, I&apos;ll look it up on the web.
                </p>
              </div>

              <div className="mx-auto mt-10 grid max-w-2xl gap-3 sm:grid-cols-3">
                <Feature icon={<BookOpenCheck size={18} />} title="Grounded answers" text="Based on the passages found in your documents." />
                <Feature icon={<ShieldCheck size={18} />} title="Checked first" text="Weak evidence gets filtered before it becomes an answer." />
                <Feature icon={<Globe size={18} />} title="Web fallback" text="When your PDFs fall short, I can search the web." />
              </div>

              <div className="mx-auto mt-8 max-w-2xl">
                <p className="mb-2 text-center text-xs font-medium uppercase tracking-[0.08em] text-slate-400">Try asking</p>
                <div className="flex flex-wrap justify-center gap-2">
                  {suggestions.map((s) => (
                    <button
                      key={s}
                      onClick={() => void send(s)}
                      className="rounded-full border border-edge bg-white px-4 py-2 text-sm text-slate-700 shadow-[0_1px_1px_rgba(15,23,42,.03)] transition hover:border-teal-200 hover:bg-brandSoft hover:text-brand"
                    >
                      {s}
                    </button>
                  ))}
                </div>
                {!hasDocuments && (
                  <div className="mx-auto mt-8 flex max-w-md items-center gap-3 rounded-xl border border-dashed border-teal-200 bg-brandSoft/60 px-4 py-3 text-sm text-teal-900">
                    <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-white text-brand ring-1 ring-teal-100">
                      <FileUp size={17} />
                    </div>
                    <div className="min-w-0 flex-1">
                      <p className="font-medium">No documents yet</p>
                      <p className="text-xs text-teal-800/80">Upload a PDF to get answers grounded in your own material.</p>
                    </div>
                    <button onClick={onOpenUpload} className="shrink-0 rounded-lg bg-brand px-3 py-1.5 text-xs font-medium text-white hover:bg-teal-700">Upload</button>
                  </div>
                )}
              </div>
            </div>
          )}

          {messages.map((m, idx) => (
            <MessageBubble key={idx} message={m} />
          ))}

          {busy && liveStatus && (
            <div className="flex items-center gap-3 pl-1 text-sm text-subtle fade-up">
              <div className="flex gap-1">
                <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-teal-400 [animation-delay:0ms]" />
                <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-teal-400 [animation-delay:120ms]" />
                <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-teal-400 [animation-delay:240ms]" />
              </div>
              <span>{liveStatus}</span>
            </div>
          )}
          <div ref={bottomRef} />
        </div>
      </div>

      <div className="border-t border-edge/80 bg-white/70 px-4 py-4 backdrop-blur-sm sm:px-8">
        <form
          onSubmit={(e) => { e.preventDefault(); void send() }}
          className="mx-auto max-w-3xl"
        >
          <div className="rounded-2xl border border-edge bg-white shadow-soft transition focus-within:border-teal-300 focus-within:ring-4 focus-within:ring-teal-500/5">
            <textarea
              ref={inputRef}
              value={input}
              onChange={(e) => { setInput(e.target.value); resizeInput() }}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); void send() }
              }}
              placeholder="Ask a question about your documentsâ€¦"
              rows={1}
              maxLength={2000}
              className="block max-h-40 min-h-[52px] w-full resize-none rounded-2xl bg-transparent px-4 py-3.5 text-[15px] leading-relaxed text-slate-800 outline-none placeholder:text-slate-400"
            />
            <div className="flex items-center justify-between px-3 pb-3">
              <p className="px-1 text-[11px] text-slate-400">Enter to send Â· Shift+Enter for a new line</p>
              <button
                type="submit"
                disabled={!input.trim() || busy}
                className="flex h-9 w-9 items-center justify-center rounded-xl bg-brand text-white transition hover:bg-teal-700 disabled:bg-slate-100 disabled:text-slate-400"
                aria-label="Send"
              >
                <ArrowUp size={17} />
              </button>
            </div>
          </div>
        </form>
      </div>
    </section>
  )
}

function Feature({ icon, title, text }: { icon: React.ReactNode; title: string; text: string }) {
  return (
    <div className="rounded-xl border border-edge bg-white/80 p-4 text-left shadow-[0_1px_1px_rgba(15,23,42,.02)]">
      <div className="mb-2 flex h-8 w-8 items-center justify-center rounded-lg bg-brandSoft text-brand">{icon}</div>
      <div className="text-sm font-medium text-slate-800">{title}</div>
      <div className="mt-1 text-xs leading-relaxed text-subtle">{text}</div>
    </div>
  )
}

function MessageBubble({ message: m }: { message: ChatMessage }) {
  const [previewImage, setPreviewImage] = useState<ImageResult | null>(null)
  if (m.role === 'user') {
    return (
      <div className="flex justify-end fade-up">
        <div className="max-w-[85%] rounded-2xl rounded-br-md bg-slate-900 px-4 py-3 text-[15px] leading-relaxed text-white shadow-sm sm:max-w-[75%]">
          {m.content}
        </div>
      </div>
    )
  }

  const v = verdictMeta(m.trace?.verdict)
  const showSources = (m.trace?.web_sources?.length || 0) > 0
  const images = m.trace?.image_results || []
  const notes = m.trace?.budget?.notes || []

  return (
    <div className="flex justify-start fade-up">
      <div className="max-w-[92%] sm:max-w-[85%]">
        <div className="rounded-2xl rounded-bl-md border border-edge bg-white px-5 py-4 shadow-[0_1px_2px_rgba(15,23,42,.03)]">
          {v && (
            <div className="mb-3 flex flex-wrap items-center gap-2">
              <span className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-semibold ${v.cls}`}>
                <span className={`h-1.5 w-1.5 rounded-full ${v.dot}`} />
                {v.label}
              </span>
              {m.latencyMs ? <span className="text-[11px] text-slate-400">{(m.latencyMs / 1000).toFixed(1)}s</span> : null}
            </div>
          )}

          <div className="prose prose-sm max-w-none">
            {m.content ? (
              <ReactMarkdown remarkPlugins={[remarkGfm]}>{m.content}</ReactMarkdown>
            ) : (
              <span className="text-slate-400">Thinkingâ€¦</span>
            )}
          </div>

          {m.error && (
            <div className="mt-3 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-sm text-rose-700">
              {m.error.message}
              {m.error.retry_after ? <span className="text-rose-600"> Try again in {m.error.retry_after}s.</span> : null}
            </div>
          )}

          {notes.length > 0 && !m.error && (
            <p className="mt-3 text-[11px] leading-relaxed text-slate-400">
              Note: used the strongest available source evidence for this answer.
            </p>
          )}

          {images.length > 0 && (
            <div className="mt-4 border-t border-edge pt-3">
              <p className="mb-2 text-[11px] font-semibold uppercase tracking-[0.06em] text-slate-400">Relevant images from your documents</p>
              <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
                {images.map((img) => (
                  <button
                    key={img.image_id}
                    type="button"
                    onClick={() => setPreviewImage(img)}
                    className="group overflow-hidden rounded-lg border border-edge bg-slate-50 text-left transition hover:border-teal-200 hover:shadow-sm"
                    title={img.source ? `${img.source}${img.page ? ` (p. ${img.page})` : ''}` : 'Image'}
                  >
                    <AuthImage
                      src={img.url}
                      alt={img.source ? `Image from ${img.source}` : 'Relevant document image'}
                      className="h-32 w-full bg-white object-contain"
                      wrapperClassName="h-32 w-full"
                    />
                    <div className="px-2 py-1.5">
                      <div className="truncate text-[10px] font-medium text-slate-600 group-hover:text-brand">
                        {img.source || 'Document image'}
                      </div>
                      <div className="mt-0.5 flex items-center justify-between text-[10px] text-slate-400">
                        <span>{img.page ? `Page ${img.page}` : ''}</span>
                        <span>{Math.round(img.score * 100)}% match</span>
                      </div>
                    </div>
                  </button>
                ))}
              </div>
            </div>
          )}

          <ImageLightbox image={previewImage} onClose={() => setPreviewImage(null)} />

          {showSources && (
            <div className="mt-4 border-t border-edge pt-3">
              <p className="mb-2 text-[11px] font-semibold uppercase tracking-[0.06em] text-slate-400">Sources</p>
              <div className="flex flex-wrap gap-2">
                {m.trace!.web_sources!.map((s, i) => (
                  <a
                    key={i}
                    href={s.url}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex max-w-full items-center gap-1.5 rounded-lg border border-edge bg-slate-50 px-2.5 py-1.5 text-xs text-slate-700 transition hover:border-teal-200 hover:bg-brandSoft hover:text-brand"
                  >
                    <Globe size={12} className="shrink-0 text-slate-400" />
                    <span className="truncate">{s.title || s.url}</span>
                  </a>
                ))}
              </div>
            </div>
          )}
        </div>
        {v && <p className="mt-1.5 px-1 text-[11px] text-slate-400">{v.note}</p>}
      </div>
    </div>
  )
}
