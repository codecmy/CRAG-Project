import { useEffect, useMemo, useRef, useState } from 'react'
import { AlertCircle, ArrowUp, BookOpen, FileUp, Globe, Loader2, Search, Sparkles } from 'lucide-react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { getMessages, getRun, streamChat } from '../lib/api'
import { AuthImage } from './AuthImage'
import type { ChatMessage, Trace } from '../types'

interface Props {
  threadId: string | null
  hasDocuments: boolean
  selectedDocumentIds: string[] | null
  onThreadCreated: (id: string) => void
  onTrace: (trace: Trace | null) => void
  onRateLimit: (retryAfter?: number) => void
  onBusyChange: (busy: boolean) => void
  onOpenUpload: () => void
}

const STARTERS = [
  'Summarize the key points from my selected books',
  'What do these sources say about this topic?',
  'Compare what my library says with current web sources',
  'Find the most relevant passage and cite its version',
]

export default function ChatWindow({
  threadId,
  hasDocuments,
  selectedDocumentIds,
  onThreadCreated,
  onTrace,
  onRateLimit,
  onBusyChange,
  onOpenUpload,
}: Props) {
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState(false)
  const [status, setStatus] = useState('')
  const [activeThread, setActiveThread] = useState<string | null>(threadId)
  const [loadingThread, setLoadingThread] = useState(false)
  const bottomRef = useRef<HTMLDivElement>(null)

  useEffect(() => { setActiveThread(threadId) }, [threadId])

  useEffect(() => {
    let cancelled = false
    const load = async () => {
      if (!threadId) { setMessages([]); onTrace(null); return }
      setLoadingThread(true)
      try {
        const stored = await getMessages(threadId)
        const hydrated: ChatMessage[] = await Promise.all(
          stored.map(async (m) => {
            if (m.role === 'assistant' && m.run_id) {
              try {
                const run = await getRun(m.run_id)
                return { role: 'assistant' as const, content: m.content, trace: run.trace, runId: m.run_id, latencyMs: run.latency_ms }
              } catch { return { role: 'assistant' as const, content: m.content } }
            }
            return { role: m.role as 'user' | 'assistant', content: m.content }
          }),
        )
        if (cancelled) return
        setMessages(hydrated)
        const last = [...hydrated].reverse().find((m) => m.trace)
        onTrace(last?.trace ?? null)
      } finally {
        if (!cancelled) setLoadingThread(false)
      }
    }
    void load()
    return () => { cancelled = true }
  }, [threadId, onTrace])

  useEffect(() => { bottomRef.current?.scrollIntoView({ behavior: 'smooth' }) }, [messages, status])
  useEffect(() => { onBusyChange(busy) }, [busy, onBusyChange])

  const canSend = input.trim().length > 0 && !busy
  const scopeHint = useMemo(() => {
    if (selectedDocumentIds === null) return 'Scope: all books in your personal library (or web search if none match).'
    if (selectedDocumentIds.length === 0) return 'Scope: no library versions selected — answers will rely on web search only.'
    return `Scope: ${selectedDocumentIds.length} selected version(s) from your library.`
  }, [selectedDocumentIds])

  const submit = async (text?: string) => {
    const question = (text ?? input).trim()
    if (!question || busy) return
    setInput('')
    setBusy(true)
    setStatus('Checking your library...')
    setMessages((prev) => [...prev, { role: 'user', content: question }, { role: 'assistant', content: '' }])
    try {
      await streamChat(question, activeThread, selectedDocumentIds, ({ event, data }) => {
        const payload = data as any
        if (event === 'status') setStatus(payload.text || '')
        if (event === 'thread') {
          const tid = payload.thread_id as string
          if (tid && tid !== activeThread) { setActiveThread(tid); onThreadCreated(tid) }
        }
        if (event === 'token') {
          setMessages((prev) => { const next = [...prev]; const last = next[next.length - 1]; if (last?.role === 'assistant') last.content += payload.text || ''; return next })
        }
        if (event === 'result') {
          setMessages((prev) => {
            const next = [...prev]
            const last = next[next.length - 1]
            if (last?.role === 'assistant') { last.content = payload.answer || last.content; last.trace = payload.trace; last.runId = payload.run_id; last.latencyMs = payload.latency_ms }
            return next
          })
          if (payload.trace) onTrace(payload.trace)
          setStatus('')
        }
        if (event === 'error') {
          if (payload?.error === 'rate_limited') onRateLimit(typeof payload?.retry_after === 'number' ? payload.retry_after : undefined)
          const message = payload?.message || payload?.text || 'Something went wrong. Please try again.'
          setMessages((prev) => { const next = [...prev]; const last = next[next.length - 1]; if (last?.role === 'assistant') { last.content = message; last.error = payload } return next })
          setStatus('')
        }
      })
    } catch (e: any) {
      if (e?.status === 429) onRateLimit(e.retryAfter)
      const msg = e?.message || 'Something went wrong. Please try again.'
      setMessages((prev) => { const next = [...prev]; const last = next[next.length - 1]; if (last?.role === 'assistant' && !last.content) last.content = msg; return next })
    } finally {
      setBusy(false); setStatus('')
    }
  }

  return (
    <main className="flex min-w-0 flex-1 flex-col bg-mist/30">
      <div className="min-h-0 flex-1 overflow-y-auto px-4 py-6 sm:px-8">
        <div className="mx-auto max-w-3xl">
          {messages.length === 0 && !loadingThread ? (
            <div className="py-10 sm:py-16">
              <div className="mb-8 max-w-2xl">
                <div className="mb-4 inline-flex items-center gap-2 rounded-full border border-brand/10 bg-brand-soft px-3 py-1 text-xs font-medium text-brand">
                  <Sparkles size={13} /> Grounded answers from your office library
                </div>
                <h2 className="text-3xl font-semibold tracking-tight text-slate-900 sm:text-4xl">Ask your library.</h2>
                <p className="mt-3 text-[15px] leading-7 text-slate-600">Select books/versions from My Library. Answers come from the selected sources and show which version was used. If your library has no relevant answer, CRAG falls back to web search.</p>
                <p className="mt-3 rounded-xl border border-edge bg-white px-3 py-2 text-xs text-slate-500">{scopeHint}</p>
              </div>

              {!hasDocuments && (
                <div className="mb-6 flex items-start gap-3 rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-900">
                  <BookOpen size={18} className="mt-0.5 shrink-0" />
                  <div>
                    <p className="font-medium">Add a book to get started</p>
                    <p className="mt-0.5 text-amber-800/90">Upload a PDF, or add a public book from Grand Library. You can then select which version to use for answers.</p>
                    <button onClick={onOpenUpload} className="mt-2 inline-flex items-center gap-1.5 rounded-lg bg-white px-3 py-1.5 text-xs font-medium text-amber-900 ring-1 ring-amber-200 hover:bg-amber-100">
                      <FileUp size={13} /> Upload a PDF
                    </button>
                  </div>
                </div>
              )}

              <div className="grid gap-3 sm:grid-cols-2">
                {STARTERS.map((s) => (
                  <button key={s} onClick={() => void submit(s)} className="group rounded-xl border border-edge bg-white p-4 text-left text-sm text-slate-700 shadow-[0_1px_2px_rgba(15,23,42,0.03)] transition hover:-translate-y-0.5 hover:border-brand/20 hover:shadow-soft">
                    <span className="block leading-6">{s}</span>
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="space-y-6 py-2">
              {loadingThread && <div className="flex items-center gap-2 text-sm text-slate-500"><Loader2 size={15} className="animate-spin" /> Loading conversation...</div>}
              {messages.map((m, i) => (
                <div key={i} className={m.role === 'user' ? 'flex justify-end' : 'flex justify-start'}>
                  {m.role === 'user' ? (
                    <div className="max-w-[85%] rounded-2xl rounded-br-md bg-brand px-4 py-3 text-[14px] leading-7 text-white shadow-sm">
                      <p className="whitespace-pre-wrap">{m.content}</p>
                    </div>
                  ) : (
                    <div className="w-full max-w-[92%]">
                      <div className="mb-2 flex items-center gap-2 text-xs font-medium text-slate-500">
                        <span className="flex h-6 w-6 items-center justify-center rounded-md bg-brand-soft text-brand"><Search size={13} /></span>
                        Answer
                        {m.trace?.verdict && <span className={`rounded-full px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wide ${m.trace.verdict === 'correct' ? 'bg-emerald-50 text-emerald-700' : m.trace.verdict === 'ambiguous' ? 'bg-amber-50 text-amber-700' : 'bg-slate-100 text-slate-600'}`}>{m.trace.verdict}</span>}
                      </div>
                      <div className="rounded-2xl rounded-tl-md border border-edge bg-white px-5 py-4 shadow-[0_1px_2px_rgba(15,23,42,0.03)]">
                        {m.content ? (
                          <div className="answer-markdown text-[14px] leading-7 text-slate-800">
                            <ReactMarkdown remarkPlugins={[remarkGfm]}>{m.content}</ReactMarkdown>
                          </div>
                        ) : (
                          <div className="flex items-center gap-2 text-sm text-slate-500"><Loader2 size={15} className="animate-spin text-brand" />{status || 'Thinking...'}</div>
                        )}
                        {m.error && <div className="mt-3 flex items-start gap-2 rounded-lg bg-rose-50 px-3 py-2 text-xs text-rose-700"><AlertCircle size={14} className="mt-0.5 shrink-0" />{m.error.message}</div>}
                      </div>
                      {m.trace?.web_sources && m.trace.web_sources.length > 0 && (
                        <div className="mt-3 px-1">
                          <p className="mb-2 text-[11px] font-semibold uppercase tracking-[0.06em] text-slate-400">Sources</p>
                          {m.trace?.doc_scores?.some((d) => (d as any).book_title || (d as any).version_label) && (
                            <div className="mb-2 flex flex-wrap gap-1.5">
                              {Array.from(new Map((m.trace?.doc_scores || []).filter((d: any) => d.document_id).map((d: any) => [d.document_id, d])).values()).slice(0, 8).map((d: any) => (
                                <span key={String(d.document_id)} className="inline-flex items-center rounded-full border border-edge bg-white px-2 py-0.5 text-[10px] text-slate-600">{d.book_title || d.source}{d.version_label ? ` ${d.version_label}` : ''}{d.page !== null && d.page !== undefined ? ` p.${d.page + 1}` : ''}</span>
                              ))}
                            </div>
                          )}
                          <div className="flex flex-wrap gap-2">{m.trace.web_sources.map((s, idx) => (<a key={idx} href={s.url} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1.5 rounded-full border border-edge bg-white px-3 py-1 text-xs text-slate-600 hover:border-brand/20 hover:text-brand"><Globe size={11} /><span className="max-w-[220px] truncate">{s.title || s.url}</span></a>))}</div>
                        </div>
                      )}
                      {(!m.trace?.web_sources || m.trace.web_sources.length === 0) && m.trace?.doc_scores?.some((d) => (d as any).book_title || (d as any).version_label) && (
                        <div className="mt-3 px-1">
                          <p className="mb-2 text-[11px] font-semibold uppercase tracking-[0.06em] text-slate-400">Sources</p>
                          <div className="mb-2 flex flex-wrap gap-1.5">
                            {Array.from(new Map((m.trace?.doc_scores || []).filter((d: any) => d.document_id).map((d: any) => [d.document_id, d])).values()).slice(0, 8).map((d: any) => (
                              <span key={String(d.document_id)} className="inline-flex items-center rounded-full border border-edge bg-white px-2 py-0.5 text-[10px] text-slate-600">{d.book_title || d.source}{d.version_label ? ` ${d.version_label}` : ''}{d.page !== null && d.page !== undefined ? ` p.${d.page + 1}` : ''}</span>
                            ))}
                          </div>
                        </div>
                      )}
                      {m.trace?.image_results && m.trace.image_results.length > 0 && (
                        <div className="mt-3 px-1">
                          <p className="mb-2 text-[11px] font-semibold uppercase tracking-[0.06em] text-slate-400">Matched images</p>
                          <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
                            {m.trace.image_results.slice(0, 6).map((img: any) => (
                              <AuthImage key={img.image_id} src={img.url} alt={img.source || 'Matched PDF image'} className="h-28 w-full rounded-lg border border-edge bg-white object-contain" />
                            ))}
                          </div>
                          <p className="mt-1 text-[10px] text-slate-400">Images are extracted from selected book versions and matched by semantic similarity.</p>
                        </div>
                      )}
                      {m.latencyMs ? <p className="mt-2 px-1 text-[11px] text-slate-400">{(m.latencyMs / 1000).toFixed(1)}s</p> : null}
                    </div>
                  )}
                </div>
              ))}
              <div ref={bottomRef} />
            </div>
          )}
        </div>
      </div>

      <div className="border-t border-edge/80 bg-white/80 px-4 py-4 backdrop-blur-md sm:px-8">
        <div className="mx-auto max-w-3xl">
          <div className="rounded-2xl border border-edge bg-white shadow-soft transition focus-within:border-brand/30 focus-within:ring-4 focus-within:ring-brand/5">
            <textarea value={input} onChange={(e) => setInput(e.target.value)} onKeyDown={(e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); void submit() } }} rows={1} placeholder={hasDocuments ? 'Ask a question about your selected books...' : 'Upload or add a book, then ask a question...'} className="max-h-40 min-h-[56px] w-full resize-none rounded-2xl bg-transparent px-4 py-4 text-[14px] leading-6 text-slate-800 outline-none placeholder:text-slate-400" />
            <div className="flex items-center justify-between gap-3 border-t border-edge/70 px-3 py-2">
              <div className="flex min-w-0 items-center gap-3">
                <p className="hidden text-[11px] text-slate-400 sm:block">Enter to send · Shift+Enter for a new line</p>
                <p className="truncate text-[11px] text-slate-400">{scopeHint}</p>
              </div>
              <button onClick={() => void submit()} disabled={!canSend} className="inline-flex h-9 w-9 items-center justify-center rounded-xl bg-brand text-white transition hover:bg-brand-dark disabled:cursor-not-allowed disabled:bg-slate-200 disabled:text-slate-400" aria-label="Send message">
                {busy ? <Loader2 size={16} className="animate-spin" /> : <ArrowUp size={16} />}
              </button>
            </div>
          </div>
        </div>
      </div>
    </main>
  )
}
