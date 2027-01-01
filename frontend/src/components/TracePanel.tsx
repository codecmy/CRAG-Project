import { useState } from 'react'
import { BookOpen, CheckCircle2, Globe, ImageIcon, Search, Sparkles } from 'lucide-react'
import type { ImageResult, Trace } from '../types'
import { AuthImage, ImageLightbox } from './AuthImage'

interface Props {
  trace: Trace | null
}

function verdictMeta(v?: string) {
  if (v === 'CORRECT') return { label: 'Grounded in your documents', cls: 'text-emerald-700 bg-emerald-50 border-emerald-200', bar: 'bg-emerald-500' }
  if (v === 'INCORRECT') return { label: 'Documents missed — used web', cls: 'text-rose-700 bg-rose-50 border-rose-200', bar: 'bg-rose-400' }
  if (v === 'AMBIGUOUS') return { label: 'Mixed evidence', cls: 'text-amber-700 bg-amber-50 border-amber-200', bar: 'bg-amber-400' }
  return { label: 'Waiting for a question', cls: 'text-slate-600 bg-slate-50 border-slate-200', bar: 'bg-slate-300' }
}

export default function TracePanel({ trace }: Props) {
  const [previewImage, setPreviewImage] = useState<ImageResult | null>(null)
  const v = verdictMeta(trace?.verdict)
  const kept = trace?.kept_strips?.length || 0
  const total = trace?.strips_total || 0
  const notes = trace?.budget?.notes || []

  return (
    <aside className="hidden h-full w-[340px] shrink-0 flex-col border-l border-edge bg-[#fbfcfd] xl:flex">
      <div className="border-b border-edge px-5 py-4">
        <div className="flex items-center gap-2">
          <div className="flex h-7 w-7 items-center justify-center rounded-lg bg-brandSoft text-brand">
            <Search size={14} />
          </div>
          <div>
            <h2 className="font-display text-sm font-semibold text-slate-900">Answer evidence</h2>
            <p className="text-[11px] text-subtle">How this answer was checked</p>
          </div>
        </div>
      </div>

      <div className="flex-1 space-y-4 overflow-y-auto p-4">
        {!trace ? (
          <div className="rounded-xl border border-dashed border-edge bg-white px-4 py-8 text-center">
            <div className="mx-auto mb-3 flex h-10 w-10 items-center justify-center rounded-full bg-slate-100 text-slate-400">
              <Sparkles size={18} />
            </div>
            <p className="text-sm font-medium text-slate-700">No answer yet</p>
            <p className="mt-1 text-xs leading-relaxed text-subtle">
              Ask a question and you&apos;ll see which sources were used and how confident the answer was.
            </p>
          </div>
        ) : (
          <>
            <div className="rounded-xl border border-edge bg-white p-4 shadow-[0_1px_1px_rgba(15,23,42,.02)]">
              <p className="text-[11px] font-semibold uppercase tracking-[0.08em] text-slate-400">Result</p>
              <div className={`mt-2 inline-flex items-center gap-2 rounded-full border px-3 py-1.5 text-xs font-semibold ${v.cls}`}>
                <span className={`h-1.5 w-1.5 rounded-full ${v.bar}`} />
                {v.label}
              </div>
              {trace.reason && <p className="mt-3 text-sm leading-relaxed text-slate-600">{trace.reason}</p>}
            </div>

            <div className="rounded-xl border border-edge bg-white p-4 shadow-[0_1px_1px_rgba(15,23,42,.02)]">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <BookOpen size={14} className="text-slate-400" />
                  <p className="text-sm font-medium text-slate-800">Document matches</p>
                </div>
                <span className="text-[11px] text-subtle">{trace.doc_scores?.length || 0} checked</span>
              </div>
              <div className="mt-3 space-y-3">
                {(trace.doc_scores || []).map((d) => {
                  const pct = Math.round(Math.max(0, Math.min(1, d.score)) * 100)
                  const good = d.score >= 0.7
                  const ok = d.score >= 0.3
                  return (
                    <div key={d.index}>
                      <div className="flex items-center justify-between gap-3 text-xs">
                        <span className="min-w-0 truncate text-slate-600" title={d.source}>
                          {d.source}{d.page !== null && d.page !== undefined ? ` · p.${d.page + 1}` : ''}
                        </span>
                        <span className={`shrink-0 font-medium ${good ? 'text-emerald-700' : ok ? 'text-amber-700' : 'text-slate-400'}`}>
                          {good ? 'Strong' : ok ? 'Partial' : 'Weak'}
                        </span>
                      </div>
                      <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-slate-100">
                        <div
                          className={`h-full rounded-full ${good ? 'bg-emerald-500' : ok ? 'bg-amber-400' : 'bg-slate-300'}`}
                          style={{ width: `${pct}%` }}
                        />
                      </div>
                    </div>
                  )
                })}
                {!trace.doc_scores?.length && <p className="text-xs text-subtle">No document passages were checked.</p>}
              </div>
            </div>

            {(trace.image_results?.length || 0) > 0 && (
              <div className="rounded-xl border border-edge bg-white p-4 shadow-[0_1px_1px_rgba(15,23,42,.02)]">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <ImageIcon size={14} className="text-slate-400" />
                    <p className="text-sm font-medium text-slate-800">Relevant images</p>
                  </div>
                  <span className="text-[11px] text-subtle">{trace.image_results?.length || 0} found</span>
                </div>
                <div className="mt-3 grid grid-cols-2 gap-2">
                  {(trace.image_results || []).slice(0, 4).map((img) => (
                    <button
                      key={img.image_id}
                      type="button"
                      onClick={() => setPreviewImage(img)}
                      className="block overflow-hidden rounded-lg border border-edge bg-slate-50 text-left transition hover:border-teal-200"
                    >
                      <AuthImage
                        src={img.url}
                        alt={img.source || 'Relevant image'}
                        className="h-24 w-full bg-white object-contain"
                        wrapperClassName="h-24 w-full"
                      />
                      <div className="truncate px-1.5 py-1 text-[10px] text-slate-500">
                        {img.page ? `Page ${img.page}` : 'Image'}
                        {` · ${Math.round(img.score * 100)}%`}
                      </div>
                    </button>
                  ))}
                </div>
                <p className="mt-2 text-[11px] text-subtle">Matched semantically from images extracted from your PDFs. Click to enlarge.</p>
              </div>
            )}

            <ImageLightbox image={previewImage} onClose={() => setPreviewImage(null)} />

            {(trace.web_query || (trace.web_sources?.length || 0) > 0) && (
              <div className="rounded-xl border border-edge bg-white p-4 shadow-[0_1px_1px_rgba(15,23,42,.02)]">
                <div className="flex items-center gap-2">
                  <Globe size={14} className="text-slate-400" />
                  <p className="text-sm font-medium text-slate-800">Web check</p>
                </div>
                {trace.web_query && (
                  <p className="mt-2 text-xs leading-relaxed text-slate-600">
                    <span className="text-subtle">Looked up: </span>
                    <span className="font-medium text-slate-700">{trace.web_query}</span>
                  </p>
                )}
                <ul className="mt-3 space-y-2">
                  {(trace.web_sources || []).map((s, i) => (
                    <li key={i}>
                      <a
                        href={s.url}
                        target="_blank"
                        rel="noreferrer"
                        className="block truncate text-xs text-brand hover:underline"
                        title={s.title || s.url}
                      >
                        {s.title || s.url}
                      </a>
                    </li>
                  ))}
                </ul>
              </div>
            )}

            <div className="rounded-xl border border-edge bg-white p-4 shadow-[0_1px_1px_rgba(15,23,42,.02)]">
              <div className="flex items-center gap-2">
                <CheckCircle2 size={14} className="text-slate-400" />
                <p className="text-sm font-medium text-slate-800">Evidence used</p>
              </div>
              <p className="mt-2 text-2xl font-semibold text-slate-900">
                {kept}
                <span className="ml-1 text-sm font-normal text-subtle">/ {total} useful pieces</span>
              </p>
              <p className="mt-1 text-xs leading-relaxed text-subtle">
                The answer was built from the most relevant pieces of evidence.
              </p>
              {notes.length > 0 && (
                <div className="mt-3 rounded-lg bg-amber-50 px-3 py-2 text-[11px] leading-relaxed text-amber-800">
                  Some evidence was limited by safety/quality checks; the strongest available source was used.
                </div>
              )}
            </div>
          </>
        )}
      </div>
    </aside>
  )
}
