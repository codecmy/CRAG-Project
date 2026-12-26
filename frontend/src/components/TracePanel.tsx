import { Activity, ExternalLink, Globe, Layers } from 'lucide-react'
import type { Trace } from '../types'

interface Props {
  trace: Trace | null
  langsmithUrl?: string | null
}

const badge = (verdict: string) =>
  verdict === 'CORRECT'
    ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30'
    : verdict === 'INCORRECT'
      ? 'bg-rose-500/15 text-rose-300 border-rose-500/30'
      : 'bg-amber-500/15 text-amber-300 border-amber-500/30'

export default function TracePanel({ trace, langsmithUrl }: Props) {
  return (
    <aside className="hidden h-full w-96 shrink-0 flex-col border-l border-edge bg-panel lg:flex">
      <div className="flex items-center justify-between border-b border-edge px-4 py-3">
        <div className="flex items-center gap-2 text-sm font-semibold">
          <Activity size={16} className="text-sky-400" /> CRAG Trace
        </div>
        {langsmithUrl && (
          <a
            href={langsmithUrl}
            target="_blank"
            rel="noreferrer"
            className="flex items-center gap-1 text-[11px] text-sky-300 hover:underline"
          >
            LangSmith <ExternalLink size={11} />
          </a>
        )}
      </div>

      <div className="flex-1 space-y-5 overflow-y-auto p-4 text-xs">
        {!trace ? (
          <p className="text-slate-500">
            Run a query to inspect retrieval verdicts, relevance scores, query rewriting,
            sentence-level filtering, and budget usage.
          </p>
        ) : (
          <>
            <div className="rounded-lg border border-edge bg-ink p-3">
              <div className="flex items-center justify-between">
                <span className="text-[11px] uppercase tracking-wider text-slate-400">Verdict</span>
                {trace.verdict && (
                  <span className={`rounded border px-2 py-0.5 font-semibold ${badge(trace.verdict)}`}>
                    {trace.verdict}
                  </span>
                )}
              </div>
              <p className="mt-2 text-slate-300">{trace.reason}</p>
              {trace.thresholds && (
                <p className="mt-1 text-slate-500">
                  Thresholds: upper &gt; {trace.thresholds.upper}, lower &lt;{' '}
                  {trace.thresholds.lower}
                </p>
              )}
              {trace.status && <p className="mt-2 text-sky-300">{trace.status}</p>}
            </div>

            <div>
              <div className="mb-2 flex items-center gap-1.5 font-semibold text-slate-300">
                <Layers size={14} /> Document relevance ({trace.doc_scores?.length || 0})
              </div>
              <div className="space-y-2">
                {trace.doc_scores?.map((d) => (
                  <div key={d.index} className="rounded border border-edge bg-ink p-2">
                    <div className="flex items-center justify-between">
                      <span className="truncate text-slate-300">
                        {d.source}{d.page !== null && d.page !== undefined ? ` · p.${d.page + 1}` : ''}
                      </span>
                      <span
                        className={`font-mono font-semibold ${
                          d.kept ? 'text-emerald-400' : 'text-rose-400'
                        }`}
                      >
                        {d.score.toFixed(2)}
                      </span>
                    </div>
                    <div className="mt-1 h-1.5 w-full overflow-hidden rounded bg-slate-800">
                      <div
                        className={`h-full ${d.kept ? 'bg-emerald-500' : 'bg-rose-500'}`}
                        style={{ width: `${Math.round(d.score * 100)}%` }}
                      />
                    </div>
                    <p className="mt-1 text-[11px] text-slate-500">{d.reason}</p>
                  </div>
                ))}
                {!trace.doc_scores?.length && <p className="text-slate-500">No chunks scored.</p>}
              </div>
            </div>

            {(trace.web_query || trace.web_sources?.length) && (
              <div>
                <div className="mb-2 flex items-center gap-1.5 font-semibold text-slate-300">
                  <Globe size={14} /> Web refinement
                </div>
                {trace.web_query && (
                  <p className="rounded border border-edge bg-ink p-2 text-slate-300">
                    Rewritten query: <span className="text-sky-300">{trace.web_query}</span>
                  </p>
                )}
                <ul className="mt-2 space-y-1">
                  {trace.web_sources?.map((s, i) => (
                    <li key={i}>
                      <a
                        href={s.url}
                        target="_blank"
                        rel="noreferrer"
                        className="text-sky-300 hover:underline"
                      >
                        {s.title || s.url}
                      </a>
                    </li>
                  ))}
                </ul>
              </div>
            )}

            <div>
              <div className="mb-2 font-semibold text-slate-300">
                Sentence refinement ({trace.kept_strips?.length || 0} / {trace.strips_total || 0} kept)
              </div>
              <ul className="space-y-1.5">
                {trace.kept_strips?.map((s, i) => (
                  <li key={i} className="rounded border border-emerald-500/20 bg-emerald-500/5 p-2 text-slate-300">
                    {s}
                  </li>
                ))}
              </ul>
            </div>

            {trace.budget && (
              <div className="rounded-lg border border-edge bg-ink p-3">
                <div className="mb-1 font-semibold text-slate-300">Execution budget</div>
                <div className="grid grid-cols-2 gap-y-1 text-slate-400">
                  <span>Groq calls</span>
                  <span className="text-right font-mono text-slate-200">
                    {trace.budget.groq_calls ?? 0}
                  </span>
                  <span>Doc evals</span>
                  <span className="text-right font-mono text-slate-200">
                    {trace.budget.doc_eval_calls ?? 0}
                  </span>
                  <span>Sentence filters</span>
                  <span className="text-right font-mono text-slate-200">
                    {trace.budget.filter_calls ?? 0}
                  </span>
                  <span>Est. tokens</span>
                  <span className="text-right font-mono text-slate-200">
                    {trace.budget.tokens_estimate ?? 0}
                  </span>
                </div>
                {trace.budget.notes?.length ? (
                  <ul className="mt-2 space-y-0.5 text-[11px] text-amber-300">
                    {trace.budget.notes.map((n, i) => (
                      <li key={i}>{n}</li>
                    ))}
                  </ul>
                ) : null}
              </div>
            )}
          </>
        )}
      </div>
    </aside>
  )
}
