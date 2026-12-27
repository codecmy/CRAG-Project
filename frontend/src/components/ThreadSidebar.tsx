import { FileText, Loader2, MessageSquarePlus, PanelLeft, Plus, Trash2 } from 'lucide-react'
import type { DocumentItem, Thread } from '../types'

interface Props {
  threads: Thread[]
  activeThread: string | null
  documents: DocumentItem[]
  onSelect: (id: string) => void
  onNew: () => void
  onDeleteThread: (id: string) => void
  onOpenUpload: () => void
  onDeleteDocument: (id: string) => void
}

function statusLabel(status: string) {
  if (status === 'indexed') return { text: 'Ready', cls: 'text-emerald-700 bg-emerald-50 border-emerald-200' }
  if (status === 'failed') return { text: 'Failed', cls: 'text-rose-700 bg-rose-50 border-rose-200' }
  return { text: 'Indexing', cls: 'text-amber-700 bg-amber-50 border-amber-200' }
}

export default function ThreadSidebar({
  threads,
  activeThread,
  documents,
  onSelect,
  onNew,
  onDeleteThread,
  onOpenUpload,
  onDeleteDocument,
}: Props) {
  return (
    <aside className="flex h-full w-[292px] shrink-0 flex-col border-r border-edge bg-[#fbfcfd]">
      <div className="p-4">
        <button
          onClick={onNew}
          className="flex w-full items-center justify-center gap-2 rounded-xl bg-brand px-4 py-2.5 text-sm font-medium text-white shadow-sm transition hover:bg-teal-700 active:translate-y-px"
        >
          <MessageSquarePlus size={16} /> New question
        </button>
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto px-3 pb-4">
        <SectionHead icon={<PanelLeft size={13} />} title="Conversations" count={threads.length} />
        <ul className="mt-2 space-y-1">
          {threads.map((t) => (
            <li key={t.id} className="group flex items-center gap-1">
              <button
                onClick={() => onSelect(t.id)}
                className={`flex min-w-0 flex-1 items-center gap-2 rounded-lg px-3 py-2 text-left text-sm transition ${
                  activeThread === t.id
                    ? 'bg-white text-slate-900 shadow-sm ring-1 ring-edge'
                    : 'text-slate-600 hover:bg-white hover:text-slate-900'
                }`}
                title={t.title}
              >
                <span className={`h-1.5 w-1.5 shrink-0 rounded-full ${activeThread === t.id ? 'bg-brand' : 'bg-slate-300'}`} />
                <span className="truncate">{t.title}</span>
              </button>
              <button
                onClick={() => onDeleteThread(t.id)}
                className="rounded-md p-1.5 text-slate-400 opacity-0 transition hover:bg-rose-50 hover:text-rose-600 group-hover:opacity-100"
                title="Delete conversation"
              >
                <Trash2 size={14} />
              </button>
            </li>
          ))}
          {threads.length === 0 && (
            <li className="rounded-lg border border-dashed border-edge px-3 py-4 text-center text-xs leading-relaxed text-subtle">
              Your conversations will appear here.
            </li>
          )}
        </ul>

        <div className="mt-7">
          <SectionHead
            icon={<FileText size={13} />}
            title="Your documents"
            count={documents.length}
            action={
              <button
                onClick={onOpenUpload}
                className="flex items-center gap-1 rounded-md px-2 py-1 text-[11px] font-medium text-brand hover:bg-teal-50"
              >
                <Plus size={13} /> Add PDF
              </button>
            }
          />
          <ul className="mt-2 space-y-1.5">
            {documents.map((d) => {
              const st = statusLabel(d.status)
              return (
                <li key={d.id} className="group rounded-lg border border-edge bg-white px-3 py-2.5 shadow-[0_1px_1px_rgba(15,23,42,.02)]">
                  <div className="flex items-start gap-2">
                    <div className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-md bg-slate-100 text-slate-500">
                      {d.status === 'processing' ? <Loader2 size={14} className="animate-spin text-amber-600" /> : <FileText size={14} />}
                    </div>
                    <div className="min-w-0 flex-1">
                      <div className="truncate text-[13px] font-medium text-slate-800" title={d.filename}>
                        {d.filename}
                      </div>
                      <div className="mt-1 flex items-center gap-2">
                        <span className={`inline-flex items-center rounded-full border px-1.5 py-0 text-[10px] font-medium ${st.cls}`}>
                          {st.text}
                        </span>
                        {d.status === 'indexed' && (
                          <span className="text-[10px] text-subtle">{d.chunk_count} sections</span>
                        )}
                      </div>
                      {d.status === 'failed' && d.error && (
                        <p className="mt-1.5 line-clamp-2 text-[11px] leading-relaxed text-rose-600" title={d.error}>
                          {d.error}
                        </p>
                      )}
                    </div>
                    <button
                      onClick={() => onDeleteDocument(d.id)}
                      className="rounded-md p-1 text-slate-400 opacity-0 transition hover:bg-rose-50 hover:text-rose-600 group-hover:opacity-100"
                      title="Remove document"
                    >
                      <Trash2 size={13} />
                    </button>
                  </div>
                </li>
              )
            })}
            {documents.length === 0 && (
              <li className="rounded-lg border border-dashed border-edge bg-white px-3 py-5 text-center">
                <div className="mx-auto mb-2 flex h-9 w-9 items-center justify-center rounded-full bg-slate-100 text-slate-400">
                  <FileText size={16} />
                </div>
                <p className="text-xs leading-relaxed text-subtle">Add a PDF so answers can be grounded in your material.</p>
                <button onClick={onOpenUpload} className="mt-2 text-xs font-medium text-brand hover:underline">Upload a PDF</button>
              </li>
            )}
          </ul>
        </div>
      </div>
    </aside>
  )
}

function SectionHead({ icon, title, count, action }: { icon: React.ReactNode; title: string; count: number; action?: React.ReactNode }) {
  return (
    <div className="flex items-center justify-between px-1">
      <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-[0.08em] text-slate-400">
        <span className="text-slate-400">{icon}</span>
        <span>{title}</span>
        <span className="ml-0.5 rounded-full bg-slate-100 px-1.5 py-0.5 text-[10px] font-medium text-slate-500">{count}</span>
      </div>
      {action}
    </div>
  )
}
