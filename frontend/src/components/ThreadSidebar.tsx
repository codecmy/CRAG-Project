import { FileText, MessageSquarePlus, Trash2, Upload } from 'lucide-react'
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
    <aside className="flex h-full w-72 flex-col border-r border-edge bg-panel">
      <div className="p-3">
        <button
          onClick={onNew}
          className="flex w-full items-center justify-center gap-2 rounded-lg bg-sky-500 px-3 py-2 text-sm font-medium text-white hover:bg-sky-400"
        >
          <MessageSquarePlus size={16} /> New chat
        </button>
      </div>

      <div className="flex-1 overflow-y-auto px-3 pb-3">
        <div className="mb-2 flex items-center justify-between text-xs font-semibold uppercase tracking-wider text-slate-400">
          <span>Conversations</span>
          <span>{threads.length}</span>
        </div>
        <ul className="space-y-1">
          {threads.map((t) => (
            <li key={t.id} className="group flex items-center gap-1">
              <button
                onClick={() => onSelect(t.id)}
                className={`flex-1 truncate rounded-md px-2 py-2 text-left text-sm ${
                  activeThread === t.id
                    ? 'bg-sky-500/15 text-sky-200'
                    : 'text-slate-300 hover:bg-white/5'
                }`}
                title={t.title}
              >
                {t.title}
              </button>
              <button
                onClick={() => onDeleteThread(t.id)}
                className="rounded p-1 text-slate-500 opacity-0 hover:text-rose-400 group-hover:opacity-100"
                title="Delete conversation"
              >
                <Trash2 size={14} />
              </button>
            </li>
          ))}
          {threads.length === 0 && (
            <li className="px-2 py-3 text-xs text-slate-500">No conversations yet</li>
          )}
        </ul>

        <div className="mt-6 mb-2 flex items-center justify-between text-xs font-semibold uppercase tracking-wider text-slate-400">
          <span>Knowledge base</span>
          <button
            onClick={onOpenUpload}
            className="rounded p-1 text-sky-400 hover:bg-white/5"
            title="Upload PDF"
          >
            <Upload size={14} />
          </button>
        </div>
        <ul className="space-y-1">
          {documents.map((d) => (
            <li key={d.id} className="group flex items-center gap-1">
              <FileText size={14} className="shrink-0 text-slate-400" />
              <span className="flex-1 truncate text-xs text-slate-300" title={d.filename}>
                {d.filename}
              </span>
              <span
                className={`text-[10px] uppercase ${
                  d.status === 'indexed'
                    ? 'text-emerald-400'
                    : d.status === 'failed'
                      ? 'text-rose-400'
                      : 'text-amber-400'
                }`}
              >
                {d.status}
              </span>
              <button
                onClick={() => onDeleteDocument(d.id)}
                className="rounded p-1 text-slate-500 opacity-0 hover:text-rose-400 group-hover:opacity-100"
                title="Delete document"
              >
                <Trash2 size={13} />
              </button>
            </li>
          ))}
          {documents.length === 0 && (
            <li className="px-2 py-3 text-xs text-slate-500">Upload a PDF to ground answers</li>
          )}
        </ul>
      </div>
    </aside>
  )
}
