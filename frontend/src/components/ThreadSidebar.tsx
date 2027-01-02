import { useMemo, useState } from 'react'
import { Check, FileText, Globe, Loader2, MessageSquarePlus, Plus, Search, Share2, Trash2, Users } from 'lucide-react'
import { addLibraryBook, discoverLibrary, grantBookAccess, listBookGrants, revokeBookAccess, updateBookVisibility } from '../lib/api'
import type { AccessGrant, Book, DocumentItem, LibraryItem, Thread } from '../types'

interface Props {
  threads: Thread[]
  activeThread: string | null
  documents: DocumentItem[]
  library: LibraryItem[]
  selectedDocumentIds: string[] | null
  onSelectedDocumentIdsChange: (ids: string[] | null) => void
  onSelect: (id: string) => void
  onNew: () => void
  onDeleteThread: (id: string) => void
  onOpenUpload: () => void
  onDeleteDocument: (id: string) => void
  onRefreshLibrary: () => void
}

function statusLabel(status: string) {
  if (status === 'indexed') return { text: 'Ready', cls: 'text-emerald-700 bg-emerald-50 border-emerald-200' }
  if (status === 'failed') return { text: 'Failed', cls: 'text-rose-700 bg-rose-50 border-rose-200' }
  return { text: 'Indexing', cls: 'text-amber-700 bg-amber-50 border-amber-200' }
}

export default function ThreadSidebar({
  threads,
  activeThread,
  documents: _documents,
  library,
  selectedDocumentIds,
  onSelectedDocumentIdsChange,
  onSelect,
  onNew,
  onDeleteThread,
  onOpenUpload,
  onDeleteDocument,
  onRefreshLibrary,
}: Props) {
  const [tab, setTab] = useState<'library' | 'discover' | 'chats'>('library')
  const [discoverQ, setDiscoverQ] = useState('')
  const [discoverResults, setDiscoverResults] = useState<Book[]>([])
  const [discoverBusy, setDiscoverBusy] = useState(false)
  const [shareBookId, setShareBookId] = useState<string | null>(null)
  const [shareUserId, setShareUserId] = useState('')
  const [shareMsg, setShareMsg] = useState('')
  const [grants, setGrants] = useState<Record<string, AccessGrant[]>>({})

  const indexedVersions = useMemo(() => library.flatMap((li) => li.book.versions.filter((v) => v.status === 'indexed').map((v) => ({ ...v, book: li.book }))), [library])
  const selectedSet = useMemo(() => new Set(selectedDocumentIds ?? []), [selectedDocumentIds])
  const scopeLabel = selectedDocumentIds === null
    ? `All my library books (${indexedVersions.length} indexed versions)`
    : `${selectedDocumentIds.length} version(s) selected`

  const toggleVersion = (id: string) => {
    if (selectedDocumentIds === null) {
      // switch from "all" to explicit selection containing everything except this? better start from all indexed
      const all = indexedVersions.map((v) => v.id)
      onSelectedDocumentIdsChange(all.filter((x) => x !== id))
      return
    }
    const next = selectedSet.has(id) ? selectedDocumentIds.filter((x) => x !== id) : [...selectedDocumentIds, id]
    onSelectedDocumentIdsChange(next)
  }

  const selectAll = () => onSelectedDocumentIdsChange(null)
  const selectNone = () => onSelectedDocumentIdsChange([])

  const runDiscover = async () => {
    setDiscoverBusy(true)
    try { setDiscoverResults(await discoverLibrary(discoverQ.trim())) } finally { setDiscoverBusy(false) }
  }

  const onAdd = async (bookId: string) => {
    await addLibraryBook(bookId)
    await runDiscover()
    onRefreshLibrary()
  }

  const onToggleVisibility = async (book: Book) => {
    await updateBookVisibility(book.id, book.visibility === 'public' ? 'private' : 'public')
    onRefreshLibrary()
  }

  const loadGrants = async (bookId: string) => {
    try {
      const g = await listBookGrants(bookId)
      setGrants((p) => ({ ...p, [bookId]: g }))
    } catch { /* ignore */ }
  }

  const onShare = async (bookId: string) => {
    if (!shareUserId.trim()) return
    setShareMsg('')
    try {
      await grantBookAccess(bookId, shareUserId.trim())
      setShareUserId('')
      setShareMsg('Access granted.')
      await loadGrants(bookId)
      onRefreshLibrary()
    } catch (e: any) {
      setShareMsg(e?.message || 'Failed to grant access')
    }
  }

  const onRevoke = async (bookId: string, userId: string) => {
    await revokeBookAccess(bookId, userId)
    await loadGrants(bookId)
    onRefreshLibrary()
  }

  return (
    <aside className="flex h-full w-[320px] shrink-0 flex-col border-r border-edge bg-[#fbfcfd]">
      <div className="p-4">
        <button onClick={onNew} className="flex w-full items-center justify-center gap-2 rounded-xl bg-brand px-4 py-2.5 text-sm font-medium text-white shadow-sm hover:bg-brand-dark">
          <MessageSquarePlus size={16} /> New chat
        </button>
        <div className="mt-3 grid grid-cols-3 gap-1 rounded-xl bg-slate-100 p-1 text-[11px] font-medium">
          {(['library','discover','chats'] as const).map((t) => (
            <button key={t} onClick={() => setTab(t)} className={`rounded-lg px-2 py-1.5 capitalize ${tab===t?'bg-white text-slate-900 shadow-sm':'text-slate-500 hover:text-slate-700'}`}>{t}</button>
          ))}
        </div>
      </div>

      {tab === 'library' && (
        <div className="min-h-0 flex-1 overflow-y-auto px-3 pb-3">
          <div className="mb-2 flex items-center justify-between px-2">
            <div>
              <p className="text-[11px] font-semibold uppercase tracking-[0.08em] text-slate-400">My library</p>
              <p className="mt-0.5 text-[11px] text-slate-500">{scopeLabel}</p>
            </div>
            <button onClick={onOpenUpload} className="inline-flex items-center gap-1 rounded-lg border border-edge bg-white px-2 py-1 text-[11px] font-medium text-slate-600 hover:bg-slate-50"><Plus size={12}/> Add book</button>
          </div>
          <div className="mb-2 flex gap-2 px-2">
            <button onClick={selectAll} className="text-[11px] text-brand hover:underline">Use all</button>
            <button onClick={selectNone} className="text-[11px] text-slate-500 hover:underline">Use none</button>
          </div>
          {library.length === 0 ? (
            <div className="mx-1 rounded-xl border border-dashed border-edge bg-white px-3 py-5 text-center text-xs text-slate-500">No books in your library yet.</div>
          ) : (
            <div className="space-y-2">
              {library.map((li) => {
                const book = li.book
                const selectedCount = book.versions.filter((v) => selectedDocumentIds === null ? v.status === 'indexed' : selectedSet.has(v.id)).length
                return (
                  <div key={li.id} className="rounded-xl border border-edge bg-white px-3 py-2.5">
                    <div className="flex items-start gap-2">
                      <div className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-slate-100 text-slate-500"><FileText size={14}/></div>
                      <div className="min-w-0 flex-1">
                        <div className="flex items-center gap-2">
                          <p className="truncate text-[13px] font-medium text-slate-800">{book.title}</p>
                          <span className={`rounded-full border px-1.5 py-0.5 text-[9px] ${book.visibility==='public' ? 'border-sky-200 bg-sky-50 text-sky-700':'border-slate-200 bg-slate-50 text-slate-600'}`}>{book.visibility}</span>
                        </div>
                        <p className="mt-0.5 text-[10px] text-slate-500">{book.is_owner ? 'Owned by you' : `Shared by ${book.owner_email || book.owner_id}`}{book.library_source && !book.is_owner ? ` · ${book.library_source}` : ''}</p>
                        <div className="mt-2 space-y-1">
                          {book.versions.map((v) => {
                            const st = statusLabel(v.status)
                            const checked = selectedDocumentIds === null ? v.status === 'indexed' : selectedSet.has(v.id)
                            return (
                              <label key={v.id} className="flex items-center gap-2 text-[11px] text-slate-700">
                                <input type="checkbox" checked={checked} disabled={v.status !== 'indexed'} onChange={() => toggleVersion(v.id)} />
                                <span className="min-w-0 flex-1 truncate">{v.version_label || `v${v.version_number}`} · {v.filename}</span>
                                <span className={`rounded border px-1.5 py-0.5 text-[9px] ${st.cls}`}>{st.text}</span>
                                {book.is_owner && <button onClick={(e)=>{e.preventDefault(); void onDeleteDocument(v.id)}} className="text-slate-400 hover:text-rose-600" title="Delete version"><Trash2 size={12}/></button>}
                              </label>
                            )
                          })}
                        </div>
                        <div className="mt-2 flex flex-wrap items-center gap-2">
                          <span className="text-[10px] text-slate-400">{selectedCount}/{book.versions.length} selected</span>
                          {book.is_owner && (
                            <>
                              <button onClick={() => void onToggleVisibility(book)} className="inline-flex items-center gap-1 text-[10px] text-slate-600 hover:text-brand"><Globe size={11}/>{book.visibility==='public'?'Make private':'Make public'}</button>
                              <button onClick={() => { const next = shareBookId===book.id ? null : book.id; setShareBookId(next); setShareMsg(''); if(next) void loadGrants(book.id) }} className="inline-flex items-center gap-1 text-[10px] text-slate-600 hover:text-brand"><Share2 size={11}/>Share</button>
                            </>
                          )}
                        </div>
                        {book.is_owner && shareBookId === book.id && (
                          <div className="mt-2 rounded-lg bg-slate-50 p-2">
                            <p className="mb-1 text-[10px] font-medium text-slate-600">Grant access (user ID or email)</p>
                            <div className="flex gap-1">
                              <input value={shareUserId} onChange={(e)=>setShareUserId(e.target.value)} placeholder="user_... or name@company.com" className="min-w-0 flex-1 rounded-md border border-edge px-2 py-1 text-[11px] outline-none focus:border-brand/40" />
                              <button onClick={() => void onShare(book.id)} className="rounded-md bg-brand px-2 py-1 text-[11px] text-white">Grant</button>
                            </div>
                            {shareMsg && <p className="mt-1 text-[10px] text-slate-500">{shareMsg}</p>}
                            <div className="mt-2 space-y-1">
                              {(grants[book.id] || []).map((g) => (
                                <div key={g.id} className="flex items-center justify-between gap-2 text-[10px] text-slate-600">
                                  <span className="truncate">{g.grantee_email || g.grantee_user_id}</span>
                                  <button onClick={() => void onRevoke(book.id, g.grantee_user_id)} className="text-rose-600 hover:underline">Revoke</button>
                                </div>
                              ))}
                              {(grants[book.id] || []).length === 0 && <p className="text-[10px] text-slate-400">No shared users.</p>}
                            </div>
                          </div>
                        )}
                      </div>
                    </div>
                  </div>
                )
              })}
            </div>
          )}
          <p className="mx-2 mt-3 text-[10px] leading-relaxed text-slate-400">Tip: select specific versions to constrain answers. If no selected library books are relevant, the assistant will use web search.</p>
        </div>
      )}

      {tab === 'discover' && (
        <div className="min-h-0 flex-1 overflow-y-auto px-3 pb-3">
          <p className="mb-2 px-2 text-[11px] font-semibold uppercase tracking-[0.08em] text-slate-400">Grand library (public)</p>
          <div className="mb-3 flex gap-1 px-1">
            <input value={discoverQ} onChange={(e)=>setDiscoverQ(e.target.value)} onKeyDown={(e)=>{ if(e.key==='Enter') void runDiscover() }} placeholder="Search public books..." className="min-w-0 flex-1 rounded-lg border border-edge bg-white px-3 py-2 text-xs outline-none focus:border-brand/40" />
            <button onClick={() => void runDiscover()} className="rounded-lg border border-edge bg-white px-2 text-slate-600 hover:bg-slate-50">{discoverBusy ? <Loader2 size={14} className="animate-spin"/> : <Search size={14}/>}</button>
          </div>
          <div className="space-y-2">
            {discoverResults.map((book) => (
              <div key={book.id} className="rounded-xl border border-edge bg-white px-3 py-2.5">
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0">
                    <p className="truncate text-[13px] font-medium text-slate-800">{book.title}</p>
                    <p className="mt-0.5 text-[10px] text-slate-500">Owner: {book.owner_email || book.owner_id}</p>
                    <p className="mt-0.5 text-[10px] text-slate-400">{book.versions.length} version(s) · {book.visibility}</p>
                  </div>
                  {book.in_library ? <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2 py-1 text-[10px] text-emerald-700"><Check size={10}/>In library</span> : <button onClick={() => void onAdd(book.id)} className="rounded-lg bg-brand px-2 py-1 text-[10px] text-white">Add</button>}
                </div>
              </div>
            ))}
            {discoverResults.length === 0 && <div className="mx-1 rounded-xl border border-dashed border-edge bg-white px-3 py-5 text-center text-xs text-slate-500">Search public books made visible by owners.</div>}
          </div>
          <p className="mx-2 mt-3 text-[10px] leading-relaxed text-slate-400">Private books are hidden and cannot be discovered or requested here.</p>
        </div>
      )}

      {tab === 'chats' && (
        <div className="min-h-0 flex-1 overflow-y-auto px-3 pb-3">
          <p className="mb-2 px-2 text-[11px] font-semibold uppercase tracking-[0.08em] text-slate-400">Recent chats</p>
          <div className="space-y-0.5">
            {threads.map((t) => (
              <button key={t.id} onClick={() => onSelect(t.id)} className={`group flex w-full items-center gap-2 rounded-xl px-3 py-2.5 text-left text-[13px] transition ${activeThread===t.id?'bg-brand-soft text-brand ring-1 ring-brand/10':'text-slate-700 hover:bg-slate-100'}`}>
                <span className="min-w-0 flex-1 truncate">{t.title}</span>
                <button onClick={(e)=>{e.stopPropagation(); onDeleteThread(t.id)}} className="rounded p-1 text-slate-400 opacity-0 hover:bg-white hover:text-rose-600 group-hover:opacity-100"><Trash2 size={13}/></button>
              </button>
            ))}
            {threads.length === 0 && <p className="px-3 py-6 text-center text-xs text-slate-400">No chats yet</p>}
          </div>
        </div>
      )}

      <div className="border-t border-edge px-4 py-3 text-[11px] text-slate-400">
        <div className="flex items-center justify-between"><span>Workspace</span><span className="inline-flex items-center gap-1"><Users size={11}/>{library.length} books</span></div>
      </div>
    </aside>
  )
}
