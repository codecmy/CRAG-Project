import { useCallback, useEffect, useState } from 'react'
import { Show, SignIn, UserButton, useAuth } from '@clerk/react'
import { AlertTriangle, BookOpen, FileText, Menu, PanelRight, X } from 'lucide-react'
import ChatWindow from './components/ChatWindow'
import ThreadSidebar from './components/ThreadSidebar'
import TracePanel from './components/TracePanel'
import UploadDialog from './components/UploadDialog'
import { deleteDocument, deleteThread, listDocuments, listLibrary, listThreads, setTokenProvider } from './lib/api'
import type { DocumentItem, LibraryItem, Thread, Trace } from './types'

function Workspace() {
  const { getToken } = useAuth()
  const [threads, setThreads] = useState<Thread[]>([])
  const [documents, setDocuments] = useState<DocumentItem[]>([])
  const [library, setLibrary] = useState<LibraryItem[]>([])
  const [selectedDocumentIds, setSelectedDocumentIds] = useState<string[] | null>(null)
  const [activeThread, setActiveThread] = useState<string | null>(null)
  const [trace, setTrace] = useState<Trace | null>(null)
  const [showUpload, setShowUpload] = useState(false)
  const [busy, setBusy] = useState(false)
  const [rateNotice, setRateNotice] = useState<string | null>(null)
  const [mobileNav, setMobileNav] = useState(false)
  const [showTrace, setShowTrace] = useState(true)

  useEffect(() => {
    setTokenProvider(async () => {
      try {
        return await getToken()
      } catch {
        return null
      }
    })
  }, [getToken])

  const refreshThreads = useCallback(async () => {
    try {
      setThreads(await listThreads())
    } catch (e) {
      console.error('Failed to load threads', e)
    }
  }, [])

  const refreshDocuments = useCallback(async () => {
    try {
      setDocuments(await listDocuments())
    } catch (e) {
      console.error('Failed to load documents', e)
    }
  }, [])

  const refreshLibrary = useCallback(async () => {
    try {
      const items = await listLibrary()
      setLibrary(items)
      // prune selection to still-accessible indexed docs
      const allowed = new Set(items.flatMap((li) => li.book.versions.filter((v) => v.status === 'indexed').map((v) => v.id)))
      setSelectedDocumentIds((prev) => prev === null ? null : prev.filter((id) => allowed.has(id)))
    } catch (e) {
      console.error('Failed to load library', e)
    }
  }, [])

  useEffect(() => {
    void refreshThreads()
    void refreshDocuments()
    void refreshLibrary()
  }, [refreshThreads, refreshDocuments, refreshLibrary])

  useEffect(() => {
    const processing = documents.some((d) => d.status === 'processing') || library.some((li) => li.book.versions.some((v) => v.status === 'processing'))
    if (!processing) return
    const timer = setInterval(() => { void refreshDocuments(); void refreshLibrary() }, 3000)
    return () => clearInterval(timer)
  }, [documents, library, refreshDocuments, refreshLibrary])

  useEffect(() => {
    if (!rateNotice) return
    const t = setTimeout(() => setRateNotice(null), 10000)
    return () => clearTimeout(t)
  }, [rateNotice])

  const onThreadCreated = (id: string) => {
    setActiveThread(id)
    void refreshThreads()
  }

  const onDeleteThread = async (id: string) => {
    await deleteThread(id)
    if (activeThread === id) {
      setActiveThread(null)
      setTrace(null)
    }
    await refreshThreads()
  }

  const onDeleteDocument = async (id: string) => {
    await deleteDocument(id)
    await refreshDocuments()
    await refreshLibrary()
  }

  const onTrace = useCallback((t: Trace | null) => setTrace(t), [])
  const indexedCount = documents.filter((d) => d.status === 'indexed').length
  const indexedLibraryCount = library.flatMap((li) => li.book.versions).filter((v) => v.status === 'indexed').length

  return (
    <div className="flex h-screen flex-col overflow-hidden text-text">
      <header className="z-20 flex h-16 shrink-0 items-center justify-between border-b border-edge/80 bg-white/85 px-4 backdrop-blur-md sm:px-6">
        <div className="flex items-center gap-3">
          <button
            onClick={() => setMobileNav(true)}
            className="rounded-lg p-2 text-subtle hover:bg-slate-100 lg:hidden"
            aria-label="Open menu"
          >
            <Menu size={18} />
          </button>
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-brand text-white shadow-sm">
            <BookOpen size={18} />
          </div>
          <div>
            <div className="font-display text-[17px] font-semibold leading-tight text-slate-900">Corrective RAG</div>
            <div className="hidden text-[11px] text-subtle sm:block">Answers grounded in your documents, checked before they reach you</div>
          </div>
        </div>
        <div className="flex items-center gap-2 sm:gap-3">
          <div className="hidden items-center gap-1.5 rounded-full border border-edge bg-slate-50 px-3 py-1.5 text-xs text-subtle md:flex">
            <FileText size={13} className="text-brand" />
            <span><span className="font-medium text-slate-700">{indexedCount}</span> ready</span>
          </div>
          <button
            onClick={() => setShowTrace((v) => !v)}
            className={`hidden items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-medium transition lg:flex ${
              showTrace ? 'border-teal-200 bg-brandSoft text-brand' : 'border-edge bg-white text-subtle hover:bg-slate-50'
            }`}
          >
            <PanelRight size={14} /> Evidence
          </button>
          <UserButton />
        </div>
      </header>

      {rateNotice && (
        <div className="flex items-center gap-2 border-b border-amber-200 bg-amber-50 px-5 py-2.5 text-sm text-amber-800">
          <AlertTriangle size={15} className="shrink-0" />
          <span className="flex-1">{rateNotice}</span>
          <button onClick={() => setRateNotice(null)} className="rounded p-1 hover:bg-amber-100"><X size={14} /></button>
        </div>
      )}

      <div className="flex min-h-0 flex-1">
        <div className="hidden lg:flex">
          <ThreadSidebar
            threads={threads}
            activeThread={activeThread}
            documents={documents}
            library={library}
            selectedDocumentIds={selectedDocumentIds}
            onSelectedDocumentIdsChange={setSelectedDocumentIds}
            onSelect={(id) => { setActiveThread(id); setMobileNav(false) }}
            onNew={() => { setActiveThread(null); setTrace(null); setMobileNav(false) }}
            onDeleteThread={(id) => void onDeleteThread(id)}
            onOpenUpload={() => setShowUpload(true)}
            onDeleteDocument={(id) => void onDeleteDocument(id)}
            onRefreshLibrary={() => { void refreshLibrary(); void refreshDocuments() }}
          />
        </div>

        {mobileNav && (
          <div className="fixed inset-0 z-40 flex lg:hidden">
            <div className="absolute inset-0 bg-slate-900/20 backdrop-blur-[2px]" onClick={() => setMobileNav(false)} />
            <div className="relative h-full shadow-xl">
              <ThreadSidebar
                threads={threads}
                activeThread={activeThread}
                documents={documents}
                library={library}
                selectedDocumentIds={selectedDocumentIds}
                onSelectedDocumentIdsChange={setSelectedDocumentIds}
                onSelect={(id) => { setActiveThread(id); setMobileNav(false) }}
                onNew={() => { setActiveThread(null); setTrace(null); setMobileNav(false) }}
                onDeleteThread={(id) => void onDeleteThread(id)}
                onOpenUpload={() => { setShowUpload(true); setMobileNav(false) }}
                onDeleteDocument={(id) => void onDeleteDocument(id)}
                onRefreshLibrary={() => { void refreshLibrary(); void refreshDocuments() }}
              />
            </div>
          </div>
        )}

        <ChatWindow
          threadId={activeThread}
          hasDocuments={indexedLibraryCount > 0}
          selectedDocumentIds={selectedDocumentIds}
          onThreadCreated={onThreadCreated}
          onTrace={onTrace}
          onRateLimit={(retryAfter) =>
            setRateNotice(`You're going a bit fast. Please try again ${retryAfter ? `in about ${retryAfter}s` : 'in a moment'}.`)
          }
          onBusyChange={setBusy}
          onOpenUpload={() => setShowUpload(true)}
        />

        {showTrace && <TracePanel trace={trace} />}
      </div>

      {showUpload && (
        <UploadDialog
          onClose={() => setShowUpload(false)}
          onUploaded={() => { void refreshDocuments(); void refreshLibrary() }}
          books={library.filter((li) => li.book.is_owner).map((li) => li.book)}
        />
      )}
      {busy && <span className="sr-only">Generating answer</span>}
    </div>
  )
}

export default function App() {
  return (
    <>
      <Show when="signed-out">
        <div className="flex min-h-screen items-center justify-center p-6">
          <div className="w-full max-w-md fade-up">
            <div className="mb-8 text-center">
              <div className="mx-auto mb-4 flex h-14 w-14 items-center justify-center rounded-2xl bg-brand text-white shadow-soft">
                <BookOpen size={28} />
              </div>
              <h1 className="font-display text-3xl font-semibold text-slate-900">Corrective RAG</h1>
              <p className="mt-2 text-sm leading-relaxed text-subtle">
                Upload your PDFs, ask questions, and get answers that are checked against your sources before you see them.
              </p>
            </div>
            <div className="rounded-2xl border border-edge bg-white p-6 shadow-soft">
              <SignIn routing="hash" />
            </div>
          </div>
        </div>
      </Show>
      <Show when="signed-in">
        <Workspace />
      </Show>
    </>
  )
}
