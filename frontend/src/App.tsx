import { useCallback, useEffect, useState } from 'react'
import { Show, SignIn, UserButton, useAuth } from "@clerk/react";
import { AlertTriangle } from 'lucide-react'
import ChatWindow from './components/ChatWindow'
import ThreadSidebar from './components/ThreadSidebar'
import TracePanel from './components/TracePanel'
import UploadDialog from './components/UploadDialog'
import { deleteDocument, deleteThread, listDocuments, listThreads, setTokenProvider } from './lib/api'
import type { DocumentItem, Thread, Trace } from './types'

function Workspace() {
  const { getToken } = useAuth()
  const [threads, setThreads] = useState<Thread[]>([])
  const [documents, setDocuments] = useState<DocumentItem[]>([])
  const [activeThread, setActiveThread] = useState<string | null>(null)
  const [trace, setTrace] = useState<Trace | null>(null)
  const [langsmithUrl, setLangsmithUrl] = useState<string | null>(null)
  const [showUpload, setShowUpload] = useState(false)
  const [busy, setBusy] = useState(false)
  const [rateNotice, setRateNotice] = useState<string | null>(null)

  useEffect(() => {
    // Core 3: getToken() throws ClerkOfflineError while offline rather than returning null.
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

  useEffect(() => {
    void refreshThreads()
    void refreshDocuments()
  }, [refreshThreads, refreshDocuments])

  useEffect(() => {
    if (!documents.some((d) => d.status === 'processing')) return
    const timer = setInterval(() => void refreshDocuments(), 3000)
    return () => clearInterval(timer)
  }, [documents, refreshDocuments])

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
    if (activeThread === id) setActiveThread(null)
    await refreshThreads()
  }

  const onDeleteDocument = async (id: string) => {
    await deleteDocument(id)
    await refreshDocuments()
  }

  const onTrace = useCallback((t: Trace | null) => setTrace(t), [])

  return (
    <div className="flex h-screen flex-col">
      <header className="flex h-14 shrink-0 items-center justify-between border-b border-edge bg-panel px-5">
        <div className="flex items-center gap-3">
          <span className="text-base font-semibold tracking-tight">Corrective RAG</span>
          <span className="rounded border border-sky-500/30 bg-sky-500/10 px-2 py-0.5 text-[10px] font-medium text-sky-300">
            LangGraph · Qdrant · Groq
          </span>
        </div>
        <UserButton />
      </header>

      {rateNotice && (
        <div className="flex items-center gap-2 border-b border-amber-500/30 bg-amber-500/10 px-5 py-2 text-xs text-amber-200">
          <AlertTriangle size={14} /> {rateNotice}
        </div>
      )}

      <div className="flex min-h-0 flex-1">
        <ThreadSidebar
          threads={threads}
          activeThread={activeThread}
          documents={documents}
          onSelect={(id) => {
            setActiveThread(id)
            setLangsmithUrl(null)
          }}
          onNew={() => {
            setActiveThread(null)
            setTrace(null)
            setLangsmithUrl(null)
          }}
          onDeleteThread={(id) => void onDeleteThread(id)}
          onOpenUpload={() => setShowUpload(true)}
          onDeleteDocument={(id) => void onDeleteDocument(id)}
        />
        <ChatWindow
          threadId={activeThread}
          onThreadCreated={onThreadCreated}
          onTrace={onTrace}
          onLangSmithUrl={setLangsmithUrl}
          onRateLimit={(retryAfter) =>
            setRateNotice(
              `Strict rate limit reached. Retry ${retryAfter ? `in ${retryAfter}s` : 'shortly'}.`,
            )
          }
          onBusyChange={setBusy}
        />
        <TracePanel trace={trace} langsmithUrl={langsmithUrl} />
      </div>

      {showUpload && (
        <UploadDialog
          onClose={() => setShowUpload(false)}
          onUploaded={() => void refreshDocuments()}
        />
      )}
      {busy && <span className="sr-only">Generating answer</span>}
    </div>
  );
}

export default function App() {
  return (
    <>
      <Show when="signed-out">
        <div className="flex min-h-screen items-center justify-center bg-ink p-6">
          <div className="rounded-2xl border border-edge bg-panel p-8 shadow-xl">
            <h1 className="mb-1 text-xl font-semibold">Sign in to Corrective RAG</h1>
            <p className="mb-6 text-sm text-slate-400">
              Authenticated with Clerk · private document index and chat history
            </p>
            <SignIn routing="hash" />
          </div>
        </div>
      </Show>
      <Show when="signed-in">
        <Workspace />
      </Show>
    </>
  );
}
