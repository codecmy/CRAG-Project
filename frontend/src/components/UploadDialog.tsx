import { useEffect, useRef, useState } from 'react'
import { X } from 'lucide-react'
import { getDocument, uploadDocument } from '../lib/api'
import type { DocumentItem } from '../types'

interface Props {
  onClose: () => void
  onUploaded: (doc: DocumentItem) => void
}

const POLL_INTERVAL_MS = 2500
const POLL_TIMEOUT_MS = 45 * 60 * 1000

export default function UploadDialog({ onClose, onUploaded }: Props) {
  const [file, setFile] = useState<File | null>(null)
  const [busy, setBusy] = useState(false)
  const [status, setStatus] = useState('')
  const [error, setError] = useState('')
  const alive = useRef(true)

  useEffect(() => {
    alive.current = true
    return () => {
      alive.current = false
    }
  }, [])

  const submit = async () => {
    if (!file) return
    setBusy(true)
    setError('')
    setStatus('Uploading PDF…')
    try {
      let doc = await uploadDocument(file)
      if (!alive.current) return
      setStatus('Queued for indexing…')
      const deadline = Date.now() + POLL_TIMEOUT_MS
      while (doc.status === 'processing') {
        if (Date.now() > deadline) {
          setError('Indexing is taking longer than expected; check the document status in the sidebar.')
          onUploaded(doc)
          return
        }
        await new Promise((resolve) => setTimeout(resolve, POLL_INTERVAL_MS))
        doc = await getDocument(doc.id)
        if (!alive.current) return
        setStatus(doc.status === 'indexed' ? 'Indexed and ready.' : 'Embedding chunks locally…')
      }
      if (doc.status === 'failed') {
        setError(doc.error || 'Indexing failed.')
      }
      onUploaded(doc)
      if (doc.status === 'indexed') onClose()
    } catch (e) {
      if (alive.current) setError(e instanceof Error ? e.message : 'Upload failed')
    } finally {
      if (alive.current) setBusy(false)
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4">
      <div className="w-full max-w-md rounded-xl border border-edge bg-panel p-5 shadow-xl">
        <div className="flex items-center justify-between">
          <h2 className="text-base font-semibold">Upload PDF to Qdrant</h2>
          <button onClick={onClose} className="text-slate-400 hover:text-white" disabled={busy}>
            <X size={18} />
          </button>
        </div>
        <p className="mt-2 text-xs text-slate-400">
          Documents are chunked (900 chars / 150 overlap), embedded locally with BGE in a background
          worker, and isolated to your Clerk account.
        </p>
        <input
          type="file"
          accept="application/pdf,.pdf"
          onChange={(e) => setFile(e.target.files?.[0] || null)}
          className="mt-4 block w-full rounded-lg border border-edge bg-ink p-2 text-sm text-slate-200"
          disabled={busy}
        />
        {status && <p className="mt-3 text-xs text-sky-300">{status}</p>}
        {error && <p className="mt-3 text-sm text-rose-400">{error}</p>}
        <div className="mt-5 flex justify-end gap-2">
          <button
            onClick={onClose}
            disabled={busy}
            className="rounded-lg border border-edge px-3 py-1.5 text-sm text-slate-300 hover:bg-white/5 disabled:opacity-50"
          >
            Cancel
          </button>
          <button
            onClick={submit}
            disabled={!file || busy}
            className="rounded-lg bg-sky-500 px-4 py-1.5 text-sm font-medium text-white hover:bg-sky-400 disabled:opacity-50"
          >
            {busy ? 'Processing…' : 'Upload & index'}
          </button>
        </div>
      </div>
    </div>
  )
}
