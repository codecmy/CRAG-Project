import { useEffect, useRef, useState } from 'react'
import { CheckCircle2, FileUp, Loader2, X } from 'lucide-react'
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
  const [done, setDone] = useState(false)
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
    setDone(false)
    setStatus('Uploading your PDF…')
    try {
      let doc = await uploadDocument(file)
      if (!alive.current) return
      setStatus('Reading and indexing your document…')
      const deadline = Date.now() + POLL_TIMEOUT_MS
      while (doc.status === 'processing') {
        if (Date.now() > deadline) {
          setError("This is taking longer than usual. You can close this window — we'll keep indexing in the background.")
          onUploaded(doc)
          return
        }
        await new Promise((resolve) => setTimeout(resolve, POLL_INTERVAL_MS))
        doc = await getDocument(doc.id)
        if (!alive.current) return
        setStatus('Reading and indexing your document…')
      }
      if (doc.status === 'failed') {
        setError(doc.error || 'We couldn’t index this PDF. Please try another file.')
        onUploaded(doc)
        return
      }
      onUploaded(doc)
      setDone(true)
      setStatus('Ready to use.')
      setTimeout(() => { if (alive.current) onClose() }, 900)
    } catch (e) {
      if (alive.current) setError(e instanceof Error ? e.message : 'Upload failed. Please try again.')
    } finally {
      if (alive.current) setBusy(false)
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/25 p-4 backdrop-blur-[2px]">
      <div className="w-full max-w-lg rounded-2xl border border-edge bg-white p-6 shadow-xl fade-up">
        <div className="flex items-start justify-between gap-4">
          <div className="flex items-start gap-3">
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-brandSoft text-brand">
              <FileUp size={20} />
            </div>
            <div>
              <h2 className="font-display text-lg font-semibold text-slate-900">Add a PDF</h2>
              <p className="mt-1 text-sm leading-relaxed text-subtle">
                Upload a document and I&apos;ll index it so your answers can be grounded in it.
              </p>
            </div>
          </div>
          <button onClick={onClose} className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-100 hover:text-slate-700" disabled={busy && !error}>
            <X size={18} />
          </button>
        </div>

        <label className={`mt-5 flex cursor-pointer flex-col items-center justify-center rounded-xl border border-dashed px-6 py-8 text-center transition ${file ? 'border-teal-300 bg-brandSoft/40' : 'border-slate-300 bg-slate-50 hover:border-teal-300 hover:bg-brandSoft/30'} ${busy ? 'pointer-events-none opacity-70' : ''}`}>
          <input
            type="file"
            accept="application/pdf,.pdf"
            onChange={(e) => { setFile(e.target.files?.[0] || null); setError(''); setStatus(''); setDone(false) }}
            className="hidden"
            disabled={busy}
          />
          <div className="mb-2 flex h-10 w-10 items-center justify-center rounded-full bg-white text-slate-500 shadow-sm ring-1 ring-edge">
            {done ? <CheckCircle2 size={20} className="text-emerald-600" /> : busy ? <Loader2 size={20} className="animate-spin text-brand" /> : <FileUp size={20} />}
          </div>
          <p className="text-sm font-medium text-slate-800">{file ? file.name : 'Choose a PDF file'}</p>
          <p className="mt-1 text-xs text-subtle">{file ? `${(file.size / (1024 * 1024)).toFixed(1)} MB` : 'PDF up to 32 MB'}</p>
        </label>

        {status && (
          <div className={`mt-4 flex items-center gap-2 rounded-lg px-3 py-2 text-sm ${done ? 'bg-emerald-50 text-emerald-700' : 'bg-slate-50 text-slate-700'}`}>
            {busy && <Loader2 size={14} className="animate-spin text-brand" />}
            {done && <CheckCircle2 size={14} className="text-emerald-600" />}
            <span>{status}</span>
          </div>
        )}
        {error && <p className="mt-4 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-sm text-rose-700">{error}</p>}

        <div className="mt-6 flex items-center justify-end gap-3">
          <button
            onClick={onClose}
            disabled={busy && !error}
            className="rounded-lg px-4 py-2 text-sm font-medium text-slate-600 hover:bg-slate-100 disabled:opacity-50"
          >
            {done ? 'Close' : 'Cancel'}
          </button>
          <button
            onClick={submit}
            disabled={!file || busy || done}
            className="rounded-lg bg-brand px-4 py-2 text-sm font-medium text-white hover:bg-teal-700 disabled:opacity-50"
          >
            {busy ? 'Indexing…' : done ? 'Added' : 'Upload PDF'}
          </button>
        </div>
      </div>
    </div>
  )
}
