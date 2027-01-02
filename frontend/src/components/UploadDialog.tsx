import { useEffect, useRef, useState } from 'react'
import { CheckCircle2, FileUp, Loader2, X } from 'lucide-react'
import { getDocument, uploadDocument } from '../lib/api'
import type { Book, DocumentItem } from '../types'

interface Props {
  onClose: () => void
  onUploaded: (doc: DocumentItem) => void
  books?: Book[]
}

const POLL_INTERVAL_MS = 2500
const POLL_TIMEOUT_MS = 45 * 60 * 1000

export default function UploadDialog({ onClose, onUploaded, books = [] }: Props) {
  const [file, setFile] = useState<File | null>(null)
  const [bookId, setBookId] = useState<string>('')
  const [title, setTitle] = useState('')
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
    setStatus('Uploading your PDF...')
    try {
      let doc = await uploadDocument(file, { bookId: bookId || undefined, title: !bookId ? (title.trim() || undefined) : undefined })
      if (!alive.current) return
      setStatus('Reading and indexing your document...')
      const deadline = Date.now() + POLL_TIMEOUT_MS
      while (doc.status === 'processing') {
        if (Date.now() > deadline) throw new Error('Indexing is taking longer than expected. You can close this and check the library status shortly.')
        await new Promise((r) => setTimeout(r, POLL_INTERVAL_MS))
        if (!alive.current) return
        doc = await getDocument(doc.id)
      }
      if (doc.status === 'failed') throw new Error(doc.error || 'We couldn’t read that PDF. Please try another file.')
      if (!alive.current) return
      onUploaded(doc)
      setStatus('Your document is ready to use.')
      setDone(true)
      setBusy(false)
      setTimeout(() => { if (alive.current) onClose() }, 900)
    } catch (e) {
      if (!alive.current) return
      setError(e instanceof Error ? e.message : 'Upload failed')
      setBusy(false)
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/30 p-4 backdrop-blur-[2px]">
      <div className="w-full max-w-lg rounded-2xl border border-edge bg-white p-6 shadow-soft">
        <div className="flex items-start justify-between gap-4">
          <div>
            <h2 className="text-lg font-semibold tracking-tight text-slate-900">Add a book / version</h2>
            <p className="mt-1 text-sm text-slate-500">Upload a PDF as a new book, or add a new version to an existing owned book.</p>
          </div>
          <button onClick={onClose} className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-100 hover:text-slate-700" aria-label="Close">
            <X size={18} />
          </button>
        </div>

        <div className="mt-5 space-y-3">
          <label className="block">
            <span className="mb-1 block text-xs font-medium text-slate-600">Target</span>
            <select value={bookId} onChange={(e) => setBookId(e.target.value)} className="w-full rounded-xl border border-edge bg-white px-3 py-2.5 text-sm outline-none focus:border-brand/40">
              <option value="">New book</option>
              {books.map((b) => <option key={b.id} value={b.id}>New version of: {b.title}</option>)}
            </select>
          </label>

          {!bookId && (
            <label className="block">
              <span className="mb-1 block text-xs font-medium text-slate-600">Book title (optional)</span>
              <input value={title} onChange={(e) => setTitle(e.target.value)} placeholder="Defaults to file name" className="w-full rounded-xl border border-edge bg-white px-3 py-2.5 text-sm outline-none focus:border-brand/40" />
            </label>
          )}

          <label className="flex cursor-pointer flex-col items-center justify-center rounded-xl border border-dashed border-slate-300 bg-slate-50/70 px-6 py-8 text-center transition hover:border-brand/40 hover:bg-brand-soft/30">
            <div className="mb-3 flex h-11 w-11 items-center justify-center rounded-xl bg-white text-brand shadow-sm ring-1 ring-slate-200">
              <FileUp size={20} />
            </div>
            <span className="text-sm font-medium text-slate-800">{file ? file.name : 'Choose a PDF file'}</span>
            <span className="mt-1 text-xs text-slate-500">PDF only · used only for answers in this workspace</span>
            <input type="file" accept="application/pdf,.pdf" className="hidden" onChange={(e) => setFile(e.target.files?.[0] || null)} />
          </label>
        </div>

        {status && (
          <div className="mt-4 flex items-center gap-2 rounded-lg bg-slate-50 px-3 py-2 text-sm text-slate-600">
            {done ? <CheckCircle2 size={16} className="text-emerald-600" /> : busy ? <Loader2 size={16} className="animate-spin text-brand" /> : null}
            <span>{status}</span>
          </div>
        )}
        {error && <p className="mt-4 rounded-lg bg-rose-50 px-3 py-2 text-sm text-rose-700">{error}</p>}

        <div className="mt-6 flex justify-end gap-2">
          <button onClick={onClose} className="rounded-lg px-4 py-2 text-sm font-medium text-slate-600 hover:bg-slate-100">Cancel</button>
          <button onClick={() => void submit()} disabled={!file || busy} className="inline-flex items-center gap-2 rounded-lg bg-brand px-4 py-2 text-sm font-medium text-white hover:bg-brand-dark disabled:cursor-not-allowed disabled:opacity-50">
            {busy && <Loader2 size={15} className="animate-spin" />}
            {bookId ? 'Upload version' : 'Upload book'}
          </button>
        </div>
      </div>
    </div>
  )
}
