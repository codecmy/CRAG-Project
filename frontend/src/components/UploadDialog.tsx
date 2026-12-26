import { useState } from 'react'
import { X } from 'lucide-react'
import { uploadDocument } from '../lib/api'
import type { DocumentItem } from '../types'

interface Props {
  onClose: () => void
  onUploaded: (doc: DocumentItem) => void
}

export default function UploadDialog({ onClose, onUploaded }: Props) {
  const [file, setFile] = useState<File | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  const submit = async () => {
    if (!file) return
    setBusy(true)
    setError('')
    try {
      const doc = await uploadDocument(file)
      onUploaded(doc)
      onClose()
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Upload failed')
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4">
      <div className="w-full max-w-md rounded-xl border border-edge bg-panel p-5 shadow-xl">
        <div className="flex items-center justify-between">
          <h2 className="text-base font-semibold">Upload PDF to Qdrant</h2>
          <button onClick={onClose} className="text-slate-400 hover:text-white">
            <X size={18} />
          </button>
        </div>
        <p className="mt-2 text-xs text-slate-400">
          Documents are chunked (900 chars / 150 overlap), embedded locally with BGE, and
          isolated to your Clerk account.
        </p>
        <input
          type="file"
          accept="application/pdf,.pdf"
          onChange={(e) => setFile(e.target.files?.[0] || null)}
          className="mt-4 block w-full rounded-lg border border-edge bg-ink p-2 text-sm text-slate-200"
        />
        {error && <p className="mt-3 text-sm text-rose-400">{error}</p>}
        <div className="mt-5 flex justify-end gap-2">
          <button
            onClick={onClose}
            className="rounded-lg border border-edge px-3 py-1.5 text-sm text-slate-300 hover:bg-white/5"
          >
            Cancel
          </button>
          <button
            onClick={submit}
            disabled={!file || busy}
            className="rounded-lg bg-sky-500 px-4 py-1.5 text-sm font-medium text-white hover:bg-sky-400 disabled:opacity-50"
          >
            {busy ? 'Indexing…' : 'Upload & index'}
          </button>
        </div>
      </div>
    </div>
  )
}
