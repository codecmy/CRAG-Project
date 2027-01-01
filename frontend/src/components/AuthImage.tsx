import { useCallback, useEffect, useState } from 'react'
import { Download, ImageOff, Loader2, X } from 'lucide-react'
import { fetchImageBlob } from '../lib/api'
import type { ImageResult } from '../types'

// Shared session cache of object URLs keyed by API path. The chat bubble and the
// evidence panel can show the same image, so URLs stay alive once created and are
// never revoked while mounted. Only one HTTP download is made per image.
const urlCache = new Map<string, Promise<string>>()

function loadBlobUrl(path: string, force = false): Promise<string> {
  if (!force) {
    const cached = urlCache.get(path)
    if (cached) return cached
  }
  const promise = fetchImageBlob(path).then((blob) => URL.createObjectURL(blob))
  urlCache.set(path, promise)
  promise.catch(() => {
    if (urlCache.get(path) === promise) urlCache.delete(path)
  })
  return promise
}

export function useAuthenticatedImageUrl(path?: string) {
  const [retryState, setRetryState] = useState({ path: '', count: 0 })
  const [state, setState] = useState<{ url: string | null; loading: boolean; error: string | null }>({
    url: null,
    loading: Boolean(path),
    error: null,
  })
  const force = retryState.path === path && retryState.count > 0

  useEffect(() => {
    let cancelled = false
    if (!path) {
      setState({ url: null, loading: false, error: null })
      return
    }
    setState((s) => ({ url: s.url, loading: true, error: null }))
    loadBlobUrl(path, force)
      .then((url) => {
        if (!cancelled) setState({ url, loading: false, error: null })
      })
      .catch((e) => {
        if (!cancelled) {
          setState({
            url: null,
            loading: false,
            error: e instanceof Error ? e.message : 'Failed to load image',
          })
        }
      })
    return () => { cancelled = true }
  }, [path, force])

  const retry = useCallback(() => {
    setRetryState((s) => ({ path: path || '', count: s.path === path ? s.count + 1 : 1 }))
  }, [path])

  return { ...state, retry }
}

interface AuthImageProps {
  src: string
  alt: string
  className?: string
  wrapperClassName?: string
}

export function AuthImage({ src, alt, className, wrapperClassName }: AuthImageProps) {
  const { url, loading, error, retry } = useAuthenticatedImageUrl(src)

  if (url) {
    return (
      <img
        src={url}
        alt={alt}
        loading="lazy"
        className={className}
      />
    )
  }

  if (loading) {
    return (
      <div className={`flex items-center justify-center bg-slate-50 text-slate-400 ${wrapperClassName || className || ''}`}>
        <Loader2 size={20} className="animate-spin" />
      </div>
    )
  }

  return (
    <div
      className={`flex flex-col items-center justify-center gap-1.5 bg-slate-50 px-2 text-center text-[11px] text-slate-400 ${wrapperClassName || className || ''}`}
      title={error || 'Failed to load image'}
    >
      <ImageOff size={16} className="text-slate-400" />
      <span className="line-clamp-1">{error || 'Image unavailable'}</span>
      <button
        type="button"
        onClick={(e) => { e.preventDefault(); e.stopPropagation(); retry() }}
        className="rounded border border-edge bg-white px-1.5 py-0.5 text-[10px] font-medium text-slate-600 hover:border-teal-200 hover:text-brand"
      >
        Retry
      </button>
    </div>
  )
}

interface ImageLightboxProps {
  image: ImageResult | null
  onClose: () => void
}

export function ImageLightbox({ image, onClose }: ImageLightboxProps) {
  const { url, loading, error, retry } = useAuthenticatedImageUrl(image?.url)

  useEffect(() => {
    if (!image) return
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose() }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [image, onClose])

  if (!image) return null

  const caption = `${image.source || 'Document image'}${image.page ? ` · Page ${image.page}` : ''}`

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/80 p-4 backdrop-blur-sm"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label={caption}
    >
      <div
        className="flex max-h-full max-w-5xl flex-col overflow-hidden rounded-2xl bg-white shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between gap-4 border-b border-edge px-4 py-3">
          <div className="min-w-0">
            <p className="truncate text-sm font-medium text-slate-800">{caption}</p>
            <p className="text-xs text-subtle">
              Matched semantically · {Math.round(image.score * 100)}% similarity
            </p>
          </div>
          <div className="flex shrink-0 items-center gap-2">
            {url && (
              <a
                href={url}
                download={`${image.image_id}.png`}
                className="inline-flex items-center gap-1.5 rounded-lg border border-edge bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                <Download size={14} /> Save
              </a>
            )}
            <button
              type="button"
              onClick={onClose}
              className="rounded-lg p-1.5 text-slate-500 hover:bg-slate-100 hover:text-slate-800"
              aria-label="Close image preview"
            >
              <X size={18} />
            </button>
          </div>
        </div>

        <div className="flex min-h-[240px] items-center justify-center overflow-auto bg-slate-50 p-4">
          {url ? (
            <img src={url} alt={caption} className="max-h-[72vh] max-w-full rounded object-contain" />
          ) : loading ? (
            <div className="flex items-center gap-2 py-16 text-sm text-subtle">
              <Loader2 size={18} className="animate-spin" /> Loading image…
            </div>
          ) : (
            <div className="flex flex-col items-center gap-2 py-16 text-sm text-rose-600">
              <p>{error || 'Could not load this image.'}</p>
              <button type="button" onClick={retry} className="text-xs font-medium text-brand hover:underline">
                Try again
              </button>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
