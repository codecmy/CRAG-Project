import type { AccessGrant, Book, DocumentItem, LibraryItem, StoredMessage, StreamEvent, Thread } from '../types'

type TokenProvider = () => Promise<string | null>
let tokenProvider: TokenProvider = async () => null

export function setTokenProvider(provider: TokenProvider) {
  tokenProvider = provider
}

export class ApiError extends Error {
  status: number
  retryAfter?: number
  constructor(message: string, status: number, retryAfter?: number) {
    super(message)
    this.status = status
    this.retryAfter = retryAfter
  }
}

async function apiFetch(path: string, init: RequestInit = {}): Promise<Response> {
  const token = await tokenProvider()
  const headers = new Headers(init.headers)
  if (token) headers.set('Authorization', `Bearer ${token}`)
  return fetch(path, { ...init, headers })
}

async function parseError(res: Response): Promise<ApiError> {
  let detail = `Request failed (${res.status})`
  const text = await res.text().catch(() => '')
  if (text) {
    try {
      const body = JSON.parse(text)
      detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail || body)
    } catch {
      detail = text
    }
  }
  const rawRetryAfter = res.headers.get('Retry-After')
  const retryAfter = rawRetryAfter === null ? undefined : Number(rawRetryAfter)
  return new ApiError(detail, res.status, retryAfter !== undefined && Number.isFinite(retryAfter) ? retryAfter : undefined)
}

export async function listThreads(): Promise<Thread[]> {
  const res = await apiFetch('/api/v1/threads')
  if (!res.ok) throw await parseError(res)
  return res.json()
}

export async function getMessages(threadId: string): Promise<StoredMessage[]> {
  const res = await apiFetch(`/api/v1/threads/${encodeURIComponent(threadId)}/messages`)
  if (!res.ok) throw await parseError(res)
  return res.json()
}

export async function deleteThread(threadId: string): Promise<void> {
  const res = await apiFetch(`/api/v1/threads/${encodeURIComponent(threadId)}`, { method: 'DELETE' })
  if (!res.ok) throw await parseError(res)
}

export async function getRun(runId: string) {
  const res = await apiFetch(`/api/v1/runs/${encodeURIComponent(runId)}`)
  if (!res.ok) throw await parseError(res)
  return res.json()
}

export async function listDocuments(): Promise<DocumentItem[]> {
  const res = await apiFetch('/api/v1/documents')
  if (!res.ok) throw await parseError(res)
  return res.json()
}

export async function getDocument(id: string): Promise<DocumentItem> {
  const res = await apiFetch(`/api/v1/documents/${encodeURIComponent(id)}`)
  if (!res.ok) throw await parseError(res)
  return res.json()
}

export async function uploadDocument(file: File, opts?: { bookId?: string; title?: string }): Promise<DocumentItem> {
  const form = new FormData()
  form.append('file', file)
  if (opts?.bookId) form.append('book_id', opts.bookId)
  if (opts?.title) form.append('title', opts.title)
  const res = await apiFetch('/api/v1/documents', { method: 'POST', body: form })
  if (!res.ok) throw await parseError(res)
  return res.json()
}

export async function deleteDocument(id: string): Promise<void> {
  const res = await apiFetch(`/api/v1/documents/${encodeURIComponent(id)}`, { method: 'DELETE' })
  if (!res.ok) throw await parseError(res)
}

export async function listLibrary(): Promise<LibraryItem[]> {
  const res = await apiFetch('/api/v1/library')
  if (!res.ok) throw await parseError(res)
  return res.json()
}

export async function discoverLibrary(q: string): Promise<Book[]> {
  const qs = new URLSearchParams({ q })
  const res = await apiFetch(`/api/v1/library/discover?${qs.toString()}`)
  if (!res.ok) throw await parseError(res)
  return res.json()
}

export async function addLibraryBook(bookId: string): Promise<LibraryItem> {
  const res = await apiFetch('/api/v1/library/add', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ book_id: bookId }),
  })
  if (!res.ok) throw await parseError(res)
  return res.json()
}

export async function updateBookVisibility(bookId: string, visibility: 'private' | 'public'): Promise<Book> {
  const res = await apiFetch(`/api/v1/books/${encodeURIComponent(bookId)}/visibility`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ visibility }),
  })
  if (!res.ok) throw await parseError(res)
  return res.json()
}

export async function listBookGrants(bookId: string): Promise<AccessGrant[]> {
  const res = await apiFetch(`/api/v1/books/${encodeURIComponent(bookId)}/grants`)
  if (!res.ok) throw await parseError(res)
  return res.json()
}

export async function grantBookAccess(bookId: string, granteeUserId: string): Promise<AccessGrant> {
  const res = await apiFetch(`/api/v1/books/${encodeURIComponent(bookId)}/grants`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ grantee_user_id: granteeUserId }),
  })
  if (!res.ok) throw await parseError(res)
  return res.json()
}

export async function revokeBookAccess(bookId: string, granteeUserId: string): Promise<void> {
  const res = await apiFetch(`/api/v1/books/${encodeURIComponent(bookId)}/grants/${encodeURIComponent(granteeUserId)}`, { method: 'DELETE' })
  if (!res.ok) throw await parseError(res)
}

export async function fetchImageBlob(path: string): Promise<Blob> {
  if (!path.startsWith('/') || path.startsWith('//')) {
    throw new ApiError('Invalid image URL', 400)
  }
  const res = await apiFetch(path)
  if (!res.ok) throw await parseError(res)
  return res.blob()
}

export async function streamChat(
  question: string,
  threadId: string | null,
  selectedDocumentIds: string[] | null,
  onEvent: (event: StreamEvent) => void,
): Promise<void> {
  const res = await apiFetch('/api/v1/chat/stream', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      question,
      thread_id: threadId,
      selected_document_ids: selectedDocumentIds ?? undefined,
    }),
  })
  if (!res.ok) throw await parseError(res)
  if (!res.body) throw new ApiError('Streaming not supported by browser', 500)

  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  const handleBlock = (block: string) => {
    let event = 'message'
    const dataLines: string[] = []
    for (const line of block.split('\n')) {
      if (line.startsWith('event:')) event = line.slice(6).trim()
      else if (line.startsWith('data:')) dataLines.push(line.slice(5).trim())
    }
    if (dataLines.length === 0) return
    try {
      onEvent({ event, data: JSON.parse(dataLines.join('\n')) })
    } catch {
      onEvent({ event, data: { text: dataLines.join('\n') } })
    }
  }

  for (;;) {
    const { value, done } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    let idx: number
    while ((idx = buffer.indexOf('\n\n')) !== -1) {
      handleBlock(buffer.slice(0, idx))
      buffer = buffer.slice(idx + 2)
    }
  }
  if (buffer.trim()) handleBlock(buffer)
}
