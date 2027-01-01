import type { DocumentItem, StoredMessage, StreamEvent, Thread } from '../types'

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

export async function uploadDocument(file: File): Promise<DocumentItem> {
  const form = new FormData()
  form.append('file', file)
  const res = await apiFetch('/api/v1/documents', { method: 'POST', body: form })
  if (!res.ok) throw await parseError(res)
  return res.json()
}

export async function deleteDocument(id: string): Promise<void> {
  const res = await apiFetch(`/api/v1/documents/${encodeURIComponent(id)}`, { method: 'DELETE' })
  if (!res.ok) throw await parseError(res)
}

export async function fetchImageBlob(path: string): Promise<Blob> {
  // Only fetch same-origin API paths so the Bearer token is never sent elsewhere.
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
  onEvent: (event: StreamEvent) => void,
): Promise<void> {
  const res = await apiFetch('/api/v1/chat/stream', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question, thread_id: threadId }),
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
