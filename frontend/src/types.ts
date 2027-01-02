export interface DocScore {
  index: number
  score: number
  reason: string
  kept: boolean
  source: string
  page?: number | null
  preview?: string
  document_id?: string | null
  book_id?: string | null
  book_title?: string | null
  version_label?: string | null
  owner_id?: string | null
}

export interface BudgetTrace {
  groq_calls?: number
  doc_eval_calls?: number
  filter_calls?: number
  web_calls?: number
  tokens_estimate?: number
  latency_ms?: number
  notes?: string[]
}

export interface ImageResult {
  image_id: string
  document_id: string
  score: number
  page?: number | null
  source?: string
  content_type?: string
  width?: number
  height?: number
  url: string
  book_id?: string | null
  book_title?: string | null
  version_label?: string | null
  owner_id?: string | null
}

export interface Trace {
  verdict: string
  reason: string
  thresholds?: { upper: number; lower: number }
  status?: string
  doc_scores?: DocScore[]
  internal_docs_kept?: number
  web_query?: string
  web_sources?: { title: string; url: string }[]
  image_results?: ImageResult[]
  strips_total?: number
  kept_strips?: string[]
  budget?: BudgetTrace
  selected_document_ids?: string[]
}

export interface Thread {
  id: string
  title: string
  created_at: string
  updated_at: string
}

export interface StoredMessage {
  id: string
  role: string
  content: string
  run_id?: string | null
  created_at: string
}

export interface DocumentItem {
  id: string
  filename: string
  status: string
  chunk_count: number
  size_bytes: number
  error?: string | null
  created_at: string
  book_id?: string | null
  version_number?: number
  version_label?: string | null
  is_latest?: boolean
  book_title?: string | null
  visibility?: string | null
  owner_id?: string | null
}

export interface BookVersion {
  id: string
  filename: string
  status: string
  chunk_count: number
  size_bytes: number
  error?: string | null
  created_at: string
  version_number: number
  version_label?: string | null
  is_latest: boolean
}

export interface Book {
  id: string
  owner_id: string
  owner_email?: string | null
  title: string
  description?: string | null
  visibility: 'private' | 'public' | string
  is_owner: boolean
  in_library: boolean
  library_source?: string | null
  can_manage: boolean
  created_at: string
  updated_at: string
  versions: BookVersion[]
}

export interface LibraryItem {
  id: string
  source: string
  created_at: string
  book: Book
}

export interface AccessGrant {
  id: string
  book_id: string
  book_title?: string | null
  owner_id: string
  grantee_user_id: string
  grantee_email?: string | null
  created_at: string
}

export interface ChatMessage {
  role: 'user' | 'assistant'
  content: string
  trace?: Trace
  runId?: string
  latencyMs?: number
  error?: { error: string; message: string; retry_after?: number }
}

export interface StreamEvent {
  event: string
  data: unknown
}
