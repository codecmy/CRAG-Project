export interface DocScore {
  index: number
  score: number
  reason: string
  kept: boolean
  source: string
  page?: number | null
  preview?: string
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
