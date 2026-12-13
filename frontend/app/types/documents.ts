export type DocumentStatus = 'uploading' | 'queued' | 'processing' | 'review_required' | 'archive_candidate' | 'archived' | 'rejected' | 'failed'

export interface DocumentRow {
  id: string
  original_name: string
  media_type: string
  size_bytes: number
  sha256: string
  status: DocumentStatus
  final_category: string | null
  created_at: string
  updated_at: string
  archived_at: string | null
}

export interface Prediction {
  id: string
  model_version: string
  predicted_category: string
  confidence: number
  scores: { label: string; confidence: number }[]
  visual_category: string
  text_category: string | null
  ocr_status: string
  review_reasons: string[]
  routing: 'auto_archive_candidate' | 'review'
}

export interface DocumentDetail extends DocumentRow {
  results: Prediction[]
}

export interface UploadReceipt {
  document_id: string
  job_id: string
  status: 'queued'
}
