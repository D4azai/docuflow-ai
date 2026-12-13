# DocuFlow Supabase schema

Dedicated development project: docuflow-ai (Frankfurt, free organization). The two versioned migrations were applied to the hosted project and retrieved from its migration history; do not run them again on that same project.

Seven public tables: document_categories, upload_batches, documents, processing_jobs, classification_results, document_reviews, document_events. RLS is enabled on all. Authenticated users can read their own records (and category reference data); no direct client writes. Jobs expose only non-lease columns to clients; explicitly select permitted columns rather than *. Trusted backend service role is the sole writer, with insert-only privileges on results, reviews and events. Service-role authorization must be enforced by the backend before accessing any document; never expose its key in the frontend.

Private bucket docuflow-originals, 20 MiB max, JPEG/PNG/TIFF/PDF allowed. Canonical key owner_uuid/document_uuid/original (generated in documents.storage_path). Client read policy requires matching owned metadata. Uploads/deletions via trusted Storage API only, not direct storage.objects SQL. PDF processing is not yet implemented. Store explanations separately only after privacy and access controls are established.

Document lifecycle: uploading -> queued -> processing -> archive_candidate or review_required -> archived/rejected after explicit human approval; failed is possible. Database checks enforce basic state consistency, but authorized atomic state transitions, worker lease acquisition, retries, review and archive transaction, and retention/deletion workflows remain future work. No direct archive action is implemented. Keep the free project within storage/database limits; no user files or model artifacts in Git.

Verification on the hosted empty project: 7/7 RLS enabled; no anon SELECT or authenticated INSERT/UPDATE privileges; 10 categories; private bucket and owner SELECT policy verified; synthetic two-user document read isolation and client UPDATE denial passed in rollback transaction. Zero documents/users remained afterward. Security advisor: no findings. FK advisor findings resolved by second migration; unused indexes expected before traffic. Auth token validation and actual Storage API end-to-end checks are not yet performed.

`tests/rls_smoke.sql` is a rollback-only test for an isolated empty development database. Do not run on production or a populated database. For other environments, use Supabase migration tooling with an explicitly selected project; never link to Lesson Studio. No credentials stored here.

## Ingestion transaction

The third hosted migration adds docuflow_enqueue_uploaded, a service-role-only security-invoker RPC. It locks an owned document, inserts one job, sets queued status, and inserts upload/queue events atomically. Repeated finalization returns the existing job. The backend must call only after successful Storage API upload. SQL verification exercised service-role permissions, idempotency, event count and wrong-owner rejection in a rollback transaction. Upload reconciliation and worker claim/finish RPCs remain pending.

## Worker transitions

The fourth migration adds service-role-only security-invoker claim, finish and fail RPCs. Claims use FOR UPDATE SKIP LOCKED, a five-minute lease and a new random fencing token per attempt. Finish inserts one prediction and changes the job/document state atomically; fail retries with exponential backoff or marks failed. Expired exhausted jobs are recovered on subsequent polls. Synthetic rollback tests verified claim, no double claim, delayed retry, stale rejection, expired reclaim and duplicate finish prevention. Security advisor returned no findings. Actual concurrent worker load tests and hosted Storage inference are pending. Human review is still required before archiving.


## Human review

The fifth migration adds service-role-only docuflow_review_document. It locks the owned document,
requires its latest result, validates approval/correction/rejection, inserts a single immutable
review and updates final status/category and events atomically. Identical repeats return the
same review; conflicting decisions fail. Original objects and model predictions stay unchanged.
The hosted rollback test exercised all three decisions, wrong-owner and stale-result rejection,
invalid corrections, idempotency, conflicting decisions and event counts. Security advisor
returned no findings. No automatic archive or deletion. Actual API end-to-end tests are pending.
