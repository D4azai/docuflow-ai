-- DocuFlow v1: owner-scoped metadata, trusted backend writes, private originals.
create table public.document_categories (
  code text primary key,
  name text not null unique,
  description text not null
);
insert into public.document_categories(code,name,description) values
('ADVE','Advertisement','Promotional material'),
('Email','Email','Electronic correspondence'),
('Form','Form','Structured forms'),
('Letter','Letter','Written correspondence'),
('Memo','Memo','Internal memoranda'),
('News','News','News articles'),
('Note','Note','Informal notes'),
('Report','Report','Reports'),
('Resume','Resume','Curricula vitae and resumes'),
('Scientific','Scientific','Scientific documents');

create table public.upload_batches (
  id uuid primary key default gen_random_uuid(),
  owner_id uuid not null references auth.users(id),
  created_at timestamptz not null default now(),
  unique(id, owner_id)
);
create index upload_batches_owner_idx on public.upload_batches(owner_id,created_at desc);

create table public.documents (
  id uuid primary key default gen_random_uuid(),
  owner_id uuid not null references auth.users(id),
  batch_id uuid,
  original_name text not null check (char_length(original_name) between 1 and 255),
  media_type text not null check (media_type in ('image/jpeg','image/png','image/tiff','application/pdf')),
  size_bytes bigint not null check (size_bytes between 1 and 20971520),
  sha256 text not null check (sha256 ~ '^[0-9a-f]{64}$'),
  storage_path text generated always as (owner_id::text || '/' || id::text || '/original') stored unique,
  status text not null default 'uploading' check (status in ('uploading','queued','processing','review_required','archive_candidate','archived','rejected','failed')),
  final_category text references public.document_categories(code),
  archived_at timestamptz,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now(),
  foreign key(batch_id,owner_id) references public.upload_batches(id,owner_id),
  check ((status = 'archived') = (archived_at is not null and final_category is not null)),
  check (status = 'archived' or (archived_at is null and final_category is null))
);
create index documents_owner_created_idx on public.documents(owner_id,created_at desc);
create index documents_batch_idx on public.documents(batch_id,owner_id);
create index documents_owner_status_idx on public.documents(owner_id,status);
create index documents_final_category_idx on public.documents(final_category);

create table public.processing_jobs (
  id uuid primary key default gen_random_uuid(),
  document_id uuid not null references public.documents(id),
  status text not null default 'queued' check (status in ('queued','running','succeeded','failed')),
  attempts integer not null default 0 check (attempts >= 0),
  max_attempts integer not null default 3 check (max_attempts between 1 and 10),
  available_at timestamptz not null default now(),
  lease_expires_at timestamptz,
  lease_token uuid,
  error_code text check (char_length(error_code) <= 80),
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now(),
  unique(id,document_id),
  check (attempts <= max_attempts),
  check ((status = 'running' and lease_expires_at is not null and lease_token is not null)
    or (status <> 'running' and lease_expires_at is null and lease_token is null))
);
create index processing_jobs_document_idx on public.processing_jobs(document_id);
create index processing_jobs_queue_idx on public.processing_jobs(available_at,created_at) where status='queued';
create index processing_jobs_lease_idx on public.processing_jobs(lease_expires_at) where status='running';
create unique index processing_jobs_active_idx on public.processing_jobs(document_id) where status in ('queued','running');

create table public.classification_results (
  id uuid primary key default gen_random_uuid(),
  document_id uuid not null references public.documents(id),
  job_id uuid not null unique,
  model_version text not null,
  predicted_category text not null references public.document_categories(code),
  confidence double precision not null check (confidence between 0 and 1),
  scores jsonb not null check (jsonb_typeof(scores)='array' and jsonb_array_length(scores)=10),
  visual_category text not null references public.document_categories(code),
  text_category text references public.document_categories(code),
  ocr_status text not null check (ocr_status in ('usable','short_or_empty','failed')),
  ocr_word_count integer not null check (ocr_word_count >= 0),
  routing text not null check (routing in ('auto_archive_candidate','review')),
  review_reasons text[] not null default '{}',
  elapsed_ms double precision not null check (elapsed_ms >= 0 and elapsed_ms < 'Infinity'::double precision),
  created_at timestamptz not null default now(),
  unique(id,document_id),
  foreign key(job_id,document_id) references public.processing_jobs(id,document_id),
  check ((ocr_status='usable') = (text_category is not null)),
  check (routing <> 'auto_archive_candidate' or (ocr_status='usable' and confidence >= 0.7))
);
create index classification_results_document_idx on public.classification_results(document_id,created_at desc);
create index classification_results_predicted_idx on public.classification_results(predicted_category);
create index classification_results_visual_idx on public.classification_results(visual_category);
create index classification_results_text_idx on public.classification_results(text_category);

create table public.document_reviews (
  id uuid primary key default gen_random_uuid(),
  document_id uuid not null references public.documents(id),
  result_id uuid not null unique,
  reviewer_id uuid not null references auth.users(id),
  decision text not null check (decision in ('approve','correct','reject')),
  selected_category text references public.document_categories(code),
  reason text check (char_length(reason)<=1000),
  created_at timestamptz not null default now(),
  foreign key(result_id,document_id) references public.classification_results(id,document_id),
  check ((decision='reject') = (selected_category is null))
);
create index document_reviews_document_idx on public.document_reviews(document_id,created_at desc);
create index document_reviews_reviewer_idx on public.document_reviews(reviewer_id);
create index document_reviews_category_idx on public.document_reviews(selected_category);

create table public.document_events (
  id bigint generated always as identity primary key,
  document_id uuid not null references public.documents(id),
  actor_id uuid references auth.users(id),
  event_type text not null check (event_type in ('uploaded','queued','processing','classified','reviewed','archived','rejected','failed','retry')),
  created_at timestamptz not null default now()
);
create index document_events_document_idx on public.document_events(document_id,created_at desc);
create index document_events_actor_idx on public.document_events(actor_id);

-- Never rely on default table grants. All browser writes are denied.
alter table public.document_categories enable row level security;
alter table public.upload_batches enable row level security;
alter table public.documents enable row level security;
alter table public.processing_jobs enable row level security;
alter table public.classification_results enable row level security;
alter table public.document_reviews enable row level security;
alter table public.document_events enable row level security;

revoke all on public.document_categories,public.upload_batches,public.documents,public.processing_jobs,
public.classification_results,public.document_reviews,public.document_events from public,anon,authenticated,service_role;
grant select on public.document_categories,public.upload_batches,public.documents,
public.classification_results,public.document_reviews,public.document_events to authenticated;
grant select(id,document_id,status,attempts,max_attempts,available_at,error_code,created_at,updated_at)
on public.processing_jobs to authenticated;
grant select on public.document_categories to service_role;
grant select,insert,update on public.upload_batches,public.documents,public.processing_jobs to service_role;
grant select,insert on public.classification_results,public.document_reviews,public.document_events to service_role;
revoke all on sequence public.document_events_id_seq from public,anon,authenticated,service_role;
grant usage,select on sequence public.document_events_id_seq to service_role;

create policy categories_read on public.document_categories for select to authenticated using (true);
create policy batches_owner_read on public.upload_batches for select to authenticated using ((select auth.uid())=owner_id);
create policy documents_owner_read on public.documents for select to authenticated using ((select auth.uid())=owner_id);
create policy jobs_owner_read on public.processing_jobs for select to authenticated using (
  exists(select 1 from public.documents d where d.id=document_id and d.owner_id=(select auth.uid()))
);
create policy results_owner_read on public.classification_results for select to authenticated using (
  exists(select 1 from public.documents d where d.id=document_id and d.owner_id=(select auth.uid()))
);
create policy reviews_owner_read on public.document_reviews for select to authenticated using (
  exists(select 1 from public.documents d where d.id=document_id and d.owner_id=(select auth.uid()))
);
create policy events_owner_read on public.document_events for select to authenticated using (
  exists(select 1 from public.documents d where d.id=document_id and d.owner_id=(select auth.uid()))
);

-- Private bucket. Only trusted backend uploads/replaces/removes; owner can read.
insert into storage.buckets(id,name,public,file_size_limit,allowed_mime_types)
values ('docuflow-originals','docuflow-originals',false,20971520,
array['image/jpeg','image/png','image/tiff','application/pdf']);
create policy docuflow_original_owner_read on storage.objects for select to authenticated
using (bucket_id='docuflow-originals' and exists(
  select 1 from public.documents d where d.storage_path=storage.objects.name
  and d.owner_id=(select auth.uid())
));

-- No actual archiving or queue claiming RPC in this migration. State changes and
-- review transactions will be implemented in the authorized backend.
