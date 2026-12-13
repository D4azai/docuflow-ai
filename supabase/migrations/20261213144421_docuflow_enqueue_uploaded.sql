-- Only the trusted backend may finalize an already uploaded original.
create function public.docuflow_enqueue_uploaded(p_document_id uuid,p_owner_id uuid)
returns uuid
language plpgsql
security invoker
set search_path = ''
as $$
declare
  v_doc public.documents%rowtype;
  v_job uuid;
begin
  select * into v_doc from public.documents
    where id=p_document_id and owner_id=p_owner_id for update;
  if not found then raise exception 'Document not found' using errcode='P0002'; end if;
  if v_doc.status <> 'uploading' then
    select id into v_job from public.processing_jobs
      where document_id=p_document_id order by created_at limit 1;
    if v_job is not null then return v_job; end if;
    raise exception 'Invalid document state' using errcode='22023';
  end if;
  insert into public.processing_jobs(document_id) values(p_document_id) returning id into v_job;
  update public.documents set status='queued',updated_at=now() where id=p_document_id;
  insert into public.document_events(document_id,actor_id,event_type)
    values(p_document_id,p_owner_id,'uploaded'),(p_document_id,p_owner_id,'queued');
  return v_job;
end;
$$;
revoke all on function public.docuflow_enqueue_uploaded(uuid,uuid) from public,anon,authenticated,service_role;
grant execute on function public.docuflow_enqueue_uploaded(uuid,uuid) to service_role;
