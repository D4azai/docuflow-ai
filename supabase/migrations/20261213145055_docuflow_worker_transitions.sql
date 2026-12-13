-- Worker transitions: service role only. Lease tokens fence stale workers.
create function public.docuflow_claim_job()
returns jsonb language plpgsql security invoker set search_path = '' as $$
declare
  j public.processing_jobs%rowtype;
  d public.documents%rowtype;
begin
  -- Recover exhausted jobs after a worker crash; bound cleanup per poll.
  for j in select * from public.processing_jobs
    where status='running' and lease_expires_at<=now() and attempts>=max_attempts
    order by lease_expires_at limit 20 for update skip locked
  loop
    update public.processing_jobs set status='failed',lease_token=null,lease_expires_at=null,
      error_code='lease_expired',updated_at=now() where id=j.id;
    update public.documents set status='failed',updated_at=now()
      where id=j.document_id and status='processing';
    insert into public.document_events(document_id,event_type) values(j.document_id,'failed');
  end loop;
  select * into j from public.processing_jobs
    where attempts<max_attempts and (
      (status='queued' and available_at<=now()) or
      (status='running' and lease_expires_at<=now()))
    order by available_at,created_at,id limit 1 for update skip locked;
  if not found then return null; end if;
  select * into d from public.documents where id=j.document_id for update;
  if d.status not in ('queued','processing') then
    raise exception 'Unexpected document state' using errcode='22023';
  end if;
  update public.processing_jobs set status='running',attempts=attempts+1,
    lease_token=gen_random_uuid(),lease_expires_at=now()+interval '5 minutes',
    error_code=null,updated_at=now() where id=j.id returning * into j;
  update public.documents set status='processing',updated_at=now() where id=d.id;
  insert into public.document_events(document_id,event_type) values(d.id,'processing');
  return jsonb_build_object('job_id',j.id,'document_id',d.id,'owner_id',d.owner_id,
    'lease_token',j.lease_token,'size_bytes',d.size_bytes,'sha256',d.sha256,
    'media_type',d.media_type,'attempts',j.attempts);
end $$;

create function public.docuflow_finish_job(p_job_id uuid,p_lease_token uuid,p_result jsonb)
returns boolean language plpgsql security invoker set search_path = '' as $$
declare j public.processing_jobs%rowtype; v_route text;
begin
  select * into j from public.processing_jobs where id=p_job_id for update;
  if not found or j.status<>'running' or j.lease_token is distinct from p_lease_token
     or j.lease_expires_at<=clock_timestamp() then return false; end if;
  perform 1 from public.documents where id=j.document_id and status='processing' for update;
  if not found then raise exception 'Unexpected document state' using errcode='22023'; end if;
  if p_result->>'model_version' is distinct from 'docuflow-multimodal-v1' then
    raise exception 'Invalid release' using errcode='22023'; end if;
  v_route:=p_result->>'routing';
  insert into public.classification_results(document_id,job_id,model_version,predicted_category,
    confidence,scores,visual_category,text_category,ocr_status,ocr_word_count,routing,
    review_reasons,elapsed_ms)
  values(j.document_id,j.id,p_result->>'model_version',p_result->>'label',
    (p_result->>'confidence')::double precision,p_result->'scores',
    p_result->>'visual_label',p_result->>'text_label',p_result->>'ocr_status',
    (p_result->>'ocr_word_count')::integer,v_route,
    array(select jsonb_array_elements_text(p_result->'review_reasons')),
    (p_result->>'elapsed_ms')::double precision);
  update public.processing_jobs set status='succeeded',lease_token=null,lease_expires_at=null,
    error_code=null,updated_at=now() where id=j.id;
  update public.documents set status=case when v_route='auto_archive_candidate'
    then 'archive_candidate' else 'review_required' end,updated_at=now() where id=j.document_id;
  insert into public.document_events(document_id,event_type) values(j.document_id,'classified');
  return true;
end $$;

create function public.docuflow_fail_job(p_job_id uuid,p_lease_token uuid,p_error_code text,p_retry boolean)
returns boolean language plpgsql security invoker set search_path = '' as $$
declare j public.processing_jobs%rowtype; v_retry boolean;
begin
  select * into j from public.processing_jobs where id=p_job_id for update;
  if not found or j.status<>'running' or j.lease_token is distinct from p_lease_token
     or j.lease_expires_at<=clock_timestamp() then return false; end if;
  perform 1 from public.documents where id=j.document_id and status='processing' for update;
  if not found then raise exception 'Unexpected document state' using errcode='22023'; end if;
  if p_error_code is null or p_error_code not in ('storage_unavailable','integrity_mismatch','invalid_image','inference_failed') then
    raise exception 'Invalid error code' using errcode='22023'; end if;
  v_retry:=coalesce(p_retry,false) and j.attempts<j.max_attempts;
  update public.processing_jobs set status=case when v_retry then 'queued' else 'failed' end,
    lease_token=null,lease_expires_at=null,error_code=p_error_code,updated_at=now(),
    available_at=case when v_retry then now()+make_interval(secs=>least(300,5*power(2,j.attempts-1))) else available_at end
    where id=j.id;
  update public.documents set status=case when v_retry then 'queued' else 'failed' end,
    updated_at=now() where id=j.document_id;
  insert into public.document_events(document_id,event_type)
    values(j.document_id,case when v_retry then 'retry' else 'failed' end);
  return true;
end $$;

revoke all on function public.docuflow_claim_job() from public,anon,authenticated,service_role;
revoke all on function public.docuflow_finish_job(uuid,uuid,jsonb) from public,anon,authenticated,service_role;
revoke all on function public.docuflow_fail_job(uuid,uuid,text,boolean) from public,anon,authenticated,service_role;
grant execute on function public.docuflow_claim_job() to service_role;
grant execute on function public.docuflow_finish_job(uuid,uuid,jsonb) to service_role;
grant execute on function public.docuflow_fail_job(uuid,uuid,text,boolean) to service_role;
