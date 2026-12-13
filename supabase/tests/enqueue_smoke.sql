-- Isolated empty development project only. Rolls back all synthetic records.
begin;
insert into auth.users(id,email) values ('8e111111-1111-4111-8111-111111111111','docuflow-enqueue@example.invalid');
insert into public.documents(id,owner_id,original_name,media_type,size_bytes,sha256)
values ('9e111111-1111-4111-8111-111111111111','8e111111-1111-4111-8111-111111111111','synthetic.png','image/png',10,repeat('a',64));
set local role service_role;
do $$ declare j uuid; begin
j:=public.docuflow_enqueue_uploaded('9e111111-1111-4111-8111-111111111111','8e111111-1111-4111-8111-111111111111');
if j is distinct from public.docuflow_enqueue_uploaded('9e111111-1111-4111-8111-111111111111','8e111111-1111-4111-8111-111111111111') then raise exception 'Not idempotent'; end if;
if (select count(*) from public.processing_jobs where document_id='9e111111-1111-4111-8111-111111111111')<>1 then raise exception 'Duplicate job'; end if;
if (select status from public.documents where id='9e111111-1111-4111-8111-111111111111')<>'queued' then raise exception 'State not queued'; end if;
if (select count(*) from public.document_events where document_id='9e111111-1111-4111-8111-111111111111')<>2 then raise exception 'Events missing'; end if;
begin
perform public.docuflow_enqueue_uploaded('9e111111-1111-4111-8111-111111111111','8e222222-2222-4222-8222-222222222222');
raise exception 'Wrong owner accepted';
exception when no_data_found then null;
end;
end $$;
reset role;
rollback;
