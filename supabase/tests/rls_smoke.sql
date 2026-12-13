-- Run only on an isolated empty development database as a database administrator.
begin;
insert into auth.users(id,email) values
('8e111111-1111-4111-8111-111111111111','docuflow-rls-a@example.invalid'),
('8e222222-2222-4222-8222-222222222222','docuflow-rls-b@example.invalid');
insert into public.documents(owner_id,original_name,media_type,size_bytes,sha256)
values ('8e111111-1111-4111-8111-111111111111','synthetic-a.png','image/png',10,repeat('a',64)),
('8e222222-2222-4222-8222-222222222222','synthetic-b.png','image/png',10,repeat('b',64));
set local role authenticated;
select set_config('request.jwt.claim.sub','8e111111-1111-4111-8111-111111111111',true);
do $test$ begin
if (select count(*) from public.documents) <> 1 then raise exception 'Owner isolation failed'; end if;
if exists(select 1 from public.documents where owner_id='8e222222-2222-4222-8222-222222222222') then raise exception 'Cross-owner read'; end if;
if (select count(*) from public.document_categories) <> 10 then raise exception 'Category read failed'; end if;
begin
update public.documents set status='archived';
raise exception 'Client update unexpectedly allowed';
exception when insufficient_privilege then null;
end;
end $test$;
reset role;
rollback;
