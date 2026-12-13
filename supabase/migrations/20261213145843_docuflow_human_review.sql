-- Human review is an atomic, owner-scoped, service-role-only operation.
create function public.docuflow_review_document(
  p_document_id uuid,p_owner_id uuid,p_result_id uuid,p_decision text,
  p_category text,p_reason text
) returns jsonb language plpgsql security invoker set search_path='' as $$
declare d public.documents%rowtype; r public.classification_results%rowtype;
  v public.document_reviews%rowtype; category text; final_status text;
begin
  select * into d from public.documents where id=p_document_id and owner_id=p_owner_id for update;
  if not found then return jsonb_build_object('outcome','not_found'); end if;
  select * into r from public.classification_results where document_id=d.id
    order by created_at desc,id desc limit 1;
  if not found or r.id is distinct from p_result_id then
    return jsonb_build_object('outcome','stale_result');
  end if;
  if p_decision is null or p_decision not in ('approve','correct','reject')
    or char_length(p_reason)>1000 then return jsonb_build_object('outcome','invalid_decision'); end if;
  if p_decision='approve' then
    if p_category is not null then return jsonb_build_object('outcome','invalid_decision'); end if;
    category:=r.predicted_category;
  elsif p_decision='correct' then
    if p_category is null or p_category=r.predicted_category or not exists(
      select 1 from public.document_categories where code=p_category
    ) then return jsonb_build_object('outcome','invalid_decision'); end if;
    category:=p_category;
  else
    if p_category is not null then return jsonb_build_object('outcome','invalid_decision'); end if;
    category:=null;
  end if;
  final_status:=case when p_decision='reject' then 'rejected' else 'archived' end;
  select * into v from public.document_reviews where result_id=r.id;
  if found then
    if v.reviewer_id=p_owner_id and v.decision=p_decision
      and v.selected_category is not distinct from category
      and v.reason is not distinct from p_reason and d.status=final_status then
      return jsonb_build_object('outcome','ok','review_id',v.id,'document_id',d.id,
        'status',d.status,'final_category',d.final_category);
    end if;
    return jsonb_build_object('outcome','conflict');
  end if;
  if d.status not in ('archive_candidate','review_required') then
    return jsonb_build_object('outcome','conflict');
  end if;
  insert into public.document_reviews(document_id,result_id,reviewer_id,decision,selected_category,reason)
    values(d.id,r.id,p_owner_id,p_decision,category,p_reason) returning * into v;
  update public.documents set status=final_status,final_category=category,
    archived_at=case when final_status='archived' then now() else null end,updated_at=now()
    where id=d.id;
  insert into public.document_events(document_id,actor_id,event_type)
    values(d.id,p_owner_id,'reviewed'),(d.id,p_owner_id,final_status);
  return jsonb_build_object('outcome','ok','review_id',v.id,'document_id',d.id,
    'status',final_status,'final_category',category);
end $$;
revoke all on function public.docuflow_review_document(uuid,uuid,uuid,text,text,text) from public,anon,authenticated,service_role;
grant execute on function public.docuflow_review_document(uuid,uuid,uuid,text,text,text) to service_role;
