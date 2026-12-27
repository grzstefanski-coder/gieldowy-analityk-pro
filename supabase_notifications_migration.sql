-- Run once in Supabase SQL Editor for an existing app_state table.
alter table public.app_state
    add column if not exists notification_state jsonb not null
    default '{"alert_date":null,"alerts_sent":0,"daily_report_date":null}'::jsonb;
