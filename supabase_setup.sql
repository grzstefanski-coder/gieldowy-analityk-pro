-- Uruchom w Supabase: SQL Editor -> New query -> Run
create table if not exists public.app_state (
    id integer primary key check (id = 1),
    portfolio jsonb not null default '{"starting_cash":2200,"cash":2200,"trades":[]}'::jsonb,
    forecasts jsonb not null default '[]'::jsonb,
    notification_state jsonb not null default '{"alert_date":null,"alerts_sent":0,"daily_report_date":null}'::jsonb,
    updated_at timestamptz not null default now()
);

alter table public.app_state
    add column if not exists notification_state jsonb not null
    default '{"alert_date":null,"alerts_sent":0,"daily_report_date":null}'::jsonb;

alter table public.app_state enable row level security;

-- Aplikacja używa klucza service_role wyłącznie po stronie serwera
-- (Streamlit Secrets). Klucze anon/authenticated nie mają dostępu do danych.
revoke all on table public.app_state from anon, authenticated;
grant all on table public.app_state to service_role;
