-- Run once in Supabase SQL Editor to enable the forward-only paper trading ledger.
create table if not exists public.paper_portfolio (
    id integer primary key check (id = 1),
    state jsonb not null default '{"version":1,"currency":"PLN","starting_cash":2000,"cash":2000,"positions":[],"closed_trades":[],"processed_forecast_ids":[],"peak_equity":2000,"halted":false}'::jsonb,
    updated_at timestamptz not null default now()
);

alter table public.paper_portfolio enable row level security;
revoke all on table public.paper_portfolio from anon, authenticated;
grant all on table public.paper_portfolio to service_role;
