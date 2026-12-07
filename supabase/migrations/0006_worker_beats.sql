-- The stems worker reports in here; song checks only wait for stems while it
-- has been seen recently.
create table if not exists public.worker_beats (
  name     text primary key,
  seen_at  timestamptz not null default now(),
  info     jsonb not null default '{}'::jsonb
);
alter table public.worker_beats enable row level security;
