-- Song-checker jobs for the stems worker (docs/STEMS_PLAN.md). The uploaded
-- audio stays in the private bucket only until the worker has measured it.
create table if not exists public.checks (
  id                text primary key,
  path              text not null,                 -- check/<32 hex>.wav in the uploads bucket
  full_track        boolean not null default true,
  rights_confirmed  boolean not null default false,
  status            text not null default 'waiting' check (status in ('waiting', 'working', 'done', 'failed')),
  result            jsonb,
  error             text,
  created_at        timestamptz not null default now(),
  updated_at        timestamptz not null default now()
);
create index if not exists checks_waiting on public.checks (created_at) where status = 'waiting';
alter table public.checks enable row level security;
