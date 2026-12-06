-- Stem evidence per song (docs/STEMS_PLAN.md, steps 1–2). Measurements only:
-- stem audio is never stored.
create table if not exists public.stems (
  song_id      text primary key references public.songs (id) on delete cascade,
  model        text not null,                    -- separator and version, e.g. demucs-4.1.0:htdemucs
  version      text not null,                    -- stems.STEM_VERSION (checks + feature set)
  checks       jsonb not null default '{}'::jsonb,
  passed       text[] not null default '{}',
  features     jsonb not null default '{}'::jsonb,
  seconds      real,
  measured_at  timestamptz not null default now()
);
alter table public.stems enable row level security;
