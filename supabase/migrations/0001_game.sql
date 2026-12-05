-- The game's database: songs from the free catalog, every tap, every trained model.
-- Row level security is on with no policies: only the server (service key) reads or writes.

create table if not exists public.songs (
  id              text primary key,                 -- "<source>-<source id>"
  source          text not null,                    -- e.g. "jamendo"
  source_id       text not null,
  title           text not null default '',
  artist          text not null default '',
  license_url     text not null default '',
  page_url        text not null default '',
  audio_url       text not null default '',         -- streamed by the player
  duration_s      real,
  family          text,                             -- versions of one recording share a family
  split           text,                             -- train / validation / calibration / challenge
  fingerprint     text,
  features        jsonb,                            -- evidence layer: value per feature, null if invalid
  valid_features  int,
  status          text not null default 'pending' check (status in ('pending', 'ready', 'rejected')),
  reasons         text[] not null default '{}',
  added_at        timestamptz not null default now()
);
create index if not exists songs_status_idx on public.songs (status);

create table if not exists public.taps (
  id              bigint generated always as identity primary key,
  player          text not null,                    -- anonymous id kept on the player's device
  axis            text not null check (axis in ('rhythm_meter', 'harmony_tonality', 'melody_voice_leading',
                    'texture_arrangement', 'timbre_sound_design', 'form_repetition', 'dynamics_expression')),
  a               text not null references public.songs (id) on delete cascade,
  b               text not null references public.songs (id) on delete cascade,
  outcome         text not null check (outcome in ('a_more', 'b_more', 'about_same', 'cannot_judge')),
  pair_type       text not null default '',
  rubric_version  text not null default '',
  rt_ms           real,
  play_a_s        real,
  play_b_s        real,
  knew_a          boolean not null default false,
  knew_b          boolean not null default false,
  client_id       text unique,
  created_at      timestamptz not null default now(),
  check (a <> b)
);
create index if not exists taps_axis_idx on public.taps (axis);

create table if not exists public.models (
  id              bigint generated always as identity primary key,
  trained_at      timestamptz not null default now(),
  bundle          jsonb,                            -- null when no part was ready to train
  report          jsonb not null
);

alter table public.songs  enable row level security;
alter table public.taps   enable row level security;
alter table public.models enable row level security;

-- private bucket for songs people analyse; each file is deleted once read
insert into storage.buckets (id, name, public, file_size_limit, allowed_mime_types)
values ('uploads', 'uploads', false, 83886080, array['audio/wav', 'audio/x-wav'])
on conflict (id) do nothing;
