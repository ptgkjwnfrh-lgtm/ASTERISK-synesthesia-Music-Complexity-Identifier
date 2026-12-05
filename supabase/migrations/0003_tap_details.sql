-- Per-trial details the annotation protocol asks for (docs/ANNOTATION_PROTOCOL.md):
-- seeks, replays, playback share, playback glitches, which side the picked song was on.
alter table public.taps add column if not exists extra jsonb not null default '{}'::jsonb;
