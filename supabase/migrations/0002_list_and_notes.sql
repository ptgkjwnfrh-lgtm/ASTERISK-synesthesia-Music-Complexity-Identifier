-- Song list: cover art, and songs players pick that are queued for measuring.
-- Taps: an optional note in the player's own words.

alter table public.songs add column if not exists image_url text not null default '';
alter table public.songs drop constraint if exists songs_status_check;
alter table public.songs add constraint songs_status_check
  check (status in ('queued', 'pending', 'ready', 'rejected'));

alter table public.taps add column if not exists note text check (char_length(note) <= 500);
