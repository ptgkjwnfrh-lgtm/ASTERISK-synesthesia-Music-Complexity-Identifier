"""Texture and arrangement evidence (spec §4.2).

A stereo master does not reveal literal instrument or track counts
(spec §2.1), so stream evidence is reported as *activation structure*: a
non-negative matrix factorisation of the CQT magnitude (Lee & Seung, Nature
1999; Smaragdis & Brown, WASPAA 2003) whose component activations are treated
as soft stream hypotheses. The counts below are therefore proxies, never
"number of instruments". Instrument-family activity and a texture posterior
require cleared models (spec §16.2) and are reported unavailable until then.
"""

from __future__ import annotations

import numpy as np

from .context import AnalysisContext, entropy_bits
from .record import EvidenceTier as T
from .record import FeatureRecord, Window, invalid, valid

V = "texture-1.0.0"
N_COMPONENTS = 8


def extract(ctx: AnalysisContext) -> list[FeatureRecord]:
    import librosa

    win = Window(0.0, ctx.duration)
    out: list[FeatureRecord] = []
    C = ctx.cqt_mag
    act = ctx.active_frames[: C.shape[1]]
    if act.sum() < 100:
        for n, u in [("register_entropy", "bits"), ("register_overlap", "ratio"),
                     ("stream_activation_independence", "1-|r|"), ("active_stream_count", "components"),
                     ("entries_exits_rate", "events/min"), ("foreground_handoff_rate", "handoffs/min"),
                     ("texture_section_contrast", "std")]:
            out.append(invalid(n, u, ("too_few_active_frames",), version=V, window=win))
        out.append(invalid("instrument_family_activity", "-", ("model_not_cleared",), version=V, window=win))
        out.append(invalid("texture_posterior", "-", ("model_not_cleared",), version=V, window=win))
        return out

    # register occupancy across 7 octaves
    oct_e = C.reshape(7, 12, -1).sum(axis=1)  # (7, frames)
    out.append(valid("register_entropy", entropy_bits(oct_e[:, act].sum(axis=1)), "bits", tier=T.MEASURED,
                     version=V, window=win, coverage=float(act.mean())))
    occ = oct_e[:, act] > 0.1 * oct_e[:, act].max(axis=0, keepdims=True)
    out.append(valid("register_overlap", float(np.mean(occ.sum(axis=0))) / 7.0, "ratio", tier=T.MEASURED,
                     version=V, window=win))

    # NMF stream hypotheses on the log-compressed CQT (deterministic seed)
    from sklearn.decomposition import NMF

    X = np.log1p(100 * C[:, act] / max(C.max(), 1e-12))
    step = max(1, X.shape[1] // 3000)
    Xs = X[:, ::step]
    W, H = librosa.decompose.decompose(Xs, n_components=N_COMPONENTS, transformer=NMF(
        n_components=N_COMPONENTS, init="nndsvda", random_state=0, max_iter=400))
    Hn = H / np.maximum(H.max(axis=1, keepdims=True), 1e-12)
    on = Hn > 0.25
    used = np.where(on.mean(axis=1) > 0.02)[0]
    out.append(valid("active_stream_count", float(len(used)), "components", tier=T.PROXY, version=V, window=win,
                     reasons=("nmf_components_not_instruments",)))
    if len(used) >= 2:
        r = np.corrcoef(Hn[used])
        iu = np.triu_indices(len(used), 1)
        r = np.nan_to_num(r[iu])
        out.append(valid("stream_activation_independence", float(np.mean(1 - np.abs(r))), "1-|r|", tier=T.PROXY,
                         version=V, window=win))
    else:
        out.append(invalid("stream_activation_independence", "1-|r|", ("single_stream",), version=V, window=win))

    minutes = ctx.duration / 60
    from scipy.ndimage import median_filter

    on_s = median_filter(on[used].astype(int), size=(1, 9)) if len(used) else on
    changes = np.abs(np.diff(on_s, axis=1)).sum()
    out.append(valid("entries_exits_rate", float(changes) / minutes, "events/min", tier=T.PROXY, version=V, window=win))
    dom = median_filter(np.argmax(H, axis=0), size=15)
    out.append(valid("foreground_handoff_rate", float(np.sum(dom[1:] != dom[:-1])) / minutes, "handoffs/min",
                     tier=T.PROXY, version=V, window=win))
    # section contrast: variability of the component mixture over ~10 s windows
    w = max(2, int(10 * ctx.sr / 512 / step))
    mix = [Hn[:, s : s + w].mean(axis=1) for s in range(0, Hn.shape[1] - w + 1, w)]
    if len(mix) >= 3:
        mix = np.asarray(mix)
        mix = mix / np.maximum(mix.sum(axis=1, keepdims=True), 1e-12)
        out.append(valid("texture_section_contrast", float(np.mean(np.std(mix, axis=0))), "std", tier=T.PROXY,
                         version=V, window=win))
    else:
        out.append(invalid("texture_section_contrast", "std", ("too_short",), version=V, window=win))
    out.append(invalid("instrument_family_activity", "-", ("model_not_cleared",), version=V, window=win))
    out.append(invalid("texture_posterior", "-", ("model_not_cleared",), version=V, window=win))
    return out
