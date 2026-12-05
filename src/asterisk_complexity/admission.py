"""Asset admission (spec §3.1) and recording-family identity.

An asset is admitted only when every rule passes. The rules here are product
policy for v1, not definitions of music; they expand only after a new slice
passes the locked evaluation.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from .audio import FINGERPRINT_MATCH_BER, Audio, TechnicalReport, fingerprint, fingerprint_ber, observe
from .policy import Policy


class AssetKind(str, Enum):
    FULL_MASTER = "full_master"
    STEM = "stem"
    PODCAST = "podcast"
    DJ_MIX = "dj_mix"
    MEDLEY = "medley"
    CONTINUOUS_MIX = "continuous_mix"
    CLIP = "clip"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class RightsRecord:
    asset_id: str
    full_audio_processing: bool
    retain_derived_evidence: bool
    expires: _dt.date | None = None
    source: str = ""

    def active(self, today: _dt.date | None = None) -> bool:
        today = today or _dt.date.today()
        return (
            self.full_audio_processing
            and self.retain_derived_evidence
            and (self.expires is None or today <= self.expires)
        )


class RightsRegistry:
    """Rights are recorded, never assumed. Deletion removes the record."""

    def __init__(self) -> None:
        self._records: dict[str, RightsRecord] = {}

    def grant(self, rec: RightsRecord) -> None:
        self._records[rec.asset_id] = rec

    def revoke(self, asset_id: str) -> None:
        self._records.pop(asset_id, None)

    def check(self, asset_id: str, today: _dt.date | None = None) -> bool:
        rec = self._records.get(asset_id)
        return rec is not None and rec.active(today)


@dataclass
class KnownAsset:
    asset_id: str
    sha256: str
    fingerprint: np.ndarray
    family_id: str


class FingerprintIndex:
    """Exact-hash and perceptual-duplicate lookup over admitted assets."""

    def __init__(self) -> None:
        self._by_hash: dict[str, KnownAsset] = {}
        self._assets: list[KnownAsset] = []

    def add(self, a: KnownAsset) -> None:
        self._by_hash[a.sha256] = a
        self._assets.append(a)

    def exact(self, sha256: str) -> KnownAsset | None:
        return self._by_hash.get(sha256)

    def perceptual(self, fp: np.ndarray) -> tuple[KnownAsset | None, float]:
        best, best_ber = None, 1.0
        for a in self._assets:
            ber = fingerprint_ber(fp, a.fingerprint)
            if ber < best_ber:
                best, best_ber = a, ber
        if best is not None and best_ber <= FINGERPRINT_MATCH_BER:
            return best, best_ber
        return None, best_ber


@dataclass
class AdmissionDecision:
    admitted: bool
    reasons: list[str]
    technical: TechnicalReport
    sha256: str
    duplicate_of: str | None = None
    fingerprint_ber: float | None = None
    fingerprint: np.ndarray | None = field(default=None, repr=False)

    def to_dict(self) -> dict:
        return {
            "admitted": self.admitted,
            "reasons": self.reasons,
            "sha256": self.sha256,
            "duplicate_of": self.duplicate_of,
            "fingerprint_ber": self.fingerprint_ber,
            "technical": self.technical.to_dict(),
        }


def admit(
    audio: Audio,
    asset_id: str,
    *,
    kind: AssetKind,
    rights: RightsRegistry,
    policy: Policy,
    index: FingerprintIndex | None = None,
    declared_family: str | None = None,
) -> AdmissionDecision:
    p = policy.admission
    reasons: list[str] = []
    tech = observe(audio)
    if not rights.check(asset_id):
        reasons.append("no_recorded_full_audio_rights")
    if kind is not AssetKind.FULL_MASTER:
        reasons.append(f"asset_kind_out_of_scope:{kind.value}")
    if tech.duration_s < p["min_duration_s"]:
        reasons.append("too_short")
    if tech.duration_s > p["max_duration_s"]:
        reasons.append("too_long")
    if tech.music_fraction < p["min_music_fraction"]:
        reasons.append("music_fraction_below_policy")
    if tech.non_finite:
        reasons.append("decode_corrupt")
    if tech.clipped_fraction > p["max_clipped_fraction"]:
        reasons.append("technical_quality_clipping")
    if tech.silence_fraction > p["max_silence_fraction"]:
        reasons.append("technical_quality_silence")
    if tech.source_sr < p["min_source_sr"]:
        reasons.append("technical_quality_sample_rate")

    fp = fingerprint(audio.mono, audio.sr)
    dup, ber = None, None
    if index is not None:
        ex = index.exact(audio.sha256)
        if ex is not None:
            dup, ber = ex.asset_id, 0.0
            reasons.append("exact_duplicate")
        else:
            match, ber = index.perceptual(fp)
            if match is not None:
                dup = match.asset_id
                # an alternate encoding is acceptable only if it was *declared*
                # as a member of that recording family
                if declared_family != match.family_id:
                    reasons.append("unrecognized_alternate_encoding")
    return AdmissionDecision(
        admitted=not reasons,
        reasons=reasons,
        technical=tech,
        sha256=audio.sha256,
        duplicate_of=dup,
        fingerprint_ber=ber,
        fingerprint=fp,
    )
