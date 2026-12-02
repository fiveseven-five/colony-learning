"""Data-honesty labels for a recorded market substrate.

A forecast loop inherits the honesty of its inputs. The private recorder this
slice is adapted from makes every stored row self-describing: venue, symbol,
observation time, receipt time, and one provenance label out of four. The label
is not decoration. It answers "where did this number come from?" before any
model sees it:

    recorded       captured live by the recorder
    archive        downloaded from a venue's published history
    reconstructed  rebuilt from other rows (gap fill, resample)
    candle         an aggregate, not a raw observation

Two rules are enforced here and tested:

* an unknown or missing label is refused, never defaulted;
* a file written by more than one writer version is reported as mixed history,
  not silently presented as one vintage.

Nothing in this module knows a venue name, an endpoint or a credential.
"""

from __future__ import annotations

from .canonical import is_int

__all__ = [
    "HonestyError",
    "PROVENANCE_LABELS",
    "build_stamp",
    "validate_stamp",
    "is_mixed_history",
]

PROVENANCE_LABELS = ("recorded", "archive", "reconstructed", "candle")
STAMP_KEYS = frozenset(
    {
        "schema_version",
        "venue",
        "symbol",
        "label",
        "writer_version",
        "writer_versions",
        "cadence_s",
        "observed_ms",
        "received_ms",
    }
)


class HonestyError(ValueError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


def _token(value):
    return type(value) is str and 0 < len(value) <= 64 and value.strip() != ""


def build_stamp(
    *,
    venue,
    symbol,
    label,
    writer_version,
    observed_ms,
    received_ms,
    cadence_s=1.0,
    schema_version=1,
    writer_versions=None,
):
    """Build one self-describing record stamp."""
    versions = sorted(set(writer_versions or (writer_version,)))
    stamp = {
        "schema_version": schema_version,
        "venue": venue,
        "symbol": symbol,
        "label": label,
        "writer_version": writer_version,
        "writer_versions": versions,
        "cadence_s": cadence_s,
        "observed_ms": observed_ms,
        "received_ms": received_ms,
    }
    return validate_stamp(stamp)


def validate_stamp(stamp):
    if type(stamp) is not dict or set(stamp) != STAMP_KEYS:
        raise HonestyError("invalid_stamp_shape")
    if not is_int(stamp["schema_version"], 1, 1000):
        raise HonestyError("invalid_schema_version")
    if not _token(stamp["venue"]) or not _token(stamp["symbol"]):
        raise HonestyError("invalid_venue_or_symbol")
    if stamp["label"] not in PROVENANCE_LABELS:
        # No default. A row that cannot say where it came from is not admitted.
        raise HonestyError("unknown_provenance_label")
    if not is_int(stamp["writer_version"], 1, 10**6):
        raise HonestyError("invalid_writer_version")
    versions = stamp["writer_versions"]
    if type(versions) is not list or not versions:
        raise HonestyError("invalid_writer_versions")
    if versions != sorted(set(versions)):
        raise HonestyError("writer_versions_not_normalized")
    if any(not is_int(value, 1, 10**6) for value in versions):
        raise HonestyError("invalid_writer_versions")
    if stamp["writer_version"] not in versions:
        raise HonestyError("writer_version_missing_from_history")
    if type(stamp["cadence_s"]) is not float or not 0.0 < stamp["cadence_s"] <= 3600.0:
        raise HonestyError("invalid_cadence")
    if not is_int(stamp["observed_ms"], 0, 2**63 - 1):
        raise HonestyError("invalid_observed_ms")
    if not is_int(stamp["received_ms"], stamp["observed_ms"], 2**63 - 1):
        raise HonestyError("received_before_observed")
    return dict(stamp)


def is_mixed_history(stamp):
    """True when more than one writer version has touched the file."""
    validate_stamp(stamp)
    return len(stamp["writer_versions"]) > 1
