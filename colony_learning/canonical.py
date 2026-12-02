"""Strict canonical JSON and domain-separated digests.

Every identifier in this package is derived from content, never from a clock
or a counter that could be replayed differently. The encoder accepts exact
builtin JSON types only: no subclasses, no NaN/Infinity, no non-string keys.
That keeps two runs of the same input byte-identical, which is what makes the
journal, the target spec and the run archive comparable across machines.
"""

from __future__ import annotations

import hashlib
import json
import math

__all__ = [
    "CanonicalError",
    "canonical_json",
    "digest",
    "is_hex64",
    "is_int",
    "is_probability",
]

MAX_STRING = 4096
MAX_DEPTH = 16
MAX_NODES = 200_000


class CanonicalError(ValueError):
    """A value is outside the closed canonical JSON domain."""


def _walk(value, depth, budget):
    if depth > MAX_DEPTH:
        raise CanonicalError("canonical tree exceeds the depth bound")
    budget[0] -= 1
    if budget[0] < 0:
        raise CanonicalError("canonical tree exceeds the node bound")
    kind = type(value)
    if value is None:
        return
    if kind is str:
        if len(value) > MAX_STRING:
            raise CanonicalError("string exceeds the length bound")
        return
    if kind is bool or kind is int:
        return
    if kind is float:
        if not math.isfinite(value):
            raise CanonicalError("non-finite float is not canonical")
        return
    if kind is list:
        for item in value:
            _walk(item, depth + 1, budget)
        return
    if kind is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise CanonicalError("object keys must be exact strings")
            _walk(item, depth + 1, budget)
        return
    raise CanonicalError("only exact builtin JSON types are accepted")


def canonical_json(value):
    """Serialize ``value`` to compact, key-sorted, ASCII-only JSON."""
    _walk(value, 0, [MAX_NODES])
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def digest(domain, value):
    """Domain-separated SHA-256 over the canonical encoding of ``value``."""
    if type(domain) is not str or not domain:
        raise CanonicalError("digest domain must be a non-empty string")
    payload = domain.encode("ascii") + b"\x00" + canonical_json(value).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def is_hex64(value):
    if type(value) is not str or len(value) != 64:
        return False
    return all(char in "0123456789abcdef" for char in value)


def is_int(value, low, high):
    """Exact builtin int in ``[low, high]``; ``bool`` is refused on purpose."""
    return type(value) is int and low <= value <= high


def is_probability(value):
    return type(value) is float and math.isfinite(value) and 0.0 <= value <= 1.0
