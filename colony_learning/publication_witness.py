"""Append-only publication witness: forecasts are frozen before labels exist.

The journal is a hash chain. Every record carries the hash of its predecessor,
so a record cannot be edited without breaking every later record. Two record
kinds are admitted:

* ``OPEN``  - a forecast, with the decision index and the model's probability.
* ``LABEL`` - the resolved outcome, appended only after the journal is sealed.

``seal()`` closes the OPEN side and records the head hash plus the counts. After
that, no new forecast can enter; labels may still be appended, and each label is
checked against its OPEN record (exact horizon, outcome strictly after the
decision). ``verify()`` recomputes the whole chain from genesis and returns a
report rather than trusting the stored hashes.
"""

from __future__ import annotations

from .canonical import CanonicalError, digest, is_int, is_probability

__all__ = ["WitnessError", "GENESIS", "Journal", "verify_journal"]

GENESIS = "0" * 64
OPEN = "OPEN"
LABEL = "LABEL"
SEAL = "SEAL"


class WitnessError(ValueError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


def _fail(code):
    raise WitnessError(code)


class Journal:
    """In-memory hash-chained witness for one stream."""

    def __init__(self, *, stream_id):
        if type(stream_id) is not str or len(stream_id) != 64:
            _fail("invalid_stream_id")
        self.stream_id = stream_id
        self._records = []
        self._by_id = {}
        self._labels = {}
        self._sealed = None

    # ------------------------------------------------------------- writing
    def _append(self, record):
        seq = len(self._records)
        prev_hash = self._records[-1]["record_hash"] if self._records else GENESIS
        payload = dict(record, seq=seq, prev_hash=prev_hash, stream_id=self.stream_id)
        record_hash = digest("witness-record", payload)
        stored = dict(payload, record_hash=record_hash)
        self._records.append(stored)
        self._by_id[record_hash] = stored
        return record_hash

    def append_open(self, *, model_id, decision_index, horizon_steps, probability, target_spec_id):
        """Record a forecast BEFORE its outcome exists."""
        if self._sealed is not None:
            _fail("journal_already_sealed")
        if type(model_id) is not str or not model_id.strip() or len(model_id) > 128:
            _fail("invalid_model_id")
        if not is_int(decision_index, 0, 10**12):
            _fail("invalid_decision_index")
        if not is_int(horizon_steps, 1, 30):
            _fail("invalid_horizon")
        if type(probability) is not float or not is_probability(probability):
            _fail("invalid_probability")
        if type(target_spec_id) is not str or len(target_spec_id) != 64:
            _fail("invalid_target_spec_id")
        record = {
            "kind": OPEN,
            "model_id": model_id,
            "decision_index": decision_index,
            "horizon_steps": horizon_steps,
            "probability": probability,
            "target_spec_id": target_spec_id,
        }
        return self._append(record)

    def seal(self):
        """Freeze the forecast side; returns the seal record hash."""
        if self._sealed is not None:
            return self._sealed["record_hash"]
        if not self._records:
            _fail("cannot_seal_empty_journal")
        opens = sum(1 for record in self._records if record["kind"] == OPEN)
        seal_record = {
            "kind": SEAL,
            "open_count": opens,
            "head_hash": self._records[-1]["record_hash"],
        }
        record_hash = self._append(seal_record)
        self._sealed = self._records[-1]
        return record_hash

    def append_label(self, *, record_id, outcome, outcome_index, available_index):
        """Attach an outcome to an already-sealed forecast."""
        if self._sealed is None:
            _fail("journal_not_sealed")
        if record_id not in self._by_id:
            _fail("unknown_record_id")
        open_record = self._by_id[record_id]
        if open_record["kind"] != OPEN:
            _fail("label_target_not_open")
        if type(outcome) is not bool:
            _fail("invalid_outcome")
        if not is_int(outcome_index, 0, 10**12):
            _fail("invalid_outcome_index")
        if not is_int(available_index, 0, 10**12):
            _fail("invalid_available_index")
        if outcome_index != open_record["decision_index"] + open_record["horizon_steps"]:
            _fail("outcome_index_mismatch")
        if available_index <= open_record["decision_index"]:
            # A label that becomes available at or before the decision is not a
            # label; it is the answer key arriving with the question.
            _fail("label_not_after_decision")
        if available_index < outcome_index:
            _fail("label_before_horizon")
        if record_id in self._labels:
            _fail("duplicate_label")
        record = {
            "kind": LABEL,
            "target_record": record_id,
            "outcome": outcome,
            "outcome_index": outcome_index,
            "available_index": available_index,
        }
        self._append(record)
        self._labels[record_id] = self._records[-1]
        return self._records[-1]["record_hash"]

    # ------------------------------------------------------------- reading
    def records(self):
        return tuple(dict(record) for record in self._records)

    def opens(self):
        return tuple(
            dict(record) for record in self._records if record["kind"] == OPEN
        )

    def labels(self):
        return {key: dict(value) for key, value in self._labels.items()}

    @property
    def sealed(self):
        return self._sealed is not None

    @property
    def seal_id(self):
        return None if self._sealed is None else self._sealed["record_hash"]

    def head_hash(self):
        return self._records[-1]["record_hash"] if self._records else GENESIS

    def verify(self):
        return verify_journal(self._records, stream_id=self.stream_id)


def verify_journal(records, *, stream_id):
    """Recompute the chain and the label/forecast relationship from scratch."""
    prev_hash = GENESIS
    seen = {}
    labels = {}
    opens = 0
    sealed_at = None
    problems = []
    for expected_seq, record in enumerate(records):
        if type(record) is not dict:
            problems.append("non_dict_record")
            break
        if record.get("seq") != expected_seq:
            problems.append("seq_mismatch")
        if record.get("prev_hash") != prev_hash:
            problems.append("prev_hash_mismatch")
        if record.get("stream_id") != stream_id:
            problems.append("stream_mismatch")
        payload = {key: value for key, value in record.items() if key != "record_hash"}
        try:
            recomputed = digest("witness-record", payload)
        except CanonicalError:
            problems.append("non_canonical_record")
            break
        stored_hash = record.get("record_hash")
        if stored_hash != recomputed:
            problems.append("record_hash_mismatch")
        if stored_hash is None:
            problems.append("missing_record_hash")
            prev_hash = None
            continue
        prev_hash = stored_hash
        kind = record.get("kind")
        if kind == OPEN:
            if sealed_at is not None:
                problems.append("open_after_seal")
            opens += 1
            seen[stored_hash] = record
        elif kind == LABEL:
            if sealed_at is None:
                problems.append("label_before_seal")
            target = record.get("target_record")
            if target not in seen:
                problems.append("label_without_open")
            elif labels.get(target) is not None:
                problems.append("duplicate_label")
            else:
                labels[target] = record
        elif kind == SEAL:
            if sealed_at is not None:
                problems.append("double_seal")
            sealed_at = record["record_hash"]
            if record.get("open_count") != opens:
                problems.append("seal_count_mismatch")
        else:
            problems.append("unknown_record_kind")
    for target, label in labels.items():
        source = seen[target]
        if label["outcome_index"] != source["decision_index"] + source["horizon_steps"]:
            problems.append("label_horizon_mismatch")
        if label["available_index"] <= source["decision_index"]:
            problems.append("label_not_after_decision")
    return {
        "ok": not problems,
        "problems": tuple(problems),
        "records": len(records),
        "opens": opens,
        "labels": len(labels),
        "seal_id": sealed_at,
        "head_hash": prev_hash,
    }
