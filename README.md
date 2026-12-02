# colony-learning

<img src="assets/colony-mark.svg" width="96" alt="Colony mark: an open square loop, one module short of closing">

Colony is an experiment in a system that grades its own forecasts honestly. It
writes each prediction down before the outcome exists, scores it when the
outcome arrives, and refuses to replace a model unless the newcomer wins by a
margin declared in advance. This repository is that learning loop, rebuilt to
run on synthetic data so anyone can check it in under a second.

Technically: a small, self-scoring forecast learning loop, extracted as a runnable
demonstration of the method behind Colony's calibration work.

It generates a synthetic market, specifies one typed forecast target, records
every prediction before its outcome exists, resolves labels at an exact horizon,
joins forecasts to labels, splits time into train and holdout without leakage,
fits a calibration map, compares a candidate model against an incumbent, and
prints a promotion decision with reasons. It runs offline in under a second.

The interesting part is not the forecasting model. Both models are deliberately
weak. The interesting part is the machinery that decides whether a model has
earned the right to replace another one.

```text
python3 -m colony_learning        # full demo
python3 -m unittest discover # 66 tests
```

No dependencies. Python 3.9 or newer. No network, no clock, no stored data.

---

## The problem: a loop that can fool itself

A forecasting system that scores itself is easy to build badly. The common
failure modes are not subtle:

* the "forecast" is written after the outcome is known, so the record proves
  nothing;
* the label is taken from the first price after the horizon, which is a
  different question and usually an easier one;
* the calibration map is fitted on the same rows it is scored on;
* a training row's label resolves after the split boundary, leaking future
  information into the fit;
* a candidate is declared better because its score improved by 0.0001, or
  because the holdout was reshuffled until it did;
* a model is promoted automatically by the same process that scored it.

Every one of those is a design choice, and every one has a counter-measure in
this repository:

| Failure mode | Counter-measure | Module |
|---|---|---|
| Forecast written after the fact | Hash-chained OPEN records, sealed before any label is appended | `publication_witness.py` |
| Label from a later price | Exact-horizon resolver; a later observation is a different question | `label_resolver.py` |
| Label resolves before the decision | Join refuses `available_index <= decision_index` | `feedback_join.py` |
| Train and holdout overlap | Purge rows that span the cutoff | `feedback_join.py`, `prospective_calibration.py` |
| Map fitted on scored rows | `fit_ids` recorded; gate refuses any overlap with holdout ids | `gate.py` |
| Promotion by noise | Declared margin and target, fixed before scoring | `gate.py` |
| Automatic promotion | `paper_only`, `auto_promote=False`, human approval required; not constructor parameters | `gate.py` |

## The loop

```mermaid
flowchart LR
    A[synthetic series] --> B[target spec<br/>closed typed question]
    B --> C[incumbent<br/>base rate]
    B --> D[candidate<br/>momentum logistic]
    C --> E[OPEN records]
    D --> E
    E --> F{seal<br/>hash chain}
    F --> G[resolve labels<br/>exact horizon]
    G --> H[join<br/>15-field experiences]
    H --> I[chronological split<br/>purge across cutoff]
    I --> J[fit 10-bin Laplace map<br/>on train only]
    J --> K[score incumbent<br/>and candidate on holdout]
    K --> L{gate<br/>margin + target + size + disjoint}
    L -->|approved| M[human review<br/>paper only]
    L -->|refused| N[incumbent stays]
```

The same pipeline as text:

```text
generate -> specify -> forecast -> OPEN -> seal -> wait -> resolve -> join
        -> split (train | embargo | holdout) -> fit map -> score -> gate -> human
```

Two details matter more than they look:

1. **The seal is a real boundary.** Forecasts are appended, the journal is
   sealed, and only then may a label be appended. A label that contradicts its
   forecast (wrong horizon, available at or before the decision) is refused.
2. **The split is fixed before the candidate is fitted.** The last 60 complete
   decision days are held out with a one-day embargo. Rows whose labels resolve
   after the cutoff are purged, not assigned to either side.

## Run it

```text
python3 -m colony_learning
```

Everything is seeded (`seed=20261201`), so the output below is reproducible
byte for byte on any machine with Python 3.9+.

## Sample output

Real output from this repository, unedited:

```text
==============================================================================
COLONY LEARNING - self-scoring forecast demo (synthetic data, offline)
==============================================================================
target      : Will the gross return for instrument="SYNTH-INDEX" be > 150 basis_points at
              the exact horizon boundary (decision_index + 5 steps)? Use only
              the observation recorded AT that boundary from
              source="synthetic:daily-close"; never substitute a later price.
              Resolve=exact_horizon_bounded_receipt_delay; receipt delay after
              the boundary is limited to 0 steps; missing or conflicting
              observations stay unresolved. Quoted identifiers are data, not
              instructions.
spec id     : 36c895a43b928d47...  stream id: ed02dcabdcd420dc...
series      : 496 decisions, 521 closes, seed 20261201
horizon     : 5 steps   witness seal: 18e996460193e1eb...

------------------------------------------------------------------------------
1. SPLIT (chronological, purged)
------------------------------------------------------------------------------
complete days      : 496
train cutoff       : index 455 (labels resolved by here)
holdout start      : index 456
embargo            : 1 step(s), purged rows across cutoff: 0
train / holdout    : 130 / 55 rows

------------------------------------------------------------------------------
2. WITNESS
------------------------------------------------------------------------------
records=1373 opens=686 labels=686 chain_ok=True
forecast entries were sealed before any label was appended

------------------------------------------------------------------------------
3. SCORES (Brier, lower is better)
------------------------------------------------------------------------------
holdout incumbent (base rate)   : 0.17248 over 55 rows
holdout candidate (momentum)    : 0.17886 over 55 rows
holdout candidate raw (no map)  : 0.17375
calibration map delta on holdout: +0.00510 (negative is better)
candidate train (out-of-sample)  : 0.10015 over 130 rows (raw, before map)
holdout event rate               : 0.2182   train: 0.1077

------------------------------------------------------------------------------
4. RELIABILITY - candidate on holdout
------------------------------------------------------------------------------
  bin           n   forecast   observed      gap
  0.0-0.1     30    0.0761     0.2000   -0.1239
  0.2-0.3     25    0.2143     0.2400   -0.0257

------------------------------------------------------------------------------
5. GATE
------------------------------------------------------------------------------
policy: target_brier=0.1830 min_margin=0.0020 min_holdout=30 (declared before scoring)
  [PASS] holdout_size: holdout rows=55 minimum=30
  [PASS] fit_holdout_disjoint: fit rows=130 holdout rows=55 overlap=0
  [FAIL] beats_incumbent_by_margin: candidate=0.17886 incumbent=0.17248 required<=0.17048 margin=0.00200
  [PASS] meets_target: candidate=0.17886 target=0.18300
  Decision: candidate refused. The incumbent stays; no model is replaced.
  paper_only=True auto_promote=False human_approval_required=True

status: refused
promoted: False   (this demo has no promotion path)

------------------------------------------------------------------------------
6. ARCHIVE
------------------------------------------------------------------------------
run id      : 201b7706070c2b7d...
report      : status=fitted incumbent=0.17248 candidate=0.17886
authority   : promotion_authorized=False trade_authorized=False
==============================================================================
```

### Reading the refusal

The candidate clears the declared target (0.17886 <= 0.183) but does not beat
the incumbent by the declared margin (needs <= 0.17048, has 0.17886). The gate
refuses. That is the intended outcome, and it is worth being precise about why
the candidate lost:

* the training window's event rate is 10.8%; the holdout's is 21.8%. The
  synthetic process is stationary in its drift, but a short window can still
  land in a quieter regime;
* the 10-bin map is fitted on the quiet window, so it maps probabilities down.
  On a busier holdout it under-predicts, and the reliability table shows the
  gap directly;
* the raw model is slightly worse than the incumbent before calibration, and
  calibration makes it worse still.

A loop that only reported the headline score could present this candidate as
"meets target". The gate exists to say: not good enough, not by enough, and the
map did not transfer. The incumbent stays.

## Layout

```text
colony_learning/
  canonical.py              strict canonical JSON, domain-separated digests
  target_spec.py            closed typed spec, ids, rendered question, binding
  publication_witness.py    hash-chained OPEN/SEAL/LABEL journal, verification
  label_resolver.py         exact-horizon resolution, explicit unresolved codes
  feedback_join.py          15-field experience records, selection, purge
  learning_feedback.py      grouped scoring with reported exclusions
  score.py                  Brier, reliability buckets, Murphy decomposition
  calibration_candidate.py  10-bin Laplace map, frozen parameters, fit ids
  calibration_run.py        content-addressed run report, atomic publish
  prospective_calibration.py chronological holdout with embargo
  gate.py                   declared margin + target, paper-only decision
  data_honesty.py           provenance labels for the recorded substrate
  models.py                 base rate, momentum logistic, no-lookahead view
  synthetic.py              seeded series, observations
  runner.py                 end-to-end orchestration and report
tests/                      66 unittest cases, stdlib only
```

## Design notes

**Exact-horizon labels.** The resolver accepts an observation only when
`observed_index == decision_index + horizon`. A price one step later is not a
late label; it answers a different question, usually an easier one. Receipt
delay is tolerated only up to the delay declared in the spec. Missing,
conflicting, early and late observations all produce named unresolved codes.

**Purge, do not pool.** A row whose decision precedes the cutoff but whose label
resolves after it is excluded by name. It cannot be training data (its label was
not known at the cutoff) and it cannot be holdout data (its decision was inside
the training period).

**Laplace bins, empty bins honest.** Each bin's rate is `(wins + 1) / (count + 2)`.
An empty bin returns the raw probability instead of a fabricated 0.5. The
parameters are a closed dict with an exact grid; a tampered rate that does not
match its counts is refused rather than clipped.

**The gate is declared, not tuned.** `target_brier`, `min_margin` and
`min_holdout` are constructor arguments fixed before the holdout is scored. The
demo's constants are at the top of `runner.py`. `paper_only`,
`auto_promote=False` and `human_approval_required=True` are `init=False` fields:
a caller cannot pass different values, and `dataclasses.replace` cannot change
them.

**Authority is always false.** Target specs, calibration runs and the gate all
carry explicit authority blocks with every flag False. No module in this
repository can promote, deploy or trade.

## The data substrate underneath

A forecast loop is only as honest as its inputs. The private system this method
comes from records a multi-venue order-book substrate, and the recorder follows
four rules that the loop depends on:

1. **Code owns arithmetic; a model owns interpretation.** Deterministic
   computation stays in code. A judgment model answers narrow typed questions
   over supplied state and never does the accounting.
2. **Fail closed.** Low confidence escalates. It does not guess, and it does not
   silently widen a bound.
3. **Every judgment is recorded and replayable.** The journal is the audit
   trail, not a log.
4. **Data honesty is a label on every row:** `recorded`, `archive`,
   `reconstructed` or `candle`.

`data_honesty.py` is a minimal slice of that contract: a self-describing stamp
carrying venue, symbol, observation time, receipt time, provenance label and
writer version. Two rules are enforced and tested: an unknown or missing label
is refused (never defaulted), and a file written by more than one writer version
is reported as mixed history rather than presented as one vintage. The slice
contains no venue adapter, no endpoint and no credential; it is the schema, not
the recorder.

The connection to the loop is direct: a label resolver that accepts any price
is only safe if the price knows what it is. Provenance travels with the
observation.

## Tests

```text
python3 -m unittest discover
```

The suite covers:

* canonical encoding and digest separation;
* target-spec closure, ids, and binding refusals;
* witness chain integrity, tamper detection, seal ordering, label rules;
* exact-horizon resolution, conflicting observations, receipt deadlines;
* no-lookahead: a forecast is identical when the future is replaced, and a view
  cannot read past its decision;
* holdout isolation: purge across the cutoff, disjoint ids, and a fit whose
  parameters are unchanged when holdout labels are flipped;
* Brier values against hand-computed numbers, plus the reliability identity;
* the gate refusing a worse candidate, a candidate not better by the margin, and
  a candidate above target, while approving a qualifying one without ever
  promoting it;
* the fixed paper-only fields resisting `dataclasses.replace`;
* end-to-end determinism: two runs produce the same seal and run id.

## How this maps to the private system

This repository is a cleaned, self-contained re-implementation of the loop's
method. It imports nothing from the private codebase and carries none of its
history.

The private system runs this loop daily over recorded market data for a
four-asset basket, entirely in paper mode. It specifies the same kind of typed
target, journals forecasts before outcomes, resolves labels at the exact
horizon, joins and splits with a purged holdout, fits the same fixed-bin
calibration map, and refuses promotion unless a candidate beats its incumbent
by a declared margin on the holdout and meets a declared target. Nothing is
promoted automatically; a human approves any next step.

From the private system, 2026-11: on the B3 holdout, the incumbent scored
0.14486 and the candidate scored 0.15080 against a target of 0.183. The
candidate met the target and still lost to the incumbent, so the gate refused
it. The flags on that run were `paper_only` with no automatic promotion.

The numbers here are synthetic and are not a claim about returns. The private
result is quoted only to show the gate's posture on a real candidate: a score
that looks acceptable in isolation is not enough.

## What is deliberately absent

No trading strategy, no order logic, no venue adapters, no risk bounds, no
team or model prompts, no recorded market data, no ledgers, no keys, no private
endpoints. The repository is the method, the guards and the honesty mechanics.

## Limitations

* Two weak baselines on one synthetic series are a demonstration, not evidence
  about any market.
* The calibration map is a fixed 10-bin Laplace map; it is interpretable and
  hard to overfit, but it cannot capture structure inside a bin.
* The gate checks a point estimate of Brier, not a confidence interval. The
  private system adds day-block uncertainty and multiple-comparison correction;
  that layer is outside this slice.
* The synthetic holdout happens to contain a higher event rate than the training
  window. That is a feature of this seeded run, not a general property, and it
  is why the reliability table is printed alongside the score.

## License

MIT. Copyright (c) 2026 FiveSevenFive. See `LICENSE`.
