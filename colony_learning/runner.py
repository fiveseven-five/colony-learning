"""End-to-end demo: generate, forecast, witness, resolve, score, gate.

Run ``python3 -m colony_learning`` from the repository root. The whole loop finishes
in a few seconds and touches nothing outside a temporary directory.
"""

from __future__ import annotations

import tempfile
import textwrap

from . import calibration_candidate as candidate
from . import calibration_run
from .feedback_join import build_experience, join_records
from .gate import GatePolicy, decide
from .label_resolver import RESOLVED, resolve_label
from .learning_feedback import summarize
from .models import MomentumLogistic, base_rate_probability, momentum_feature
from .prospective_calibration import evaluate, plan_split
from .publication_witness import Journal
from .score import base_rate, brier, reliability
from .synthetic import generate_market
from .target_spec import make_spec, prepare_target_spec

__all__ = ["run_demo", "DemoResult"]

SEED = 20261201
STEPS = 520
HORIZON = 5
WINDOW = 20
INCUMBENT = "base-rate"
CANDIDATE = "momentum-logistic"
TRAIN_FRACTION = 0.6
HOLDOUT_STEPS = 60
EMBARGO_STEPS = 1
TARGET_BRIER = 0.1830
THRESHOLD_BPS = 150
DRIFT_PERSISTENCE = 0.96
DRIFT_NOISE = 0.0006
RETURN_NOISE = 0.009
MIN_MARGIN = 0.0020
MIN_HOLDOUT = 30


class DemoResult(dict):
    """Plain dict subclass so callers can also use attribute access."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None


def _hr(char="-", width=78):
    return char * width


def _rate(pairs):
    return base_rate(pairs)


def _p(value):
    return "n/a" if value is None else "{:.5f}".format(value)


def run_demo(*, verbose=True):
    market = generate_market(
        seed=SEED,
        steps=STEPS,
        drift_persistence=DRIFT_PERSISTENCE,
        drift_noise=DRIFT_NOISE,
        return_noise=RETURN_NOISE,
    )
    spec_report = prepare_target_spec(
        make_spec(
            instrument="SYNTH-INDEX",
            horizon_steps=HORIZON,
            threshold_value=THRESHOLD_BPS,
            threshold_scale="basis_points",
        )
    )
    spec = spec_report["spec"]
    observations = market.observations()
    last_index = market.last_index

    first_decision = WINDOW
    decisions = list(range(first_decision, last_index - HORIZON + 1))

    # ---- 1. Resolve outcomes for every decision (time passes forward) ----
    resolutions = {}
    for decision_index in decisions:
        resolutions[decision_index] = resolve_label(
            spec_report=spec_report,
            decision_index=decision_index,
            decision_price=float(market.closes[decision_index]),
            observations=observations,
            as_of_index=last_index,
        )

    # ---- 2. Fix the split from complete days only ----
    proto = []
    for decision_index in decisions:
        resolution = resolutions[decision_index]
        if resolution.status != RESOLVED:
            continue
        for model_id in (INCUMBENT, CANDIDATE):
            proto.append(
                build_experience(
                    experience_id="proto|{}|{}".format(model_id, decision_index),
                    target_spec_id=spec_report["target_spec_id"],
                    stream_id=spec_report["stream_id"],
                    model_id=model_id,
                    environment_id=spec["environment_id"],
                    policy_version=spec["policy_version"],
                    instrument=spec["instrument"],
                    source=spec["source_ref"],
                    profile_id="demo",
                    decision_index=decision_index,
                    horizon_end_index=resolution.outcome_index,
                    outcome_available_index=resolution.available_index,
                    forecast_probability=0.5,
                    outcome_positive=resolution.outcome,
                )
            )
    plan = plan_split(
        proto,
        as_of_index=last_index,
        holdout_steps=HOLDOUT_STEPS,
        embargo_steps=EMBARGO_STEPS,
    )
    if plan["status"] != "planned":
        raise RuntimeError("demo split failed: " + plan["reason"])
    train_cutoff = plan["train_cutoff"]
    holdout_start = plan["holdout_start"]

    # ---- 3. Incumbent: expanding Laplace base rate, honest at each index ----
    resolved_pairs = [
        (resolutions[index].available_index, resolutions[index].outcome)
        for index in decisions
        if resolutions[index].status == RESOLVED
    ]
    incumbent_probability = {}
    for decision_index in decisions:
        known = [outcome for available, outcome in resolved_pairs if available <= decision_index]
        incumbent_probability[decision_index] = base_rate_probability(known)

    # ---- 4. Fit the candidate inside the training window only ----
    train_decisions = [
        index
        for index in decisions
        if resolutions[index].status == RESOLVED
        and resolutions[index].available_index <= train_cutoff
    ]
    holdout_decisions = [
        index for index in decisions if index >= holdout_start and resolutions[index].status == RESOLVED
    ]
    if len(train_decisions) < candidate.MIN_TRAIN_SAMPLES or len(holdout_decisions) < MIN_HOLDOUT:
        raise RuntimeError("demo sample too small")

    def features_for(index):
        return momentum_feature(market.view(index), WINDOW)

    # Inside train: an early block fits the logistic model, a later block
    # supplies out-of-sample predictions on which the bin map is fitted. The
    # map never sees a holdout row, and no row is used twice.
    fit_count = int(len(train_decisions) * 0.7)
    fit_part = train_decisions[:fit_count]
    calibration_part = train_decisions[fit_count:]
    model_train = MomentumLogistic(window=WINDOW).fit(
        [features_for(index) for index in fit_part],
        [resolutions[index].outcome for index in fit_part],
    )
    train_records = [
        build_experience(
            experience_id="train|{}".format(index),
            target_spec_id=spec_report["target_spec_id"],
            stream_id=spec_report["stream_id"],
            model_id=CANDIDATE,
            environment_id=spec["environment_id"],
            policy_version=spec["policy_version"],
            instrument=spec["instrument"],
            source=spec["source_ref"],
            profile_id="demo",
            decision_index=index,
            horizon_end_index=resolutions[index].outcome_index,
            outcome_available_index=resolutions[index].available_index,
            forecast_probability=model_train.predict_feature(features_for(index)),
            outcome_positive=resolutions[index].outcome,
        )
        for index in calibration_part
    ]
    calibration_params = candidate.fit_bin_map(train_records)
    train_pairs = [
        (record["forecast_probability"], record["outcome_positive"]) for record in train_records
    ]

    # Refit on the whole training window for the holdout forecasts.
    model = MomentumLogistic(window=WINDOW).fit(
        [features_for(index) for index in train_decisions],
        [resolutions[index].outcome for index in train_decisions],
    )

    # ---- 5. Candidate forecasts for the holdout, then journal everything ----
    journal = Journal(stream_id=spec_report["stream_id"])
    entry_ids = {}
    for decision_index in decisions:
        entry_id = journal.append_open(
            model_id=INCUMBENT,
            decision_index=decision_index,
            horizon_steps=HORIZON,
            probability=float(incumbent_probability[decision_index]),
            target_spec_id=spec_report["target_spec_id"],
        )
        entry_ids[(INCUMBENT, decision_index)] = entry_id
    candidate_probability = {}
    for decision_index in calibration_part:
        raw = model_train.predict_feature(features_for(decision_index))
        candidate_probability[decision_index] = raw
        entry_ids[(CANDIDATE, decision_index)] = journal.append_open(
            model_id=CANDIDATE,
            decision_index=decision_index,
            horizon_steps=HORIZON,
            probability=float(raw),
            target_spec_id=spec_report["target_spec_id"],
        )
    for decision_index in holdout_decisions:
        # The witness records the model's RAW probability. The calibration map
        # is a scoring transform fitted on train, not a second forecast.
        raw = model.predict_feature(features_for(decision_index))
        candidate_probability[decision_index] = raw
        entry_ids[(CANDIDATE, decision_index)] = journal.append_open(
            model_id=CANDIDATE,
            decision_index=decision_index,
            horizon_steps=HORIZON,
            probability=float(raw),
            target_spec_id=spec_report["target_spec_id"],
        )
    seal_id = journal.seal()

    # ---- 6. Labels arrive only after the seal ----
    for (model_id, decision_index), entry_id in entry_ids.items():
        resolution = resolutions[decision_index]
        journal.append_label(
            record_id=entry_id,
            outcome=resolution.outcome,
            outcome_index=resolution.outcome_index,
            available_index=resolution.available_index,
        )
    witness_report = journal.verify()

    joined = join_records(
        journal=journal,
        spec_report=spec_report,
        environment_id=spec["environment_id"],
        policy_version=spec["policy_version"],
        source=spec["source_ref"],
        profile_id="demo",
    )
    records = joined["records"]

    # ---- 7. Score and compare on the declared holdout ----
    prospective = evaluate(
        plan,
        records,
        candidate_model_id=CANDIDATE,
        incumbent_model_id=INCUMBENT,
    )
    if prospective["status"] != "fitted":
        raise RuntimeError("prospective evaluation failed: " + prospective["reason"])
    fit = prospective["candidate"]

    inc_holdout = [
        (record["forecast_probability"], record["outcome_positive"])
        for record in records
        if record["model_id"] == INCUMBENT
        and record["decision_index"] >= holdout_start
        and record["outcome_available_index"] <= plan["last_day"]
    ]
    incumbent_holdout_brier = brier(inc_holdout)
    candidate_holdout_pairs = [
        (
            candidate.calibrated_probability(fit["params"], record["forecast_probability"]),
            record["outcome_positive"],
        )
        for record in records
        if record["model_id"] == CANDIDATE
        and record["decision_index"] >= holdout_start
        and record["outcome_available_index"] <= plan["last_day"]
    ]
    if abs(incumbent_holdout_brier - prospective["incumbent_brier"]) > 1e-12:
        raise RuntimeError("incumbent score disagrees with the prospective report")

    policy = GatePolicy(
        target_brier=TARGET_BRIER,
        min_margin=MIN_MARGIN,
        min_holdout=MIN_HOLDOUT,
        declared_context="declared in demo constants before scoring",
    )
    decision = decide(
        candidate_brier=fit["calibrated_brier"],
        incumbent_brier=prospective["incumbent_brier"],
        holdout_samples=prospective["holdout_samples"],
        policy=policy,
        fit_ids=fit["fit_ids"],
        holdout_ids=fit["holdout_ids"],
        target_spec_id=spec_report["target_spec_id"],
    )

    report = calibration_run.build_report(
        prospective=prospective,
        policy_version=spec["policy_version"],
        code_revision="demo",
        preregistration_id=spec_report["target_spec_id"],
        target_spec_id=spec_report["target_spec_id"],
    )
    with tempfile.TemporaryDirectory() as root:
        path = calibration_run.publish(root, report)
        archived_id = calibration_run.read(root, report["run_id"])["run_id"]
        if archived_id != report["run_id"] or not path.exists():
            raise RuntimeError("run archive readback failed")

    train_summary = summarize(records, as_of_index=plan["last_day"])
    if not train_summary["groups"]:
        raise RuntimeError("summarizer returned no groups")
    holdout_groups = {}
    for model_id, pairs in (
        (INCUMBENT, inc_holdout),
        (CANDIDATE, candidate_holdout_pairs),
    ):
        holdout_groups[model_id] = {"samples": len(pairs), "brier": brier(pairs)}
    if abs(holdout_groups[CANDIDATE]["brier"] - fit["calibrated_brier"]) > 1e-12:
        raise RuntimeError("calibrated holdout score disagrees with the candidate fit")

    result = DemoResult(
        spec=spec,
        spec_report=spec_report,
        market=market,
        decisions=len(decisions),
        resolutions=resolutions,
        plan=plan,
        journal=journal,
        witness=witness_report,
        records=records,
        prospective=prospective,
        candidate_fit=fit,
        incumbent_holdout_brier=incumbent_holdout_brier,
        candidate_holdout_pairs=candidate_holdout_pairs,
        gate=decision,
        run=report,
        train_summary=train_summary,
        holdout_groups=holdout_groups,
        train_pairs=train_pairs,
        train_pairs_count=len(train_pairs),
        seal_id=seal_id,
    )

    if verbose:
        _print_report(result, train_pairs=train_pairs)
    return result


def _print_report(result, *, train_pairs):
    spec = result.spec
    spec_report = result.spec_report
    plan = result.plan
    fit = result.candidate_fit
    decision = result.gate
    print(_hr("="))
    print("COLONY LEARNING - self-scoring forecast demo (synthetic data, offline)")
    print(_hr("="))
    print("target      : " + textwrap.fill(
        spec_report["target_definition"], 78, subsequent_indent="              "))
    print("spec id     : {}...  stream id: {}...".format(
        spec_report["target_spec_id"][:16], spec_report["stream_id"][:16]))
    print("series      : {} decisions, {} closes, seed {}".format(
        result.decisions, len(result.market.closes), SEED))
    print("horizon     : {} steps   witness seal: {}...".format(HORIZON, result.seal_id[:16]))
    print()

    print(_hr())
    print("1. SPLIT (chronological, purged)")
    print(_hr())
    print("complete days      : {}".format(plan["complete_days"]))
    print("train cutoff       : index {} (labels resolved by here)".format(plan["train_cutoff"]))
    print("holdout start      : index {}".format(plan["holdout_start"]))
    print("embargo            : {} step(s), purged rows across cutoff: {}".format(
        plan["embargo_steps"], result.prospective["purged"]))
    print("train / holdout    : {} / {} rows".format(
        result.prospective["train_samples"], result.prospective["holdout_samples"]))
    print()

    print(_hr())
    print("2. WITNESS")
    print(_hr())
    witness = result.witness
    print("records={} opens={} labels={} chain_ok={}".format(
        witness["records"], witness["opens"], witness["labels"], witness["ok"]))
    print("forecast entries were sealed before any label was appended")
    print()

    print(_hr())
    print("3. SCORES (Brier, lower is better)")
    print(_hr())
    inc = result.holdout_groups["base-rate"]
    can = result.holdout_groups["momentum-logistic"]
    print("holdout incumbent (base rate)   : {} over {} rows".format(_p(inc["brier"]), inc["samples"]))
    print("holdout candidate (momentum)    : {} over {} rows".format(_p(can["brier"]), can["samples"]))
    print("holdout candidate raw (no map)  : {}".format(_p(fit["raw_brier"])))
    print("calibration map delta on holdout: {:+0.5f} (negative is better)".format(fit["calibration_delta"]))
    print("candidate train (out-of-sample)  : {} over {} rows (raw, before map)".format(
        _p(brier(train_pairs)), len(train_pairs)))
    print("holdout event rate               : {:.4f}   train: {:.4f}".format(
        _rate(result.candidate_holdout_pairs), _rate(train_pairs)))
    print()

    print(_hr())
    print("4. RELIABILITY - candidate on holdout")
    print(_hr())
    print("  bin           n   forecast   observed      gap")
    for row in reliability(result.candidate_holdout_pairs):
        print("  {:.1f}-{:.1f}  {:5d}    {:0.4f}     {:0.4f}   {:+0.4f}".format(
            row["lower"], row["upper"], row["count"],
            row["mean_forecast"], row["observed"], row["gap"]))
    print()

    print(_hr())
    print("5. GATE")
    print(_hr())
    print("policy: target_brier={:.4f} min_margin={:.4f} min_holdout={} ({})".format(
        TARGET_BRIER, MIN_MARGIN, MIN_HOLDOUT, "declared before scoring"))
    for line in decision.lines():
        print("  " + line)
    print()
    print("status: {}".format(decision.status))
    print("promoted: False   (this demo has no promotion path)")
    print()

    print(_hr())
    print("6. ARCHIVE")
    print(_hr())
    print("run id      : {}...".format(result.run["run_id"][:16]))
    print("report      : status={} incumbent={} candidate={}".format(
        result.run["status"],
        _p(result.run["metrics"]["incumbent_brier"]),
        _p(result.run["metrics"]["candidate_brier"])))
    print("authority   : promotion_authorized={} trade_authorized={}".format(
        result.run["authority"]["promotion_authorized"],
        result.run["authority"]["trade_authorized"]))
    print(_hr("="))
