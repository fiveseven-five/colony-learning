"""colony-learning: a small, self-scoring forecast learning loop.

The package is intentionally modular along the same boundaries as a production
loop: target specification, publication witness, label resolution, feedback
join, calibration candidate, prospective evaluation, and the promotion gate.
Nothing here talks to a network, a clock, or a private repository.
"""

__version__ = "0.1.0"

__all__ = [
    "canonical",
    "target_spec",
    "publication_witness",
    "label_resolver",
    "feedback_join",
    "learning_feedback",
    "score",
    "calibration_candidate",
    "calibration_run",
    "data_honesty",
    "prospective_calibration",
    "gate",
    "models",
    "synthetic",
    "runner",
]
