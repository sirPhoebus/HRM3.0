"""ARC evaluation and submission utilities.
All configuration is driven via app.config globals.
"""
from .arc_eval import evaluate_arc
from .arc_submit import generate_arc_submission

__all__ = [
    "evaluate_arc",
    "generate_arc_submission",
]
