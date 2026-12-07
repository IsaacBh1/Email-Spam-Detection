"""Unsupervised spam-clustering module for the Email Spam Detection project.

Built as a self-contained counterpart to the supervised Naive Bayes pipeline
at the repository root, leaving all original supervised files untouched.
"""

from __future__ import annotations

__all__ = ["load_unsupervised_model", "predict_email"]


def __getattr__(name: str):
    if name in __all__:
        from unsupervised import predict

        return getattr(predict, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
