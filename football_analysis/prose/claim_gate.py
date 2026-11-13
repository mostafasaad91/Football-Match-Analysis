"""One place to ask "is this gap big enough to make a claim about it".

The tactical article asserts things like "decisive", "dominant" or "a real
weapon" when one side's number clears the other's by some margin. Tier-1's
review (``Article sentences only claim what their gates test``) found nine
sentences whose wording did not match the condition guarding it, because each
check was written inline, next to the sentence it guarded, and tuned to the
match that exposed the bug. The fix stayed inline too, so the next sentence
that needs "is A clearly ahead of B" will write its own ad hoc comparison
again, with its own chance of the same class of mistake.

``claim_gate`` is that comparison, written once. It answers only the
two-sided question — does ``value_a`` lead ``value_b`` by enough to say so —
not whether a sentence is well-formed or a single value clears some fixed
bucket (``ppda <= 8``, ``possession_share >= 58``): those are category
thresholds on one number, not a claim about one side beating another, and
are left where they are.
"""

from __future__ import annotations

__all__ = ["claim_gate"]


def claim_gate(
    value_a,
    value_b,
    *,
    margin: float = 0.0,
    ratio: float | None = None,
) -> bool:
    """True when ``value_a`` leads ``value_b`` by enough to assert a claim.

    ``margin`` requires an absolute gap (``value_a - value_b >= margin``);
    ``ratio`` requires a multiplicative one (``value_a >= value_b * ratio``).
    Pass both to require both at once. Neither is symmetric: callers pass
    the value expected to be ahead as ``value_a`` (as the duplicated
    ``better.xg - other.xg >= 0.6`` checks already did, and as
    ``_draw_verdict``'s ``top``/``better`` — the ``max()`` of each metric —
    already guarantee).

    A value that cannot be read as a number (``None``, ``"n/a"``, a missing
    column) answers False: an unreadable number cannot back a claim, so the
    sentence falls back to the hedged wording rather than asserting one.
    """
    try:
        a = float(value_a)
        b = float(value_b)
    except (TypeError, ValueError):
        return False
    if margin and not (a - b >= margin):
        return False
    if ratio is not None and not (a >= b * ratio):
        return False
    return True
