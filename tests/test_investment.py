"""Tests for the college investment model."""

import numpy as np

from auxiliary.investment import (
    DEFAULTS,
    break_even_tuition,
    earnings_paths,
    irr,
    monte_carlo_npv,
    npv,
)

G1, G2 = 0.085, -0.0023


def test_mincer_irr_equals_return():
    """Without tuition, with a flat profile and a very long horizon, the IRR of
    college equals exp(beta) - 1, the discrete-time version of Mincer's result."""
    params = {**DEFAULTS, "tuition": 0.0, "retire_age": 400}
    for beta in (0.05, 0.10):
        paths = earnings_paths(beta, 0.0, 0.0, params)
        assert abs(irr(paths["cash_flow"]) - (np.exp(beta) - 1)) < 1e-4


def test_npv_is_zero_at_break_even_tuition():
    """At the break-even tuition level the NPV of college is zero."""
    tuition = break_even_tuition(0.10, 0.05, G1, G2)
    paths = earnings_paths(0.10, G1, G2, {**DEFAULTS, "tuition": tuition})
    assert abs(npv(paths["cash_flow"], 0.05)) < 1e-6


def test_monte_carlo_matches_deterministic_model():
    """With no parameter uncertainty the simulation reproduces the model NPV."""
    sim = monte_carlo_npv(
        0.10, 0.0, G1, G2, n=3, rate_range=(0.05, 0.05), tuition_range=(5000, 5000)
    )
    paths = earnings_paths(0.10, G1, G2, {**DEFAULTS, "tuition": 5000})
    assert np.allclose(sim["npv"], npv(paths["cash_flow"], 0.05))
