"""Smoke tests for the auxiliary modules."""

import numpy as np

from auxiliary.data import CONTROLS, load_card
from auxiliary.regressions import anderson_rubin_ci, fit_iv, fit_ols


def test_load_card():
    """The data loads with the expected sample size and constructed variables."""
    df = load_card()
    assert len(df) == 3010
    for col in ["const", "agesq", "fatheduc_f", "motheduc_miss", "pared_quartile"]:
        assert col in df.columns
    assert df["fatheduc_f"].notna().all()


def test_ols_and_iv_replicate_card():
    """Baseline OLS and IV estimates match the published values (0.075, 0.132)."""
    df = load_card()
    ols = fit_ols(df, "lwage", ["educ", "exper", "expersq", *CONTROLS])
    iv = fit_iv(df, "lwage", ["exper", "expersq", *CONTROLS], ["educ"], ["nearc4"])
    assert abs(ols.params["educ"] - 0.075) < 0.001
    assert abs(iv.params["educ"] - 0.132) < 0.001


def test_anderson_rubin_contains_iv_estimate():
    """The AR confidence set contains the 2SLS point estimate."""
    df = load_card()
    exog = ["exper", "expersq", *CONTROLS]
    lower, upper = anderson_rubin_ci(
        df, "lwage", "educ", "nearc4", exog, np.linspace(0, 0.3, 31)
    )
    assert lower <= 0.13 <= upper
