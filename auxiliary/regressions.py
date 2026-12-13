"""Estimation helpers: OLS, 2SLS and formatted regression tables."""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from linearmodels.iv import IV2SLS, IVGMM


def fit_ols(df, y, x):
    """OLS with a constant and heteroskedasticity-robust (HC1) standard errors.

    Args:
        df (pd.DataFrame): Data, must contain the column 'const'.
        y (str): Dependent variable.
        x (list): Regressors (without the constant).

    Returns:
        statsmodels RegressionResults
    """
    data = df[[y, "const", *x]].dropna()
    return sm.OLS(data[y], data[["const", *x]]).fit(cov_type="HC1")


def fit_iv(df, y, exog, endog, instruments):
    """Two-stage least squares with heteroskedasticity-robust standard errors.

    Args:
        df (pd.DataFrame): Data, must contain the column 'const'.
        y (str): Dependent variable.
        exog (list): Exogenous regressors (without the constant).
        endog (list): Endogenous regressors.
        instruments (list): Excluded instruments.

    Returns:
        linearmodels IVResults
    """
    cols = [y, "const", *exog, *endog, *instruments]
    data = df[list(dict.fromkeys(cols))].dropna()
    return IV2SLS(data[y], data[["const", *exog]], data[endog], data[instruments]).fit(
        cov_type="robust"
    )


def _estimates(result):
    """Return coefficients, standard errors and p-values of either package."""
    se = result.std_errors if hasattr(result, "std_errors") else result.bse
    return result.params, se, result.pvalues


def _stars(p):
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""


def regression_table(models, variables, labels=None, extra_rows=None):
    """Combine several regressions into one publication-style table.

    Each variable gets a coefficient row (with significance stars) and a row
    with the standard error in parentheses.

    Args:
        models (dict): Column name -> fitted result (statsmodels or linearmodels).
        variables (list): Coefficients to report, in order.
        labels (dict): Optional variable -> display label.
        extra_rows (dict): Optional row name -> list of values, one per model.

    Returns:
        pd.DataFrame
    """
    labels = labels or {}
    rows = {}
    for var in variables:
        coef_row, se_row = [], []
        for result in models.values():
            params, se, pvalues = _estimates(result)
            if var in params.index:
                coef_row.append(f"{params[var]:.3f}{_stars(pvalues[var])}")
                se_row.append(f"({se[var]:.3f})")
            else:
                coef_row.append("")
                se_row.append("")
        name = labels.get(var, var)
        rows[name] = coef_row
        rows[f"{name} "] = se_row  # trailing space keeps the index unique
    rows["Observations"] = [f"{int(m.nobs):,}" for m in models.values()]
    for row, values in (extra_rows or {}).items():
        rows[row] = values
    table = pd.DataFrame(rows, index=list(models.keys())).T
    table.index.name = None
    return table


def describe_by_group(df, variables, group, labels=None):
    """Means by a binary group and the difference with its robust p-value.

    Args:
        df (pd.DataFrame): Data.
        variables (list): Variables to describe.
        group (str): Binary grouping variable.
        labels (dict): Optional variable -> display label.

    Returns:
        pd.DataFrame
    """
    labels = labels or {}
    rows = []
    for var in variables:
        res = fit_ols(df, var, [group])
        rows.append(
            {
                "Variable": labels.get(var, var),
                f"{group} = 0": df.loc[df[group] == 0, var].mean(),
                f"{group} = 1": df.loc[df[group] == 1, var].mean(),
                "Difference": res.params[group],
                "p-value": res.pvalues[group],
                "N": int(df[var].notna().sum()),
            }
        )
    return pd.DataFrame(rows).set_index("Variable").round(3)


def balance_table(df, outcomes, instrument, control_sets, labels=None):
    """Regress pre-determined characteristics on the instrument.

    Args:
        df (pd.DataFrame): Data.
        outcomes (list): Characteristics that should not depend on the instrument.
        instrument (str): Instrument.
        control_sets (dict): Column name -> list of controls.
        labels (dict): Optional variable -> display label.

    Returns:
        pd.DataFrame: Coefficient on the instrument, standard error, p-value.
    """
    labels = labels or {}
    table = {}
    for name, controls in control_sets.items():
        coefs, ses, pvals = [], [], []
        for var in outcomes:
            res = fit_ols(df, var, [instrument, *controls])
            coefs.append(res.params[instrument])
            ses.append(res.bse[instrument])
            pvals.append(res.pvalues[instrument])
        table[(name, "Coef.")] = coefs
        table[(name, "Std. err.")] = ses
        table[(name, "p-value")] = pvals
    index = [labels.get(v, v) for v in outcomes]
    return pd.DataFrame(table, index=index).round(3)


def first_stage_f(result, endog="educ"):
    """Partial F-statistic of the excluded instruments in the first stage.

    With robust covariance, ``linearmodels`` reports a Wald statistic that is
    chi-squared with q degrees of freedom (q = number of excluded instruments).
    Dividing by q gives the corresponding F-statistic.
    """
    n_instruments = result.model.instruments.shape[1]
    return result.first_stage.diagnostics.loc[endog, "f.stat"] / n_instruments


def sanderson_windmeijer_f(df, endog, instruments, exog):
    """Sanderson-Windmeijer conditional first-stage F-statistics.

    With several endogenous regressors, the usual first-stage F-statistics can
    be large even if the instruments cannot separate the endogenous variables.
    For each endogenous variable j, the SW statistic (Sanderson & Windmeijer,
    2016) regresses j on the other endogenous variables by 2SLS, and tests
    whether the instruments explain the residual. The Wald statistic is divided
    by L - K + 1 (instruments minus endogenous variables plus one). A robust
    covariance matrix is used.

    Args:
        df (pd.DataFrame): Data, must contain the column 'const'.
        endog (list): Endogenous regressors.
        instruments (list): Excluded instruments.
        exog (list): Exogenous regressors (without the constant).

    Returns:
        pd.Series: Conditional F-statistic for each endogenous variable.
    """
    cols = list(dict.fromkeys(["const", *exog, *endog, *instruments]))
    data = df[cols].dropna().copy()
    dof = len(instruments) - len(endog) + 1
    stats = {}
    for var in endog:
        others = [e for e in endog if e != var]
        auxiliary_iv = fit_iv(data, var, exog, others, instruments)
        data["_resid"] = auxiliary_iv.resids
        res = fit_ols(data, "_resid", [*instruments, *exog])
        wald = res.wald_test(", ".join(f"{z} = 0" for z in instruments), scalar=True)
        stats[var] = float(wald.statistic) / dof
    return pd.Series(stats, name="Sanderson-Windmeijer F")


def first_stage_by_group(df, group, instrument, controls, endog="educ"):
    """Effect of the instrument on schooling estimated separately by group.

    Args:
        df (pd.DataFrame): Data.
        group (str): Categorical grouping variable.
        instrument (str): Instrument.
        controls (list): Control variables.
        endog (str): Endogenous variable (dependent variable of the first stage).

    Returns:
        pd.DataFrame: Coefficient, standard error, 95% CI and N by group.
    """
    rows = []
    for name, sub in df.groupby(group, observed=True):
        res = fit_ols(sub, endog, [instrument, *controls])
        coef, se = res.params[instrument], res.bse[instrument]
        rows.append(
            {
                "Group": name,
                "Coef.": coef,
                "Std. err.": se,
                "CI lower": coef - 1.96 * se,
                "CI upper": coef + 1.96 * se,
                "N": int(res.nobs),
            }
        )
    return pd.DataFrame(rows).set_index("Group").round(3)


def anderson_rubin_ci(df, y, endog, instrument, exog, grid, alpha=0.05):
    """Weak-instrument robust Anderson-Rubin confidence set (one instrument).

    For each candidate value b, regress y - b * endog on the instrument and the
    exogenous regressors; b is in the confidence set if the instrument is not
    significant at level alpha.

    Args:
        df (pd.DataFrame): Data.
        y (str): Dependent variable.
        endog (str): Endogenous regressor.
        instrument (str): Single excluded instrument.
        exog (list): Exogenous regressors.
        grid (np.ndarray): Candidate values of the coefficient.
        alpha (float): Significance level.

    Returns:
        tuple: Smallest and largest accepted value (np.nan if none accepted).
    """
    data = df[[y, endog, instrument, "const", *exog]].dropna()
    accepted = []
    for b in grid:
        data["_y"] = data[y] - b * data[endog]
        res = fit_ols(data, "_y", [instrument, *exog])
        if res.pvalues[instrument] > alpha:
            accepted.append(b)
    if not accepted:
        return np.nan, np.nan
    return min(accepted), max(accepted)


def color_pvalues(value):
    """Color p-values in styled tables (use with ``Styler.map``)."""
    if not isinstance(value, float):
        return ""
    if value < 0.01:
        return "color: darkorange"
    if value < 0.05:
        return "color: red"
    if value < 0.1:
        return "color: magenta"
    return ""


def fit_iv_gmm(df, y, exog, endog, instruments):
    """Efficient two-step GMM IV estimator with robust weighting.

    Used for Hansen's J test of over-identifying restrictions, which, unlike
    the classical Sargan test, is valid under heteroskedasticity.
    """
    cols = [y, "const", *exog, *endog, *instruments]
    data = df[list(dict.fromkeys(cols))].dropna()
    return IVGMM(data[y], data[["const", *exog]], data[endog], data[instruments]).fit(
        cov_type="robust"
    )
