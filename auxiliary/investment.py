"""A simple human-capital investment model of the college decision.

A person aged ``start_age`` chooses between

* working immediately with high-school earnings until ``retire_age``, or
* attending college for ``college_years`` (paying tuition, earning nothing) and
  then working with college earnings until ``retire_age``.

Following the Mincer equation, a college graduate with x years of experience
earns ``exp(college_years * beta)`` times what a high-school graduate with x
years of experience earns. ``beta`` is the estimated return to one year of
schooling. All amounts are in constant (real) dollars.
"""

import numpy as np
import pandas as pd
from scipy.optimize import brentq

DEFAULTS = {
    "start_age": 18,
    "college_years": 4,
    "retire_age": 65,
    # BLS (2025): median usual weekly earnings of full-time workers aged 25+
    # with a high-school diploma, $966 x 52 weeks.
    "hs_mean_earnings": 966 * 52,
    # College Board (2026-27): published in-state tuition and fees, public
    # four-year institutions.
    "tuition": 12_290,
}

TUITION_SCENARIOS = {
    "Public in-state, net price": 1_920,
    "Public in-state, published": 12_290,
    "Private nonprofit, net price": 17_280,
    "Public out-of-state, published": 32_730,
    "Private nonprofit, published": 46_350,
}


def log_experience_profile(experience, g1, g2):
    """Concave log-earnings profile, held flat after its peak.

    The quadratic is estimated on men aged 24-34, so it carries no information
    about late-career earnings. Extrapolating it would imply that earnings
    fall steeply after the peak; instead earnings stay at their peak level.
    """
    experience = np.asarray(experience, dtype=float)
    peak = -g1 / (2 * g2) if g2 < 0 else np.inf
    x = np.minimum(experience, peak)
    return g1 * x + g2 * x**2


def calibrate_base_earnings(g1, g2, params=DEFAULTS, ages=(25, 65)):
    """Entry-level high-school earnings that reproduce the BLS median.

    The base level is chosen so that average high-school earnings over ages
    25-64 (the BLS population) equal ``hs_mean_earnings``.
    """
    age = np.arange(*ages)
    profile = np.exp(log_experience_profile(age - params["start_age"], g1, g2))
    return params["hs_mean_earnings"] / profile.mean()


def earnings_paths(beta, g1, g2, params=DEFAULTS):
    """Annual earnings with and without college and the incremental cash flow.

    Args:
        beta (float): Return to one year of schooling (log points).
        g1, g2 (float): Experience and experience-squared coefficients.
        params (dict): Model parameters (see ``DEFAULTS``).

    Returns:
        pd.DataFrame: Indexed by age with columns 'high_school', 'college',
        'tuition' and 'cash_flow' (college - high school - tuition).
    """
    start, years = params["start_age"], params["college_years"]
    age = np.arange(start, params["retire_age"])
    base = calibrate_base_earnings(g1, g2, params)

    high_school = base * np.exp(log_experience_profile(age - start, g1, g2))
    in_college = age < start + years
    college = np.where(
        in_college,
        0.0,
        base
        * np.exp(years * beta)
        * np.exp(log_experience_profile(age - start - years, g1, g2)),
    )
    tuition = np.where(in_college, params["tuition"], 0.0)
    return pd.DataFrame(
        {
            "high_school": high_school,
            "college": college,
            "tuition": tuition,
            "cash_flow": college - high_school - tuition,
        },
        index=pd.Index(age, name="age"),
    )


def npv(cash_flows, rate):
    """Net present value at the start age (first cash flow is undiscounted)."""
    t = np.arange(len(cash_flows))
    return float(np.sum(np.asarray(cash_flows) / (1 + rate) ** t))


def irr(cash_flows):
    """Internal rate of return (np.nan if the NPV does not change sign)."""
    low, high = -0.5, 1.0
    if np.sign(npv(cash_flows, low)) == np.sign(npv(cash_flows, high)):
        return np.nan
    return brentq(lambda r: npv(cash_flows, r), low, high)


def discounted_payback_age(paths, rate):
    """First age at which the cumulative discounted cash flow turns positive."""
    t = np.arange(len(paths))
    cumulative = np.cumsum(paths["cash_flow"].to_numpy() / (1 + rate) ** t)
    positive = np.where(cumulative >= 0)[0]
    return int(paths.index[positive[0]]) if len(positive) else np.nan


def cumulative_discounted_cash_flow(paths, rate):
    """Cumulative discounted incremental cash flow by age."""
    t = np.arange(len(paths))
    return pd.Series(
        np.cumsum(paths["cash_flow"].to_numpy() / (1 + rate) ** t),
        index=paths.index,
    )


def investment_summary(betas, g1, g2, rate, params=DEFAULTS):
    """Key investment metrics for several estimates of the return to schooling.

    Args:
        betas (dict): Name -> return to one year of schooling.
        g1, g2 (float): Experience profile coefficients.
        rate (float): Real discount rate.
        params (dict): Model parameters.

    Returns:
        pd.DataFrame: One row per estimate.
    """
    rows = []
    years = params["college_years"]
    for name, beta in betas.items():
        paths = earnings_paths(beta, g1, g2, params)
        t = np.arange(len(paths))
        discount = (1 + rate) ** t
        in_college = paths["college"] == 0
        forgone = paths["high_school"].where(in_college, 0)
        gains = (paths["college"] - paths["high_school"]).where(~in_college, 0)
        rows.append(
            {
                "Estimate": name,
                "Return per year (beta)": beta,
                "College / HS earnings ratio": np.exp(years * beta),
                "PV tuition": (paths["tuition"] / discount).sum(),
                "PV forgone earnings": (forgone / discount).sum(),
                "PV earnings gain": (gains / discount).sum(),
                "NPV": npv(paths["cash_flow"], rate),
                "IRR": irr(paths["cash_flow"]),
                "Discounted payback age": discounted_payback_age(paths, rate),
            }
        )
    return pd.DataFrame(rows).set_index("Estimate")


def opportunity_cost_table(beta, g1, g2, rate, scenarios, params=DEFAULTS):
    """Tuition and forgone earnings during college, undiscounted and in PV."""
    rows = []
    for name, tuition in scenarios.items():
        paths = earnings_paths(beta, g1, g2, {**params, "tuition": tuition})
        school = paths[paths["college"] == 0]
        discount = (1 + rate) ** np.arange(len(school))
        forgone = school["high_school"].sum()
        rows.append(
            {
                "Tuition scenario": name,
                "Annual tuition": tuition,
                "Total tuition": school["tuition"].sum(),
                "Total forgone earnings": forgone,
                "Total cost": school["tuition"].sum() + forgone,
                "PV of total cost": (
                    (school["tuition"] + school["high_school"]) / discount
                ).sum(),
                "Forgone earnings share": forgone / (forgone + school["tuition"].sum()),
            }
        )
    return pd.DataFrame(rows).set_index("Tuition scenario")


def npv_grid(betas, rates, g1, g2, params=DEFAULTS):
    """NPV for every combination of return to schooling and discount rate."""
    grid = {
        rate: [npv(earnings_paths(b, g1, g2, params)["cash_flow"], rate) for b in betas]
        for rate in rates
    }
    return pd.DataFrame(grid, index=pd.Index(betas, name="beta"))


def break_even_tuition(beta, rate, g1, g2, params=DEFAULTS):
    """Annual tuition at which the NPV of college is exactly zero.

    The NPV is linear in tuition, so the break-even level is the NPV without
    tuition divided by the present value of one dollar of tuition per year.
    """
    paths = earnings_paths(beta, g1, g2, {**params, "tuition": 0.0})
    annuity = sum((1 + rate) ** -t for t in range(params["college_years"]))
    return npv(paths["cash_flow"], rate) / annuity


def monte_carlo_npv(
    beta_mean,
    beta_se,
    g1,
    g2,
    n=10_000,
    rate_range=(0.03, 0.07),
    tuition_range=(1_920, 12_290),
    params=DEFAULTS,
    seed=481,
):
    """Simulate the NPV of college under parameter uncertainty.

    * beta is drawn from its estimated sampling distribution, Normal(mean, se);
    * the real discount rate is uniform on ``rate_range``;
    * annual tuition is uniform between the net and the published price.

    The NPV is linear in tuition and does not depend on it otherwise, so the
    earnings part is computed once per beta draw.

    Returns:
        pd.DataFrame: One row per draw with columns 'beta', 'rate', 'tuition'
        and 'npv'.
    """
    rng = np.random.default_rng(seed)
    beta = rng.normal(beta_mean, beta_se, n)
    rate = rng.uniform(*rate_range, n)
    tuition = rng.uniform(*tuition_range, n)

    start, years = params["start_age"], params["college_years"]
    age = np.arange(start, params["retire_age"])
    t = np.arange(len(age))
    base = calibrate_base_earnings(g1, g2, params)
    hs = base * np.exp(log_experience_profile(age - start, g1, g2))
    grad = base * np.exp(log_experience_profile(age - start - years, g1, g2))
    in_college = age < start + years

    discount = (1 + rate[:, None]) ** t[None, :]
    college = np.where(in_college, 0.0, np.exp(years * beta)[:, None] * grad)
    tuition_paid = np.where(in_college, tuition[:, None], 0.0)
    cash_flow = college - hs - tuition_paid
    value = (cash_flow / discount).sum(axis=1)
    return pd.DataFrame({"beta": beta, "rate": rate, "tuition": tuition, "npv": value})


def npv_tuition_grid(beta, tuitions, rates, g1, g2, params=DEFAULTS):
    """NPV for every combination of annual tuition and discount rate.

    The NPV is linear in tuition: NPV(T) = NPV(0) - T * sum_{t < years} (1+r)^-t.

    Returns:
        pd.DataFrame: Index = discount rates, columns = annual tuition levels.
    """
    paths = earnings_paths(beta, g1, g2, {**params, "tuition": 0.0})
    rows = {}
    for rate in rates:
        base = npv(paths["cash_flow"], rate)
        annuity = sum((1 + rate) ** -t for t in range(params["college_years"]))
        rows[rate] = [base - tuition * annuity for tuition in tuitions]
    return pd.DataFrame(rows, index=pd.Index(tuitions, name="tuition")).T
