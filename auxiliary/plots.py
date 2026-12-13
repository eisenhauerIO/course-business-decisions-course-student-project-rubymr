"""Figures for the notebook."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

BLUE = "#2b6cb0"
ORANGE = "#dd6b20"
GREY = "#718096"


def _box(ax, xy, text, color):
    x, y = xy
    ax.add_patch(
        FancyBboxPatch(
            (x - 0.09, y - 0.06),
            0.18,
            0.12,
            boxstyle="round,pad=0.01",
            facecolor="white",
            edgecolor=color,
            linewidth=2,
        )
    )
    ax.text(x, y, text, ha="center", va="center", fontsize=10)


def _arrow(ax, start, end, style="-", color="black"):
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops={
            "arrowstyle": "-|>",
            "color": color,
            "linestyle": style,
            "linewidth": 1.5,
            "shrinkA": 0,
            "shrinkB": 0,
        },
    )


def plot_causal_graph():
    """Draw the causal graph behind the IV strategy.

    The dashed path is the channel that would violate the exclusion restriction.
    """
    fig, ax = plt.subplots(figsize=(11, 5.5))
    nodes = {
        "Z": ((0.1, 0.5), "Nearby college\n(Z = nearc4)", BLUE),
        "C": ((0.367, 0.5), "Cost of\nattending college", GREY),
        "D": ((0.633, 0.5), "Years of schooling\n(educ)", BLUE),
        "Y": ((0.9, 0.5), "Log wage\n(lwage)", BLUE),
        "U": ((0.767, 0.85), "Ability, motivation,\nfamily background (U)", ORANGE),
        "L": ((0.5, 0.13), "Local labor market\n(region, SMSA)", ORANGE),
    }
    for xy, text, color in nodes.values():
        _box(ax, xy, text, color)
    w, h = 0.09, 0.06  # half width and half height of a box

    def side(key, dx=0.0, dy=0.0):
        x, y = nodes[key][0]
        return (x + dx, y + dy)

    _arrow(ax, side("Z", w), side("C", -w))
    _arrow(ax, side("C", w), side("D", -w))
    _arrow(ax, side("D", w), side("Y", -w))
    _arrow(ax, side("U", -0.04, -h), side("D", 0.02, h), color=ORANGE)
    _arrow(ax, side("U", 0.04, -h), side("Y", -0.02, h), color=ORANGE)
    _arrow(ax, side("Z", 0, -h), side("L", -w, 0), style="--", color=ORANGE)
    _arrow(ax, side("L", w, 0), side("Y", 0, -h), style="--", color=ORANGE)
    ax.text(
        0.5,
        0.97,
        "Unobserved U opens a back-door path (OLS is biased). "
        "The dashed path would violate the exclusion restriction.",
        ha="center",
        fontsize=9,
        color=GREY,
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    plt.show()


def plot_educ_distribution(df):
    """Distribution of years of schooling by college proximity."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bins = np.arange(6, df["educ"].max() + 1)
    shares = (
        df.groupby("nearc4")["educ"]
        .value_counts(normalize=True)
        .unstack(0)
        .reindex(bins, fill_value=0)
    )
    ax.set_xticks(bins)
    width = 0.4
    ax.bar(
        bins - width / 2, shares[0], width, color=GREY, label="No 4-year college nearby"
    )
    ax.bar(
        bins + width / 2, shares[1], width, color=BLUE, label="4-year college nearby"
    )
    for level, name in [(12, "High school"), (16, "College")]:
        ax.axvline(level, color=ORANGE, linestyle=":", linewidth=1)
        ax.text(level, ax.get_ylim()[1] * 0.95, name, color=ORANGE, ha="center")
    ax.set_xlabel("Years of schooling")
    ax.set_ylabel("Share of group")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    plt.show()


def plot_wage_by_educ(df, min_educ=8):
    """Mean log wage by years of schooling with 95% confidence intervals."""
    sub = df[df["educ"] >= min_educ]
    stats = sub.groupby("educ")["lwage"].agg(["mean", "std", "count"])
    half_width = 1.96 * stats["std"] / np.sqrt(stats["count"])
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.errorbar(
        stats.index,
        stats["mean"],
        yerr=half_width,
        fmt="o-",
        color=BLUE,
        capsize=3,
    )
    for level in (12, 16):
        ax.axvline(level, color=ORANGE, linestyle=":", linewidth=1)
    ax.set_xlabel("Years of schooling")
    ax.set_ylabel("Mean log hourly wage (1976)")
    ax.spines[["top", "right"]].set_visible(False)
    plt.show()


def plot_coefficients(estimates, title="Estimated return to one year of schooling"):
    """Point estimates with 95% confidence intervals.

    Args:
        estimates (pd.DataFrame): Index = model names; columns 'estimate',
            'lower', 'upper' and 'type' ('OLS' or 'IV').
        title (str): Figure title.
    """
    fig, ax = plt.subplots(figsize=(9, 0.6 * len(estimates) + 1.5))
    y = np.arange(len(estimates))[::-1]
    colors = [BLUE if t == "OLS" else ORANGE for t in estimates["type"]]
    ax.hlines(y, estimates["lower"], estimates["upper"], color=colors, linewidth=2)
    ax.scatter(estimates["estimate"], y, color=colors, zorder=3, s=40)
    ax.axvline(0, color=GREY, linewidth=0.8)
    ax.set_yticks(y, estimates.index)
    ax.set_xlabel("Effect of one additional year of schooling on log wage")
    ax.set_title(title, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    plt.show()


def plot_first_stage_by_group(table, xlabel="Parental education quartile"):
    """Effect of college proximity on schooling by group, with 95% CIs."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(table))
    ax.errorbar(
        x,
        table["Coef."],
        yerr=1.96 * table["Std. err."],
        fmt="o",
        color=BLUE,
        capsize=4,
        markersize=8,
    )
    ax.axhline(0, color=GREY, linewidth=0.8)
    ax.set_xticks(x, table.index)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Effect of nearc4 on years of schooling")
    ax.spines[["top", "right"]].set_visible(False)
    plt.show()


# --------------------------------------------------------------------------- #
# Investment analysis (Section 6.3)
# --------------------------------------------------------------------------- #
def _thousands(ax, axis="y"):
    fmt = plt.FuncFormatter(
        lambda v, _: f"{'-' if v < 0 else ''}${abs(v) / 1000:,.0f}k"
    )
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def plot_lifetime_earnings(paths):
    """Annual earnings by age for high school and college paths.

    Args:
        paths (dict): Label -> pd.Series of annual earnings indexed by age.
            The first entry is drawn in grey (high-school benchmark).
    """
    fig, ax = plt.subplots(figsize=(9, 4.5))
    colors = [GREY, BLUE, ORANGE, "#2f855a"]
    for (label, series), color in zip(paths.items(), colors, strict=False):
        ax.plot(series.index, series, label=label, color=color, linewidth=2)
    ax.axvspan(18, 22, color=GREY, alpha=0.12)
    ax.text(
        20, ax.get_ylim()[1] * 0.95, "College\n(no earnings)", ha="center", va="top"
    )
    _thousands(ax)
    ax.set_xlabel("Age")
    ax.set_ylabel("Annual earnings (2025 dollars)")
    ax.legend(frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    plt.show()


def plot_cumulative_cash_flow(series):
    """Cumulative discounted incremental cash flow of college by age.

    Args:
        series (dict): Label -> pd.Series indexed by age.
    """
    fig, ax = plt.subplots(figsize=(9, 4.5))
    colors = [BLUE, ORANGE, "#2f855a", GREY]
    for (label, s), color in zip(series.items(), colors, strict=False):
        ax.plot(s.index, s, label=label, color=color, linewidth=2)
        positive = s[s >= 0]
        if len(positive):
            ax.scatter(positive.index[0], 0, color=color, zorder=3, s=40)
    ax.axhline(0, color="black", linewidth=0.8)
    _thousands(ax)
    ax.set_xlabel("Age")
    ax.set_ylabel("Cumulative discounted cash flow")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    plt.show()


def plot_npv_heatmap(grid, markers=None):
    """Heatmap of the NPV over returns to schooling and discount rates.

    Args:
        grid (pd.DataFrame): NPV values, index = beta, columns = discount rates.
        markers (dict): Optional label -> beta, drawn as horizontal lines.
    """
    from matplotlib.colors import TwoSlopeNorm

    values = grid.to_numpy() / 1000
    fig, ax = plt.subplots(figsize=(10, 6))
    limit = np.abs(values).max()
    image = ax.imshow(
        values,
        cmap="RdBu",
        norm=TwoSlopeNorm(vcenter=0, vmin=-limit, vmax=limit),
        aspect="auto",
        origin="lower",
    )
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            ax.text(j, i, f"{values[i, j]:,.0f}", ha="center", va="center", fontsize=8)
    ax.set_xticks(range(len(grid.columns)), [f"{r:.0%}" for r in grid.columns])
    ax.set_yticks(range(len(grid.index)), [f"{b:.3f}" for b in grid.index])
    for label, beta in (markers or {}).items():
        position = np.interp(beta, grid.index, range(len(grid.index)))
        ax.axhline(position, color="black", linestyle="--", linewidth=1)
        ax.text(
            -0.4,
            position,
            label,
            va="center",
            fontsize=9,
            bbox={"facecolor": "white", "edgecolor": "black", "pad": 2},
        )
    ax.set_xlabel("Real discount rate")
    ax.set_ylabel("Return to one year of schooling (beta)")
    fig.colorbar(image, ax=ax, label="NPV of college (thousand dollars)")
    plt.show()


def plot_break_even_tuition(betas, curves, tuition_levels, markers=None):
    """Break-even annual tuition as a function of the return to schooling.

    Args:
        betas (np.ndarray): Grid of returns to schooling.
        curves (dict): Label (e.g. discount rate) -> break-even tuition on the grid.
        tuition_levels (dict): Label -> actual tuition level (horizontal lines).
        markers (dict): Optional label -> beta (vertical lines).
    """
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = [BLUE, ORANGE, "#2f855a"]
    for (label, values), color in zip(curves.items(), colors, strict=False):
        ax.plot(betas, values, label=label, color=color, linewidth=2)
    for label, level in tuition_levels.items():
        ax.axhline(level, color=GREY, linestyle=":", linewidth=1)
        ax.text(betas[0], level, f" {label}", va="bottom", fontsize=8, color=GREY)
    for label, beta in (markers or {}).items():
        ax.axvline(beta, color="black", linestyle="--", linewidth=1)
        ax.text(beta, ax.get_ylim()[1], label, ha="center", va="bottom", fontsize=9)
    ax.axhline(0, color="black", linewidth=0.8)
    _thousands(ax)
    ax.set_xlabel("Return to one year of schooling (beta)")
    ax.set_ylabel("Break-even annual tuition")
    ax.legend(frameon=False, loc="upper left", title="Discount rate")
    ax.spines[["top", "right"]].set_visible(False)
    plt.show()


def plot_monte_carlo(simulations):
    """Distribution of simulated NPVs.

    Args:
        simulations (dict): Label -> pd.DataFrame with column 'npv'.
    """
    fig, ax = plt.subplots(figsize=(9, 4.5))
    colors = [BLUE, ORANGE]
    all_values = np.concatenate([s["npv"].to_numpy() for s in simulations.values()])
    bins = np.linspace(
        np.percentile(all_values, 0.5), np.percentile(all_values, 99.5), 80
    )
    for (label, sim), color in zip(simulations.items(), colors, strict=False):
        share = (sim["npv"] < 0).mean()
        ax.hist(
            sim["npv"],
            bins=bins,
            alpha=0.55,
            color=color,
            label=f"{label} (P[NPV < 0] = {share:.0%})",
        )
    ax.axvline(0, color="black", linewidth=1)
    _thousands(ax, axis="x")
    ax.set_xlabel("Simulated NPV of college")
    ax.set_ylabel("Number of draws")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    plt.show()


def plot_sheepskin_profile(df, models, min_educ=8):
    """Mean log wage by schooling with fitted linear and threshold models.

    Model predictions are evaluated at the sample means of all regressors
    other than schooling and the threshold indicators.

    Args:
        df (pd.DataFrame): Data.
        models (dict): Label -> fitted statsmodels result whose regressors are
            built from 'educ', 'hs_complete' and 'college' plus controls.
        min_educ (int): Smallest years of schooling shown.
    """
    sub = df[df["educ"] >= min_educ]
    stats = sub.groupby("educ")["lwage"].agg(["mean", "std", "count"])
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.errorbar(
        stats.index,
        stats["mean"],
        yerr=1.96 * stats["std"] / np.sqrt(stats["count"]),
        fmt="o",
        color=GREY,
        capsize=3,
        label="Actual mean (95% CI)",
    )
    grid = np.arange(min_educ, df["educ"].max() + 1)
    colors = [BLUE, ORANGE]
    for (label, model), color in zip(models.items(), colors, strict=False):
        names = model.params.index
        means = df[names.drop("const")].mean()
        rows = []
        for e in grid:
            x = means.copy()
            x["educ"] = e
            if "hs_complete" in x:
                x["hs_complete"] = float(e >= 12)
            if "college" in x:
                x["college"] = float(e >= 16)
            rows.append(model.params["const"] + (model.params.drop("const") * x).sum())
        ax.step(grid, rows, where="post", color=color, linewidth=2, label=label)
    for level, name in [(12, "12 years"), (16, "16 years")]:
        ax.axvline(level, color=ORANGE, linestyle=":", linewidth=1)
        ax.text(level, ax.get_ylim()[0], f" {name}", color=ORANGE, va="bottom")
    ax.set_xticks(grid)
    ax.set_xlabel("Years of schooling")
    ax.set_ylabel("Log hourly wage (1976)")
    ax.legend(frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    plt.show()


def plot_npv_tuition_heatmaps(grids):
    """Side-by-side NPV heatmaps over tuition and discount rate.

    Positive NPVs are green, negative NPVs red.

    Args:
        grids (dict): Label -> pd.DataFrame (index = discount rates,
            columns = annual tuition levels).
    """
    from matplotlib.colors import TwoSlopeNorm

    limit = max(np.abs(g.to_numpy()).max() for g in grids.values()) / 1000
    norm = TwoSlopeNorm(vcenter=0, vmin=-limit, vmax=limit)
    fig, axes = plt.subplots(1, len(grids), figsize=(13, 5), sharey=True)
    for ax, (label, grid) in zip(np.atleast_1d(axes), grids.items(), strict=False):
        values = grid.to_numpy() / 1000
        image = ax.imshow(
            values, cmap="RdYlGn", norm=norm, aspect="auto", origin="lower"
        )
        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                ax.text(
                    j, i, f"{values[i, j]:,.0f}", ha="center", va="center", fontsize=7
                )
        ax.set_xticks(
            range(len(grid.columns)),
            [f"${t / 1000:.0f}k" for t in grid.columns],
            rotation=45,
        )
        ax.set_yticks(range(len(grid.index)), [f"{r:.0%}" for r in grid.index])
        ax.set_title(label, loc="left")
        ax.set_xlabel("Annual tuition")
    np.atleast_1d(axes)[0].set_ylabel("Real discount rate")
    fig.colorbar(image, ax=axes, label="NPV of college (thousand dollars)", shrink=0.9)
    plt.show()
