[![Run Notebook](https://github.com/eisenhauerIO/course-business-decisions-course-student-project-rubymr/actions/workflows/run-notebook.yml/badge.svg)](https://github.com/eisenhauerIO/course-business-decisions-course-student-project-rubymr/actions/workflows/run-notebook.yml)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

## Returns to Schooling: Replication and Extensions of Card (1995)

The notebook [project.ipynb](project.ipynb) replicates and extends the main results of

* Card, D. (1995). Using Geographic Variation in College Proximity to Estimate the Return to Schooling. In L. N. Christofides, E. K. Grant & R. Swidinsky (Eds.), *Aspects of Labour Economics: Essays in Honour of John Vanderkamp*. University of Toronto Press. ([NBER Working Paper 4483](https://www.nber.org/papers/w4483))

Card uses whether a man grew up near a four-year college as an instrumental variable for years of schooling. A nearby college lowers the cost of attending, which shifts schooling decisions without (arguably) affecting wages directly. Using the NLS Young Men cohort, Card finds that instrumental variables estimates of the return to schooling are substantially higher than OLS estimates, and that the effect of college proximity is concentrated among men from less-educated families.

**Replication.** OLS returns of about 7.5% per year of schooling, first-stage and reduced-form effects of college proximity, and 2SLS returns of 12–13%, including Card's specification that also instruments experience.

**Extensions.**

* Balance checks of the instrument and an Anderson–Rubin weak-instrument-robust confidence interval.
* Heterogeneity of the first stage by parental education, and Card's interaction instruments with over-identification tests.
* Sensitivity of the IV estimate to control variables, alternative instruments and measured ability.
* An NPV/IRR analysis of college as a financial investment, using the estimated returns with current BLS earnings and College Board tuition data, including sensitivity analysis, break-even tuition and a Monte Carlo simulation.
* The "sheepskin" effect of completing 12 and 16 years of schooling, and the role of IQ.

### Repository structure

| Path | Content |
|---|---|
| `project.ipynb` | Main notebook |
| `auxiliary/data.py` | Loading the data and constructing variables |
| `auxiliary/regressions.py` | OLS, 2SLS, regression tables, balance and weak-IV tools |
| `auxiliary/investment.py` | NPV, IRR, payback, break-even tuition and Monte Carlo simulation of the college investment |
| `auxiliary/plots.py` | Figures |
| `data/card.csv` | Card (1995) NLS Young Men data, as distributed with Wooldridge, *Introductory Econometrics* |
| `tests/` | Unit tests: the baseline OLS and IV estimates are reproduced; the investment model satisfies Mincer's IRR result and break-even conditions |

### Reproducing the results

```bash
conda env create -f environment.yml
conda activate projects-student-template
pytest tests/
pytest --nbmake project.ipynb
```
