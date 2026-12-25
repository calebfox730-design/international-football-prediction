# Dixon-Coles World Cup Model

A Dixon-Coles bivariate Poisson model that turns international football results into match and market probabilities, built for the World Cup knockout rounds and entered in Jump Trading's Probability Cup.

**Result: 705th of 4,011 entrants (top 18%).**

- Model: [`Notebooks/Dixon-Coles.ipynb`](Notebooks/Dixon-Coles.ipynb)
- Out-of-sample test: [`Notebooks/validation.ipynb`](Notebooks/validation.ipynb)

## Method

Each team has an attack strength α and a defence strength β, where a lower β means a stronger defence. For team i against team j, expected goals are:

```math
\lambda = \exp(\alpha_i + \beta_j + \gamma), \qquad \mu = \exp(\alpha_j + \beta_i)
```

Home advantage γ is dropped at neutral venues. Independent Poisson models tend to underprice 0-0 and 1-1 draws, so the Dixon-Coles term τ, controlled by ρ, adjusts the four lowest scorelines (0-0, 1-0, 0-1, 1-1):

```math
P(X=x, Y=y) = \tau_{\lambda,\mu}(x,y;\rho)\,\frac{\lambda^x e^{-\lambda}}{x!}\,\frac{\mu^y e^{-\mu}}{y!}
```

Each match's log-likelihood is multiplied by two weights:

- **Recency:** exp(-0.001 × days old), a half-life of about 1.9 years, so old results don't distort current form.
- **Importance:** from 5.0 for World Cup matches down to 1.0 for friendlies, where lineups are often experimental.

## Pipeline

1. **Filter:** keep matches since 2014 between teams with at least 22 appearances (11,459 matches, 220 teams).
2. **Fit:** estimate 442 parameters by weighted maximum likelihood, using a vectorized log-likelihood and SciPy's L-BFGS-B.
3. **Predict:** build a normalized scoreline probability matrix for each matchup.
4. **Price:** sum cells for win/draw/loss, over 2.5 goals and both teams to score. For knockout advancement, split the draw probability evenly.

**Example, England vs Norway (neutral venue):** expected goals 1.88 to 1.03; England advance 68.5%, Norway 31.5%.

## Out-of-sample validation

Fit on 8,856 matches before 2024, then tested on the 2,603 from 2024 onward with no refitting. Seven were not yet played, so scores cover 2,596:

| Win/draw/loss forecast | Log loss | Brier score | Accuracy |
|---|---|---|---|
| Dixon-Coles model | 0.855 | 0.503 | 60.0% |
| Baseline (historical outcome rates, split by neutral venue) | 1.050 | 0.633 | 47.5% |

Lower is better for log loss and Brier score. The log loss improvement is 0.195 (95% bootstrap interval 0.175 to 0.216).

## Run it

Download this repository, then from its folder:

```bash
pip install pandas numpy scipy jupyter
jupyter notebook Notebooks/Dixon-Coles.ipynb
```

To reproduce the validation table, open `Notebooks/validation.ipynb` instead. Each notebook takes a few minutes to run.

**Data:** `Notebooks/results.csv`, from Mart Jürisoo's [international football results](https://github.com/martj42/international_results), July 5, 2026 version (commit 049883a).

## Limitations and next steps

- **Convergence:** both fits hit L-BFGS-B's 100,000 function-evaluation cap before formal convergence. A finite-difference gradient over 442 parameters costs 443 evaluations each time. Next step: add an analytic gradient.
- **Identifiability:** adding a constant to every α and subtracting it from every β leaves forecasts unchanged, creating a flat ridge. A sum-to-zero constraint would remove it.
- **Baseline:** outcome rates are a low bar. Next step: compare against Elo ratings and betting odds.
- **Team filter:** the 22-appearance filter uses the full dataset, including the test period.
- **Hand-set weights:** the decay rate and tournament weights were chosen by judgment, not tuned.
- **Inputs:** the model sees only goals, not lineups, injuries or chance quality.
- **Knockouts:** source scores include extra time, and an even draw split ignores the stronger team's edge.

## Reference

Dixon, M. J. and Coles, S. G. (1997). Modelling Association Football Scores and Inefficiencies in the Football Betting Market. *Journal of the Royal Statistical Society: Series C*, 46(2), 265-280.

## Author

Caleb C. Fox, Applied Mathematics student, UC Davis
