"""Three identification strategies behind one interface (ECON 5200 PS4)."""
from __future__ import annotations
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from linearmodels.iv import IV2SLS
from rdrobust import rdrobust
# your estimator for selection on observables
def adjust_effect(df: pd.DataFrame, outcome: str, treatment: str,
                  covariates: list[str]) -> dict:
    """Estimate the treatment effect adjusting for observed covariates."""
    formula = f"{outcome} ~ " + " + ".join([treatment] + covariates)
    fit = smf.ols(formula, data=df).fit()

    return {
        "estimate": fit.params[treatment],
        "se": fit.bse[treatment],
        "n": int(fit.nobs)
    }
# your IV estimator (distance as the instrument)
def iv_effect(df: pd.DataFrame, outcome: str, treatment: str,
              instrument: str, covariates: list[str]) -> dict:
    """Estimate the local average treatment effect using 2SLS."""
    controls = " + ".join(["1"] + covariates)
    formula = f"{outcome} ~ {controls} + [{treatment} ~ {instrument}]"
    fit = IV2SLS.from_formula(formula, data=df).fit()

    return {
        "estimate": fit.params[treatment],
        "se": fit.std_errors[treatment],
        "n": int(fit.nobs)
    }

# your fuzzy RD estimator (the eligibility cutoff)
def rd_effect(df: pd.DataFrame, outcome: str, treatment: str,
              running: str, cutoff: float,
              bandwidth: float | None = None) -> dict:
    """Estimate the fuzzy RD effect for compliers at the cutoff."""
    dist = cutoff - df[running]

    fit = rdrobust(y=df[outcome], x=dist, c=0,
                   fuzzy=df[treatment], h=bandwidth)

    return {
        "estimate": fit.coef.loc["Conventional", "Coeff"],
        "se": fit.se.loc["Conventional"].iloc[0],
        "n": int(sum(fit.N_h))
    }
def recovers(result: dict, truth: float, k: int = 4) -> bool:
    """Check whether the estimate is within k standard errors of the truth."""
    return abs(result["estimate"] - truth) <= k * result["se"]


if __name__ == "__main__":
    # each estimator asserted against its own target, on a world where its assumption holds

    for seed in range(5):
        rng = np.random.default_rng(seed)
        n = 5000

        # Selection on observables
        x = rng.normal(0, 1, n)
        d = (x + rng.normal(0, 1, n) > 0).astype(int)
        y = 3 + x + 2 * d + rng.normal(0, 1, n)

        observed = pd.DataFrame({"x": x, "d": d, "y": y})

        result = adjust_effect(observed, "y", "d", ["x"])
        assert recovers(result, 2.0), "Adjustment failed"

        # Instrumental variables
        motivation = rng.normal(0, 1, n)
        distance = rng.choice([2., 10.], size=n)
        near = (distance == 2).astype(int)

        pull = -0.2 + 0.9 * motivation + rng.normal(0, 1, n)
        d = (pull + near > 0).astype(int)

        effect = 2 + 0.3 * motivation
        y = 3 + motivation + effect * d + rng.normal(0, 1, n)

        compliers = (pull <= 0) & (pull + 1 > 0)
        late = effect[compliers].mean()

        iv_data = pd.DataFrame({
            "distance": distance, "d": d, "y": y
        })

        result = iv_effect(iv_data, "y", "d", "distance", [])
        assert recovers(result, late), "IV failed"

        # Negative test: adjustment with hidden confounding
        result = adjust_effect(iv_data, "y", "d", [])
        assert not recovers(result, effect.mean()), "Negative test failed"

        # Fuzzy regression discontinuity
        prior = rng.uniform(5, 35, n)
        eligible = (prior < 20).astype(int)

        d = (rng.random(n) < 0.2 + 0.6 * eligible).astype(int)

        effect = 2 - 0.04 * (prior - 20)
        y = 8 + 0.9 * prior + effect * d + rng.normal(0, 1, n)

        rd_data = pd.DataFrame({"prior": prior, "d": d, "y": y})

        result = rd_effect(rd_data, "y", "d", "prior", 20)
        assert recovers(result, 2.0), "Fuzzy RD failed"

    print("Selection on observables: all 5 tests passed")
    print("Instrumental variables: all 5 tests passed")
    print("Fuzzy RD: all 5 tests passed")
    print("Negative test: all 5 tests passed")
if __name__ == "__main__":
    ...   # each estimator asserted against its own target, on a world where its assumption holds
