"""Linear mixed-effects models (lme4 via pymer4): fit a model and report one fixed effect.

REML fits with Satterthwaite degrees of freedom (lmerTest); 95% CIs are t-based (b ± t(df)·SE), consistent with the
reported t and p. A boundary ('singular') fit, i.e. a random-effect variance estimated at 0, is reported but not treated
as an error. Directional predictions are tested one-sided with `one_sided`.

Used by: `memorylane_imrs.imrs`, `3_analysis/1_*`, `4b_*`, `5_*`, `6a_*`, `7_*`.
"""

import warnings

from scipy import stats


def fit(formula, data, term):
    """Fit `formula` to `data` and return the estimate of one fixed effect.

    Parameters
    ----------
    formula : str
        lme4 formula, e.g. 'pi ~ rating_c + (1 | subject) + (1 | memory_id)'.
    data : pandas.DataFrame
        Must contain all variables of the formula.
    term : str
        Fixed effect to report (name as in the model coefficients, e.g. 'rating_c').

    Returns
    -------
    dict
        n_obs, b, ci_low, ci_high (95%, t-based), se, df, t, p (two-sided), var_<group> (random-effect variances),
        var_resid, singular.
    """
    from pymer4.models import Lmer           # imported here: starts R

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)           # pymer4: pandas deprecation
        model = Lmer(formula, data=data.reset_index(drop=True))
        model.fit(REML=True, summary=False, verbose=False)
    coef = model.coefs.loc[term]
    variances = model.ranef_var["Var"]
    half_width = stats.t.ppf(0.975, coef["DF"]) * coef["SE"]
    return {"n_obs": len(data), "b": coef["Estimate"], "ci_low": coef["Estimate"] - half_width,
            "ci_high": coef["Estimate"] + half_width,
            "se": coef["SE"], "df": coef["DF"], "t": coef["T-stat"], "p": coef["P-val"],
            **{f"var_{group}": variances[group] for group in variances.index},
            "singular": any("singular" in str(w).lower() for w in (model.warnings or []))}


def one_sided(result, direction):
    """One-sided test of a fixed effect from `fit`, with its one-sided 95% confidence bound.

    Parameters
    ----------
    result : dict
        Output of `fit`.
    direction : {'greater', 'less'}
        Predicted sign of the effect (H1: b > 0 or b < 0).

    Returns
    -------
    p_one : float
        One-sided p-value (from t and df).
    bound : float
        95% lower bound (direction 'greater') or upper bound ('less').
    """
    crit = stats.t.ppf(0.95, result["df"])
    if direction == "greater":
        return stats.t.sf(result["t"], result["df"]), result["b"] - crit * result["se"]
    if direction == "less":
        return stats.t.cdf(result["t"], result["df"]), result["b"] + crit * result["se"]
    raise ValueError(f"direction must be 'greater' or 'less', not {direction!r}")


def report(result, digits=3):
    """'b = ..., 95% CI [..., ...], t(df) = ..., p = ...' for the output of `fit`."""
    return (f"b = {result['b']:.{digits}f}, 95% CI [{result['ci_low']:.{digits}f}, {result['ci_high']:.{digits}f}], "
            f"t({result['df']:.1f}) = {result['t']:.2f}, p = {result['p']:.3f}")
