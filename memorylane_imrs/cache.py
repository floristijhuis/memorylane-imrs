"""Save time-consuming results (e.g. permutation tests) in `outputs/cache/` and load them on the next run.

Used by: the analysis notebooks (set `RECOMPUTE = True` in a notebook to recompute its results).
"""

import logging

import joblib

from memorylane_imrs.paths import CONFIG

log = logging.getLogger(__name__)


def cached(name, compute, recompute=False):
    """Result of `compute()`, stored as outputs/cache/<name>.joblib; loaded from there if it exists.

    Parameters
    ----------
    name : str
        File name (without extension), e.g. '2a_rsa_film'.
    compute : callable
        Function without arguments that computes the result.
    recompute : bool
        Compute (and overwrite the stored result) even if it exists.
    """
    file = CONFIG["output_dir"] / "cache" / f"{name}.joblib"
    if file.exists() and not recompute:
        log.info(f"loading {file}")
        return joblib.load(file)
    result = compute()
    file.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(result, file)
    log.info(f"saved {file}")
    return result


def load_cached(name):
    """Result saved by another notebook (outputs/cache/<name>.joblib); error if that notebook has not been run yet."""
    file = CONFIG["output_dir"] / "cache" / f"{name}.joblib"
    if not file.exists():
        raise FileNotFoundError(f"{file} not found: run the notebook that computes '{name}' first.")
    return joblib.load(file)
