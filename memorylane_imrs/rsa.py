"""Representational similarity analysis (RSA) per ROI: participant-level permutation tests and group-level test.

Per participant and ROI: the neural RDM (correlation distance between the trial patterns) is correlated (Spearman)
with a model RDM, and compared with a null distribution of permuted memory labels (`memorylane_imrs.permutation`):
'random' = 10,000 random permutations of whole memories (film clips), 'exact' = all unique assignments of the valence
labels to the memories (autobiographical memories: 56 or 126).
Group level: the mean correlation across participants is compared with a null of means of one value drawn from each
participant's null; p-values are FDR-corrected across the 107 ROIs.

Used by: `3_analysis/2a_*` to `4b_*` (group test also for C_PI), `6b_*`.
"""

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.stats import pearsonr
from statsmodels.stats.multitest import multipletests

from memorylane_imrs import atlas
from memorylane_imrs.permutation import exact_test_rsa, group_null, permutation_test_rsa


# --- RDMs ---

def valence_rdm(labels):
    """Binary model RDM: 0 = same valence, 1 = different valence."""
    labels = np.asarray(labels)
    return (labels[:, None] != labels[None, :]).astype(int)


def rating_rdm(ratings):
    """Model RDM of absolute rating differences between trials."""
    ratings = np.asarray(ratings, dtype=float)
    return np.abs(ratings[:, None] - ratings[None, :])


def neural_rdm(patterns):
    """Neural RDM: correlation distance (1 - Pearson r) between the trial patterns (rows)."""
    return squareform(pdist(patterns, metric="correlation"))


# --- Participant level ---

def subject_rsa(patterns, voxel_rois, rdm_model, memory_ids, null, random_state=None, valence=None, rdm_control=None,
                n_permutations=10000):
    """RSA of one participant in every ROI.

    Parameters
    ----------
    patterns : numpy.ndarray, shape (n_trials, n_voxels)
        Trial-by-voxel matrix (`data_loading.load_patterns`).
    voxel_rois : numpy.ndarray, shape (n_voxels,)
        ROI label per voxel (`data_loading.load_voxel_rois`).
    rdm_model : numpy.ndarray, shape (n_trials, n_trials)
    memory_ids : numpy.ndarray, shape (n_trials,)
        Memory per trial; both sessions of a memory are permuted together.
    null : {'random', 'exact'}
        'random': `n_permutations` random permutations (seed `random_state`, the same for every ROI);
        'exact': all unique assignments of the valence labels to the memories (requires `valence`).
    random_state : int, optional
        Seed of the random permutations (null='random' only).
    valence : numpy.ndarray, shape (n_trials,), optional
        Valence category per trial (0 = negative, 1 = positive); null='exact' only.
    rdm_control : numpy.ndarray, optional
        Control RDM (e.g. arousal): partial correlation of neural and model RDM.

    Returns
    -------
    dict
        'r': (107,) correlation per ROI (atlas order); 'null': (107, n_null) null distributions; 'rdm': (107, n_trials,
        n_trials) neural RDMs.
    """
    r, nulls, rdms = [], [], []
    for roi in atlas.ROIS:
        rdm = neural_rdm(patterns[:, voxel_rois == roi])
        if null == "random":
            observed, _, null_roi = permutation_test_rsa(rdm_model, rdm, rdm_control, n_permutations=n_permutations,
                                                         condition_groups=memory_ids, random_state=random_state)
        elif null == "exact":
            if valence is None:
                raise ValueError("null='exact' requires the valence of each trial")
            observed, null_roi = exact_test_rsa(rdm_model, rdm, memory_ids, valence, rdm_control)
        else:
            raise ValueError("null must be 'random' or 'exact'")
        r.append(observed)
        nulls.append(null_roi)
        rdms.append(rdm)
    return {"r": np.array(r), "null": np.array(nulls), "rdm": np.array(rdms)}


# --- Group level ---

def group_test(results, n_draws=1_000_000, random_state=42, key="r"):
    """Group-level test per ROI, with FDR correction across ROIs.

    Parameters
    ----------
    results : dict
        {participant: output of `subject_rsa`, or of `templates.subject_templates` with key='c_pi'}.
    n_draws : int
        Size of the group-level null distribution.
    random_state : int
        Seed of the group-level draws (the same for every ROI).
    key : str
        Statistic tested ('r' for RSA, 'c_pi' for the template analysis).

    Returns
    -------
    pandas.DataFrame
        One row per ROI (index = atlas label): name, network, <key> (group mean), p (one-sided, (count(null >= mean) +
        1) / (n_draws + 1)), q (FDR-BH across ROIs), significant (q < .05).
    """
    r_mean, p = [], []
    for roi in atlas.ROIS:
        null = roi_group_null(results, roi, n_draws, random_state)
        observed = np.mean([res[key][roi - 1] for res in results.values()])
        r_mean.append(observed)
        p.append((np.sum(null >= observed) + 1) / (n_draws + 1))

    names = atlas.roi_names()
    table = pd.DataFrame({
        "name": [names[roi] for roi in atlas.ROIS],
        "network": list(atlas.cortical_networks()) + ["Subcortex"] * len(atlas.SUBCORTICAL_NAMES),
        key: r_mean, "p": p, "q": multipletests(p, method="fdr_bh")[1],
    }, index=pd.Index(atlas.ROIS, name="roi"))
    table["significant"] = table["q"] < 0.05
    return table


def roi_group_null(results, roi, n_draws=1_000_000, random_state=42):
    """Group-level null of one ROI (arguments as in `group_test`, which uses exactly this null)."""
    return group_null([res["null"][roi - 1] for res in results.values()], n_draws, random_state)


def subject_matrix(results, key="r"):
    """Statistic `key` of every participant and ROI, as a (participants x ROIs) DataFrame."""
    return pd.DataFrame({s: res[key] for s, res in results.items()}, index=pd.Index(atlas.ROIS, name="roi")).T


# --- Comparing two analyses ---

def compare_analyses(table_a, table_b, key="r"):
    """Overlap of the significant ROIs and correlation of the ROI-level effects of two analyses.

    Parameters
    ----------
    table_a, table_b : pandas.DataFrame
        Outputs of `group_test`.
    key : str
        Statistic compared ('r' or 'c_pi').

    Returns
    -------
    dict
        n_a, n_b (significant ROIs), n_both, only_a, only_b (ROI labels), dice (2 * n_both / (n_a + n_b)), and the
        Pearson correlation of the group-mean statistic across ROIs: r, ci_low, ci_high (95%), p, n_rois.
    """
    sig_a, sig_b = table_a["significant"], table_b["significant"]
    test = pearsonr(table_a[key], table_b[key])
    ci = test.confidence_interval(confidence_level=0.95)
    n_both = int((sig_a & sig_b).sum())
    return {"n_a": int(sig_a.sum()), "n_b": int(sig_b.sum()), "n_both": n_both,
            "only_a": list(table_a.index[sig_a & ~sig_b]), "only_b": list(table_a.index[sig_b & ~sig_a]),
            "dice": 2 * n_both / (sig_a.sum() + sig_b.sum()),
            "r": test.statistic, "ci_low": ci.low, "ci_high": ci.high, "p": test.pvalue, "n_rois": len(table_a)}
