"""Valence templates from film clip memories, and the positivity index of autobiographical memories.

Per participant and ROI: a positive and a negative template are the mean film clip pattern of each valence (both
sessions), optionally weighted by the subjective valence ratings. Each autobiographical-memory pattern gets a
positivity index PI = r(pattern, positive template) - r(pattern, negative template) (Pearson r). Generalization of the
valence code is C_PI = mean PI of the positive memories - mean PI of the negative memories, tested against the exact
null of all unique assignments of the valence labels to the memories (`permutation.exact_test_meandiff`).

Used by: `3_analysis/4a_*`, `4b_*`, `6a_*`, `6b_*`.
"""

import numpy as np

from memorylane_imrs import atlas
from memorylane_imrs.permutation import exact_test_meandiff


def rating_weights(ratings, direction, midpoint=5, scale_min=0, scale_max=10, max_weight=2.0):
    """Weights of film clips in a rating-weighted template.

    A clip rated at the scale midpoint gets weight 1, rising linearly to `max_weight` at the end of the scale in the
    template's direction; clips rated on the wrong side of the midpoint get weight 0.

    Parameters
    ----------
    ratings : array-like
        Valence ratings (0-10) of the clips of one template.
    direction : {'positive', 'negative'}
    midpoint, scale_min, scale_max, max_weight : float

    Returns
    -------
    numpy.ndarray, same shape as `ratings`
    """
    ratings = np.asarray(ratings, dtype=float)
    if direction == "positive":
        correct, extremity = ratings >= midpoint, (ratings - midpoint) / (scale_max - midpoint)
    elif direction == "negative":
        correct, extremity = ratings <= midpoint, (midpoint - ratings) / (midpoint - scale_min)
    else:
        raise ValueError("direction must be 'positive' or 'negative'")
    weights = np.zeros_like(ratings)
    weights[correct] = 1 + extremity[correct] * (max_weight - 1)
    return weights


def positivity_index(film, film_valence, am, mask, weights=None):
    """Positivity index of every autobiographical-memory pattern in one ROI (or mask).

    Parameters
    ----------
    film : numpy.ndarray, shape (n_film_trials, n_voxels)
        Film clip patterns (`data_loading.load_patterns`).
    film_valence : numpy.ndarray, shape (n_film_trials,)
        0 = negative, 1 = positive.
    am : numpy.ndarray, shape (n_am_trials, n_voxels)
        Autobiographical-memory patterns.
    mask : numpy.ndarray of bool, shape (n_voxels,)
    weights : tuple of numpy.ndarray, optional
        (weights of the negative clips, weights of the positive clips) for rating-weighted templates.

    Returns
    -------
    numpy.ndarray, shape (n_am_trials,)
        PI = r(pattern, positive template) - r(pattern, negative template).
    """
    neg, pos = film[film_valence == 0][:, mask], film[film_valence == 1][:, mask]
    if weights is None:
        template_neg, template_pos = neg.mean(axis=0), pos.mean(axis=0)
    else:
        template_neg, template_pos = np.average(neg, axis=0, weights=weights[0]), np.average(pos, axis=0, weights=weights[1])

    # as correlation distances (1 - r): d_neg - d_pos = r_pos - r_neg
    d_neg = np.array([1 - np.corrcoef(pattern, template_neg)[0, 1] for pattern in am[:, mask]])
    d_pos = np.array([1 - np.corrcoef(pattern, template_pos)[0, 1] for pattern in am[:, mask]])
    return d_neg - d_pos


def subject_templates(film, film_valence, am, am_memory_ids, am_valence, voxel_rois, weights=None):
    """Template analysis of one participant in every ROI.

    Parameters
    ----------
    film, film_valence, weights
        As in `positivity_index`.
    am : numpy.ndarray, shape (n_am_trials, n_voxels)
    am_memory_ids : numpy.ndarray, shape (n_am_trials,)
        Memory per pattern (both sessions of a memory share an ID).
    am_valence : numpy.ndarray, shape (n_am_trials,)
        0 = negative, 1 = positive.
    voxel_rois : numpy.ndarray, shape (n_voxels,)
        ROI label per voxel.

    Returns
    -------
    dict
        'c_pi': (107,) C_PI per ROI (atlas order); 'null': (107, n_exact) exact null of C_PI; 'pi': (107, n_am_trials)
        positivity indices.
    """
    c_pi, nulls, pis = [], [], []
    for roi in atlas.ROIS:
        pi = positivity_index(film, film_valence, am, voxel_rois == roi, weights)
        c_pi.append(pi[am_valence == 1].mean() - pi[am_valence == 0].mean())
        nulls.append(exact_test_meandiff(pi, am_memory_ids, am_valence))
        pis.append(pi)
    return {"c_pi": np.array(c_pi), "null": np.array(nulls), "pi": np.array(pis)}
