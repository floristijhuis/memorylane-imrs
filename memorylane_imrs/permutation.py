"""Permutation tests for RSA and template analyses, and the group-level null distribution.

Subject level: the neural RDM is permuted at the level of memories (both session repetitions of a memory move
together). Film clip memories use 10,000 random permutations (`permutation_test_rsa`); autobiographical memories
use all unique permutations of the valence labels (`exact_test_rsa`, `exact_test_meandiff`; 56 or 126).
Group level: one value is drawn from each participant's null and averaged, many times (Stelzer et al., 2013).

Used by: `memorylane_imrs.rsa`, `memorylane_imrs.templates`, `3_analysis/7_*` (group-level null).
"""

from itertools import combinations

import numpy as np
from scipy.stats import rankdata

METHODS = ("spearman", "pearson")


# --- RDM correlation ---

def _prepare_rdms(rdm_model, rdm_neural, rdm_control, method):
    """Fixed parts of the test: z-scored model (and control) vectors, and the (ranked) neural RDM to permute."""
    n = rdm_model.shape[0]
    iu0, iu1 = np.triu_indices(n, k=1)

    # Spearman: rank once; permuting rows/columns only reorders the same values, so ranks stay valid
    fixed = [rdm_model[iu0, iu1]] + ([rdm_control[iu0, iu1]] if rdm_control is not None else [])
    if method == "spearman":
        fixed = [rankdata(v) for v in fixed]
        neural = np.zeros_like(rdm_neural, dtype=float)
        neural[iu0, iu1] = rankdata(rdm_neural[iu0, iu1])
        neural = neural + neural.T
    elif method == "pearson":
        neural = rdm_neural
    else:
        raise ValueError(f"method must be one of {METHODS}")

    z_fixed = [(v - v.mean()) / v.std() for v in fixed]
    mean_neural, std_neural = neural[iu0, iu1].mean(), neural[iu0, iu1].std()
    return iu0, iu1, z_fixed, neural, mean_neural, std_neural


def _make_statistic(rdm_model, rdm_neural, rdm_control, method):
    """Function perm -> (partial) correlation between the model RDM and the permuted neural RDM."""
    iu0, iu1, z_fixed, neural, mean_neural, std_neural = _prepare_rdms(rdm_model, rdm_neural, rdm_control, method)
    z_model = z_fixed[0]
    m = len(z_model)

    if rdm_control is None:
        def statistic(perm):
            z_neural = (neural[perm[iu0], perm[iu1]] - mean_neural) / std_neural
            return np.dot(z_model, z_neural) / m
        return statistic

    # partial correlation: the model-control correlation is fixed across permutations
    z_control = z_fixed[1]
    r_model_control = np.dot(z_model, z_control) / m

    def statistic(perm):
        z_neural = (neural[perm[iu0], perm[iu1]] - mean_neural) / std_neural
        r_model_neural = np.dot(z_model, z_neural) / m
        r_neural_control = np.dot(z_neural, z_control) / m
        return ((r_model_neural - r_model_control * r_neural_control)
                / np.sqrt((1 - r_model_control**2) * (1 - r_neural_control**2)))
    return statistic


# --- Permutations at the level of memories ---

def group_positions(condition_groups):
    """Rows/columns belonging to each memory.

    Parameters
    ----------
    condition_groups : numpy.ndarray, shape (n_conditions,)
        Memory ID of every RDM row (the session 1 and session 2 rows of a memory share an ID).

    Returns
    -------
    unique_groups : numpy.ndarray
        Sorted memory IDs.
    positions_by_group : dict
        {memory ID: row indices}.
    """
    unique_groups = np.unique(condition_groups)
    positions_by_group = {g: np.where(condition_groups == g)[0] for g in unique_groups}
    if len({len(pos) for pos in positions_by_group.values()}) != 1:
        raise ValueError("All memories must have the same number of rows (one per session).")
    return unique_groups, positions_by_group


def permute_groups(unique_groups, positions_by_group, rng):
    """One random permutation of whole memories (output of `group_positions`), as row indices.

    Returns
    -------
    numpy.ndarray, shape (n_conditions,)
        Index array `perm`; `rdm[np.ix_(perm, perm)]` is the permuted RDM.
    """
    n = sum(len(pos) for pos in positions_by_group.values())
    perm = np.empty(n, dtype=int)
    for g, g_shuffled in zip(unique_groups, rng.permutation(unique_groups)):
        perm[positions_by_group[g]] = positions_by_group[g_shuffled]
    return perm


def _class_split(condition_groups, class_labels):
    """Memory positions and, per memory, whether it has the class (valence) of the first memory."""
    unique_groups, positions_by_group = group_positions(condition_groups)
    first_label = class_labels[positions_by_group[unique_groups[0]][0]]
    is_class_a = np.array([class_labels[positions_by_group[g][0]] == first_label for g in unique_groups])
    return unique_groups, positions_by_group, is_class_a


def _exact_permutations(condition_groups, class_labels):
    """Yield one row permutation per unique assignment of the valence labels to memories."""
    unique_groups, positions_by_group, is_class_a = _class_split(condition_groups, class_labels)
    class_a_targets, class_b_targets = unique_groups[is_class_a], unique_groups[~is_class_a]

    for class_a_members in combinations(unique_groups, int(is_class_a.sum())):
        class_b_members = [g for g in unique_groups if g not in class_a_members]
        perm = np.empty(len(condition_groups), dtype=int)
        for target, source in zip(class_a_targets, sorted(class_a_members)):
            perm[positions_by_group[target]] = positions_by_group[source]
        for target, source in zip(class_b_targets, sorted(class_b_members)):
            perm[positions_by_group[target]] = positions_by_group[source]
        yield perm


# --- Subject-level tests ---

def permutation_test_rsa(rdm_model, rdm_neural, rdm_control=None, n_permutations=10000, method="spearman",
                         condition_groups=None, random_state=None):
    """RSA correlation with a random-permutation null (film clip memories).

    Parameters
    ----------
    rdm_model : numpy.ndarray, shape (n, n)
        Model RDM (e.g. valence); fixed.
    rdm_neural : numpy.ndarray, shape (n, n)
        Neural RDM; its rows and columns are permuted.
    rdm_control : numpy.ndarray, shape (n, n), optional
        Control RDM (e.g. arousal); if given, the statistic is the partial correlation of model and neural RDM.
    n_permutations : int
    method : {'spearman', 'pearson'}
    condition_groups : numpy.ndarray, optional
        Memory ID per row (see `group_positions`); if given, whole memories are permuted.
    random_state : int, optional

    Returns
    -------
    observed_r : float
    p_value : float
        One-sided, (count(null >= observed) + 1) / (n_permutations + 1).
    null_distribution : numpy.ndarray, shape (n_permutations,)
    """
    rng = np.random.default_rng(random_state)
    n = rdm_model.shape[0]
    statistic = _make_statistic(rdm_model, rdm_neural, rdm_control, method)
    observed_r = statistic(np.arange(n))

    if condition_groups is not None:
        unique_groups, positions_by_group = group_positions(condition_groups)

    null_distribution = np.empty(n_permutations)
    for i in range(n_permutations):
        if condition_groups is not None:
            perm = permute_groups(unique_groups, positions_by_group, rng)
        else:
            perm = rng.permutation(n)
        null_distribution[i] = statistic(perm)

    p_value = (np.sum(null_distribution >= observed_r) + 1) / (n_permutations + 1)
    return observed_r, p_value, null_distribution


def exact_test_rsa(rdm_model, rdm_neural, condition_groups, class_labels, rdm_control=None, method="spearman"):
    """RSA correlation with the null over all unique valence-label assignments (autobiographical memories).

    No subject-level p-value: the null is only used to build the group-level null (`group_null`).

    Parameters
    ----------
    rdm_model, rdm_neural, rdm_control, method
        As in `permutation_test_rsa`.
    condition_groups : numpy.ndarray, shape (n,)
        Memory ID per row.
    class_labels : numpy.ndarray, shape (n,)
        Valence category per row (constant within a memory).

    Returns
    -------
    observed_r : float
    null_distribution : numpy.ndarray, shape (n_exact_permutations,)
    """
    statistic = _make_statistic(rdm_model, rdm_neural, rdm_control, method)
    observed_r = statistic(np.arange(rdm_model.shape[0]))
    null_distribution = np.array([statistic(perm) for perm in _exact_permutations(condition_groups, class_labels)])
    return observed_r, null_distribution


def exact_test_meandiff(values, condition_groups, class_labels):
    """Null of the class-mean difference over all unique valence-label assignments (template analysis).

    Parameters
    ----------
    values : numpy.ndarray, shape (n,)
        One value per row (e.g. the template's positivity index of each memory in each session).
    condition_groups : numpy.ndarray, shape (n,)
        Memory ID per row.
    class_labels : numpy.ndarray, shape (n,)
        0 (negative) or 1 (positive) per row, constant within a memory.

    Returns
    -------
    numpy.ndarray, shape (n_exact_permutations,)
        Mean(rows labelled 1) - mean(rows labelled 0) for every assignment, i.e. the same direction as the observed
        positive-minus-negative difference.
    """
    unique_groups, positions_by_group = group_positions(condition_groups)
    n_class_1 = sum(class_labels[positions_by_group[g][0]] == 1 for g in unique_groups)
    null_distribution = []
    for class_1_members in combinations(unique_groups, n_class_1):
        in_class_1 = np.isin(condition_groups, class_1_members)
        null_distribution.append(values[in_class_1].mean() - values[~in_class_1].mean())
    return np.array(null_distribution)


# --- Group-level null ---

def group_null(subject_nulls, n_group_permutations=100_000, random_state=None):
    """Group-level null: many times, draw one value from each participant's null and average across participants.

    Parameters
    ----------
    subject_nulls : list of numpy.ndarray
        Null distribution of each participant (lengths may differ, e.g. 56 or 126 exact permutations).
    n_group_permutations : int
    random_state : int, optional

    Returns
    -------
    numpy.ndarray, shape (n_group_permutations,)
    """
    rng = np.random.default_rng(random_state)
    draws = np.empty((n_group_permutations, len(subject_nulls)))
    for s, null in enumerate(subject_nulls):
        draws[:, s] = null[rng.integers(0, len(null), size=n_group_permutations)]
    return draws.mean(axis=1)
