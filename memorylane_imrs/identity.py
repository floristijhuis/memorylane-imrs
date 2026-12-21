"""Identity index: how much more similar a memory's pattern is to itself across sessions than to the other memories.

For one participant and ROI (or mask), R[i, j] is the Pearson correlation between memory i in session 1 and memory j in
session 2. The identity index of memory i is R[i, i] minus the mean of the other correlations in row i and column i.
The participant-level null distribution of the mean identity index comes from permuting the session-2 memory labels
(the columns of R).

Used by: `3_analysis/7_*`.
"""

import numpy as np


def cross_session_similarity(patterns, n_memories):
    """Correlation of every session-1 pattern with every session-2 pattern.

    Parameters
    ----------
    patterns : numpy.ndarray, shape (2 * n_memories, n_voxels)
        Session 1, then session 2, memories in the same order (`data_loading.load_patterns`).
    n_memories : int

    Returns
    -------
    numpy.ndarray, shape (n_memories, n_memories)
        Rows = session 1, columns = session 2.
    """
    return np.corrcoef(patterns[:n_memories], patterns[n_memories:])[:n_memories, n_memories:]


def identity_index(R, column_order=None):
    """Identity index of each memory.

    Parameters
    ----------
    R : numpy.ndarray, shape (n, n)
        Output of `cross_session_similarity`.
    column_order : numpy.ndarray, shape (n_permutations, n), optional
        Permutations of the session-2 labels: then the identity indices for each permutation.

    Returns
    -------
    numpy.ndarray, shape (n,) or (n_permutations, n)
    """
    n = len(R)
    rows = np.arange(n)
    cols = rows if column_order is None else column_order
    same = R[rows, cols]
    # mean of the other cells in row i and in (the permuted) column i
    others = (R.sum(axis=1)[rows] + R.sum(axis=0)[cols] - 2 * same) / (2 * (n - 1))
    return same - others


def subject_identity(patterns, n_memories, masks, n_permutations=10_000, random_state=None):
    """Identity index of every memory, and the null distribution of the mean, per mask.

    Parameters
    ----------
    patterns : numpy.ndarray, shape (2 * n_memories, n_voxels)
    n_memories : int
    masks : dict
        {unit: boolean voxel mask} (e.g. the combined mask and each ROI).
    n_permutations : int
    random_state : int, optional
        Seed of the permutations (the same permutations for every mask).

    Returns
    -------
    dict
        {unit: {'ii': identity index per memory (n_memories,), 'null': mean identity index per permutation}}.
    """
    rng = np.random.default_rng(random_state)
    column_order = np.array([rng.permutation(n_memories) for _ in range(n_permutations)])
    out = {}
    for unit, mask in masks.items():
        R = cross_session_similarity(patterns[:, mask], n_memories)
        out[unit] = {"ii": identity_index(R), "null": identity_index(R, column_order).mean(axis=1)}
    return out
