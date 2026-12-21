"""Load trial-level activity maps, brain masks and atlases, and build trial-by-voxel matrices.

Inputs (locations in `memorylane_imrs.paths`; made in `2_feature_extraction/`): whole-brain trial maps per run, and
per participant a brain mask and an atlas, all in T1w space at BOLD resolution. The main output is a
(trials x voxels) matrix per participant: z-scored per run, then averaged across the two runs of each session.

Used by: the analysis notebooks with neural data (`3_analysis/2a_*` to `7_*`).
"""

import logging
import warnings

import nibabel as nib
import numpy as np
from nilearn.image import concat_imgs
from nilearn.maskers import NiftiMasker

from memorylane_imrs.paths import path

log = logging.getLogger(__name__)

SESSIONS = ["1", "2"]
RUNS = ["1", "2"]


# --- Masks and atlases ---

def load_brain_mask(subject):
    """Brain mask of one participant: voxels inside the fMRIPrep brain mask of every run.

    Made by `2_feature_extraction/make_brain_masks.py`.

    Parameters
    ----------
    subject : str
        Participant label without 'sub-' (e.g. 'P005').

    Returns
    -------
    nibabel.Nifti1Image
        Binary mask (uint8) in T1w space at BOLD resolution.
    """
    return nib.load(path("brain_mask", subject=subject))


def load_atlas(subject):
    """Individual atlas of one participant (107 regions) at BOLD resolution.

    Parameters
    ----------
    subject : str
        Participant label without 'sub-'.

    Returns
    -------
    nibabel.Nifti1Image
        Label image: Schaefer-100 regions (1-100) and 7 bilateral subcortical structures.
    """
    return nib.load(path("atlas", subject=subject))


def atlas_labels(atlas_img, mask_img):
    """Region label of every voxel inside the mask, in the same voxel order as `get_trial_matrix`.

    Parameters
    ----------
    atlas_img : nibabel.Nifti1Image
        Atlas from `load_atlas`.
    mask_img : nibabel.Nifti1Image
        Brain mask from `load_brain_mask`.

    Returns
    -------
    numpy.ndarray, shape (n_voxels,)
        Region label per voxel (0 = no region).
    """
    masker = NiftiMasker(mask_img=mask_img, standardize=False)
    return masker.fit_transform(atlas_img).ravel()


# --- Trial maps ---

def load_trial_maps(subject, stimuli):
    """Trial maps of the given memories, per run.

    Parameters
    ----------
    subject : str
        Participant label without 'sub-'.
    stimuli : list of str
        Stimulus codes (e.g. '101'), in the order in which they should appear in the matrix.

    Returns
    -------
    dict
        {(session, run): 4D image with one volume per memory}, or None for a run that is not available
        (sub-P022 and sub-P080 have only run 1 in both sessions).
    """
    trial_maps = {}
    for session in SESSIONS:
        for run in RUNS:
            files = [path("trialmap", subject=subject, session=session, run=run, stim=stim) for stim in stimuli]
            if all(f.exists() for f in files):
                trial_maps[(session, run)] = nib.funcs.concat_images([nib.load(f) for f in files])
            else:
                log.warning(f"sub-{subject} ses-{session} run-{run}: trial maps missing, run skipped")
                trial_maps[(session, run)] = None
    return trial_maps


def get_trial_matrix(trial_maps, mask_img, n_stim):
    """Trial-by-voxel matrix: z-scored per run, then averaged across the runs of each session.

    Parameters
    ----------
    trial_maps : dict
        Output of `load_trial_maps`.
    mask_img : nibabel.Nifti1Image
        Brain mask from `load_brain_mask`; defines the voxels (columns).
    n_stim : int
        Number of memories per run (volumes per image).

    Returns
    -------
    numpy.ndarray, shape (2 * n_stim, n_voxels)
        Rows: session 1 memories, then session 2 memories, in the order of `stimuli` in `load_trial_maps`.
    """
    available = [(session, run, img) for (session, run), img in trial_maps.items() if img is not None]

    # z-score each voxel across the loaded memories within each run (removes run-level mean/variance differences)
    run_labels = np.repeat(np.arange(len(available)), n_stim)
    masker = NiftiMasker(mask_img=mask_img, standardize="zscore", runs=run_labels)
    with warnings.catch_warnings():         # 'zscore' (population SD) is used on purpose, as in the paper
        warnings.filterwarnings("ignore", message="The default strategy for standardize", category=DeprecationWarning)
        patterns = masker.fit_transform(concat_imgs([img for _, _, img in available]))
    patterns = patterns.reshape(len(available), n_stim, -1)

    # average the runs within each session (a single run is used as is)
    session_means = []
    for session in SESSIONS:
        runs_of_session = [i for i, (s, _, _) in enumerate(available) if s == session]
        session_means.append(patterns[runs_of_session].mean(axis=0))
    return np.concatenate(session_means)


# --- Shortcuts for the analyses ---

def load_patterns(subject, stimuli):
    """Trial-by-voxel matrix of the given memories (z-scored per run, averaged per session; see `get_trial_matrix`).

    Parameters
    ----------
    subject : str
        Participant label without 'sub-'.
    stimuli : list of str
        Stimulus codes; rows are session 1 then session 2, each in this order.

    Returns
    -------
    numpy.ndarray, shape (2 * len(stimuli), n_voxels)
    """
    return get_trial_matrix(load_trial_maps(subject, stimuli), load_brain_mask(subject), len(stimuli))


def load_voxel_rois(subject):
    """ROI label of every voxel (columns of `load_patterns`), 0 = no ROI."""
    return atlas_labels(load_atlas(subject), load_brain_mask(subject)).astype(int)
