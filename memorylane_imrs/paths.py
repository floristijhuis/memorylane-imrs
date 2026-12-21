"""Data locations and file names.

Folders come from `config.yaml` (overridden by `config.local.yaml` if present); relative paths are resolved
against the repository root. File names are defined once, in `FILES`, and filled in with `path()`.

Used by: all modules, scripts and notebooks that read or write data.
"""

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_config(repo_root: Path = REPO_ROOT) -> dict:
    """Return the folder configuration as {name: Path}."""
    config = yaml.safe_load((repo_root / "config.yaml").read_text())
    local = repo_root / "config.local.yaml"
    if local.exists():
        config.update(yaml.safe_load(local.read_text()) or {})
    return {key: (Path(value) if Path(value).is_absolute() else repo_root / value)
            for key, value in config.items()}


CONFIG = load_config()

# --- File names ---
# Placeholders: {subject} (e.g. P005), {session} (1, 2), {run} (1, 2), {stim} (stimulus code, e.g. 101).
FILES = {
    # whole-brain activity map of one trial (cleaned BOLD averaged over the shifted trial window)
    "trialmap": "{trialmaps_dir}/sub-{subject}/ses-{session}/"
                "sub-{subject}_ses-{session}_task-retrieval_run-{run}_space-T1w_stim-{stim}_desc-trialmean_bold.nii.gz",
    # trial windows of one run (onset, duration, first and last volume of each trial)
    "trial_windows": "{trialmaps_dir}/sub-{subject}/ses-{session}/sub-{subject}_ses-{session}_task-retrieval_run-{run}_trials.tsv",
    # individual atlas: Schaefer-100 (7-network order) + 7 bilateral subcortical structures (107 regions), BOLD resolution
    "atlas": "{atlas_dir}/sub-{subject}/sub-{subject}_space-T1w_seg-Schaefer100P7N_res-boldref_desc-Aseg_dseg.nii.gz",
    # name of every atlas label (BIDS lookup table)
    "atlas_labels": "{atlas_dir}/seg-Schaefer100P7N_desc-Aseg_dseg.tsv",
    # brain mask of one participant: inside the brain in every run (2_feature_extraction/make_brain_masks.py)
    "brain_mask": "{mask_dir}/sub-{subject}/sub-{subject}_space-T1w_res-boldref_desc-allruns_mask.nii.gz",
    # fMRIPrep brain mask of one run
    "run_mask": "{fmriprep_dir}/sub-{subject}/ses-{session}/func/"
                "sub-{subject}_ses-{session}_task-retrieval_run-{run}_space-T1w_desc-brain_mask.nii.gz",
    # per-run quality-control table (2_feature_extraction/summarize_mriqc.py) and its MRIQC inputs
    "qc_table": "{qc_dir}/mriqc_runs.tsv",
    "mriqc_iqms": "{mriqc_dir}/sub-{subject}/ses-{session}/func/sub-{subject}_ses-{session}_task-retrieval_run-{run}_bold.json",
    "mriqc_timeseries": "{mriqc_dir}/sub-{subject}/ses-{session}/func/"
                        "sub-{subject}_ses-{session}_task-retrieval_run-{run}_timeseries.tsv",
    # inputs of the trial maps (2_feature_extraction/extract_trialmaps.py)
    "events": "{bids_dir}/sub-{subject}/ses-{session}/func/sub-{subject}_ses-{session}_task-retrieval_run-{run}_events.tsv",
    "bold": "{fmriprep_dir}/sub-{subject}/ses-{session}/func/"
            "sub-{subject}_ses-{session}_task-retrieval_run-{run}_space-T1w_desc-preproc_bold.nii.gz",
    "confounds": "{fmriprep_dir}/sub-{subject}/ses-{session}/func/"
                 "sub-{subject}_ses-{session}_task-retrieval_run-{run}_desc-confounds_timeseries.tsv",
    # fMRIPrep outputs used to build the atlases (2_feature_extraction/make_atlases.py)
    "t1w": "{fmriprep_dir}/sub-{subject}/ses-1/anat/sub-{subject}_ses-1_desc-preproc_T1w.nii.gz",
    "mni_to_t1w": "{fmriprep_dir}/sub-{subject}/ses-1/anat/"
                  "sub-{subject}_ses-1_from-MNI152NLin2009cAsym_to-T1w_mode-image_xfm.h5",
    "aseg": "{fmriprep_dir}/sub-{subject}/ses-1/anat/sub-{subject}_ses-1_desc-aseg_dseg.nii.gz",
    "boldref": "{fmriprep_dir}/sub-{subject}/ses-1/func/"
               "sub-{subject}_ses-1_task-retrieval_run-1_space-T1w_boldref.nii.gz",
}


def path(kind: str, **fields) -> Path:
    """Return the path of a file of type `kind` (a key of `FILES`), with the placeholders filled in."""
    folders = {f"{name}": value for name, value in CONFIG.items()}
    return Path(FILES[kind].format(**folders, **fields))
