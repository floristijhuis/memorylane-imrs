"""Trial maps: one whole-brain activity map per memory (trial), per run.

For each run:
  1. denoise the preprocessed BOLD data (T1w space): regress out the 6 head-motion parameters and fMRIPrep's cosine
     drift terms (high-pass 1/128 Hz), and z-score each voxel over time (nilearn `clean_img`);
  2. define one window per trial: memory cue + recall period, shifted by 2 volumes (4 s) for the haemodynamic delay,
     in whole volumes (onset and end rounded to the nearest volume);
  3. average the denoised volumes within each window.

Inputs (locations in config.yaml): events files (`bids_dir`); preprocessed BOLD and confounds (`fmriprep_dir`).
Outputs (`trialmaps_dir`), per participant and session:
    sub-<label>_ses-<s>_task-retrieval_run-<r>_space-T1w_stim-<code>_desc-trialmean_bold.nii.gz   (code = first 3
    digits of `stim_desc` in the events file, e.g. 101 = negative film clip 1, 301 = negative memory 1)
    sub-<label>_ses-<s>_task-retrieval_run-<r>_trials.tsv   (trial windows: onset, duration, first volume, end volume exclusive)

Usage:
    python extract_trialmaps.py                       # all scanned participants, 8 parallel jobs
    python extract_trialmaps.py --subjects P005 --n-jobs 4
"""

import os

# one thread per job for the numerical libraries (set before importing numpy): runs are processed in parallel, and
# single-threaded sums give exactly the floating-point results of the paper's run
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import warnings
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np
import pandas as pd
from nilearn.image import clean_img

from memorylane_imrs.config import SCANNED_SUBJECTS
from memorylane_imrs.paths import path

TR = 2.0                                   # s
HRF_SHIFT = 2                              # volumes
MOTION = ["trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z"]


def trial_windows(events, n_vols):
    """One window per trial (memory cue + recall), shifted by HRF_SHIFT volumes, as volume indices [start, end)."""
    rows = []
    for stim_desc, trial in events.dropna(subset=["stim_desc"]).groupby("stim_desc"):
        cue = trial[trial["trial_type"] == "mem_cue"].iloc[0]
        recall = trial[trial["trial_type"] == "recall_cue"].iloc[0]
        onset, duration = cue["onset"], cue["duration"] + recall["duration"]
        start = int(round((onset + HRF_SHIFT * TR) / TR))
        end = int(round((onset + HRF_SHIFT * TR + duration) / TR))
        rows.append({"stim": stim_desc[:3], "stim_desc": stim_desc, "onset": onset, "duration": duration,
                     "start_volume": start, "end_volume": min(end, n_vols)})
    return pd.DataFrame(rows).sort_values("onset", ignore_index=True)


def extract_run(subject, session, run):
    """Denoise one run and save the trial maps and trial windows; returns the number of trials."""
    bold = nib.load(path("bold", subject=subject, session=session, run=run))
    confounds = pd.read_csv(path("confounds", subject=subject, session=session, run=run), sep="\t")
    events = pd.read_csv(path("events", subject=subject, session=session, run=run), sep="\t")

    # 1. denoising: motion parameters (first volume: 0) + cosine drift terms; z-score each voxel over time
    #    ('zscore' = population SD, the nilearn 0.12 default used for the paper; nilearn warns that it will change)
    regressors = confounds[MOTION].fillna(0).join(confounds.filter(regex=r"^cosine"))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The default strategy for standardize", category=DeprecationWarning)
        cleaned = clean_img(bold, detrend=False, standardize="zscore", t_r=TR, confounds=regressors.values).get_fdata()

    # 2. trial windows (consecutive windows are >= 9 volumes apart in this dataset; checked here)
    windows = trial_windows(events, cleaned.shape[-1])
    assert (windows["end_volume"] > windows["start_volume"]).all()
    assert (windows["start_volume"].values[1:] >= windows["end_volume"].values[:-1]).all(), "overlapping trials"

    # 3. average the volumes within each window
    out_dir = path("trialmap", subject=subject, session=session, run=run, stim="0").parent
    out_dir.mkdir(parents=True, exist_ok=True)
    for trial in windows.itertuples():
        trial_map = cleaned[..., np.arange(trial.start_volume, trial.end_volume)].mean(axis=-1)
        nib.save(nib.Nifti1Image(trial_map, affine=bold.affine),
                 path("trialmap", subject=subject, session=session, run=run, stim=trial.stim))
    windows.to_csv(path("trial_windows", subject=subject, session=session, run=run), sep="\t", index=False)
    return len(windows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--subjects", nargs="+", default=SCANNED_SUBJECTS, help="participant labels without 'sub-'")
    parser.add_argument("--n-jobs", type=int, default=8, help="runs processed in parallel")
    args = parser.parse_args()

    # runs without BOLD data (sub-P022, sub-P080: run 2) are skipped
    runs = [(s, ses, r) for s in args.subjects for ses in ("1", "2") for r in ("1", "2")
            if path("bold", subject=s, session=ses, run=r).exists()]
    with ProcessPoolExecutor(max_workers=args.n_jobs) as pool:
        for (s, ses, r), n in zip(runs, pool.map(extract_run, *zip(*runs))):
            print(f"sub-{s} ses-{ses} run-{r}: {n} trial maps")


if __name__ == "__main__":
    main()
