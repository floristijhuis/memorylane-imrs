"""Brain mask per participant: voxels inside the fMRIPrep brain mask of every available run.

All runs are in T1w space at BOLD resolution (same grid as the trial maps and atlases). The analyses only use voxels
inside this mask (`memorylane_imrs.data_loading.load_brain_mask`), so every voxel has data in every run.

Inputs (locations in config.yaml): fMRIPrep run masks (`fmriprep_dir`),
sub-*_ses-*_task-retrieval_run-*_space-T1w_desc-brain_mask.nii.gz.
Outputs (`mask_dir`): sub-<label>/sub-<label>_space-T1w_res-boldref_desc-allruns_mask.nii.gz

Usage:
    python make_brain_masks.py                       # all scanned participants
    python make_brain_masks.py --subjects P005 P010
"""

import argparse

import nibabel as nib
import numpy as np

from memorylane_imrs.config import SCANNED_SUBJECTS
from memorylane_imrs.paths import path


def intersect_run_masks(subject):
    """Intersection of the brain masks of all available runs (sub-P022 and sub-P080: run 1 of each session only)."""
    masks = [nib.load(f) for session in ("1", "2") for run in ("1", "2")
             if (f := path("run_mask", subject=subject, session=session, run=run)).exists()]
    if not masks:
        raise FileNotFoundError(f"No brain masks found for sub-{subject}.")
    inside = np.all([mask.get_fdata() > 0 for mask in masks], axis=0)
    return nib.Nifti1Image(inside.astype(np.uint8), masks[0].affine, masks[0].header), len(masks)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--subjects", nargs="+", default=SCANNED_SUBJECTS, help="participant labels without 'sub-'")
    args = parser.parse_args()

    for subject in args.subjects:
        mask, n_runs = intersect_run_masks(subject)
        out = path("brain_mask", subject=subject)
        out.parent.mkdir(parents=True, exist_ok=True)
        nib.save(mask, out)
        print(f"sub-{subject}: {n_runs} runs, {int(mask.get_fdata().sum())} voxels -> {out.name}")


if __name__ == "__main__":
    main()
