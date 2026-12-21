"""Individual atlases: Schaefer-100 (7 networks) + 7 subcortical structures, in T1w space at BOLD resolution.

For each participant:
  1. warp the Schaefer-100 7-network atlas (TemplateFlow, MNI152NLin2009cAsym, 1 mm) to the participant's T1w with
     fMRIPrep's MNI-to-T1w transform (nearest neighbour);
  2. add 7 bilateral subcortical structures from the participant's fMRIPrep aseg (labels 101-107; only voxels not
     already labelled by the cortical atlas);
  3. resample to the grid of the BOLD data in T1w space (ses-1 run-1 boldref; nearest neighbour).

Inputs (locations in config.yaml): fMRIPrep outputs (`fmriprep_dir`); the template is downloaded from TemplateFlow.
Outputs (`atlas_dir`): sub-<label>/sub-<label>_space-T1w_seg-Schaefer100P7N_res-boldref_desc-Aseg_dseg.nii.gz
and the label table seg-Schaefer100P7N_desc-Aseg_dseg.tsv.

Usage:
    python make_atlases.py                       # all scanned participants
    python make_atlases.py --subjects P005 P010
"""

import argparse
import hashlib
import urllib.request
from pathlib import Path

import ants
import numpy as np
import pandas as pd
from nilearn import datasets

from memorylane_imrs import atlas
from memorylane_imrs.config import SCANNED_SUBJECTS
from memorylane_imrs.paths import path

TEMPLATE_URL = ("https://templateflow.s3.amazonaws.com/tpl-MNI152NLin2009cAsym/"
                "tpl-MNI152NLin2009cAsym_res-01_atlas-Schaefer2018_desc-100Parcels7Networks_dseg.nii.gz")
TEMPLATE_MD5 = "91732aae8643bfa7c05515c92156f7d7"

# FreeSurfer aseg labels (left, right) of the subcortical structures, in the order of atlas labels 101-107
ASEG_LABELS = {
    "Hippocampus": [17, 53],
    "Amygdala": [18, 54],
    "Thalamus": [10, 49],
    "Caudate": [11, 50],
    "Putamen": [12, 51],
    "Pallidum": [13, 52],
    "Accumbens": [26, 58],
}
assert list(ASEG_LABELS) == atlas.SUBCORTICAL_NAMES


def fetch_template():
    """Download (once, to the nilearn data folder) the Schaefer-100 7-network MNI atlas; check its checksum."""
    template = Path(datasets.get_data_dirs()[0]) / "templateflow" / Path(TEMPLATE_URL).name
    if not template.exists():
        template.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(TEMPLATE_URL, template)
    if hashlib.md5(template.read_bytes()).hexdigest() != TEMPLATE_MD5:
        raise ValueError(f"{template} differs from the TemplateFlow file; delete it and retry.")
    return template


def make_atlas(subject, template):
    """Atlas of one participant (steps 1-3 above), as an ANTs image on the BOLD grid."""
    # 1. cortical parcels: MNI -> T1w
    t1w = ants.image_read(str(path("t1w", subject=subject)))
    cortical = ants.apply_transforms(fixed=t1w, moving=ants.image_read(str(template)),
                                     transformlist=[str(path("mni_to_t1w", subject=subject))],
                                     interpolator="nearestNeighbor")
    labels = cortical.numpy()
    assert labels.max() == atlas.N_CORTICAL

    # 2. subcortical structures from the participant's aseg, only where no cortical parcel was assigned
    aseg = ants.image_read(str(path("aseg", subject=subject))).numpy()
    for i, aseg_labels in enumerate(ASEG_LABELS.values()):
        voxels = np.isin(aseg, aseg_labels) & (labels == 0)
        assert voxels.any(), (subject, i)
        labels[voxels] = atlas.N_CORTICAL + 1 + i
    combined = ants.from_numpy(labels, origin=cortical.origin, spacing=cortical.spacing,
                               direction=cortical.direction)

    # 3. BOLD resolution
    boldref = ants.image_read(str(path("boldref", subject=subject)))
    return ants.resample_image_to_target(combined, boldref, interp_type="nearestNeighbor")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--subjects", nargs="+", default=SCANNED_SUBJECTS, help="participant labels without 'sub-'")
    args = parser.parse_args()

    template = fetch_template()

    for subject in args.subjects:
        out = path("atlas", subject=subject)
        out.parent.mkdir(parents=True, exist_ok=True)
        ants.image_write(make_atlas(subject, template), str(out))
        print(f"sub-{subject}: {out.name}")

    # label table: index, name, network (cortex) or 'Subcortex'
    names = atlas.roi_names()
    networks = list(atlas.cortical_networks()) + ["Subcortex"] * len(atlas.SUBCORTICAL_NAMES)
    pd.DataFrame({"index": list(names), "name": list(names.values()), "network": networks}).to_csv(
        path("atlas_labels"), sep="\t", index=False)
    print(f"labels: {path('atlas_labels')}")


if __name__ == "__main__":
    main()
