"""Zenodo record: the outputs of 2_feature_extraction as zip archives, with a README and metadata.

Zenodo allows at most 100 files per record, so each output folder becomes one zip archive with that folder at its top
level. Unzipped into one folder (`data/zenodo/` in config.yaml), the archives give the layout the analyses expect.

    trialmaps.zip     trialmaps/sub-*/ses-*/ (trial maps + trial windows per run)       <- extract_trialmaps.py
    atlas.zip         atlas/ (individual atlases + label table)                         <- make_atlases.py
    brain_masks.zip   brain_masks/sub-*/ (brain mask per participant)                   <- make_brain_masks.py
    qc.zip            qc/ (quality-control table per run)                               <- summarize_mriqc.py
    README.md, dataset_description.json

Hidden files (e.g. macOS .DS_Store) are skipped.

Inputs (locations in config.yaml): `trialmaps_dir`, `atlas_dir`, `mask_dir`, `qc_dir`.

Usage:
    python export_zenodo.py /path/to/export_folder
"""

import argparse
import json
import zipfile
from pathlib import Path

from memorylane_imrs.paths import CONFIG

OPENNEURO_DOI = "10.18112/openneuro.ds009121.v1.0.0"
CODE_URL = "https://github.com/floristijhuis/memorylane-imrs"

README = f"""# MemoryLane: trial-level fMRI activity maps, brain masks and individual atlases

Derived data of the MemoryLane study: fMRI of the recall of emotional film clips and autobiographical memories,
before and after imagery rescripting. Raw data (BIDS): OpenNeuro, https://doi.org/{OPENNEURO_DOI}. Code that made
these files and the analyses of the paper: {CODE_URL}.

All 20 scanned participants are included; the analyses of the paper use the 18 with `included = yes` in the
OpenNeuro `participants.tsv` (sub-P060 and sub-P073 were excluded for head motion). All images are in each
participant's T1w space at the resolution of the BOLD data (3 x 3 x 3.3 mm).

## Contents (unzip all archives into one folder)

- `trialmaps/sub-<label>/ses-<1|2>/`
  - `..._task-retrieval_run-<1|2>_space-T1w_stim-<code>_desc-trialmean_bold.nii.gz`: activity map of one trial.
    The preprocessed BOLD data (fMRIPrep) were denoised (6 motion parameters and cosine drift terms regressed out,
    each voxel z-scored over time); the map is the mean of the volumes in the trial window (memory cue + recall,
    shifted by 4 s). `<code>`: first three digits of `stim_desc` in the OpenNeuro events files (101-110 negative and
    201-210 positive film clips, 301-305 negative and 306-310 positive autobiographical memories, 401 shared memory
    of an earlier stress test).
  - `..._task-retrieval_run-<1|2>_trials.tsv`: trial windows of the run (onset and duration in s, first volume and
    end volume (exclusive), counted from 0).
- `atlas/sub-<label>/sub-<label>_space-T1w_seg-Schaefer100P7N_res-boldref_desc-Aseg_dseg.nii.gz`: individual
  atlas, 107 regions: Schaefer-100 (7-network order; MNI152NLin2009cAsym atlas warped with the fMRIPrep transform) and
  7 bilateral subcortical structures from the participant's FreeSurfer segmentation. Labels:
  `atlas/seg-Schaefer100P7N_desc-Aseg_dseg.tsv`.
- `brain_masks/sub-<label>/sub-<label>_space-T1w_res-boldref_desc-allruns_mask.nii.gz`: brain mask, voxels inside
  the fMRIPrep brain mask of every run.
- `qc/mriqc_runs.tsv`: quality metrics per run (MRIQC) and visual quality ratings; columns in
  `qc/mriqc_runs.json`.

Preprocessing: FreeSurfer 7.3.0, fMRIPrep 25.2.3 and MRIQC 24.1.0.dev0; settings in the code repository
(`1_preprocessing/`).

Runs without data: run 2 of both sessions of sub-P022 and sub-P080. Run 2 of session 2 of sub-P073 ended early
(17 trials).

## License

CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/): free to share and adapt, with attribution (cite this
record and the paper it accompanies).
"""

DESCRIPTION = {
    "Name": "MemoryLane: trial-level fMRI activity maps, brain masks and individual atlases",
    "BIDSVersion": "1.10.0",
    "DatasetType": "derivative",
    "License": "CC-BY-4.0",
    "GeneratedBy": [{"Name": "memorylane-imrs", "CodeURL": CODE_URL},
                    {"Name": "FreeSurfer", "Version": "7.3.0"},
                    {"Name": "fMRIPrep", "Version": "25.2.3"},
                    {"Name": "MRIQC", "Version": "24.1.0.dev0+gd5b13cb5.d20240826"}],
    "SourceDatasets": [{"DOI": f"doi:{OPENNEURO_DOI}", "URL": f"https://doi.org/{OPENNEURO_DOI}"}],
}


def _files(folder):
    """All non-hidden files below `folder`, sorted."""
    folder = Path(folder)
    return sorted(f for f in folder.rglob("*")
                  if f.is_file() and not any(p.startswith(".") for p in f.relative_to(folder).parts))


def write_zip(out_dir, name, members):
    """Zip {archive path: file} as out_dir/<name>.zip (already-compressed .gz files are stored, not recompressed)."""
    with zipfile.ZipFile(out_dir / f"{name}.zip", "w") as archive:
        for arcname, file in members.items():
            compression = zipfile.ZIP_STORED if arcname.endswith(".gz") else zipfile.ZIP_DEFLATED
            archive.write(file, arcname, compress_type=compression)
    print(f"{name}.zip: {len(members)} files")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out_dir", type=Path, help="folder for the record (created if needed)")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for name, key in [("trialmaps", "trialmaps_dir"), ("atlas", "atlas_dir"), ("brain_masks", "mask_dir"),
                      ("qc", "qc_dir")]:
        folder = CONFIG[key]
        write_zip(args.out_dir, name, {f"{name}/{f.relative_to(folder)}": f for f in _files(folder)})

    (args.out_dir / "README.md").write_text(README)
    (args.out_dir / "dataset_description.json").write_text(json.dumps(DESCRIPTION, indent=4) + "\n")
    print(f"record written to {args.out_dir}")


if __name__ == "__main__":
    main()
