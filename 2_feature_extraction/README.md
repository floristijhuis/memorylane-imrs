# 2. Feature extraction

From the preprocessed data to the inputs of the analyses (shared on Zenodo). All scripts process all 20 scanned
participants, including the two excluded for head motion (sub-P060, sub-P073); the analyses (`3_analysis/`) use
only the 18 included participants (`included` column of the OpenNeuro `participants.tsv`).

| Script | Does | Output |
|---|---|---|
| `summarize_mriqc.py` | per run (all 20 scanned participants): tSNR, mean/max framewise displacement (FD), % volumes FD > 0.2 mm, max absolute translation/rotation per axis (MRIQC) + rating and notes of the visual inspection; the exclusion itself is in `3_analysis/0_quality_check.ipynb` | `mriqc_runs.tsv` + `.json` |
| `make_atlases.py` | Schaefer-100 7-network atlas (TemplateFlow, MNI152NLin2009cAsym) warped to each participant's T1w (fMRIPrep transform) + 7 bilateral subcortical structures from the participant's aseg = 107 ROIs, resampled to BOLD resolution (all nearest neighbour) | individual atlases + label table (`*_dseg.tsv`) |
| `extract_trialmaps.py` | per run: nuisance regression (6 motion parameters + fMRIPrep cosine terms, high-pass 128 s) and voxel-wise z-scoring over time; per trial: mean of the volumes in the memory cue + recall window, shifted by 2 volumes (4 s) | whole-brain trial maps named by stimulus code (`stim-101`) + trial windows per run (`*_trials.tsv`) |
| `make_brain_masks.py` | per participant: intersection of the fMRIPrep brain masks of all runs (T1w space, BOLD resolution); the analyses use only voxels inside it | brain masks |
| `export_zenodo.py` | packs the outputs above as zip archives (Zenodo: max. 100 files per record) with a README and `dataset_description.json`; unzipped into `data/zenodo/` they match `config.yaml` | Zenodo record |
