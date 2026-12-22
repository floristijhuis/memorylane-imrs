# memorylane-imrs

Analysis code for:

> Tijhuis, F. B., Stemerding, L. E., Farkas, D., Lancee, J., Freund, I. M., Kindt, M., & Visser, R. M.
> (in preparation). *The neural affective signature of negative autobiographical memories shifts following rescripting*.

Participants recalled emotional film clips and autobiographical memories during fMRI, before and after
Imagery Rescripting (ImRs) of one or two negative memories. We derive individual neural valence templates from
film-clip recall, test whether they generalize to autobiographical memories, and test whether rescripted
memories shift towards the positive template.

## Data

| What | Where | Used by |
|---|---|---|
| Raw MRI (BIDS), task events, behavioural phenotype files | OpenNeuro: [10.18112/openneuro.ds009121.v1.0.0](https://doi.org/10.18112/openneuro.ds009121.v1.0.0) | `1_preprocessing` (images), `2_feature_extraction` (events), `3_analysis` (tabular files only, see below) |
| Whole-brain trial-level activity maps, brain masks, individual atlases, per-run quality-control table | Zenodo: [10.5281/zenodo.24310036](https://doi.org/10.5281/zenodo.24310036) | `3_analysis` |
| Preprocessed data (FreeSurfer, fMRIPrep, MRIQC) | not shared; re-create with `1_preprocessing` | `2_feature_extraction` |

**What `3_analysis` takes from OpenNeuro.** All neural data come from the Zenodo record. From OpenNeuro, the analyses
read only these small text files, not the MRI images (for each notebook, see [`3_analysis/README.md`](3_analysis/README.md)):

| OpenNeuro file | Content used | Notebooks |
|---|---|---|
| `participants.tsv` | scanned participants and the `included` column (final sample) | all (read when `memorylane_imrs.config` is imported) |
| `phenotype/imrs_session.tsv` | which memories were rescripted | all (read when `memorylane_imrs.config` is imported) |
| | distress and vividness at the start and end of rescripting | `5` |
| `sub-*/ses-*/func/*_events.tsv` | in-scanner ratings (valence, arousal, vividness) of every memory | `1`, `2b`, `3b`, `4b`, `5`, `6a`, `6b` |
| | recall durations | `0` |

The notebooks also download a few public reference files on the first run (nilearn cache): the Schaefer-100 labels,
the fsaverage5 surface and the Schaefer-100 fsaverage5 annotations (for the brain-map figures).

## Pipeline

```
RAW (OpenNeuro)
  │  1_preprocessing      neuro-utils: FreeSurfer 7.3.0, fMRIPrep 25.2.3, MRIQC 24
PREPROCESSED (re-created locally)
  │  2_feature_extraction  motion QC, individual atlases, denoising + trial-level activity maps
TRIAL MAPS (Zenodo)
  │  3_analysis            one notebook per part of the Results
RESULTS (statistics, figures, Source Data)
```

- **Reproduce the results** (minutes to hours): download the Zenodo record and the tabular files of the OpenNeuro
  dataset (`participants.tsv`, `phenotype/`, `*_events.tsv`: a few MB; the images (13 GB) are not needed), set the
  paths in `config.yaml`, and run the notebooks in `3_analysis/`.
- **Rebuild from raw data** (days of compute): run `1_preprocessing` with
  [neuro-utils v1.0.0](https://github.com/floristijhuis/neuro-utils/tree/v1.0.0), then `2_feature_extraction`, then `3_analysis`.
  fMRIPrep is not bit-for-bit reproducible across machines, so results may differ minimally.

## Repository layout

```
memorylane_imrs/        shared Python package (data loading, RDMs, valence templates, permutation tests, plotting)
  figures/              page layout of the paper figures (plotting.py draws the data panels; see figures/__init__.py)
1_preprocessing/        neuro-utils configuration
2_feature_extraction/   scripts from preprocessed data to trial-level activity maps
3_analysis/             analysis notebooks (one per Results section)
config.yaml             paths to the data (copy to config.local.yaml for your own paths)
environment.yml         software environment
```

## Installation

```bash
conda env create -f environment.yml      # also installs the memorylane_imrs package (editable)
conda activate memorylane-imrs
```

## License

MIT (see `LICENSE`).

## Contact

Floris Tijhuis, University of Amsterdam, f.b.tijhuis@uva.nl
