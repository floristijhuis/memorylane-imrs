# 1. Preprocessing

From raw BIDS (OpenNeuro) to FreeSurfer, fMRIPrep and MRIQC outputs, run with
[neuro-utils v1.0.0](https://github.com/floristijhuis/neuro-utils/tree/v1.0.0):

```bash
pip install "git+https://github.com/floristijhuis/neuro-utils@v1.0.0"

neuro-utils freesurfer  -c 1_preprocessing/preproc.yaml
neuro-utils fmriprep    -c 1_preprocessing/preproc.yaml   # reuses the FreeSurfer outputs
neuro-utils mriqc       -c 1_preprocessing/preproc.yaml
neuro-utils mriqc-group -c 1_preprocessing/preproc.yaml
```

Edit the paths in `preproc.yaml` first. Versions: FreeSurfer 7.3.0, fMRIPrep 25.2.3 (fieldmap-less SyN-SDC; the
acquired fieldmaps were not used), MRIQC 24.1.0.dev0. The outputs are not shared.
