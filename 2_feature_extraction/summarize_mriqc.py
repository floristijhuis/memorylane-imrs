"""Quality-control table: one row per functional run, from MRIQC outputs and the visual quality ratings.

Per run: tSNR, mean and max framewise displacement (FD), % of volumes with FD > 0.2 mm, and the maximum absolute
translation (mm) and rotation (rad) per axis relative to the reference volume; plus the rating and notes of the visual
inspection (MRIQC reports and carpet plots). The exclusion for head motion is applied in
`3_analysis/0_quality_check.ipynb`.

Inputs (locations in config.yaml): MRIQC outputs (`mriqc_dir`): sub-*_ses-*_task-retrieval_run-*_bold.json (IQMs)
and _timeseries.tsv (motion parameters, FD); the visual ratings (`visual_qc_file`).
Output (`qc_dir`): mriqc_runs.tsv + mriqc_runs.json (column descriptions).

Usage:
    python summarize_mriqc.py
"""

import json

import pandas as pd

from memorylane_imrs.config import SCANNED_SUBJECTS
from memorylane_imrs.paths import CONFIG, path

COLUMNS = {
    "subject": "Participant label (without 'sub-').",
    "session": "Scan session (1 = before, 2 = after imagery rescripting).",
    "run": "Run within the session.",
    "tsnr": "Temporal signal-to-noise ratio (MRIQC 'tsnr').",
    "mean_fd": "Mean framewise displacement in mm (MRIQC 'fd_mean').",
    "max_fd": "Maximum framewise displacement in mm.",
    "fd_perc": "Percentage of volumes with framewise displacement > 0.2 mm (of all volumes but the first).",
    "max_trans_x": "Maximum absolute translation in x relative to the reference volume (mm).",
    "max_trans_y": "Maximum absolute translation in y relative to the reference volume (mm).",
    "max_trans_z": "Maximum absolute translation in z relative to the reference volume (mm).",
    "max_rot_x": "Maximum absolute rotation around x relative to the reference volume (rad).",
    "max_rot_y": "Maximum absolute rotation around y relative to the reference volume (rad).",
    "max_rot_z": "Maximum absolute rotation around z relative to the reference volume (rad).",
    "visual_quality": "Rating after visual inspection of the MRIQC report (excellent, good, acceptable, poor, exclude, "
                      "or two adjacent levels). Not used for exclusion.",
    "visual_notes": "Notes of the visual inspection.",
}


def run_metrics(subject, session, run):
    """Quality metrics of one run, or None if the run does not exist."""
    iqm_file = path("mriqc_iqms", subject=subject, session=session, run=run)
    if not iqm_file.exists():
        return None
    iqms = json.loads(iqm_file.read_text())
    timeseries = pd.read_csv(path("mriqc_timeseries", subject=subject, session=session, run=run), sep="\t",
                             na_values="n/a")
    fd = timeseries["framewise_displacement"]          # NaN for the first volume
    row = {"subject": subject, "session": int(session), "run": int(run), "tsnr": iqms["tsnr"],
           "mean_fd": iqms["fd_mean"], "max_fd": fd.max(), "fd_perc": (fd > 0.2).sum() / (len(fd) - 1) * 100}
    for axis in "xyz":
        row[f"max_trans_{axis}"] = timeseries[f"trans_{axis}"].abs().max()
    for axis in "xyz":
        row[f"max_rot_{axis}"] = timeseries[f"rot_{axis}"].abs().max()
    return row


def main():
    rows = [r for subject in SCANNED_SUBJECTS for session in ("1", "2") for run in ("1", "2")
            if (r := run_metrics(subject, session, run)) is not None]
    qc = pd.DataFrame(rows)

    # visual ratings, made per run on the MRIQC reports
    visual = pd.read_csv(CONFIG["visual_qc_file"], dtype={"subject": str})
    visual = visual.rename(columns={"quality": "visual_quality", "notes": "visual_notes"})
    qc = qc.merge(visual[["subject", "session", "run", "visual_quality", "visual_notes"]],
                  on=["subject", "session", "run"], how="left", validate="one_to_one")
    assert qc["visual_quality"].notna().all()

    out = path("qc_table")
    out.parent.mkdir(parents=True, exist_ok=True)
    qc[list(COLUMNS)].to_csv(out, sep="\t", index=False, na_rep="n/a")
    out.with_suffix(".json").write_text(json.dumps({k: {"Description": v} for k, v in COLUMNS.items()}, indent=2))
    print(f"{len(qc)} runs of {qc['subject'].nunique()} participants -> {out}")


if __name__ == "__main__":
    main()
