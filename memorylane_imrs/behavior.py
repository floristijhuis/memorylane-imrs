"""Subjective ratings of the memories, from the OpenNeuro dataset.

In-scanner ratings (events files): each memory was rated after recall on 0-10 scales (valence: 0 = very negative,
10 = very positive; shown on screen as -5 to 5). A rating that was not confirmed in time is taken from the final slider
position (`*_miss` columns).
ImRs-session ratings (`phenotype/imrs_session.tsv`): distress and vividness (0-100) of each rescripted memory at the
start and end of rescripting.

Used by: the analysis notebooks with subjective ratings (`3_analysis/1_*`, `2b_*`, `3b_*`, `4b_*`, `5_*`, `6a_*`, `6b_*`).
"""

import numpy as np
import pandas as pd

from memorylane_imrs.paths import CONFIG, path

RATINGS = {"valence": "val", "arousal": "aro", "vividness": "vivid"}


def load_ratings(subjects):
    """Ratings of every trial: one row per participant, session, run and memory.

    Parameters
    ----------
    subjects : list of str
        Participant labels without 'sub-'.

    Returns
    -------
    pandas.DataFrame
        Columns subject, session, run, stim (stimulus code, e.g. '101'), valence, arousal, vividness (an unconfirmed
        rating is taken from the final slider position).
    """
    rows = []
    for subject in subjects:
        for session in ("1", "2"):
            for run in ("1", "2"):
                events_file = path("events", subject=subject, session=session, run=run)
                if not events_file.exists():
                    continue
                events = pd.read_csv(events_file, sep="\t")
                ratings = events[events["trial_type"] == "ratings"]
                table = pd.DataFrame({"subject": subject, "session": int(session), "run": int(run),
                                      "stim": ratings["stim_desc"].str[:3].to_numpy()})
                for name, code in RATINGS.items():
                    response = ratings[f"resp_{code}_mem"].to_numpy(dtype=float)
                    table[name] = np.where(np.isnan(response), ratings[f"resp_{code}_mem_miss"], response)
                rows.append(table)
    return pd.concat(rows, ignore_index=True)


def session_ratings(ratings, subject, stimuli, rating):
    """One rating per trial pattern: averaged over the runs of a session; session 1, then session 2.

    Parameters
    ----------
    ratings : pandas.DataFrame
        Output of `load_ratings`.
    subject : str
    stimuli : list of str
        Stimulus codes, in the order of the trial patterns (`data_loading.load_patterns`).
    rating : {'valence', 'arousal', 'vividness'}

    Returns
    -------
    numpy.ndarray, shape (2 * len(stimuli),)
    """
    mean = ratings[ratings["subject"] == subject].groupby(["session", "stim"])[rating].mean()
    return np.concatenate([mean.loc[session].reindex(stimuli).to_numpy() for session in (1, 2)])


def load_imrs_session(subjects):
    """Distress and vividness of the rescripted memories at the start and end of rescripting.

    Parameters
    ----------
    subjects : list of str
        Participant labels without 'sub-'.

    Returns
    -------
    pandas.DataFrame
        One row per rescripted memory and time point: columns subject, stim (stimulus code), time ('start', 'end'),
        distress, vividness.
    """
    table = pd.read_csv(CONFIG["bids_dir"] / "phenotype" / "imrs_session.tsv", sep="\t", na_values="n/a")
    table["subject"] = table["participant_id"].str.removeprefix("sub-")
    rows = []
    for row in table[table["subject"].isin(subjects)].to_dict("records"):
        for k in (1, 2):                                            # first and (if any) second rescripted memory
            prefix = f"rescripted_am_{k}"
            if pd.isna(row[f"{prefix}_stim_desc"]):
                continue
            rows += [{"subject": row["subject"], "stim": row[f"{prefix}_stim_desc"][:3], "time": time,
                      "distress": row[f"{prefix}_distress_{time}"], "vividness": row[f"{prefix}_vividness_{time}"]}
                     for time in ("start", "end")]
    return pd.DataFrame(rows)
