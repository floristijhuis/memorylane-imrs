"""Study constants: participants, memories (stimuli) and rescripted memories.

Participants and rescripted memories are read from the OpenNeuro dataset (`participants.tsv`,
`phenotype/imrs_session.tsv`), so the analyses always follow the shared data.

Used by: the analysis notebooks, `memorylane_imrs.imrs` and the `2_feature_extraction` scripts.
"""

import numpy as np
import pandas as pd

from memorylane_imrs.paths import CONFIG

# --- Participants ---
# all scanned participants (quality control), and those included in the analyses (all but two excluded for head motion)
_participants = pd.read_csv(CONFIG["bids_dir"] / "participants.tsv", sep="\t")
SCANNED_SUBJECTS = [p.removeprefix("sub-") for p in _participants["participant_id"]]
SUBJECTS = [p.removeprefix("sub-") for p in _participants.loc[_participants["included"] == "yes", "participant_id"]]

# --- Stimulus codes (first 3 digits of `stim_desc` in the events files; also in the trial-map file names) ---
# film clips: 101-110 negative, 201-210 positive (order of the trial-by-voxel matrices)
STIMULI_FILM = [str(code) for code in [*range(101, 111), *range(201, 211)]]
N_STIMULI_FILM = len(STIMULI_FILM)

# autobiographical memories (AMs): 301-305 negative, 306-310 positive; the shared TSST memory (401) is not analysed
STIMULI_AM = [str(code) for code in range(301, 311)]

# --- Film clip labels after averaging the runs within each session (rows: session 1, then session 2) ---
Y_RUN_AVG_FILM = np.tile([0] * 10 + [1] * 10, 2)            # valence: 0 = negative, 1 = positive
MEMORY_RUN_AVG_FILM = np.tile(np.arange(1, N_STIMULI_FILM + 1), 2)

# --- Rescripted memories ---
# stimulus codes per participant, in the order rescripted (e.g. '304' from '304_AM_neg_Memory4')
_imrs = pd.read_csv(CONFIG["bids_dir"] / "phenotype" / "imrs_session.tsv", sep="\t")
RESCRIPTED_MEMORIES = {
    row.participant_id.removeprefix("sub-"): [
        desc[:3] for desc in (row.rescripted_am_1_stim_desc, row.rescripted_am_2_stim_desc) if isinstance(desc, str)
    ]
    for row in _imrs.itertuples()
}


def am_trials(subject):
    """Non-rescripted autobiographical memories of a participant (the AM analyses leave the rescripted ones out).

    Parameters
    ----------
    subject : str
        Participant label without 'sub-'.

    Returns
    -------
    stimuli : list of str
        Stimulus codes of the non-rescripted memories (8 or 9).
    memory_ids : numpy.ndarray, shape (2 * len(stimuli),)
        Memory (stimulus code as int) per trial pattern: session 1, then session 2.
    valence : numpy.ndarray, shape (2 * len(stimuli),)
        0 = negative (301-305), 1 = positive (306-310), per trial pattern.
    """
    stimuli = [code for code in STIMULI_AM if code not in RESCRIPTED_MEMORIES[subject]]
    memory_ids = np.tile([int(code) for code in stimuli], 2)
    return stimuli, memory_ids, (memory_ids >= 306).astype(int)
