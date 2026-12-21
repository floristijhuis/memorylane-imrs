"""Effects of Imagery Rescripting (ImRs): memory conditions and the session x rescripting status models.

Every outcome (in-scanner rating, neural positivity index) is analysed per memory and session with
`outcome ~ rescripted * session01 + (1 | subject) + (1 | memory_id)` on the negative memories: random intercepts for
participant and memory (nested in participant). The interaction is the ImRs effect; the other terms follow from the
same model with a different coding of the reference category or session (see `session_models`).

Used by: `3_analysis/5_*`, `6a_*`, `6b_*`, `7_*`.
"""

import pandas as pd

from memorylane_imrs import lmm
from memorylane_imrs.config import RESCRIPTED_MEMORIES

CONDITIONS = ["positive", "negative_nonrescripted", "negative_rescripted"]
FORMULA = "{outcome} ~ {coding} * session01 + (1 | subject) + (1 | memory_id)"


def condition(subject, stim):
    """Condition of an autobiographical memory: 'positive', 'negative_rescripted' or 'negative_nonrescripted'.

    Parameters
    ----------
    subject : str
    stim : str
        Stimulus code ('301'-'305' negative, '306'-'310' positive).

    Returns
    -------
    str
    """
    if int(stim) >= 306:
        return "positive"
    return "negative_rescripted" if stim in RESCRIPTED_MEMORIES[subject] else "negative_nonrescripted"


def negative_memories(memories):
    """The negative memories with the model variables added.

    Parameters
    ----------
    memories : pandas.DataFrame
        One row per memory and session; columns subject, stim, session (1, 2), category (see CONDITIONS).

    Returns
    -------
    pandas.DataFrame
        Negative memories only, with memory_id (subject_stim), rescripted (1 = rescripted), nonrescripted
        (1 - rescripted) and session01 (0 = session 1, 1 = session 2).
    """
    negative = memories[memories.category != "positive"].copy()
    negative["memory_id"] = negative.subject + "_" + negative.stim
    negative["rescripted"] = (negative.category == "negative_rescripted").astype(int)
    negative["nonrescripted"] = 1 - negative.rescripted
    negative["session01"] = negative.session - 1
    return negative


def session_models(negative, outcome, direction=None):
    """Session x rescripting status model of one outcome, and the effects that follow from it.

    Parameters
    ----------
    negative : pandas.DataFrame
        Output of `negative_memories`, with a column `outcome`.
    outcome : str
    direction : {'greater', 'less'}, optional
        Predicted sign of the interaction: tested one-sided (p_one, bound); None = two-sided only.

    Returns
    -------
    pandas.DataFrame
        One row per effect (output of `lmm.fit`, plus p_one and bound for the interaction):
        interaction (change from session 1 to 2, rescripted minus non-rescripted), change_rescripted and
        change_nonrescripted (session 1 to 2 within a category; two-sided), baseline (rescripted minus non-rescripted
        in session 1; two-sided).
    """
    main = FORMULA.format(outcome=outcome, coding="rescripted")
    # the session01 / rescripted coefficients are simple effects at the category / session coded 0
    other_category = FORMULA.format(outcome=outcome, coding="nonrescripted")
    effects = {"interaction": lmm.fit(main, negative, "rescripted:session01"),
               "change_rescripted": lmm.fit(other_category, negative, "session01"),
               "change_nonrescripted": lmm.fit(main, negative, "session01"),
               "baseline": lmm.fit(main, negative, "rescripted")}
    if direction is not None:
        effects["interaction"]["p_one"], effects["interaction"]["bound"] = lmm.one_sided(effects["interaction"],
                                                                                         direction)
    return pd.DataFrame(effects).T
