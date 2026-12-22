# 3. Analysis

One notebook per part of the Results. Inputs:

- **Zenodo record**: trial maps and trial windows, brain masks, individual atlases, QC table. All neural data
  come from here.
- **OpenNeuro dataset, tabular files only** (no MRI images):
  - `participants.tsv` and `phenotype/imrs_session.tsv`, read by every notebook (via `memorylane_imrs.config`): the
    final sample (`included` column; it equals the exclusions derived in notebook 0) and the rescripted memories of each participant;
  - `sub-*/ses-*/func/*_events.tsv`, read via `memorylane_imrs.behavior.load_ratings` for the in-scanner ratings;
    notebook 0 reads them directly for recall durations.

| Notebook | Zenodo | OpenNeuro, besides `participants.tsv` + `phenotype/imrs_session.tsv` |
|---|---|---|
| `0_quality_check` | QC table, trial windows | events (recall durations), `participants.tsv` (age, sex) |
| `1_manipulation_check` | – | events (ratings) |
| `2a_rsa_film`, `3a_rsa_am`, `4a_valence_templates`, `7_identity_index` | trial maps, masks, atlases | – |
| `2b_*`, `3b_*`, `4b_*`, `6a_*`, `6b_*` | trial maps, masks, atlases | events (ratings) |
| `5_imrs_behavioral` | – | events (ratings), `phenotype/imrs_session.tsv` (ImRs-session distress/vividness) |

Outputs (git-ignored) go to `outputs/`, which holds only:

- `outputs/<notebook>/`: the notebook's figures (`.pdf`, `.svg`, `.png`) and tables / Source Data (`.tsv`);
- `outputs/cache/`: time-consuming results (permutation tests, `.joblib`), loaded on the next run (set `RECOMPUTE = True`
  in a notebook to recompute them). They are not shared, as they follow from the shared data and code.

| Notebook | Results section | Figures |
|---|---|---|
| `0_quality_check.ipynb` | Methods: exclusion for head motion, final sample, scan quality (tSNR, FD); task: recall durations, early-ended recalls, trial windows (volumes per trial map); descriptive only, figures shown in the notebook (not saved) | – |
| `1_manipulation_check.ipynb` | In-scanner ratings of positive vs. negative film clip memories (manipulation check) | Supp. Fig. manipulation check |
| `2a_rsa_film.ipynb` | Valence of film clip memories is represented across diverse brain regions (binary valence model) | Fig. RSAfilm |
| `2b_rsa_film_subjective.ipynb` | Film clip RSA with subjective valence ratings, and controlled for subjective arousal | Supp. RSA film |
| `3a_rsa_am.ipynb` | Similar regions for film clip and autobiographical memories (binary valence model; comparison with 2a) | Fig. RSAam, Supp. film vs. AM networks |
| `3b_rsa_am_subjective.ipynb` | Autobiographical-memory RSA with subjective valence ratings, and controlled for subjective arousal | Supp. RSA AM |
| `4a_valence_templates.ipynb` | Neural valence code from film clip memories generalizes to autobiographical memories | Fig. domain transfer, Supp. C_PI vs. RSA |
| `4b_valence_templates_subjective.ipynb` | Rating-weighted templates; graded valence within category | Supp. Fig. domain transfer, Supp. Table PI vs. rating |
| `5_imrs_behavioral.ipynb` | Effects of ImRs on the ratings during the ImRs session (start vs. end) and on the in-scanner ratings (session × rescripting status) | Fig. ImRs behavioral |
| `6a_imrs_neural.ipynb` | ImRs shifts neural memory valence (positivity index, combined mask and ROIs); neural vs. subjective valence change | Fig. ImRs neural, panels a and b; Supp. Fig. ImRs ROIs, Supp. Table ImRs ROIs |
| `6b_imrs_neural_subjective.ipynb` | Robustness: rating-weighted valence templates | Supp. Fig. ImRs neural, Supp. Table ImRs ROIs (weighted) |
| `7_identity_index.ipynb` | Undirected measure of representational change (identity index) | Fig. ImRs neural, panel c; Supp. Table identity index; appendix: the complete Fig. ImRs neural (a, b loaded from the saved results of 6a) |

Some notebooks load the saved results of earlier ones, so run them in order.