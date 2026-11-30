# Archive

Superseded work, kept for reference. Nothing here is used by the current pipeline in `../pce_pipeline/`.

| Item | What it was | Why it was retired |
|---|---|---|
| `PCE_analysis.ipynb` | The first predictor search: feature matrices M1 to M7, M1r, M4r and P1 | Replaced by `pce_pipeline/`, which uses one catalog and one selection procedure |
| `features_full.csv` | A teammate's macro feature set (1999 to 2026) | Its lags are one month staler than necessary; every series is now pulled from FRED with the right lag |
| `pipeline_2026-11-20/PCE_pipeline_model_B.ipynb` | A full copy of the pipeline notebook with calendar month as a categorical predictor | Model B is now section 5 of `PCE_features_pipeline_final.ipynb` |
| `pipeline_2026-11-20/outputs_model_A/`, `outputs_model_B/` | Results of the 2026-11-20 run (PCE through September 2026) | Stale: October PCE has since been published |
| `pipeline_2026-11-20/MODEL_COMPARISON.md` | Model A and Model B side by side, 2026-11-20 numbers | The team chose Model A as the headline on 2026-11-30 |

To re-run `PCE_analysis.ipynb`, move it and `features_full.csv` back to the project root first: it reads `data/` and `features_full.csv` relative to the folder it runs in.
