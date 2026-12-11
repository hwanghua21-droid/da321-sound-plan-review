# What Can We Trust in a Sound Plan?

**DA321 Data Analytics and Visualization · Final project · Hua Hwang (Taejae University), Fall 2026**

**Open the dashboard:** https://hwanghua21-droid.github.io/da321-sound-plan-review/
(one HTML file; it also works offline if you download `index.html` and open it in a browser).
The final presentation on Dec 9 was given from this dashboard; its "Read on one page" button shows the whole story as one page.

BEWO-1M is a public set of examples for AI that turns a sentence into spatial sound. Each example has a caption
("a car passes from left to right"), position data (where the simulator placed the sound) and a two-channel sound.
In 57 of the 653 checkable test examples, the caption and the position data name opposite sides. A program that measured
the sound itself finds it on the position data's side in 42 of the 48 clear cases and on the caption's side in none.
The direction words entered when a language model rewrote the captions. The dashboard helps people who test, teach
or build with these examples decide **which examples to check first** and **which score to report**.

## What is in this repository

| Path | What it is |
| --- | --- |
| `index.html` | The dashboard (Sound Plan Review). Built by `code/build_dashboard.py`. |
| `notebook/DA321_final_analysis.ipynb` | Executed notebook: data preparation, EDA, descriptive, diagnostic, predictive and prescriptive steps, then the dashboard build. |
| `code/da321_rules.py` | Caption parser and side rule (v5.5, unchanged since October). |
| `code/sp_analysis.py` | Recomputes every count, rate, error figure, interval and predictor score from the annotation files. |
| `code/audio_summary.py` | Summarises the audio measurement (method check and which side the sound is on). |
| `code/build_dashboard.py` | Writes the results into the dashboard page; stops unless 57/653 and 24/356 are reproduced. |
| `code/h1_test.py` | The Nov 3 pre-specified test on the training split (needs the 32 MB training file, not included). |
| `code/audio/alc1_itd.py` | The audio measurement (GCC-PHAT delay between the two channels, first and last second). |
| `data/audiocaps_move_{test,val}.jsonl` | Official BEWO-1M annotation files (CC BY 4.0). No audio. |
| `data/train_path_table.json` | Flag counts per caption path in the training split (30,925 checkable rows, counted Nov 3). |
| `data/recorded_results.json` | Results carried over from earlier runs whose inputs are not here (see below). |
| `results/` | Outputs: `analysis.json`, `audio_summary.json`, per-endpoint audio sides (`audio_endpoints.csv`) and per-frame delays (`audio_tracks.json`). |
| `dashboard/template.html` | The dashboard page code without data. |

## How to run

Python 3.10+ with `pandas`, `matplotlib`, `scipy`, `numpy` (and `jupyter` for the notebook). From the repository root:

```bash
python code/sp_analysis.py data/audiocaps_move_test.jsonl data/audiocaps_move_val.jsonl data/train_path_table.json results/analysis.json
python code/audio_summary.py data/audiocaps_move_test.jsonl data/audiocaps_move_val.jsonl results/audio_endpoints.csv results/audio_summary.json
python code/build_dashboard.py data/audiocaps_move_test.jsonl data/audiocaps_move_val.jsonl results/analysis.json \
    results/audio_summary.json results/audio_endpoints.csv results/audio_tracks.json data/recorded_results.json \
    dashboard/template.html index.html
```

or run the notebook: `jupyter nbconvert --to notebook --execute notebook/DA321_final_analysis.ipynb` (about 15 seconds).

**Audio measurement (optional).** The released audio is about 93 GB (Hugging Face `spw2000/BEWO-1M`) and is not in this repository.
With the test and validation files in one folder:
`python code/audio/alc1_itd.py data/audiocaps_move_test.jsonl data/audiocaps_move_val.jsonl AUDIO_DIR itd.csv --tracks tracks.json`.
Its per-endpoint sides for all 1,009 checked rows (run Dec 2) are in `results/audio_endpoints.csv`.

## Data

- BEWO-1M (Sun et al., *Both Ears Wide Open: Towards Language-Driven Spatial Audio Generation*, ICLR 2025; arXiv 2410.10676),
  `BEWO_SD_Annotation_v1`, single moving source, AudioCaps test and validation. Annotation metadata: CC BY 4.0.
- SHA-256: test `996d723e9be77e929a4721053508041d5e113753c3dccbd3c4d40a38bc474439`,
  validation `6740129443de9abb40d1d4ccb9f3b8cb42dad9d7fb87124fb57d0521e42bf282` (identical to the official release).
- Original AudioCaps captions (for the 0 of 31,934 check): github.com/cdjkim/audiocaps.

## Main results (test set; validation in the notebook)

- 653 of 864 rows have one clear "from X to Y" direction. **57 are flagged** (8.7%, 95% interval 6.4–11.2%, resampling source clips): the caption and the reference angle are on opposite sides of straight ahead at the start or the end.
- In 51 of the 57 the stored direction label itself is on the other side. Angles recomputed from the simulator's source and microphone positions match the released angles at 1,728 of 1,728 endpoints.
- **The sound:** the measurement found the expected side at 1,364 of 1,370 unflagged endpoints (99.6%; the bar of 90% was fixed before measuring). In the 48 clearly flagged test rows the sound is on the position data's side in 42, on the caption's side in 0, and 6 are too quiet to judge.
- **Cause:** 0 of 31,934 original human captions contain "left" or "right". In the training split, "left to right" captions disagree in 1,490 of 3,634 (41.0%) and "right to left" in 21 of 1,419 (1.5%); this direction was predicted before counting.
- **Effect on a score:** a perfect caption-follower is 108.6° off on flagged rows and 11.1° on the rest; flagged rows are 8.7% of rows and 48.4% of its error (95% interval 39.6–55.7%).
- **What to check first:** with captions only, the predictor's order finds 26 of the 57 in the first 60 examples (about 30 minutes at 30 s each); "left to right first" finds 25; a random order about 5.
- **What to report:** the score with and without the flagged examples (19.6° with 653, 11.1° with 596), with the number of examples behind each.

## What was recomputed, and what was carried over

`code/sp_analysis.py` and `code/build_dashboard.py` rebuild all 1,009 rows of the dashboard and every count and point estimate
exactly as presented on Dec 9. Bootstrap intervals were redrawn by this code (10,000 resamples of source clips, seed 20261112) and
differ from the presented file by at most 0.3 percentage points for the rate and error-share intervals and 1.7 points for the
first-60 intervals. Carried over (`data/recorded_results.json`): the training-split counts (Nov 3, `code/h1_test.py`), the
original-caption check (Nov 3), the word-model predictor M2 (Dec 2; the 32 MB training file is not here) and one post-hoc delay
summary that needs unrounded delays.

## Limits

- Flags are a disagreement between caption and position data; which one to change is the dataset maintainers' decision.
- The sound was measured by a program, not heard by people. Captions were read by a rule; two language models re-read the 81 flagged captions (81 and 80 agree). No person rated captions.
- No user study. The 30 seconds per example in the Review list is an assumption the user can change.
- One dataset and one construction pipeline.

## AI use

ChatGPT and Claude were used, mainly for the code and the drafts. I chose the question, the data and the scope, decided what to claim, and am responsible for the claims.
