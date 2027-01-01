# BreastInsight — Progress

## Status
Version 2 is on `main` and on GitHub (`9bc3ad1`, checked 2027-01-01). The live app was not re-checked. Live demo: [breastinsight-aljuhaeda.streamlit.app](https://breastinsight-aljuhaeda.streamlit.app)

## Done
- 3-layer CNN classifying breast ultrasound images (BUSI dataset) into
  normal / benign / malignant.
- Fixed a real data-integrity bug: the original pipeline trained on
  1,578 files from `Dataset_BUSI_with_GT/` that were supposed to be 780
  real images — the other 798 were segmentation masks mixed in as
  ordinary training data, invalidating the reported 87% accuracy claim.
- Fixed a second, independent bug: true/predicted labels for the
  classification report were collected from two separately-shuffled
  dataset iterations, making the notebook's own report self-contradictory
  (46% vs. 70% on the same data).
- Retrained on a masks-excluded `clean_dataset/`; labels now collected
  in one aligned pass.
- Real, honest result reported: 69% validation accuracy, with per-class
  recall broken out (benign 0.91, malignant 0.47, normal 0.14) instead
  of one flattering headline number.
- Fixed a double-normalization bug in the README's inference code
  snippet (model's first layer already rescales 0-255 input).
- README explicitly states "not for clinical use."
- **Version 2 (merged to `main` 2026-12-31).** `evaluate_v2.py` groups near-identical scans (319 of 780 images have a twin; 18 images dropped for conflicting labels) and runs 5-fold cross-validation. EfficientNetV2-B0 against the original CNN retrained on the same folds: malignant recall 85.3% vs 58.3%, normal 77.1% vs 18.3%, benign 73.1% vs 82.0%, accuracy 77.0% vs 64.7% (`results_v2.json`). `app.py` loads `BreastInsight_v2.h5`. An Opus review recomputed the figures from the fold predictions; it found a few cropped or marked copies still crossing folds, and scoring without 58 suspect images gave accuracy 76.4%, malignant 84.8%, normal 76.7%. The version 1 figures below come from a random split that ignored the twins.

## In progress
- 2027-01-01: `certifi` 2026.7.22 → 2026.10.18 (critical Dependabot alert). Two alerts stay open because no fix exists: `bleach`, and `pillow` CVE-2026-137940 (ImageMath, unused here).
- 2027-01-01 (live; on the real URL a 16-bit PNG is refused and an 8-bit one predicts): `pillow` 12.3.0 → 13.0.0 (security), `streamlit` pinned to 1.69.0, uploads limited to 8-bit PNG/JPEG with an error message for anything else (16-bit scans were clipped to white and still got a label), `v2_folds/` committed so the version 2 figures can be recomputed from a clone.

## Known issues / honest limitations
- Version 2 malignant recall (85.3%) is not screening-grade, and about 1 in 3 of its malignant calls are wrong (`results_v2.json`).
- `pillow` 13.0.0 still has `CVE-2026-137940` (ImageMath, no fixed release on 2027-01-01); the app does not use ImageMath.
- Small, imbalanced dataset (780 images: 437 benign / 210 malignant /
  133 normal); version 1 normal-class recall was 0.14.
- Not validated on multi-site data or different imaging equipment.

## Verification log
- 2026-07-23: git working tree clean, no pending diff. `/security-review`
  skill checked — N/A, diff-based and nothing to review.
  `BreastInsight.h5` confirmed to have a valid HDF5 file signature (not
  corrupted/truncated); `model.fix/` SavedModel directory structure
  intact (`saved_model.pb`, `variables/`, metadata present).
  **Not verified**: full model load + inference test — no TensorFlow
  environment available locally to run it. Stated honestly rather than
  assumed working; would need `pip install tensorflow` and an actual
  `model.predict()` call to fully confirm.
- 2026-07-29: TensorFlow environment built (`py -3.11` venv,
  `pip install tensorflow numpy pillow scikit-learn`). `BreastInsight.h5`
  loads cleanly; architecture matches the README exactly (3-layer CNN,
  `Rescaling(1./255)` first layer, `224×224×3` input, 3-class output,
  6.4M params).
- 2026-07-29 (full re-verification): downloaded the real BUSI dataset via
  the Kaggle API, rebuilt `clean_dataset/` using the notebook's exact
  mask-filtering logic (780 files: 437 benign / 210 malignant / 133
  normal — matches README exactly), reproduced the notebook's exact
  `image_dataset_from_directory` validation split (`validation_split=0.2,
  seed=123`, 156 validation files), and ran the real trained
  `BreastInsight.h5` through `classification_report` and
  `model.evaluate()`. **Result matches the README exactly**: 69.2%
  accuracy, recall benign 0.91 / malignant 0.47 / normal 0.14. The
  headline accuracy claim is now genuinely, independently reproduced —
  not just internally consistent with the notebook's saved output.
  `Dataset_BUSI_with_GT/` and `clean_dataset/` are gitignored (not
  committed — too large, and reproducible from Kaggle on demand).

## Next up
- 2026-10-10: `urllib3` pin 2.7.0 → 2.8.0 (PYSEC-2026-4175/6/7, workspace audit F5). Resolves cleanly against `requests`/`kaggle` in a pip dry-run; committed as `e830da9`, and `main` == `origin/main` as of 2026-11-03 (so it is on GitHub). The Streamlit Cloud rebuild is the real test and the live app has not been re-checked: confirm it boots.
- After the uncommitted changes go live, confirm the app boots with the new `pillow` and `streamlit` pins.
- 2027-01-01 checks: Python 3.11 venv rebuilt from `requirements.txt` with uv. AppTest (uploader stubbed): a BUSI scan and a JPEG predict; text, empty, truncated, GIF, TIFF and oversized files show the error. Headless `streamlit run` health `ok`. From `v2_folds/`, `evaluate_v2.py --summary` (output written outside the repo, `clean_dataset/` present) matched `results_v2.json` with no differences; accuracy, recalls and confusion matrices also follow from the fold files alone. The files hold test indices, true labels and model scores; Kaggle lists the dataset as CC0.

## Verification log (continued)
- 2026-07-28: fresh audit found `git log -- model.fix` shows that
  directory was added in the very first commit and never touched by the
  later data-integrity fix commit — it's the broken pre-fix model, not
  an alternate checkpoint as README implied. README now warns against
  using it for inference. Also fixed a filename mismatch in
  `BreastInsight.ipynb`: the model-save cell wrote `uas.h5` (untracked,
  never produced elsewhere in the notebook) while the load-model demo
  cell a few cells later loaded `BreastInsight.h5` — running the
  notebook top-to-bottom as the README instructs never actually
  exercised the just-trained model. Save cell now writes
  `BreastInsight.h5` to match.
- 2026-08-11: reviewed commits since last check (README confusion-matrix
  screenshot only) — no model/notebook code changed, status unaffected.
- 2026-08-15: closed the "verified env unrecorded/unbuildable" gap
  (C:\dev\PROGRESS.md item 8). The 2026-07-29 venv (`py -3.11`,
  TensorFlow 2.21) was still present on disk and still loads/evaluates
  correctly — did not need rebuilding. Re-ran the full reproduction
  (`model.evaluate()` + `classification_report` on the 156-file
  validation split) against the still-present `clean_dataset/`: **69.2%
  accuracy, recall benign 0.91 / malignant 0.47 / normal 0.14 — matches
  README exactly, confirmed reproducible a second time, not just
  recorded once.** Froze the venv's `pip freeze` output to
  `requirements.txt` (59 pinned packages) and committed it — the
  verified environment is now reconstructible from the repo instead of
  living only in one person's local disk state. README's install step
  updated to `pip install -r requirements.txt`.
- 2026-08-15 (deploy): added `app.py` (Streamlit, same pattern as
  BankruptWatch/IndoNewsClassifier/KlasifikasiSentimenTwitter — upload
  image, get prediction, not-for-clinical-use warning + accuracy table
  on screen) and deployed to Streamlit Community Cloud. First deploy
  attempt failed — Streamlit Cloud defaulted to Python 3.14, and
  TensorFlow 2.21 has no 3.14 wheel, the exact mismatch this item's
  original finding described. Fixed by pinning the app's Python version
  to 3.11 in Streamlit Cloud's app settings (not a requirements.txt
  change) and rebooting. Confirmed live: app boots clean, no install
  errors, UI renders the warning banner and performance table.
- 2026-09-20: `model.fix/` (unused broken pre-fix checkpoint, see
  2026-07-28 entry above) untracked and gitignored — confirmed unused by
  `app.py` or any notebook/script first. `BreastInsight.h5` untracking
  was attempted in the same pass then reverted same day: `app.py` loads
  it directly from the repo, and Streamlit Community Cloud rebuilds from
  git on deploy, so untracking it would break the live deploy on next
  sync. Old `model.fix/` blobs (~150MB) still in `.git` history until a
  separate rewrite (filter-repo/BFG + force-push) — not done.
- 2026-11-11: local `.venv` repaired. TensorFlow 2.21.0 failed to load because `_pywrap_tensorflow_common.dll` was missing from site-packages (only its `.if.lib` left, cause unknown, possibly antivirus); `pip install --force-reinstall --no-deps tensorflow==2.21.0` restored it, `requirements.txt` unchanged. Re-ran `BreastInsight.h5` on the notebook's split (`clean_dataset`, `validation_split=0.2`, `seed=123`, 156 files): **69.2%** (0.6923), recall benign 0.905 / malignant 0.475 / normal 0.143, macro recall 0.508. Matches the README a third time. "Held-out" reworded in README and `app.py`: early stopping monitors this same split, so it is a validation score, not an untouched test set. Found, not changed: README step 2 claims data augmentation, but the notebook has no augmentation layer. Fixed 2026-12-07 (Zul: "do what you think best"): README now says no augmentation is used, dropout 0.5 is the only regularization; re-checked against the tracked notebook (Rescaling + Conv/Pool + Dropout, no Random* layers).
