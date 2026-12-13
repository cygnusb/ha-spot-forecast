# Weekly shadow check: revoke a published model that does worse than its predecessor

Date: 2026-12-13. Status: design, approved approach (see Approaches).

## Intent

The monthly quality gate (training/gate.py, fixed in #24) cannot judge the trees it
publishes: without future data it can only compare the pipeline at the gate month's start
with older models on the gate month. A model trained with one more month of data is first
judged a month later, by the next run's gate. Until then it runs unchecked, and if that gate
fails, the worse model even stays active.

The owner wants this closed **fully automatically**: no issue to work through, nothing to
approve on GitHub, nothing to do by hand in the normal course. A published model is checked
against its predecessor on the days after its training cutoff, which neither model has
trained on. If it is clearly worse, it is revoked and every install falls back to the
predecessor, within the month.

## Goals

- Every week, for every zone, compare the active published model (manifest entry) with its
  predecessor on all hours whose issue day (anchor) is on or after the active model's
  training cutoff and whose target day is complete in the raw data. Both are out of sample
  there.
- Revoke the active model automatically when it is clearly worse (decision rule below), and
  point the manifest back at the predecessor so that new installs, which only have the
  bundled model, get it too.
- Tell the owner after an automatic revoke with an issue that the workflow opens and closes
  in the same run (the owner gets a GitHub notification and a record; nothing to do).
- No manual step in the normal course, and no dependency on GitHub's `schedule` trigger
  (GitHub disables scheduled workflows after 60 days without repository activity).

## Non-goals

- Un-revoking. A revoked model stays revoked; the next monthly model replaces it anyway.
- Judging anything other than the median MAE (P90/P10 calibration is not part of the rule).
- Retraining or choosing between more than two models. Only active vs. predecessor.
- Releases of the integration that bundled the model before it was revoked: the integration
  does not skip a bundled revoked model (model_loader.load_active only skips downloads).
  release.yml already never bundles a revoked model. Accepted limitation; noted, not fixed.

## Anti-goals (would make it a failure even if it works)

- A revoke that a human has to confirm, or an open issue that waits for the owner.
- False revokes from noise: a model that is not really worse must not be revoked. Erring on
  the side of keeping the model is right; the next month's model comes anyway.
- Flapping: revoke, then re-publish the same version, then revoke again.
- The weekly job breaking the monthly training or the manifest (two writers at once).
- The shadow check silently stopping (it must be dispatched from the data host, like Train,
  not scheduled).

## Constraints (from the project as it is)

- Raw data is fetched only on proxy.valerius.email (GitHub runners are throttled by
  Open-Meteo). `training/refresh_data.sh` fetches incrementally into `~/spot-forecast/data`,
  uploads `raw.tar.gz` to the `training-data` release and dispatches train.yml; with
  `--no-train` it only refreshes. Its token (fine-grained, Contents/Actions/Issues write)
  has no expiry header. Cron today: `17 3 3 * *` (Europe/Berlin).
- The models release holds every published model and backfill file; nothing is ever
  replaced. `manifest.json` (training/manifest.py, core/manifest.py) has `zones` and an
  optional `revoked` list. `manifest_entry(model_bytes, backfill_bytes, model, base_url)`
  builds a zone entry from the files; `merge_manifest` keeps `revoked`.
- The integration (model_update.py, model_loader.py) on its daily check deletes revoked
  downloads, falls back to the newest usable non-revoked download or the bundled model, and
  downloads the manifest entry if it is newer than what it has and not revoked.
- train.yml has `concurrency: group: train` and writes the manifest in its publish job.
- The gate scoring helpers exist: `gate.previous_model_predictions(model, ds, month)` (with
  composite blending for DK1/DK2), `report.accuracy`, `Predictions`. The shadow check needs
  a row selection by issue day >= cutoff instead of a calendar month, so these helpers get a
  generalised row selector rather than a copy.
- Composite zones (DK1, DK2) embed their parent model; each zone is judged on its own
  blended predictions, independently of DE-LU's verdict.

## Approaches

1. **The data host fetches weekly, GitHub decides (chosen).** proxy runs the refresh weekly
   with `--no-train` and then dispatches a new workflow `shadow.yml`. The workflow restores
   `raw.tar.gz`, downloads the manifest and the models, scores, and on a revoke rewrites the
   manifest in the models release with its `GITHUB_TOKEN` and opens/closes the info issue.
   Keeps today's split (host fetches, CI computes and publishes), the decision logic is
   tested in CI, and no approval is needed. Chosen by the owner.
2. **Everything on the data host.** Fewer moving parts, but the logic that writes to the
   release would run on a host instead of in the tested workflow. Rejected.
3. **Each Home Assistant install decides from its own look-back.** Every install would
   decide differently and it costs CPU on a Raspberry Pi. Rejected.

## Design

### Schedule (data host)

- New crontab line: weekly, Monday 03:47 Europe/Berlin:
  `refresh_data.sh --no-train --shadow` (or an equivalent flag) refreshes and uploads the raw
  archive, then dispatches `shadow.yml`.
- The monthly line on the 3rd stays as it is (refresh, then Train). If the 3rd is a Monday,
  both run; the concurrency group (below) orders the GitHub side, and refresh_data.sh must
  not run twice at once on the host (a lock file, `flock`).
- refresh_data.sh closes its open "Training data refresh failed" issue after a successful
  run (comment "fixed by the run of <date>"), so only a failure that persists stays open.
  The issue text says "raw-data refresh", not "monthly".

### Workflow `shadow.yml`

- Trigger: `workflow_dispatch` only (dispatched by the host; also usable by hand).
- Concurrency: one group shared with train.yml's publish job (e.g. rename train.yml's group
  or add a `models-release` group to both jobs that write the manifest), `cancel-in-progress:
  false`, so the manifest never has two writers.
- Steps: checkout, Python with training/requirements.lock, restore `raw.tar.gz`, download
  `manifest.json` and, per zone, the active model and its predecessor; run
  `python -m training.shadow` (new module); if it decided a revoke, upload the new manifest
  (`gh release upload models manifest.json --clobber`) and open + close the info issue.
- Permissions: `contents: write`, `issues: write`. No environment, no required reviewers.

### Module `training/shadow.py`

Per zone in the manifest:

1. Active model = the manifest entry. Skip the zone (reason logged) if it is revoked
   already, or if fewer than 14 complete target days exist with issue day >= its cutoff.
2. Predecessor = the newest model of the zone in the release that is older (earlier
   cutoff), not revoked, and loads with this code (feature schema). If none, skip
   ("no comparable predecessor", e.g. after a feature-schema change).
3. Build the dataset from the raw archive up to the last complete day (all series present;
   a lagging series shortens the window rather than failing), and select rows with issue
   day >= active cutoff and target day <= last complete day. Score both models on exactly
   these rows with the gate's prediction code (composite blending included).
4. Decision rule (EUR/MWh, median only): per target day, the MAE of each model over that
   day's rows (all horizons); d = active − predecessor per day. Revoke if
   - at least 14 days, and
   - mean(d) > 1.0 (the gate's tolerance), and
   - the one-sided 95 % lower bound of mean(d) from a day-block bootstrap
     (10 000 resamples, fixed seed, so a rerun gives the same answer) is > 0.
   Otherwise keep.
5. On a revoke: add the active version to `revoked`, set the zone's entry to the
   predecessor with `manifest_entry` built from the predecessor's files in the release
   (bytes downloaded and hashed, not copied from an old manifest), keep all other zones as
   they are, and write the verdict (numbers per zone) for the issue.
6. Output: the new manifest (only if something was revoked), a summary for the job log, and
   `issue.md` for each revoke.

Exit codes: 0 whether or not anything was revoked; non-zero only on errors (bad manifest,
missing files). An error fails the run; it never writes a partial manifest.

### Interaction with the monthly training

- train.yml's gate already skips revoked models and compares with the best of up to two
  older non-revoked models, and requires the manifest's model to be among them. After a
  revoke the manifest points at the predecessor, so the next monthly run compares with it.
- The weekly upload overwrites `raw.tar.gz` mid-month. The monthly run trains with cutoff =
  the 1st and ignores later rows; `check_data_reaches` only needs data up to the cutoff.
  No change needed; the builder confirms it with a test.

### Info issue

Title: "Model <version> revoked automatically". Body: zone, active vs. predecessor, days
compared, mean daily difference and its lower bound, the manifest now pointing at
<predecessor>, link to the run. Opened and closed in the same step with a closing comment
"No action needed; installs switch back on their next daily check."

## Left to the builder

- Exact flag names in refresh_data.sh and how the dispatch passes no inputs or a few.
- Whether the row selector generalisation lives in gate.py or a small shared helper.
- The bootstrap implementation details beyond the rule above (numpy, seeded).
- Tests: decision rule (clear worse → revoke; noisy/small difference → keep; < 14 days →
  skip), predecessor choice (revoked/older/schema), manifest rewrite keeps other zones and
  `revoked`, composite zone scoring, idempotence (a second run after a revoke changes
  nothing), workflow structure tests in tests/test_workflows.py as for train.yml.
- Docs: docs/model.md (model updates section) and the crontab lines in refresh_data.sh's
  header.
