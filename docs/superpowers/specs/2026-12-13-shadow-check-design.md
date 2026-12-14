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
  both run. refresh_data.sh already holds a lock (`flock -n`, exits 0 if another run has
  it), so the weekly run then skips that week's check; acceptable, the next Monday checks.
  The concurrency group (below) orders the GitHub side.
- refresh_data.sh closes its open "Training data refresh failed" issue after a successful
  run (comment "fixed by the run of <date>"), so only a failure that persists stays open.
  The issue text says "raw-data refresh", not "monthly".

### Workflow `shadow.yml`

- Trigger: `workflow_dispatch` only (dispatched by the host; also usable by hand).
- Concurrency: the same workflow-level group as train.yml (`train`), `cancel-in-progress:
  false`, so a shadow run and a Train run do not overlap. *(Call made in review.)*
- Two jobs, as train.yml (the project keeps the token that can write away from third-party
  code; *answered by the project*):
  - `check` (read-only `contents: read`): checkout, Python with training/requirements.lock,
    restore `raw.tar.gz`, download `manifest.json` and the zone models it needs; run
    `python -m training.shadow`; upload its outputs (new manifest if any, `issue.md` per
    revoke, summary) as an artifact.
  - `revoke` (`contents: write`, `issues: write`; installs nothing, no checkout; gh, jq,
    sha256sum only): runs only if the artifact holds a new manifest. Checks every asset the
    new manifest references against the release (name exists, sha256 and size match), as
    train.yml's publish does. Downloads the *current* manifest again and applies the change
    to it (union of `revoked`, the re-pointed zone entries), so nothing written in between
    is lost; uploads it with `--clobber`; opens and closes the info issue per revoke.
- No environment, no required reviewers.

### Module `training/shadow.py`

Per zone in the manifest:

1. Active model = the manifest entry. Skip the zone (reason logged) if it is revoked
   already, if it is **not the newest model of the zone in the release** (revoked ones
   included), or if fewer than 21 complete target days exist with issue day >= its cutoff.
   The newest-model rule means a predecessor reinstated by a revoke is never judged in turn,
   so revokes cannot cascade back through older models. *(Call made in review.)* An active
   model that stays in place for longer (its successor failed the gate) keeps being judged,
   over its whole window since its cutoff.
2. Predecessor = the newest model of the zone in the release that is older (earlier
   cutoff), not revoked, and loads with this code (feature schema). If none, skip
   ("no comparable predecessor", e.g. after a feature-schema change).
3. Build the dataset from the raw archive up to the last complete day (all series present;
   a lagging series shortens the window rather than failing), and select rows with issue
   day >= active cutoff and target day <= last complete day. Score both models on exactly
   these rows with the gate's prediction code (composite blending included). Each model is
   scored with the installed capacity it carries (`ModelFile.capacity`, its parent's for the
   parent rows), as the integration runs it: the raw archive has no capacity for the running
   month, Energy-Charts publishes it with a lag. *(Call made while planning.)*
4. Decision rule (EUR/MWh, median only): per target day, the MAE of each model over that
   day's rows (all horizons); d = active − predecessor per day. Revoke if
   - at least 21 days, and
   - mean(d) > 1.0 (the gate's tolerance), and
   - the one-sided 99 % lower bound of mean(d) from a circular block bootstrap over days
     with 7-day blocks (10 000 resamples, fixed seed, so a rerun gives the same answer) is
     > 1.0 as well. *(Call made in review: neighbouring days are correlated through the
     weather, so resampling single days would understate the spread and revoke too
     readily.)* Measured: with 14 days, 3-day blocks, 95 % and a bound above 0 about one in
     five models that are not worse would be revoked; *(changed after the final review)*.
   A day with a NaN difference keeps the model (counted in the summary). Otherwise keep.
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
- train.yml's `train` job reads the manifest at its start and its `publish` job uploads a
  manifest built from that copy up to hours later; a revoke in between would be undone
  (the anti-goal "flapping"). Besides the shared concurrency group, train.yml's publish job
  downloads the current manifest right before uploading and merges: the zones this run
  published replace their entries, every other entry and the union of both `revoked` lists
  come from the current manifest (jq, no checkout, keeping that job's no-install rule).
  *(Call made in review: the concurrency group alone does not cover a pending run being
  replaced by a newer pending one.)*
- A rerun of Train in the same month must not republish a revoked version: training/ci.py
  today only treats "version equals the manifest entry" as already published. It also
  treats a version in `revoked` as not to be published (no gate, no upload, a note in the
  run), so the rerun neither fails on the existing asset nor undoes the revoke.
  *(Found in review.)*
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
- Tests: decision rule (clear worse → revoke; noisy/small difference → keep; < 21 days →
  skip; active not the newest → skip), predecessor choice (revoked/older/schema), manifest rewrite keeps other zones and
  `revoked`, composite zone scoring, idempotence (a second run after a revoke changes
  nothing), workflow structure tests in tests/test_workflows.py as for train.yml.
- Docs: docs/model.md (model updates section) and the crontab lines in refresh_data.sh's
  header.
