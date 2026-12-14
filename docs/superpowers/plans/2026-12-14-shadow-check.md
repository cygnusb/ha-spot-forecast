# Weekly Shadow Check Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every Monday, compare each zone's published model with its predecessor on the days since its training cutoff and revoke it automatically if it is clearly worse.

**Architecture:** The data host refreshes the raw archive weekly and dispatches `shadow.yml`. Its read-only `check` job runs `python -m training.shadow`, which writes the revokes as `revokes.json`. Its `revoke` job (gh/jq/sha256sum only) applies them to the *current* manifest and opens and closes an info issue. train.yml's publish job merges with the current manifest too, and `training.ci` never republishes a revoked version.

**Tech Stack:** Python 3.12, numpy, the existing `training`/`core` packages, pytest, GitHub Actions (bash, gh, jq), bash on the data host.

**Spec:** `docs/superpowers/specs/2026-12-13-shadow-check-design.md`

## Global Constraints

- Decision rule (median only, EUR/MWh): revoke iff days >= `14` and mean(d) > `1.0` (`gate.TOLERANCE`) and the one-sided 95 % lower bound of mean(d) > `0`. d = active − predecessor MAE per target day.
- Bootstrap: circular block bootstrap over days, block length `3`, `10_000` resamples, fixed seed `0`.
- **Changed after the final review** (measured false-revoke rate about 20 % with the values above): days >= `21`, block length `7`, one-sided `99 %` lower bound > `1.0` (`TOLERANCE`). The task texts below keep the original numbers as they were executed; the code, spec and docs have the new ones.
- Rows: issue day (anchor) >= the active model's `train_cutoff` and target day <= the last complete day of the raw data.
- Exit code of `training.shadow`: 0 whether or not anything was revoked; non-zero on errors; on an error nothing is written.
- Jobs that hold a writing token install nothing and check nothing out (gh, jq and sha256sum only). Every job has `timeout-minutes: 30`.
- `shadow.yml`: `workflow_dispatch` only, `concurrency: {group: train, cancel-in-progress: false}`, top-level `permissions: contents: read`, no environment.
- Info issue title: `Model <version> revoked automatically`. Closing comment: `No action needed; installs switch back on their next daily check.`
- Crontab (host on Europe/Berlin): weekly `47 3 * * 1 … training/refresh_data.sh --shadow`; the monthly `17 3 3 * *` line stays.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Lint with `uvx ruff@0.16.5 check` and `uvx ruff@0.16.5 format --check` (ruff is not in .venv).
- Tests: `.venv/bin/python -m pytest tests/training tests/test_workflows.py -q`.

## Review Focus

1. A Train run publishes a newer model between the shadow `check` and `revoke` jobs → the revoke still lists the old version as revoked but must not re-point the zone (Task 4, jq `APPLY` test).
2. The raw data ends on a DST-change day (23 or 25 hours) → `last_complete_day` still returns the right local day (Task 2 test).
3. The same revoke applied twice (a rerun) → `revoked` holds the version once, and no second info issue opens (Task 4 jq test and issue-search test).
4. The manifest names a zone that this code no longer knows, or whose active model no longer loads (a feature-schema change) → that zone is skipped with a reason, the others still run (Task 3 test).
5. The first Train run after a revoke, while the shadow check of an older month wrote the manifest → train.yml keeps the other zones' entries and the `revoked` list from the current manifest (Task 5 jq `MERGE` test).

---

### Task 1: `training.ci` never republishes a revoked version

**Files:**
- Modify: `training/ci.py` (`run`, module docstring)
- Modify: `training/ci_zones.py` (docstring only: "already published or revoked")
- Modify: `.github/workflows/train.yml` ("Read the gate results" notice)
- Test: `tests/training/test_ci.py`

**Interfaces:**
- Produces: `gate.json` gains `"revoked": bool`. A revoked version also sets `"already_published": true`, so `ci_zones` and train.yml treat it as nothing to upload.

- [ ] **Step 1: Write the failing test** next to `test_ci_never_republishes_a_published_version` (same `@needs_raw` and fixtures):

```python
@needs_raw
def test_ci_never_republishes_a_revoked_version(run_ci, tmp_path, capsys):
    # revoked by the shadow check; the manifest points back at the predecessor
    doc = {"format": 1, "updated": "x", "zones": {"de_lu": {"version": "de_lu-2025-09"}},
           "revoked": ["de_lu-2025-10"]}
    (tmp_path / "manifest.json").write_text(json.dumps(doc))
    out, code = run_ci("--previous-manifest", str(tmp_path / "manifest.json"))
    assert code == 0
    gate = json.loads((out / "gate.json").read_text())
    assert gate["revoked"] is True and gate["already_published"] is True
    for name in ("manifest.json", "release-notes.md", "issue.md"):
        assert not (out / name).exists(), name
    assert "de_lu-2025-10 is revoked: a revoked version is never published again" in (
        capsys.readouterr().out
    )
```

Also assert `gate["revoked"] is False` in `test_ci_writes_manifest_only_on_pass` and `test_ci_never_republishes_a_published_version`.

- [ ] **Step 2: Run it and make sure it fails**

Run: `.venv/bin/python -m pytest tests/training/test_ci.py -k "revoked_version or republishes or manifest_only" -q`
Expected: FAIL (`KeyError: 'revoked'`). If the research raw data is missing locally, the tests skip. Then they run in CI's `tests-training` job, so check that job.

- [ ] **Step 3: Implement it in `ci.run`.** Set `revoked = result.version in revoked_versions(old_manifest)` and `already_published = published == result.version or revoked`. Put `"revoked": revoked` in `gate_doc`. In the `already_published` branch, print `f"{result.version} is revoked: a revoked version is never published again, nothing to upload"` when `revoked`, and keep the existing message otherwise. In train.yml's notice, make the jq also say "or revoked" (`select(.already_published == true)` stays).

- [ ] **Step 4: Run the tests and make sure they pass.** Same command, expect PASS. Then run `.venv/bin/python -m pytest tests/training/test_ci_zones.py tests/test_workflows.py -q` and expect PASS.

- [ ] **Step 5: Commit** with the message `CI: a rerun never republishes a revoked version`.

---

### Task 2: Scoring core: rows, last complete day, daily differences, decision

**Files:**
- Modify: `training/gate.py` (extract `predict_rows`)
- Create: `training/shadow.py` (this part only)
- Test: `tests/training/test_shadow.py`

**Interfaces:**
- Produces in `training/gate.py`: `predict_rows(model: ModelFile, rows: Dataset) -> Predictions`. This is the body of today's `previous_model_predictions` from `predict(...)` on, including the composite blend. `previous_model_predictions(model, ds, month_start)` becomes `predict_rows(model, ds.subset(gate_rows(...)))`.
- Produces in `training/shadow.py`:
  - `with_model_capacity(rows: Dataset, model: ModelFile) -> Dataset`: a copy of ``rows`` whose capacity columns (`core.features.CAPACITY_NAMES` present in `model.features`) hold `model.capacity`, and, for a composite model, whose `X_parent` capacity columns hold `model.parent.capacity`. That is what the integration feeds (`run_forecast` uses `model.capacity`); the raw archive has no capacity for the running month (Energy-Charts publishes it with a lag), so without this both models would score on NaN capacity.
  - constants `MIN_DAYS = 14`, `BLOCK_DAYS = 3`, `RESAMPLES = 10_000`, `SEED = 0`, `CONFIDENCE = 0.95`. Use `gate.TOLERANCE` for the 1.0.
  - `last_complete_day(raw: RawData) -> date | None` returns the last local day (in `raw.zone.tz`) that every series covers to its end. The series are prices, `extra_prices` and every weather series, the same set as `train.check_data_reaches`. Per series it is `(last_valid_hour + 1 h).astimezone(tz).date() - 1 day`, and the result is the minimum over all series. It is `None` if a series has no data. Reuse `train._last_valid_hour`.
  - `window_rows(ds: Dataset, cutoff: date, last_day: date) -> np.ndarray` returns a bool mask: `anchor >= cutoff and target_date <= last_day`.
  - `daily_differences(active: Predictions, predecessor: Predictions) -> tuple[np.ndarray, np.ndarray]` returns `(days, d)`, sorted by day. Per target day it computes the median MAE over that day's rows, all horizons, and takes active minus predecessor. Raise `ValueError` if the two do not hold the same rows (`times`, `h`) in the same order.
  - `bootstrap_lower_bound(d: np.ndarray, block: int = BLOCK_DAYS, resamples: int = RESAMPLES, seed: int = SEED, confidence: float = CONFIDENCE) -> float`
  - `@dataclass(frozen=True) class Verdict: days: int; mean: float; lower: float; revoke: bool; reason: str`
  - `decide(d: np.ndarray) -> Verdict`. With fewer than `MIN_DAYS` days, it returns `revoke=False` and a reason containing `"fewer than 14 days"`; then `lower` is `nan`.

- [ ] **Step 1: Write the failing tests** in `tests/training/test_shadow.py`. Put `pytest.importorskip("pandas")` at the top, as in test_gate.py.

```python
def test_predict_rows_is_what_the_gate_scores(tiny_model_file):
    # reuse test_gate's synthetic Dataset construction (copy the helper or move it to conftest)
    ds = _dataset(...)
    month = date(2025, 9, 1)
    a = gate.previous_model_predictions(tiny_model_file, ds, month)
    b = gate.predict_rows(tiny_model_file, ds.subset(gate.gate_rows(ds.anchor, ds.target_date, month)))
    np.testing.assert_array_equal(a.median, b.median)

def test_with_model_capacity_feeds_what_the_integration_feeds(tiny_model_file, tiny_dk1_model_file):
    # rows with NaN capacity columns (the running month); DE-LU rows get tiny_model_file.capacity
    # ({"cap_solar": 100.5, ...}); DK1 has no capacity columns of its own, its X_parent gets the
    # parent's; no other column changes and the input is not modified
    ...

def test_window_rows_from_the_cutoff_to_the_last_complete_day():
    # anchors 08-31, 09-01, 09-01, 09-29 with targets 09-01, 09-02, 09-30, 10-01; cutoff 09-01, last day 09-30
    assert window_rows(ds, date(2026, 9, 1), date(2026, 9, 30)).tolist() == [False, True, True, False]

@pytest.mark.parametrize(("hours", "expected"), [
    (24 * 29 + 22, date(2026, 9, 30)),   # last hour 2026-09-30 21:00 UTC, ends at local midnight: 30th complete
    (24 * 29 + 21, date(2026, 9, 29)),   # one hour short
])
def test_last_complete_day_is_local(hours, expected): ...
    # RawData with prices Hourly(start=2026-09-01 00:00 UTC, values=ones(hours)) and one weather
    # series that reaches further; zone DE_LU (Europe/Berlin, UTC+2 in September)

def test_last_complete_day_on_the_dst_change():
    # Berlin leaves DST on 2026-10-25 (25 local hours): data to 2026-10-25 23:00 UTC -> 25th complete
    ...

def test_last_complete_day_takes_the_series_that_lags():
    # a weather series ending a day before the prices sets the day; one with no data -> None

def test_daily_differences_per_target_day(): 
    # two days, day 1: active errors [2, 4], predecessor [1, 1] -> d = 2.0; day 2: equal -> 0.0
    days, d = daily_differences(active, predecessor)
    assert days.tolist() == [date(2026, 9, 2), date(2026, 9, 3)] and d.tolist() == [2.0, 0.0]

def test_daily_differences_need_the_same_rows():
    with pytest.raises(ValueError, match="same rows"): daily_differences(a, a.subset(mask))

def test_clearly_worse_is_revoked():
    d = 3.0 + np.random.default_rng(0).normal(0, 1.0, 20)
    v = decide(d)
    assert v.revoke and v.days == 20 and v.mean > 1.0 and v.lower > 0

@pytest.mark.parametrize(("d", "why"), [
    (np.array([12.0, -9.0] * 10), "lower bound"),                       # mean 1.5, lower bound -0.6
    (np.full(20, 0.8), "not more than 1.00"),                           # below the tolerance
    (np.full(13, 5.0), "fewer than 14 days"),
])
def test_keeps_unless_clearly_worse(d, why):
    v = decide(d)
    assert not v.revoke and why in v.reason

def test_bootstrap_is_reproducible_and_blocks_widen_it():
    d = np.repeat(np.random.default_rng(2).normal(1, 3, 10), 3)   # runs of 3 equal days
    assert bootstrap_lower_bound(d) == bootstrap_lower_bound(d)
    assert bootstrap_lower_bound(d, block=3) < bootstrap_lower_bound(d, block=1)
```

- [ ] **Step 2: Run them and make sure they fail.**
Run: `.venv/bin/python -m pytest tests/training/test_shadow.py -q`
Expected: FAIL with `ImportError` (no `training.shadow`, no `predict_rows`).

- [ ] **Step 3: Implement it.** `bootstrap_lower_bound` is the one algorithm the tests do not pin:

```python
n = len(d)
starts = np.random.default_rng(seed).integers(0, n, size=(resamples, -(-n // block)))
idx = (starts[:, :, None] + np.arange(block)).reshape(resamples, -1)[:, :n] % n
return float(np.quantile(d[idx].mean(axis=1), 1 - confidence))
```

`decide` checks the conditions in this order: days, mean, lower. The reasons use 2 decimals: `"mean daily difference 0.80 EUR/MWh is not more than 1.00"`, and `"lower bound -0.31 of the mean daily difference is not > 0"`. The revoke reason is `"active worse by 3.12 EUR/MWh a day on average over 20 days (95 % lower bound 2.40)"`.

- [ ] **Step 4: Run the tests and make sure they pass.**
Run: `.venv/bin/python -m pytest tests/training/test_shadow.py tests/training/test_gate.py tests/training/test_composite_training.py -q` and expect PASS. Then run ruff check and ruff format --check on `training tests`.

- [ ] **Step 5: Commit** with the message `Shadow check: scoring rows, last complete day and the decision rule`.

---

### Task 3: `training.shadow` CLI: model choice, revoke change, outputs

**Files:**
- Modify: `training/shadow.py`
- Modify: `tests/training/conftest.py` (create it if missing) and `tests/training/test_composite_training.py`. Move `_raw_dir`, `_hours` and `FIRST`/`LAST` into conftest as the session fixture `synthetic_raw_dir`. Composite's `raw_dir` fixture returns it.
- Modify: `training/manifest.py` docstring (revokes are now automatic too; the manual procedure stays valid)
- Test: `tests/training/test_shadow.py`

Test fixtures: `manifest_entry` reads `metrics["all"]` and `metrics["horizons"]["1"]`; the tiny models carry `{"mae_ct", "note"}`. Give the predecessor fixtures `METRICS` from `tests/training/test_manifest.py` (move it to `tests/training/conftest.py`, with test_ci's `_backfill`).

**Interfaces:**
- Consumes: Task 2's functions, `gate.predict_rows`, `ci.check_outputs`, `ci.MODELS_BASE_URL`, `manifest.manifest_entry`, `manifest.revoked_versions`, `dataset.load_raw`, `dataset.build_dataset`, `core.model.load_model`/`ModelMismatch`, `core.zones.zone_by_slug`.
- Produces:
  - CLI `python -m training.shadow --raw DIR --previous DIR --assets FILE --out DIR [--today YYYY-MM-DD]`.
    - `--previous`: `manifest.json` plus `<slug>/<version>.json.gz` and `<slug>/<version>.backfill.json.gz` for the manifest's model and the downloaded older ones.
    - `--assets`: the models release JSON from the GitHub API (`{"assets": [{"name": …}, …]}`).
  - `zone_versions(asset_names: list[str], slug: str) -> list[str]` returns the zone's model versions in the release (`^<slug>-\d{4}-\d{2}\.json\.gz$`), sorted ascending.
  - `choose(manifest: dict, asset_names: list[str], slug: str, previous: Path) -> tuple[ModelFile, ModelFile] | str` returns (active, predecessor) or the skip reason.
  - `run(argv: list[str]) -> int`. Its outputs in `--out`:
    - `revokes.json`: a list of `{"zone": slug, "revoked": version, "predecessor": version, "entry": <manifest_entry of the predecessor>}`. It is always written, possibly `[]`.
    - `summary.md`: one line per zone: the window (`2026-09-02 – 2026-09-30, 29 days`, last complete day of the raw data) and the verdict, or the skip reason (with the last complete day where it is known), so a frozen raw archive shows.
    - `issue-<slug>.md`: one per revoke.

  All three are written only after every zone has run without error.

Rules for `choose`. Use these exact skip-reason substrings; the tests match them:
1. The zone is unknown to `core.zones` → `"unknown zone"`.
2. The active version is in `revoked` → `"already revoked"`.
3. `zone_versions(...)[-1] != active` → `"not the newest model of the zone"`. Revoked versions count here.
4. The active file is missing → raise `FileNotFoundError` (an error). A `ModelMismatch` on load → `"active model cannot be loaded"`.
5. Predecessor: walk the older versions newest first. Skip a version that is revoked, not downloaded, raises `ModelMismatch`, belongs to another zone, or has `train_cutoff >= active.train_cutoff`. If none is left → `"no comparable predecessor"`.

Per zone in `run`:
- `raw = load_raw(args.raw, zone)` and `last = last_complete_day(raw)`.
- `ds = build_dataset(raw, active.train_cutoff, last - 1 day)`, then select `window_rows(ds, active.train_cutoff, last)`.
- `daily_differences(predict_rows(active, with_model_capacity(rows, active)), predict_rows(predecessor, with_model_capacity(rows, predecessor)))`, then `decide(d)`.
- If `last` is `None` or earlier than cutoff + 1 day, skip with `"fewer than 14 days"`.
- On a revoke, build the entry from the predecessor's two files: run `ci.check_outputs(model_bytes, backfill_bytes, slug, version, today)` first, then `manifest_entry(..., MODELS_BASE_URL)`. A missing backfill raises `FileNotFoundError`.
- `issue-<slug>.md` gives the zone, active vs. predecessor, the days compared (first–last), the mean daily difference and its lower bound (EUR/MWh and ct/kWh), and "the manifest now points at <predecessor>". The workflow appends the run link.

- [ ] **Step 1: Write the failing tests.** Models come from `tiny_model_file` and `tiny_dk1_model_file`, re-versioned with `dataclasses.replace`. The data comes from `synthetic_raw_dir` (June to September 2026, last complete day 2026-09-30).

```python
PRED_CUTOFF, ACTIVE_CUTOFF = date(2026, 8, 1), date(2026, 9, 1)

def _release(tmp_path, manifest_zones, files, revoked=(), extra_assets=()):
    """previous/ with manifest.json and the given {slug: {version: ModelFile}} (each with a
    backfill via test_ci's _backfill helper, moved to conftest), and assets.json listing them."""

def test_a_clearly_worse_model_is_revoked_and_the_zone_points_back(synthetic_raw_dir, tmp_path, tiny_model_file, tiny_dk1_model_file):
    pred = replace(tiny_model_file, version="de_lu-2026-08", train_cutoff=PRED_CUTOFF)
    worse = replace(pred, version="de_lu-2026-09", train_cutoff=ACTIVE_CUTOFF,
                    median=replace(pred.median, baseline=pred.median.baseline + 10.0))
    dk_pred = replace(tiny_dk1_model_file, version="dk1-2026-08", train_cutoff=PRED_CUTOFF)
    dk_same = replace(dk_pred, version="dk1-2026-09", train_cutoff=ACTIVE_CUTOFF)
    ...  # manifest: de_lu -> de_lu-2026-09, dk1 -> dk1-2026-09
    assert shadow.run([...]) == 0
    (rev,) = json.loads((out / "revokes.json").read_text())
    assert (rev["zone"], rev["revoked"], rev["predecessor"]) == ("de_lu", "de_lu-2026-09", "de_lu-2026-08")
    assert rev["entry"]["version"] == "de_lu-2026-08"
    assert rev["entry"]["model"]["sha256"] == hashlib.sha256(<pred file bytes>).hexdigest()
    assert rev["entry"]["model"]["url"].endswith("/models/de_lu-2026-08.json.gz")
    issue = (out / "issue-de_lu.md").read_text()
    assert "de_lu-2026-08" in issue and "29 days" in issue      # 2026-09-02 .. 2026-09-30
    summary = (out / "summary.md").read_text()
    assert "dk1" in summary and "not more than 1.00" in summary  # composite scored, identical -> keep
    assert "2026-09-02 – 2026-09-30, 29 days" in summary
    assert not (out / "issue-dk1.md").exists()

def test_a_second_run_after_the_revoke_changes_nothing(...):
    # manifest after the revoke: de_lu -> de_lu-2026-08, revoked [de_lu-2026-09]
    assert json.loads((out / "revokes.json").read_text()) == []
    assert "not the newest model of the zone" in (out / "summary.md").read_text()

@pytest.mark.parametrize(("case", "why"), [
    ("revoked", "already revoked"),
    ("newer asset", "not the newest model of the zone"),
    ("no predecessor", "no comparable predecessor"),
    ("predecessor revoked, older one used", None),   # choose returns the older one
    ("predecessor other schema", "no comparable predecessor"),  # features changed -> ModelMismatch
    ("active other schema", "active model cannot be loaded"),
    ("unknown zone", "unknown zone"),
])
def test_choose(case, why, tmp_path, tiny_model_file): ...

def test_too_few_days_are_skipped(synthetic_raw_dir, ...):
    # active cutoff 2026-09-20: 10 target days to 2026-09-30
    assert "fewer than 14 days" in summary and revokes == []

def test_a_missing_file_is_an_error_and_writes_nothing(...):
    # the predecessor's backfill is missing while a revoke is due
    with pytest.raises(FileNotFoundError): shadow.run([...])
    assert not (out / "revokes.json").exists()
```

- [ ] **Step 2: Run them and make sure they fail.**
Run: `.venv/bin/python -m pytest tests/training/test_shadow.py -q`
Expected: the new tests FAIL (`AttributeError: module 'training.shadow' has no attribute 'run'`), and Task 2's tests still pass. Run test_composite_training too and expect PASS after the fixture move.

- [ ] **Step 3: Implement `zone_versions`, `choose` and `run`** in `training/shadow.py`, following the rules above. Also add the module docstring, which states the rule and the outputs, and `main()` / `if __name__ == "__main__"`, as in ci.py.

- [ ] **Step 4: Run the tests and make sure they pass.** Run `.venv/bin/python -m pytest tests/training -q` and expect PASS. Run ruff as before.

- [ ] **Step 5: Commit** with the message `Shadow check: compare the active model with its predecessor and write the revokes`.

---

### Task 4: Workflow `shadow.yml`

**Files:**
- Create: `.github/workflows/shadow.yml`
- Test: `tests/test_workflows.py` (add `"shadow.yml"` to `test_every_job_has_a_timeout`, plus the new tests)

**Interfaces:**
- Consumes: Task 3's CLI and `revokes.json` format.
- Produces: job `check` with outputs `revokes` (count) and `read`, and job `revoke`. The revoke job's jq program lives in the env var `APPLY`, so the test can run it.

Header comment: say what it does, why it is dispatched by refresh_data.sh rather than scheduled (GitHub disables schedules after 60 idle days), and the two-job split, as train.yml says.

`check` job (`permissions: contents: read`, `timeout-minutes: 30`):
1. Checkout (`persist-credentials: false`), setup-python 3.12 with the pip cache, then `pip install --require-hashes -r training/requirements.lock`.
2. Restore the raw archive: the same step as train.yml (three `exit 1` cases).
3. Download the manifest and models into `previous/`. Fetch the models release JSON into `$RUNNER_TEMP/models.json`. If there is no release or no manifest: `::notice::`, set `manifest=false`, exit 0. Otherwise, for each `jq -r '.zones | keys[]'` zone:
   - download the manifest model and check its sha256 against the manifest;
   - download up to two older, non-revoked models (train.yml's jq `select … .[-2:]`), each checked against GitHub's `digest` where it has one;
   - download the backfill of each older model (`<version>.backfill.json.gz`), checked the same way.
4. Run `python -m training.shadow --raw training/data/raw --previous previous --assets "$RUNNER_TEMP/models.json" --out out` (only if `manifest == 'true'`). Then `cat out/summary.md >> "$GITHUB_STEP_SUMMARY"` and `echo "revokes=$(jq length out/revokes.json)" >> "$GITHUB_OUTPUT"`.
5. `actions/upload-artifact@v4` with name `shadow`, path `out/` and `retention-days: 7`, only if the shadow step ran.

`revoke` job:
- Settings: `needs: check`; `if: needs.check.outputs.revokes != '' && needs.check.outputs.revokes != '0'`; `permissions: {contents: write, issues: write}`; env `GH_TOKEN`, `GH_REPO`; `timeout-minutes: 30`.
- Step 1: download the artifact `shadow` to `out`.
- Step 2: verify the predecessor's files. For each change, download its model and backfill (names from `.entry.model.name` and `.entry.backfill.name`) to `$RUNNER_TEMP/check`. Check `sha256sum -c` and the byte size (`stat -c %s`) against the entry. This does not rely on the API's `digest`.
- Step 3: rewrite the manifest. Download the current `manifest.json` to `$RUNNER_TEMP/current`, then run `jq --slurpfile ch out/revokes.json --arg now "$(date -u +%Y-%m-%dT%H:%M:%S+00:00)" "$APPLY"` into `$RUNNER_TEMP/manifest.json`. Then `gh release upload models "$RUNNER_TEMP/manifest.json" --clobber`.

  `APPLY` (env):
  ```jq
  reduce $ch[0][] as $c (.;
    .revoked = (((.revoked // []) + [$c.revoked]) | unique)
    | if .zones[$c.zone].version == $c.revoked then .zones[$c.zone] = $c.entry else . end)
  | .updated = $now
  ```
- Step 4: open and close the info issue. For each change:
  - Set `title="Model $version revoked automatically"`.
  - Skip if an issue with exactly that title exists in any state (`gh issue list --state all --search "in:title \"$title\"" --json number,title` + `select(.title == $t)`).
  - Otherwise append `Run: $GITHUB_SERVER_URL/$GITHUB_REPOSITORY/actions/runs/$GITHUB_RUN_ID` to `out/issue-$zone.md`.
  - Then `url=$(gh issue create --title "$title" --body-file …)` and `gh issue close "${url##*/}" --comment "No action needed; installs switch back on their next daily check."`.

- [ ] **Step 1: Write the failing tests** in `tests/test_workflows.py`:

```python
def test_shadow_workflow_triggers_permissions_and_concurrency():
    wf = _load("shadow.yml")
    assert set(_on(wf)) == {"workflow_dispatch"}
    assert wf["permissions"] == {"contents": "read"}
    assert wf["concurrency"] == {"group": "train", "cancel-in-progress": False}
    assert wf["jobs"]["check"]["permissions"] == {"contents": "read"}
    assert wf["jobs"]["revoke"]["permissions"] == {"contents": "write", "issues": "write"}
    assert wf["jobs"]["revoke"]["needs"] == "check"
    assert "environment" not in wf["jobs"]["revoke"]

def test_shadow_revoke_job_runs_no_repository_code():   # as the train publish test
def test_shadow_check_runs_the_shadow_module_on_the_published_archive():
    # the restore step's three exit 1, the --previous/--assets/--out args, upload-artifact after it

@pytest.mark.skipif(shutil.which("jq") is None, reason="needs jq")
@pytest.mark.parametrize(("current_version", "repointed"), [("de_lu-2026-09", True), ("de_lu-2026-10", False)])
def test_shadow_apply_rewrites_only_what_it_judged(current_version, repointed):
    apply = _step(_steps(_load("shadow.yml"), "revoke"), "$APPLY")["env"]["APPLY"]
    current = {"format": 1, "updated": "x", "revoked": ["nl-2026-10"],
               "zones": {"de_lu": {"version": current_version}, "nl": {"version": "nl-2026-11"}}}
    ch = [{"zone": "de_lu", "revoked": "de_lu-2026-09", "predecessor": "de_lu-2026-08",
           "entry": {"version": "de_lu-2026-08"}}]
    got = _jq(apply, current, ch=ch, now="T")          # helper: subprocess jq with --slurpfile/--arg
    assert got["revoked"] == ["de_lu-2026-09", "nl-2026-10"]
    assert got["zones"]["nl"] == {"version": "nl-2026-11"} and got["updated"] == "T"
    assert got["zones"]["de_lu"]["version"] == ("de_lu-2026-08" if repointed else current_version)
    assert _jq(apply, got, ch=ch, now="T") == got     # applying twice changes nothing

def test_shadow_issue_is_opened_once_and_closed():
    run = _step(_steps(_load("shadow.yml"), "revoke"), "revoked automatically")["run"]
    assert "--state all" in run and run.index("gh issue create") < run.index("gh issue close")
    assert "No action needed; installs switch back on their next daily check." in run

def test_shadow_verifies_the_predecessor_files_before_the_manifest():
    # sha256sum -c and stat -c %s appear before `gh release upload models`; the upload uses --clobber, once
```

- [ ] **Step 2: Run them and make sure they fail.**
Run: `.venv/bin/python -m pytest tests/test_workflows.py -k shadow -q`
Expected: FAIL (`FileNotFoundError: shadow.yml`).

- [ ] **Step 3: Write `.github/workflows/shadow.yml`** as described above.

- [ ] **Step 4: Run the tests and make sure they pass.** Run `.venv/bin/python -m pytest tests/test_workflows.py -q` and expect PASS. Check the YAML with `uvx actionlint .github/workflows/shadow.yml` if it is available; otherwise rely on CI.

- [ ] **Step 5: Commit** with the message `Shadow check: weekly workflow that revokes and tells the owner`.

---

### Task 5: train.yml publish merges with the current manifest

**Files:**
- Modify: `.github/workflows/train.yml` (the "Publish the models" step, and the header comment on the concurrency group)
- Test: `tests/test_workflows.py`

**Interfaces:**
- Produces: env var `MERGE` on the publish step, holding the jq program. Called with `--slurpfile cur <current manifest> --arg passed "$PASSED"` on `out/manifest.json`.

The step order inside `run` changes to:
1. sha check of `out/manifest.json` (as today);
2. create the release if missing;
3. upload the versioned assets;
4. **if `gh release view models --json assets -q '.assets[].name' | grep -qx manifest.json`**, download it to `$RUNNER_TEMP/current/` and run `jq --slurpfile cur … --arg passed "$PASSED" "$MERGE" out/manifest.json > "$RUNNER_TEMP/merged.json" && mv "$RUNNER_TEMP/merged.json" out/manifest.json`. A failed download fails the step; it never silently skips the merge;
5. the sha check again, on the merged `out/manifest.json`;
6. `gh release upload models out/manifest.json --clobber` and the notes, unchanged.

`MERGE` (env):
```jq
. as $new | $cur[0] as $c
| ($passed | split(" ") | map(select(. != "") | sub("-[0-9]{4}-[0-9]{2}$"; ""))) as $zs
| (((($c.revoked // []) + ($new.revoked // [])) | unique)) as $r
| $c | .zones = ($c.zones + ($new.zones | with_entries(select(.key as $k | $zs | index($k)))))
| .updated = $new.updated
| if ($r | length) > 0 then .revoked = $r else del(.revoked) end
```

- [ ] **Step 1: Write the failing tests.**

```python
@pytest.mark.skipif(shutil.which("jq") is None, reason="needs jq")
def test_train_publish_merges_with_the_current_manifest():
    merge = _step(_steps(_load("train.yml"), "publish"), "gh release upload models")["env"]["MERGE"]
    new = {"format": 1, "updated": "N", "zones": {"de_lu": {"version": "de_lu-2027-01"},
           "dk1": {"version": "dk1-2026-12"}, "nl": {"version": "nl-2026-12"}}}        # read hours ago
    cur = {"format": 1, "updated": "C", "revoked": ["dk1-2026-12"],
           "zones": {"de_lu": {"version": "de_lu-2026-12"}, "dk1": {"version": "dk1-2026-11"},
                     "nl": {"version": "nl-2026-12"}}}                                 # shadow revoked dk1 since
    got = _jq(merge, new, cur=cur, passed="de_lu-2027-01")
    assert got["zones"]["de_lu"]["version"] == "de_lu-2027-01"    # this run's zone
    assert got["zones"]["dk1"]["version"] == "dk1-2026-11"        # the revoke is kept
    assert got["revoked"] == ["dk1-2026-12"] and got["updated"] == "N"
    assert "revoked" not in _jq(merge, new, cur={**cur, "revoked": []}, passed="de_lu-2027-01")

def test_train_publish_merges_right_before_the_manifest_upload():
    run = _step(_steps(_load("train.yml"), "publish"), "gh release upload models")["run"]
    assets = run.index('gh release upload models "out/$zone')
    merge = run.index('"$MERGE"')
    assert assets < merge < run.index("gh release upload models out/manifest.json --clobber")
    calls = [i for i in range(len(run)) if run.startswith("check_manifest\n", i) or run.startswith("check_manifest;", i)]
    assert len(calls) == 2 and calls[0] < assets and calls[1] > merge   # before the uploads, on the merged manifest
```

Move the `_jq` helper from Task 4 to module level if it is not there yet. Keep `test_train_workflow_never_replaces_a_published_version` unchanged; it must still pass.

- [ ] **Step 2: Run them and make sure they fail.**
Run: `.venv/bin/python -m pytest tests/test_workflows.py -k "train" -q`
Expected: the new tests FAIL with `KeyError: 'env'` or `'MERGE'`.

- [ ] **Step 3: Implement the step changes** as listed. Put the sha check loop in a shell function `check_manifest()` (one `sha256sum -c -` inside), called once before the asset uploads and once on the merged manifest.

- [ ] **Step 4: Run the tests and make sure they pass.** Run `.venv/bin/python -m pytest tests/test_workflows.py -q` and expect PASS.

- [ ] **Step 5: Commit** with the message `Train: merge with the current manifest before uploading, so a revoke is never undone`.

---

### Task 6: refresh_data.sh `--shadow`, issue cleanup, docs

**Files:**
- Modify: `training/refresh_data.sh`
- Modify: `docs/model.md` (section "Model updates")
- Test: `tests/test_workflows.py`

**Interfaces:**
- Consumes: `shadow.yml` (Task 4).
- Produces: usage `training/refresh_data.sh [--no-train | --shadow]`. `--shadow` means: no Train, then `gh workflow run shadow.yml --ref main` after the upload.

Changes to `refresh_data.sh`:
- Parse the arguments into `train` and `shadow` variables. The usage line becomes `usage: $0 [--no-train | --shadow]`.
- The header says "Raw-data refresh on the data host, then the training or the weekly shadow check". The crontab block gets the second line `47 3 * * 1 cd ~/spot-forecast/repo && git pull -q --ff-only && training/refresh_data.sh --shadow >> ~/spot-forecast/refresh.log 2>&1`, plus a sentence on Monday the 3rd: the lock skips that week's check.
- The issue body says "The raw-data refresh on … failed in: $step." and "Nothing was uploaded and no workflow was started."
- After the dispatches, close the issue: find the open "Training data refresh failed" issue with the same `gh issue list … --jq` as `fail()`, then run `gh issue close "$open" --comment "Fixed by the run of $(date -I) on $(hostname -f)."`. Both commands carry `|| true`, so this never trips the ERR trap.

`docs/model.md`: add a bullet after the quality-gate bullet, in the doc's plain style:

> Every Monday the same host fetches the new data again and a second workflow compares each zone's published model with the one before it, on the days since the newer one's training cutoff, which neither has trained on. If the newer model is clearly worse (over at least 14 days, by more than 0.1 ct/kWh on average, and the gap holds up when the days are resampled), it is revoked automatically: the manifest points back to the model before it, and installs switch back on their next daily check.

- [ ] **Step 1: Write the failing tests.** Extend `test_refresh_script_archives_only_open_data_then_starts_the_training`, or add a sibling test:

```python
def test_refresh_script_starts_the_shadow_check_weekly():
    script = REFRESH.read_text()
    assert "--shadow) train=false; shadow=true ;;" in script.replace("  ", " ")
    upload = script.index('gh release upload training-data "$BASE/raw.tar.gz" --clobber')
    assert upload < script.index("gh workflow run shadow.yml --ref main")
    assert "47 3 * * 1 " in script and "refresh_data.sh --shadow" in script
    assert "17 3 3 * * " in script

def test_refresh_script_closes_its_issue_after_a_good_run():
    script = REFRESH.read_text()
    close = script.index("gh issue close")
    assert close > script.index("gh workflow run shadow.yml") and close > script.index("gh workflow run train.yml")
    assert "Fixed by the run of" in script
    line = next(l for l in script.splitlines() if "gh issue close" in l)
    assert line.rstrip().endswith("|| true")
```

- [ ] **Step 2: Run them and make sure they fail.**
Run: `.venv/bin/python -m pytest tests/test_workflows.py -k refresh -q`
Expected: FAIL.

- [ ] **Step 3: Implement the script and doc changes.** Check the script with `bash -n training/refresh_data.sh`, and with `shellcheck training/refresh_data.sh` if it is installed.

- [ ] **Step 4: Run the tests and make sure they pass.** Run the full suite with `.venv/bin/python -m pytest tests -q` and expect PASS, then run ruff.

- [ ] **Step 5: Commit** with the message `Refresh: weekly --shadow run, and close the refresh issue after a good run`.

---

### Task 7: Ship and switch on

No code. These steps need the owner's go-ahead for the PR and merge, as for #24.

- [ ] **Step 1:** Push `shadow-check-design` and open a PR covering the spec, the plan and Tasks 1 to 6. Wait for CI to be green (`tests-training` runs the `@needs_raw` tests), then merge once the owner agrees.
- [ ] **Step 2:** Smoke test through the real path: on proxy.valerius.email (knock-py and ssh in the same Bash call) run `cd ~/spot-forecast/repo && git pull -q --ff-only && training/refresh_data.sh --shadow`. A hand dispatch of shadow.yml alone would score the archive of 3 December. Expected: the refresh uploads, `shadow.yml` starts, its `check` job passes, and the summary names for every zone a last complete day of the day before the run (e.g. 2026-12-13 for a run on the 14th) and a skip for "fewer than 21 days" (about two weeks since cutoff 2026-12-01); `revoke` is skipped. A last complete day around 2026-12-02 would mean the weekly fetch does not extend the month: stop and investigate.
- [ ] **Step 3:** On proxy.valerius.email, run knock-py first and then ssh in the same Bash call. Add the weekly crontab line from Task 6 and check it with `crontab -l`.
- [ ] **Step 4:** Update the memory file `training-data-host.md`: the weekly `--shadow` cron and what shadow.yml does.
