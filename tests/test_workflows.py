"""Structure of the GitHub workflows, hacs.json and CODEOWNERS."""

from __future__ import annotations

import json
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile

import pytest

yaml = pytest.importorskip("yaml")

REPO = Path(__file__).resolve().parents[1]
WORKFLOWS = REPO / ".github" / "workflows"
REFRESH = REPO / "training" / "refresh_data.sh"


def _load(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text())


def _on(wf: dict) -> dict:
    # YAML 1.1 reads the bare key `on` as the boolean True.
    return wf.get("on", wf.get(True))


def _steps(wf: dict, job: str) -> list[dict]:
    return wf["jobs"][job]["steps"]


def _step(steps: list[dict], needle: str) -> dict:
    """The only step whose ``run`` contains ``needle``."""
    found = [s for s in steps if needle in s.get("run", "")]
    assert len(found) == 1, f"{len(found)} steps run {needle!r}"
    return found[0]


def _index(steps: list[dict], needle: str) -> int:
    return steps.index(_step(steps, needle))


def _commands(run: str, program: str) -> list[list[str]]:
    """Every command line in ``run`` that starts with ``program``, split into words."""
    out = []
    for line in run.replace("\\\n", " ").splitlines():
        words = shlex.split(line.strip(), comments=True)
        if words and words[0] == program:
            out.append(words)
    return out


def _jq(program: str, data, **args) -> object:
    """``data`` through the jq ``program``: a ``str`` keyword is an ``--arg``, any other value
    a ``--slurpfile`` (so the program reads it as ``$name[0]``)."""
    with tempfile.TemporaryDirectory() as tmp:
        cmd = ["jq", "-c"]
        for name, value in args.items():
            if isinstance(value, str):
                cmd += ["--arg", name, value]
            else:
                path = Path(tmp) / f"{name}.json"
                path.write_text(json.dumps(value))
                cmd += ["--slurpfile", name, str(path)]
        done = subprocess.run(
            [*cmd, program], input=json.dumps(data), capture_output=True, text=True, check=True
        )
    return json.loads(done.stdout)


def test_train_workflow_triggers_and_permissions():
    wf = _load("train.yml")
    on = _on(wf)
    # started by training/refresh_data.sh (or by hand), never on a schedule of its own
    assert set(on) == {"workflow_dispatch"}
    assert wf["permissions"] == {"contents": "read"}
    assert wf["concurrency"]["group"] == "train"
    assert wf["env"]["FORCE_JAVASCRIPT_ACTIONS_TO_NODE24"] is True
    jobs = wf["jobs"]
    # the training code and its third-party packages only ever see a read-only token
    assert jobs["train"]["permissions"] == {"contents": "read"}
    assert jobs["publish"]["permissions"] == {"contents": "write", "issues": "write"}
    assert jobs["publish"]["needs"] == "train"


def test_train_workflow_publish_job_runs_no_repository_code():
    publish = _load("train.yml")["jobs"]["publish"]
    uses = [s["uses"] for s in publish["steps"] if "uses" in s]
    assert uses and all(u.startswith("actions/download-artifact@") for u in uses)
    for step in publish["steps"]:
        run = step.get("run", "")
        for program in ("pip", "python", "python3", "uv", "npm"):
            assert not _commands(run, program), (program, step.get("name"))
    # without a checkout, gh needs to be told the repository
    assert publish["env"]["GH_REPO"] == "${{ github.repository }}"


def test_training_installs_the_hash_locked_requirements():
    lock = (REPO / "training" / "requirements.lock").read_text()
    assert "scikit-learn==1.9.1 \\\n    --hash=sha256:" in lock
    pinned = [line for line in lock.splitlines() if line and not line.startswith((" ", "#"))]
    assert pinned and all("==" in line and line.endswith("\\") for line in pinned)
    train = _steps(_load("train.yml"), "train")
    tests = _steps(_load("validate.yml"), "tests-training")
    for steps in (train, tests):
        step = _step(steps, "training/requirements.lock")
        assert step["run"] == "pip install --require-hashes -r training/requirements.lock"
        setup = next(s for s in steps if s.get("uses", "").startswith("actions/setup-python"))
        assert setup["with"]["python-version"] == "3.12"  # what the lock is compiled for
        assert setup["with"]["cache-dependency-path"] == "training/requirements.lock"
    for wf in ("train.yml", "validate.yml", "release.yml"):
        assert "-r training/requirements.txt" not in (WORKFLOWS / wf).read_text(), wf


@pytest.mark.parametrize(
    "workflow", ["train.yml", "validate.yml", "release.yml", "pages.yml", "shadow.yml"]
)
def test_every_job_has_a_timeout(workflow):
    for name, job in _load(workflow)["jobs"].items():
        expected = 360 if (workflow, name) == ("train.yml", "train") else 30
        assert job.get("timeout-minutes") == expected, name


@pytest.mark.parametrize(
    ("workflow", "needs"),
    [
        (
            "validate.yml",
            [
                "hassfest",
                "hacs",
                "tests",
                "tests-training",
                "tests-homeassistant",
                "tests-homeassistant-beta",
                "docs",
                "model-age",
                "lint",
            ],
        ),
    ],
)
def test_workflows_keep_their_schedule_enabled(workflow, needs):
    wf = _load(workflow)
    keepalive = wf["jobs"]["keepalive"]
    assert keepalive["permissions"] == {"actions": "write"}
    assert keepalive["needs"] == needs
    assert keepalive["if"].startswith("always()")
    (step,) = keepalive["steps"]
    assert step["run"] == (
        f'gh api -X PUT "repos/$GITHUB_REPOSITORY/actions/workflows/{workflow}/enable"'
    )
    # every other job of the workflow runs before it
    assert set(wf["jobs"]) - {"keepalive"} == set([needs] if isinstance(needs, str) else needs)


def test_train_workflow_keeps_data_releases_out_of_hacs():
    steps = _steps(_load("train.yml"), "publish")
    sources = {
        "models": [s.get("run", "") for s in steps],
        "training-data": [REFRESH.read_text()],
    }
    for tag, runs in sources.items():
        create = [
            c
            for run in runs
            for c in _commands(run, "gh")
            if c[:4] == ["gh", "release", "create", tag]
        ]
        assert len(create) == 1 and {"--prerelease", "--latest=false"} <= set(create[0])
        # every run, also for a release created by hand
        assert any(f"gh release edit {tag} --prerelease --latest=false" in run for run in runs)
    edit = _step(steps, "gh release edit models --prerelease --latest=false")
    assert "if" not in edit


def test_train_workflow_publishes_only_on_pass():
    wf = _load("train.yml")
    train, publish = _steps(wf, "train"), _steps(wf, "publish")
    ci = _step(train, "python -m training.ci_zones")
    gate = _step(train, "jq -r '.passed | join")
    upload = _step(publish, "gh release upload models")
    issue = _step(publish, "Model training gate failed")
    assert ci["id"] == "ci"
    assert gate["id"] == "gate" and "if" not in gate  # runs only after the ci step succeeded
    assert "already_published" in gate["run"]
    outputs = wf["jobs"]["train"]["outputs"]
    for name in ("read", "passed", "failed", "lagged", "manifest"):
        assert outputs[name] == f"${{{{ steps.gate.outputs.{name} }}}}"
    assert upload["if"] == (
        "needs.train.outputs.passed != '' && needs.train.outputs.manifest == 'true'"
    )
    assert upload["env"]["PASSED"] == "${{ needs.train.outputs.passed }}"
    assert issue["if"] == "needs.train.outputs.failed != ''"
    assert issue["env"]["FAILED"] == "${{ needs.train.outputs.failed }}"
    assert '--body-file "out/$zone/issue.md"' in issue["run"]
    # the manifest goes up only if it names the very files about to be uploaded
    assert upload["run"].index("sha256sum -c") < upload["run"].index("gh release upload")
    assert "select(.version == $v)" in upload["run"]


def test_train_workflow_fails_the_run_for_an_erroring_zone_after_the_hand_over():
    wf = _load("train.yml")
    train = _steps(wf, "train")
    ci = _step(train, "python -m training.ci_zones")
    # a zone's error does not stop the step before the results are read and handed on
    assert 'python -m training.ci_zones "${args[@]}" 2>out/ci-stderr.txt || rc=$?' in ci["run"]
    assert ci["run"].rstrip().endswith("fi") and "out/summary.json" in ci["run"]
    last = train[-1]
    assert last["if"] == "steps.gate.outputs.errors != ''"
    assert "exit 1" in last["run"]
    uploads = [s for s in train if "upload-artifact" in s.get("uses", "")]
    assert train.index(uploads[-1]) < train.index(last)


def test_train_workflow_override_only_by_hand():
    wf = _load("train.yml")
    (name,) = _on(wf)["workflow_dispatch"]["inputs"]
    assert name == "accept_incomparable"
    field = _on(wf)["workflow_dispatch"]["inputs"][name]
    assert field["type"] == "boolean" and field["default"] is False
    assert "feature-schema change" in field["description"]
    ci = _step(_steps(wf, "train"), "python -m training.ci_zones")
    assert ci["env"]["ACCEPT_INCOMPARABLE"] == (
        "${{ github.event_name == 'workflow_dispatch' && inputs.accept_incomparable == true }}"
    )
    run = ci["run"]
    assert 'if [ "$ACCEPT_INCOMPARABLE" = true ]; then' in run
    assert run.index("args+=(--accept-incomparable)") < run.index("python -m training.ci_zones")
    # the input reaches nothing else
    text = (WORKFLOWS / "train.yml").read_text()
    assert text.count("inputs.accept_incomparable") == 1


def test_train_workflow_hands_its_files_to_publish():
    wf = _load("train.yml")
    train, publish = _steps(wf, "train"), _steps(wf, "publish")
    uploads = {s["with"]["name"]: s for s in train if "upload-artifact" in s.get("uses", "")}
    assert set(uploads) == {"out"}
    assert uploads["out"]["with"]["path"] == "out/"
    assert uploads["out"]["if"] == "steps.gate.outputs.read == 'true'"
    downloads = {s["with"]["name"]: s for s in publish if "download-artifact" in s.get("uses", "")}
    assert set(downloads) == {"out"}
    # the zones that passed go up also when another zone's training errored
    assert wf["jobs"]["publish"]["if"] == "always() && needs.train.outputs.read == 'true'"


def test_train_workflow_compares_with_up_to_three_published_models():
    train = _steps(_load("train.yml"), "train")
    previous = _step(train, "releases/tags/models")
    run = previous["run"]
    # per zone, into its own directory
    assert "for zone in $(python -m training.zones); do" in run
    assert 'echo "$sha  previous/$zone/$name" | sha256sum -c -' in run
    assert 'test("^" + $z + "-[0-9]{4}-[0-9]{2}' in run
    assert ".[-2:]" in run and "revoked" in run  # two older ones, never a revoked one
    ci = _step(train, "python -m training.ci_zones")
    assert "--previous previous" in ci["run"]
    # writes belong to the publish job
    assert "gh release edit" not in "".join(s.get("run", "") for s in train)


def test_train_workflow_never_replaces_a_published_version():
    publish = _step(_steps(_load("train.yml"), "publish"), "gh release upload models")
    commands = _commands(publish["run"], "gh")
    uploads = [c for c in commands if c[:3] == ["gh", "release", "upload"]]
    assert len(uploads) == 2
    # the versioned assets of every passed zone: an existing name fails the step
    assert uploads[0][:4] == ["gh", "release", "upload", "models"]
    assert [u.removeprefix("out/$zone/$version") for u in uploads[0][4:]] == [
        ".json.gz",
        ".backfill.json.gz",
        ".report.md",
    ]
    # the manifest goes up last and once: it must never name assets that are not there yet
    assert uploads[1] == ["gh", "release", "upload", "models", "out/manifest.json", "--clobber"]
    assert commands.index(uploads[1]) == len(commands) - 3  # then only the notes
    run = publish["run"]
    assert run.index("for version in $PASSED; do", run.index("gh release create")) < run.index(
        'gh release upload models "out/$zone'
    )


def test_train_workflow_prepends_the_reports_to_the_release_notes():
    publish = _step(_steps(_load("train.yml"), "publish"), "gh release upload models")
    run = publish["run"]
    earlier = run.index("gh release view models --json body -q .body")
    assert run.index("gh release upload models out/manifest.json") < earlier
    assert run.index('cat "out/$zone/release-notes.md"') < earlier
    assert 'cat "$RUNNER_TEMP/new-notes.md" "$RUNNER_TEMP/earlier-notes.md"' in run
    assert run.rstrip().endswith('gh release edit models --notes-file "$RUNNER_TEMP/notes.md"')


@pytest.mark.parametrize("title", ["Model training gate failed", "Model training waiting for data"])
def test_train_workflow_opens_an_issue_only_once(title):
    run = _step(_steps(_load("train.yml"), "publish"), title)["run"]
    assert run.index("gh issue list --state open --search") < run.index("gh issue create")
    assert "select(.title == $t)" in run


def test_train_workflow_opens_data_lag_issue():
    wf = _load("train.yml")
    lag = _step(_steps(wf, "publish"), "Model training waiting for data")
    assert lag["if"] == "needs.train.outputs.lagged != ''"
    assert "out/ci-stderr.txt" in lag["run"] and "$LAGGED" in lag["run"]
    ci = _step(_steps(wf, "train"), "python -m training.ci_zones")
    assert "2>out/ci-stderr.txt" in ci["run"].replace(" ", "")
    assert "--cutoff" in ci["run"]


def test_train_workflow_trains_on_the_published_archive_only():
    wf = _load("train.yml")
    steps = _steps(wf, "train")
    restore = _step(steps, "releases/tags/training-data")
    # no archive is an error now: the workflow never fetches from scratch
    assert restore["run"].count("exit 1") == 3 and "exit 0" not in restore["run"]
    assert "gh release download training-data -p raw.tar.gz" in restore["run"]
    assert _index(steps, "releases/tags/training-data") < _index(
        steps, "python -m training.ci_zones"
    )
    text = (WORKFLOWS / "train.yml").read_text()
    assert "training.fetch" not in text and "training-data raw.tar.gz" not in text
    assert "keepalive" not in wf["jobs"]


def test_refresh_script_archives_only_open_data_then_starts_the_training():
    script = REFRESH.read_text()
    assert script.startswith("#!/usr/bin/env bash\n") and "set -euo pipefail" in script
    assert REFRESH.stat().st_mode & 0o111
    (tar,) = [c for c in _commands(script, "tar") if c[1] == "-czf"]
    assert tar[:5] == ["tar", "-czf", "$BASE/raw.tar.gz", "-C", "$DATA"]
    assert [p.rstrip("/") for p in tar[5:]] == [
        "raw/prices",
        "raw/weather",
        "raw/installed_power.json",
    ]
    fetch = script.index("-m training.fetch --raw")
    upload = script.index('gh release upload training-data "$BASE/raw.tar.gz" --clobber')
    start = script.index("gh workflow run train.yml --ref main")
    assert fetch < script.index("tar -czf") < upload < start
    # a failure opens one issue and stops before the upload
    assert "trap " in script and "gh issue create" in script
    assert "--accept-incomparable" not in script and "accept_incomparable" not in script


def test_validate_workflow_has_matrix_floor_and_latest():
    wf = _load("validate.yml")
    assert _on(wf)["schedule"] == [{"cron": "0 4 * * 1"}]
    jobs = wf["jobs"]
    assert {"hassfest", "hacs", "tests", "tests-homeassistant", "lint"} <= set(jobs)
    hacs = next(s for s in jobs["hacs"]["steps"] if s.get("uses") == "hacs/action@main")
    assert hacs["with"]["category"] == "integration"
    include = jobs["tests-homeassistant"]["strategy"]["matrix"]["include"]
    floor = next(e for e in include if "==" in e["plugin"])
    latest = next(e for e in include if e.get("check_latest"))
    assert floor["plugin"] == "pytest-homeassistant-custom-component==0.13.181"
    assert floor["python"] == "3.13"
    assert "josepy<2" in floor["extra"].split()
    assert latest["plugin"] == "pytest-homeassistant"
    assert latest["python"] == "3.14"
    ha_steps = jobs["tests-homeassistant"]["steps"]
    _step(ha_steps, "pytest tests_ha")
    assert _step(ha_steps, "pypi.org/pypi/homeassistant")["if"] == "matrix.check_latest"
    beta = jobs["tests-homeassistant-beta"]
    assert "schedule" in beta["if"] and "workflow_dispatch" in beta["if"]
    _step(beta["steps"], 'pip install "pytest-homeassistant>=2026.12.0b0"')
    _step(beta["steps"], "pytest tests_ha")
    _step(jobs["tests"]["steps"], "pip install -r tests/requirements.txt")
    _step(jobs["lint"]["steps"], "pip install ruff==0.16.5")
    age = _step(jobs["model-age"]["steps"], "python tools/check_model_age.py")
    assert age["env"]["GH_TOKEN"] == "${{ github.token }}"  # the API check of the release


def test_validate_workflow_runs_once_per_change():
    """Branches run through their pull request, tags not at all; superseded runs are cancelled."""
    wf = _load("validate.yml")
    on = _on(wf)
    assert on["push"] == {"branches": ["main"]}
    assert "pull_request" in on
    assert wf["concurrency"]["group"] == "validate-${{ github.event_name }}-${{ github.ref }}"
    cancel = wf["concurrency"]["cancel-in-progress"]
    assert "push" in cancel and "pull_request" in cancel and "schedule" not in cancel


def test_release_workflow_zips_after_model_fetch():
    wf = _load("release.yml")
    assert _on(wf)["release"]["types"] == ["published"]
    assert wf["permissions"] == {"contents": "read"}
    assert wf["jobs"]["zip"]["permissions"] == {"contents": "read"}
    steps = _steps(wf, "zip")
    check = _index(steps, 'if [ "${TAG#v}" != "$version" ]')
    install = _index(steps, "pip install --require-hashes -r training/requirements.lock")
    fetch = _index(steps, "tools/fetch_published_model.py custom_components/spot_forecast/models")
    zip_ = _index(steps, "zip -r")
    assert check < install < fetch < zip_
    assert "__pycache__" in steps[zip_]["run"]
    assert (
        'zip -j "$GITHUB_WORKSPACE/spot_forecast.zip" "$GITHUB_WORKSPACE/LICENSE"'
        in (steps[zip_]["run"])
    )
    assert "jq -r .version custom_components/spot_forecast/manifest.json" in steps[check]["run"]
    # the token that can write the release only attaches the ZIP the read-only job built
    upload = wf["jobs"]["upload"]
    assert upload["needs"] == "zip"
    assert upload["permissions"] == {"contents": "write"}
    (attach,) = [s for s in upload["steps"] if "run" in s]
    assert attach["run"] == 'gh release upload "$TAG" spot_forecast.zip --clobber'
    assert [s["uses"].split("@")[0] for s in upload["steps"] if "uses" in s] == [
        "actions/download-artifact"
    ]


def test_hacs_json_values():
    assert json.loads((REPO / "hacs.json").read_text()) == {
        "name": "Spot Forecast",
        "render_readme": True,
        "homeassistant": "2024.11.0",
        "zip_release": True,
        "filename": "spot_forecast.zip",
        # HACS filters by region: the countries of all the zones
        "country": ["BE", "CH", "DE", "DK", "LU", "NL", "NO"],
    }


def test_codeowners():
    assert (REPO / ".github" / "CODEOWNERS").read_text().strip() == "* @cygnusb"


def test_pages_workflow_builds_site_then_strict_docs():
    wf = _load("pages.yml")
    steps = _steps(wf, "deploy")
    assert _index(steps, "tools/build_site.py _site") < _index(steps, "mkdocs build --strict")
    assert wf["jobs"]["deploy"]["environment"]["name"] == "github-pages"
    # the monthly training edits the rolling `models` release: no redeploy for that
    assert (
        "startsWith(github.event.release.tag_name, 'v')" in (wf["jobs"]["redeploy-from-main"]["if"])
    )


def test_validate_workflow_checks_the_docs():
    steps = _steps(_load("validate.yml"), "docs")
    assert _index(steps, "tools/build_site.py _site") < _index(steps, "mkdocs build --strict")


def test_shadow_workflow_triggers_permissions_and_concurrency():
    wf = _load("shadow.yml")
    # started by training/refresh_data.sh (or by hand), never on a schedule of its own
    assert set(_on(wf)) == {"workflow_dispatch"}
    assert wf["permissions"] == {"contents": "read"}
    # never at the same time as a Train run: both write the manifest
    assert wf["concurrency"] == {"group": "train", "cancel-in-progress": False}
    assert wf["jobs"]["check"]["permissions"] == {"contents": "read"}
    assert wf["jobs"]["revoke"]["permissions"] == {"contents": "write", "issues": "write"}
    assert wf["jobs"]["revoke"]["needs"] == "check"
    assert "environment" not in wf["jobs"]["revoke"]
    assert wf["jobs"]["revoke"]["if"] == (
        "needs.check.outputs.revokes != '' && needs.check.outputs.revokes != '0'"
    )


def test_shadow_revoke_job_runs_no_repository_code():
    revoke = _load("shadow.yml")["jobs"]["revoke"]
    uses = [s["uses"] for s in revoke["steps"] if "uses" in s]
    assert uses and all(u.startswith("actions/download-artifact@") for u in uses)
    for step in revoke["steps"]:
        run = step.get("run", "")
        for program in ("pip", "python", "python3", "uv", "npm"):
            assert not _commands(run, program), (program, step.get("name"))
        assert "checkout" not in step.get("uses", "")
    # without a checkout, gh needs to be told the repository
    assert revoke["env"]["GH_REPO"] == "${{ github.repository }}"
    assert revoke["env"]["GH_TOKEN"] == "${{ github.token }}"


def test_shadow_check_runs_the_shadow_module_on_the_published_archive():
    wf = _load("shadow.yml")
    steps = _steps(wf, "check")
    checkout = next(s for s in steps if s.get("uses", "").startswith("actions/checkout"))
    assert checkout["with"]["persist-credentials"] is False
    _step(steps, "pip install --require-hashes -r training/requirements.lock")
    restore = _step(steps, "releases/tags/training-data")
    # no archive is an error: the check never fetches
    assert restore["run"].count("exit 1") == 3 and "exit 0" not in restore["run"]
    assert "gh release download training-data -p raw.tar.gz" in restore["run"]
    previous = _step(steps, "releases/tags/models")
    run = previous["run"]
    assert "jq -r '.zones | keys[]'" in run and "manifest=false" in run
    assert run.rstrip().endswith('echo "manifest=true" >> "$GITHUB_OUTPUT"')
    assert 'echo "$sha  previous/$zone/$name" | sha256sum -c -' in run
    assert ".[-2:]" in run and "revoked" in run  # two older ones, never a revoked one
    assert ".backfill.json.gz" in run  # the predecessor's backfill goes into its entry
    shadow = _step(steps, "python -m training.shadow")
    assert shadow["id"] == "shadow"
    assert shadow["if"] == f"steps.{previous['id']}.outputs.manifest == 'true'"
    (cmd,) = _commands(shadow["run"], "python")
    assert cmd == [
        "python",
        "-m",
        "training.shadow",
        "--raw",
        "training/data/raw",
        "--previous",
        "previous",
        "--assets",
        "$RUNNER_TEMP/models.json",
        "--out",
        "out",
    ]
    assert 'cat out/summary.md >> "$GITHUB_STEP_SUMMARY"' in shadow["run"]
    assert 'echo "revokes=$(jq length out/revokes.json)" >> "$GITHUB_OUTPUT"' in shadow["run"]
    assert "env" not in shadow  # no token near the training code
    outputs = wf["jobs"]["check"]["outputs"]
    for name in ("revokes", "read"):
        assert outputs[name] == f"${{{{ steps.shadow.outputs.{name} }}}}"
    (upload,) = [s for s in steps if "upload-artifact" in s.get("uses", "")]
    assert upload["with"] == {"name": "shadow", "path": "out/", "retention-days": 7}
    assert upload["if"] == "steps.shadow.outputs.read == 'true'"
    order = [
        _index(steps, "releases/tags/training-data"),
        _index(steps, "releases/tags/models"),
        _index(steps, "python -m training.shadow"),
        steps.index(upload),
    ]
    assert order == sorted(order)
    # writes belong to the revoke job
    text = "".join(s.get("run", "") for s in steps)
    assert "gh release upload" not in text and "gh issue" not in text
    (download,) = [s for s in _steps(wf, "revoke") if "download-artifact" in s.get("uses", "")]
    assert download["with"] == {"name": "shadow", "path": "out"}


@pytest.mark.skipif(shutil.which("jq") is None, reason="needs jq")
@pytest.mark.parametrize(
    ("current_version", "repointed"), [("de_lu-2026-09", True), ("de_lu-2026-10", False)]
)
def test_shadow_apply_rewrites_only_what_it_judged(current_version, repointed):
    apply = _step(_steps(_load("shadow.yml"), "revoke"), "$APPLY")["env"]["APPLY"]
    current = {
        "format": 1,
        "updated": "x",
        "revoked": ["nl-2026-10"],
        "zones": {"de_lu": {"version": current_version}, "nl": {"version": "nl-2026-11"}},
    }
    ch = [
        {
            "zone": "de_lu",
            "revoked": "de_lu-2026-09",
            "predecessor": "de_lu-2026-08",
            "entry": {"version": "de_lu-2026-08"},
        }
    ]
    got = _jq(apply, current, ch=ch, now="T")
    assert got["revoked"] == ["de_lu-2026-09", "nl-2026-10"]
    assert got["zones"]["nl"] == {"version": "nl-2026-11"} and got["updated"] == "T"
    assert got["zones"]["de_lu"]["version"] == ("de_lu-2026-08" if repointed else current_version)
    assert _jq(apply, got, ch=ch, now="T") == got  # applying twice changes nothing
    # a manifest without a revoked list yet
    del current["revoked"]
    assert _jq(apply, current, ch=ch, now="T")["revoked"] == ["de_lu-2026-09"]


def test_shadow_apply_runs_on_the_current_manifest():
    run = _step(_steps(_load("shadow.yml"), "revoke"), "$APPLY")["run"]
    download = run.index('gh release download models -p manifest.json -D "$RUNNER_TEMP/current"')
    assert (
        download
        < run.index("--slurpfile ch out/revokes.json")
        < run.index("gh release upload models")
    )


def test_shadow_issue_is_opened_once_and_closed():
    step = _step(_steps(_load("shadow.yml"), "revoke"), "revoked automatically")
    run = step["run"]
    assert 'title="Model $version revoked automatically"' in run
    assert "--state all" in run and "--json number,title,state" in run
    assert '"$FIND"' in run and "select(.title == $t)" in step["env"]["FIND"]
    assert run.index("--state all") < run.index("gh issue create")
    create = run.index("gh issue create")
    assert create < run.index('gh issue close "${url##*/}" --comment "$closing"')
    assert 'closing="No action needed; installs switch back on their next daily check."' in run
    assert "actions/runs/$GITHUB_RUN_ID" in run
    # a failing `gh issue list` must not read as "no issue yet"
    assert "set -o pipefail" in run


def test_shadow_issue_left_open_by_an_earlier_run_is_closed():
    # a run that opened the issue but failed before closing it, then a rerun
    step = _step(_steps(_load("shadow.yml"), "revoke"), "revoked automatically")
    run = step["run"]
    found = run.index('if [ -n "$found" ]; then')
    is_open = run.index('if [ "$state" = OPEN ]; then', found)
    close = run.index('gh issue close "$number" --comment "$closing"', is_open)
    assert close < run.index("continue", found) < run.index("gh issue create")


@pytest.mark.skipif(shutil.which("jq") is None, reason="needs jq")
def test_shadow_issue_lookup_prefers_the_open_one():
    find = "[" + _step(_steps(_load("shadow.yml"), "revoke"), "$FIND")["env"]["FIND"] + "]"
    t = "Model de_lu-2026-09 revoked automatically"
    issues = [
        {"number": 7, "title": "Model de_lu-2026-09 revoked automatically (old)", "state": "OPEN"},
        {"number": 5, "title": t, "state": "CLOSED"},
        {"number": 6, "title": t, "state": "OPEN"},
    ]
    assert _jq(find, issues, t=t) == ["6 OPEN"]
    assert _jq(find, issues[:2], t=t) == ["5 CLOSED"]
    assert _jq(find, issues[:1], t=t) == []
    assert _jq(find, [], t=t) == []


def test_shadow_reads_a_malformed_models_release_as_an_error():
    run = _step(_steps(_load("shadow.yml"), "check"), "releases/tags/models")["run"]
    ok = run.index("200) ;;")
    valid = run.index("""jq -e '.assets | type == "array"' "$RUNNER_TEMP/models.json\"""")
    nothing = run.index('any(.name == "manifest.json")')
    assert ok < valid < nothing
    assert "exit 1" in run[valid:nothing] and "exit 0" not in run[valid:nothing]


_MODELS = "https://github.com/o/r/releases/download/models/"


def _revoke(**change) -> list[dict]:
    base = _MODELS
    good = {
        "zone": "de_lu",
        "revoked": "de_lu-2026-09",
        "predecessor": "de_lu-2026-08",
        "entry": {
            "version": "de_lu-2026-08",
            "model": {"name": "de_lu-2026-08.json.gz", "url": base + "de_lu-2026-08.json.gz"},
            "backfill": {
                "name": "de_lu-2026-08.backfill.json.gz",
                "url": base + "de_lu-2026-08.backfill.json.gz",
            },
        },
    }
    for key, value in change.items():
        *path, last = key.split("__")
        node = good
        for k in path:
            node = node[k]
        node[last] = value
    return [good]


@pytest.mark.skipif(shutil.which("jq") is None, reason="needs jq")
@pytest.mark.parametrize(
    "change",
    [
        {"zone": "de_lu\n"},
        {"zone": "../x"},
        {"zone": "DE_LU"},
        {"zone": 1},
        {"revoked": "de_lu-2026-9"},
        {"revoked": "dk1-2026-09"},
        {"revoked": "de_lu-2026-09\n"},
        {"predecessor": "de_lu-2026-08 x"},
        {"entry__version": "de_lu-2026-07"},
        {"entry__model__name": "*"},
        {"entry__model__url": "https://github.com/o/r/releases/download/models/*"},
        {"entry__backfill__name": "de_lu-2026-08.json.gz"},
        {"entry__backfill__url": "https://example.com/de_lu-2026-08.backfill.json.gz"},
        {"entry__model__url": _MODELS.replace("/o/r/", "/x/r/") + "de_lu-2026-08.json.gz"},
    ],
)
def test_shadow_revoke_job_checks_the_artifacts_strings(change):
    step = _step(_steps(_load("shadow.yml"), "revoke"), "$CHECK")
    assert 'jq -e --arg repo "$GH_REPO" "$CHECK" out/revokes.json' in step["run"]
    check = step["env"]["CHECK"]
    assert _jq(check, _revoke(), repo="o/r") is True
    assert _jq(check, _revoke(**change), repo="o/r") is False
    # before any string from the artifact is used
    assert step["run"].index("$CHECK") < step["run"].index("gh release download")


def test_shadow_verifies_the_predecessor_files_before_the_manifest():
    steps = _steps(_load("shadow.yml"), "revoke")
    runs = "\n".join(s.get("run", "") for s in steps)
    upload = runs.index("gh release upload models")
    assert runs.index("sha256sum -c") < upload and runs.index("stat -c %s") < upload
    # the files the new entry names, checked without GitHub's digest
    assert ".entry.model, .entry.backfill" in runs
    uploads = [
        c
        for s in steps
        for c in _commands(s.get("run", ""), "gh")
        if c[:3] == ["gh", "release", "upload"]
    ]
    assert uploads == [
        ["gh", "release", "upload", "models", "$RUNNER_TEMP/manifest.json", "--clobber"]
    ]


@pytest.mark.skipif(shutil.which("jq") is None, reason="needs jq")
def test_train_publish_merges_with_the_current_manifest():
    merge = _step(_steps(_load("train.yml"), "publish"), "gh release upload models")["env"]["MERGE"]
    new = {  # read hours ago
        "format": 1,
        "updated": "N",
        "zones": {
            "de_lu": {"version": "de_lu-2027-01"},
            "dk1": {"version": "dk1-2026-12"},
            "nl": {"version": "nl-2026-12"},
        },
    }
    cur = {  # the shadow check revoked dk1 since
        "format": 1,
        "updated": "C",
        "revoked": ["dk1-2026-12"],
        "zones": {
            "de_lu": {"version": "de_lu-2026-12"},
            "dk1": {"version": "dk1-2026-11"},
            "nl": {"version": "nl-2026-12"},
        },
    }
    got = _jq(merge, new, cur=cur, passed="de_lu-2027-01")
    assert got["zones"]["de_lu"]["version"] == "de_lu-2027-01"  # this run's zone
    assert got["zones"]["dk1"]["version"] == "dk1-2026-11"  # the revoke is kept
    assert got["revoked"] == ["dk1-2026-12"] and got["updated"] == "N"
    assert "revoked" not in _jq(merge, new, cur={**cur, "revoked": []}, passed="de_lu-2027-01")


def test_train_publish_merges_right_before_the_manifest_upload():
    run = _step(_steps(_load("train.yml"), "publish"), "gh release upload models")["run"]
    assets = run.index('gh release upload models "out/$zone')
    merge = run.index('"$MERGE"')
    assert assets < merge < run.index("gh release upload models out/manifest.json --clobber")
    # the sha check runs before the asset uploads and again on the merged manifest
    lines = run.splitlines()
    calls = [i for i, line in enumerate(lines) if line.strip() == "check_manifest"]
    assert len(calls) == 2
    first, second = (sum(len(x) + 1 for x in lines[:i]) for i in calls)
    assert first < assets and second > merge


def test_refresh_script_starts_the_shadow_check_weekly():
    script = REFRESH.read_text()
    assert "--shadow) train=false; shadow=true ;;" in script.replace("  ", " ")
    assert "usage: $0 [--no-train | --shadow]" in script
    upload = script.index('gh release upload training-data "$BASE/raw.tar.gz" --clobber')
    assert upload < script.index("gh workflow run shadow.yml --ref main")
    assert "47 3 * * 1 " in script and "refresh_data.sh --shadow" in script
    assert "17 3 3 * * " in script


def test_refresh_script_does_not_cancel_a_waiting_train_run():
    # shadow.yml shares the `train` concurrency group: joining it would cancel a pending Train
    script = REFRESH.read_text()
    upload = script.index('gh release upload training-data "$BASE/raw.tar.gz" --clobber')
    check = script.index("gh run list --workflow train.yml")
    shadow = script.index("gh workflow run shadow.yml --ref main")
    assert upload < check < shadow
    assert script.count("gh run list --workflow train.yml") == 1
    assert 'if [ "$shadow" = true ]; then' in script[:check]
    train = script.index("gh workflow run train.yml --ref main")
    assert train < script.rindex('if [ "$shadow" = true ]; then', 0, check)  # Train: no check
    for state in ("queued", "waiting", "pending", "requested"):
        assert f'.status == "{state}"' in script[check : check + 400]
    # a failing gh run list goes through the ERR trap: its step is set, and no `|| true`
    before = script[:check].rstrip().splitlines()[-3:]
    assert any(ln.strip().startswith("step=") for ln in before)
    assert "|| true" not in script[check : script.index("fi", check)]
    assert "a Train run is waiting: not starting the shadow check this week" in script


def test_refresh_script_closes_its_issue_after_a_good_run():
    script = REFRESH.read_text()
    close = script.index("gh issue close")
    assert close > script.index("gh workflow run shadow.yml")
    assert close > script.index("gh workflow run train.yml")
    assert "Fixed by the run of" in script
    line = next(ln for ln in script.splitlines() if "gh issue close" in ln)
    assert line.rstrip().endswith("|| true")
    assert "Nothing was uploaded and no workflow was started." in script


def test_refresh_script_failure_text_says_whether_it_uploaded():
    script = REFRESH.read_text()
    # set before anything can fail (set -u, and the ERR trap reads it)
    assert script.index("uploaded=false") < script.index("trap ")
    upload = script.index('gh release upload training-data "$BASE/raw.tar.gz" --clobber')
    flag = script.index("uploaded=true")
    assert upload < flag < script.index("gh workflow run train.yml --ref main")
    assert flag < script.index("gh run list --workflow train.yml")
    fail = script[script.index("fail() {") : script.index("trap ")]
    branch = fail.index('if [ "$uploaded" = true ]; then')
    after = fail.index("The new archive was uploaded to the training-data release", branch)
    before = fail.index("Nothing was uploaded and no workflow was started.", branch)
    assert branch < after < fail.index("else", branch) < before
