"""Staging and installing a released model (#45, #48): the manifest is the
contract the download tool verifies, so both sides are tested here."""

import copy
import hashlib
import importlib.util
import io
import json
import zipfile
from pathlib import Path

import pytest

from deepquake import ppo, release_model

TOOLS = Path(__file__).resolve().parents[2] / "tools"


def _download_tool():
    spec = importlib.util.spec_from_file_location("download_model", TOOLS / "download_model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _asset(files: dict[str, bytes], manifest: dict) -> bytes:
    """A release asset as the download tool sees it: a zip of the files."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
        for name, data in files.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def _manifest_for(files: dict[str, bytes], *, corrupt: bool = False) -> dict:
    def digest(name: str) -> str:
        value = hashlib.sha256(files[name]).hexdigest()
        return ("0" + value[1:]) if corrupt else value

    return {
        "format_version": 2,
        "name": "roster",
        "source_run": "roster_pool",
        "total_steps": 3,
        "obs_dim": 121,
        "action_nvec": [3, 3, 7, 2],
        "monsters": ["monster_army", "monster_dog"],
        "onnx_sha256": digest("roster.onnx"),
        "sidecar_sha256": digest("roster.onnx.nvec"),
        "monsters_sha256": digest("roster.onnx.monsters"),
    }


def _write_fight_check(
    run,
    classes,
    *,
    kill_rate=0.9,
    facing=0.9,
    sha=None,
    passed=None,
    stage=1,
    idle_kill=0.0,
    idle_damage=0.0,
    found_model=0.9,
    found_script=0.7,
    found_navigator=0.75,
    found_random=0.2,
    found_deaf=0.5,
    hunt_kill_model=0.8,
    hunt_kill_script=0.7,
    hunt_kill_navigator=0.6,
):
    """A fight-check report for ``run``'s checkpoint with the given numbers.

    Version 3 nests each probe's rows under "sight"/"hunt"; a stage-1 report
    carries a passing hunt section unless the found-rate knobs break it.
    """
    from deepquake import fight_check

    side = {
        "usable_tasks": 20,
        "kill_rate": 0.9,
        "damage_rate": 1.0,
        "facing_fraction": 0.95,
        "sight_decisions": 500,
    }
    sight = {
        "reference": dict(side),
        "checkpoint": {**side, "kill_rate": kill_rate, "facing_fraction": facing},
        "random": dict(side),
        "idle": {
            "usable_tasks": 20,
            "kill_rate": idle_kill,
            "damage_rate": idle_damage,
            "facing_fraction": 0.0,
            "sight_decisions": 500,
        },
    }
    cell = {"sight": sight}
    if stage >= 1:
        found = {"usable_tasks": 40, "facing_fraction": 0.9, "sight_decisions": 100}
        cell["hunt"] = {
            "checkpoint": {
                **found,
                "kill_rate": hunt_kill_model,
                "found_rate": found_model,
            },
            "script": {**found, "kill_rate": hunt_kill_script, "found_rate": found_script},
            "navigator": {**found, "kill_rate": hunt_kill_navigator, "found_rate": found_navigator},
            "random": {**found, "kill_rate": 0.1, "found_rate": found_random},
            "idle": {**found, "kill_rate": 0.0, "damage_rate": 0.0, "found_rate": 0.0},
            "deaf": {**found, "kill_rate": 0.5, "found_rate": found_deaf},
        }
    report = {
        "version": fight_check.REPORT_VERSION,
        "checkpoint_sha256": sha or fight_check.sha256_file(run / "checkpoint.pt"),
        "stage": stage,
        "classes": {name: dict(cell) for name in classes},
    }
    if passed is not None:
        report["passed"] = passed
    (run / fight_check.REPORT_NAME).write_text(json.dumps(report))


def test_a_monster_model_is_not_released_without_a_passing_fight_check(tmp_path):
    """The release tool refuses every way of not having passed the check (#65)."""
    pytest.importorskip("torch", reason="needs the 'train' extra: uv sync --extra train")
    from deepquake import monster, monster_env

    ppo.seed_everything(65)
    classes = ["monster_army", "monster_dog"]
    model = ppo.ActorCritic(
        monster.MONSTER_OBS_DIM, monster_env.MONSTER_ACTION_NVEC, hidden=8, n_types=2
    )
    run = tmp_path / "pair"
    run.mkdir()
    ppo.save_checkpoint(run / "checkpoint.pt", model, None, {"total_steps": 1, "monsters": classes})
    models = tmp_path / "models"

    def refused(match):
        with pytest.raises(SystemExit, match=match):
            release_model.release_model(run, models, "pair")
        assert not list((models / "pair").glob("*.onnx*")), "a refused model was left staged"

    refused("has not been checked")
    _write_fight_check(run, classes, sha="0" * 64)
    refused("different checkpoint")
    _write_fight_check(run, classes, kill_rate=0.2)
    refused("kills the standing player in 20%")
    _write_fight_check(run, classes, facing=0.3)
    refused("faces the player on 30%")
    _write_fight_check(run, classes[:1])
    refused("monster_dog: not measured")
    # The report's own verdict is not believed: the numbers are judged again.
    _write_fight_check(run, classes, kill_rate=0.2, passed=True)
    refused("kills the standing player")
    _write_fight_check(run, classes)
    assert release_model.release_model(run, models, "pair").is_file()


def test_the_fight_check_cannot_pass_a_class_its_reference_cannot_measure():
    """A weak reference means the probe is blind there: that is a failure, not a pass."""
    from deepquake import fight_check

    good = {"usable_tasks": 20, "kill_rate": 0.9, "facing_fraction": 0.9}
    assert fight_check.judge_class(good, good) == []
    assert "unmeasured" in fight_check.judge_class(good, {**good, "kill_rate": 0.3})[0]
    assert "unmeasured" in fight_check.judge_class(good, {**good, "usable_tasks": 4})[0]
    # 60% of the reference's rate is the bar, whatever the reference's rate is.
    assert fight_check.judge_class({**good, "kill_rate": 0.54}, good) == []
    assert fight_check.judge_class({**good, "kill_rate": 0.5}, good) != []


def test_a_checkpoint_from_before_the_spec_is_refused(tmp_path, monkeypatch):
    """The report says which stage of docs/RETRAIN_SPEC.md trained the
    checkpoint. One with no stage cannot be judged (retrain spec part 0E)."""
    pytest.importorskip("torch", reason="needs the 'train' extra: uv sync --extra train")
    import sys

    from deepquake import fight_check, monster, monster_env, ppo

    good = {"usable_tasks": 20, "kill_rate": 0.9, "damage_rate": 1.0, "facing_fraction": 0.9}
    calm = {"usable_tasks": 20, "kill_rate": 0.0, "damage_rate": 0.0}
    report = {
        "version": fight_check.REPORT_VERSION,
        "checkpoint_sha256": "0" * 64,
        "classes": {
            "monster_army": {"checkpoint": good, "reference": good, "random": good, "idle": calm}
        },
    }
    assert fight_check.judge({**report, "stage": 1}, ["monster_army"]) == {}
    with pytest.raises(SystemExit, match="before docs/RETRAIN_SPEC.md"):
        fight_check.judge(report, ["monster_army"])

    # The release tool's gate refuses it before it looks at any number.
    run = tmp_path / "old"
    run.mkdir()
    (run / "checkpoint.pt").write_bytes(b"trained long ago")
    report["checkpoint_sha256"] = fight_check.sha256_file(run / "checkpoint.pt")
    (run / fight_check.REPORT_NAME).write_text(json.dumps(report))
    with pytest.raises(SystemExit, match="before docs/RETRAIN_SPEC.md"):
        fight_check.require_passing_report(run / "checkpoint.pt", ["monster_army"])

    # And the check itself refuses such a checkpoint before measuring anything.
    ppo.seed_everything(75)
    model = ppo.ActorCritic(
        monster.MONSTER_OBS_DIM, monster_env.MONSTER_ACTION_NVEC, hidden=8, n_types=1
    )
    stale = tmp_path / "stale"
    stale.mkdir()
    ppo.save_checkpoint(stale / "checkpoint.pt", model, None, {"monsters": ["monster_army"]})
    monkeypatch.setattr(sys, "argv", ["fight_check", str(stale / "checkpoint.pt")])
    with pytest.raises(SystemExit, match="before docs/RETRAIN_SPEC.md"):
        fight_check.main()
    assert not (stale / fight_check.REPORT_NAME).exists()


def test_the_report_says_whether_a_probe_map_was_trained_on():
    """Each class's probe map is a training map, a held-out one or neither,
    as the checkpoint records it."""
    from deepquake import fight_check

    checkpoint = {"maps": ["e1m1", "e1m2"], "held_out": ["e2m1"]}
    assert fight_check.probe_split("e1m1", checkpoint) == "training"
    assert fight_check.probe_split("e2m1", checkpoint) == "held_out"
    assert fight_check.probe_split("e3m1", checkpoint) == "unlisted"
    assert fight_check.probe_split("e1m1", {}) == "unlisted"


def test_the_idle_control_unmeasures_a_map_the_level_fights_on(tmp_path):
    """A monster that never moves or attacks must all but leave the standing
    player alone on a map used to measure a class (retrain spec part 0E)."""
    from deepquake import fight_check

    good = {"usable_tasks": 20, "kill_rate": 0.9, "damage_rate": 1.0, "facing_fraction": 0.9}
    at_the_limits = {
        "usable_tasks": 20,
        "kill_rate": fight_check.IDLE_KILL_LIMIT,
        "damage_rate": fight_check.IDLE_DAMAGE_LIMIT,
    }
    assert fight_check.IDLE_KILL_LIMIT == 0.05 and fight_check.IDLE_DAMAGE_LIMIT == 0.10
    assert fight_check.probe_verdict(good, at_the_limits) == []
    assert fight_check.judge_class(good, good, at_the_limits) == []
    # Above either limit, by however little.
    killing = fight_check.probe_verdict(good, {**at_the_limits, "kill_rate": 0.06})
    assert len(killing) == 1 and "level is doing the fighting" in killing[0]
    hurting = fight_check.probe_verdict(good, {**at_the_limits, "damage_rate": 0.11})
    assert len(hurting) == 1 and "level is doing the fighting" in hurting[0]
    # It outranks the checkpoint's own numbers: beating the reference on such
    # a map is still unmeasured.
    busy = {"usable_tasks": 20, "kill_rate": 0.0, "damage_rate": 0.5}
    assert fight_check.judge_class(good, good, busy) == [fight_check.probe_verdict(good, busy)[0]]
    assert "unmeasured" in fight_check.judge_class(good, good, busy)[0]

    # A report without the idle column cannot pass either.
    report = {
        "version": fight_check.REPORT_VERSION,
        "stage": 1,
        "classes": {"monster_army": {"checkpoint": good, "reference": good, "random": good}},
    }
    assert fight_check.judge(report, ["monster_army"]) == {
        "monster_army": ["unmeasured: the idle control was not played on this map"]
    }
    report["classes"]["monster_army"]["idle"] = at_the_limits
    assert fight_check.judge(report, ["monster_army"]) == {}
    report["classes"]["monster_army"]["idle"] = busy
    assert (
        "level is doing the fighting"
        in fight_check.judge(report, ["monster_army"])["monster_army"][0]
    )

    # And the release tool's gate refuses a model checked on such a map.
    run = tmp_path / "busy"
    run.mkdir()
    (run / "checkpoint.pt").write_bytes(b"a model")
    _write_fight_check(run, ["monster_army"], idle_damage=0.5)
    with pytest.raises(SystemExit, match="level is doing the fighting"):
        fight_check.require_passing_report(run / "checkpoint.pt", ["monster_army"])


def test_the_hunt_gate_needs_a_hunter_that_beats_random():
    """The hunt probe needs proof that its task can be done: a hunter that
    reads the map (the navigator) must find the hidden player more often than
    random. And the script the bars name (the bee-line) must not already
    find the player too often for a model to beat it by H1's margin. Either
    miss is unmeasured, not failed."""
    from deepquake import fight_check

    assert fight_check.HUNT_GATE_SCRIPT_EDGE == 0.15
    assert fight_check.HUNT_GATE_SCRIPT_CEILING == 0.80
    assert fight_check.hunt_gate_reasons(0.70, 0.20, 0.10) == []
    # The bee-line finding nothing is no objection: it is the bar, not the proof.
    assert fight_check.hunt_gate_reasons(0.70, 0.20, 0.0) == []
    edge = fight_check.hunt_gate_reasons(0.50, 0.40, 0.10)
    assert len(edge) == 1 and "navigator" in edge[0] and "does not beat" in edge[0]
    assert "unmeasured" in edge[0]
    ceiling = fight_check.hunt_gate_reasons(0.70, 0.20, 0.85)
    assert len(ceiling) == 1 and "already finds" in ceiling[0] and "unmeasured" in ceiling[0]


def test_the_hunt_script_is_the_specs_bee_line():
    """`hunt_reference_action` is the bar every model is measured against, so
    it is exactly the spec's four steps (RETRAIN_SPEC Stage 1, "The script"):
    the observation in, one action out, no memory, no simulator state. The
    indices are the spec's own, so a layout change that broke it fails here."""
    import numpy as np

    from deepquake import fight_check, monster, nav

    def obs(**channels):
        # Rays read 1.0 (clear to their full range) unless a case sets one.
        vector = np.zeros(monster.MONSTER_OBS_DIM, dtype=np.float32)
        vector[: 2 * len(nav.RAY_PITCHES) * nav.RAY_YAWS] = 1.0
        for index, value in channels.items():
            vector[int(index)] = value
        return vector

    act = fight_check.hunt_reference_action
    # 1. Enemy visible: toward it, charging beyond 120 units, attacking.
    assert list(act(obs(**{"107": 1, "103": 0.0, "104": 1.0, "106": 0.2}))) == [2, 1, 6, 1]
    assert list(act(obs(**{"107": 1, "103": 1.0, "104": -0.14, "106": 0.1}))) == [1, 1, 2, 1]
    # 2. A heard noise farther than 64 units: bee-line toward it.
    assert list(act(obs(**{"124": 1, "122": 0.1, "119": 1.0, "120": 0.0}))) == [2, 1, 3, 0]
    assert list(act(obs(**{"124": 1, "122": 0.3, "119": -0.7, "120": -0.7}))) == [2, 1, 0, 0]
    # A wall within 77 units straight ahead: +30 degrees instead, still walking.
    assert list(act(obs(**{"0": 0.05, "124": 1, "122": 0.1, "119": -0.7, "120": -0.7}))) == [
        2,
        1,
        6,
        0,
    ]
    # 3. No noise, a last seen place farther than 64 units: as step 2, toward it.
    assert list(act(obs(**{"114": 1, "112": 0.2, "109": 0.0, "110": 1.0}))) == [2, 1, 6, 0]
    # 4. Nothing remembered, or a remembered target within 64 units: stand and wait.
    for vector in (
        obs(),
        obs(**{"124": 1, "122": 0.06, "119": 1.0}),
        obs(**{"114": 1, "112": 0.06, "109": 1.0}),
    ):
        assert list(act(vector)) == [1, 1, 3, 0]
    # The noise outranks the last seen place.
    assert list(
        act(obs(**{"124": 1, "122": 0.2, "119": 1.0, "114": 1, "112": 0.2, "109": 0.0, "110": 1.0}))
    ) == [2, 1, 3, 0]


def _hunt_report(classes, **rates):
    """A v3 report whose hunt rows all carry the same found/kill rates."""
    from deepquake import fight_check

    def row(found, killed):
        return {"usable_tasks": 40, "found_rate": found, "kill_rate": killed, "damage_rate": 0.0}

    rates.setdefault("checkpoint", (0.9, 0.8))
    rates.setdefault("script", (0.7, 0.7))
    rates.setdefault("navigator", (0.75, 0.5))
    rates.setdefault("random", (0.2, 0.1))
    rates.setdefault("idle", (0.0, 0.0))
    rates.setdefault("deaf", (0.5, 0.5))
    cell = {
        "sight": {
            "checkpoint": {"usable_tasks": 20, "kill_rate": 0.9, "facing_fraction": 0.95},
            "reference": {"usable_tasks": 20, "kill_rate": 0.9, "facing_fraction": 0.95},
            "random": {"usable_tasks": 20, "kill_rate": 0.9, "facing_fraction": 0.95},
            "idle": {"usable_tasks": 20, "kill_rate": 0.0, "damage_rate": 0.0},
        },
        "hunt": {
            brain: row(*rates[brain])
            for brain in ("checkpoint", "script", "navigator", "random", "idle", "deaf")
        },
    }
    return {
        "version": fight_check.REPORT_VERSION,
        "stage": 1,
        # A deep copy per class: a test that edits one class's rows must not
        # edit the other's.
        "classes": {name: copy.deepcopy(cell) for name in classes},
    }


def test_the_hunt_bars_judge_a_model():
    """H1-H5 over the found rates, per the retrain spec's stage 1."""
    from deepquake import fight_check

    classes = ["monster_army", "monster_dog"]
    assert fight_check.judge_hunt(_hunt_report(classes), classes) == {}

    # H1: fifteen points over the script, in aggregate.
    report = _hunt_report(classes, checkpoint=(0.80, 0.8), script=(0.70, 0.7))
    reasons = fight_check.judge_hunt(report, classes)
    assert list(reasons) == ["hunt"] and reasons["hunt"][0].startswith("H1:")
    # H2: thirty points over random.
    report = _hunt_report(classes, checkpoint=(0.45, 0.8))
    reasons = fight_check.judge_hunt(report, classes)
    assert any(reason.startswith("H2:") for reason in reasons["hunt"])
    # H3: no class hunts materially worse than the script.
    report = _hunt_report(classes)
    report["classes"]["monster_dog"]["hunt"]["checkpoint"]["found_rate"] = 0.55
    reasons = fight_check.judge_hunt(report, classes)
    assert any(reason.startswith("H3:") and "monster_dog" in reason for reason in reasons["hunt"])
    # H4: the model must kill at least as often as the script.
    report = _hunt_report(classes, checkpoint=(0.9, 0.5))
    reasons = fight_check.judge_hunt(report, classes)
    assert any(reason.startswith("H4:") for reason in reasons["hunt"])
    # H5: it uses what it hears.
    report = _hunt_report(classes, checkpoint=(0.9, 0.8), deaf=(0.85, 0.8))
    reasons = fight_check.judge_hunt(report, classes)
    assert any(reason.startswith("H5:") for reason in reasons["hunt"])
    # The gate outranks the bars: an unmeasurable probe fails nothing else.
    report = _hunt_report(classes, navigator=(0.5, 0.5), random=(0.4, 0.1))
    reasons = fight_check.judge_hunt(report, classes)
    assert list(reasons) == ["hunt"] and "navigator" in reasons["hunt"][0]
    assert "does not beat" in reasons["hunt"][0]
    # A report made without the navigator cannot show the task can be done.
    report = _hunt_report(classes)
    del report["classes"]["monster_dog"]["hunt"]["navigator"]
    reasons = fight_check.judge_hunt(report, classes)
    assert list(reasons) == ["monster_dog"]
    assert "the navigator was not played" in reasons["monster_dog"][0]
    # The idle control applies to the hunt probe too: a level that fights a
    # standing player unmeasures that class, whatever the model's numbers.
    report = _hunt_report(classes, checkpoint=(1.0, 1.0))
    report["classes"]["monster_dog"]["hunt"]["idle"]["damage_rate"] = 0.5
    assert fight_check.judge_hunt(report, classes) == {
        "monster_dog": [
            "unmeasured: a monster that never moves or attacks kills the standing player in "
            "0% of tasks and hurts it in 50% (need at most 5% and 10%), so the level is doing "
            "the fighting on this map"
        ]
    }
    # The gate is a property of the whole probe, not of one class: a class
    # where the navigator finds nothing does not unmeasure itself. The gate
    # is judged on the aggregate (0.375 against 0.20 here) and passes, and
    # every bar clears: model 0.75 found, 0.75 killed; deaf 0.50.
    report = _hunt_report(classes, checkpoint=(1.0, 0.5), script=(0.8, 0.4), random=(0.2, 0.1))
    report["classes"]["monster_dog"]["hunt"]["navigator"]["found_rate"] = 0.0
    assert fight_check.judge_hunt(report, classes) == {}
    # What was measured on e1m1 (#78): the bee-line finds nothing, the
    # navigator does. The gate passes on the navigator, and the bars are the
    # bee-line's: with the bee-line at 0, H1 asks 15% and it is H2 (30 over
    # random) that sets the real bar, 40% here.
    report = _hunt_report(
        classes,
        checkpoint=(0.4, 0.1),
        script=(0.0, 0.0),
        navigator=(0.55, 0.35),
        random=(0.1, 0.025),
        deaf=(0.1, 0.0),
    )
    assert fight_check.judge_hunt(report, classes) == {}
    report = _hunt_report(
        classes,
        checkpoint=(0.2, 0.1),
        script=(0.0, 0.0),
        navigator=(0.55, 0.35),
        random=(0.1, 0.025),
        deaf=(0.05, 0.0),
    )
    reasons = fight_check.judge_hunt(report, classes)
    assert [reason[:3] for reason in reasons["hunt"]] == ["H2:"]

    # A stage-1 report with no hunt rows is unmeasured, per class.
    report = _hunt_report(classes)
    for cell in report["classes"].values():
        del cell["hunt"]
    reasons = fight_check.judge_hunt(report, classes)
    assert set(reasons) == set(classes)
    assert all("not measured on the hunt probe" in r[0] for r in reasons.values())


def test_a_stage_1_release_needs_the_hunt_bars(tmp_path):
    """The release gate refuses a stage-1 model whose hunt rows fail or are
    missing, and releases one whose numbers pass."""
    pytest.importorskip("torch", reason="needs the 'train' extra: uv sync --extra train")
    from deepquake import fight_check, monster, monster_env, ppo

    ppo.seed_everything(77)
    classes = ["monster_army", "monster_dog"]
    model = ppo.ActorCritic(
        monster.MONSTER_OBS_DIM, monster_env.MONSTER_ACTION_NVEC, hidden=8, n_types=2
    )
    run = tmp_path / "hunt"
    run.mkdir()
    ppo.save_checkpoint(run / "checkpoint.pt", model, None, {"monsters": classes, "stage": 1})
    models = tmp_path / "models"

    _write_fight_check(run, classes, found_model=0.75, found_script=0.70)
    with pytest.raises(SystemExit, match="H1"):
        fight_check.require_passing_report(run / "checkpoint.pt", classes)

    _write_fight_check(run, classes[:1])
    with pytest.raises(SystemExit, match="not measured on the hunt probe"):
        fight_check.require_passing_report(run / "checkpoint.pt", classes)

    _write_fight_check(run, classes)
    assert fight_check.require_passing_report(run / "checkpoint.pt", classes) or True
    assert release_model.release_model(run, models, "hunt").is_file()


def test_the_bars_options_are_checked_before_anything_is_measured(monkeypatch):
    """--bars takes no checkpoint and no stage the spec has no probe for; --classes goes with it."""
    import sys

    from deepquake import fight_check

    def run(*argv):
        monkeypatch.setattr(sys, "argv", ["fight_check", *argv])
        with pytest.raises(SystemExit) as stopped:
            fight_check.main()
        return stopped.value.code

    assert run() == 2  # neither a checkpoint nor --bars
    assert run("--bars", "0", "some.pt") == 2
    assert run("some.pt", "--classes", "monster_army") == 2
    assert run("--bars", "2") == 2  # no stage of the spec adds a probe there yet
    assert fight_check.probes_up_to(0) == ("sight",)
    # Every roster class has at least one probe map, and the Scrag's are the
    # maintainer's choice on #75 (e3m6 probe, e2m4 fallback).
    from deepquake import monster

    assert set(fight_check.CLASS_MAPS) == set(monster.MONSTER_TYPES)
    assert all(maps for maps in fight_check.CLASS_MAPS.values())
    assert fight_check.CLASS_MAPS["monster_wizard"] == ("e3m6", "e2m4")


def test_the_manifest_checksums_the_class_map(tmp_path):
    """A staged shared model names its classes and every file's hash (#48)."""
    pytest.importorskip("torch", reason="needs the 'train' extra: uv sync --extra train")
    from deepquake import monster, monster_env

    ppo.seed_everything(48)
    model = ppo.ActorCritic(
        monster.MONSTER_OBS_DIM,
        monster_env.MONSTER_ACTION_NVEC,
        hidden=8,
        n_types=monster.N_MONSTER_TYPES,
    )
    run = tmp_path / "roster_pool"
    run.mkdir()
    ppo.save_checkpoint(
        run / "checkpoint.pt",
        model,
        None,
        {
            "total_steps": 3,
            "monsters": [
                "monster_dog",
                "monster_army",
                "monster_ogre",
                "monster_enforcer",
                "monster_hell_knight",
                "monster_shalrath",
                "monster_knight",
                "monster_demon1",
                "monster_shambler",
                "monster_wizard",
            ],
        },
    )
    with pytest.raises(SystemExit, match="has not been checked"):
        release_model.release_model(run, tmp_path / "models", "roster")
    assert not (tmp_path / "models" / "roster" / "roster.onnx").exists()
    _write_fight_check(run, monster.MONSTER_TYPES)
    manifest_path = release_model.release_model(run, tmp_path / "models", "roster")
    manifest = json.loads(manifest_path.read_text())
    assert manifest["format_version"] == 2
    assert manifest["monsters"] == [
        "monster_army",
        "monster_dog",
        "monster_enforcer",
        "monster_ogre",
        "monster_hell_knight",
        "monster_shalrath",
        "monster_knight",
        "monster_demon1",
        "monster_shambler",
        "monster_wizard",
    ]
    assert manifest["obs_dim"] == monster.MONSTER_OBS_DIM
    assert manifest["action_nvec"] == list(monster_env.MONSTER_ACTION_NVEC)

    out_dir = manifest_path.parent
    class_map = (out_dir / "roster.onnx.monsters").read_bytes()
    expected_map = (
        "monster_army 0\nmonster_dog 1\nmonster_enforcer 2\nmonster_ogre 3\n"
        "monster_hell_knight 4\nmonster_shalrath 5\nmonster_knight 6\n"
        "monster_demon1 7\nmonster_shambler 8\nmonster_wizard 9\n"
    )
    assert class_map.decode() == expected_map
    assert manifest["monsters_sha256"] == hashlib.sha256(class_map).hexdigest()
    for key, filename in (
        ("onnx_sha256", "roster.onnx"),
        ("sidecar_sha256", "roster.onnx.nvec"),
        ("monsters_sha256", "roster.onnx.monsters"),
    ):
        assert manifest[key] == hashlib.sha256((out_dir / filename).read_bytes()).hexdigest()


def test_a_policy_that_is_not_a_monster_gets_no_class_map(tmp_path):
    """The player model is not routed by classname, so it has no sidecar."""
    pytest.importorskip("torch", reason="needs the 'train' extra: uv sync --extra train")
    from deepquake import ppo

    ppo.seed_everything(9)
    model = ppo.ActorCritic(119, (3, 3, 7, 2, 3), hidden=8)
    run = tmp_path / "player_run"
    run.mkdir()
    ppo.save_checkpoint(run / "checkpoint.pt", model, None, {"total_steps": 1})
    manifest_path = release_model.release_model(run, tmp_path / "models", "player")
    manifest = json.loads(manifest_path.read_text())
    assert "monsters" not in manifest and "monsters_sha256" not in manifest
    assert not (manifest_path.parent / "player.onnx.monsters").exists()


def test_the_download_tool_installs_a_shared_model_and_checks_every_file(tmp_path):
    tool = _download_tool()
    files = {
        "roster.onnx": b"the graph",
        "roster.onnx.nvec": b"3 3 7 2\n-30 -15 -5 0 5 15 30\n",
        "roster.onnx.monsters": b"monster_army 0\nmonster_dog 1\n",
    }
    tool.install_archive(_asset(files, _manifest_for(files)), "roster", tmp_path / "models")
    installed = tmp_path / "models" / "roster"
    for name, data in files.items():
        assert (installed / name).read_bytes() == data
    assert json.loads((installed / "manifest.json").read_text())["monsters"] == [
        "monster_army",
        "monster_dog",
    ]

    with pytest.raises(SystemExit, match="checksum mismatch"):
        tool.install_archive(
            _asset(files, _manifest_for(files, corrupt=True)), "roster", tmp_path / "other"
        )


def _player_files_and_manifest() -> tuple[dict[str, bytes], dict]:
    files = {"player.onnx": b"player graph", "player.onnx.nvec": b"3 3 7 2 2 3\n"}
    manifest = {
        "format_version": 2,
        "name": "player",
        "source_run": "combat_grunt_fightstart",
        "total_steps": 1,
        "obs_dim": 108,
        "action_nvec": [3, 3, 7, 2, 2, 3],
        "onnx_sha256": hashlib.sha256(files["player.onnx"]).hexdigest(),
        "sidecar_sha256": hashlib.sha256(files["player.onnx.nvec"]).hexdigest(),
    }
    return files, manifest


def test_the_download_tool_installs_a_format_2_model_without_a_class_map(tmp_path):
    """release_model writes no class map for a player model, so a format 2
    manifest without ``monsters`` must install (models-v2's player, #48)."""
    tool = _download_tool()
    files, manifest = _player_files_and_manifest()
    tool.install_archive(_asset(files, manifest), "player", tmp_path)
    assert (tmp_path / "player" / "player.onnx").read_bytes() == files["player.onnx"]
    assert not (tmp_path / "player" / "player.onnx.monsters").exists()


def test_the_download_tool_refuses_a_class_map_it_cannot_verify(tmp_path):
    """A class map routes monsters to type indices, so it is installed only
    with a checksum, and a manifest that names classes needs the file."""
    tool = _download_tool()
    files, manifest = _player_files_and_manifest()
    stray = dict(files, **{"player.onnx.monsters": b"monster_army 0\n"})
    with pytest.raises(SystemExit, match="no checksum"):
        tool.install_archive(_asset(stray, manifest), "player", tmp_path / "a")

    roster = {
        "roster.onnx": b"the graph",
        "roster.onnx.nvec": b"3 3 7 2\n",
        "roster.onnx.monsters": b"monster_army 0\nmonster_dog 1\n",
    }
    named = _manifest_for(roster)
    del roster["roster.onnx.monsters"]
    with pytest.raises(SystemExit, match="missing roster.onnx.monsters"):
        tool.install_archive(_asset(roster, named), "roster", tmp_path / "b")
    assert not (tmp_path / "a").exists() and not (tmp_path / "b").exists()


def test_the_download_tool_still_accepts_a_v1_manifest(tmp_path):
    """models-v1 stays installable: format 1 has no class map (#48)."""
    tool = _download_tool()
    files = {"grunt.onnx": b"old graph", "grunt.onnx.nvec": b"3 3 7 2\n"}
    manifest = {
        "format_version": 1,
        "name": "grunt",
        "source_run": "grunt_pool",
        "total_steps": 1,
        "obs_dim": 119,
        "action_nvec": [3, 3, 7, 2],
        "onnx_sha256": hashlib.sha256(files["grunt.onnx"]).hexdigest(),
        "sidecar_sha256": hashlib.sha256(files["grunt.onnx.nvec"]).hexdigest(),
    }
    tool.install_archive(_asset(files, manifest), "grunt", tmp_path)
    assert (tmp_path / "grunt" / "grunt.onnx").read_bytes() == files["grunt.onnx"]


FIGHT = """
import json
from deepquake import fight_check

fight_check.EPISODES = 6
fight_check.MIN_USABLE = 6
out = {
    brain: fight_check.run_class("monster_army", "e1m1", "", brain)
    for brain in ("reference", "idle")
}
out["idle_reasons"] = fight_check.judge_class(out["idle"], out["reference"])
out["reference_reasons"] = fight_check.judge_class(out["reference"], out["reference"])
print(json.dumps(out))
"""


@pytest.mark.gamedata
def test_the_fight_check_fails_a_grunt_that_does_not_attack():
    """On e1m1 the scripted Grunt kills a standing player in sight; an idle one fails (#65)."""
    from test_sim import require_gamedata, run_in_subprocess

    require_gamedata()
    out = run_in_subprocess(FIGHT, timeout=600)
    assert out["reference"]["usable_tasks"] == 6
    assert out["reference"]["kill_rate"] >= 0.8
    assert out["reference_reasons"] == []
    assert out["idle"]["kill_rate"] == 0.0
    assert any("kills the standing player in 0%" in reason for reason in out["idle_reasons"])
