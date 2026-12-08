"""The monster observation (#33): fair senses, skill and style inputs."""

import dataclasses
import math

import numpy as np
import pytest
from test_sim import require_gamedata, run_in_subprocess

from deepquake import monster, monster_env, sim

BASE = 2 * monster.N_RAYS


def _hook(time=0.0, origin=(0.0, 0.0, 0.0), visible=(), health=80.0, start_health=100.0):
    return sim.HookObservation(
        time=time,
        entity_index=12,
        origin=origin,
        velocity=(0.0, 0.0, 0.0),
        angles=(0.0, 0.0, 0.0),
        health=health,
        on_ground=True,
        waterlevel=0,
        rays=np.zeros((2, 24), dtype=np.float32),
        ray_kinds=np.zeros((2, 24), dtype=np.uint8),
        visible=tuple(visible),
        attack_cooldown=0.0,
        start_health=start_health,
    )


def _monster(relative=(150.0, 0.0, 0.0), health=30.0, index=20):
    return sim.HookVisible(
        index=index,
        flags=sim.FL_MONSTER,
        relative=relative,
        velocity=(0.0, 0.0, 0.0),
        health=health,
        distance=float(np.hypot(relative[0], relative[1])),
    )


def _client(relative=(100.0, 0.0, 0.0), health=100.0):
    return sim.HookVisible(
        index=1,
        flags=sim.FL_CLIENT,
        relative=relative,
        velocity=(0.0, 0.0, 0.0),
        health=health,
        distance=float(np.hypot(relative[0], relative[1])),
    )


def test_layout_and_conditioning_inputs():
    observer = monster.MonsterObserver(skill=3, style=(0.0, 0.5, 1.0))
    obs = observer.observe(_hook())
    assert obs.shape == (monster.MONSTER_OBS_DIM,) == (142,)
    assert monster.MONSTER_OBS_BASE_DIM == 132
    assert obs[BASE + 19] == 1.0  # skill 3 / 3
    assert list(obs[BASE + 20 : BASE + 23]) == [0.0, 0.5, 1.0]
    assert obs[BASE + 4] == pytest.approx(0.8)  # own health
    # A report with nothing heard, no ally in sight and the walk pace: of the
    # channels after the style, only the walk pace is lit (RETRAIN_SPEC 0D).
    assert list(obs[119:125]) == [0.0] * 6
    assert list(obs[125:132]) == [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="skill"):
        monster.MonsterObserver(skill=4)
    with pytest.raises(ValueError, match="style"):
        monster.MonsterObserver(style=(0.5, 1.5, 0.5))


def test_monster_type_is_a_one_hot_at_the_end():
    """The type input of the shared model (#48, #50, #53, #55): one-hot, same for every tick."""
    assert monster.MONSTER_TYPES == (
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
    )
    army = monster.MonsterObserver(monster_type="monster_army").observe(_hook())
    dog = monster.MonsterObserver(monster_type="monster_dog").observe(_hook())
    enforcer = monster.MonsterObserver(monster_type="monster_enforcer").observe(_hook())
    ogre = monster.MonsterObserver(monster_type="monster_ogre").observe(_hook())
    hell_knight = monster.MonsterObserver(monster_type="monster_hell_knight").observe(_hook())
    shalrath = monster.MonsterObserver(monster_type="monster_shalrath").observe(_hook())
    knight = monster.MonsterObserver(monster_type="monster_knight").observe(_hook())
    fiend = monster.MonsterObserver(monster_type="monster_demon1").observe(_hook())
    shambler = monster.MonsterObserver(monster_type="monster_shambler").observe(_hook())
    scrag = monster.MonsterObserver(monster_type="monster_wizard").observe(_hook())
    type_slice = slice(monster.MONSTER_OBS_BASE_DIM, monster.MONSTER_OBS_DIM)
    assert list(army[type_slice]) == [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert list(dog[type_slice]) == [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert list(enforcer[type_slice]) == [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert list(ogre[type_slice]) == [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert list(hell_knight[type_slice]) == [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert list(shalrath[type_slice]) == [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    assert list(knight[type_slice]) == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    assert list(fiend[type_slice]) == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    assert list(shambler[type_slice]) == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    assert list(scrag[type_slice]) == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    # Nothing else depends on the type: the rest of the vector is identical.
    base = monster.MONSTER_OBS_BASE_DIM
    for other in (dog, enforcer, ogre, hell_knight, shalrath, knight, fiend, shambler, scrag):
        np.testing.assert_array_equal(army[:base], other[:base])
    with pytest.raises(ValueError, match="monster type"):
        monster.MonsterObserver(monster_type="monster_zombie")


def test_visible_enemy_and_memory():
    observer = monster.MonsterObserver(skill=1)
    obs = observer.observe(_hook(visible=(_client(),)))
    assert obs[BASE + 11] == 1.0  # currently visible
    assert obs[BASE + 7] == pytest.approx(1.0)  # straight ahead
    assert obs[BASE + 12] == pytest.approx(1.0)  # enemy health

    # The enemy is gone from the senses (behind a wall): current channels
    # read "not visible", but the last seen place is remembered.
    obs = observer.observe(_hook(time=1.0, origin=(10.0, 0.0, 0.0)))
    assert obs[BASE + 11] == 0.0
    assert obs[BASE + 7] == 0.0 and obs[BASE + 12] == 0.0
    assert obs[BASE + 18] == 1.0  # memory valid
    assert obs[BASE + 13] == pytest.approx(1.0)  # still ahead of the monster
    assert obs[BASE + 17] == pytest.approx(0.2)  # 1 s of 5 s old

    # After the memory fades, nothing about the enemy remains.
    obs = observer.observe(_hook(time=10.0, origin=(10.0, 0.0, 0.0)))
    assert obs[BASE + 18] == 0.0 and obs[BASE + 13] == 0.0


def test_heard_noise_channels():
    """The last heard noise has channels of its own (RETRAIN_SPEC part 0D):
    a noise 300 units ahead and 100 to the left, 32 above the monster, heard
    2.5 s ago."""
    hook = dataclasses.replace(
        _hook(),
        heard=True,
        heard_kind=sim.NOISE_GUNFIRE,
        heard_relative=(300.0, 100.0, 32.0),
        heard_age=2.5,
    )
    obs = monster.MonsterObserver().observe(hook)
    distance = math.hypot(300.0, 100.0)
    assert obs[119] == pytest.approx(300.0 / distance)  # ahead
    assert obs[120] == pytest.approx(100.0 / distance)  # left: the monster faces +x
    assert obs[121] == pytest.approx(32.0 / 256.0)
    assert obs[122] == pytest.approx(distance / 1024.0)
    assert obs[123] == pytest.approx(2.5 / sim.HOOK_HEARD_SECONDS)
    assert obs[124] == 1.0
    # A noise is not a sighting: the last-seen place stays unset.
    assert obs[109:115].tolist() == [0.0] * 6

    # The bearing is in the monster's frame: turned 90 degrees, the noise
    # is mostly to its right.
    turned = monster.MonsterObserver().observe(dataclasses.replace(hook, angles=(0.0, 90.0, 0.0)))
    assert turned[119] == pytest.approx(100.0 / distance)
    assert turned[120] == pytest.approx(-300.0 / distance)
    assert turned[121:125].tolist() == obs[121:125].tolist()

    # Not heard any more: nothing is said about it, whatever is left in the fields.
    forgotten = monster.MonsterObserver().observe(dataclasses.replace(hook, heard=False))
    assert forgotten[119:125].tolist() == [0.0] * 6


def test_heard_kind_is_not_in_the_observation():
    """What kind of noise it was never reaches the policy."""
    heard = dataclasses.replace(
        _hook(), heard=True, heard_relative=(200.0, 0.0, 0.0), heard_age=0.5
    )
    vectors = [
        monster.MonsterObserver().observe(dataclasses.replace(heard, heard_kind=kind))
        for kind in (sim.NOISE_GUNFIRE, sim.NOISE_EXPLOSION, sim.NOISE_CRY, sim.NOISE_PLAYER)
    ]
    for other in vectors[1:]:
        np.testing.assert_array_equal(vectors[0], other)


def test_health_is_a_fraction_of_start_health():
    """Health is read against the monster's own health when nominated, so a
    Grunt at 30 of 60 and a Shambler at 300 of 600 both read one half."""
    grunt = monster.MonsterObserver().observe(
        dataclasses.replace(_hook(health=30.0), start_health=60.0)
    )
    shambler = monster.MonsterObserver(monster_type="monster_shambler").observe(
        dataclasses.replace(_hook(health=300.0), start_health=600.0)
    )
    assert grunt[100] == pytest.approx(0.5)
    assert shambler[100] == pytest.approx(0.5)
    # Clipped to [0, 1].
    over = monster.MonsterObserver().observe(dataclasses.replace(_hook(health=150.0)))
    below = monster.MonsterObserver().observe(dataclasses.replace(_hook(health=-5.0)))
    assert over[100] == 1.0 and below[100] == 0.0
    # A report with no start health divides by 100.
    plain = monster.MonsterObserver().observe(_hook(start_health=0.0))
    assert plain[100] == pytest.approx(0.8)


def test_nearest_ally_channels():
    """The nearest visible live monster other than itself, and how many there are."""
    near, far = _monster((150.0, 0.0, 8.0), index=20), _monster((0.0, -400.0, 0.0), index=21)
    dead = _monster((50.0, 0.0, 0.0), health=0.0, index=22)
    obs = monster.MonsterObserver().observe(_hook(visible=(_client(), near, far, dead)))
    assert obs[128] == pytest.approx(1.0) and obs[129] == pytest.approx(0.0)
    assert obs[130] == pytest.approx(150.0 / 1024.0)
    # The player and the dead monster are not allies.
    assert obs[131] == pytest.approx(2.0 / 4.0)

    # In the monster's frame: facing +y, the far monster is straight behind.
    turned = monster.MonsterObserver().observe(
        dataclasses.replace(_hook(visible=(far,)), angles=(0.0, 90.0, 0.0))
    )
    assert turned[128] == pytest.approx(-1.0) and turned[129] == pytest.approx(0.0)
    assert turned[130] == pytest.approx(400.0 / 1024.0)
    assert turned[131] == pytest.approx(0.25)

    # Itself, should the hook ever list it, is not its own nearest ally.
    itself = _monster((10.0, 0.0, 0.0), index=12)
    own = monster.MonsterObserver().observe(_hook(visible=(itself, far)))
    assert own[130] == pytest.approx(400.0 / 1024.0)
    assert own[131] == pytest.approx(0.25)

    # None in sight: nothing is said.
    none = monster.MonsterObserver().observe(_hook(visible=(_client(),)))
    assert none[128:132].tolist() == [0.0] * 4


def test_pace_one_hot():
    """The pace the hook moves the monster at, one-hot: walk, investigate, run."""
    for pace, expected in (
        (sim.PACE_WALK, [1.0, 0.0, 0.0]),
        (sim.PACE_INVESTIGATE, [0.0, 1.0, 0.0]),
        (sim.PACE_RUN, [0.0, 0.0, 1.0]),
    ):
        obs = monster.MonsterObserver().observe(dataclasses.replace(_hook(), pace=pace))
        assert obs[125:128].tolist() == expected
    # A pace outside the three lights nothing, rather than guessing.
    unknown = monster.MonsterObserver().observe(dataclasses.replace(_hook(), pace=7))
    assert unknown[125:128].tolist() == [0.0, 0.0, 0.0]


def test_sees_the_player_is_the_engine_s_own_sight():
    """A hidden start is hidden by the engine's sight report, the way the
    fight check reads it: the live player in the hook's visible list, and
    nothing else (#78)."""
    assert monster_env.sees_the_player(_hook(visible=(_client(),)))
    assert monster_env.sees_the_player(_hook(visible=(_monster(), _client())))
    # A monster is not the player, a dead player is not seen, and no report
    # at all (the stock brain, or no thought yet) says nothing.
    assert not monster_env.sees_the_player(_hook(visible=(_monster(),)))
    assert not monster_env.sees_the_player(_hook(visible=(_client(health=0.0),)))
    assert not monster_env.sees_the_player(_hook())
    assert not monster_env.sees_the_player(None)


def test_deterministic_for_identical_inputs():
    sequence = [_hook(visible=(_client(),)), _hook(time=1.0), _hook(time=2.0)]
    first = [monster.MonsterObserver(skill=2).observe(h) for h in sequence[:1]]
    observer_a, observer_b = monster.MonsterObserver(skill=2), monster.MonsterObserver(skill=2)
    run_a = [observer_a.observe(h) for h in sequence]
    run_b = [observer_b.observe(h) for h in sequence]
    assert first[0].shape == (monster.MONSTER_OBS_DIM,)
    for a, b in zip(run_a, run_b, strict=True):
        assert np.array_equal(a, b)


SCENARIO = """
import json, math
import numpy as np
from deepquake import monster, sim

state = {"visible": [], "observer": monster.MonsterObserver(skill=2, style=(0.25, 0.5, 0.75))}

def policy(hook_obs):
    obs = state["observer"].observe(hook_obs)
    state["visible"].append(float(obs[__BASE__ + 11]))
    state["last"] = obs
    state["origin"] = hook_obs.origin
    state["yaw"] = hook_obs.angles[1]
    return None

def run(map_name, hidden_spot):
    sim.load_map(map_name, skill=0, seed=7)
    player = sim.player()
    grunt = min((e for e in sim.entities() if e.classname == "monster_army"),
                key=lambda e: sum((a - b) ** 2 for a, b in zip(e.origin, player.origin)))
    sim.set_policy_hook(grunt.index, policy)
    sim.step(repeat=36)
    rad = math.radians(state["yaw"])
    front = (state["origin"][0] + math.cos(rad) * 140.0,
             state["origin"][1] + math.sin(rad) * 140.0,
             state["origin"][2] + 24.0)
    seen_teleport = sim.teleport(front, state["yaw"] + 180.0)
    state["visible"] = []
    sim.step(repeat=72)
    saw = max(state["visible"]) if state["visible"] else 0.0
    hidden_teleport = sim.teleport(hidden_spot, 0.0)
    state["visible"] = []
    sim.step(repeat=72)
    hidden = max(state["visible"]) if state["visible"] else 0.0
    sim.clear_policy_hook()
    obs = state["last"]
    return {"saw": saw, "hidden": hidden, "seen_teleport": seen_teleport,
            "hidden_teleport": hidden_teleport, "shape": list(obs.shape),
            "min": float(obs.min()), "max": float(obs.max()),
            "skill": float(obs[__BASE__ + 19]), "hash": sim.state_hash()}
""".replace("__BASE__", str(BASE))

ID_MAP = (
    SCENARIO
    + """
sim.init()
out = run("e1m1", (480.0, -352.0, 89.0))
again = run("e1m1", (480.0, -352.0, 89.0))
print(json.dumps({"out": out, "again": again}))
"""
)

GENERATED_MAP = (
    SCENARIO
    + """
import os, tempfile
from pathlib import Path
from deepquake import bspgen, gamedata

with tempfile.TemporaryDirectory() as tmp:
    base = Path(tmp)
    (base / "id1" / "maps").mkdir(parents=True)
    for pak in gamedata.engine_paks():
        os.symlink(pak, base / "id1" / pak.name)
    (base / "id1" / "maps" / "dqgen1.bsp").write_bytes(bspgen.generate(monster=True))
    sim.init(base)
    out = run("dqgen1", (-280.0, 100.0, 24.0))
print(json.dumps({"out": out}))
"""
)


@pytest.mark.gamedata
def test_monster_observation_on_id_map():
    require_gamedata()
    result = run_in_subprocess(ID_MAP, timeout=300)
    out = result["out"]
    assert out["shape"] == [monster.MONSTER_OBS_DIM]
    assert out["min"] >= -1.0 and out["max"] <= 2.0
    assert out["saw"] == 1.0  # the player stood in front of the Grunt
    assert out["hidden"] == 0.0  # and read as not visible behind the map
    assert out["skill"] == pytest.approx(2 / 3)
    assert result["again"]["hash"] == out["hash"]  # deterministic scenario


@pytest.mark.gamedata
def test_monster_observation_on_generated_map():
    require_gamedata()
    out = run_in_subprocess(GENERATED_MAP, timeout=300)["out"]
    assert out["shape"] == [monster.MONSTER_OBS_DIM]
    assert out["saw"] == 1.0
    assert out["hidden"] == 0.0


def test_monster_env_validation_and_tasks():
    from deepquake import monster_env

    with pytest.raises(ValueError, match="reward"):
        monster_env.MonsterEnv("e1m1", reward="nope")
    with pytest.raises(ValueError, match="brain"):
        monster_env.MonsterEnv("e1m1", brain="nope")
    with pytest.raises(ValueError, match="skills"):
        monster_env.MonsterEnv("e1m1", skills=(5,))
    with pytest.raises(ValueError, match="opponent kind"):
        monster_env.MonsterEnv("e1m1", opponent=monster_env.PlayerOpponent("nope"))
    with pytest.raises(ValueError, match="checkpoint"):
        monster_env.PlayerOpponent("trained").build(0)
    with pytest.raises(ValueError, match="monsters"):
        monster_env.MonsterEnv("e1m1", monsters=())

    env = monster_env.MonsterEnv.__new__(monster_env.MonsterEnv)
    env.skills = (0, 1, 2, 3)
    first = monster_env.make_tasks(env, 5, seed=7)
    second = monster_env.make_tasks(env, 5, seed=7)
    assert first == second and len(first) == 5
    assert all(task[3] in (0, 1, 2, 3) for task in first)


def test_the_evaluator_pins_the_class_it_measures(monkeypatch):
    """Per-type evaluation: --monster reaches the environment (#48)."""
    from deepquake import eval_monster, monster_env

    seen = {}

    class FakeEnv:
        def __init__(self, map_name, **kwargs):
            seen.update(kwargs)
            seen["map_name"] = map_name

    monkeypatch.setattr(eval_monster, "sim", type("S", (), {"init": staticmethod(lambda: None)}))
    monkeypatch.setattr(eval_monster.nav, "NavEnv", lambda *a, **k: type("N", (), {"points": 0})())
    monkeypatch.setattr(eval_monster.monster_env, "MonsterEnv", FakeEnv)
    monkeypatch.setattr(eval_monster.monster_env, "make_tasks", lambda *a, **k: [])
    monkeypatch.setattr(
        eval_monster.monster_env,
        "evaluate",
        lambda env, policy, tasks: {
            "win_rate": 0.0,
            "loss_rate": 0.0,
            "timeout_rate": 1.0,
            "mean_time_to_first_damage": float("nan"),
            "mean_time_to_kill": float("nan"),
        },
    )
    eval_monster.run_map(
        "e1m1",
        monster_env.PlayerOpponent("shooter"),
        "stock",
        None,
        1,
        0,
        monster="monster_dog",
    )
    assert seen["monster"] == "monster_dog"


DOG_EPISODE = """
import json
import numpy as np
from deepquake import monster, monster_env, sim

sim.init()
env = monster_env.MonsterEnv(
    "e1m1", seed=3, monster="monster_dog",
    placement="sight",
    opponent=monster_env.PlayerOpponent("shooter"), skills=(2,),
    min_distance=100.0,
    max_distance=1200.0,
)
obs = None
for _task_seeds in monster_env.make_tasks(env, 200, 77):
    try:
        obs = env.set_task(*_task_seeds)
        break
    except RuntimeError:
        continue  # the pickier placement rejects whole draws
assert obs is not None, "no usable start in 200 draws"
entity = env._monster_entity()
print(json.dumps({
    "shape": list(obs.shape),
    "type": [float(v) for v in obs[monster.MONSTER_OBS_BASE_DIM:]],
    "classname": entity.classname,
    "index": env.monster_index,
    "hooked": env._hook_obs.entity_index,
}))
"""


@pytest.mark.gamedata
def test_the_dog_gets_its_own_type_input():
    """A Dog episode is hooked and its observation carries the Dog one-hot (#48)."""
    require_gamedata()
    out = run_in_subprocess(DOG_EPISODE, timeout=300)
    assert out["classname"] == "monster_dog"
    assert out["hooked"] == out["index"]  # the hook report came from that Dog
    assert out["shape"] == [monster.MONSTER_OBS_DIM]
    assert out["type"] == [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


ENFORCER_EPISODE = """
import json
from deepquake import monster, monster_env, sim

sim.init()
env = monster_env.MonsterEnv(
    "e2m1", seed=5, monster="monster_enforcer",
    placement="sight",
    opponent=monster_env.PlayerOpponent("shooter"), skills=(2,),
    min_distance=100.0,
    max_distance=1200.0,
)
obs = None
for _task_seeds in monster_env.make_tasks(env, 200, 78):
    try:
        obs = env.set_task(*_task_seeds)
        break
    except RuntimeError:
        continue  # the pickier placement rejects whole draws
assert obs is not None, "no usable start in 200 draws"
entity = env._monster_entity()
print(json.dumps({
    "shape": list(obs.shape),
    "type": [float(v) for v in obs[monster.MONSTER_OBS_BASE_DIM:]],
    "classname": entity.classname,
    "index": env.monster_index,
    "hooked": env._hook_obs.entity_index,
}))
"""


@pytest.mark.gamedata
def test_the_enforcer_gets_its_own_type_input():
    """An Enforcer episode is hooked and carries the Enforcer one-hot (#50)."""
    require_gamedata()
    # e2m1's walk graph takes a while to build, and the episode needs it.
    out = run_in_subprocess(ENFORCER_EPISODE, timeout=900)
    assert out["classname"] == "monster_enforcer"
    assert out["hooked"] == out["index"]  # the hook report came from that Enforcer
    assert out["shape"] == [monster.MONSTER_OBS_DIM]
    assert out["type"] == [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


OGRE_EPISODE = """
import json
from deepquake import monster, monster_env, sim

sim.init()
env = monster_env.MonsterEnv(
    "e1m2", seed=5, monster="monster_ogre",
    placement="sight",
    opponent=monster_env.PlayerOpponent("shooter"), skills=(2,),
    min_distance=100.0,
    max_distance=1200.0,
)
obs = None
for _task_seeds in monster_env.make_tasks(env, 200, 78):
    try:
        obs = env.set_task(*_task_seeds)
        break
    except RuntimeError:
        continue  # the pickier placement rejects whole draws
assert obs is not None, "no usable start in 200 draws"
entity = env._monster_entity()
print(json.dumps({
    "shape": list(obs.shape),
    "type": [float(v) for v in obs[monster.MONSTER_OBS_BASE_DIM:]],
    "classname": entity.classname,
    "index": env.monster_index,
    "hooked": env._hook_obs.entity_index,
}))
"""


@pytest.mark.gamedata
def test_the_ogre_gets_its_own_type_input():
    """An Ogre episode is hooked and carries the Ogre one-hot (#53)."""
    require_gamedata()
    out = run_in_subprocess(OGRE_EPISODE, timeout=900)
    assert out["classname"] == "monster_ogre"
    assert out["hooked"] == out["index"]  # the hook report came from that Ogre
    assert out["shape"] == [monster.MONSTER_OBS_DIM]
    assert out["type"] == [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


HELL_KNIGHT_EPISODE = """
import json
from deepquake import monster, monster_env, sim

sim.init()
env = monster_env.MonsterEnv(
    "e3m6", seed=5, monster="monster_hell_knight",
    placement="sight",
    opponent=monster_env.PlayerOpponent("shooter"), skills=(2,),
    min_distance=100.0,
    max_distance=1200.0,
)
obs = None
for _task_seeds in monster_env.make_tasks(env, 200, 78):
    try:
        obs = env.set_task(*_task_seeds)
        break
    except RuntimeError:
        continue  # the pickier placement rejects whole draws
assert obs is not None, "no usable start in 200 draws"
entity = env._monster_entity()
print(json.dumps({
    "shape": list(obs.shape),
    "type": [float(v) for v in obs[monster.MONSTER_OBS_BASE_DIM:]],
    "classname": entity.classname,
    "index": env.monster_index,
    "hooked": env._hook_obs.entity_index,
}))
"""


@pytest.mark.gamedata
def test_the_hell_knight_gets_its_own_type_input():
    """A Hell Knight episode is hooked and carries the Hell Knight one-hot (#55)."""
    require_gamedata()
    out = run_in_subprocess(HELL_KNIGHT_EPISODE, timeout=900)
    assert out["classname"] == "monster_hell_knight"
    assert out["hooked"] == out["index"]  # the hook report came from that Hell Knight
    assert out["shape"] == [monster.MONSTER_OBS_DIM]
    assert out["type"] == [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]


SHALRATH_EPISODE = """
import json
from deepquake import monster, monster_env, sim

sim.init()
env = monster_env.MonsterEnv(
    "e4m7", seed=5, monster="monster_shalrath",
    placement="sight",
    opponent=monster_env.PlayerOpponent("shooter"), skills=(2,),
    min_distance=100.0,
    max_distance=1200.0,
)
obs = None
for _task_seeds in monster_env.make_tasks(env, 200, 1):
    try:
        obs = env.set_task(*_task_seeds)
        break
    except RuntimeError:
        continue  # the pickier placement rejects whole draws
assert obs is not None, "no usable start in 200 draws"
entity = env._monster_entity()
print(json.dumps({
    "shape": list(obs.shape),
    "type": [float(v) for v in obs[monster.MONSTER_OBS_BASE_DIM:]],
    "classname": entity.classname,
    "index": env.monster_index,
    "hooked": env._hook_obs.entity_index,
}))
"""


@pytest.mark.gamedata
def test_the_shalrath_gets_its_own_type_input():
    """A Shalrath episode is hooked and carries the Shalrath one-hot (#56).

    The task seed is 1, not 78: e4m7's open stretches leave most fixed
    draws without a line-of-sight-broken start 200-600 units out, and 78
    raises deterministically (found by #59's local run; 1/3/6 place).
    """
    require_gamedata()
    out = run_in_subprocess(SHALRATH_EPISODE, timeout=900)
    assert out["classname"] == "monster_shalrath"
    assert out["hooked"] == out["index"]  # the hook report came from that Shalrath
    assert out["shape"] == [monster.MONSTER_OBS_DIM]
    assert out["type"] == [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]


KNIGHT_EPISODE = """
import json
from deepquake import monster, monster_env, sim

sim.init()
env = monster_env.MonsterEnv(
    "e1m4", seed=5, monster="monster_knight",
    placement="sight",
    opponent=monster_env.PlayerOpponent("shooter"), skills=(2,),
    min_distance=100.0,
    max_distance=1200.0,
)
obs = None
for _task_seeds in monster_env.make_tasks(env, 200, 78):
    try:
        obs = env.set_task(*_task_seeds)
        break
    except RuntimeError:
        continue  # the pickier placement rejects whole draws
assert obs is not None, "no usable start in 200 draws"
entity = env._monster_entity()
print(json.dumps({
    "shape": list(obs.shape),
    "type": [float(v) for v in obs[monster.MONSTER_OBS_BASE_DIM:]],
    "classname": entity.classname,
    "index": env.monster_index,
    "hooked": env._hook_obs.entity_index,
}))
"""


@pytest.mark.gamedata
def test_the_knight_gets_its_own_type_input():
    """A Knight episode is hooked and carries the Knight one-hot (#57)."""
    require_gamedata()
    out = run_in_subprocess(KNIGHT_EPISODE, timeout=900)
    assert out["classname"] == "monster_knight"
    assert out["hooked"] == out["index"]  # the hook report came from that Knight
    assert out["shape"] == [monster.MONSTER_OBS_DIM]
    assert out["type"] == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]


FIEND_EPISODE = """
import json
from deepquake import monster, monster_env, sim

sim.init()
env = monster_env.MonsterEnv(
    "e2m5", seed=5, monster="monster_demon1",
    placement="sight",
    opponent=monster_env.PlayerOpponent("shooter"), skills=(2,),
    min_distance=100.0,
    max_distance=1200.0,
)
obs = None
for _task_seeds in monster_env.make_tasks(env, 200, 78):
    try:
        obs = env.set_task(*_task_seeds)
        break
    except RuntimeError:
        continue  # the pickier placement rejects whole draws
assert obs is not None, "no usable start in 200 draws"
entity = env._monster_entity()
print(json.dumps({
    "shape": list(obs.shape),
    "type": [float(v) for v in obs[monster.MONSTER_OBS_BASE_DIM:]],
    "classname": entity.classname,
    "index": env.monster_index,
    "hooked": env._hook_obs.entity_index,
}))
"""


@pytest.mark.gamedata
def test_the_fiend_gets_its_own_type_input():
    """A Fiend episode is hooked and carries the Fiend one-hot (#58)."""
    require_gamedata()
    out = run_in_subprocess(FIEND_EPISODE, timeout=900)
    assert out["classname"] == "monster_demon1"
    assert out["hooked"] == out["index"]  # the hook report came from that Fiend
    assert out["shape"] == [monster.MONSTER_OBS_DIM]
    assert out["type"] == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]


SHAMBLER_EPISODE = """
import json
from deepquake import monster, monster_env, sim

sim.init()
env = monster_env.MonsterEnv(
    "e1m8", seed=5, monster="monster_shambler",
    placement="sight",
    opponent=monster_env.PlayerOpponent("shooter"), skills=(2,),
    min_distance=100.0,
    max_distance=1200.0,
)
obs = None
for _task_seeds in monster_env.make_tasks(env, 200, 4):
    try:
        obs = env.set_task(*_task_seeds)
        break
    except RuntimeError:
        continue  # the pickier placement rejects whole draws
assert obs is not None, "no usable start in 200 draws"
entity = env._monster_entity()
print(json.dumps({
    "shape": list(obs.shape),
    "type": [float(v) for v in obs[monster.MONSTER_OBS_BASE_DIM:]],
    "classname": entity.classname,
    "index": env.monster_index,
    "hooked": env._hook_obs.entity_index,
}))
"""


@pytest.mark.gamedata
def test_the_shambler_gets_its_own_type_input():
    """A Shambler episode is hooked and carries the Shambler one-hot (#59).

    The task seed is 4, not 78: e1m8 is an open arena, most fixed draws
    have no line-of-sight-broken start 200-600 units out, and 78 raises
    deterministically (4/5/16 place; found by this issue's local run).
    """
    require_gamedata()
    out = run_in_subprocess(SHAMBLER_EPISODE, timeout=900)
    assert out["classname"] == "monster_shambler"
    assert out["hooked"] == out["index"]  # the hook report came from that Shambler
    assert out["shape"] == [monster.MONSTER_OBS_DIM]
    assert out["type"] == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]


NO_ENFORCER_EPISODES = """
import json
from deepquake import monster_env, sim

sim.init()
# e1m1 stocks the Grunt and the Dog, but no Enforcer.
env = monster_env.MonsterEnv(
    "e1m1", seed=6,
    monsters=("monster_army", "monster_dog", "monster_enforcer"),
    opponent=monster_env.PlayerOpponent("shooter"), skills=(2,),
)
seen = []
for _ in range(6):
    env.reset()
    seen.append(env.monster)
print(json.dumps({"seen": seen, "available": list(env.available)}))
"""


@pytest.mark.gamedata
def test_an_episode_never_wears_a_class_the_level_does_not_stock():
    """e1m1 stocks no Enforcer, so the body comes from the rest (#50).

    Sampling the Enforcer there would spend an episode failing to find one
    and reloading the level, for every third episode.
    """
    require_gamedata()
    out = run_in_subprocess(NO_ENFORCER_EPISODES, timeout=900)
    assert out["available"] == ["monster_army", "monster_dog"]
    assert "monster_enforcer" not in out["seen"]


MIXED_EPISODES = """
import json
from deepquake import monster_env, sim

sim.init()
# e3m1 stocks all three classes: the Grunt, the Dog and the Enforcer.
env = monster_env.MonsterEnv(
    "e3m1", seed=4,
    monsters=("monster_army", "monster_dog", "monster_enforcer"),
    opponent=monster_env.PlayerOpponent("shooter"), skills=(2,),
)
seen = []
for _ in range(12):
    env.reset()
    seen.append(env.monster)
print(json.dumps(seen))
"""


@pytest.mark.gamedata
def test_a_shared_run_samples_every_type():
    """Training samples the body per episode, so one network sees all (#48, #50)."""
    require_gamedata()
    seen = run_in_subprocess(MIXED_EPISODES, timeout=900)
    assert set(seen) == {"monster_army", "monster_dog", "monster_enforcer"}


MONSTER_EPISODE = """
import json
import numpy as np
from deepquake import monster_env, sim

sim.init()
env = monster_env.MonsterEnv(
    "e1m1", seed=3, opponent=monster_env.PlayerOpponent("shooter"), skills=(1, 2, 3)
)
tasks = monster_env.make_tasks(env, 2, 99)
assert tasks[0][3] == tasks[0][3]
obs = env.set_task(*tasks[0])
shape = list(obs.shape)
skill = env.skill
rng = np.random.default_rng(0)
ended = 0
for _ in range(600):
    result = env.step(np.array([rng.integers(n) for n in monster_env.MONSTER_ACTION_NVEC]))
    if result.done:
        ended = env.steps
        break
stock_env = monster_env.MonsterEnv(
    "e1m1", seed=3, opponent=monster_env.PlayerOpponent("shooter"), brain="stock"
)
stock_obs = stock_env.set_task(*tasks[0])
stock_shape = list(stock_obs.shape)
for _ in range(600):
    stock_result = stock_env.step(None)
    if stock_result.done:
        stock_steps = stock_env.steps
        break
print(json.dumps({
    "shape": shape, "skill": skill, "ended": ended,
    "success": bool(result.success), "stock_shape": stock_shape,
    "stock_steps": stock_steps,
}))
"""


@pytest.mark.gamedata
def test_monster_env_episode():
    require_gamedata()
    out = run_in_subprocess(MONSTER_EPISODE, timeout=300)
    assert out["shape"] == [monster.MONSTER_OBS_DIM]
    assert out["skill"] in (1, 2, 3)
    assert out["ended"] > 0  # a random Grunt dies to the shooter well inside the timeout
    assert out["stock_shape"] == [monster.MONSTER_OBS_DIM]
    assert out["stock_steps"] > 0


MONSTER_DETERMINISM = """
import json
import numpy as np
from deepquake import monster_env, sim

sim.init()
results = []
for _run in range(2):
    env = monster_env.MonsterEnv(
        "e1m1", seed=3, opponent=monster_env.PlayerOpponent("shooter"), skills=(2,)
    )
    obs = None
    for _task_seeds in monster_env.make_tasks(env, 200, 55):
        try:
            obs = env.set_task(*_task_seeds)
            break
        except RuntimeError:
            continue  # the pickier placement rejects whole draws
    assert obs is not None, "no usable start in 200 draws"
    rng = np.random.default_rng(5)
    first = None
    for _ in range(60):
        action = np.array([rng.integers(n) for n in monster_env.MONSTER_ACTION_NVEC])
        result = env.step(action)
        if result.done:
            break
    results.append({
        "steps": env.steps,
        "player_health": sim.player().health,
        "hash": sim.state_hash(),
    })
print(json.dumps(results))
"""


@pytest.mark.gamedata
def test_monster_env_deterministic():
    """Same seed and same actions: identical episode, hash-verified (#36)."""
    require_gamedata()
    out = run_in_subprocess(MONSTER_DETERMINISM, timeout=300)
    assert out[0] == out[1]


HUNT_DETERMINISM = """
import json
from deepquake import fight_check, monster_env, sim

sim.init()
task = fight_check.hunt_task()
env = monster_env.MonsterEnv(
    "e1m1", seed=2026, monster="monster_army",
    placement="sight",
    opponent=monster_env.PlayerOpponent("still"), others_passive=True,
    timeout_steps=int(task.timeout_steps), min_distance=task.min_distance,
    max_distance=task.max_distance, skills=(2,),
)
script = fight_check.hunt_reference_action
hashes = []
usable = 0
for task_seeds in monster_env.make_tasks(env, 300, 2026):
    if usable == 5:
        break
    try:
        obs = env.set_task(*task_seeds, task=task)
    except RuntimeError:
        continue  # no hidden start in this draw: the probe takes the next
    usable += 1
    while True:
        result = env.step(script(obs))
        obs = result.obs
        if result.done:
            break
    hashes.append(sim.state_hash())
print(json.dumps({"hashes": hashes, "usable": usable}))
"""


@pytest.mark.gamedata
def test_hunt_task_deterministic():
    """The hunt probe's episode shape (player hidden 400-900 away, a camper,
    720 decisions) is deterministic too: same seed and the same script brain
    give the same simulator states, across processes (#36's rule for the
    stage-1 machinery)."""
    require_gamedata()
    first = run_in_subprocess(HUNT_DETERMINISM, timeout=900)
    second = run_in_subprocess(HUNT_DETERMINISM, timeout=900)
    assert first["usable"] == 5, first
    assert first["hashes"] == second["hashes"]


ATTACK_FACING_EPISODE = """
import json, math
import numpy as np
from deepquake import monster_env, sim

sim.init()
env = monster_env.MonsterEnv(
    "e1m1", seed=2026, monster="monster_army", placement="sight",
    opponent=monster_env.PlayerOpponent("still"), others_passive=True,
    min_distance=150.0, max_distance=350.0, timeout_steps=360, skills=(2,),
)


def angle_off(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def player_bearing(monster_ent):
    player = sim.player()
    return math.degrees(math.atan2(
        player.origin[1] - monster_ent.origin[1],
        player.origin[0] - monster_ent.origin[0])) % 360.0


chosen = None
for task in monster_env.make_tasks(env, 200, 2026):
    try:
        env.set_task(*task)
    except RuntimeError:
        continue  # this draw has no sight start; the probe takes the next
    sim.set_handicap_override(0, 0.0)
    hook = env._hook_obs
    entity = env._monster_entity()
    in_sight = any(v.flags & sim.FL_CLIENT for v in hook.visible)
    if in_sight and angle_off(player_bearing(entity), hook.angles[1]) >= 60.0:
        chosen = task
        break
assert chosen is not None, "no task in the pool starts visible and 60 degrees off"

# No move, no strafe, turn 0 (index 3 of MONSTER_TURN_DEGREES), attack —
# until the first attack has fired (the player's health dropped), then hold
# fire, so the facing the attack chain gave the monster is all that is left
# to keep (RETRAIN_SPEC part 0A, #68).
action = np.array([1, 1, 3, 1])
started = False
in_sight_count = 0
facing_count = 0
result = None
prev_health = 100.0
for _ in range(env.timeout_steps):
    if started:
        action = np.array([1, 1, 3, 0])
    result = env.step(action)
    hook = env._hook_obs
    entity = env._monster_entity()
    health = sim.player().health
    if hook is not None and entity is not None:
        if not started:
            started = health < prev_health
        else:
            if any(v.flags & sim.FL_CLIENT for v in hook.visible):
                in_sight_count += 1
                if angle_off(player_bearing(entity), entity.yaw) <= 45.0:
                    facing_count += 1
    prev_health = health
    if result.done:
        break
print(json.dumps({
    "in_sight": in_sight_count,
    "facing_ok": facing_count,
    "steps": env.steps,
    "started": bool(started),
}))
"""


@pytest.mark.gamedata
def test_the_facing_is_not_turned_back_after_an_attack():
    """A turn QuakeC's attack made is kept (RETRAIN_SPEC part 0A, #68).

    With the old absolute-yaw accumulators, the held decision keeps asking
    for the pre-attack heading, so after the first attack the hook drags the
    shown facing away from the player it was told to keep shooting. With the
    relative rule the turn of a decision is spread over its ticks, each
    measured from the facing the hook reports, so a QuakeC turn survives.

    Two deviations from the spec's text, measured on the issue (#68): no hook
    report is built during a QuakeC attack chain, and the Grunt's chain
    outlasts any attack_finished it sets, so ``attack_cooldown`` never reads
    positive (0.0 in every decision; Ogre, Enforcer and Knight alike) and the
    spec's window cannot open; and the Grunt attacks continuously when attack
    is held, every chain re-facing it, which masks the drag (0.96 within 45
    degrees on the old code). The test therefore opens its window at the
    first damage (the attack fired) and holds fire from the decision after
    it. Old code: 0.02 of counted decisions within 45 degrees. With this
    fix: 1.00. A Fiend variant was tried and dropped: its counted window is
    dominated by the engine's blocked-chase steering, 0.31 old and new
    alike, which no fix changes.
    """
    require_gamedata()
    out = run_in_subprocess(ATTACK_FACING_EPISODE, timeout=600)
    assert out["started"], "the Grunt never attacked the standing player"
    assert out["in_sight"] > 0
    assert out["facing_ok"] >= 0.9 * out["in_sight"]


PASSIVE_LEVEL = """
import json
import numpy as np
from deepquake import fight_check, monster_env, sim

calls = []
real = sim.others_take_no_damage
sim.others_take_no_damage = lambda: (calls.append(1), real())[1]

sim.init()
task = fight_check.hunt_task()
env = monster_env.MonsterEnv(
    "e1m1", seed=fight_check.SEED, monster="monster_army",
    opponent=monster_env.PlayerOpponent("camper"), skills=(fight_check.SKILL,),
    placement="hidden", others_passive=True, tasks=(task,),
)
still = np.array([1, 1, monster_env.MONSTER_TURN_DEGREES.index(0.0), 0])
rows = []
for task_seeds in monster_env.make_tasks(env, fight_check.TASK_POOL * 12, fight_check.SEED):
    if len(rows) == 12:
        break
    # A start refused as a leak made the others untouchable too, and is then
    # thrown away: its calls are not an episode's.
    calls.clear()
    try:
        env.set_task(*task_seeds, task=task)
    except RuntimeError:
        continue
    made_untouchable = len(calls)
    others = [
        e for e in sim.entities()
        if e.classname.startswith("monster_") and e.index != env.monster_index
    ]
    while True:
        result = env.step(still)
        if result.done:
            break
    rows.append({
        "made_untouchable": made_untouchable,
        "others": sum(e.health > 0 for e in others),
        "hp": float(sim.player().health),
        "kill": bool(result.success),
    })
print(json.dumps({"rows": rows}))
"""


@pytest.mark.gamedata
def test_passive_others_cannot_be_angry_at_the_player():
    """``others_passive`` leaves nothing that can turn a level on the player.

    A hurt QuakeC monster takes its attacker as its enemy without a
    ``notarget`` check, so the camper's blind shells were waking map
    monsters: with the driven Grunt standing idle, they killed the standing
    player in 4 of 20 hunt episodes on e1m1 (3 of 20 on e2m1), and the
    probe read that as the monster's doing. Monsters that cannot be hurt
    cannot be angered. Here the player must come to no harm in any episode
    while the driven monster idles.
    """
    require_gamedata()
    out = run_in_subprocess(PASSIVE_LEVEL, timeout=900)
    assert len(out["rows"]) == 12
    assert [row["made_untouchable"] for row in out["rows"]] == [1] * 12, (
        "the environment must make the others untouchable in every episode"
    )
    assert all(row["others"] > 0 for row in out["rows"]), "e1m1 always stocks other monsters"
    assert [row["hp"] for row in out["rows"]] == [100.0] * 12
    assert not any(row["kill"] for row in out["rows"])


HUNT_WALKABLE = """
import json
import numpy as np
from deepquake import fight_check, monster_env, nav, sim

sim.init()
graph = nav.NavEnv("e1m1", seed=fight_check.SEED)
task = fight_check.hunt_task()
assert task.monster_reachable
env = monster_env.MonsterEnv(
    "e1m1", seed=fight_check.SEED, monster="monster_army",
    opponent=monster_env.PlayerOpponent("camper"),
    timeout_steps=task.timeout_steps, min_distance=task.min_distance,
    max_distance=task.max_distance, skills=(fight_check.SKILL,),
    points=graph.points, path_distance=graph.path_distance, links=graph.links,
    placement="hidden", others_passive=True, tasks=(task,),
)
started = joined = crates = 0
for seeds in monster_env.make_tasks(env, fight_check.TASK_POOL * 100, fight_check.SEED):
    if started == 12:
        break
    try:
        env.set_task(*seeds, task=task)
    except RuntimeError:
        continue
    started += 1
    body = env._monster_entity()
    own = env._own_point(body.origin)
    player = int(np.argmin(np.linalg.norm(graph.points - np.array(sim.player().origin), axis=1)))
    joined += int(own is not None and player in monster_env.walk_routes(
        graph.points, env.monster_links(body), own))
    crates += int(monster_env.crate_in_blast_reach())
navigator = fight_check.run_class("monster_army", "e1m1", "", "navigator", task=task)
random = fight_check.run_class("monster_army", "e1m1", "", "random", task=task)
print(json.dumps({
    "started": started, "joined": joined, "crates": crates,
    "navigator_found": navigator["found_rate"], "navigator_tasks": navigator["usable_tasks"],
    "random_found": random["found_rate"],
}))
"""


@pytest.mark.gamedata
def test_the_hunt_task_can_be_done_where_the_player_hides():
    """The hunt task hides the player only where the monster can walk, and
    there a hunter that reads the map finds the player well beyond random
    (#78, RETRAIN_SPEC Stage 1 "Where the player hides" and its gate).

    On the plan's plain hidden band a walking Quake monster could not reach
    most hiding players (245 starts drawn on e1m1, 40 walkable): it neither
    steps off a ledge nor opens a door. With the reach rule every started
    episode is walkable, and on e1m1 the navigator found 57% of the players
    against random's 25% (measured 2026-12-03).
    """
    require_gamedata()
    out = run_in_subprocess(HUNT_WALKABLE, timeout=900)
    assert out["started"] == 12
    assert out["joined"] == 12, "every started episode must be walkable for the monster"
    # No explosive crate the camper's blind first shot could set off and
    # whose blast could reach the player: the blast hurt the player (100 to
    # 5) for the monster's credit (#78).
    assert out["crates"] == 0
    assert out["navigator_tasks"] == 40
    assert out["navigator_found"] - out["random_found"] >= 0.15


HUNT_IS_HIDDEN = """
import json
from deepquake import fight_check, monster_env, nav, sim

sim.init()
graph = nav.NavEnv("e1m1", seed=fight_check.SEED)
task = fight_check.hunt_task()
env = monster_env.MonsterEnv(
    "e1m1", seed=fight_check.SEED, monster="monster_army",
    opponent=monster_env.PlayerOpponent("camper"),
    timeout_steps=task.timeout_steps, min_distance=task.min_distance,
    max_distance=task.max_distance, skills=(fight_check.SKILL,),
    points=graph.points, path_distance=graph.path_distance, links=graph.links,
    placement="hidden", others_passive=True, tasks=(task,),
)
started = in_sight = refused = 0
for seeds in monster_env.make_tasks(
    env, fight_check.EPISODES_HUNT * fight_check.TASK_POOL, fight_check.SEED
):
    try:
        env.set_task(*seeds, task=task)
    except RuntimeError as exc:
        refused += int(str(exc) == monster_env.PLACEMENT_LEAK)
        continue
    started += 1
    in_sight += int(fight_check._client_in_sight(env._hook_obs) is not None)
print(json.dumps({"started": started, "in_sight": in_sight, "refused": refused}))
"""


@pytest.mark.gamedata
def test_a_hidden_start_the_monster_sees_is_not_started():
    """A hidden task starts hidden by the engine's own sight, in training as
    in the probe (#78).

    The placement hides the player by a level ray from the player's eyes; the
    monster looks with its own. On this fixed list of the Grunt's hunt tasks
    on e1m1, 35 of the 150 starts that passed the placement were in the
    monster's sight at its first thought (measured 2026-12-07). The fight
    check skipped them, so its bars measured hidden tasks only; the training
    loop started them, so one episode in four on this map taught a sight
    fight under the hunt task's name. The environment now refuses them.
    """
    require_gamedata()
    out = run_in_subprocess(HUNT_IS_HIDDEN, timeout=900)
    assert out["refused"] > 0, "this task list has starts the monster sees: the rule must bite"
    assert out["started"] > 0
    assert out["in_sight"] == 0
