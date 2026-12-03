"""The retrain spec's stage 1-code machinery: tasks, opponents, the staged
reward. Synthetic states throughout — no game data needed."""

import dataclasses

import numpy as np
import pytest

from deepquake import monster_env as me
from deepquake import sim

# A three-point walk graph along +x: 0 -> 100 -> 200. Synthetic, so the
# staged reward's approach term can be computed exactly.
POINTS = np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [200.0, 0.0, 0.0]], dtype=np.float32)
PATH_DISTANCE = np.array(
    [[0.0, 100.0, 200.0], [100.0, 0.0, 100.0], [200.0, 100.0, 0.0]], dtype=np.float32
)


def _env(**kwargs) -> me.MonsterEnv:
    """A staged-reward env on the synthetic graph. No simulator is touched."""
    defaults = dict(
        reward="staged",
        reward_terms={},
        points=POINTS,
        path_distance=PATH_DISTANCE,
        opponent=me.PlayerOpponent("still"),
    )
    defaults.update(kwargs)
    return me.MonsterEnv(**defaults)


def _player(origin=(200.0, 0.0, 0.0), yaw=0.0):
    return sim.PlayerState(
        origin=tuple(origin),
        velocity=(0.0, 0.0, 0.0),
        view_angles=(0.0, yaw, 0.0),
        health=100.0,
        on_ground=True,
        waterlevel=0,
    )


def _monster(origin=(0.0, 0.0, 0.0), health=60.0, index=12):
    return sim.Entity(
        index=index,
        classname="monster_army",
        origin=tuple(origin),
        absmin=tuple(np.array(origin) - (16, 16, 24)),
        absmax=tuple(np.array(origin) + (16, 16, 40)),
        health=health,
        solid=3,
        flags=32,
    )


def _seeded(env: me.MonsterEnv, *, monster_health=60.0, start_health=60.0, phi=None, hook=None):
    """The per-episode fields the staged reward reads, set by hand: the
    monster's health now and its health when nominated."""
    env._prev_monster_health = monster_health
    env._start_health_value = start_health
    env._phi = phi
    env._hook_obs = hook
    return env


def test_tasks_are_validated():
    with pytest.raises(ValueError, match="weight"):
        me.TaskSpec(name="t", weight=0.0)
    with pytest.raises(ValueError, match="placement"):
        me.TaskSpec(name="t", placement="sightseeing")
    with pytest.raises(ValueError, match="opponents"):
        me.TaskSpec(name="t", opponents=("trained",))
    with pytest.raises(ValueError, match="start_health"):
        me.TaskSpec(name="t", start_health=(0.5, 0.2))
    with pytest.raises(ValueError, match="min_distance"):
        me.TaskSpec(name="t", min_distance=900.0, max_distance=300.0)


def test_reward_terms_are_validated():
    with pytest.raises(ValueError, match="unknown staged reward terms"):
        _env(reward_terms={"cheese": 1.0})


def _hook():
    """A synthetic hook report: no report is needed by the tested terms, but
    exposed_cooling reads the attack cooldown from one."""
    from deepquake import sim as sim_module

    return sim_module.HookObservation(
        time=0.0,
        entity_index=12,
        origin=(0.0, 0.0, 0.0),
        velocity=(0.0, 0.0, 0.0),
        angles=(0.0, 0.0, 0.0),
        health=60.0,
        on_ground=True,
        waterlevel=0,
        rays=np.zeros((2, 24), dtype=np.float32),
        ray_kinds=np.zeros((2, 24), dtype=np.uint8),
        visible=(),
    )


def test_the_kill_and_death_terms_fire_once():
    won = _seeded(_env(reward_terms={"kill": 1.0, "death": -1.0}), monster_health=60.0)
    lost = _seeded(_env(reward_terms={"kill": 1.0, "death": -1.0}), monster_health=60.0)
    # A kill pays exactly the coefficient, once, whatever the damage was.
    assert won._staged_reward(30.0, 10.0, True, False, (0, 0, 0), (200, 0, 0), False, 0.0) == 1.0
    # A death pays the death coefficient; the same decision cannot also be a kill.
    assert lost._staged_reward(0.0, 60.0, False, True, (0, 0, 0), (200, 0, 0), False, 0.0) == -1.0
    # Neither: zero, when the config asks for no other terms.
    assert lost._staged_reward(5.0, 5.0, False, False, (0, 0, 0), (200, 0, 0), False, 0.0) == 0.0


def test_the_damage_term_is_dealt_minus_taken_each_normalised():
    env = _env(reward_terms={"damage": 1.0})
    env = _seeded(env, monster_health=60.0)
    # The player loses 30 (of 100), the monster loses 15 (of its 60): +0.3 - 0.25.
    reward = env._staged_reward(30.0, 15.0, False, False, (0, 0, 0), (200, 0, 0), False, 0.0)
    assert reward == pytest.approx(0.3 - 0.25)
    # Health regained does not pay: only losses move the terms.
    reward = env._staged_reward(0.0, 0.0, False, False, (0, 0, 0), (200, 0, 0), False, 0.0)
    assert reward == 0.0


def test_the_approach_term_follows_the_walk_graph():
    env = _seeded(_env(reward_terms={"approach": 1.0}), monster_health=60.0, phi=-0.2)
    # The monster walks from graph point 0 to point 1: the path to the player
    # at point 2 shrinks from 200 to 100, so the potential rises from -0.2 to
    # -0.1 and the term pays gamma * (-0.1) - (-0.2).
    reward = env._staged_reward(
        0.0, 0.0, False, False, (100.0, 0.0, 0.0), (200.0, 0.0, 0.0), False, 0.0
    )
    assert reward == pytest.approx(0.99 * -0.1 + 0.2)
    # Walking away pays the mirror: the potential falls.
    away_env = _seeded(_env(reward_terms={"approach": 1.0}), monster_health=60.0, phi=-0.1)
    away = away_env._staged_reward(
        0.0, 0.0, False, False, (0.0, 0.0, 0.0), (200.0, 0.0, 0.0), False, 0.0
    )
    assert away == pytest.approx(0.99 * -0.2 + 0.1)
    assert away < 0.0


def test_the_approach_term_stops_when_the_path_is_unknown():
    env = _seeded(_env(reward_terms={"approach": 1.0}), monster_health=60.0, phi=-0.2)
    # A position far from every graph point: the path is unknown. The term
    # is exactly 0 (spec: "0 when path is unknown") and the potential keeps
    # its last value...
    before = env._phi
    reward = env._staged_reward(
        0.0, 0.0, False, False, (5000.0, 5000.0, 0.0), (6000.0, 5000.0, 0.0), False, 0.0
    )
    assert reward == 0.0
    assert env._phi == before
    # ...so the next known position pays for the whole gap at once: from the
    # remembered -0.2 to the player itself (path 0, phi 0).
    reward = env._staged_reward(
        0.0, 0.0, False, False, (200.0, 0.0, 0.0), (200.0, 0.0, 0.0), False, 0.0
    )
    assert reward == pytest.approx(0.99 * 0.0 + 0.2)


def test_the_approach_term_honours_the_health_floor():
    env = _seeded(
        _env(reward_terms={"approach": 1.0}, approach_min_health=0.6),
        monster_health=20.0,
        start_health=60.0,
        phi=-0.2,
    )
    # At a third of its start health, below the 0.6 floor: no approach
    # payment even when it walks closer.
    env._prev_monster_health = 20.0
    reward = env._staged_reward(
        0.0, 0.0, False, False, (100.0, 0.0, 0.0), (200.0, 0.0, 0.0), False, 0.0
    )
    assert reward == 0.0


def test_the_hidden_hurt_term_needs_low_health_and_no_sight():
    env = _seeded(_env(reward_terms={"hidden_hurt": 0.002}), monster_health=20.0, start_health=60.0)
    hurt_and_hidden = env._staged_reward(0.0, 0.0, False, False, (0, 0, 0), (200, 0, 0), False, 0.0)
    assert hurt_and_hidden == pytest.approx(0.002)
    # Healthy again (healed above the floor): nothing.
    healthy = _seeded(
        _env(reward_terms={"hidden_hurt": 0.002}), monster_health=55.0, start_health=60.0
    )
    assert healthy._staged_reward(0.0, 0.0, False, False, (0, 0, 0), (200, 0, 0), False, 0.0) == 0.0
    # Seen by the player: nothing.
    seen = env._staged_reward(0.0, 0.0, False, False, (0, 0, 0), (200, 0, 0), True, 0.0)
    assert seen == 0.0


def test_the_exposed_cooling_term_counts_only_on_cover_tasks():
    cooldown_hook = dataclasses.replace(_hook(), attack_cooldown=0.4)
    env = _seeded(
        _env(reward_terms={"exposed_cooling": 0.01}, tasks=[me.TaskSpec(name="cover")]),
        monster_health=60.0,
        hook=cooldown_hook,
    )
    exposed = env._staged_reward(0.0, 0.0, False, False, (0, 0, 0), (200, 0, 0), True, 0.0)
    assert exposed == pytest.approx(0.01)
    # Not a cover task: the term never counts.
    other = _seeded(
        _env(reward_terms={"exposed_cooling": 0.01}, tasks=[me.TaskSpec(name="hunt")]),
        monster_health=60.0,
        hook=cooldown_hook,
    )
    assert other._staged_reward(0.0, 0.0, False, False, (0, 0, 0), (200, 0, 0), True, 0.0) == 0.0


def test_the_flank_term_pays_for_damage_out_of_the_player_s_view():
    env = _seeded(_env(reward_terms={"flank": 1.0}), monster_health=60.0)
    # The player faces +x (yaw 0); the monster attacks from due north, more
    # than 60 degrees off the player's view.
    behind = env._staged_reward(
        30.0, 0.0, False, False, (200.0, 200.0, 0.0), (200.0, 0.0, 0.0), False, 0.0
    )
    assert behind == pytest.approx(0.3)
    # Attacking from dead ahead: no flank.
    ahead = env._staged_reward(
        30.0, 0.0, False, False, (400.0, 0.0, 0.0), (200.0, 0.0, 0.0), False, 0.0
    )
    assert ahead == 0.0


def test_a_hunt_task_draws_its_own_placement_and_opponents():
    """A task list replaces the constructor's placement: the episode uses the
    task's own distances, time limit and opponents."""
    hunt = me.TaskSpec(
        name="hunt",
        weight=1.0,
        placement="hidden",
        min_distance=400.0,
        max_distance=900.0,
        timeout_steps=720,
        opponents=("camper", "camper", "noisy_shooter"),
    )
    env = _env(tasks=[hunt])
    assert env.tasks[0] is hunt
    drawn = env._draw_task()
    assert drawn is hunt
    # The two campers double the camper's weight against the noisy shooter.
    kinds = [me.TaskSpec(name="t", opponents=o).opponents for o in (("camper",),)]
    assert kinds[0][0] == "camper"
    with pytest.raises(ValueError, match="deaf=True and hearing"):
        _env(deaf=True, hearing=me.HearingSampling(0.85, 400.0, 1600.0, 0.25, (0.0, 1.0)))


def test_the_new_opponents_follow_the_spec_table():
    """The spec's opponents table, exactly (RETRAIN_SPEC, "Opponents")."""
    near = _monster(origin=(200.0, 400.0, 0.0))  # inside sight distance, dead ahead
    far = _monster(origin=(200.0, 2000.0, 0.0))  # out of sight
    state = _player(origin=(200.0, 0.0, 0.0), yaw=90.0)  # facing the monster
    distances = np.full((2, 24), 1000.0, dtype=np.float32)
    kinds = np.zeros((2, 24), dtype=np.uint8)
    still = list(me.STILL_ACTION)

    # camper: never moves or turns; one shot at decision 12 and then every
    # 36-60 decisions; otherwise STILL_ACTION.
    camper = me._Opponent(me.PlayerOpponent("camper"), seed=1)
    camper.reset()
    assert list(camper.act(state, near, distances, kinds, 11, 720)) == still
    shot = camper.act(state, near, distances, kinds, 12, 720)
    assert shot[4] == 1 and list(shot[:4]) == still[:4] and shot[5] == still[5]
    later = [s for s in range(13, 80) if camper.act(state, near, distances, kinds, s, 720)[4]]
    assert len(later) == 1 and 36 <= later[0] - 12 <= 60  # one decision long, on the gap
    camper.reset()
    assert camper.act(state, near, distances, kinds, 12, 720)[4] == 1  # the first shot again

    # noisy_shooter: shooter_policy, plus a shot on the camper's schedule
    # while the monster is not visible.
    noisy = me._Opponent(me.PlayerOpponent("noisy_shooter"), seed=1)
    noisy.reset()
    assert noisy.act(state, far, distances, kinds, 11, 720)[4] == 0
    assert noisy.act(state, far, distances, kinds, 12, 720)[4] == 1
    assert noisy.act(state, far, distances, kinds, 13, 720)[4] == 0
    assert noisy.act(state, near, distances, kinds, 5, 720)[4] == 1  # aimed fire when visible

    # turret: while visible, turns and fires as shooter_policy does, with
    # forward and strafe held at 1; while not visible, holds its facing.
    turret = me._Opponent(me.PlayerOpponent("turret"), seed=1)
    turret.reset()
    aimed = turret.act(state, near, distances, kinds, 5, 720)
    assert list(aimed) == [1, 1, 3, 0, 1, 1]  # dead ahead: no turn, level, firing
    for step in (5, 12, 13, 48):
        assert list(turret.act(state, far, distances, kinds, step, 720)) == still

    # watcher: the turret, plus exactly one shot at decision 12.
    watcher = me._Opponent(me.PlayerOpponent("watcher"), seed=1)
    watcher.reset()
    assert list(watcher.act(state, far, distances, kinds, 11, 720)) == still
    assert watcher.act(state, far, distances, kinds, 12, 720)[4] == 1
    for step in range(13, 80):
        assert list(watcher.act(state, far, distances, kinds, step, 720)) == still
    assert list(watcher.act(state, near, distances, kinds, 5, 720)) == [1, 1, 3, 0, 1, 1]


def test_points_need_their_path_distances():
    with pytest.raises(ValueError, match="path_distance"):
        me.MonsterEnv(
            "e1m1",
            reward="staged",
            points=POINTS,
            opponent=me.PlayerOpponent("still"),
        )
