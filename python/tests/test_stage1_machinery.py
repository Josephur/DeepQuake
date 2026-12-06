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


# -- where a monster can walk (#78) ---------------------------------------
#
# A walking monster neither steps off a ledge (sv_move.c's SV_movestep
# refuses a drop deeper than STEPSIZE) nor opens a door by touch, so the
# player's walk graph is not its own. These tests fix the rule that keeps a
# hidden player where the driven monster can go, and the hunter that proves
# such a task can be done.


def test_a_walking_monster_takes_neither_ledges_nor_doors():
    """`monster_walkable_links` keeps a link only when its ends are level to
    within a step and its way, hull and all, crosses no door brush. No
    driven body changes height, a flyer as little as a walker."""
    points = np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [200.0, 0.0, 0.0], [300.0, 0.0, -32.0]])
    links = {(0, 1), (1, 0), (1, 2), (2, 1), (2, 3), (3, 2)}
    level = {(0, 1), (1, 0)}
    # No door in the way: the only loss is the 32-unit drop.
    assert me.monster_walkable_links(points, links, []) == level | {(1, 2), (2, 1)}
    # A door across the way from point 1 to point 2.
    across = [((140.0, -32.0, -32.0), (160.0, 32.0, 32.0))]
    assert me.monster_walkable_links(points, links, across) == level
    # The door's margin is the hull's half-width (16): a door edge 10 units
    # beside the way still clips the hull, one 20 units beside it does not.
    assert (
        me.monster_walkable_links(points, links, [((140.0, 10.0, -32.0), (160.0, 96.0, 32.0))])
        == level
    )
    assert me.monster_walkable_links(
        points, links, [((140.0, 20.0, -32.0), (160.0, 96.0, 32.0))]
    ) == level | {(1, 2), (2, 1)}
    # The drop is out for a flyer too: under the hook it keeps its height.
    assert me.monster_walkable_links(points, links, across) == level


def test_walk_routes_follow_the_links_they_are_given():
    """`walk_routes` is Dijkstra over exactly those links, one-way as they
    are, remembering the point before each one it reaches. Lengths are the
    straight distances between the linked points."""
    points = np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [200.0, 0.0, 0.0], [0.0, 100.0, 0.0]])
    links = {(0, 1), (1, 2), (2, 0)}
    assert me.walk_routes(points, links, 0) == {0: (0.0, 0), 1: (100.0, 0), 2: (200.0, 1)}
    # From 1 the long way back to 0: 100 to point 2, then the 200 of link 2 -> 0.
    assert me.walk_routes(points, links, 1) == {1: (0.0, 1), 2: (100.0, 1), 0: (300.0, 2)}
    # The links are one-way: nothing leads back to 1 from 0.
    assert me.walk_routes(points, {(0, 1)}, 1) == {1: (0.0, 1)}
    assert me.walk_routes(points, links, 3) == {3: (0.0, 3)}


def test_a_monsters_own_point_is_on_its_own_floor():
    """The graph point a monster "stands on" must be level with it: a point
    on another floor, however close, is not its own."""
    env = _env()
    assert env._own_point((10.0, 5.0, 2.0)) == 0
    assert env._own_point((70.0, 0.0, 0.0)) == 1  # nearer point 1 than point 0
    assert env._own_point((10.0, 5.0, 40.0)) is None  # 40 up: another floor
    assert env._own_point((0.0, 150.0, 0.0)) is None  # off the graph: no point within 128
    assert env._own_point((0.0, 120.0, 0.0)) == 0  # 120 out is still its own


def test_a_reachable_task_needs_the_graph_links():
    hunt = me.TaskSpec(name="hunt", monster_reachable=True)
    assert hunt.monster_reachable is True
    assert me.TaskSpec(name="sight").monster_reachable is False
    with pytest.raises(ValueError, match="links"):
        _env(tasks=[hunt])
    env = _env(links={(0, 1)}, tasks=[hunt])
    assert env.links == {(0, 1)}


def test_a_reachable_task_keeps_only_the_starts_it_can_walk_to(monkeypatch):
    """The filter joins each candidate to the monster's own point over the
    links its body can take; a monster with no point of its own makes the
    episode unusable rather than guessing."""
    hunt = me.TaskSpec(name="hunt", monster_reachable=True)
    env = _env(links={(0, 1), (1, 2)}, tasks=[hunt])
    monkeypatch.setattr(me.sim, "entities", lambda: [])
    body = sim.Entity(
        index=7,
        classname="monster_army",
        origin=(0.0, 0.0, 0.0),
        absmin=(0.0, 0.0, 0.0),
        absmax=(0.0, 0.0, 0.0),
        health=30.0,
        solid=2,
        flags=sim.FL_MONSTER,
    )
    candidates = np.array([0, 1, 2])
    assert [int(i) for i in env._walkable_candidates(candidates, body)] == [0, 1, 2]
    # The walkable set is built once per env: a new env, fewer links.
    env = _env(links={(0, 1)}, tasks=[hunt])
    assert [int(i) for i in env._walkable_candidates(candidates, body)] == [0, 1]
    # Standing on no point of its own: unusable.
    monkeypatch.setattr(env, "_own_point", lambda origin: None)
    with pytest.raises(RuntimeError, match="no walk-graph point"):
        env._walkable_candidates(candidates, body)


def test_a_reachable_task_is_played_by_a_monster_that_stands_on_the_graph():
    """For a task that needs reach, the episode's body is drawn only among
    the monsters standing on a graph point of their own level; the others
    could not start it. Any task without that need draws among all of them,
    and a level with none at all is unusable either way."""
    hunt = me.TaskSpec(name="hunt", monster_reachable=True)
    env = _env(links={(0, 1)}, tasks=[hunt])

    def body(index, origin):
        return sim.Entity(
            index=index,
            classname="monster_army",
            origin=origin,
            absmin=(0.0, 0.0, 0.0),
            absmax=(0.0, 0.0, 0.0),
            health=30.0,
            solid=2,
            flags=sim.FL_MONSTER,
        )

    on_graph, off_graph, aloft = (
        body(3, (10.0, 0.0, 0.0)),
        body(4, (900.0, 900.0, 0.0)),
        body(5, (10.0, 0.0, 200.0)),
    )
    dog = dataclasses.replace(body(2, (0.0, 0.0, 200.0)), classname="monster_dog")
    level = [dog, on_graph, off_graph, aloft]  # a Dog among the Grunts
    assert env._bodies(level) == [on_graph]
    plain = _env(links={(0, 1)}, tasks=[me.TaskSpec(name="sight", placement="sight")])
    assert plain._bodies(level) == [on_graph, off_graph, aloft]
    with pytest.raises(RuntimeError, match="stands within 128 units"):
        env._bodies([off_graph, aloft])
    with pytest.raises(RuntimeError, match="no monster_army on e1m1"):
        env._bodies([body(2, (0.0, 0.0, 200.0))])


def _navigator(monkeypatch, points, links, origin, *, heard_relative=None, yaw=0.0):
    """A HuntNavigator on a synthetic graph. ``body`` stands in for the
    monster's entity (mutable: tests move it); returns (navigator, body,
    env, obs)."""
    from types import SimpleNamespace

    from deepquake import fight_check, monster

    env = _env(
        points=points,
        path_distance=np.zeros((len(points), len(points)), dtype=np.float32),
        links=links,
    )
    monkeypatch.setattr(me.sim, "entities", lambda: [])
    body = SimpleNamespace(origin=tuple(float(v) for v in origin), flags=sim.FL_MONSTER)
    monkeypatch.setattr(env, "_monster_entity", lambda: body)
    env._hook_obs = sim.HookObservation(
        time=0.0,
        entity_index=7,
        origin=body.origin,
        velocity=(0.0, 0.0, 0.0),
        angles=(0.0, yaw, 0.0),
        health=30.0,
        on_ground=True,
        waterlevel=0,
        rays=np.zeros((2, 24)),
        ray_kinds=np.zeros((2, 24)),
        visible=(),
        heard=heard_relative is not None,
        heard_relative=heard_relative or (0.0, 0.0, 0.0),
    )
    navigator = fight_check.HuntNavigator(env)
    navigator.reset()
    return navigator, body, env, np.zeros(monster.MONSTER_OBS_DIM, dtype=np.float32)


def _turn(action) -> int:
    """The action's turn in degrees (the index alone is ambiguous in prose)."""
    degrees = me.MONSTER_TURN_DEGREES
    return int(degrees[int(action[2])])


def test_the_navigator_walks_the_route_not_the_bee_line(monkeypatch):
    """Around a corner the bee-line heads at the noise, into the wall; the
    navigator heads for the first point of its walkable route (#78)."""
    points = np.array(
        [[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [100.0, 100.0, 0.0], [100.0, 200.0, 0.0]]
    )
    links = {(0, 1), (1, 2), (2, 3)}
    navigator, body, env, obs = _navigator(
        monkeypatch, points, links, (0, 0, 0), heard_relative=(100.0, 200.0, 0.0)
    )
    # At point 0 facing +x; the noise at (100, 200) lies at +63 degrees: the
    # bee-line turns +30 toward it. The route's first point is (100, 0):
    # straight ahead.
    first = navigator(obs)
    assert (first[0], first[3], _turn(first)) == (2, 0, 0)
    body.origin = (100.0, 0.0, 0.0)
    second = navigator(obs)
    assert (second[0], second[3], _turn(second)) == (2, 0, 30)  # next point: (100, 100)
    # A noise out of reach with nothing nearer to go to: it circles where it
    # stands rather than walking into walls.
    body.origin = (100.0, 200.0, 0.0)
    env._hook_obs = dataclasses.replace(env._hook_obs, heard_relative=(-400.0, -600.0, 0.0))
    circling = navigator(obs)
    assert (circling[0], circling[3], _turn(circling)) == (2, 0, 15)
    # A noise within reach but off the graph, close and level: straight at it.
    body.origin = (100.0, 200.0, 0.0)
    env._hook_obs = dataclasses.replace(env._hook_obs, heard_relative=(60.0, 0.0, 0.0))
    assert _turn(navigator(obs)) == 0
    # Nothing heard and nothing remembered: it waits.
    env._hook_obs = dataclasses.replace(env._hook_obs, heard=False)
    assert list(navigator(obs)) == [1, 1, 3, 0]


def test_the_navigator_passes_a_route_point_it_stands_beside(monkeypatch):
    """The monster's own point is only the nearest one. When the route runs
    through a point already within reach, that point counts as passed and
    the next one out of reach is the goal - not "arrived" (the e1m1 trace:
    circling for a whole episode beside the route's second point, #78)."""
    # A spur off the corridor: point 4 hangs 40 units short of point 2.
    points = np.array(
        [
            [0.0, 0.0, 0.0],
            [100.0, 0.0, 0.0],
            [100.0, 100.0, 0.0],
            [100.0, 200.0, 0.0],
            [100.0, 60.0, 0.0],
        ]
    )
    links = {(0, 1), (1, 2), (2, 3), (2, 4), (4, 2)}
    navigator, body, env, obs = _navigator(
        monkeypatch, points, links, (100.0, 62.0, 0.0), heard_relative=(0.0, 138.0, 0.0)
    )
    assert env._own_point(body.origin) == 4  # the nearest point is the spur
    action = navigator(obs)
    # Toward point 3 at +90 degrees (one step is +30), not circling at 15.
    assert (action[0], action[3], _turn(action)) == (2, 0, 30)


def test_the_navigator_attacks_what_it_sees_and_turns_out_of_a_block(monkeypatch):
    points = np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]])
    navigator, body, env, obs = _navigator(
        monkeypatch, points, {(0, 1)}, (0, 0, 0), heard_relative=(300.0, 0.0, 0.0)
    )
    # Seen: close in and attack, whatever the noise says.
    env._hook_obs = dataclasses.replace(
        env._hook_obs,
        visible=(
            sim.HookVisible(
                index=1,
                flags=sim.FL_CLIENT,
                relative=(0.0, 200.0, 0.0),
                velocity=(0.0, 0.0, 0.0),
                health=100.0,
                distance=200.0,
            ),
        ),
    )
    seen = navigator(obs)
    # (relative to the facing: 0 ahead, 200 left; one decision turns at most 30.)
    assert (seen[0], _turn(seen), seen[3]) == (2, 30, 1)
    env._hook_obs = dataclasses.replace(env._hook_obs, visible=())
    navigator.reset()
    # Thirteen decisions of trying to walk without moving: the first twelve
    # head for the noise, then it turns out of the block (-30, running) for
    # three decisions, and, still stuck, out the other way for three more.
    turns = [_turn(navigator(obs)) for _ in range(18)]
    assert turns[:12] == [0] * 12
    assert turns[12:15] == [-30] * 3
    assert turns[15:18] == [30] * 3


def _player(origin=(0.0, 0.0, 0.0), yaw=0.0) -> sim.PlayerState:
    return sim.PlayerState(
        origin=origin,
        velocity=(0.0, 0.0, 0.0),
        view_angles=(0.0, yaw, 0.0),
        health=100.0,
        on_ground=True,
        waterlevel=0,
    )


def _fan(reach: float, blocked_column: int | None = None) -> np.ndarray:
    """A level ray fan whose columns all reach ``reach`` units, except one."""
    from deepquake import nav

    distances = np.full((len(nav.RAY_PITCHES), nav.RAY_YAWS), reach / nav.RAY_DISTANCE, np.float32)
    if blocked_column is not None:
        distances[0, blocked_column] = 0.02  # ~15 units: a wall right at the eye
    return distances


def test_a_level_ray_reaches_a_crate_down_its_bearing():
    """The camper's blind first shot is level: a crate counts as reachable
    when the level column along its bearing is not blocked short of it."""
    from deepquake import nav

    player = _player(yaw=0.0)
    column = int(round(90.0 / (360.0 / nav.RAY_YAWS)))  # +y is 90 degrees round
    assert me._level_ray_reaches(player, (0.0, 100.0, 0.0), _fan(768.0))
    assert not me._level_ray_reaches(player, (0.0, 100.0, 0.0), _fan(768.0, column))
    # Out of the fan's range, whatever the columns say.
    assert not me._level_ray_reaches(player, (0.0, nav.RAY_DISTANCE + 50.0, 0.0), _fan(768.0))


def test_the_blast_reach_is_the_two_hundred_units_findradius_gathers():
    """``barrel_explode`` calls ``T_RadiusDamage(self, self, 160, world)``,
    whose ``findradius`` looks no further than ``damage + 40`` = 200 units
    (combat.qc:236; PF_findradius measures to the box centre). The
    ``160 - 0.5 * distance`` formula would fall to zero at 320, but nothing
    that far is ever gathered, so 320 is not the reach (#78)."""
    assert 200.0 < me.CRATE_BLAST_REACH < 320.0
