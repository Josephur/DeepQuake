"""Does a trained monster model fight a player it can see? (#65)

    uv run python -m deepquake.fight_check runs/<name>/checkpoint.pt
    uv run python -m deepquake.fight_check --bars STAGE [--classes NAME ...]

The check a model must pass before :mod:`deepquake.release_model` will
stage it. It exists because win rates did not catch models-v9: its
monsters turned away from a player in plain view and did not attack, and
still "won" against a weak sparring opponent (#63).

Every class of the checkpoint is put in front of the easiest possible
target: a player standing still, in sight, 150 to 350 units away, who
never moves, turns or shoots, with the level's other monsters kept out of
it. The same fixed tasks are played twice in the same body: by the
checkpoint, and by a scripted **reference** that does the obvious thing
(turn to the player, walk up, hold attack). The reference shows what the
body can do under the current engine rules, so the bar moves with the
rules instead of being a guessed number.

A class passes when all of these hold (the constants below):

- the reference itself kills the player in at least
  :data:`REFERENCE_FLOOR` of the tasks, otherwise the probe says nothing
  about this class and the class **fails as unmeasured**;
- the checkpoint kills in at least :data:`KILL_FRACTION` of the
  reference's rate;
- while the player is in sight, the monster's shown facing is within
  :data:`FACING_DEGREES` of the player on at least :data:`FACING_FRACTION`
  of decisions;
- the level is not doing the fighting: an **idle** brain, which never moves
  and never attacks, is played on the same tasks, and it kills the standing
  player in at most :data:`IDLE_KILL_LIMIT` of them and hurts the player in
  at most :data:`IDLE_DAMAGE_LIMIT`. Otherwise the map cannot measure the
  class, and the class **fails as unmeasured** on it.

The report also plays the same tasks with **random** actions. That column
is not part of the verdict, and it is the most important thing to read:
the engine glue turns the monster to a visible player, charges and runs
the stock attack whenever attack is pressed, so on this probe random
button presses kill about as often as the reference (measured on
models-v11, #65). Passing therefore shows only that the model is not
*worse* than the body's defaults. It does not show the model learned
anything. A model whose numbers match the random column has not.

From stage 1 on, a checkpoint is also measured on the **hunt** probe
(RETRAIN_SPEC Stage 1): the player starts hidden 400-900 units away and a
camper holds the ground, so the monster has to *find* the fight by sound.
The brains are the checkpoint, the stage's **script** (the bee-line
hunt reference), random, idle, and **deaf** (the checkpoint with hearing
off, which shows whether the model uses what it hears). Measured per
brain: the share of tasks in which the monster ever saw the live player
(:data:`EPISODES_HUNT`-style found rate), the kill rate, and the median
decisions to first sight.

The model passes when every class passes on every probe up to its stage.
The report,
``fight_check.json`` beside the checkpoint, carries the checkpoint's
SHA-256, so it vouches for that file and no other. It also records which
stage of ``docs/RETRAIN_SPEC.md`` trained the checkpoint, and for every
class whether its probe map was one that checkpoint trained on or a
held-out one. A checkpoint that records no stage predates the spec and is
refused.

Without a checkpoint, ``--bars STAGE`` plays only the reference, random and
idle brains on the probes up to ``STAGE`` and writes
``runs/fight_bars/stage<STAGE>.json``: the bars a stage's checkpoint will
be measured against, recorded before its training run. ``--classes`` names
the classes to measure; without it, every class with a probe map.

The thresholds and the probe are the maintainer's to change, not the
trainer's: a run that fails has a model that does not fight, and the fix
is in the training, never here (see "Training a model" in AGENTS.md).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import monster_env, nav, sim

REPORT_NAME = "fight_check.json"
# 2: the stage-0 sight probe. 3: the report nests each probe's rows under
# "sight"/"hunt" and adds the hunt probe's found rates (stage 1).
REPORT_VERSION = 3

#: The reference must kill the standing player this often for a class to be
#: measurable at all.
REFERENCE_FLOOR = 0.5
#: The checkpoint's kill rate, as a fraction of the reference's.
KILL_FRACTION = 0.6
#: "Facing the player": shown facing within this many degrees...
FACING_DEGREES = 45.0
#: ...on at least this fraction of the decisions with the player in sight.
FACING_FRACTION = 0.6
#: Tasks that start with the player in the monster's sight, per class; fewer
#: usable ones than this and the class fails as unmeasured.
EPISODES = 20
MIN_USABLE = 10
#: Fixed tasks tried per usable one wanted.
TASK_POOL = 10
SKILL = 2
SEED = 2026
MIN_DISTANCE = 150.0
MAX_DISTANCE = 350.0
#: One decision in twelve a second: 30 seconds to kill a target that does
#: not fight back.
TIMEOUT_STEPS = 360
#: The idle control (RETRAIN_SPEC part 0E): a monster that never moves and
#: never attacks is played on the same tasks, and a map where it kills the
#: standing player more often than this...
IDLE_KILL_LIMIT = 0.05
#: ...or hurts the player more often than this cannot measure a class: the
#: level is doing the fighting.
IDLE_DAMAGE_LIMIT = 0.10
#: The probes each stage of the retrain spec adds to the check. A stage's
#: checkpoint must pass every probe up to its own; the sight probe, the one
#: above, is all stage 0 has.
PROBES = {0: ("sight",), 1: ("hunt",)}
#: The hunt probe's own constants (RETRAIN_SPEC Stage 1; the *proposed*
#: values became binding when this part merged them).
EPISODES_HUNT = 40
HUNT_MIN_DISTANCE = 400.0
HUNT_MAX_DISTANCE = 900.0
HUNT_TIMEOUT_STEPS = 720
#: H1: the model finds the player this much more often than the script.
HUNT_MODEL_OVER_SCRIPT = 0.15
#: H2: ... than random.
HUNT_MODEL_OVER_RANDOM = 0.30
#: H3: no class hunts worse than the script minus this much.
HUNT_PER_CLASS_SLACK = 0.10
#: H5: ... and it uses what it hears: the model must find the player this
#: much more often than its own deaf self.
HUNT_DEAF_GAP = 0.10
#: H6, the probe's own gate: the script must beat random by at least this
#: much (the probe says something about hunting)...
HUNT_GATE_SCRIPT_EDGE = 0.15
#: ...and must not already find the player more often than this (nothing
#: left for a model to beat). Either miss makes the class unmeasured, not
#: failed: the probe cannot judge, it does not say the model is bad.
HUNT_GATE_SCRIPT_CEILING = 0.80
#: The navigator counts a route point as reached within this many units.
#: Tight: a point merely nearby is often round a corner, and heading for the
#: point after it then walks into the corner (the e1m2 Ogre trace, #78).
HUNT_NAVIGATOR_REACH = 24.0

#: A level that stocks each class, in order of preference.
CLASS_MAPS = {
    "monster_army": ("e1m1", "e1m2"),
    "monster_dog": ("e1m1", "e1m2"),
    "monster_enforcer": ("e2m1", "e2m2"),
    "monster_ogre": ("e1m2", "e1m4"),
    "monster_hell_knight": ("e3m6", "e2m5"),
    "monster_shalrath": ("e4m7", "e4m8"),
    "monster_knight": ("e1m4", "e1m5"),
    # e2m5 first failed the part 0E bars twice over: the reference killed in
    # 45% of tasks (floor 50%) and the idle control found the level fighting
    # by itself (idle kills 15%, hurts 15%). e2m4 measured: reference 90%,
    # facing 94%, idle 0/0 (#75).
    "monster_demon1": ("e2m4", "e2m5"),
    "monster_shambler": ("e1m8", "e1m3"),
    # The maintainer's choice (#75, chat 2026-11-29): e3m5 gave the probe no
    # sight starts at all (0 of 200 tasks) and e4m3's reference killed in only
    # 40% (floor 50%), so both of part 0C's maps are out.
    "monster_wizard": ("e3m6", "e2m4"),
}


def hunt_task() -> monster_env.TaskSpec:
    """The hunt probe's episode: the player hidden 400-900 units away, a
    camper holding the ground, one minute to find and kill it - and
    somewhere the monster can walk to. A walking monster neither steps off
    a ledge nor opens a door, and on e1m1 the plain hidden band put the
    player beyond its reach in 84% of tasks (245 drawn, 40 walkable): no
    brain can find it there (#78)."""
    return monster_env.TaskSpec(
        name="hunt",
        weight=1.0,
        placement="hidden",
        min_distance=HUNT_MIN_DISTANCE,
        max_distance=HUNT_MAX_DISTANCE,
        timeout_steps=HUNT_TIMEOUT_STEPS,
        opponents=("camper",),
        monster_reachable=True,
    )


def probes_up_to(stage: int) -> tuple[str, ...]:
    """Every probe the stages up to ``stage`` add, earliest stage first."""
    return tuple(name for added in sorted(PROBES) if added <= stage for name in PROBES[added])


def probe_split(map_name: str, checkpoint: dict) -> str:
    """Whether a probe map is one the checkpoint trained on, a held-out one
    (neither list is recorded as ``maps`` and ``held_out``), or neither."""
    if map_name in (checkpoint.get("held_out") or []):
        return "held_out"
    if map_name in (checkpoint.get("maps") or []):
        return "training"
    return "unlisted"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _angle(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def _client_in_sight(hook: sim.HookObservation | None) -> sim.HookVisible | None:
    if hook is None:
        return None
    for seen in hook.visible:
        if seen.flags & sim.FL_CLIENT and seen.health > 0:
            return seen
    return None


def hunt_reference_action(obs: np.ndarray) -> np.ndarray:
    """The stage-1 scripted hunt (RETRAIN_SPEC Stage 1, "The script"), exactly
    as the spec defines it: a bee-line that reads only the observation
    vector. It is the bar the model is measured against, so it must not be
    improved, made stateful, or given simulator state the model has no access
    to - a change here is a change to the spec's probe.

    "Turn toward angle a" is the index of MONSTER_TURN_DEGREES nearest to
    ``degrees(atan2(left, forward))`` of a unit-vector pair. The observation
    layout is part 0D's: 96 ray channels, then the per-target blocks.
    """
    base = 2 * len(nav.RAY_PITCHES) * nav.RAY_YAWS

    def turn_toward(forward: float, left: float) -> int:
        wanted = math.degrees(math.atan2(left, forward))
        return int(np.argmin([abs(wanted - step) for step in monster_env.MONSTER_TURN_DEGREES]))

    # 1. Enemy visible (obs[107]): turn toward obs[103:105]; forward 2 if
    #    obs[106] * 1024 > 120 else 1; strafe 1; attack 1.
    if obs[base + 11] == 1:
        turn = turn_toward(obs[base + 7], obs[base + 8])
        forward = 2 if obs[base + 10] * 1024.0 > 120.0 else 1
        return np.array([forward, 1, turn, 1])
    # 2. Else, noise remembered (obs[124]) and obs[122] * 1024 > 64: turn
    #    toward obs[119:121]; forward 2; strafe 1; attack 0. A wall within 77
    #    units straight ahead (obs[0] < 0.1) turns +30 degrees instead.
    if obs[base + 28] == 1 and obs[base + 26] * 1024.0 > 64.0:
        turn = 6 if obs[0] < 0.1 else turn_toward(obs[base + 23], obs[base + 24])
        return np.array([2, 1, turn, 0])
    # 3. Else, last seen remembered (obs[114]) and obs[112] * 1024 > 64: as
    #    step 2, toward obs[109:111].
    if obs[base + 18] == 1 and obs[base + 16] * 1024.0 > 64.0:
        turn = 6 if obs[0] < 0.1 else turn_toward(obs[base + 13], obs[base + 14])
        return np.array([2, 1, turn, 0])
    # 4. Else stand still and wait.
    return np.array([1, 1, 3, 0])


def _nearest_turn(offset: float) -> int:
    return int(np.argmin([abs(offset - step) for step in monster_env.MONSTER_TURN_DEGREES]))


class HuntNavigator:
    """The hunt gate's hunter: a script that reads the map (#78).

    The spec's bee-line stops at the first ledge or wall - a walking
    monster neither steps off a ledge nor slides along one - and finds the
    hidden player in next to no task, so it cannot show that hunting can be
    done at all, which is what the gate is for. The navigator can: like the
    sight probe's reference it reads simulator state (where it stands, where
    the noise was, the walk graph's links its body can take) and walks the
    shortest route to the noise, turns aside when a move stops moving it,
    and circles where it arrives without a sight line. It is never a bar for
    the model, which sees none of that: ``hunt_reference_action`` stays the
    script of bars H1, H3 and H4.
    """

    def __init__(self, env: monster_env.MonsterEnv) -> None:
        if env.points is None or not env.links:
            raise ValueError("the navigator needs the walk graph: give the env its links")
        self.env = env
        self.points = env.points
        # The links the map's monsters can take, and the same by their
        # starting point, once the first episode has shown the level.
        self._walkable: tuple[set[tuple[int, int]], dict[int, list[int]]] | None = None
        self.links: set[tuple[int, int]] = set()
        self.adjacency: dict[int, list[int]] = {}
        self.routes: dict[int, dict[int, tuple[float, int]]] = {}
        self.history: list[np.ndarray] = []
        self.escape = 0
        self.sign = 1

    def reset(self) -> None:
        """A new episode: the monster stands elsewhere, so the routes found
        so far are void. Call it once the episode's monster is nominated."""
        entity = self.env._monster_entity()
        if entity is not None:
            if self._walkable is None:
                links = set(self.env.monster_links(entity))
                by_start: dict[int, list[int]] = {}
                for a, b in links:
                    by_start.setdefault(a, []).append(b)
                self._walkable = (links, by_start)
            self.links, self.adjacency = self._walkable
        self.routes = {}
        self.history = []
        self.escape = 0
        self.sign = 1

    def _route(self, source: int) -> dict[int, tuple[float, int]]:
        """Every point ``source`` reaches over the walkable links, with its
        distance and the point before it."""
        if source not in self.routes:
            self.routes[source] = monster_env.walk_routes(self.points, self.links, source)
        return self.routes[source]

    def _first_step(self, source: int, goal: int) -> int | None:
        """The point after ``source`` on its shortest route to ``goal``; None
        when ``goal`` is out of reach or is ``source`` itself."""
        routes = self._route(source)
        if goal not in routes or goal == source:
            return None
        node = goal
        while routes[node][1] != source:
            node = routes[node][1]
        return node

    def _heading_point(self, position, own: int, target) -> np.ndarray:
        """Where to walk next, standing near the graph point ``own``: the
        first point of the walkable route to ``target`` that is not already
        within reach. Standing more than 48 units from its own point, that
        point is the goal first. A route point within reach counts as
        passed - the monster's own
        point is only the nearest one, and may sit beside the route, not on
        it - so the route is replanned from it until a point out of reach
        appears. The target out of reach means the reachable point nearest
        it."""
        points = self.points
        aside = np.linalg.norm(points[:, :2] - position[:2], axis=1)
        if aside[own] > 48.0:
            return points[own]  # standing well off its own point: get to it first
        wanted = int(np.argmin(np.linalg.norm(points[:, :2] - target[:2], axis=1)))
        routes = self._route(own)
        if wanted not in routes:
            reached = np.array(sorted(routes))
            wanted = int(
                reached[int(np.argmin(np.linalg.norm(points[reached, :2] - target[:2], axis=1)))]
            )
        step = self._first_step(own, wanted)
        while step is not None and aside[step] < HUNT_NAVIGATOR_REACH:
            own = step
            step = self._first_step(own, wanted)
        return points[step if step is not None else wanted]

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        env = self.env
        turn = monster_env.MONSTER_TURN_DEGREES
        hook = env._hook_obs
        entity = env._monster_entity()
        if entity is None:
            return np.array([1, 1, turn.index(0.0), 0])
        position = np.asarray(entity.origin, dtype=float)
        self.history.append(position[:2].copy())
        self.history = self.history[-13:]
        client = _client_in_sight(hook)
        if client is not None:
            # Seen: close in and attack, as the bee-line does.
            bearing = math.degrees(math.atan2(client.relative[1], client.relative[0]))
            forward = 2 if client.distance > 120.0 else 1
            return np.array([forward, 1, _nearest_turn(bearing), 1])
        base = 2 * len(nav.RAY_PITCHES) * nav.RAY_YAWS
        if hook is not None and hook.heard:
            target = position + np.asarray(hook.heard_relative, dtype=float)
        elif obs[base + 18] == 1 and env.observer._last_seen is not None:
            target = np.asarray(env.observer._last_seen, dtype=float)
        else:
            return np.array([1, 1, turn.index(0.0), 0])  # nothing to go on: wait
        flat = float(np.linalg.norm(target[:2] - position[:2]))
        own = env._own_point(position)
        goal = target
        close = flat < 128.0 and abs(target[2] - position[2]) < 64.0
        if not close and own is not None:
            goal = self._heading_point(position, own, target)
        # Twelve decisions of trying to walk and hardly moving: the way is
        # blocked (a wall at a shallow angle, a body). Turn out of it for a
        # few decisions, the other way each time.
        stuck = float(np.linalg.norm(self.history[-1] - self.history[0])) < 8.0
        if self.escape == 0 and len(self.history) == 13 and stuck:
            self.escape = 3
            self.sign = -self.sign
        if self.escape:
            self.escape -= 1
            return np.array([2, 1, turn.index(30.0 * self.sign), 0])
        if float(np.linalg.norm(np.asarray(goal)[:2] - position[:2])) < HUNT_NAVIGATOR_REACH:
            return np.array([2, 1, turn.index(15.0 * self.sign), 0])  # arrived unseen: circle
        wanted = math.degrees(math.atan2(goal[1] - position[1], goal[0] - position[0]))
        offset = (wanted - env.monster_yaw + 180.0) % 360.0 - 180.0
        return np.array([2, 1, _nearest_turn(offset), 0])


def reference_action(env: monster_env.MonsterEnv) -> np.ndarray:
    """The scripted reference: turn to the player, walk up, hold attack."""
    stop = np.array([1, 1, monster_env.MONSTER_TURN_DEGREES.index(0.0), 0])
    client = _client_in_sight(env._hook_obs)
    if client is None:
        return stop
    bearing = math.degrees(math.atan2(client.relative[1], client.relative[0]))
    wanted = (bearing - env.monster_yaw + 180.0) % 360.0 - 180.0
    turn = int(np.argmin([abs(wanted - step) for step in monster_env.MONSTER_TURN_DEGREES]))
    forward = 2 if client.distance > 120.0 else 1
    return np.array([forward, 1, turn, 1])


def run_class(
    classname: str,
    map_name: str,
    checkpoint: str,
    brain: str,
    placement: str = "sight",
    opponent: str = "still",
    task: monster_env.TaskSpec | None = None,
    deaf: bool = False,
) -> dict:
    """One class on one map, played by ``brain``.

    'checkpoint', the scripted 'reference', the stage scripts ('hunt'),
    the map-reading 'navigator' (the hunt gate's hunter), 'random' (uniform
    actions) or 'idle' (never moves, never attacks).
    ``task`` replaces the env's own episode shape (the hunt probe), and
    ``deaf`` silences the monster's hearing (the hunt probe's deaf column).
    """
    try:
        sim.init()
    except sim.SimError as exc:
        if "may only be called once" not in str(exc):
            raise  # pool workers are reused: already initialised
    env_graph = nav.NavEnv(map_name, seed=SEED)
    points = env_graph.points
    env = monster_env.MonsterEnv(
        map_name,
        seed=SEED,
        monster=classname,
        opponent=monster_env.PlayerOpponent(opponent),
        timeout_steps=TIMEOUT_STEPS if task is None else task.timeout_steps,
        min_distance=MIN_DISTANCE if task is None else task.min_distance,
        max_distance=MAX_DISTANCE if task is None else task.max_distance,
        skills=(SKILL,),
        points=points,
        path_distance=env_graph.path_distance,
        links=env_graph.links,
        placement=placement,
        others_passive=True,
        deaf=deaf,
        tasks=(task,) if task is not None else None,
    )
    policy = None
    if brain == "idle":

        def policy(_obs):
            return np.array([1, 1, monster_env.MONSTER_TURN_DEGREES.index(0.0), 0])

    if brain == "script":
        policy = hunt_reference_action

    if brain == "navigator":
        policy = HuntNavigator(env)

    if brain == "random":
        rng = np.random.default_rng(SEED)

        def policy(_obs):
            return np.array([int(rng.integers(n)) for n in monster_env.MONSTER_ACTION_NVEC])

    if brain == "checkpoint":
        import torch

        from .eval_nav import TrainedPolicy  # torch: only when a checkpoint is measured

        torch.set_num_threads(1)  # one class per process: many threads only fight
        policy = TrainedPolicy(Path(checkpoint), SEED)
    # Not every stocked monster has a spot in the band it can see: the fixed
    # task list is long, and the first EPISODES usable tasks are played.
    tasks = monster_env.make_tasks(
        env, (EPISODES if task is None else EPISODES_HUNT) * TASK_POOL, SEED
    )
    episodes_wanted = EPISODES if task is None else EPISODES_HUNT
    usable = kills = damaged = 0
    sight_decisions = facing_decisions = attack_presses = 0
    found_tasks = 0
    first_sights: list[int] = []
    closest: list[float] = []
    for task_seeds in tasks:
        if usable == episodes_wanted:
            break
        try:
            obs = env.set_task(*task_seeds, task=task)
        except RuntimeError:
            continue  # the level has no such start: not a usable task
        if env.placement == "sight" and _client_in_sight(env._hook_obs) is None:
            continue  # the monster cannot see the player from here
        if env.placement == "hidden" and _client_in_sight(env._hook_obs) is not None:
            continue  # the placement leaked: the monster already sees the player
        usable += 1
        found = False
        if hasattr(policy, "reset"):
            policy.reset()
        nearest = float("inf")
        while True:
            client = _client_in_sight(env._hook_obs)
            entity = env._monster_entity()
            if client is not None and client.health > 0 and entity is not None:
                sight_decisions += 1
                if not found:
                    found = True
                    first_sights.append(env.steps)
                bearing = math.degrees(math.atan2(client.relative[1], client.relative[0]))
                if _angle(entity.yaw, bearing) <= FACING_DEGREES:
                    facing_decisions += 1
                nearest = min(nearest, client.distance)
            action = reference_action(env) if policy is None else policy(obs)
            attack_presses += int(action[3])
            result = env.step(action)
            obs = result.obs
            if result.done:
                break
        kills += int(result.success)
        damaged += int(env._first_damage_dealt is not None)
        found_tasks += int(found)
        if math.isfinite(nearest):
            closest.append(nearest)
    return {
        "map": map_name,
        "usable_tasks": usable,
        "kill_rate": kills / usable if usable else 0.0,
        "damage_rate": damaged / usable if usable else 0.0,
        "facing_fraction": facing_decisions / sight_decisions if sight_decisions else 0.0,
        "sight_decisions": sight_decisions,
        "attack_presses": attack_presses,
        "found_rate": found_tasks / usable if usable else 0.0,
        "median_decisions_to_first_sight": (
            float(np.median(first_sights)) if first_sights else None
        ),
        "mean_closest_distance": float(np.mean(closest)) if closest else None,
    }


def idle_control_reasons(idle: dict) -> list[str]:
    """Why the idle control unmeasures a class on a map (RETRAIN_SPEC part
    0E; every probe uses the control): a monster that never moves or attacks
    must all but leave the standing player alone, or the level itself is
    doing the fighting."""
    if idle["kill_rate"] > IDLE_KILL_LIMIT or idle["damage_rate"] > IDLE_DAMAGE_LIMIT:
        return [
            f"unmeasured: a monster that never moves or attacks kills the standing player in "
            f"{idle['kill_rate']:.0%} of tasks and hurts it in {idle['damage_rate']:.0%} "
            f"(need at most {IDLE_KILL_LIMIT:.0%} and {IDLE_DAMAGE_LIMIT:.0%}), so the level "
            f"is doing the fighting on this map"
        ]
    return []


def probe_verdict(reference: dict, idle: dict | None = None) -> list[str]:
    """Why a probe map cannot measure a class; empty when it can.

    The scripted reference must have enough tasks it can start, and must
    kill in them; and the level must not do the fighting by itself.
    """
    reasons = []
    if reference["usable_tasks"] < MIN_USABLE:
        reasons.append(
            f"unmeasured: only {reference['usable_tasks']} tasks start with the player in "
            f"sight (need {MIN_USABLE})"
        )
    if reference["kill_rate"] < REFERENCE_FLOOR:
        reasons.append(
            f"unmeasured: the scripted reference kills in only {reference['kill_rate']:.0%} of "
            f"tasks (need {REFERENCE_FLOOR:.0%}), so the probe says nothing about this class"
        )
    if idle is not None:
        reasons.extend(idle_control_reasons(idle))
    return reasons


def judge_class(policy: dict, reference: dict, idle: dict | None = None) -> list[str]:
    """Why this class fails; empty when it passes.

    ``idle`` is the idle control on the same map (see :func:`probe_verdict`);
    without one, only the map's own limits are checked.
    """
    reasons = probe_verdict(reference, idle)
    if reasons:
        return reasons
    needed = KILL_FRACTION * reference["kill_rate"]
    if policy["kill_rate"] < needed:
        reasons.append(
            f"kills the standing player in {policy['kill_rate']:.0%} of tasks; the reference "
            f"kills in {reference['kill_rate']:.0%}, so at least {needed:.0%} is required"
        )
    if policy["facing_fraction"] < FACING_FRACTION:
        reasons.append(
            f"faces the player on {policy['facing_fraction']:.0%} of the decisions it can see "
            f"it (need {FACING_FRACTION:.0%} within {FACING_DEGREES:.0f} degrees)"
        )
    return reasons


def hunt_row_reasons(script: dict, idle: dict) -> list[str]:
    """Why the hunt probe cannot measure a class on its map: too few tasks
    start with the player hidden, or the level is doing the fighting. The
    gate (script against random) is a property of the whole probe, judged
    over the aggregate by :func:`hunt_gate_reasons`, not of one class."""
    reasons = []
    if script["usable_tasks"] < MIN_USABLE:
        reasons.append(
            f"unmeasured: only {script['usable_tasks']} tasks start with the player "
            f"hidden (need {MIN_USABLE})"
        )
    return reasons + idle_control_reasons(idle)


def hunt_gate_reasons(
    navigator_found: float, random_found: float, script_found: float
) -> list[str]:
    """Why the hunt probe as a whole cannot measure hunting (RETRAIN_SPEC
    Stage 1's gate, over the aggregate of the measured classes): a hunter
    that reads the map must beat random by the gate's edge (the task can be
    done at all), and the script the bars name must not already find the
    player above the ceiling (nothing left for the model to beat)."""
    reasons = []
    if navigator_found - random_found < HUNT_GATE_SCRIPT_EDGE:
        reasons.append(
            f"unmeasured: the navigator's found rate ({navigator_found:.0%}) does not beat "
            f"random's ({random_found:.0%}) by {HUNT_GATE_SCRIPT_EDGE:.0%}, so even a hunter "
            f"that reads the map cannot find the player: the task cannot be done on these maps"
        )
    elif script_found > HUNT_GATE_SCRIPT_CEILING:
        reasons.append(
            f"unmeasured: the script already finds the player in {script_found:.0%} of "
            f"tasks (the ceiling is {HUNT_GATE_SCRIPT_CEILING:.0%}), leaving the model "
            f"nothing to beat"
        )
    return reasons


def judge_hunt(report: dict, classes: list[str]) -> dict[str, list[str]]:
    """The hunt probe's failure reasons per class (RETRAIN_SPEC Stage 1):
    bars H1-H5 over the aggregates, plus the sight probe (H6) which is
    judged as before. A class whose hunt row is missing fails as unmeasured.
    """
    failures: dict[str, list[str]] = {}

    def aggregate(brain: str, field: str) -> float:
        rows = [report["classes"][name]["hunt"][brain] for name in classes]
        return sum(row[field] for row in rows) / max(len(rows), 1)

    for classname in classes:
        row = report.get("classes", {}).get(classname, {}).get("hunt")
        if row is None or "script" not in row:
            failures[classname] = ["not measured on the hunt probe"]
        elif "idle" not in row or "navigator" not in row:
            failures[classname] = [
                "unmeasured: the idle control or the navigator was not played on the hunt probe"
            ]
        else:
            reasons = hunt_row_reasons(row["script"], row["idle"])
            if reasons:
                failures[classname] = reasons
    if failures:
        return failures

    found_script = aggregate("script", "found_rate")
    found_random = aggregate("random", "found_rate")
    found_model = aggregate("checkpoint", "found_rate")
    found_deaf = aggregate("deaf", "found_rate")
    kill_model = aggregate("checkpoint", "kill_rate")
    kill_script = aggregate("script", "kill_rate")

    gate = hunt_gate_reasons(aggregate("navigator", "found_rate"), found_random, found_script)
    if gate:
        failures["hunt"] = gate
        return failures

    if found_model < found_script + HUNT_MODEL_OVER_SCRIPT:
        failures.setdefault("hunt", []).append(
            f"H1: the model finds the player in {found_model:.0%} of tasks; the script "
            f"finds {found_script:.0%}, so {found_script + HUNT_MODEL_OVER_SCRIPT:.0%} is "
            f"required"
        )
    if found_model < found_random + HUNT_MODEL_OVER_RANDOM:
        failures.setdefault("hunt", []).append(
            f"H2: the model finds the player in {found_model:.0%} of tasks; random finds "
            f"{found_random:.0%}, so {found_random + HUNT_MODEL_OVER_RANDOM:.0%} is required"
        )
    for classname in classes:
        found = report["classes"][classname]["hunt"]["checkpoint"]["found_rate"]
        if found < found_script - HUNT_PER_CLASS_SLACK:
            failures.setdefault("hunt", []).append(
                f"H3: {classname} finds the player in {found:.0%} of tasks, under the "
                f"script's {found_script:.0%} minus {HUNT_PER_CLASS_SLACK:.0%}"
            )
    if kill_model < kill_script:
        failures.setdefault("hunt", []).append(
            f"H4: the model kills in {kill_model:.0%} of tasks; the script kills in "
            f"{kill_script:.0%}"
        )
    if found_model - found_deaf < HUNT_DEAF_GAP:
        failures.setdefault("hunt", []).append(
            f"H5: the model finds the player {found_model:.0%} with hearing and "
            f"{found_deaf:.0%} without, under the {HUNT_DEAF_GAP:.0%} gap that shows it "
            f"using what it hears"
        )
    return failures


def _require_stage(report: dict) -> None:
    """Refuse a checkpoint that records no spec stage: it was trained before
    ``docs/RETRAIN_SPEC.md``, and the check's stages do not apply to it."""
    if report.get("stage") is None:
        raise SystemExit(
            "this checkpoint was trained before docs/RETRAIN_SPEC.md: it records no stage, "
            "so the fight check cannot judge it"
        )


def judge(report: dict, classes: list[str]) -> dict[str, list[str]]:
    """Failure reasons per class, for the classes a model must cover."""
    _require_stage(report)
    failures: dict[str, list[str]] = {}
    for classname in classes:
        measured = report.get("classes", {}).get(classname)
        if measured is None:
            failures[classname] = ["not measured"]
            continue
        sight = measured.get("sight", measured)  # v2 reports keep the flat shape
        if "idle" not in sight:
            failures[classname] = ["unmeasured: the idle control was not played on this map"]
            continue
        reasons = judge_class(sight["checkpoint"], sight["reference"], sight["idle"])
        if reasons:
            failures[classname] = reasons
    return failures


def require_passing_report(checkpoint: Path, classes: list[str]) -> None:
    """Raise SystemExit unless ``checkpoint`` has a passing fight check.

    The verdict is recomputed here from the report's numbers with this
    build's thresholds: the report's own ``passed`` field is not trusted.
    """
    path = checkpoint.parent / REPORT_NAME
    command = f"uv run python -m deepquake.fight_check {checkpoint}"
    if not path.is_file():
        raise SystemExit(f"{path} does not exist: this model has not been checked. Run: {command}")
    report = json.loads(path.read_text())
    if report.get("version") != REPORT_VERSION:
        raise SystemExit(f"{path} is from another version of the check. Run: {command}")
    if report.get("checkpoint_sha256") != sha256_file(checkpoint):
        raise SystemExit(f"{path} was made for a different checkpoint file. Run: {command}")
    _require_stage(report)
    failures = judge(report, classes)
    if (report.get("stage") or 0) >= 1:
        hunt_failures = judge_hunt(report, classes)
        if hunt_failures:
            failures = {**failures, **hunt_failures}
    if failures:
        lines = [f"  {name}: {reason}" for name, reasons in failures.items() for reason in reasons]
        raise SystemExit(
            f"{checkpoint} does not pass the fight check and will not be released:\n"
            + "\n".join(lines)
            + "\nThe fix is in the training, not in the check (AGENTS.md, 'Training a model')."
        )


def _bars_table(report: dict, classes: list[str]) -> None:
    print(
        f"{'class':<22} {'map':<6} {'kills: ref':>10} {'random':>7} {'idle':>6} "
        f"{'hurt: idle':>10} {'facing: ref':>11}  verdict"
    )
    for name in classes:
        cell = report["classes"][name]
        sight = cell["sight"]
        ref, rnd, idle = sight["reference"], sight["random"], sight["idle"]
        print(
            f"{name:<22} {cell['map']:<6} {ref['kill_rate']:>10.0%} {rnd['kill_rate']:>7.0%} "
            f"{idle['kill_rate']:>6.0%} {idle['damage_rate']:>10.0%} "
            f"{ref['facing_fraction']:>11.0%}  "
            + ("measurable" if not sight["reasons"] else "UNMEASURABLE")
        )
        if "hunt" in cell:
            hunt = cell["hunt"]
            script, nav_h, rnd_h, idle_h = (
                hunt["script"],
                hunt["navigator"],
                hunt["random"],
                hunt["idle"],
            )
            print(
                f"{'  hunt':<22} {cell['map']:<6} found: script {script['found_rate']:>4.0%} "
                f" navigator {nav_h['found_rate']:>4.0%}"
                f" random {rnd_h['found_rate']:>4.0%} idle {idle_h['found_rate']:>4.0%}"
                f"  kills: script {script['kill_rate']:>4.0%} navigator {nav_h['kill_rate']:>4.0%}"
                f" random {rnd_h['kill_rate']:>4.0%}"
                f"  hurt: idle {idle_h['damage_rate']:>4.0%}  "
                + ("measurable" if not hunt["reasons"] else "UNMEASURABLE")
            )
    for name in classes:
        cell = report["classes"][name]
        for probe in ("sight", "hunt"):
            for reason in cell.get(probe, {}).get("reasons", []):
                print(f"  {name} ({probe}): {reason}")
    gate = report.get("gate")
    if gate:
        print(
            f"hunt gate over {len(gate['classes'])} measured classes: the navigator finds "
            f"the player in {gate['navigator_found']:.0%} of tasks, the script in "
            f"{gate['script_found']:.0%}, random in "
            f"{gate['random_found']:.0%}  " + ("PASSED" if not gate["reasons"] else "FAILED")
        )
        for reason in gate["reasons"]:
            print(f"  gate: {reason}")


def measure_bars(
    stage: int, classes: list[str], jobs: int, maps: dict[str, str] | None = None
) -> dict:
    """The bar brains on every probe up to ``stage``, for each class on its
    first listed map (``maps`` overrides a class's map, for surveying the
    fallbacks): what a checkpoint of that stage will be measured against.
    The sight probe plays the reference, random and idle; the hunt probe
    adds the script and the navigator (the gate's hunter)."""
    hunt = "hunt" in probes_up_to(stage)
    maps = maps or {}

    def probe_map(name: str) -> str:
        return maps.get(name) or CLASS_MAPS[name][0]

    # Each probe's anchor brain plus the two controls: the sight probe is
    # anchored by the reference (the sight script), the hunt probe by the
    # hunt script and the navigator (its gate needs the navigator's edge
    # over random, and its placement check the idle row).
    work = [
        (name, probe, brain)
        for name in classes
        for probe in probes_up_to(stage)
        for brain in (
            ("script", "navigator", "random", "idle")
            if probe == "hunt"
            else ("reference", "random", "idle")
        )
    ]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = {
            (name, probe, brain): pool.submit(
                run_class,
                name,
                probe_map(name),
                "",
                brain,
                task=hunt_task() if probe == "hunt" else None,
            )
            for name, probe, brain in work
        }
        measured = {key: future.result() for key, future in futures.items()}
    cells = {}
    for name in classes:
        reference = measured[(name, "sight", "reference")]
        random = measured[(name, "sight", "random")]
        idle = measured[(name, "sight", "idle")]
        cell = {
            "map": probe_map(name),
            "sight": {
                "reference": reference,
                "random": random,
                "idle": idle,
                "reasons": probe_verdict(reference, idle),
            },
        }
        if hunt:
            script = measured[(name, "hunt", "script")]
            navigator = measured[(name, "hunt", "navigator")]
            hunt_random = measured[(name, "hunt", "random")]
            hunt_idle = measured[(name, "hunt", "idle")]
            reasons = hunt_row_reasons(script, hunt_idle)
            cell["hunt"] = {
                "script": script,
                "navigator": navigator,
                "random": hunt_random,
                "idle": hunt_idle,
                "reasons": reasons,
            }
        cells[name] = cell
    gate = None
    if hunt:
        # "Aggregate" is the mean over the measured classes (RETRAIN_SPEC).
        measured_classes = [name for name in classes if not cells[name]["hunt"]["reasons"]]
        count = max(len(measured_classes), 1)

        def mean(brain: str, field: str) -> float:
            return sum(cells[name]["hunt"][brain][field] for name in measured_classes) / count

        script_found = mean("script", "found_rate")
        random_found = mean("random", "found_rate")
        gate = {
            "classes": measured_classes,
            "navigator_found": mean("navigator", "found_rate"),
            "script_found": script_found,
            "random_found": random_found,
            "reasons": hunt_gate_reasons(
                mean("navigator", "found_rate"), random_found, script_found
            ),
        }
    return {
        "version": REPORT_VERSION,
        "stage": stage,
        "probes": list(probes_up_to(stage)),
        "gate": gate,
        "thresholds": {
            "reference_floor": REFERENCE_FLOOR,
            "idle_kill_limit": IDLE_KILL_LIMIT,
            "idle_damage_limit": IDLE_DAMAGE_LIMIT,
            "episodes": EPISODES,
            "episodes_hunt": EPISODES_HUNT,
            "min_usable": MIN_USABLE,
            "skill": SKILL,
            "seed": SEED,
        },
        "classes": cells,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("checkpoint", type=Path, nargs="?")
    parser.add_argument("--jobs", type=int, default=6, help="classes measured in parallel")
    parser.add_argument(
        "--bars",
        type=int,
        metavar="STAGE",
        help="measure only the reference, random and idle brains on the probes up to "
        "STAGE, with no checkpoint, and write runs/fight_bars/stage<STAGE>.json",
    )
    parser.add_argument(
        "--classes", nargs="+", metavar="NAME", help="with --bars: the classes to measure"
    )
    parser.add_argument(
        "--map",
        nargs="+",
        metavar="CLASS=MAP",
        help="with --bars: measure a class on this map instead of its first "
        "listed one, to survey a fallback",
    )
    args = parser.parse_args()
    if args.bars is None and args.checkpoint is None:
        parser.error("give a checkpoint, or --bars STAGE")
    if args.bars is not None and args.checkpoint is not None:
        parser.error("--bars takes no checkpoint")
    if args.bars is None and args.classes:
        parser.error("--classes goes with --bars")
    if args.bars is not None and not 0 <= args.bars <= max(PROBES):
        parser.error(f"--bars {args.bars}: no stage of the spec adds a probe there yet")

    if args.bars is not None:
        classes = args.classes or list(CLASS_MAPS)
        unknown = [name for name in classes if name not in CLASS_MAPS]
        if unknown:
            raise SystemExit(f"no probe map is listed for {unknown}: add it to CLASS_MAPS")
        maps = {}
        for entry in args.map or []:
            name, _, map_name = entry.partition("=")
            if name not in CLASS_MAPS or not map_name:
                raise SystemExit(f"--map {entry}: expected CLASS=MAP with a listed class")
            maps[name] = map_name
        report = measure_bars(args.bars, classes, args.jobs, maps)
        _bars_table(report, classes)
        out_path = Path("runs/fight_bars") / f"stage{args.bars}.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n")
        print(f"wrote {out_path}")
        unmeasured = [
            name
            for name in classes
            if any(
                report["classes"][name].get(probe, {}).get("reasons") for probe in ("sight", "hunt")
            )
        ]
        if unmeasured:
            print("UNMEASURABLE on the listed map: " + ", ".join(unmeasured))
        elif gate_failed := bool(report["gate"] and report["gate"]["reasons"]):
            print("The gate fails: the probe cannot measure hunting (see above).")
        else:
            print("Every class measurable on its listed map.")
        raise SystemExit(1 if unmeasured or gate_failed else 0)

    from . import ppo  # torch

    _, checkpoint = ppo.load_model(args.checkpoint)
    # Refused before anything is measured: the check's stages mean nothing
    # for a checkpoint trained before the spec.
    _require_stage({"stage": checkpoint.get("stage")})
    classes = list(checkpoint.get("monsters") or ["monster_army"])
    unknown = [name for name in classes if name not in CLASS_MAPS]
    if unknown:
        raise SystemExit(f"no probe map is listed for {unknown}: add it to CLASS_MAPS")

    stage = checkpoint.get("stage") or 0
    hunt = stage >= 1 and "hunt" in probes_up_to(stage)
    # The sight probe's brains, then the hunt probe's: distinct measurement
    # keys, because the same brain plays two different episode shapes.
    work = []
    for name in classes:
        work += [(name, "sight", brain) for brain in ("reference", "random", "idle", "checkpoint")]
        if hunt:
            work += [
                (name, "hunt", brain)
                for brain in ("script", "navigator", "random", "idle", "checkpoint", "deaf")
            ]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = {
            (name, probe, brain): pool.submit(
                run_class,
                name,
                CLASS_MAPS[name][0],
                str(args.checkpoint),
                brain,
                task=hunt_task() if probe == "hunt" else None,
                deaf=brain == "deaf",
            )
            for name, probe, brain in work
        }
        measured = {key: future.result() for key, future in futures.items()}

    report = {
        "version": REPORT_VERSION,
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "stage": checkpoint.get("stage"),
        "thresholds": {
            "reference_floor": REFERENCE_FLOOR,
            "kill_fraction": KILL_FRACTION,
            "facing_degrees": FACING_DEGREES,
            "facing_fraction": FACING_FRACTION,
            "idle_kill_limit": IDLE_KILL_LIMIT,
            "idle_damage_limit": IDLE_DAMAGE_LIMIT,
            "episodes": EPISODES,
            "episodes_hunt": EPISODES_HUNT,
            "skill": SKILL,
            "seed": SEED,
        },
        "classes": {
            name: {
                "map": CLASS_MAPS[name][0],
                "probe_map": probe_split(CLASS_MAPS[name][0], checkpoint),
                "sight": {
                    "checkpoint": measured[(name, "sight", "checkpoint")],
                    "reference": measured[(name, "sight", "reference")],
                    "random": measured[(name, "sight", "random")],
                    "idle": measured[(name, "sight", "idle")],
                },
                **(
                    {
                        "hunt": {
                            "checkpoint": measured[(name, "hunt", "checkpoint")],
                            "script": measured[(name, "hunt", "script")],
                            "navigator": measured[(name, "hunt", "navigator")],
                            "random": measured[(name, "hunt", "random")],
                            "idle": measured[(name, "hunt", "idle")],
                            "deaf": measured[(name, "hunt", "deaf")],
                        }
                    }
                    if hunt
                    else {}
                ),
            }
            for name in classes
        },
    }
    failures = judge(report, classes)
    if hunt:
        hunt_failures = judge_hunt(report, classes)
        if hunt_failures:
            failures = {**failures, **hunt_failures}
    report["failures"] = failures
    report["passed"] = not failures

    print(
        f"{'class':<22} {'kills':>7} {'reference':>10} {'random':>7} {'idle':>6} "
        f"{'facing':>8} {'reference':>10} {'random':>7}  verdict"
    )
    for name in classes:
        sight = report["classes"][name]["sight"]
        mine, ref, rnd, idle = (
            sight["checkpoint"],
            sight["reference"],
            sight["random"],
            sight["idle"],
        )
        print(
            f"{name:<22} {mine['kill_rate']:>7.0%} {ref['kill_rate']:>10.0%} "
            f"{rnd['kill_rate']:>7.0%} {idle['kill_rate']:>6.0%} {mine['facing_fraction']:>8.0%} "
            f"{ref['facing_fraction']:>10.0%} {rnd['facing_fraction']:>7.0%}  "
            + ("FAIL" if name in failures else "pass")
        )
        if hunt and "hunt" in report["classes"][name]:
            hunt = report["classes"][name]["hunt"]
            found = {
                brain: hunt[brain]["found_rate"]
                for brain in ("checkpoint", "script", "random", "deaf")
            }
            print(
                f"{'  hunt found':<22} {found['checkpoint']:>7.0%} {found['script']:>10.0%} "
                f"{found['random']:>7.0%} {'':>6} {'':>8} {'':>10} {'':>7}"
            )
            medians = [
                hunt[brain]["median_decisions_to_first_sight"] for brain in ("checkpoint", "script")
            ]
            print(
                f"{'  hunt first sight':<22} "
                f"median: model {medians[0]}, script {medians[1]} (decisions, found tasks)"
            )
    print(
        f"stage {report['stage']}; probe maps: "
        + ", ".join(
            f"{name} {report['classes'][name]['map']} ({report['classes'][name]['probe_map']})"
            for name in classes
        )
    )
    print(
        "The random column is random button presses in the same body. A model whose "
        "numbers match it has learned nothing this probe can see."
    )
    for name, reasons in failures.items():
        for reason in reasons:
            print(f"  {name}: {reason}")
    out_path = args.checkpoint.parent / REPORT_NAME
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {out_path}")
    print("PASSED" if report["passed"] else "FAILED: this model must not be released")
    raise SystemExit(0 if report["passed"] else 1)
    print(
        f"stage {report['stage']}; probe maps: "
        + ", ".join(
            f"{name} {report['classes'][name]['map']} ({report['classes'][name]['probe_map']})"
            for name in classes
        )
    )
    print(
        "The random column is random button presses in the same body. A model whose "
        "numbers match it has learned nothing this probe can see."
    )
    for name, reasons in failures.items():
        for reason in reasons:
            print(f"  {name}: {reason}")
    out_path = args.checkpoint.parent / REPORT_NAME
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {out_path}")
    print("PASSED" if report["passed"] else "FAILED: this model must not be released")
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
