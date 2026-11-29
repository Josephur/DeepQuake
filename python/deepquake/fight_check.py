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
    camper holding the ground, one minute to find and kill it."""
    return monster_env.TaskSpec(
        name="hunt",
        weight=1.0,
        placement="hidden",
        min_distance=HUNT_MIN_DISTANCE,
        max_distance=HUNT_MAX_DISTANCE,
        timeout_steps=HUNT_TIMEOUT_STEPS,
        opponents=("camper",),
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


class HuntScript:
    """The stage-1 scripted hunt (RETRAIN_SPEC Stage 1) as a policy object.

    Like the sight probe's reference it reads simulator state - it is the
    bar a model is measured against, not a competitor with fair senses -
    while the model itself stays observation-only. It hears through the
    hook's heard-noise record, then walks the map's graph route toward the
    noise. The first cut chased the noise's straight-line direction and slid
    at walls; a random wanderer found the hidden player more often on every
    one of the twenty measured class-map pairs, which is exactly what the
    gate exists to make impossible.
    """

    def __init__(
        self, env: monster_env.MonsterEnv, links: set[tuple[int, int]] | None = None
    ) -> None:
        self.env = env
        self.slide = 0
        self._adj: dict[int, list[int]] = {}
        self._parents: dict[int, dict[int, int]] = {}
        pairs = links or set()
        # One-way links are drop-downs: the explorer fell, and the engine
        # refuses to walk a monster off a ledge that tall, so the route
        # uses only links walkable in both directions.
        for a, b in pairs:
            if (b, a) in pairs:
                self._adj.setdefault(int(a), []).append(int(b))
                self._adj.setdefault(int(b), []).append(int(a))

    def reset(self) -> None:
        self.slide = 0

    def _next_hop(self, k: int, j: int) -> int | None:
        """The first step of the walked route from node k to node j, over
        the graph's links, or None when they do not connect."""
        parents = self._parents.get(k)
        if parents is None:
            parents = {k: k}
            frontier = [k]
            while frontier:
                next_frontier = []
                for node in frontier:
                    for out in self._adj.get(node, ()):
                        if out not in parents:
                            parents[out] = node
                            next_frontier.append(out)
                frontier = next_frontier
            self._parents[k] = parents
        if j not in parents or j == k:
            return None
        node = j
        while parents[node] != k:
            node = parents[node]
        return node

    def _route_target(self, monster_pos, target) -> np.ndarray:
        """The next place to walk toward: onto the graph, along its walked
        links one hop at a time, then straight at the target once close."""
        points = self.env.points
        walk = self.env.path_distance
        if points is None or walk is None:
            return np.asarray(target, dtype=np.float32)  # no graph: beeline
        monster_arr = np.asarray(monster_pos, dtype=np.float32)
        target_arr = np.asarray(target, dtype=np.float32)
        flat = math.hypot(target[0] - monster_pos[0], target[1] - monster_pos[1])
        if flat < 128.0 and abs(target[2] - monster_pos[2]) < 64.0:
            return target_arr  # close enough to beeline
        k = int(np.argmin(np.linalg.norm(points - monster_arr, axis=1)))
        j = int(np.argmin(np.linalg.norm(points - target_arr, axis=1)))
        if float(np.linalg.norm(points[k] - monster_arr)) > 24.0:
            return points[k]  # get onto the node before hopping along it
        hop = self._next_hop(k, j)
        if hop is None:
            return points[j]  # no walked route: head for the target's point
        return points[hop]

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        def turn_toward(forward: float, left: float) -> int:
            wanted = math.degrees(math.atan2(left, forward))
            return int(np.argmin([abs(wanted - step) for step in monster_env.MONSTER_TURN_DEGREES]))

        base = 2 * len(nav.RAY_PITCHES) * nav.RAY_YAWS
        env = self.env
        hook = env._hook_obs
        client = _client_in_sight(hook)
        entity = env._monster_entity()
        if client is not None and entity is not None:
            # The enemy is in sight: charge and attack, like the sight probe.
            bearing = math.degrees(math.atan2(client.relative[1], client.relative[0]))
            wanted = (bearing - env.monster_yaw + 180.0) % 360.0 - 180.0
            turn = int(np.argmin([abs(wanted - step) for step in monster_env.MONSTER_TURN_DEGREES]))
            forward = 2 if client.distance > 120.0 else 1
            return np.array([forward, 1, turn, 1])
        target = None
        if hook is not None and getattr(hook, "heard_relative", None) is not None:
            target = tuple(np.asarray(entity.origin) + np.asarray(hook.heard_relative))
        elif obs[base + 18] == 1 and env.observer._last_seen is not None:
            target = env.observer._last_seen
        if target is None:
            self.slide = 0
            return np.array([1, 1, 3, 0])
        goal = self._route_target(entity.origin, target)
        forward_x, forward_y = goal[0] - entity.origin[0], goal[1] - entity.origin[1]
        wall = obs[0] < 0.1  # a wall within 77 units straight ahead
        if wall:
            self.slide = 10  # keep sliding for ten decisions before re-beelining
        elif self.slide > 0:
            self.slide -= 1
        if self.slide > 0:
            return np.array([2, 1, 6, 0])  # slide around the wall, one direction
        wanted = math.degrees(math.atan2(forward_y, forward_x))
        offset = (wanted - env.monster_yaw + 180.0) % 360.0 - 180.0
        turn = int(np.argmin([abs(offset - step) for step in monster_env.MONSTER_TURN_DEGREES]))
        return np.array([2, 1, turn, 0])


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
    'random' (uniform actions) or 'idle' (never moves, never attacks).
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
        policy = HuntScript(env, env_graph.links)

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
    if idle is not None and (
        idle["kill_rate"] > IDLE_KILL_LIMIT or idle["damage_rate"] > IDLE_DAMAGE_LIMIT
    ):
        reasons.append(
            f"unmeasured: a monster that never moves or attacks kills the standing player in "
            f"{idle['kill_rate']:.0%} of tasks and hurts it in {idle['damage_rate']:.0%} "
            f"(need at most {IDLE_KILL_LIMIT:.0%} and {IDLE_DAMAGE_LIMIT:.0%}), so the level "
            f"is doing the fighting on this map"
        )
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


def hunt_gate_reasons(script_found: float, random_found: float) -> list[str]:
    """Why the hunt probe cannot judge a class here; empty when it can. The
    script must beat random by the gate's edge (the probe says something
    about hunting) and must not already find the player above the ceiling
    (nothing left to beat)."""
    reasons = []
    if script_found - random_found < HUNT_GATE_SCRIPT_EDGE:
        reasons.append(
            f"unmeasured: the script's found rate ({script_found:.0%}) does not beat "
            f"random's ({random_found:.0%}) by {HUNT_GATE_SCRIPT_EDGE:.0%}, so the probe "
            f"says nothing about hunting"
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
        measured = report.get("classes", {}).get(classname, {})
        if "hunt" not in measured:
            failures[classname] = ["not measured on the hunt probe"]
    if failures:
        return failures

    found_script = aggregate("script", "found_rate")
    found_random = aggregate("random", "found_rate")
    found_model = aggregate("checkpoint", "found_rate")
    found_deaf = aggregate("deaf", "found_rate")
    kill_model = aggregate("checkpoint", "kill_rate")
    kill_script = aggregate("script", "kill_rate")

    gate = hunt_gate_reasons(found_script, found_random)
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
            script, hunt_idle = hunt["script"], hunt["idle"]
            print(
                f"{'  hunt':<22} {cell['map']:<6} {script['kill_rate']:>10.0%} "
                f"{hunt['random']['kill_rate']:>7.0%} {hunt_idle['kill_rate']:>6.0%} "
                f"{hunt_idle['damage_rate']:>10.0%} {'':>11}  "
                + ("measurable" if not hunt["reasons"] else "UNMEASURABLE")
            )
    for name in classes:
        cell = report["classes"][name]
        for probe in ("sight", "hunt"):
            for reason in cell.get(probe, {}).get("reasons", []):
                print(f"  {name} ({probe}): {reason}")


def measure_bars(
    stage: int, classes: list[str], jobs: int, maps: dict[str, str] | None = None
) -> dict:
    """The bar brains on every probe up to ``stage``, for each class on its
    first listed map (``maps`` overrides a class's map, for surveying the
    fallbacks): what a checkpoint of that stage will be measured against.
    The sight probe plays the reference, random and idle; the hunt probe
    adds the script."""
    hunt = "hunt" in probes_up_to(stage)
    maps = maps or {}

    def probe_map(name: str) -> str:
        return maps.get(name) or CLASS_MAPS[name][0]

    # Each probe's anchor brain plus the two controls: the sight probe is
    # anchored by the reference (the sight script), the hunt probe by the
    # hunt script (whose gate also needs the random row, and whose
    # placement check needs the idle one).
    work = [
        (name, probe, brain)
        for name in classes
        for probe in probes_up_to(stage)
        for brain in (
            ("script", "random", "idle") if probe == "hunt" else ("reference", "random", "idle")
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
            hunt_random = measured[(name, "hunt", "random")]
            hunt_idle = measured[(name, "hunt", "idle")]
            reasons = hunt_gate_reasons(script["found_rate"], hunt_random["found_rate"])
            if hunt_idle["found_rate"] > 0.0:
                reasons.append(
                    f"unmeasured: a monster that never moves or attacks finds the hidden "
                    f"player in {hunt_idle['found_rate']:.0%} of tasks, so the placement "
                    f"does not hide"
                )
            cell["hunt"] = {
                "script": script,
                "random": hunt_random,
                "idle": hunt_idle,
                "reasons": reasons,
            }
        cells[name] = cell
    return {
        "version": REPORT_VERSION,
        "stage": stage,
        "probes": list(probes_up_to(stage)),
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
        print(
            "Every class measurable on its listed map."
            if not unmeasured
            else "UNMEASURABLE on the listed map: " + ", ".join(unmeasured)
        )
        raise SystemExit(0 if not unmeasured else 1)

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
                for brain in ("script", "random", "idle", "checkpoint", "deaf")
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
