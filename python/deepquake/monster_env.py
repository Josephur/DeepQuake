"""The monster-side combat environment (#35): a hooked monster against a player.

Roles inverted from :mod:`combat`: the policy under training drives the
*monster* through the brain hook, and the environment drives the *player*
opponent (random, the scripted shooter, or a trained player checkpoint —
#38's policy at parity level, per the maintainer's decision there). The
env contract is exactly :class:`combat.CombatEnv`'s, so
:class:`deepquake.vec.ProcVecEnv`, :class:`deepquake.ppo.RolloutActor` and
PPO work unmodified.

Which body the policy wears is a per-episode choice (#48): ``monsters``
lists every class a shared model should learn, sampled in :meth:`reset`,
while a single ``monster`` pins one class for evaluation and for the
single-type runs of #35.

The brain hook fires every tick, but decisions are made every
:data:`nav.FRAME_SKIP` ticks, aligned with the player's decision rate: the
env holds one discrete monster decision across the block and the hook
callback returns it every tick, caching the freshest hook report for the
next observation. During QuakeC attack and pain sequences no think fires,
so a decision may read a report a few ticks (or, mid-sequence, moments)
old — the memory channels of the observation exist for exactly that.

Fresh map loads clear the hook nomination, so every episode re-nominates.
Skill scales the engine's handicaps (reaction delay, aim error; #34) via
``load_map(skill=...)`` and is also an observation input (#33); both sides
of a task always agree on it. Reward is #32's sparse terminal (+1 the
player dies, -1 the monster dies, 0 timeout), or the retrain spec's staged
reward (``reward="staged"``, part 1-code): a per-decision sum of
coefficient x term from the config's ``[reward_terms]`` — kill, death,
damage dealt minus taken, approach measured on the walk graph, and the
later stages' hidden-hurt, exposed-cooling and flanking terms. A player
killed by any monster counts — the other stock monsters on a map are part
of the task, for the trained and the stock brain alike.

Training episodes are drawn from **tasks** (:class:`TaskSpec`): a run's
config lists them with weights, and each episode picks one, then one of
the task's opponents. Hearing settings are sampled per episode too
(:class:`HearingSampling`), or pinned for probes (``deaf=True``).

Observation (monster side, length :data:`monster_obs.MONSTER_OBS_DIM`): see
:mod:`deepquake.monster`. Action (4 integers, :data:`MONSTER_ACTION_NVEC`):
forward {back, stop, ahead} and strafe {left, none, right} at the
monster's speed (:data:`MONSTER_SPEED` commanded — the hook caps what
actually moves at the class's own walk or run speed, read from its
QuakeC states: walking until the monster has an enemy, running after;
#61), turn by this many degrees over the decision, from the facing the
hook reports (RETRAIN_SPEC part 0A: the turn is spread over the
decision's ticks, each measured from the facing the hook reports then,
so a turn QuakeC's attack made is kept), and attack, which starts
the real QuakeC attack sequence when the player is visible and the
QuakeC cooldown has expired.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import combat, nav, sim
from . import monster as monster_obs

MONSTER_ACTION_NVEC = (3, 3, 7, 2)
MONSTER_TURN_DEGREES = combat.TURN_DEGREES
#: sv_move.c's STEPSIZE: the tallest step a walking monster climbs in one
#: move, and the deepest it descends. A move that would drop further is
#: refused ("walked off an edge"), and a refused move does not slide: the
#: monster stands still. So a monster never leaves the floor it is on.
MONSTER_STEP = 18.0
#: How far from its own walk-graph point a monster may stand for that point
#: to count as its own: the map places monsters by walls and edges, where
#: the exploring walks left no point nearby (the spec's ``path`` uses the
#: same 128).
MONSTER_OWN_POINT_RANGE = 128.0
#: How far an exploding crate's blast reaches. QuakeC's ``barrel_explode``
#: calls ``T_RadiusDamage(self, self, 160, world)``, whose ``findradius``
#: (combat.qc:236) gathers only the entities whose box centre is within
#: ``damage + 40`` = 200 units of the crate; the ``160 - 0.5 * distance``
#: formula inside would fall to zero at 320, but nothing that far is ever
#: looked at. The margin covers the difference between the crate's origin
#: and its box centre, and between the player's origin and its own.
CRATE_BLAST_REACH = 200.0 + 24.0
MONSTER_SPEED = nav.RUN_SPEED
DEFAULT_STYLE = (0.5, 0.5, 0.5)
#: The retrain spec's staged reward terms (part 1-code and the later
#: stages' additions): a config's ``[reward_terms]`` names these with their
#: coefficients. ``exposed_cooling`` counts only on tasks named ``cover``.
STAGED_TERMS = ("kill", "death", "damage", "approach", "hidden_hurt", "exposed_cooling", "flank")
#: The player action that does nothing: no move, no turn, no jump, no fire.
STILL_ACTION = np.array(
    [1, 1, combat.TURN_DEGREES.index(0.0), 0, 0, combat.PITCH_DEGREES.index(0.0)]
)


@dataclass(frozen=True)
class PlayerOpponent:
    """Who plays the player side: ``random``, ``shooter``, ``trained`` or ``still``.

    ``still`` stands where it was put and does nothing: the harmless target
    of the fight check (#65).

    A ``trained`` opponent loads a player checkpoint (#38) and must be
    given its file path; it is a fixed, frozen sparring partner.
    """

    kind: str
    checkpoint: str | None = None

    def build(self, seed: int) -> _Opponent:
        if self.kind == "trained" and not self.checkpoint:
            raise ValueError("a trained opponent needs a checkpoint path")
        if self.kind not in OPPONENT_KINDS:
            raise ValueError(f"unknown opponent kind {self.kind!r}")
        return _Opponent(self, seed)


#: The opponent kinds a task may name. ``trained`` is built only through
#: the constructor's own opponent (it needs a checkpoint path); the retrain
#: spec's tasks never name it (AGENTS.md: wins against it are not evidence).
OPPONENT_KINDS = (
    "random",
    "shooter",
    "trained",
    "still",
    "camper",
    "noisy_shooter",
    "turret",
    "watcher",
)


class _Opponent:
    """One player opponent inside one environment process."""

    def __init__(self, spec: PlayerOpponent, seed: int):
        self.spec = spec
        self.rng = np.random.default_rng(seed)
        self._trained: Callable[[np.ndarray], np.ndarray] | None = None
        if spec.kind == "trained":
            from .eval_nav import TrainedPolicy  # torch: only in training/eval processes

            self._trained = TrainedPolicy(Path(spec.checkpoint), seed)
        # The scheduled shooters (retrain spec part 1-code): fire once at
        # decision 12, then every N decisions, N drawn per episode.
        self._next_fire = 12
        self._fire_interval = 48

    def reset(self) -> None:
        if self._trained is not None:
            self._trained.reset()
        if self.spec.kind in ("camper", "noisy_shooter", "watcher"):
            self._next_fire = 12
            self._fire_interval = int(self.rng.integers(36, 61))

    def _scheduled_fire(self, steps: int) -> bool:
        """One shot at decision 12, then every N decisions; advances the
        schedule whether or not the caller uses the shot."""
        due = steps == self._next_fire
        if due:
            self._next_fire += self._fire_interval
        return due

    def act(
        self,
        state: sim.PlayerState,
        enemy: sim.Entity,
        distances,
        kinds,
        steps: int,
        timeout_steps: int,
    ) -> np.ndarray:
        visible = enemy.health > 0 and combat.visible_from(state, enemy, distances)
        obs = combat.player_observation(
            state, enemy, visible, distances, kinds, steps, timeout_steps
        )
        if self.spec.kind == "still":
            return STILL_ACTION
        if self.spec.kind == "random":
            return np.array([int(self.rng.integers(n)) for n in combat.ACTION_NVEC])
        if self.spec.kind == "camper":
            # Spec: never moves or turns; fires one shot at decision 12 and
            # then every N decisions; otherwise STILL_ACTION.
            action = STILL_ACTION.copy()
            action[4] = int(self._scheduled_fire(steps))
            return action
        if self.spec.kind in ("shooter", "noisy_shooter"):
            action = combat.shooter_policy(obs)
            if self.spec.kind == "noisy_shooter" and not visible and self._scheduled_fire(steps):
                action = action.copy()
                action[4] = 1  # a shot into the dark, on the camper's schedule
            return action
        if self.spec.kind in ("turret", "watcher"):
            if not visible:
                # Holds its facing; the watcher fires exactly one shot, at
                # decision 12.
                fire = int(self.spec.kind == "watcher" and steps == 12)
                return np.array([1, 1, combat.TURN_DEGREES.index(0.0), 0, fire, 1])
            # Turns and fires exactly as shooter_policy does, with forward
            # and strafe held at 1 (none).
            action = combat.shooter_policy(obs).copy()
            action[0] = 1
            action[1] = 1
            return action
        return self._trained(obs)


@dataclass
class _Held:
    """The monster decision the hook returns on every tick of a block.

    ``turn`` is degrees for the whole decision: the hook adds a sixth of it
    to the facing it reports each tick (RETRAIN_SPEC part 0A), so a turn a
    QuakeC attack made is kept instead of being turned back.
    """

    turn: float
    forward: float
    side: float
    attack: bool


@dataclass(frozen=True)
class TaskSpec:
    """One kind of training episode (RETRAIN_SPEC, "Machinery shared by
    Stages 1-5"): a config's ``[tasks]`` entries are these.

    ``start_health`` is ``[lo, hi]``: the monster's health is set to a
    fraction of its own drawn uniformly from that range at episode start;
    ``[1.0, 1.0]`` leaves it untouched. ``opponents`` names the player
    kinds; one is drawn uniformly per episode. ``classes`` optionally
    limits the classes the task may be drawn for. ``monster_reachable``
    keeps only the player starts the driven monster can walk to (see
    :func:`monster_walkable_links`): a monster neither steps off a ledge nor
    opens a door, so on a map of several floors most hidden spots are beyond
    it, whatever the brain.
    """

    name: str
    weight: float = 1.0
    placement: str = "hidden"
    min_distance: float = 200.0
    max_distance: float = 600.0
    timeout_steps: int = 600
    opponents: tuple[str, ...] = ("shooter",)
    start_health: tuple[float, float] = (1.0, 1.0)
    armed: bool = False
    classes: tuple[str, ...] | None = None
    monster_reachable: bool = False

    def __post_init__(self):
        if not self.name:
            raise ValueError("a task needs a name")
        if self.weight <= 0.0:
            raise ValueError(f"{self.name}: weight must be above 0, got {self.weight!r}")
        if self.placement not in ("hidden", "sight"):
            raise ValueError(f"{self.name}: placement must be 'hidden' or 'sight'")
        if not 0.0 < self.min_distance <= self.max_distance:
            raise ValueError(
                f"{self.name}: min_distance/max_distance must satisfy "
                f"0 < min <= max, got {self.min_distance}/{self.max_distance}"
            )
        if self.timeout_steps <= 0:
            raise ValueError(f"{self.name}: timeout_steps must be above 0")
        if not self.opponents or any(
            kind not in OPPONENT_KINDS or kind == "trained" for kind in self.opponents
        ):
            raise ValueError(
                f"{self.name}: opponents must be non-empty task kinds "
                f"without 'trained', got {self.opponents!r}"
            )
        lo, hi = self.start_health
        if not 0.0 < lo <= hi <= 1.0:
            raise ValueError(
                f"{self.name}: start_health must be 0 < lo <= hi <= 1, got {self.start_health!r}"
            )


def monster_walkable_links(
    points: np.ndarray,
    links: set[tuple[int, int]],
    door_boxes: Sequence[tuple[tuple[float, float, float], tuple[float, float, float]]],
) -> set[tuple[int, int]]:
    """The walk graph's links the driven monster can take.

    The walk graph is the player's: its links were walked by a body that
    steps off ledges and opens doors by touching them. A monster under the
    hook does neither, a flyer as little as a walker: ``SV_movestep`` refuses
    a drop deeper than :data:`MONSTER_STEP`, ``door_touch`` answers the
    player only, and no driven body changes height (the hook's wish is
    horizontal, as the engine's own ``SV_StepDirection`` is). Keep a link
    when its ends differ in height by at most a step and the straight way
    from one to the other, hull and all, crosses no door brush as the level
    starts. ``door_boxes`` are those doors' bounds then.
    """
    walkable: set[tuple[int, int]] = set()
    for a, b in links:
        first, second = np.asarray(points[a], dtype=float), np.asarray(points[b], dtype=float)
        if abs(first[2] - second[2]) > MONSTER_STEP:
            continue
        if any(_segment_meets_box(first, second, lo, hi) for lo, hi in door_boxes):
            continue
        walkable.add((int(a), int(b)))
    return walkable


def _level_ray_reaches(player: sim.PlayerState, point, distances) -> bool:
    """Whether a level ray from the player's eye along ``point``'s bearing
    gets at least as far as ``point``.

    ``distances`` is a ray fan's distance array, row 0 being the level row
    (``nav.RAY_PITCHES[0] == 0.0``); the reading is :func:`combat.visible_from`'s,
    so a crate counts as reachable when the column along its bearing is not
    blocked short of it.
    """
    dx = float(point[0]) - player.origin[0]
    dy = float(point[1]) - player.origin[1]
    distance = math.hypot(dx, dy)
    if distance > nav.RAY_DISTANCE:
        return False
    bearing = math.degrees(math.atan2(dy, dx)) % 360.0
    view = player.view_angles[1] % 360.0
    column = int(round(((bearing - view) % 360.0) / (360.0 / nav.RAY_YAWS))) % nav.RAY_YAWS
    return float(distances[0, column]) * nav.RAY_DISTANCE >= distance - 48.0


def crate_in_blast_reach(distances=None) -> bool:
    """Whether an exploding crate could hurt the player where it stands.

    A camper fires its first shot blind and level, the way its start happens
    to face, and one pellet sets a crate off (``misc_explobox`` takes damage
    and dies at 20 health). The blast then needs both things QuakeC asks
    for: the player's box centre within :data:`CRATE_BLAST_REACH` of the
    crate (``T_RadiusDamage``'s ``findradius``), and ``CanDamage``'s
    unobstructed line from the crate to the player — which a crate the
    player can see satisfies. So a crate behind a wall, or out of the
    blast's reach, is no hazard and no start is refused for it (#78).

    ``distances`` is a ray fan already cast from the player's eye; without
    one the fan is cast here.
    """
    player = sim.player()
    if distances is None:
        distances = sim.ray_fan(nav.RAY_PITCHES, nav.RAY_YAWS, nav.RAY_DISTANCE)[0]
    here = np.asarray(player.origin, dtype=float)
    for crate in sim.entities():
        if not crate.classname.startswith("misc_explobox"):
            continue
        origin = np.asarray(crate.origin, dtype=float)
        if float(np.linalg.norm(origin - here)) > CRATE_BLAST_REACH:
            continue
        # The box is 64 tall and stands on its origin, so the level ray the
        # camper fires meets its side; test its foot and its middle.
        if any(_level_ray_reaches(player, origin + rise, distances) for rise in (0.0, 32.0)):
            return True
    return False


#: Raised for a hidden start that is not hidden: the monster sees the player
#: at its first thought.
PLACEMENT_LEAK = "the placement leaked: the monster sees the player at its first thought"


def sees_the_player(hook: sim.HookObservation | None) -> bool:
    """Whether the engine's own sight report lists the live player.

    The placement's sight test is a level ray from the player's eyes toward
    the monster (``combat.visible_from``); the engine's is the monster's own,
    from its eyes. Where they disagree the engine is right, and a start the
    placement calls hidden is one the monster already sees.
    """
    if hook is None:
        return False
    return any(seen.flags & sim.FL_CLIENT and seen.health > 0 for seen in hook.visible)


def _segment_meets_box(a, b, lo, hi) -> bool:
    """Whether the straight way from ``a`` to ``b`` (feet on the points)
    touches the box, grown by a standing hull: 16 aside each way, 24 below
    and 32 above the feet (defs.qc's VEC_HULL_MIN and VEC_HULL_MAX)."""
    lower = np.array([lo[0] - 16.0, lo[1] - 16.0, lo[2] - 24.0])
    upper = np.array([hi[0] + 16.0, hi[1] + 16.0, hi[2] + 32.0])
    direction = b - a
    enter, leave = 0.0, 1.0
    for axis in range(3):
        if abs(direction[axis]) < 1e-9:
            if a[axis] < lower[axis] or a[axis] > upper[axis]:
                return False
            continue
        first, second = (
            (lower[axis] - a[axis]) / direction[axis],
            (upper[axis] - a[axis]) / direction[axis],
        )
        if first > second:
            first, second = second, first
        enter, leave = max(enter, first), min(leave, second)
        if enter > leave:
            return False
    return True


def walk_routes(
    points: np.ndarray, links: set[tuple[int, int]], source: int
) -> dict[int, tuple[float, int]]:
    """Dijkstra over ``links`` from the graph point ``source``: every point
    it reaches, with its walking distance and the point before it."""
    best: dict[int, tuple[float, int]] = {source: (0.0, source)}
    frontier = [(0.0, source)]
    neighbours: dict[int, list[int]] = {}
    for a, b in links:
        neighbours.setdefault(a, []).append(b)
    while frontier:
        distance, node = heapq.heappop(frontier)
        if distance > best[node][0]:
            continue
        for other in neighbours.get(node, ()):
            reached = distance + float(np.linalg.norm(points[other] - points[node]))
            if other not in best or reached < best[other][0]:
                best[other] = (reached, node)
                heapq.heappush(frontier, (reached, other))
    return best


@dataclass(frozen=True)
class HearingSampling:
    """Per-episode hearing settings, drawn by ``MonsterEnv.reset`` (retrain
    spec part 1-code, "Hearing settings sampled in training")."""

    on_probability: float
    range_min: float
    range_max: float
    player_noises_probability: float
    run_chances: tuple[float, ...]


class MonsterEnv:
    """One hooked monster against one player opponent, fresh load per episode."""

    def __init__(
        self,
        map_name: str = "e1m1",
        *,
        seed: int = 0,
        monster: str = "monster_army",
        monsters: Sequence[str] | None = None,
        opponent: PlayerOpponent | None = None,
        timeout_steps: int = 600,
        min_distance: float = 200.0,
        max_distance: float = 600.0,
        los_broken_required: bool = True,
        reward: str = "sparse",
        skills: Sequence[int] = (2,),
        styles: Sequence[tuple[float, float, float]] = (DEFAULT_STYLE,),
        brain: str = "policy",
        points: np.ndarray | None = None,
        path_distance: np.ndarray | None = None,
        links: set[tuple[int, int]] | None = None,
        placement: str = "hidden",
        others_passive: bool = False,
        tasks: Sequence[TaskSpec] | None = None,
        hearing: HearingSampling | None = None,
        deaf: bool = False,
        reward_terms: dict[str, float] | None = None,
        gamma: float = 0.99,
        approach_min_health: float = 0.0,
    ):
        if reward not in combat.REWARDS + ("staged",):
            raise ValueError(
                f"reward must be one of {combat.REWARDS + ('staged',)}, got {reward!r}"
            )
        if reward == "staged" and reward_terms is not None:
            unknown = [term for term in reward_terms if term not in STAGED_TERMS]
            if unknown:
                raise ValueError(f"unknown staged reward terms {unknown}; known: {STAGED_TERMS}")
        if deaf and hearing is not None:
            raise ValueError("deaf=True and hearing=... are opposites: pick one")
        if placement not in ("hidden", "sight"):
            raise ValueError(f"placement must be 'hidden' or 'sight', got {placement!r}")
        if brain not in ("policy", "stock"):
            raise ValueError(f"brain must be 'policy' or 'stock', got {brain!r}")
        if not skills or any(int(s) not in (0, 1, 2, 3) for s in skills):
            raise ValueError(f"skills must be a non-empty subset of 0-3, got {skills!r}")
        if not styles:
            raise ValueError(
                "styles must be a non-empty sequence of (aggression, caution, stealth)"
            )
        # ``monsters`` is the shared-policy case (#48): the class is sampled
        # per episode, so one network sees both bodies in one run. A single
        # ``monster`` pins the class, which is what evaluation wants.
        self.monsters = tuple(monsters) if monsters is not None else (monster,)
        if not self.monsters:
            raise ValueError("monsters must name at least one monster class")
        self.map_name = map_name
        self.monster = self.monsters[0]
        #: The trained classes the current level stocks (#50); the body of
        #: an episode is sampled from these.
        self.available: tuple[str, ...] = self.monsters
        self.opponent = (opponent or PlayerOpponent("shooter")).build(seed * 1000 + 777)
        self.timeout_steps = timeout_steps
        self.min_distance = min_distance
        self.max_distance = max_distance
        self.los_broken_required = los_broken_required
        self.reward_name = reward
        self.skills = tuple(int(s) for s in skills)
        self.styles = tuple(tuple(float(v) for v in style) for style in styles)
        self.brain = brain
        #: ``hidden`` is the training placement: line of sight broken, the
        #: task is to find the fight. ``sight`` starts the fight: the player
        #: is put where the monster can see it (#65).
        self.placement = placement
        #: Keep the level's other monsters out of it: they neither chase
        #: nor shoot (``notarget``), and nothing can hurt them into anger
        #: (``sim.others_take_no_damage``), so every point of damage the
        #: player takes is the driven monster's. The hooked monster is
        #: unaffected: it sees through the hook's own line-of-sight report.
        self.others_passive = others_passive
        self.rng = np.random.default_rng(seed)
        # The walk graph is a property of the map; building it needs the
        # passive-navigation setup, which NavEnv's constructor performs.
        # Callers that make many environments for one map (evaluation)
        # pass ``points`` so the graph is built once, not per env.
        # The links are the walks between the points (``NavEnv.links``); a
        # task with ``monster_reachable`` keeps the player's start to the
        # ones the driven monster can take.
        if points is None:
            built = nav.NavEnv(map_name, seed=seed)
            self.points = built.points
            self.path_distance = built.path_distance
            self.links = built.links
        else:
            # Callers that pass points must pass the matching path_distance:
            # the staged reward's approach term reads it (part 1-code).
            if path_distance is None:
                raise ValueError("points given without path_distance; pass both or neither")
            self.points = np.asarray(points)
            self.path_distance = np.asarray(path_distance)
            self.links = set(links or ())
        self.hearing = hearing
        self.deaf = deaf
        self.reward_terms = dict(reward_terms or {})
        self.gamma = float(gamma)
        self.approach_min_health = float(approach_min_health)
        # The episode's task: a default built from the constructor's own
        # arguments when the caller named none, so the sight probe and the
        # existing tests keep working unchanged.
        self.tasks = (
            tuple(tasks)
            if tasks is not None
            else (
                TaskSpec(
                    name="default",
                    placement=placement,
                    min_distance=min_distance,
                    max_distance=max_distance,
                    timeout_steps=timeout_steps,
                    opponents=(self.opponent.spec.kind,),
                ),
            )
        )
        if any(task.monster_reachable for task in self.tasks) and not self.links:
            raise ValueError(
                "a task with monster_reachable needs the walk graph's links: pass them, "
                "or points, path_distance and links together"
            )
        self._task: TaskSpec = self.tasks[0]
        #: The walk graph's links the monster can take, built once per map.
        self._walkable: set[tuple[int, int]] | None = None
        self._opponent_pool: dict[str, _Opponent] = {}
        self.placement = self._task.placement
        self._phi: float | None = None
        self.observer = monster_obs.MonsterObserver(skill=self.skills[0], style=self.styles[0])
        self.skill = self.skills[0]
        self.steps = 0
        self.player_yaw = 0.0
        self.player_pitch = 0.0
        self.monster_index = -1
        self._hook_obs: sim.HookObservation | None = None
        self._held: _Held | None = None
        self._prev_player_health = 100.0
        self._prev_monster_health = 0.0

    # -- brain hook -----------------------------------------------------

    @property
    def monster_yaw(self) -> float:
        """The policy facing the hook last reported; 0.0 before the first report.

        Read-only by design (RETRAIN_SPEC part 0A): the held decision no
        longer accumulates an absolute yaw, so callers that only need to know
        where the monster is looking read this instead of maintaining one.
        """
        return self._hook_obs.angles[1] if self._hook_obs is not None else 0.0

    def _hook_policy(self, hook: sim.HookObservation) -> sim.HookAction | None:
        """Runs inside ``sim.step``, once per tick: cache the report, hold the decision.

        The held turn is measured from the facing each report gives, a sixth
        of it per tick; a turn QuakeC made since the last tick is therefore
        kept (RETRAIN_SPEC part 0A).
        """
        self._hook_obs = hook
        if self._held is None:
            return None
        return sim.HookAction(
            desired_yaw=hook.angles[1] + self._held.turn / nav.FRAME_SKIP,
            forward=self._held.forward,
            side=self._held.side,
            attack=self._held.attack,
        )

    # -- episode lifecycle ----------------------------------------------

    def _fresh_load(self, load_seed: int, skill: int) -> list[sim.Entity]:
        """Load the level and return its monsters.

        All of them, not only the class of the episode: the body is chosen
        from the classes the level stocks (#50), so a run that names a class
        a level does not have still trains on that level.
        """
        sim.load_map(self.map_name, skill=skill, seed=load_seed)
        if self.others_passive:
            sim.client_command("notarget")
        sim.step(repeat=2)
        return [e for e in sim.entities() if e.classname.startswith("monster_")]

    def _available_classes(self, monsters: list[sim.Entity]) -> list[str]:
        """The trained classes this level stocks, in the run's order."""
        stocked = {e.classname for e in monsters}
        return [name for name in self.monsters if name in stocked]

    def _monster_entity(self) -> sim.Entity | None:
        for entity in sim.entities():
            if entity.index == self.monster_index:
                return entity
        return None

    def _bodies(self, monsters: list[sim.Entity]) -> list[sim.Entity]:
        """The level's monsters the episode may wear: those of the episode's
        class, and for a task that needs reach only the ones standing on a
        graph point of their own level (``_walkable_candidates`` refuses the
        rest, so drawing one wastes the attempt: on e2m1 six of ten Grunt
        draws stood off the graph)."""
        candidates = [e for e in monsters if e.classname == self.monster]
        if not candidates:
            raise RuntimeError(f"no {self.monster} on {self.map_name}")
        if self._task.monster_reachable:
            placed = [e for e in candidates if self._own_point(e.origin) is not None]
            if not placed:
                raise RuntimeError(
                    f"no {self.monster} on {self.map_name} stands within "
                    f"{MONSTER_OWN_POINT_RANGE:.0f} units of a walk-graph point on its level"
                )
            return placed
        return candidates

    def _place_player(self, enemy: sim.Entity, rng: np.random.Generator) -> None:
        """Teleport the player to a start 200-600 units from the monster.

        The same candidate set as :meth:`combat.CombatEnv.reset`/``set_task`:
        walk-graph points within the distance band and height bound, line of
        sight broken (training placements always break it, whatever
        ``los_broken_required`` says — the task is to find the fight).
        """
        distances = np.hypot(
            self.points[:, 0] - enemy.origin[0], self.points[:, 1] - enemy.origin[1]
        )
        height = np.abs(self.points[:, 2] - enemy.origin[2])
        candidates = np.flatnonzero(
            (distances >= self._task.min_distance)
            & (distances <= self._task.max_distance)
            & (height < 48.0)
        )
        # Lifts: the graph adds a point on every platform's top face, and a
        # player standing there triggers the lift, which carries them into
        # whatever is below; a player standing anywhere in the lift's travel
        # column gets shoved off when it later descends - the #77 smoke
        # watched a still player, accepted motionless on a ledge, ride a
        # lift's path out of the map forty seconds in. The whole XZ footprint
        # is rejected, whatever the height.
        plats = [e for e in sim.entities() if e.classname == "plat"]

        def _on_a_plat(index: int) -> bool:
            point = self.points[int(index)]
            for plat in plats:
                if (
                    plat.absmin[0] - 8 <= point[0] <= plat.absmax[0] + 8
                    and plat.absmin[1] - 8 <= point[1] <= plat.absmax[1] + 8
                ):
                    return True
            return False

        # Movers, triggers and items: a player inside a door's touch box
        # holds it cycling open and shut, which moves the map's sight lines
        # mid-episode (the #77 smoke caught a door cycling nine thousand
        # times); one inside a trap trigger gets shot by the level; and one
        # beside an item picks it up - the Quad, armour and weapons all
        # change what is being measured.
        static = sim.entities()
        # Doors get a wider margin than triggers: a rotating leaf sweeps an
        # arc, and a player adjacent to it gets shoved.
        boxes = []
        for e in static:
            kind = e.classname
            margin = 48.0 if kind.startswith(("func_door", "door")) else 16.0
            if kind.startswith(("trigger_", "func_door", "door", "func_button", "trap_")):
                boxes.append((e.absmin, e.absmax, margin))
        # Self-firing traps ("wait -1" spike shooters) need no trigger: they
        # shoot along a fixed line for the whole episode, wounding the
        # standing player and knocking doors open mid-episode (the #77
        # smoke watched nail missiles pass 51 units from a start). Their
        # beam's direction is not exposed, so starts near the shooter are
        # rejected instead - the beam's first stretch is where the map's
        # rooms put their targets.
        traps = [
            (float(e.origin[0]), float(e.origin[1]), float(e.origin[2]))
            for e in static
            if e.classname.startswith("trap_")
        ]
        items = [
            (float(e.origin[0]), float(e.origin[1]), float(e.origin[2]))
            for e in static
            if e.classname.startswith(("item_", "weapon_", "artifact_"))
        ]
        # Map monsters near the start: a body beside the player stands
        # between it and the driven monster, soaks up its shots and shoves
        # the player about when it paces. (Until the others were made
        # untouchable, the blind shot's spread also woke a body this close,
        # and it woke the rest; see ``others_passive``.) One hundred
        # horizontal units is past where the pellets spread.
        monsters = [
            (float(e.origin[0]), float(e.origin[1]), float(e.origin[2]))
            for e in static
            if e.classname.startswith("monster_") and e.index != self.monster_index
        ]

        def _boxed(index: int) -> bool:
            point = self.points[int(index)]
            for lo, hi, margin in boxes:
                if (
                    lo[0] - margin <= point[0] <= hi[0] + margin
                    and lo[1] - margin <= point[1] <= hi[1] + margin
                    and lo[2] - 8 <= point[2] <= hi[2] + 56
                ):
                    return True
            for x, y, z in items:
                if abs(point[0] - x) < 48 and abs(point[1] - y) < 48 and abs(point[2] - z) < 64:
                    return True
            for x, y, z in traps:
                if abs(point[0] - x) < 600 and abs(point[1] - y) < 600 and abs(point[2] - z) < 192:
                    return True
            for x, y, z in monsters:
                if abs(point[0] - x) < 100 and abs(point[1] - y) < 100 and abs(point[2] - z) < 80:
                    return True
            return False

        candidates = np.array(
            [i for i in candidates if not _on_a_plat(i) and not _boxed(i)], dtype=int
        )
        if self._task.monster_reachable:
            candidates = self._walkable_candidates(candidates, enemy)
        yaw = float(rng.uniform(0, 360))
        # God during placement only: a candidate over lava must not burn
        # (the burn would poison every later candidate - teleport does not
        # heal), while the waterlevel check below still sees the liquid.
        # God is toggled off before the episode runs.
        sim.client_command("god")
        try:
            self._choose_start(candidates, enemy, rng, yaw)
        finally:
            sim.client_command("god")

    def monster_links(self, enemy: sim.Entity) -> set[tuple[int, int]]:
        """The walk graph's links ``enemy`` can take (:func:`monster_walkable_links`),
        with the level's doors where they start. The doors do not move
        between loads of a map, so the set is built once."""
        if self._walkable is None:
            doors = [
                (e.absmin, e.absmax)
                for e in sim.entities()
                if e.classname.startswith(("func_door", "func_wall", "func_button"))
            ]
            self._walkable = monster_walkable_links(self.points, self.links, doors)
        return self._walkable

    def _own_point(self, origin) -> int | None:
        """The walk-graph point the monster stands on: the nearest within
        :data:`MONSTER_OWN_POINT_RANGE` that is level with it (a point on
        another floor, however close, is not its own)."""
        offset = self.points[:, :2] - np.asarray(origin, dtype=float)[:2]
        aside = np.linalg.norm(offset, axis=1)
        level = (np.abs(self.points[:, 2] - origin[2]) <= MONSTER_STEP) & (
            aside <= MONSTER_OWN_POINT_RANGE
        )
        if not level.any():
            return None
        indices = np.flatnonzero(level)
        return int(indices[int(np.argmin(aside[indices]))])

    def _walkable_candidates(self, candidates, enemy: sim.Entity) -> np.ndarray:
        """Keep the player starts the driven monster can walk to
        (``TaskSpec.monster_reachable``): the graph points joined to the
        monster's own by the links it can take."""
        own = self._own_point(enemy.origin)
        if own is None:
            raise RuntimeError(
                f"no walk-graph point within a step of the {enemy.classname}: "
                "cannot tell where it can walk"
            )
        routes = walk_routes(self.points, self.monster_links(enemy), own)
        return np.array([int(i) for i in candidates if int(i) in routes], dtype=int)

    def _choose_start(
        self, candidates, enemy: sim.Entity, rng: np.random.Generator, yaw: float
    ) -> None:
        """Pick a candidate that stands dry, settled and sight-appropriate."""
        for start_index in rng.permutation(candidates)[:50] if len(candidates) else ():
            start = tuple(float(v) for v in self.points[int(start_index)])
            if not sim.teleport(start, yaw):
                continue
            # A teleported player may still be falling or sliding: settle
            # before the checks, or a spot above lava reads dry at the ledge
            # and burns a second later, and a player accepted mid-slide runs
            # off its ledge and out of the map (both found in the #77 bars
            # smoke).
            for _ in range(24):
                sim.step(yaw=yaw)
                speed = float(np.linalg.norm(sim.player().velocity))
                if sim.player().on_ground and speed < 10.0:
                    break
            speed = float(np.linalg.norm(sim.player().velocity))
            if not sim.player().on_ground or speed >= 10.0 or sim.player().waterlevel > 0:
                if not sim.player().on_ground:
                    # Never settled: still falling, quite possibly into a
                    # pool the dry check cannot see yet - a player accepted
                    # in mid-air landed in the zigzag's slime during the
                    # episode (#77 smoke).
                    continue
                # A liquid spot burns a standing player (the walk graph is
                # built under god, so its points include lava and slime);
                # the level would then fight by itself and poison the
                # episode (an idle monster "killed" the standing player in a
                # fifth of the hunt tasks there).
                continue
            distances = sim.ray_fan(nav.RAY_PITCHES, nav.RAY_YAWS, nav.RAY_DISTANCE)[0]
            seen = combat.visible_from(sim.player(), enemy, distances)
            if self.placement == "sight" and not seen:
                continue
            if self.placement == "hidden" and self.los_broken_required and seen:
                continue
            # An exploding crate the camper's blind first shot can set off
            # would hurt the player for the monster's credit (#78: 100 to 5
            # health at 129 units from a crate). Only a crate within the
            # blast's reach and in the shot's sight is a hazard.
            if crate_in_blast_reach(distances):
                continue
            # The last check watches one second of fire. Self-firing traps
            # shoot along fixed lines for the whole episode - the beams cross
            # whole rooms and their shooters sit far away, so no proximity
            # rule can reject them - but they fire every second, and a nail
            # crossing near the start means the level will keep wounding the
            # standing player and knocking doors open (the #77 smoke: the
            # trap beams accounted for every wound and phantom kill left on
            # e1m1's hunt rows).
            in_beam = False
            player_xy = np.array(sim.player().origin[:2])
            for _ in range(60):
                sim.step(yaw=yaw)
                for entity in sim.entities():
                    if entity.classname != "missile":
                        continue
                    reach = float(np.linalg.norm(np.array(entity.origin[:2]) - player_xy))
                    if reach < 150.0:
                        in_beam = True
                        break
                if in_beam:
                    break
            if in_beam:
                continue
            self.player_yaw = yaw
            if self.opponent.spec.kind == "watcher":
                # Spec: its starting facing points at the monster's start.
                now = sim.player().origin
                self.player_yaw = (
                    math.degrees(math.atan2(enemy.origin[1] - now[1], enemy.origin[0] - now[0]))
                    % 360.0
                )
            self.player_pitch = 0.0
            return
        raise RuntimeError(f"no {self.placement} start for the monster task")

    def _start(
        self,
        load_seed: int,
        monster_choice: int,
        task_seed: int,
        skill: int,
        style: tuple[float, float, float],
        monsters: list[sim.Entity] | None = None,
    ) -> np.ndarray:
        if monsters is None:
            monsters = self._fresh_load(load_seed, skill)
        candidates = self._bodies(monsters)
        chosen = candidates[monster_choice % len(candidates)]
        self.monster_index = chosen.index
        self._place_player(chosen, np.random.default_rng(task_seed))
        if self._task.armed:
            # The player's loadout (RETRAIN_SPEC, TaskSpec.armed): all
            # weapons and ammo, then the shotgun selected. Impulses travel
            # in the player command (dqsim_action.impulse).
            sim.step(impulse=9, repeat=2)
            sim.step(impulse=2, repeat=2)
        else:
            lo, hi = self._task.start_health
            if not (lo == 1.0 and hi == 1.0):
                raise RuntimeError(
                    "a start_health range other than [1.0, 1.0] needs the monster-health "
                    "setter, which retrain spec part 2-code adds"
                )
        self.steps = 0
        self._hook_obs = None
        self._held = None
        self.observer = monster_obs.MonsterObserver(
            skill=skill, style=style, monster_type=self.monster
        )
        self.skill = skill
        if self.brain == "policy":
            sim.set_policy_hook(self.monster_index, self._hook_policy)
            if self.others_passive:
                # notarget keeps the other monsters from seeing the player.
                # Being untouchable keeps anything from making them angry (a
                # scripted opponent's blind shell, the driven monster's own
                # miss), which notarget does not: hurt monsters turn on
                # whoever hit them.
                sim.others_take_no_damage()
        self._prev_player_health = sim.player().health
        self._prev_monster_health = max(self._monster_entity().health, 0.0)
        self._start_health_value = max(self._monster_entity().health, 1e-6)
        self._phi = self._potential(
            tuple(self._monster_entity().origin), tuple(sim.player().origin)
        )
        self._first_damage_dealt: int | None = None
        self._first_damage_taken: int | None = None
        if self.brain == "policy":
            # Warm-up ticks: the monster's first think fires the hook and the
            # observation is built from that report; the player stands still.
            for _ in range(20):
                if self._hook_obs is not None:
                    break
                sim.step(repeat=2)
            if self._hook_obs is None:
                raise RuntimeError("the hooked monster never thought during the warm-up")
            if (
                self.placement == "hidden"
                and self.los_broken_required
                and sees_the_player(self._hook_obs)
            ):
                # The placement hid the player by a level ray; the monster's
                # own eyes find it. An episode that starts in sight is no
                # hunt, whatever the task says: of the Grunt's placed starts
                # on its four training maps one in eight began like this (one
                # in four on e1m1), measured 2026-12-07. The fight check
                # refuses such a start as a leak (#78); so does the episode,
                # and the reset draws again.
                raise RuntimeError(PLACEMENT_LEAK)
        self.opponent.reset()
        return self._monster_observation()

    def _use_task(self, task: TaskSpec) -> None:
        """Make ``task`` the episode's shape: its placement owns where the
        player starts, as its distances, time limit and opponents do."""
        self._task = task
        self.placement = task.placement

    def _draw_task(self) -> TaskSpec:
        """One of the env's tasks, by weight, among those the drawn class may
        play (a task's ``classes`` limits which bodies it fits)."""
        allowed = [t for t in self.tasks if t.classes is None or self.monster in t.classes]
        if not allowed:
            allowed = list(self.tasks)  # nothing fits: any task is better than none
        total = sum(t.weight for t in allowed)
        pick = float(self.rng.random()) * total
        for t in allowed:
            pick -= t.weight
            if pick <= 0.0:
                return t
        return allowed[-1]

    def _apply_hearing(self) -> None:
        """Set the process-global hearing for this episode: the env's sampled
        spread in training, the skill table's defaults in probes, silence in
        the deaf column (RETRAIN_SPEC part 1-code)."""
        if self.deaf:
            sim.set_hearing(enabled=False)
        elif self.hearing is not None:
            on = float(self.rng.random()) < self.hearing.on_probability
            sim.set_hearing(
                enabled=on,
                range=float(self.rng.uniform(self.hearing.range_min, self.hearing.range_max)),
                run_chance=float(
                    self.hearing.run_chances[int(self.rng.integers(len(self.hearing.run_chances)))]
                ),
                player_noises=bool(self.rng.random() < self.hearing.player_noises_probability),
            )
        else:
            sim.set_hearing()

    def _opponent_for(self, kind: str) -> _Opponent:
        """The episode's player opponent, one instance per kind so the
        scheduled shooters keep their own generators across episodes."""
        if kind not in self._opponent_pool:
            self._opponent_pool[kind] = PlayerOpponent(kind).build(int(self.rng.integers(2**31)))
        return self._opponent_pool[kind]

    def reset(self) -> np.ndarray:
        # Most draws are unusable on some maps (a monster off the walk
        # graph, a band with no hidden start that is dry, reachable and
        # clear of traps: one start in five on e4m1 with the stage 1 task;
        # a hidden start the monster sees after all), and a failed reset
        # ends a training run. Two hundred leaves that all but impossible
        # where a start exists at all, and still gives up in seconds where
        # none does.
        for _attempt in range(200):
            # The level is loaded first, so the body can be chosen from the
            # classes it stocks: a level without the Enforcer (e1m1) must not
            # spend an episode failing to find one (#50).
            load_seed = int(self.rng.integers(2**31))
            skill = int(self.rng.choice(self.skills))
            style = self.styles[int(self.rng.integers(len(self.styles)))]
            monsters = self._fresh_load(load_seed, skill)
            self.available = tuple(self._available_classes(monsters))
            if not self.available:
                continue
            self.monster = self.available[int(self.rng.integers(len(self.available)))]
            self._use_task(self._draw_task())
            self.opponent = self._opponent_for(
                self._task.opponents[int(self.rng.integers(len(self._task.opponents)))]
            )
            self._apply_hearing()
            try:
                return self._start(
                    load_seed,
                    int(self.rng.integers(64)),
                    int(self.rng.integers(2**31)),
                    skill,
                    style,
                    monsters,
                )
            except RuntimeError:
                continue  # no usable start: reroll
        raise RuntimeError("no usable monster episode start found")

    def set_task(
        self,
        load_seed: int,
        monster_choice: int,
        task_seed: int,
        skill: int = 2,
        style: tuple[float, float, float] = DEFAULT_STYLE,
        task: TaskSpec | None = None,
    ) -> np.ndarray:
        """Begin a deterministic episode from the training placement.

        ``task`` names the episode's task explicitly (the probes); without
        it, the env's own single task runs. Hearing is the skill table's
        defaults here, or silence for a deaf env — never the sampled spread,
        so a probe measures one fixed setting.
        """
        monsters = self._fresh_load(load_seed, int(skill))
        self.available = tuple(self._available_classes(monsters))
        self._use_task(task if task is not None else self.tasks[0])
        if task is not None:
            self.opponent = self._opponent_for(
                self._task.opponents[int(self.rng.integers(len(self._task.opponents)))]
            )
        if self.deaf:
            sim.set_hearing(enabled=False)
        else:
            sim.set_hearing()
        return self._start(load_seed, monster_choice, task_seed, int(skill), tuple(style), monsters)

    # -- one decision ----------------------------------------------------

    def _monster_observation(self) -> np.ndarray:
        if self._hook_obs is None or self.brain == "stock":
            return np.zeros(monster_obs.MONSTER_OBS_DIM, dtype=np.float32)
        return self.observer.observe(self._hook_obs)

    def _player_command(self) -> None:
        """Let the opponent act on the state at the end of the last block."""
        state = sim.player()
        enemy = self._monster_entity()
        distances, kinds = sim.ray_fan(nav.RAY_PITCHES, nav.RAY_YAWS, nav.RAY_DISTANCE)
        self._player_rays = (distances, kinds)
        forward, strafe, turn, jump, fire, pitch = (
            int(a)
            for a in self.opponent.act(
                state, enemy, distances, kinds, self.steps, self.timeout_steps
            )
        )
        self.player_yaw = (self.player_yaw + combat.TURN_DEGREES[turn]) % 360.0
        self.player_pitch = float(
            np.clip(self.player_pitch + combat.PITCH_DEGREES[pitch], -45.0, 45.0)
        )
        self._player_command_args = dict(
            forward=(forward - 1) * nav.RUN_SPEED,
            side=(1 - strafe) * nav.RUN_SPEED,
            pitch=self.player_pitch,
            yaw=self.player_yaw,
            buttons=sim.BUTTON_ATTACK if fire else 0,
        )

    def _path_to_player(self, monster_pos, player_pos) -> float | None:
        """The walking distance from the monster to the player on the walk
        graph (RETRAIN_SPEC part 1-code): the straight 3D distance when they
        are close, else the shortest monster -> graph point -> graph point ->
        player route. None when the graph cannot connect them; the reward's
        potential then keeps its last value. The graph is built for the
        player's hull, so this is reward shaping, never an input (map
        independence rule 2)."""
        dx = player_pos[0] - monster_pos[0]
        dy = player_pos[1] - monster_pos[1]
        dz = player_pos[2] - monster_pos[2]
        flat = math.hypot(dx, dy)
        if flat < 128.0 and abs(dz) < 64.0:
            return float(math.sqrt(flat * flat + dz * dz))
        monster_arr = np.asarray(monster_pos, dtype=np.float32)
        player_arr = np.asarray(player_pos, dtype=np.float32)
        near_monster = np.flatnonzero(np.linalg.norm(self.points - monster_arr, axis=1) < 128.0)
        near_player = np.flatnonzero(np.linalg.norm(self.points - player_arr, axis=1) < 128.0)
        if not len(near_monster) or not len(near_player):
            return None
        best = None
        for i in near_monster:
            leg_monster = float(np.linalg.norm(self.points[i] - monster_arr))
            for j in near_player:
                total = (
                    leg_monster
                    + float(self.path_distance[i, j])
                    + float(np.linalg.norm(player_arr - self.points[j]))
                )
                if best is None or total < best:
                    best = total
        return best if best is not None and np.isfinite(best) else None

    def _potential(self, monster_pos, player_pos) -> float | None:
        """The approach potential: minus the walking distance, capped at 3 km."""
        path = self._path_to_player(monster_pos, player_pos)
        return None if path is None else -min(path, 3000.0) / 1000.0

    def _staged_reward(
        self,
        dealt: float,
        taken: float,
        won: bool,
        lost: bool,
        monster_pos,
        player_pos,
        player_sees_monster: bool,
        player_yaw: float,
    ) -> float:
        """The retrain spec's staged reward: the config's terms, coefficient x
        value, summed for this one decision (part 1-code)."""
        terms = self.reward_terms
        if not terms:
            return 0.0
        reward = 0.0
        start = max(self._start_health_value, 1e-6)
        health_fraction = max(self._prev_monster_health, 0.0) / start
        if won and terms.get("kill"):
            reward += terms["kill"]
        if lost and terms.get("death"):
            reward += terms["death"]
        if terms.get("damage"):
            reward += terms["damage"] * (dealt / 100.0 - taken / start)
        if terms.get("approach") and health_fraction >= self.approach_min_health:
            phi_next = self._potential(monster_pos, player_pos)
            if phi_next is not None:
                if self._phi is not None:
                    reward += terms["approach"] * (self.gamma * phi_next - self._phi)
                self._phi = phi_next
            # An unknown path (either party off the graph, or no route) pays
            # nothing, and phi keeps its last value: the next known position
            # then pays for the whole gap (spec: "0 when path is unknown").
        if terms.get("hidden_hurt") and health_fraction < 0.5 and not player_sees_monster:
            reward += terms["hidden_hurt"]
        if terms.get("exposed_cooling") and self._task.name == "cover" and player_sees_monster:
            cooldown = self._hook_obs.attack_cooldown if self._hook_obs else 0.0
            if cooldown > 0.0:
                reward += terms["exposed_cooling"]
        if terms.get("flank") and dealt > 0.0:
            bearing = math.degrees(
                math.atan2(monster_pos[1] - player_pos[1], monster_pos[0] - player_pos[0])
            )
            angle = abs((bearing - player_yaw + 180.0) % 360.0 - 180.0)
            if angle > 60.0:
                reward += terms["flank"] * dealt / 100.0
        return reward

    def step(self, action: np.ndarray | None) -> nav.StepResult:
        if self.brain == "policy" and action is not None:
            forward, strafe, turn, attack = (int(a) for a in action)
            self._held = _Held(
                turn=MONSTER_TURN_DEGREES[turn],
                forward=(forward - 1) * MONSTER_SPEED,
                side=(1 - strafe) * MONSTER_SPEED,
                attack=bool(attack),
            )
        else:
            self._held = None  # stock brain: QuakeC decides, the hook stays quiet
        self._player_command()
        if self.reward_name == "staged":
            entity_before = self._monster_entity()
            monster_pos_before = (
                tuple(entity_before.origin) if entity_before is not None else self._hook_origin()
            )
            player_before = sim.player()
            player_pos_before = tuple(player_before.origin)
        sim.step(**self._player_command_args, repeat=nav.FRAME_SKIP)
        self.steps += 1
        state = sim.player()
        entity = self._monster_entity()
        player_health = max(state.health, 0.0)
        monster_health = max(entity.health, 0.0) if entity is not None else 0.0
        dealt = max(0.0, self._prev_player_health - player_health)
        taken = max(0.0, self._prev_monster_health - monster_health)
        self._prev_player_health = player_health
        self._prev_monster_health = monster_health
        if dealt > 0.0 and self._first_damage_dealt is None:
            self._first_damage_dealt = self.steps  # the monster side first drew blood
        if taken > 0.0 and self._first_damage_taken is None:
            self._first_damage_taken = self.steps

        won = state.health <= 0.0  # any monster's kill counts: they are one team
        lost = entity is None or entity.health <= 0.0
        done = won or lost or self.steps >= self.timeout_steps or sim.level_count() != 0
        if self.reward_name == "staged":
            entity_after = self._monster_entity()
            monster_pos_after = (
                tuple(entity_after.origin) if entity_after is not None else monster_pos_before
            )
            player_sees_monster = entity_after is not None and combat.visible_from(
                state, entity_after, self._player_rays[0]
            )
            reward = self._staged_reward(
                dealt,
                taken,
                won,
                lost,
                monster_pos_before,
                player_pos_before,
                player_sees_monster,
                self.player_yaw,
            )
            # The potential is measured after the decision, for the next one.
            self._phi = self._potential(monster_pos_after, tuple(state.origin)) or self._phi
        else:
            reward = 0.0 if self.reward_name == "sparse" else (dealt - taken) / 100.0
        if won:
            reward += 1.0
        elif lost:
            reward -= 1.0
        return nav.StepResult(self._monster_observation(), float(reward), bool(done), bool(won))


def make_tasks(env: MonsterEnv, count: int, seed: int) -> list[tuple[int, int, int, int]]:
    """Fixed ``(load_seed, monster_choice, task_seed, skill)`` tasks."""
    rng = np.random.default_rng(seed)
    return [
        (
            int(rng.integers(2**31)),
            int(rng.integers(64)),
            int(rng.integers(2**31)),
            int(env.skills[int(rng.integers(len(env.skills)))]),
        )
        for _ in range(count)
    ]


def evaluate(env: MonsterEnv, policy, tasks) -> dict:
    """Run a monster policy (observation -> action) on every task.

    ``policy`` may be ``None`` for the stock QuakeC Grunt: the episode
    then runs with no hook nomination. Returns win/loss/timeout rates
    from the monster's point of view — a win is the player dying.
    """
    wins = losses = timeouts = 0
    lengths = []
    win_lengths: list[int] = []
    damage_times: list[int] = []
    for task in tasks:
        try:
            obs = env.set_task(*task)
        except RuntimeError:
            losses += 1  # an unusable start counts against every policy equally
            continue
        if policy is not None and hasattr(policy, "reset"):
            policy.reset()
        while True:
            action = None if policy is None else policy(obs)
            result = env.step(action)
            obs = result.obs
            if result.done:
                break
        lengths.append(env.steps)
        if result.success:
            wins += 1
            win_lengths.append(env.steps)
        elif env._prev_monster_health <= 0.0:
            losses += 1
        else:
            timeouts += 1
        if env._first_damage_dealt is not None:
            damage_times.append(env._first_damage_dealt)
    total = max(len(tasks), 1)
    # Times are in decisions (12 per second); means cover only the tasks
    # where the event happened, and the companion *_rate says how often.
    return {
        "win_rate": wins / total,
        "loss_rate": losses / total,
        "timeout_rate": timeouts / total,
        "mean_decisions": float(np.mean(lengths)) if lengths else 0.0,
        "damage_rate": len(damage_times) / total,
        "mean_time_to_first_damage": (
            float(np.mean(damage_times)) if damage_times else float("nan")
        ),
        "mean_time_to_kill": float(np.mean(win_lengths)) if win_lengths else float("nan"),
    }
