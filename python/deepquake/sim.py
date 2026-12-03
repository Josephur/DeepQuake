"""Python bindings for libdqsim, the headless Quake simulator.

There is one simulator per process (the engine keeps its state in globals),
so this module exposes functions rather than a class. To run several
simulations at once, use several processes.

    from deepquake import sim

    sim.init()                       # uses gamedata/ by default
    sim.load_map("e1m1", skill=1, seed=0)
    sim.step(forward=400, yaw=90)
    print(sim.player().origin)

The library is found, in order, at:

1. the path in the ``DEEPQUAKE_SIM_LIB`` environment variable;
2. ``build/release/lib/libdqsim.so`` in the source checkout;
3. ``build/dev/lib/libdqsim.so`` in the source checkout.
"""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from . import REPO_ROOT, gamedata

_LIB_NAME = "libdqsim.so"

BUTTON_ATTACK = 1
BUTTON_JUMP = 2

#: Simulated seconds per step unless ``init(tick_seconds=...)`` says otherwise.
DEFAULT_TICK_SECONDS = 1.0 / 72.0


class SimLibraryNotFound(RuntimeError):
    """libdqsim has not been built or could not be located."""


class SimError(RuntimeError):
    """The simulator reported an error. The message comes from the engine."""


class _Config(ctypes.Structure):
    _fields_ = [
        ("basedir", ctypes.c_char_p),
        ("heap_mb", ctypes.c_int),
        ("tick_seconds", ctypes.c_double),
        ("verbose", ctypes.c_int),
        ("game", ctypes.c_char_p),
    ]


class _Action(ctypes.Structure):
    _fields_ = [
        ("forward", ctypes.c_float),
        ("side", ctypes.c_float),
        ("up", ctypes.c_float),
        ("pitch", ctypes.c_float),
        ("yaw", ctypes.c_float),
        ("buttons", ctypes.c_int32),
        ("impulse", ctypes.c_int32),
    ]


class _PlayerState(ctypes.Structure):
    _fields_ = [
        ("origin", ctypes.c_float * 3),
        ("velocity", ctypes.c_float * 3),
        ("view_angles", ctypes.c_float * 3),
        ("health", ctypes.c_float),
        ("on_ground", ctypes.c_int32),
        ("waterlevel", ctypes.c_int32),
    ]


class _Entity(ctypes.Structure):
    _fields_ = [
        ("index", ctypes.c_int32),
        ("classname", ctypes.c_char * 32),
        ("origin", ctypes.c_float * 3),
        ("absmin", ctypes.c_float * 3),
        ("absmax", ctypes.c_float * 3),
        ("health", ctypes.c_float),
        ("solid", ctypes.c_int32),
        ("flags", ctypes.c_int32),
        ("frame", ctypes.c_int32),
        ("lerp_interval", ctypes.c_int32),
        ("yaw", ctypes.c_float),
    ]


#: Entity.flags bits (QuakeC FL_*).
FL_CLIENT = 8
FL_MONSTER = 32
FL_ITEM = 256

#: Brain-hook fan geometry, mirroring dqsim.h (#31).
HOOK_RAY_PITCHES = (0.0, 30.0)
HOOK_RAY_YAWS = 24
HOOK_MAX_VISIBLE = 16

#: Hearing (RETRAIN_SPEC part 0B), mirroring dqsim.h: what a nominated
#: monster hears and the pace the hook moves it at.
HOOK_HEARD_SECONDS = 10.0
PACE_WALK = 0
PACE_INVESTIGATE = 1
PACE_RUN = 2
NOISE_GUNFIRE = 1
NOISE_EXPLOSION = 2
NOISE_CRY = 3
NOISE_PLAYER = 4


class _HookVisible(ctypes.Structure):
    _fields_ = [
        ("index", ctypes.c_int32),
        ("flags", ctypes.c_int32),
        ("relative", ctypes.c_float * 3),
        ("velocity", ctypes.c_float * 3),
        ("health", ctypes.c_float),
        ("distance", ctypes.c_float),
    ]


class _HookObservation(ctypes.Structure):
    _fields_ = [
        ("time", ctypes.c_double),
        ("entity_index", ctypes.c_int32),
        ("origin", ctypes.c_float * 3),
        ("velocity", ctypes.c_float * 3),
        ("angles", ctypes.c_float * 3),
        ("health", ctypes.c_float),
        ("on_ground", ctypes.c_int32),
        ("waterlevel", ctypes.c_int32),
        ("rays", ctypes.c_float * (len(HOOK_RAY_PITCHES) * HOOK_RAY_YAWS)),
        ("ray_kinds", ctypes.c_ubyte * (len(HOOK_RAY_PITCHES) * HOOK_RAY_YAWS)),
        ("visible_count", ctypes.c_int32),
        ("visible", _HookVisible * HOOK_MAX_VISIBLE),
        ("attack_cooldown", ctypes.c_float),
        ("start_health", ctypes.c_float),
        ("heard", ctypes.c_int32),
        ("heard_kind", ctypes.c_int32),
        ("heard_relative", ctypes.c_float * 3),
        ("heard_age", ctypes.c_float),
        ("pace", ctypes.c_int32),
    ]


class _HookAction(ctypes.Structure):
    _fields_ = [
        ("desired_yaw", ctypes.c_float),
        ("forward", ctypes.c_float),
        ("side", ctypes.c_float),
        ("attack", ctypes.c_int32),
    ]


_HOOK_CALLBACK = ctypes.CFUNCTYPE(
    None, ctypes.POINTER(_HookObservation), ctypes.POINTER(_HookAction), ctypes.c_void_p
)


@dataclass(frozen=True)
class HookVisible:
    index: int
    flags: int  # FL_* bits
    relative: tuple[float, float, float]  # its origin minus the monster's
    velocity: tuple[float, float, float]
    health: float
    distance: float


@dataclass(frozen=True)
class HookObservation:
    time: float
    entity_index: int
    origin: tuple[float, float, float]
    velocity: tuple[float, float, float]
    angles: tuple[float, float, float]  # pitch, yaw, roll in degrees
    health: float
    on_ground: bool
    waterlevel: int
    rays: np.ndarray  # (len(HOOK_RAY_PITCHES), HOOK_RAY_YAWS) fractions
    ray_kinds: np.ndarray  # same shape, SURFACE_* values
    visible: tuple[HookVisible, ...]  # nearest first
    attack_cooldown: float = 0.0  # seconds until QuakeC lets it attack again
    # Hearing (RETRAIN_SPEC part 0B): the remembered noise and the pace the
    # hook moves the monster at now. heard_kind is for tests and logs, never
    # a policy input.
    start_health: float = 0.0  # health when nominated
    heard: bool = False  # 1 while a heard noise is remembered
    heard_kind: int = 0  # a NOISE_* constant
    heard_relative: tuple[float, float, float] = (0.0, 0.0, 0.0)
    heard_age: float = 0.0  # seconds since it was heard
    pace: int = 0  # a PACE_* constant


@dataclass
class HookAction:
    desired_yaw: float = 0.0  # absolute facing in degrees
    forward: float = 0.0  # units per second along the facing
    side: float = 0.0  # units per second, +right
    attack: bool = False


@dataclass(frozen=True)
class Entity:
    index: int  # 0 is the world, 1 is the player
    classname: str  # e.g. "monster_army", "item_health", "info_player_deathmatch"
    origin: tuple[float, float, float]  # zero for brush entities (doors, triggers)
    absmin: tuple[float, float, float]  # world-space bounding box
    absmax: tuple[float, float, float]
    health: float
    solid: int
    flags: int
    frame: int = 0  # model animation frame the entity is showing (#61)
    # Interpolation interval sent to a client, in 1/255 s; -1 = none sent (#61)
    lerp_interval: int = -1
    yaw: float = 0.0  # facing shown to clients, degrees (#61)


@dataclass(frozen=True)
class PlayerState:
    origin: tuple[float, float, float]
    velocity: tuple[float, float, float]
    view_angles: tuple[float, float, float]  # pitch, yaw, roll in degrees
    health: float
    on_ground: bool
    waterlevel: int  # 0 dry, 1 ankles, 2 waist (swimming), 3 head under


def find_library() -> Path:
    """Return the path of libdqsim, or raise :class:`SimLibraryNotFound`."""
    override = os.environ.get("DEEPQUAKE_SIM_LIB")
    if override:
        path = Path(override)
        if not path.is_file():
            raise SimLibraryNotFound(f"DEEPQUAKE_SIM_LIB points to a missing file: {path}")
        return path

    candidates = [REPO_ROOT / "build" / preset / "lib" / _LIB_NAME for preset in ("release", "dev")]
    for path in candidates:
        if path.is_file():
            return path
    tried = ", ".join(str(p) for p in candidates)
    raise SimLibraryNotFound(
        f"{_LIB_NAME} not found (looked in {tried}). "
        "Build it with: cmake --preset release && cmake --build --preset release"
    )


@cache
def _load() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(find_library()))
    lib.dqsim_version.restype = ctypes.c_char_p
    lib.dqsim_version.argtypes = []
    lib.dqsim_last_error.restype = ctypes.c_char_p
    lib.dqsim_last_error.argtypes = []
    lib.dqsim_init.argtypes = [ctypes.POINTER(_Config)]
    lib.dqsim_load_map.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_uint32]
    lib.dqsim_step.argtypes = [ctypes.POINTER(_Action)]
    lib.dqsim_get_player.argtypes = [ctypes.POINTER(_PlayerState)]
    lib.dqsim_step_repeat.argtypes = [ctypes.POINTER(_Action), ctypes.c_int]
    lib.dqsim_client_command.argtypes = [ctypes.c_char_p]
    lib.dqsim_teleport_player.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_float]
    lib.dqsim_ray_fan.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_ubyte),
    ]
    lib.dqsim_get_entities.argtypes = [ctypes.POINTER(_Entity), ctypes.c_int]
    lib.dqsim_map_name.restype = ctypes.c_char_p
    lib.dqsim_map_name.argtypes = []
    lib.dqsim_level_count.restype = ctypes.c_int
    lib.dqsim_level_count.argtypes = []
    lib.dqsim_time.restype = ctypes.c_double
    lib.dqsim_time.argtypes = []
    lib.dqsim_state_hash.restype = ctypes.c_uint64
    lib.dqsim_state_hash.argtypes = []
    lib.dqsim_snapshot_save.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.dqsim_snapshot_restore.argtypes = [ctypes.c_void_p]
    lib.dqsim_snapshot_free.argtypes = [ctypes.c_void_p]
    lib.dqsim_set_policy_hook.argtypes = [
        ctypes.c_int,
        _HOOK_CALLBACK,
        ctypes.c_void_p,
    ]
    lib.dqsim_clear_policy_hook.argtypes = []
    lib.dqsim_others_take_no_damage.restype = ctypes.c_int
    lib.dqsim_others_take_no_damage.argtypes = []
    lib.dqsim_shutdown.restype = None
    lib.dqsim_shutdown.argtypes = []
    return lib


def _check(result: int) -> None:
    if result != 0:
        raise SimError(_load().dqsim_last_error().decode("utf-8", errors="replace"))


def version() -> str:
    """Version string reported by the loaded libdqsim."""
    return _load().dqsim_version().decode("ascii")


def init(
    basedir: Path | str | None = None,
    *,
    heap_mb: int = 0,
    tick_seconds: float = 0.0,
    verbose: bool = False,
    game: str | None = None,
) -> None:
    """Start the engine. Allowed once per process.

    ``basedir`` is the directory containing ``id1/``; it defaults to the
    project's game data directory. Zero for ``heap_mb`` or ``tick_seconds``
    selects the library default. ``game`` is an optional single game
    directory name under ``basedir`` (loaded as ``-game``, so its
    ``progs.dat`` shadows id1's); names with separators or ``..`` raise
    :class:`SimError`.
    """
    global _default_gamedata
    base = Path(basedir) if basedir is not None else gamedata.gamedata_dir()
    _default_gamedata = game is None and base.resolve() == gamedata.gamedata_dir().resolve()
    config = _Config(
        os.fsencode(base),
        heap_mb,
        tick_seconds,
        int(verbose),
        os.fsencode(game) if game else None,
    )
    _check(_load().dqsim_init(ctypes.byref(config)))


_default_gamedata = False


def uses_default_gamedata() -> bool:
    """Was the engine started on the project's own game data, with no game directory?"""
    return _default_gamedata


def progs_is_stock() -> bool:
    """Whether the loaded level's progs.dat is the stock id1 one (#37)."""
    result = _load().dqsim_progs_is_stock()
    _check(min(result, 0))
    return bool(result)


class _Handicap(ctypes.Structure):
    _fields_ = [("reaction_ticks", ctypes.c_int32), ("aim_error_deg", ctypes.c_float)]


def handicap_for_skill(skill: int) -> tuple[int, float]:
    """The engine's handicap schedule for a Quake skill level (#34).

    Returns ``(reaction_ticks, aim_error_degrees)``; enforcement is in the
    engine, this is for inspection and configuration only.
    """
    lib = _load()
    lib.dqsim_handicap_for_skill.argtypes = [ctypes.c_int, ctypes.POINTER(_Handicap)]
    lib.dqsim_set_handicap_override.argtypes = [ctypes.c_int32, ctypes.c_float]
    out = _Handicap()
    _check(lib.dqsim_handicap_for_skill(skill, ctypes.byref(out)))
    return out.reaction_ticks, out.aim_error_deg


def set_handicap_override(reaction_ticks: int, aim_error_deg: float) -> None:
    """Override the nominated monster's handicap schedule (for tests).

    A negative value restores the schedule for that component.
    """
    handicap_for_skill(0)  # registers the argtypes
    _check(_load().dqsim_set_handicap_override(reaction_ticks, aim_error_deg))


class _Hearing(ctypes.Structure):
    _fields_ = [
        ("enabled", ctypes.c_int32),
        ("range", ctypes.c_float),
        ("run_chance", ctypes.c_float),
        ("player_noises", ctypes.c_int32),
    ]


def set_hearing(
    *,
    enabled: bool = True,
    range: float = 0.0,
    run_chance: float = -1.0,
    player_noises: bool = False,
) -> None:
    """Set the engine glue's hearing settings (RETRAIN_SPEC part 0B).

    Process-wide, applied from the next sound on, surviving map loads. A
    range of 0 or a run_chance below 0 means the skill table's value for
    each nominated monster's own skill.
    """
    lib = _load()
    lib.dqsim_set_hearing.argtypes = [ctypes.POINTER(_Hearing)]
    settings = _Hearing(int(enabled), float(range), float(run_chance), int(player_noises))
    _check(lib.dqsim_set_hearing(ctypes.byref(settings)))


def hearing_for_skill(skill: int) -> tuple[float, float]:
    """The hearing settings the skill table gives a Quake skill level (0-3).

    Returns ``(range_units, run_chance)``; hearing is on and player noises
    are off for every row of the table.
    """
    lib = _load()
    lib.dqsim_hearing_for_skill.argtypes = [ctypes.c_int, ctypes.POINTER(_Hearing)]
    out = _Hearing()
    _check(lib.dqsim_hearing_for_skill(skill, ctypes.byref(out)))
    return out.range, out.run_chance


def load_map(name: str, *, skill: int = 1, seed: int = 0) -> None:
    """Load a map, seed the game's random numbers, and spawn the player."""
    _check(_load().dqsim_load_map(name.encode("ascii"), skill, seed & 0xFFFFFFFF))
    # A new level clears every C hook slot, so release the trampolines they held.
    _hook_trampolines.clear()


def step(
    *,
    forward: float = 0.0,
    side: float = 0.0,
    up: float = 0.0,
    pitch: float = 0.0,
    yaw: float = 0.0,
    buttons: int = 0,
    impulse: int = 0,
    repeat: int = 1,
) -> None:
    """Advance ``repeat`` ticks with the same input.

    Speeds are units per second; angles are absolute degrees.
    """
    action = _Action(forward, side, up, pitch, yaw, buttons, impulse)
    _check(_load().dqsim_step_repeat(ctypes.byref(action), repeat))


def client_command(command: str) -> None:
    """Send a console command as the player; it runs during the next step.

    Includes the cheats ``god``, ``notarget``, ``noclip``, ``fly`` and ``kill``.
    """
    _check(_load().dqsim_client_command(command.encode("ascii")))


def teleport(origin: tuple[float, float, float], yaw: float = 0.0) -> bool:
    """Move the player. Returns False, moving nothing, if the spot is blocked."""
    return _load().dqsim_teleport_player((ctypes.c_float * 3)(*origin), yaw) == 0


#: What a ray hit, mirroring ``enum dqsim_surface`` in dqsim.h. Liquids and
#: sky are reported where the ray enters them, not at their floor.
SURFACE_NOTHING = 0
SURFACE_WORLD = 1
SURFACE_BRUSH = 2
SURFACE_WATER = 3
SURFACE_SLIME = 4
SURFACE_LAVA = 5
SURFACE_SKY = 6


def ray_fan(
    pitches: tuple[float, ...], n_yaw: int, max_distance: float
) -> tuple[np.ndarray, np.ndarray]:
    """Distances and surface kinds along a fan of rays from the player's eye.

    Returns ``(distances, kinds)``, each of shape ``(len(pitches), n_yaw)``.
    Distances are float32 in [0, 1] as a fraction of ``max_distance``; kinds
    are uint8 ``SURFACE_*`` values for the same ray. Each row is one pitch
    (degrees, + is down); column 0 points along the view yaw and the rest go
    counter-clockwise.
    """
    out = np.empty((len(pitches), n_yaw), dtype=np.float32)
    kinds = np.empty((len(pitches), n_yaw), dtype=np.uint8)
    _check(
        _load().dqsim_ray_fan(
            (ctypes.c_float * len(pitches))(*pitches),
            len(pitches),
            n_yaw,
            max_distance,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            kinds.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)),
        )
    )
    return out, kinds


# One ctypes trampoline per nominated entity, kept alive for as long as the C
# hook slot holds its function pointer (#62). A single shared global used to be
# overwritten on every nomination, garbage-collecting the previous trampoline
# while its monster's C slot still pointed at it - the second monster's think
# then called freed memory and segfaulted.
_hook_trampolines: dict[int, ctypes.CFUNCTYPE] = {}


def set_policy_hook(entity_index: int, policy) -> None:
    """Nominate a monster as policy-driven for the current level (#31).

    Many monsters may be nominated at once (#62); each keeps its own callback
    alive. ``policy`` is called once per tick with a :class:`HookObservation`
    and returns a :class:`HookAction` (or None to keep the current facing and
    do nothing). It replaces that monster's QuakeC decisions; see the brain
    hook contract in ``dqsim.h``. The policy must not call ``sim``
    functions. Raises :class:`SimError` if the entity is not a monster or
    the loaded progs.dat is not the stock one.
    """

    def trampoline(obs_ptr, action_ptr, _user):
        raw = obs_ptr.contents
        shape = (len(HOOK_RAY_PITCHES), HOOK_RAY_YAWS)
        observation = HookObservation(
            time=raw.time,
            entity_index=raw.entity_index,
            origin=tuple(raw.origin),
            velocity=tuple(raw.velocity),
            angles=tuple(raw.angles),
            health=raw.health,
            on_ground=bool(raw.on_ground),
            waterlevel=int(raw.waterlevel),
            rays=np.ctypeslib.as_array(raw.rays).copy().reshape(shape),
            ray_kinds=np.ctypeslib.as_array(raw.ray_kinds).copy().reshape(shape),
            visible=tuple(
                HookVisible(
                    index=v.index,
                    flags=v.flags,
                    relative=tuple(v.relative),
                    velocity=tuple(v.velocity),
                    health=v.health,
                    distance=v.distance,
                )
                for v in raw.visible[: raw.visible_count]
            ),
            attack_cooldown=float(raw.attack_cooldown),
            start_health=float(raw.start_health),
            heard=bool(raw.heard),
            heard_kind=int(raw.heard_kind),
            heard_relative=tuple(raw.heard_relative),
            heard_age=float(raw.heard_age),
            pace=int(raw.pace),
        )
        action = policy(observation)
        if action is not None:
            action_ptr.contents.desired_yaw = action.desired_yaw
            action_ptr.contents.forward = action.forward
            action_ptr.contents.side = action.side
            action_ptr.contents.attack = int(action.attack)

    trampoline_cb = _HOOK_CALLBACK(trampoline)
    _check(_load().dqsim_set_policy_hook(entity_index, trampoline_cb, None))
    # Keep it alive only after the C side accepted the nomination; re-nominating
    # the same entity replaces (and safely releases) its previous trampoline.
    _hook_trampolines[entity_index] = trampoline_cb


def clear_policy_hook() -> None:
    """Remove every policy nomination. Stock AI decides again."""
    _check(_load().dqsim_clear_policy_hook())
    _hook_trampolines.clear()


def others_take_no_damage() -> int:
    """Make every monster but the nominated one(s) unable to take damage.

    QuakeC's damage code gives a hurt monster its attacker as its enemy
    without consulting ``notarget``, so one stray shell - a scripted
    opponent firing blind, the driven monster's own miss - woke a map
    monster on the player. An untouchable monster cannot be made angry; it
    still stands, paces about and blocks movement as before. Returns how
    many monsters were made untouchable. Lasts until the next map load, so
    call it after nominating, on every level.
    """
    count = _load().dqsim_others_take_no_damage()
    _check(min(count, 0))
    return count


def entities() -> list[Entity]:
    """Every entity currently in the level."""
    capacity = 1024
    while True:
        buffer = (_Entity * capacity)()
        count = _load().dqsim_get_entities(buffer, capacity)
        _check(min(count, 0))
        if count <= capacity:
            break
        capacity = count
    return [
        Entity(
            index=e.index,
            classname=e.classname.decode("ascii", errors="replace"),
            origin=tuple(e.origin),
            absmin=tuple(e.absmin),
            absmax=tuple(e.absmax),
            health=e.health,
            solid=e.solid,
            flags=e.flags,
            frame=e.frame,
            lerp_interval=e.lerp_interval,
            yaw=e.yaw,
        )
        for e in buffer[:count]
    ]


def player() -> PlayerState:
    """The player's current state."""
    raw = _PlayerState()
    _check(_load().dqsim_get_player(ctypes.byref(raw)))
    return PlayerState(
        origin=tuple(raw.origin),
        velocity=tuple(raw.velocity),
        view_angles=tuple(raw.view_angles),
        health=raw.health,
        on_ground=bool(raw.on_ground),
        waterlevel=int(raw.waterlevel),
    )


def map_name() -> str:
    """Name of the loaded map, or an empty string."""
    return _load().dqsim_map_name().decode("ascii")


def level_count() -> int:
    """How often the game restarted or changed level since :func:`load_map`.

    The game restarts the level when a dead player presses attack or jump,
    and loads the next level at an exit. Stepping continues across both.
    """
    return _load().dqsim_level_count()


def time() -> float:
    """Simulated seconds since the map loaded; negative if no map is loaded."""
    return _load().dqsim_time()


def state_hash() -> int:
    """Hash of the complete game state, for determinism checks."""
    return _load().dqsim_state_hash()


def snapshot_save() -> int:
    """Save the complete simulation state; returns an opaque handle.

    The handle goes to :func:`snapshot_restore` and :func:`snapshot_free`.
    It stays valid only while the same level episode continues: loading a
    map, a level change, or :func:`shutdown` makes it stale, and restoring
    a stale snapshot raises :class:`SimError` without changing anything.
    """
    handle = ctypes.c_void_p()
    _check(_load().dqsim_snapshot_save(ctypes.byref(handle)))
    return int(handle.value)


def snapshot_restore(handle: int) -> None:
    """Put the simulation back into the state :func:`snapshot_save` captured."""
    _check(_load().dqsim_snapshot_restore(ctypes.c_void_p(handle)))


def snapshot_free(handle: int) -> None:
    """Release a snapshot handle. Accepts 0 (no snapshot)."""
    _load().dqsim_snapshot_free(ctypes.c_void_p(handle))


def shutdown() -> None:
    """Stop the engine. It cannot be started again in this process."""
    _load().dqsim_shutdown()
