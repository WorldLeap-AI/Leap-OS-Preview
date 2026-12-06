"""Per-job choices of the tidy-up script (organize_table.py): how a job is done, decided once per pick-and-place job and carried out by
the script's own planning and motion code. V3R's values were walk 0, lift 0.05 (the high carry), refc 0; the defaults below are V4R's (organize_table_rl round 3).

  a standing figure ('tall' jobs)
    walk   1 = it is carried barely off the table: taken low with a level hand, raised by `lift` only, moved over at that height and
           set down. (A two-finger pinch is a hinge: carried high, a figure turns about the fingers, is let go leaning and comes to
           rest 2-3 cm from where it was aimed, or falls. A few mm above the table it cannot turn.)
    lift   how far it is raised for that carry (m)
    soft   > 0: the hold for that carry is light: the fingers stop this much (gripper reading) inside the width they found
    refc   1 = the point of the thing that is put on the target's middle is the middle of its outline, not its foot
    shift  how far (m) its place may be moved off the target's middle to keep its outline clear of what stands around. V3R: 2 cm.
           Round 2's exploration (282 jobs, simulation truth): not moved 52 / 172 put on the stand, moved up to 2 cm 31 / 110 (the
           aimed place 3.2 against 7.2 mm from the stand's middle; tolerances are 2-4.5 cm); not moved at all, a 10 cm wide figure
           carried in along the cabinet caught it. V4R: 1 cm, the middle.
    v      the speed of that carry (m per control step)

The values come from exploration in simulation (jobs done with one choice or the other, each judged afterwards by where the thing
ended). At run time only what the script itself measured is used. Exploration needs a sampler handed in by a development tool
(set_explore); without one nothing here is random.
"""

from __future__ import annotations

DEFAULT = {
    "tall": {"walk": 1, "lift": 0.003, "refc": 1, "shift": 0.01, "soft": 0.0, "v": 0.008},
    "raised": {},
    "flat": {},
}
_EXPLORE = None  # (spec, rng): development only


def set_explore(spec, rng):
    """Development: spec = {kind: {"p0": share of jobs left as they are, name: {"choice": [...]} | {"uniform": [lo, hi]}}}."""
    global _EXPLORE
    _EXPLORE = (spec, rng) if spec else None


def policy(kind, feats):
    """The choices for a job of this kind, from what the script measured (feats). Nothing yet: the script as it is."""
    return {}


def decide(kind, feats):
    act = dict(DEFAULT.get(kind, {}))
    act.update(policy(kind, feats))
    info = {"explored": False}
    if _EXPLORE is not None and kind in _EXPLORE[0]:
        spec, rng = _EXPLORE
        sp = spec[kind]
        if rng.random() >= float(sp.get("p0", 0.0)):
            info["explored"] = True
            for name, how in sp.items():
                if name == "p0" or name not in act:
                    continue
                if "choice" in how:
                    act[name] = how["choice"][int(rng.integers(len(how["choice"])))]
                elif "uniform" in how:
                    lo, hi = how["uniform"]
                    act[name] = float(rng.uniform(lo, hi))
    return act, info
