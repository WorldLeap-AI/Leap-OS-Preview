"""Language grounding: the instruction text chooses the script and gives it its arguments (the object phrase, numbers, colours).

Scripts register a pattern over the INSTRUCTION with @script(...); nothing here or in the scripts looks at the task or mode name. This
is the system's planner in its simplest form (one fixed procedure for every task: read the instruction, run the matching skill
sequence); a learned or LLM planner can replace `plan` without touching the skills.
"""

from __future__ import annotations

import re

REGISTRY = []  # [(compiled pattern, generator function(ctx, **groups), name, module)]


def script(pattern, flags=re.I):
    def deco(fn):
        REGISTRY.append((re.compile(pattern, flags), fn, fn.__name__, fn.__module__))
        return fn

    return deco


def idle(ctx):
    """No script matches the instruction: stay put (never moves blindly)."""
    ctx.note("no script for instruction", ctx.instruction)
    while True:
        yield


def load():
    from . import scripts  # noqa: F401  (imports every script module: registers the patterns)

    return scripts


def matches(text):
    """Every registered script whose pattern matches the instruction: [(name, module, groups, pattern)], most specific first
    (the longest pattern: a script written for one instruction beats a broad one)."""
    load()
    text = " ".join(str(text).split())
    out = []
    for rx, fn, name, mod in REGISTRY:
        m = rx.search(text)
        if m:
            out.append((name, mod, m.groupdict(), rx.pattern, fn))
    out.sort(key=lambda o: -len(o[3]))
    return out


def plan(ctx):
    """Instruction -> a running script (generator) for this env. Exactly one script should match (tests/test_ground.py checks all
    known instructions); if several do, the most specific runs and the clash is logged."""
    found = matches(ctx.instruction)
    if not found:
        return idle(ctx)
    name, mod, groups, _, fn = found[0]
    ctx.note("script", name, groups)
    if len(found) > 1:
        ctx.note("WARNING several scripts match", [(o[0], o[1]) for o in found])
    return fn(ctx, **groups)


def phrase_prompts(desc):
    """SAM 3 prompts for an object phrase: the phrase itself, then its head noun (the last word)."""
    d = " ".join(str(desc).strip().split())
    last = d.split()[-1] if d.split() else d
    return [d] + ([last] if last.lower() != d.lower() else [])


COLOURS = ("red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink", "magenta", "white", "black", "grey", "gray", "brown", "golden", "silver")


def colour_words(text):
    return [w for w in re.findall(r"[a-z]+", str(text).lower()) if w in COLOURS]
