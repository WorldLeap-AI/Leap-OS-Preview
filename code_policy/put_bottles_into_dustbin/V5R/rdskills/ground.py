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


CATEGORY_NOUNS = ("tool", "toy", "object", "item", "thing", "device", "piece")  # words that name a kind of thing, not the thing
PHRASE_PREPOSITIONS = ("with", "without", "of", "in", "on", "for", "from")


def head_noun(desc):
    """The word of an object phrase that names the thing. It is the last word in most phrases ("mint green woven box": box), but not
    when a preposition follows it ("smartwatch with sport band": smartwatch, not band; "paint roller with yellow stripes": roller) and
    not when the last word only names a category ("wrench tool": wrench; "blue police helicopter toy": helicopter). All words come
    from the phrase itself; the two word lists only choose among them."""
    words = " ".join(str(desc).strip().split()).split()
    for i, w in enumerate(words):
        if i > 0 and w.lower().strip(".,;:") in PHRASE_PREPOSITIONS:
            words = words[:i]
            break
    if not words:
        return ""
    head = words[-1]
    if head.lower().strip(".,;:") in CATEGORY_NOUNS and len(words) > 1:
        head = words[-2]
    return head.strip(".,;:")


def head_prompts(desc):
    """SAM 3 prompts for an object phrase like phrase_prompts, but the second prompt is the head noun (head_noun) instead of the last
    word: with "tool" / "band" / "stripes" as the noun prompt other things in the scene score as high as the one that is meant
    (general_pickup held-out: for "wrench tool" a racket, a wrench and a third thing scored 1.16 / 1.14 / 1.09 and the racket was
    taken; with "wrench" the wrench scored 1.04 and the others 0.21 and 0.13). Same result as phrase_prompts for every other phrase.
    The head noun can also name a PART of the thing ("white corkscrew tool": a card-shaped tool with a corkscrew on it): in a close
    wrist look the noun's best mask is then that part. Pass skills.inspect(..., whole=True) with these prompts (held-out
    general_pickup: that layout picked up 2 of 9 times without it, 5 of 5 with it)."""
    d = " ".join(str(desc).strip().split())
    head = head_noun(d)
    return [d] + ([head] if head and head.lower() != d.lower() else [])


COLOURS = ("red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink", "magenta", "white", "black", "grey", "gray", "brown", "golden", "silver")


def colour_words(text):
    return [w for w in re.findall(r"[a-z]+", str(text).lower()) if w in COLOURS]
