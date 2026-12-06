#!/usr/bin/env python3
"""Static audit of thin scripts before `ready_for_audit` (standard library only):
  python3 tools/check_script.py <name>     rdskills/scripts/<name>.py and its helpers rdskills/scripts/_<name>*.py
                                           (a task whose script has a shared skill name is mapped: general_pickup -> pickup,
                                           push_T -> push, stack_bowls -> stack)
  python3 tools/check_script.py --all      every script and helper, one summary line each
  python3 tools/check_script.py --lib      the open-source checks on the shared modules and the adapter (see RELEASE.md)

A script or helper FAILS on:
  - an import outside rdskills, a short list of standard modules and numpy / torch / cv2 / scipy. Old mesh-expert code (robodojo_rl,
    number, expert, percept, mfskills, the task folders) may be reused only by COPYING it into rdskills or the task's own _<task>*.py
    and editing the copy: the real-robot code will be open-sourced and has to stand alone;
  - touching sys.path / sys.modules or PYTHONPATH, or importing by name (__import__, importlib, exec, eval);
  - a hard-coded machine path in a string (/root/, /mnt/, /home/ ...): paths come from the env-overridable defaults in calib / seg / depth;
  - rdskills.dev (simulator truth); paths into task folders or assets; simulator handles; task or mode names in the code (docstrings and
    comments may mention them); task-name branching;
  - APPEARANCE WORDS IN PROMPTS (user rule, 2026-11-11). Prompt words may only come from the instruction (taken from its text at run
    time) or be generic vocabulary and synonyms. A literal prompt that names a material or a look (wooden, metal, plastic, glass,
    paper, shiny ...) or a colour describes one benchmark asset: the random mode re-randomises materials, colours, textures and
    lights, so such a prompt makes the policy worse exactly where generalisation is tested (a task whose pad prompt said "wooden"
    scored 98 standard and 63 random). Material words fail in anything used like a prompt (a short literal in a list or passed to
    a call); colour words fail where the literal is clearly a prompt (passed to see / inspect / scene / seg..., to a keyword or
    assigned to a name that says prompt / texts / labels / vocab / synonym / nouns / words, or to by_colour). A colour or material
    the instruction itself names is fine when the script reads it from the instruction (ground.colour_words, the regex groups).
    A literal that is not a prompt after all can be marked on its line with the comment `# prompt-ok: <why>`; it then shows as a
    NOTE for the auditor instead of failing.
NOTE lines are not failures: machine paths and provenance remarks in comments and docstrings, to clean before the open-source cut.
It cannot see everything (e.g. a position constant copied from a config): the audit by the main session still reads the script."""
import ast
import glob
import io
import json
import os
import re
import sys
import tokenize

SK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(SK, "rdskills", "scripts")
ALIAS = {"general_pickup": "pickup", "push_T": "push", "stack_bowls": "stack"}  # scripts named after the skill, not the task
TASKS = list(json.load(open(os.path.join(SK, "tests", "instructions.json"))))
OK_IMPORTS = {"math", "re", "os", "dataclasses", "typing", "itertools", "collections", "functools", "time", "__future__",
              "copy", "heapq", "bisect", "enum", "abc", "operator", "numbers", "statistics", "threading",
              "numpy", "torch", "cv2", "scipy"}
OLD_CODE = {"robodojo_rl", "number", "expert", "percept", "mfskills", "pick_expert", "tasks", "shared", "ablation"}
COPY = "old mesh-expert code must be copied into rdskills or your own _<task>*.py, not imported (open-source rule, PORTING.md §2)"
BAD_TEXT = [r"rdskills\.dev", r"/root/robodojo/tasks", r"Assets/", r"Eval_Layout", r"layout_manager", r"scene_manager", r"get_instance", r"reward_manager",
            r"task_name", r"_random\b", r"description\.json", r"\.usd\b", r"\.obj\b", r"metadata"]
MACHINE_PATH = re.compile(r"(?<![A-Za-z0-9_.~$}])/(root|mnt|home|Users|data|opt|srv|tmp|workspace)/")
PATH_HACK = re.compile(r"sys\.path|sys\.modules|PYTHONPATH")
PROVENANCE = re.compile(r"[Hh]arvested from|copied from|ported from", re.I)
BY_NAME = ("__import__", "exec", "eval", "compile")
# words that describe what one asset is made of or looks like (not what kind of thing it is)
MATERIAL = {"wooden", "wood", "metal", "metallic", "plastic", "glass", "ceramic", "porcelain", "rubber", "paper", "cardboard", "leather", "felt",
            "steel", "brass", "copper", "iron", "aluminium", "aluminum", "chrome", "stone", "marble", "fabric", "cotton", "wool", "denim", "foam",
            "gold", "golden", "silver", "bronze",
            "shiny", "glossy", "matte", "transparent", "translucent", "striped", "checkered", "textured", "painted"}
COLOUR = {"red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink", "magenta", "white", "black", "grey", "gray", "brown",
          "turquoise", "violet", "beige", "navy", "teal", "maroon", "lime", "olive", "cream", "ivory"}
# words that are also things: as the last word of a phrase ("orange", "a drinking glass", "toilet paper") they name the thing
THING_TOO = {"orange", "lime", "olive", "cream", "glass", "paper", "iron", "marble", "rubber", "stone"}
PROMPT_NAME = re.compile(r"prompt|_p$|^p_|texts?$|vocab|synonym|labels?$|nouns?$|queries|phrases?$|^words$|_words$", re.I)
PROMPT_KW = re.compile(r"prompt|^texts?$|^relook$|^centre_look$|^generic$|^labels?$|vocab|synonym|^words?$|^nouns?$|^queries$|^phrases?$", re.I)
PROMPT_CALLS = {"see", "inspect", "scene", "estimate_all", "many", "plane_look", "track_estimate", "refit", "side_centre", "phrase_prompts", "by_colour"}
NOT_PROMPT_CALLS = {"note", "print", "warn", "ValueError", "RuntimeError", "AssertionError", "KeyError", "format", "get", "pop", "setdefault", "startswith", "endswith",
                    "script", "compile", "match", "search", "fullmatch", "sub", "findall", "finditer", "split", "replace", "index", "find", "count", "strip",
                    "getattr", "setattr", "hasattr", "environ", "getenv", "debug", "info", "warning", "error", "log"}
NOT_PROMPT_KW = {"what", "name", "source", "kind", "tag", "mode", "pool", "key", "why", "reason", "msg"}
PROMPT_LIKE = re.compile(r"[A-Za-z][A-Za-z \-']{1,48}")


def _name(node):
    return node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else ""


def audit(f, lib=False, soft=False):
    """-> (problems, notes) for one file. lib: a shared module (only the open-source checks; an env-overridable default path is a note).
    soft: development tooling (dev/, tools/, tests/): everything is a note."""
    base = os.path.relpath(f, SK) if lib or soft else os.path.basename(f)
    problems, notes = [], []
    if not os.path.exists(f):
        return [f"{f}: missing"], notes
    src = open(f).read()
    tree = ast.parse(src)
    parent = {id(c): n for n in ast.walk(tree) for c in ast.iter_child_nodes(n)}

    def statement(node):  # source text of the statement a node sits in
        while not isinstance(node, ast.stmt) and id(node) in parent:
            node = parent[id(node)]
        return ast.get_source_segment(src, node) or ""

    doc = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)) and ast.get_docstring(node, clean=False) is not None:
            doc.add(id(node.body[0].value))
    lines = src.splitlines()
    default_of = {}  # id of a default-value node -> the parameter's name
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            a = node.args
            pos = a.posonlyargs + a.args
            for arg, d in zip(pos[len(pos) - len(a.defaults):], a.defaults):
                default_of[id(d)] = arg.arg
            for arg, d in zip(a.kwonlyargs, a.kw_defaults):
                if d is not None:
                    default_of[id(d)] = arg.arg

    def usage(node):
        """How a string literal is used: -> (clearly a prompt, used like a prompt, not a prompt)."""
        calls, kws, names, container, dictkey, result = [], [], [], False, False, False
        child, cur = node, parent.get(id(node))
        while cur is not None:
            if id(child) in default_of:
                names.append(default_of[id(child)])
            if isinstance(cur, (ast.List, ast.Tuple, ast.Set)):
                container = True
            elif isinstance(cur, ast.Dict) and any(k is child for k in cur.keys):
                dictkey = True
            elif isinstance(cur, ast.keyword):
                kws.append(cur.arg or "")
            elif isinstance(cur, ast.Call) and child is not cur.func:
                calls.append(_name(cur.func))
            elif isinstance(cur, (ast.Assign, ast.AnnAssign, ast.AugAssign)) and child is cur.value:
                for t in (cur.targets if isinstance(cur, ast.Assign) else [cur.target]):
                    for e in (t.elts if isinstance(t, (ast.Tuple, ast.List)) else [t]):
                        if isinstance(e, ast.Subscript):
                            result = result or _name(e.value) in ("result", "info", "mem", "log")
                        else:
                            names.append(_name(e))
            if isinstance(cur, ast.stmt):
                break
            child, cur = cur, parent.get(id(cur))
        no = dictkey or result or bool(set(calls) & NOT_PROMPT_CALLS) or bool(set(kws) & NOT_PROMPT_KW)
        direct = bool(set(calls) & PROMPT_CALLS) or any(PROMPT_KW.search(k) for k in kws)
        sure = not no and (direct or any(PROMPT_NAME.search(n) for n in names))
        like = not no and (sure or ((container or bool(calls)) and PROMPT_LIKE.fullmatch(node.value) is not None and len(node.value.split()) <= 6))
        # a list of bare colour names under a name that says colour is the vocabulary the instruction is matched against, not a prompt
        vocab = not direct and any(re.search(r"colou?r", n, re.I) and not re.search(r"prompt|text", n, re.I) for n in names)
        return sure, like, vocab

    def prompt_words(node, at):
        seq = re.findall(r"[a-z]+", node.value.lower())
        if not seq:
            return
        # the last word of a phrase can be the thing itself ("a drinking glass", "toilet paper", "orange"); before it, the word describes the thing
        mat = sorted({w for k, w in enumerate(seq) if w in MATERIAL and not (w in THING_TOO and k == len(seq) - 1)})
        col = sorted({w for k, w in enumerate(seq) if w in COLOUR and not (w in THING_TOO and k == len(seq) - 1)})
        if not mat and not col:
            return
        sure, like, vocab = usage(node)
        if vocab and all(w in COLOUR or w in MATERIAL or w in ("light", "dark") for w in seq):
            return
        bad = (mat if like else []) + (col if sure else [])
        if not bad:
            return
        line = lines[node.lineno - 1] if 0 < node.lineno <= len(lines) else ""
        if "# prompt-ok:" in line:
            notes.append(f"{at}: {node.value!r} has {', '.join(bad)}; marked prompt-ok ({line.split('# prompt-ok:', 1)[1].strip()[:80]})")
            return
        what = "a material / appearance word" if set(bad) & MATERIAL else "a colour word"
        problems.append(f"{at}: prompt {node.value!r} has {what} ({', '.join(bad)}): prompts come from the instruction at run time or are generic "
                        f"synonyms, never a description of one asset (random mode re-randomises materials and colours)")
    for node in ast.walk(tree):
        at = f"{base}:{getattr(node, 'lineno', 0)}"
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.Import):
                mods = [n.name for n in node.names]
            else:
                mods = [node.module or ""] if node.level == 0 else []
                if "dev" in (node.module or "").split(".") or any(n.name == "dev" for n in node.names):
                    problems.append(f"{at}: imports rdskills.dev (simulator truth; the policy path must not)")
            for mod in mods:
                top = mod.split(".")[0]
                if top in OLD_CODE:
                    problems.append(f"{at}: import {mod}: {COPY}")
                elif not lib and top not in OK_IMPORTS | {"rdskills"}:
                    problems.append(f"{at}: import {mod} (outside rdskills and the allowed packages)")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            in_doc = id(node) in doc
            if MACHINE_PATH.search(node.value):
                if in_doc:
                    notes.append(f"{at}: machine path in a docstring")
                elif lib and "environ" in statement(node):
                    notes.append(f"{at}: machine path as an env-overridable default (allowed; list it in RELEASE.md)")
                else:
                    problems.append(f"{at}: hard-coded machine path in a string (use the defaults in calib / seg / depth)")
            if in_doc:
                if PROVENANCE.search(node.value):
                    notes.append(f"{at}: provenance remark in a docstring (reword before release)")
                continue
            if PATH_HACK.search(node.value):
                problems.append(f"{at}: string mentions sys.path / PYTHONPATH")
            prompt_words(node, at)
            if lib:
                continue
            for t in TASKS:
                if re.search(rf"(?<![A-Za-z_]){re.escape(t)}(?![A-Za-z_])", node.value):
                    problems.append(f"{at}: task name {t!r} in a string")
            for pat in BAD_TEXT:
                if re.search(pat, node.value):
                    problems.append(f"{at}: string matches /{pat}/")
        elif isinstance(node, ast.Attribute) and node.attr in ("path", "modules", "meta_path", "path_hooks") and _name(node.value) == "sys":
            problems.append(f"{at}: touches sys.{node.attr}: {COPY}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in BY_NAME and not lib:
            problems.append(f"{at}: {node.func.id}(...) (import or run code by name)")
        elif isinstance(node, ast.Call) and _name(node.func) in ("import_module", "addsitedir", "run_path", "run_module") and not lib:
            problems.append(f"{at}: {_name(node.func)}(...) (import or run code by name)")
        elif isinstance(node, (ast.Name, ast.Attribute)) and not lib:
            if _name(node) in ("task_name", "task", "mode_name", "layout_manager", "scene_manager", "reward_manager"):
                problems.append(f"{at}: identifier {_name(node)}")
    try:
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type == tokenize.COMMENT:
                if MACHINE_PATH.search(tok.string):
                    notes.append(f"{base}:{tok.start[0]}: machine path in a comment")
                if PROVENANCE.search(tok.string):
                    notes.append(f"{base}:{tok.start[0]}: provenance remark in a comment (reword before release)")
    except tokenize.TokenError:
        pass
    if soft:
        return [], [p + "  [dev tooling]" for p in problems] + notes
    return problems, notes


def files_of(name):
    return [os.path.join(SCRIPTS, name + ".py")] + sorted(glob.glob(os.path.join(SCRIPTS, f"_{name}*.py")))


def report(files, quiet=False, **kw):
    problems, notes = [], []
    for f in files:
        p, n = audit(f, **kw)
        problems += p
        notes += n
    if not quiet:
        print("checked:", [os.path.relpath(f, SK) if kw else os.path.basename(f) for f in files])
        for p in problems:
            print("FAIL", p)
        for n in notes:
            print("NOTE", n)
    return problems, notes


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    arg = sys.argv[1]
    if arg == "--all":
        names = sorted(os.path.basename(f)[:-3] for f in glob.glob(os.path.join(SCRIPTS, "*.py")) if not os.path.basename(f).startswith("_"))
        seen, bad = set(), 0
        for name in names:
            files = files_of(name)
            seen.update(files)
            problems, notes = report(files, quiet=True)
            bad += bool(problems)
            print(f"{'PASS' if not problems else 'FAIL'}  {name:34s} files {len(files)}  problems {len(problems)}  notes {len(notes)}")
            for p in problems:
                print("     ", p)
        orphans = [f for f in sorted(glob.glob(os.path.join(SCRIPTS, "_*.py"))) if f not in seen and not f.endswith("__init__.py")]
        for f in orphans:
            problems, notes = report([f], quiet=True)
            bad += bool(problems)
            print(f"{'PASS' if not problems else 'FAIL'}  {os.path.basename(f):34s} (helper with no script of that name)  problems {len(problems)}")
            for p in problems:
                print("     ", p)
        print("PASS" if not bad else f"{bad} script(s) with problems")
        sys.exit(1 if bad else 0)
    if arg == "--lib":
        mods = sorted(glob.glob(os.path.join(SK, "rdskills", "*.py"))) + [os.path.join(SCRIPTS, "__init__.py")] + \
            sorted(glob.glob(os.path.join(SK, "adapter", "**", "*.py"), recursive=True))
        problems, notes = report(mods, lib=True)
        dev = sorted(glob.glob(os.path.join(SK, "rdskills", "dev", "*.py"))) + sorted(glob.glob(os.path.join(SK, "tools", "*.py"))) + \
            sorted(glob.glob(os.path.join(SK, "tests", "*.py")))
        print("dev tooling (rdskills/dev, tools, tests; ships separately or not at all, so notes only):")
        for f in dev:
            _, more = audit(f, lib=True, soft=True)
            kinds = {"machine path": sum("machine path" in n for n in more), "sys.path": sum("sys." in n for n in more),
                     "provenance": sum("provenance" in n for n in more)}
            if more:
                print(f"NOTE {os.path.relpath(f, SK)}: " + ", ".join(f"{k} x{v}" for k, v in kinds.items() if v))
        print("PASS" if not problems else f"{len(problems)} problem(s)")
        sys.exit(1 if problems else 0)
    name = ALIAS.get(arg, arg)
    if name != arg:
        print(f"{arg}: its script has the shared skill name {name!r}")
    problems, _ = report(files_of(name))
    print("PASS" if not problems else f"{len(problems)} problem(s)")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
