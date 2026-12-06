"""Planning for the tower script: beliefs about the pieces (from the survey, then from where the hands put them) and IK-checked plans
for one-arm pick-and-place moves and two-hand board moves. Pure functions of the beliefs and the robot model; they run in the policy's
CPU worker threads (Agent.call(..., pool="cpu")).

The plan (the datagen demos do the same order): each arm sets one pillar of its side on the table under where the long board will lie;
both hands lift the long board by its ends and set it on them; each arm puts its other pillar on the board; both hands carry the short
board onto those; the arm on the plate's side puts the plate on the short board, the arm on the roof's side puts the roof on the plate
(hands tilted about the closing axis at the top: straight down the arms do not reach that high above the middle of the table).
Every size and height here is measured (survey); the tower stands just in front of where the long board was seen, along its own axes.
Ported from the old two-arm stacking expert's planner with its asset constants replaced by the measurements.
"""

from __future__ import annotations

import math
import os

import numpy as np
import torch

from .. import calib
from ._build_tower_move import (TIP, dual_lines, follow, hand, poly_traj, pose, rot_line, rz, solve, tcp_for, tilt_of, closing_angle, wrap,
                                wrap_half, Traj)
from ..motion import JointMove

TZ = calib.TABLE_Z


def _f(name, default):
    return float(os.environ.get(name, default))


def reading_for(width):
    """Gripper reading when the pads squeeze something `width` wide (inverse of calib.gap_of_reading)."""
    return max(0.0, (0.5 * width - 0.0015) / 0.054)


def open_for(gap):
    """Gripper command for a fingertip gap."""
    return float(min(1.0, max(0.0, (0.5 * gap + 0.01) / 0.054)))


class Tower:
    TOWER_DY = _f("RDSK_BT_TOWER_DY", 0.07)  # tower centre this far beyond the long board as seen (away from the robot)
    # base pillars well inside the long board's grasp points (a pillar 8 mm from the finger coming down on the board end was pushed)
    BASE_X = _f("RDSK_BT_BASE_X", 0.10)
    MID_X = _f("RDSK_BT_MID_X", 0.09)
    GRIP_IN = _f("RDSK_BT_GRIP_IN", 0.023)  # board grasp points this far in from each end
    V_MOVE = _f("RDSK_BT_V_MOVE", 0.13)
    V_LINE = _f("RDSK_BT_V_LINE", 0.016)
    V_CARRY = _f("RDSK_BT_V_CARRY", 0.012)
    V_DOWN = _f("RDSK_BT_V_DOWN", 0.008)
    V_DUAL = _f("RDSK_BT_V_DUAL", 0.008)
    JMAX_CARRY = _f("RDSK_BT_JMAX_CARRY", 0.05)
    JMAX_EMPTY = _f("RDSK_BT_JMAX_EMPTY", 0.08)
    MARGIN = _f("RDSK_BT_MARGIN", 0.012)  # open this much wider than the piece on each side
    DROP_TABLE = _f("RDSK_BT_DROP_TABLE", 0.002)  # underside above the (calibrated) table when let go
    DROP = _f("RDSK_BT_DROP", 0.005)  # underside above a measured support when let go (heights are measured to a few mm)
    CLEAR = _f("RDSK_BT_CLEAR", 0.015)  # carried piece's underside above whatever it passes over
    PRE = _f("RDSK_BT_PRE", 0.035)  # fingertips above the piece's top before the descent
    LOWER = _f("RDSK_BT_LOWER", 0.03)  # last part of a placement: straight down this far
    TILTS = tuple(math.radians(float(v)) for v in os.environ.get("RDSK_BT_TILTS", "20,10,30,0").split(","))
    FAR = _f("RDSK_BT_FAR", 0.44)  # a top piece farther than this from its arm's base: only the first tilt before the relay
    # [src:rl] added to every measured height: a placement correction tuned by task outcome, no longer the offset read off simulator
    # truth. Dose curve (fix_o5, 11-18, development seed 180 0-19, 20 whole episodes per value): 0 / 1.5 / 3 mm -> 16 / 17 / 16
    # successes, flat: 1.5 mm, the middle of the plateau
    HBIAS = _f("RDSK_BT_HBIAS", 0.0015)

    def __init__(self, arms, roles, q_wide, q_home, notes=None):
        self.arms = arms
        self.q_wide = q_wide.clone()
        self.q_home = q_home.clone()
        self.b, self.dim, self.side, self.lab = {}, {}, {}, {}
        self.flags, self.tries = {}, {}
        self.notes = notes if notes is not None else []
        self.unmeasured = []  # flat pieces whose thickness no view measured (the script looks again)
        self.obst = None  # (N, 3) points of the pieces as first seen (joint moves from a look pose keep clear of them)
        pil = list(roles.get("pillars") or [])
        if pil:
            hs = [p.h for p in pil if p.h_src == "hull"] or [p.h for p in pil]
            self.hp = float(np.median(hs))
            self.pdim = (float(np.median([p.long for p in pil])), float(np.median([p.short for p in pil])), self.hp)
        else:
            self.hp, self.pdim = 0.0, (0.0, 0.0, 0.0)
        left = sorted([p for p in pil if p.xy[0] < 0], key=lambda p: p.xy[0])
        right = sorted([p for p in pil if p.xy[0] >= 0], key=lambda p: -p.xy[0])
        for side, group, tag in ((0, left, "L"), (1, right, "R")):
            for k, p in enumerate(group[:2]):
                self._add(f"{tag}{k}", p, side, dims=self.pdim)
        for r in ("plate", "roof", "long", "short"):
            p = roles.get(r)
            if p is not None:
                self._add(r, p, 0 if p.xy[0] < 0 else 1)
        self._heights(roles)
        self.ok = all(n in self.b for n in ("long", "short"))
        self.tx = self.ty = self.tyaw = 0.0
        if self.ok:
            bx, by, th = self.b["long"]
            nrm = np.array([-math.sin(th), math.cos(th)])
            if nrm[1] < 0:
                nrm = -nrm
            self.tyaw = th
            self.tx, self.ty = bx + nrm[0] * self.TOWER_DY, by + nrm[1] * self.TOWER_DY

    def _heights(self, roles):
        """Heights used for stacking: the measured ones, each checked against what the piece is (a board or the plate is flat: thinner than
        0.45 of its width; otherwise the monocular value or the other board's, logged), plus HBIAS (a placement correction tuned by
        outcome). A flat piece with no plausible measured thickness keeps its raw hull height and is listed in self.unmeasured (the
        script looks again; no prior thickness)."""
        flat = {}
        for r in ("long", "short", "plate"):
            p = roles.get(r)
            if p is None:
                continue
            lo, sh, h = self.dim[r]
            cands = ([(h, p.h_src)] if p.h_src in ("hull", "hull_max") else []) + ([(p.info.get("h_mono"), "mono")] if p.info.get("h_mono") else [])
            # [src:measured] more than 1.5 hull voxels (2.5 mm); [src:common-sense] a board or a plate is flat: under about half its width
            good = [(v, src) for v, src in cands if v is not None and 0.004 < v <= 0.45 * sh]
            if good:
                flat[r] = good[0]
        for r in ("long", "short", "plate"):
            if r not in self.dim:
                continue
            lo, sh, h = self.dim[r]
            if r in flat:
                v, src = flat[r]
            elif r in ("long", "short") and ({"long", "short"} - {r}) & set(flat):
                v, src = flat[({"long", "short"} - {r}).pop()][0], "other board"  # same colour and width: the same stock
            else:  # no plausible measured thickness: the raw hull height for now, and the script looks again
                v, src = float(h), "unmeasured"
                self.unmeasured.append(r)
            self.dim[r] = (lo, sh, float(v))
            if src not in ("hull", "hull_max"):
                self.note("height", r, src, round(float(v), 4), "measured", round(h, 4))
        hb = self.HBIAS
        self.hp += hb if self.hp else 0.0
        self.pdim = (self.pdim[0], self.pdim[1], self.hp)
        for n in list(self.dim):
            lo, sh, h = self.dim[n]
            self.dim[n] = (lo, sh, (self.hp if n[0] in "LR" and n[1:].isdigit() else h + hb))

    def _add(self, name, p, side, dims=None):
        self.b[name] = [float(p.xy[0]), float(p.xy[1]), wrap_half(p.yaw)]
        self.dim[name] = dims if dims is not None else (p.long, p.short, p.h)
        self.side[name] = side
        self.lab[name] = p.lab
        p.name = name

    def note(self, *what):
        self.notes.append(what)

    # ------------------------------------------------------------------ geometry
    def pillars(self, side):
        return [n for n in self.b if n[0] == ("L" if side == 0 else "R") and n[1:].isdigit()]

    def h(self, name):
        return self.dim[name][2]

    def level_z(self, level):
        """Height of the top of the tower after `level` levels (0 table, 1 base pillars, 2 long board, 3 mid pillars, 4 short board,
        5 plate, 6 roof)."""
        hs = [self.hp, self.h("long"), self.hp, self.h("short"), self.dim.get("plate", (0, 0, 0))[2], self.dim.get("roof", (0, 0, 0))[2]]
        return TZ + sum(hs[:level])

    @staticmethod
    def _rect(x, y, yaw, hx, hy):
        c, s = math.cos(yaw), math.sin(yaw)
        return [(x + c * a - s * b, y + s * a + c * b) for a, b in ((hx, hy), (-hx, hy), (-hx, -hy), (hx, -hy))]

    @classmethod
    def overlap(cls, r1, r2):
        P, Q = cls._rect(*r1), cls._rect(*r2)
        for poly in (P, Q):
            for i in range(4):
                x1, y1 = poly[i]
                x2, y2 = poly[(i + 1) % 4]
                nx, ny = y2 - y1, x1 - x2
                a = [nx * u + ny * v for u, v in P]
                b = [nx * u + ny * v for u, v in Q]
                if max(a) < min(b) or max(b) < min(a):
                    return False
        return True

    def foot(self, name, grow=0.0):
        x, y, yaw = self.b[name]
        lo, sh, _ = self.dim[name]
        return (x, y, yaw, 0.5 * lo + grow, 0.5 * sh + grow)

    def board_zone(self, grow=0.01):
        lo, sh, _ = self.dim["long"]
        return (self.tx, self.ty, self.tyaw, 0.5 * lo + grow, 0.5 * sh + grow)

    def inside_tower(self, x, y, pad=0.06):
        lo, sh, _ = self.dim["long"]
        c, s = math.cos(self.tyaw), math.sin(self.tyaw)
        return abs((x - self.tx) * c + (y - self.ty) * s) < 0.5 * lo + pad and abs(-(x - self.tx) * s + (y - self.ty) * c) < 0.5 * sh + pad

    def table_top_under(self, exclude):
        """Highest top of the pieces still on the table (other than `exclude`)."""
        z = TZ + self.dim["long"][2] if "long" in self.dim else TZ  # [src:measured] the long board's thickness, else the table (no default height)
        for n in self.b:
            if n == exclude or n in self.flags.get("in_tower", ()):
                continue
            z = max(z, TZ + self.h(n))
        return z

    def tower_top(self):
        return self.level_z(self.flags.get("level", 0))

    # ------------------------------------------------------------------ the base: which pillar goes where
    def base_jobs(self, side):
        """-> list of jobs for one arm in the base phase, and records which pillar is its middle one."""
        names = self.pillars(side)
        if not names or not self.ok:
            return []
        th = self.tyaw
        sx = -1.0 if side == 0 else 1.0
        tgt = (self.tx + sx * self.BASE_X * math.cos(th), self.ty + sx * self.BASE_X * math.sin(th))
        names.sort(key=lambda n: math.hypot(self.b[n][0] - tgt[0], self.b[n][1] - tgt[1]))
        base, mid = names[0], (names[1] if len(names) > 1 else None)
        self.flags[f"base{side}"], self.flags[f"mid{side}"] = base, mid
        jobs = []
        if mid is not None:
            lo, sh, _ = self.pdim
            zone = (tgt[0], tgt[1], th, 0.5 * sh + self.MARGIN + 0.012, 0.5 * lo + 0.004)
            in_target = self.overlap(self.foot(mid, 0.004), zone)
            in_board = self.overlap(self.foot(mid, 0.004), self.board_zone())
            if in_target:
                jobs.append(("park", mid))
            jobs.append(("pillar", base, (tgt[0], tgt[1], TZ, th), "base"))
            if in_board and not in_target:
                jobs.append(("park", mid))
        else:
            jobs.append(("pillar", base, (tgt[0], tgt[1], TZ, th), "base"))
        return jobs

    def mid_target(self, side):
        bx, by, th = self.b["long"]
        sx = -1.0 if side == 0 else 1.0
        return (bx + sx * self.MID_X * math.cos(th), by + sx * self.MID_X * math.sin(th), self.level_z(2), th + math.pi / 2)

    def top_target(self, which):
        sx, sy, syaw = self.b["short"]
        z = self.level_z(4) if which == "plate" else self.level_z(5)
        return (sx, sy, z, syaw + math.pi / 2)  # closing axis across the short board: plate and roof long sides along it

    def park_spot(self, arm, name):
        """A free table spot for a pillar that lies where the long board will go: a search over a grid on the arm's own half of the table
        (within its comfortable reach), each spot checked against every perceived footprint and the board's new place."""
        sx = -1.0 if arm == 0 else 1.0
        lo, sh, _ = self.dim[name]
        for py in (-0.02, 0.02, -0.06, -0.10):
            for px in (0.30, 0.25, 0.35, 0.21):
                foot = (sx * px, py, 0.0, 0.5 * sh + 0.03, 0.5 * lo + 0.01)
                if any(self.overlap(foot, self.foot(n)) for n in self.b if n != name and n not in self.flags.get("in_tower", ())):
                    continue
                if self.overlap(foot, self.board_zone()):
                    continue
                return (sx * px, py, TZ, 0.0)
        return None

    def relay_spot(self, arm, name):
        """A free table spot nearer the tower for a top piece in a far corner (no tilted grasp reaches it there): a search over a grid on the
        arm's own half of the table between the tower and the arm's outer reach, checked against every perceived footprint and the tower."""
        sx = -1.0 if arm == 0 else 1.0
        w = 0.5 * self.dim[name][0] + 0.03
        lo, sh, _ = self.dim["long"]
        for y in (-0.12, -0.08, -0.16, -0.04):
            for x in (0.25, 0.29, 0.33):
                foot = (sx * x, y, 0.0, w, w)
                if any(self.overlap(foot, self.foot(n)) for n in self.b if n != name and n not in self.flags.get("in_tower", ())):
                    continue
                if abs(sx * x - self.tx) - w < 0.5 * lo + 0.02 and abs(y - self.ty) < 0.5 * sh + w + 0.01:
                    continue
                return (sx * x, y, TZ, self.b["short"][2] + math.pi / 2)
        return None

    # ------------------------------------------------------------------ one-arm moves
    def at_rest(self, arm, q):
        return float((q - self.q_wide[arm]).abs().max()) < 0.05 or float((q - self.q_home[arm]).abs().max()) < 0.05

    def transit(self, arm, q_now, p_goal, R_goal, z_min, v=None, jmax=None):
        """From the current pose to p_goal (hand R_goal). From the observation / start pose: one joint move. Otherwise straight up to a
        safe height (fingertips 4 cm above the tower built so far), out of the tower's footprint at that height, across, down; a hand
        that must change its tilt does it high above its goal, never near the tower (a joint move from above the tower to a tilted
        grasp swept the top of the tower off). -> (motions, q_end) or None."""
        v = v or self.V_LINE
        jmax = jmax or self.JMAX_EMPTY
        if self.at_rest(arm, q_now):
            q_goal, ok = solve(self.arms, arm, p_goal, R_goal, q_now)
            if not ok:
                return None
            return [JointMove(q_goal, 1.0, v=self.V_MOVE, what="to_pre")], q_goal
        p_now, R_now = pose(self.arms, arm, q_now)
        if self.flags.get("level", 0) == 0 and p_now[2] > TZ + 0.10:
            # nothing built yet and the hand is high (a look pose): a joint move to above the goal, then straight down
            g_hi = np.asarray(p_goal, dtype=np.float64) + np.array([0.0, 0.0, 0.05])
            q_hi, ok = solve(self.arms, arm, g_hi, R_goal, q_now)
            if ok and self.obst is not None:
                ok = self.arms.path_clear(arm, q_now, q_hi, n=12, table_margin=0.02, obstacles=self.obst, obstacle_margin=0.015)
            if ok:
                down, ok = rot_line(self.arms, arm, q_hi, g_hi, p_goal, R_goal, 0.0, v, jmax)
                if ok:
                    return [JointMove(q_hi, 1.0, v=self.V_MOVE, what="to_above"), Traj(down, 1.0, what="transit_down")], down[-1]
        a_now, a_goal = closing_angle(R_now), closing_angle(R_goal)
        da = wrap(a_goal - a_now)
        p_goal = np.asarray(p_goal, dtype=np.float64)
        same = abs(tilt_of(R_now) - tilt_of(R_goal)) < 0.05 and float(np.abs(rz(da) @ R_now - R_goal).max()) < 0.05
        pts = [p_now]
        z_tab = self.table_top_under(None) + 0.03 + TIP
        if self.flags.get("level", 0) > 0 and self.inside_tower(p_now[0], p_now[1]):
            z_safe = max(p_now[2], self.tower_top() + 0.04 + TIP)
            pts.append(np.array([p_now[0], p_now[1], z_safe]))
            d = p_goal[:2] - p_now[:2]
            f = 1.0
            for k in range(1, 41):
                if not self.inside_tower(p_now[0] + d[0] * k / 40, p_now[1] + d[1] * k / 40):
                    f = k / 40
                    break
            pts.append(np.array([p_now[0] + d[0] * f, p_now[1] + d[1] * f, z_safe]))
        elif p_now[2] < z_tab:
            pts.append(np.array([p_now[0], p_now[1], z_tab]))
        z_g = max(z_min, p_goal[2], z_tab) + (0.0 if same else 0.03)
        g_hi = np.array([p_goal[0], p_goal[1], z_g])
        pts.append(g_hi)
        if same:
            yaws = [0.0] * (len(pts) - 2) + [da, da]
            tr, ok = poly_traj(self.arms, arm, q_now, pts + [p_goal], R_now, yaws + [da], v, jmax)
            if ok:
                return [Traj(tr, 1.0, what="transit")], tr[-1]
        tr, ok = poly_traj(self.arms, arm, q_now, pts, R_now, None, v, jmax)
        if not ok:
            # a far goal is out of reach at the safe height: up and out of the tower's footprint in straight lines, then one joint move
            tr, ok = poly_traj(self.arms, arm, q_now, pts[:-1], R_now, None, v, jmax) if len(pts) > 2 else ([q_now], True)
            if not ok:
                return None
            q_goal, ok = solve(self.arms, arm, p_goal, R_goal, tr[-1])
            if not ok:
                return None
            return [Traj(tr, 1.0, what="transit"), JointMove(q_goal, 1.0, v=self.V_MOVE, what="to_pre")], q_goal
        q_turn, ok = follow(self.arms, arm, g_hi, R_goal, tr[-1], iters=60)
        if not ok:
            q_turn, ok = solve(self.arms, arm, g_hi, R_goal, tr[-1])
            if not ok:
                return None
        down, ok = rot_line(self.arms, arm, q_turn, g_hi, p_goal, R_goal, 0.0, v, jmax)
        if not ok:
            return None
        return [Traj(tr, 1.0, what="transit"), JointMove(q_turn, 1.0, v=self.V_MOVE, what="turn"), Traj(down, 1.0, what="transit_down")], down[-1]

    def hand_options(self, arm, a_pick, a_place, tilts, lean_away):
        out = []
        for th in tilts:
            for ap in (a_place, a_place + math.pi):
                for ak in (a_pick, a_pick + math.pi):
                    sgn = 1.0
                    if th != 0.0 and lean_away:
                        nx = -math.sin(ap)
                        away = 1.0 if arm == 0 else -1.0
                        sgn = 1.0 if nx * away > 0 else -1.0
                    out.append((ak, ap, sgn, th))
        return out

    def grip_height(self, name):
        """Fingertip centre above the piece's underside when holding it: low on the piece (flat pieces need the tips near the table)."""
        return float(np.clip(0.27 * self.h(name), 0.0062, 0.010))

    def plan_pick_place(self, arm, name, target, q_now, tilts=(0.0,), stage=False, lean_away=False):
        """Plan for one arm: take piece `name` (closing axis across its short side) to target = (x, y, support z, closing-axis angle at
        the placement, modulo pi). -> dict of motions or None."""
        x, y, yaw = self.b[name]
        lo, width, h = self.dim[name]
        tx, ty, tz, ta = target
        a_pick = yaw + math.pi / 2
        hgrip = self.grip_height(name)
        g_open = open_for(min(0.088, width + 2 * self.MARGIN))
        drop = self.DROP_TABLE if tz <= TZ + 1e-6 else self.DROP
        carry_bottom = max(self.table_top_under(name), self.tower_top()) + self.CLEAR
        if tz <= TZ + 1e-6 and self.ok and min(abs(x - self.tx), abs(tx - self.tx)) > 0.5 * self.dim["long"][0] and x * tx > 0:
            carry_bottom = self.table_top_under(name) + self.CLEAR  # table to table on one side: the tower is not in the way
        _, R_now = pose(self.arms, arm, q_now)
        a_now = closing_angle(R_now)
        opts = self.hand_options(arm, a_pick, ta, tilts, lean_away)
        opts.sort(key=lambda o: (tilts.index(o[3]), round(abs(wrap(o[1] - o[0])), 2), abs(wrap(o[0] - a_now))))
        fails = []
        for ak, ap, sgn, th in opts:
            R_pick, R_place = hand(ak, sgn, th), hand(ap, sgn, th)
            dyaw = wrap(ap - ak)
            grip_pt = np.array([x, y, TZ + hgrip])
            at, pre = tcp_for(grip_pt, R_pick), tcp_for(np.array([x, y, TZ + h + self.PRE]), R_pick)
            why = (round(math.degrees(ak)), round(math.degrees(ap)), round(math.degrees(th)))
            seg = self.transit(arm, q_now, pre, R_pick, z_min=pre[2] + 0.01)
            if seg is None:
                fails.append((why, "transit"))
                continue
            app, q_pre = seg
            down, ok = rot_line(self.arms, arm, q_pre, pre, at, R_pick, 0.0, self.V_DOWN, self.JMAX_EMPTY)
            if not ok:
                fails.append((why, "down"))
                continue
            cz = carry_bottom + hgrip
            lift_pt = tcp_for(np.array([x, y, cz]), R_pick)
            place_grip = np.array([tx, ty, tz + drop + hgrip])
            above_grip = place_grip + np.array([0.0, 0.0, max(self.LOWER, cz - place_grip[2])])
            above, place = tcp_for(above_grip, R_place), tcp_for(place_grip, R_place)
            if stage:  # wait beside the tower at the carry height until the other hand has left the top
                stage_pt = tcp_for(np.array([tx + (-0.17 if arm == 0 else 0.17), ty, above_grip[2]]), R_place)
                pts, yaws = [at, lift_pt, stage_pt], [0.0, 0.0, dyaw]
            else:
                pts, yaws = [at, lift_pt, above], [0.0, 0.0, dyaw]
            carry, ok = poly_traj(self.arms, arm, down[-1], pts, R_pick, yaws, self.V_CARRY, self.JMAX_CARRY)
            if not ok:
                fails.append((why, "carry"))
                continue
            extra = None
            q_above = carry[-1]
            if stage:
                extra, ok = rot_line(self.arms, arm, carry[-1], stage_pt, above, R_place, 0.0, self.V_CARRY, self.JMAX_CARRY)
                if not ok:
                    fails.append((why, "to_tower"))
                    continue
                q_above = extra[-1]
            lower, ok = rot_line(self.arms, arm, q_above, above, place, R_place, 0.0, self.V_DOWN, self.JMAX_CARRY, v_min=0.0015)
            if not ok:
                fails.append((why, "lower"))
                continue
            back = place - 0.05 * R_place[:, 0]  # straight back along the approach
            back[2] = max(back[2], place[2] + 0.04)
            rise, ok = rot_line(self.arms, arm, lower[-1], place, back, R_place, 0.0, self.V_LINE, self.JMAX_EMPTY)
            if not ok:
                fails.append((why, "rise"))
                continue
            return {"th": th, "app": app, "down": down, "carry": carry, "extra": extra, "lower": lower, "rise": rise, "R_place": R_place, "ap": ap,
                    "g_open": g_open, "g_rel": g_open, "expect": reading_for(width), "target": target, "why": why}
        self.note("plan_fails", arm, name, fails[:6])
        return None

    def placed(self, name, target, ap):
        self.b[name] = [float(target[0]), float(target[1]), wrap_half(ap - math.pi / 2)]

    # ------------------------------------------------------------------ two-hand board moves
    def board_plan(self, name, target_xy, support_z):
        bx, by, byaw = self.b[name]
        lo, width, h = self.dim[name]
        g = max(0.04, 0.5 * lo - self.GRIP_IN)
        hgrip = float(np.clip(0.3 * h, 0.005, 0.008))
        lift_bottom = max(support_z, self.table_top_under(name)) + self.CLEAR + 0.01
        plan = {"name": name, "target": target_xy, "support_z": support_z, "g": g, "expect": reading_for(width)}
        for a, sx in ((0, -1.0), (1, 1.0)):
            gx, gy = bx + sx * g * math.cos(byaw), by + sx * g * math.sin(byaw)
            plan[a] = {"grip": np.array([gx, gy, TZ + hgrip]), "pre": np.array([gx, gy, TZ + h + self.PRE])}
        plan["dz_lift"] = lift_bottom - TZ
        plan["shift"] = np.array([target_xy[0] - bx, target_xy[1] - by, 0.0])
        plan["dz_place"] = support_z + self.DROP - TZ
        return plan

    def board_approach(self, arm, q_now, plan):
        """One hand to its grasp on the board (closing axis across the board), its whole carry checked. -> (motions, R, at) or None."""
        best = None
        byaw = self.b[plan["name"]][2]
        for a in (math.pi / 2, -math.pi / 2):
            R = hand(a + byaw, 1.0, 0.0)
            pre, at = tcp_for(plan[arm]["pre"], R), tcp_for(plan[arm]["grip"], R)
            seg = self.transit(arm, q_now, pre, R, z_min=pre[2] + 0.01)
            if seg is None:
                continue
            app, q_pre = seg
            down, ok = rot_line(self.arms, arm, q_pre, pre, at, R, 0.0, self.V_DOWN, self.JMAX_EMPTY)
            if not ok:
                continue
            p1 = at + np.array([0.0, 0.0, plan["dz_lift"]])
            p2 = p1 + plan["shift"]
            p3 = at + plan["shift"] + np.array([0.0, 0.0, plan["dz_place"]])
            tr, ok = poly_traj(self.arms, arm, down[-1], [at, p1, p2, p3], R, None, 0.02, None)
            if not ok:
                continue
            cost = float((q_pre - q_now).abs().max()) + 0.3 * float((tr[-1] - down[-1]).abs().max())
            if best is None or cost < best[0]:
                best = (cost, app + [Traj(down, 1.0, what="descend_board")], R, at, down[-1])
        if best is None:
            self.note("board_noplan", arm, plan["name"])
            return None
        return best[1], best[2], best[3], best[4]

    def board_carry(self, q, plan):
        """Both hands' lockstep carry (lift, across, down onto the support) and the rise after letting go."""
        pts = {}
        for a in (0, 1):
            at = plan[a]["at"]
            p1 = at + np.array([0.0, 0.0, plan["dz_lift"]])
            p2 = p1 + plan["shift"]
            p3 = at + plan["shift"] + np.array([0.0, 0.0, plan["dz_place"]])
            pts[a] = [at, p1, p2, p3]
        t0, t1, ok = dual_lines(self.arms, (q[0], q[1]), pts[0], pts[1], (plan[0]["R"], plan[1]["R"]), self.V_DUAL, 0.03)
        ups = {a: [pts[a][3], pts[a][3] + np.array([0.0, 0.0, 0.04])] for a in (0, 1)}
        u0, u1, _ = dual_lines(self.arms, (t0[-1], t1[-1]), ups[0], ups[1], (plan[0]["R"], plan[1]["R"]), self.V_LINE, 0.06)
        return t0, t1, u0, u1, ok

    def board_placed(self, plan):
        name = plan["name"]
        bx, by, byaw = self.b[name]
        self.b[name] = [bx + float(plan["shift"][0]), by + float(plan["shift"][1]), byaw]

    # ------------------------------------------------------------------ top phase
    def top_clear(self, arm, q):
        """The roof hand may go in once the plate is down and the other hand has moved away from the tower."""
        if not self.flags.get("plate_placed") or not self.flags.get(f"left_top{1 - arm}", True):
            return False
        p, _ = pose(self.arms, 1 - arm, q[1 - arm])
        return abs(p[0] - self.b["short"][0]) > 0.15

    def home_motions(self, arm, q):
        p_now, R_now = pose(self.arms, arm, q)
        out = []
        if p_now[2] < TZ + 0.2 and R_now[2, 0] < -0.5:  # hand pointing down near the tower: up first
            up = p_now.copy()
            up[2] = max(p_now[2] + 0.04, self.tower_top() + 0.05 + TIP)
            tr, ok = rot_line(self.arms, arm, q, p_now, up, R_now, 0.0, self.V_LINE, self.JMAX_EMPTY)
            if ok:
                out.append(Traj(tr, 1.0, what="up"))
        out.append(JointMove(self.q_home[arm], 1.0, v=self.V_MOVE, what="home"))
        return out

    def up_motion(self, arm, q, dz=0.05, grip=1.0):
        p, R = pose(self.arms, arm, q)
        tr, ok = rot_line(self.arms, arm, q, p, p + np.array([0.0, 0.0, dz]), R, 0.0, self.V_LINE, self.JMAX_EMPTY)
        return Traj(tr, grip, what="up") if ok else None
