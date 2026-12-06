"""The learned corrections of store_laptop_and_headphones: one number per decision of the script, added to (or switching) what the
script would do by itself. All zero / absent = the plain script.

Where they come from: episodes of the plain script on held-out layouts were replayed from saved states of the simulator at the start
of each step (lid, front-edge pinch, hand-over, placing), each replay with one correction set drawn at random; the step's outcome was
read from simulator truth (training only: nothing here reads the simulator at run time), and the values kept are the ones the data
picked out. They are constants: no input of the policy changes.
"""

ACT = {
    # the lid's measured profile, taken lower / longer by these amounts. [src:rl] Chosen by outcome: replays from saved states at the
    # start of the lid (186 replays, both values drawn at random per replay; outcome = lid shut with the laptop still on its stand)
    # and at the start of the front-edge pinch (168 replays, the pinch height drawn at random; outcome = laptop lifted). The pinch
    # lifted best with the deck taken 9-13 mm lower than measured and worse on both sides; the lid's outcome did not depend on the
    # deck value between -20 and +11 mm, so one value serves both. The lid shut more often taken 18-37 mm longer than measured.
    "deck_dz": -0.011,
    "lid_dL": 0.024,
    # the lid push: drop in 5 cm (not 2.8 cm) behind the lid's back face; the hand may trail its command by 3 cm (not 1 cm) on the
    # way down and by 4.5 cm (not 1.5 cm) during the push before it counts as blocked; guarded motions start once the arm has settled
    "lid_off": 0.022,
    "lid_guard": 0.02,
    "sweep_guard": 0.03,
    "settle": 1.0,
    # finish the lid after the steadying hand has left (rise, wait, straight down onto the lid)
    "lid_finish": 1.0,
    # measure the vertical stand while the other hand hangs the headphones
    "rack_early": 1.0,
    # time: the push 1.8 times faster; the pushing hand goes to its place above the lid while the steadying hand is still on its way
    "lid_speed": 0.6,
    "lid_early": 1.0,
    # second round (seed 112 full episodes, fingertips in the laptop's own frame):
    # - the steadying hand and the pinching hand trail their commands by 12-16 mm at their approach speed with nothing in the way:
    #   the "blocked" limits of those approaches 8 -> 25 mm and 8 -> 20 mm (without this the steadying hand stopped 2 cm short of the
    #   front edge in 5 of 7 episodes and the laptop slid 2-5 cm during the push)
    "anchor_guard": 0.017,
    "lap_guard": 0.012,
    # - the steadying pinch closes to a small opening, not to zero
    "anchor_grip": 0.012,
    # - the push ends with the lid 10 degrees open (not 3): the steadying hand's upper finger lies under the lid's front edge, and
    #   pushing the lid down onto it broke the physics; the rest of the way is the straight press after that hand has left
    "lid_th_end": 7.0,
    # - paths that end against something wait 6 steps at their end, not 30
    "path_cap": 6.0,
    # - time savers (the timeline of the episodes that placed the laptop but were not home in time): shorter waits before
    #   guarded motions, the two long joint moves of the left hand faster, the right hand goes back from its top look while the
    #   left one already goes for the front edge, the carry / the way down / the left hand's way out faster, a shorter rise
    "fast": 1.0,
    # - more places on the lid to push at when the usual ones are out of the arm's reach
    "lid_more": 1.0,
    # - the vertical stand's mask is the union of the parts SAM cuts it into (its two ridges): with one ridge alone the centre was
    #   14 mm off the slot in 9 of 46 measurements; with the union 15 of 18 are within 5 mm
    "rack_union": 1.0,
    # third round (acct1, seeds 110-117, 120, 121 for development):
    # (the size-aware pick of the vertical stand, the switch of rounds 3-5, is removed: user ruling of 2026-11-17)
    # - where the right arm has no plan to push the lid (laptop too far to its right), the steadying hand first slides the laptop
    #   2-5 cm to the left (main script DRAG_SHIFTS; planning alone: a push is found after the slide for 17 of 17 such lid starts;
    #   replayed from the lid's start on 8 of them: slid with the hold kept in 8, lid shut with the laptop on its stand in 5)
    #   Fifth round: off. The away-pointing hands below find the push without moving the laptop; with the slide on, held-out
    #   episodes got more lids shut but no more laptops placed (seeds 118 / 119: 13 slides, 1 more success).
    "lid_drag": 0.0,
    # fifth round (code5, 11-17; development on seeds 110-121, all used before):
    # - where the plain search has no push for the lid (the laptop stands right of x = 0.06: 23 of 73 standard held-out episodes),
    #   hands that point away from the robot are tried (main script LID_AWAY; planning alone on 155 lids measured in those episodes:
    #   a push for 155, plain search 124)
    "lid_away": 1.0,
    # - a lid measured far outside a laptop's size is not pushed (main script LID_SANE_*)
    "lid_sane": 1.0,
    # - the hand-over: the head camera looks at the laptop held out and the taking hand pinches its back edge 6.2 cm deep from
    #   where that edge is seen (_laptop.py TAKE_HOLD: shallow holds swung in the carry and never ended standing)
    "take_look": 1.0,
    # - the way into the vertical stand by touch (sixth round): down until the laptop meets something, then feel across for a lower
    #   surface where it may stand on a wall (_laptop.py EDGE_ABOVE ... SEAT_ACROSS). [src:hand-set] switch
    "seat": 2.0,
    # - time: the closings of the fingers on the laptop wait 9-11 steps at most, not 14 (_laptop.py close_cap), and the carry
    #   starts 8 steps into the giving hand's way out instead of after it (CARRY_WAIT)
    "fast2": 1.0,
    # sixth step (after the hold-out of the fifth step; development on seeds 116-119, 122, 123, all used before; truth traces
    # of the frozen fifth-step code):
    # - the hand-over: the taking hand waits 12 cm above its place behind the laptop's back edge while the laptop is brought in,
    #   and comes down when the laptop is there and has been looked at (_laptop.py TAKE_HIGH). With both hands moving in at the
    #   same height the laptop ran into the taking hand's lower finger in 8 of 18 hand-overs and ended turned 22-51 degrees in the
    #   giving hand (the "turned laptop" the fifth step's look was made for), or was knocked out of it. With the wait: 0 of 18
    #   turned more than 15 degrees.
    "take_high": 1.0,
    # - the vertical stand: its rectangle is fitted to the lowest layer of its hull (_see.py rack_shape: turned 0.5 degrees in the
    #   median against 4.7 for the rectangle of all points, on 53 saved hulls). (An assumed height for a stand whose top was not
    #   measured, the second switch of round 5 here, is removed: user ruling of 2026-11-17.) [src:rl] switch
    "rack_foot": 1.0,
    # - a lid profile that is not a laptop's is fitted again on the largest connected part of the screen's hull (_see.py
    #   lid_shape_sane; replayed on 208 saved hulls: 12 unusable fits -> 3, the others unchanged)
    "lid_refit": 1.0,
    # - a push low on the lid is replaced by an away-pointing hand near its top edge where there is one (main script LID_TOP_RHO)
    "lid_top": 1.0,
    # sixth round: a hand stopped on its way down behind the lid backs up and comes down once more, the push planned again for the
    # lid moved back to where the fingers met it (or, stopped lower down, for the other family of hand poses)
    "lid_retry": 1.0,
    # sixth round: a lid that was not measured because the side view's mask held only a part of the laptop: that view again as
    # the union of the parts
    "lid_union": 1.0,
    # sixth round: the end in the shared check / reset / repair loop (2 = on; 1 = development: one look noted, then the old ending)
    "end_check": 2.0,  # [src:hand-set] switch
    # seventh step (time; the next candidate after the sixth): episodes with the headphones on the right (the other hand has to
    # move them over) reached the laptop too late in 26 of 28 held-out episodes.
    # - headphones seen at x >= 0.14 m by the head camera: the other hand moves them over at once and measures the lid and the
    #   stand afterwards, while they are hung; the hanging hand may come 8 steps after the other one has let go
    "relay_x": 0.14,  # [src:rl] round 5: headphones seen at head-camera x >= 0.14 m were beyond the hanging hand's reach in 28 of 28 development episodes
    "rack_after_relay": 1.0,
    # - the carry starts while the giving hand backs out (the overlap of the fifth step never ran: _laptop.py GIVE_CLEAR), and the
    #   pushing hand rises 5 cm, not 10, before its top look
    "carry_early": 1.0,
    "lid_up_short": 1.0,
    # - the steadying hand goes to the front edge over a place 8 cm above it (not by way of its waiting pose), and stays 7 cm in
    #   front of the edge after the lid, for the front-edge pinch
    "anchor_up": 1.0,
    "left_stay": 1.0,
    # push100 (p_laptop, 12-01): an empty front-edge pinch is tried again at the height a touch on the laptop's top gives (_laptop.py touch_top); a top look after the
    # push that does not see a shut laptop is taken once more from other heights (main script top_look_again). [src:hand-set] switches
    "pinch_touch": 1.0,
    "lid_again": 1.0,
    # push100 (p_laptop): the hand that hung the headphones rises over the stand before it moves on (main script hp_clear)
    "hp_clear": 1.0,  # [src:hand-set] switch
    # push100 (p_laptop): the vertical stand among the low candidates is scored in the wrist images by the instruction's whole phrase
    # for it, not also by its head noun (main script see_all). [src:rl] switch: compared on saved observation-pose images, the picks
    # scored against the simulator's truth (labels only), see there
    "rack_phrase": 1.0,
    # push100 (p_laptop): ways to looks at other things keep clear of the laptop (main script go_look). [src:hand-set] switch
    "look_clear": 1.0,
    # push100 (p_laptop): the last press on the lid over the middle of the laptop, not over its front edge (main script close_lid). [src:hand-set] switch
    "press_mid": 1.0,
    # push100 (p_laptop): a vertical stand the laptop has no way into (no hand-over plan) is replaced by the next candidate the phrase
    # was found on (main script measure_rack). [src:hand-set] switch
    "rack_reach": 1.0,
    # push100 (p_laptop): a top look that reads the pushed lid as open no longer makes the script give the laptop up (main script
    # right_lid). [src:hand-set] switch
    "open_go": 1.0,
    # o_laptop (12-04, Verified): the lid is pushed shut by the right hand alone as soon as it is above the lid, while the left hand
    # hangs the headphones (user ruling 12-02: the two may run in parallel; the official demonstrations push the lid one-handed).
    # Before, the right hand waited about 150 steps for the left hand to come and steady the laptop. [src:hand-set] switch
    "lid_solo": 1.0,
    # in the code but off:
    # - "hp_air" (main script handover_cup): the other hand holds the headphones out in the air by one ear cup, lying as they lay,
    #   and the hanging hand takes the other cup from above. First development batch (4 episodes): the two hands collide - each
    #   gripper is 20 cm wide along its closing axis 7 cm above the fingertips, the closing axes of two cup holds point at each
    #   other, and the cups are 15 cm apart (robot model: nearest body spheres -13 .. -38 mm). The demonstrations hand over with
    #   the headphones upright and the hands on opposite sides of them; that needs its own grasp and hang plans.
    # - "lid_by_left" (the hanging hand measures the lid while it waits for the headphones): no viewpoint from the laptop's left
    #   side in 3 of 3 development episodes (the headphone stand is there)
    # - "take_dn" (the taking hand a few mm below the laptop's mid-plane, so that its upper finger meets the laptop first): at
    #   -4.5 mm both fingers ended on the laptop in 18 of 18 takes, but on 21 paired development layouts no more laptops ended
    #   standing (11 against 13); "present_fix" (the giving hand turns a turned laptop back): its wrist cannot turn that way there
    # - "lap_late" 30 (a later start of the laptop's way), "lid_solo"
    # - (not a constant) the headphones' three guarded paths (grasp descent, slide over the plate, lowering) are judged from their
    #   first step again, as in V3R: the guard's 6-step warm-up ("settle") was learned on the laptop's paths only (_act.py lag_guard)
    # - (the off switches "take_centre", "ins_across", "ins_lean" and "present_fix", and the reading regressions they used, were
    #   removed in the sixth round: none of them was on in a frozen version.)
}
