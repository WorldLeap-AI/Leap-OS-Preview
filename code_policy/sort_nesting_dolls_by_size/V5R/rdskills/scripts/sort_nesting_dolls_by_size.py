"""'Arrange the five nesting dolls in a row from left to right, from smallest to largest.' (sort_nesting_dolls_by_size and its
random mode run this same code).

The set of things comes from the instruction's noun (SAM 3 on the head image, with common-sense synonyms of the noun) and from the scene:
the members of a nesting set look alike (same paint) and all differ in size, so among everything the prompts find the script takes the
N that look most alike. Sizes come from the coarse first look (head cone + monocular height), the precise shape of each one from a wrist
look just before it is grasped. The row (where it lies, which things can stay, the order of the moves, relay spots) is planned from the
perceived positions and the robot's reach (IK on the robot model); the moves run with both arms at once, each in its own zone of the
table. Then the head camera checks the row and what is out of place is redone until it is right; then both hands go home and the
script keeps looking from there (skills.work_until_done).
Helpers: _sort_nesting_dolls_by_size_row.py."""


from ..ground import script
from . import _sort_nesting_dolls_by_size_row as RW

WORDS = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7}


@script(r"arrange the (?P<count>\w+) (?P<noun>[a-z][a-z \-]*?) in a row from (?P<a>left|right) to (?:left|right),? "
        r"from (?:the )?(?P<first>smallest|largest|biggest|tallest|shortest) to")
def arrange_row_by_size(ctx, count, noun, a, first):
    n = WORDS.get(str(count).lower(), 5)
    small_first = str(first).lower() in ("smallest", "shortest")
    # walking along the row in the stated direction the sizes go the stated way: the smallest is at the left end (-x, the robot's left)
    # when the row runs left to right from the smallest, or right to left from the largest
    small_left = (str(a).lower() == "left") == small_first
    ctx.note("arrange", n, noun, "small at", "left" if small_left else "right")
    yield from RW.arrange(ctx, RW.prompts_for(noun), n, small_left=small_left)
