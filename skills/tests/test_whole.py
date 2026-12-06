"""objects.whole_of: a part mask gives way to the whole one (CPU only; run with PYTHONPATH=<repo root>)."""
import numpy as np
from rdskills import objects as O
H, W = 120, 160
region = np.zeros((H, W), bool); region[30:90, 40:120] = True
whole = np.zeros((H, W), bool); whole[35:85, 45:115] = True          # the thing: 3500 px, inside the region
part = np.zeros((H, W), bool); part[50:70, 50:80] = True              # a part of it: 600 px
both = np.zeros((H, W), bool); both[35:85, 45:159] = True             # the thing and its neighbour: mostly outside the region
other = np.zeros((H, W), bool); other[95:110, 10:40] = True
# 1. the part scores higher and is wholly inside: associate takes it; whole_of goes to the whole
c = [(0.6, whole, "a b"), (0.9, part, "b"), (0.9, both, "a b"), (0.9, other, "b")]
k, ins = O.associate(c, region); assert k == 1, k
k2, ins2 = O.whole_of(c, region, k); assert k2 == 0 and ins2 == 1.0, (k2, ins2)
# 2. nothing contains the choice: unchanged
k3, ins3 = O.whole_of(c, region, 0); assert k3 == 0 and abs(ins3 - 1.0) < 1e-9
# 3. the only container is the thing plus its neighbour (outside the region): unchanged
c2 = [(0.9, part, "b"), (0.9, both, "a b")]
assert O.whole_of(c2, region, 0)[0] == 0
# 4. a container only slightly larger (the same thing, a looser mask) is not 'the whole'
loose = np.zeros((H, W), bool); loose[49:71, 49:81] = True
assert O.whole_of([(0.9, part, "b"), (0.5, loose, "a b")], region, 0)[0] == 0
# 5. two containers: the one associate would rank best
whole2 = np.zeros((H, W), bool); whole2[32:88, 42:118] = True
assert O.whole_of([(0.9, part, "b"), (0.4, whole, "a b"), (0.8, whole2, "a b")], region, 0)[0] == 2
print("whole_of ok")
