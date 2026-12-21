"""Compare the linear planner with exhaustive cuts and direct enumeration of stencil reads."""
import random
import unittest

from .bands import intervals, partition


class BandTest(unittest.TestCase):
    def test_asymmetric_endpoints(self):
        h = 9
        for lo, hi in [(0, 0), (-4, 1), (2, 3), (-4, -1)]:
            def clip(i):
                return max(0, min(h-1, i))
            for a in range(h):
                for b in range(a+1, h+1):
                    ref = [clip(clip(p+d)+t) for p in range(a,b)
                           for d in (lo,hi) for t in (-1,0,1)]
                    actual = intervals(h, a, b, [(lo,hi)], 'pullback')[0]
                    self.assertEqual(actual, (min(ref), max(ref)+1))

    def test_optimal_cuts(self):
        rng = random.Random(5)
        for _ in range(35):
            h = rng.randrange(2,10)
            limit = rng.randrange(1, h+1)
            shifts = [tuple(sorted([rng.randrange(-3,4),rng.randrange(-3,4)]))
                      for _ in range(rng.randint(1,4))]
            candidates = []
            for mask in range(1 << (h-1)):
                cuts = [0] + [j for j in range(1,h) if mask & (1 << (j-1))] + [h]
                sizes = [y-x for a,b in zip(cuts,cuts[1:])
                         for x,y in intervals(h,a,b,shifts,'pullback')[1:]]
                if max(sizes) <= limit:
                    candidates.append((sum(sizes), len(cuts)-1))
            if candidates:
                bands = partition(h,limit,shifts)
                self.assertEqual([i for seg in bands for i in range(*seg[-1])], list(range(h)))
                sizes = [y-x for seg in bands for x,y in seg[1:]]
                self.assertLessEqual(max(sizes),limit)
                self.assertEqual((sum(sizes), len(bands)), min(candidates))
            else:
                with self.assertRaises(ValueError):
                    partition(h,limit,shifts)
