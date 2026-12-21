"""Compute per-block input intervals and optimal output bands for a row budget."""
from collections import deque


def intervals(height, start, end, extrema, schedule):
    """Backward reachability, using inclusive lower and exclusive upper bounds."""
    if schedule == 'uniform':
        # A shrinking halo with the same worst-case radius in each block.
        d = max(abs(v) for pair in extrema for v in pair)
        extrema = [(-d, d)] * len(extrema)
    if schedule == 'symmetric':
        radii = [max(abs(a), abs(b)) for a, b in extrema]
        extrema = [(-r, r) for r in radii]
    bounds = [(start, end)]
    for lo, hi in reversed(extrema):
        # Clamp centers first, then extend by the two extreme taps.
        start = max(0, min(height-1, start + lo) - 1)
        end = min(height, max(0, end - 1 + hi) + 2)
        bounds.append((start, end))
    return bounds[::-1]


def partition(height, budget, extrema, schedule='pullback'):
    """Minimize total hidden rows, breaking ties by number of bands. O(height * depth).

    For [i,j), each layer uses [L(i),U(j)). L and U are nondecreasing.
    Candidate i has j-independent key D(i)-sum L(i); all infeasible i form a prefix.
    An equal or cheaper later candidate therefore dominates the earlier one.
    """
    queue = deque()
    parent = []
    work = bands = 0
    for i in range(height):
        bounds = intervals(height, i, i + 1, extrema, schedule)[1:]
        lower, upper = zip(*bounds)
        value = (work - sum(lower), bands)
        while queue and value <= queue[-1][0]:
            queue.pop()
        queue.append((value, i, lower))
        while queue and any(u - l > budget for l, u in zip(queue[0][2], upper)):
            queue.popleft()
        if not queue:
            raise ValueError(f'Budget {budget} too small for output row {i}')
        (score, prev_bands), start, _ = queue[0]
        work, bands = score + sum(upper), prev_bands + 1
        parent.append(start)
    result = []
    j = height
    while j:
        i = parent[j - 1]
        result.append(intervals(height, i, j, extrema, schedule))
        j = i
    return result[::-1]
