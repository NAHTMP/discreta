"""Run from the repository root with python -m benchmarks.core."""
import gc
import hashlib
import random
import statistics
import tracemalloc
from time import perf_counter_ns as clock

from unittest.mock import patch

from backend.k_modes.clustering import Clustering
from backend.k_modes.point import Point


# n, d, k, number of patterns (zero for unrestricted), noise, seed, order
CASES = {
    "small": (25, 10, 3, 0, .15, 42, "mixed"),
    "dense": (100, 32, 3, 0, .45, 17, "mixed"),
    "repeat": (100, 32, 3, 5, .45, 17, "mixed"),
    "grouped": (100, 32, 3, 0, .04, 17, "grouped"),
    "reverse": (100, 32, 3, 0, .45, 17, "reverse"),
    "wide": (100, 128, 5, 0, .45, 7, "mixed"),
    "widest": (100, 256, 2, 0, .20, 9, "mixed"),
    "many": (100, 32, 10, 0, .45, 17, "mixed"),
    "medium": (300, 64, 5, 0, .35, 42, "mixed"),
    "stable": (300, 64, 5, 5, 0, 42, "mixed"),
    "large": (1000, 10, 3, 0, .45, 42, "mixed"),
}


def dataset(case):
    n, d, k, patterns, noise, seed, order = case
    rng = random.Random(seed)
    centers = [tuple(rng.randrange(2) for _ in range(d)) for _ in range(k)]
    pool = [tuple(bit ^ int(rng.random() < noise) for bit in centers[i % k])
            for i in range(patterns or n)]
    ids = list(range(n))
    rng.shuffle(ids)
    if order == "grouped":
        ids.sort(key=lambda i: i % k)
    if order == "reverse":
        ids.reverse()
    return {i: pool[i % len(pool)] for i in ids}


def measure(cls, case, repeats=3):
    data = dataset(case)
    args = data, case[2], case[5]
    expected = cls(*args).run()
    samples = []
    for _ in range(repeats):
        gc.collect()
        start = clock()
        model = cls(*args)
        initialized = clock()
        result = model.run()
        end = clock()
        assert result == expected
        samples.append(((end - start) / 1e6, (initialized - start) / 1e6))
        del model, result

    gc.collect()
    tracemalloc.start()
    cls(*args).run()
    peak = tracemalloc.get_traced_memory()[1] / 1024
    tracemalloc.stop()

    # Separate diagnostic runs keep wrappers out of the headline timings.
    phases = []
    for _ in range(repeats):
        model = cls(*args)
        insert, update, assign = model._insert, model._update, model._assign
        insertion = updates = refinement = changes = 0
        refining = False

        def timed_insert(verbose):
            nonlocal insertion, refining
            start = clock()
            insert(verbose)
            insertion = clock() - start
            refining = True

        def timed_assign(points):
            nonlocal refinement
            start = clock()
            groups = assign(points)
            if refining:
                refinement += clock() - start
            return groups

        def timed_update(groups):
            nonlocal updates, refinement, changes
            start = clock()
            changed = update(groups)
            elapsed = clock() - start
            updates += elapsed
            changes += int(changed)
            if refining:
                refinement += elapsed
            return changed

        model._insert = timed_insert
        model._update = timed_update
        model._assign = timed_assign
        assert model.run() == expected
        phases.append((insertion / 1e6, refinement / 1e6, updates / 1e6))
        del model._insert, model._update, model._assign

    times, init = zip(*samples)
    med = statistics.median(times)
    mad = statistics.median(abs(t - med) for t in times)
    # Count assignment calls separately from the single final objective scan.
    calls = 0
    distance = Point.distance

    def counted(point, other):
        nonlocal calls
        calls += 1
        return distance(point, other)

    with patch.object(Point, "distance", counted):
        assert cls(*args).run() == expected
    fingerprint = hashlib.sha256(repr(expected).encode()).hexdigest()[:12]
    n = len(data)
    passes = expected.refinement_iterations + int(not expected.converged)
    requests = case[2] * (n * (n + 1) // 2 + n * passes)
    metrics = [med, mad, peak, statistics.median(init), *map(statistics.median, zip(*phases))]
    return [*(round(x, 3) for x in metrics), len(set(data.values())), changes,
            requests, calls - n, expected.objective, fingerprint]


if __name__ == "__main__":
    print("case median_ms MAD_ms peak_KiB init_ms insert_ms refine_ms update_ms "
          "unique changed_passes logical_assignment_distances actual_distances objective digest")
    for name, case in CASES.items():
        print(name, *measure(Clustering, case), flush=True)
