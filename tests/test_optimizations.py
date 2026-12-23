"""Independent checks for the exact DC-02.2 acceleration paths."""
import random
import unittest
from unittest.mock import patch

from backend.k_modes.centroid import Centroid
from backend.k_modes.clustering import Clustering
from backend.k_modes.point import Point


def mismatches(x, y):
    return sum(a != b for a, b in zip(x, y, strict=True))


class PackedTests(unittest.TestCase):
    def test_boundaries_and_leading_zeros(self):
        rng = random.Random(71)
        for width in (1, 10, 29, 30, 31, 32, 63, 64, 65, 128, 256, 1024):
            with self.subTest(width=width):
                x = (0,) + tuple(rng.choices([0, 1], k=width - 1))
                a = Point(x)
                self.assertEqual(a.coordinates, x)
                for y in ((1,) * width, (1,) + x[1:], (0,) * width):
                    self.assertEqual(a.distance(Point(y)), mismatches(x, y))
                with self.assertRaises(ValueError):
                    a.distance(Point((0,) + x))

    def test_packed_refresh(self):
        c = Centroid([0, 0, 1])
        p = Point([1, 1, 0])
        self.assertEqual(c.distance(p), 3)
        c.update([p])
        self.assertEqual(c.distance(p), 0)
        c.coordinates = (0, 1, 1)
        self.assertEqual(c.distance(p), 2)
        with self.assertRaises(ValueError):
            c.coordinates = [2]
        self.assertEqual(c.distance(p), 2)


class PrefixTests(unittest.TestCase):
    def test_stable_duplicate_cache(self):
        model = Clustering({i: [0, 1] for i in range(15)}, 3)
        with patch.object(Point, "distance", autospec=True, side_effect=Point.distance) as calls:
            result = model.run()
        # One miss against all three modes, plus one objective scan.
        self.assertEqual(calls.call_count, 3 + 15)
        self.assertEqual(result.cluster_sizes, (15, 0, 0))
        self.assertEqual(result.empty_clusters, (1, 2))
        self.assertFalse(model._nearest)

    def test_prefixes_and_refinement(self):
        rows = [(0, 1), (1, 0), (1, 1), (0, 0), (1, 1), (1, 1)]
        for seed in (42, 0, 7):
            for k in (1, 2, 4, 6):
                with self.subTest(seed=seed, k=k):
                    self.check_steps(rows, seed, k)

    def check_steps(self, rows, seed, k):
        state = random.getstate()
        model = Clustering(dict(enumerate(rows)), k, seed)
        modes = random.Random(seed).sample(rows, k)
        update = model._update
        history = []
        step = 0

        def observe(groups):
            nonlocal step
            step += 1
            active = rows[:step]
            labels = [min(range(k), key=lambda j: mismatches(x, modes[j])) for x in active]
            before = modes.copy()
            for j, c in enumerate(model.centroids):
                ids = [i for i, label in enumerate(labels) if label == j]
                self.assertEqual([p.name for p in groups[c]], ids)
                counts = [sum(rows[i][col] for i in ids) for col in range(2)]
                self.assertEqual(c._ones, counts)
                if ids:
                    modes[j] = tuple(int(v > len(ids) / 2) for v in counts)
            changed = update(groups)
            self.assertEqual([c.coordinates for c in model.centroids], modes)
            self.assertEqual(changed, before != modes)
            if changed:
                self.assertFalse(model._nearest)
            if step >= len(rows):
                history.append(sum(mismatches(x, modes[j]) for x, j in zip(active, labels)))
            return changed

        with patch.object(model, "_update", observe):
            result = model.run(record_history=True)
        self.assertEqual(result.objective_history, tuple(history))
        self.assertEqual(history, sorted(history, reverse=True))
        self.assertEqual(result, model.run(record_history=True))
        self.assertEqual(random.getstate(), state)
