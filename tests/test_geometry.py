import unittest
from itertools import product

from backend.k_modes.centroid import Centroid
from backend.k_modes.point import Point


class DistanceTests(unittest.TestCase):
    def test_counts(self):
        p = Point([0, 1, 0])
        self.assertEqual(p.distance(p), 0)
        self.assertEqual(p.distance(Point([1, 0, 1])), 3)
        self.assertEqual(p.distance(Point([1, 1, 0])), 1)

    def test_metric(self):
        points = [Point(x) for x in product(range(2), repeat=3)]
        for a, b, c in product(points, repeat=3):
            self.assertEqual(a.distance(b), b.distance(a))
            self.assertLessEqual(a.distance(c), a.distance(b) + b.distance(c))

    def test_incompatible(self):
        with self.assertRaises(ValueError):
            Point([0]).distance(Point([0, 0]))
        with self.assertRaises(TypeError):
            Point([0]).distance([0])


class ModeTests(unittest.TestCase):
    def test_empty(self):
        c = Centroid([1])
        self.assertFalse(c.update([]))
        self.assertEqual(c.coordinates, (1,))

    def test_dimension(self):
        with self.assertRaises(ValueError):
            Centroid([1]).update([Point([1, 0])])

    def test_all_small_modes(self):
        candidates = list(product(range(2), repeat=2))
        for size in range(1, 5):
            for rows in product(candidates, repeat=size):
                def cost(c):
                    return sum(abs(x - y) for row in rows for x, y in zip(row, c))

                # Lexicographically first minimizer selects zero for tied bits.
                expected = min(candidates, key=cost)
                c = Centroid([1, 1])
                changed = c.update([Point(row) for row in rows])
                self.assertEqual(c.coordinates, expected)
                self.assertEqual(changed, expected != (1, 1))
