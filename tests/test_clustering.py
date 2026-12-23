import io
import random
import unittest
from contextlib import redirect_stdout
from dataclasses import FrozenInstanceError
from itertools import product

from backend.k_modes.clustering import Clustering


STALE = dict(enumerate([(0, 1), (1, 0), (1, 1), (0, 0), (1, 1), (1, 1)]))
PLATEAU = dict(enumerate([(1, 0, 0), (1, 0, 0), (1, 1, 0), (1, 0, 1),
                          (1, 1, 0), (1, 0, 1), (0, 1, 0)]))


def distance(x, y):
    return sum(abs(a - b) for a, b in zip(x, y, strict=True))


class ValidationTests(unittest.TestCase):
    def test_dataset(self):
        for data in (None, {}, [], {None: [1]}, {" ": [1]}, {"": [1]},
                     {False: [1]}, {0: [0], 1: [1, 0]}):
            with self.subTest(data=data), self.assertRaises(ValueError):
                Clustering(data, 1)

    def test_features(self):
        for vector in (None, [], (), [None], [2], [-1], [1.0], ["0"], "01", [float("nan")]):
            with self.subTest(vector=vector), self.assertRaises(ValueError):
                Clustering({"a": vector}, 1)

    def test_parameters(self):
        for bad in (None, True, "1", 1.0, 0, -1):
            with self.assertRaises(ValueError):
                Clustering(STALE, bad)
            with self.assertRaises(ValueError):
                Clustering(STALE, 1, max_iterations=bad)
            if type(bad) is not int:
                with self.assertRaises(ValueError):
                    Clustering(STALE, 1, seed=bad)
        with self.assertRaises(ValueError):
            Clustering(STALE, 7)


class ClusteringTests(unittest.TestCase):
    def check_result(self, data, result):
        reps = result.representatives
        self.assertEqual(list(result.assignments), list(data))
        groups = [[] for _ in reps]
        total = 0
        for key, row in data.items():
            costs = [distance(row, c) for c in reps]
            label = result.assignments[key]
            self.assertEqual(label, costs.index(min(costs)))
            total += costs[label]
            groups[label].append(row)
        self.assertEqual(result.objective, total)
        self.assertEqual(result.cluster_sizes, tuple(map(len, groups)))
        self.assertEqual(result.empty_clusters, tuple(i for i, g in enumerate(groups) if not g))
        self.assertEqual(result.insertion_count, len(data))
        history = result.objective_history
        self.assertEqual(history[-1], total)
        self.assertEqual(history, tuple(sorted(history, reverse=True)))
        if result.converged:
            for c, group in zip(reps, groups):
                if group:
                    candidates = product(range(2), repeat=len(c))
                    expected = min(candidates, key=lambda v: sum(distance(x, v) for x in group))
                    self.assertEqual(c, expected)

    def test_exhaustive_small_datasets(self):
        vectors = list(product(range(2), repeat=2))
        for n in range(1, 5):
            for rows in product(vectors, repeat=n):
                data = dict(enumerate(rows))
                for k in range(1, n + 1):
                    r = Clustering(data, k, max_iterations=10).run(record_history=True)
                    self.assertTrue(r.converged)
                    self.assertTrue(1 <= r.refinement_iterations <= 10)
                    self.check_result(data, r)

    def test_stale_assignment_regression(self):
        model = Clustering(STALE, 2)
        model._insert(False)
        self.assertEqual([c.coordinates for c in model.centroids], [(1, 1), (0, 1)])
        self.assertIs(model.data_points_all[3].assigned_centroid, model.centroids[0])
        self.assertGreater(distance(STALE[3], (1, 1)), distance(STALE[3], (0, 1)))
        r = model.run(record_history=True)
        self.assertTrue(r.converged)
        self.assertEqual(r.termination_reason, "stable_representatives")
        self.assertEqual(r.objective_history, (3, 2, 2))
        self.check_result(STALE, r)

    def test_cap_and_equal_cost_transition(self):
        capped = Clustering(PLATEAU, 2, max_iterations=1).run(record_history=True)
        self.assertFalse(capped.converged)
        self.assertEqual(capped.termination_reason, "iteration_limit")
        self.assertEqual(capped.refinement_iterations, 1)
        self.assertEqual(capped.objective_history, (3, 3, 3))
        self.check_result(PLATEAU, capped)
        r = Clustering(PLATEAU, 2).run(record_history=True)
        self.assertTrue(r.converged)
        self.assertEqual(r.refinement_iterations, 2)
        self.check_result(PLATEAU, r)

    def test_duplicate_modes_and_first_tie(self):
        r = Clustering({"a": [1], "b": [True]}, 2).run()
        self.assertEqual(r.cluster_sizes, (2, 0))
        self.assertEqual(r.empty_clusters, (1,))
        self.assertEqual(r.representatives, ((1,), (1,)))

    def test_one_feature_and_cluster(self):
        r = Clustering({0: [True], 1: [False]}, 1).run()
        self.assertEqual(r.representatives, ((0,),))
        self.assertEqual(r.objective, 1)

    def test_random_isolation_and_reproducibility(self):
        state = random.getstate()
        for seed in (0, -1, 42):
            model = Clustering(STALE, 2, seed=seed)
            expected = random.Random(seed).sample(list(STALE.values()), 2)
            self.assertEqual([c.coordinates for c in model.centroids], expected)
            first = model.run()
            self.assertEqual(first.seed, seed)
            self.assertEqual(first, model.run())
            self.assertEqual(first, Clustering(STALE, 2, seed=seed).run())
        self.assertEqual(random.getstate(), state)

    def test_snapshot(self):
        data = {"a": [True]}
        model = Clustering(data, 1)
        data["a"][0] = False
        r = model.run()
        self.assertEqual(r.seed, 42)
        self.assertIsNone(r.objective_history)
        with self.assertRaises(TypeError):
            r.assignments["a"] = 1
        with self.assertRaises(FrozenInstanceError):
            r.objective = 10
        model.centroids[0].coordinates = (0,)
        model.run()
        self.assertEqual(r.representatives, ((1,),))

    def test_output_opt_in(self):
        output = io.StringIO()
        with redirect_stdout(output):
            model = Clustering(STALE, 2)
            model.run()
            self.assertEqual(output.getvalue(), "")
            model.run(verbose=True)
        self.assertIn("Refinement", output.getvalue())
        self.assertTrue(output.getvalue().isascii())
