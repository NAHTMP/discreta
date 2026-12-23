import unittest
from dataclasses import replace
from itertools import product
from types import SimpleNamespace

from backend.evaluation import hamming_errors, hamming_silhouette
from backend.k_modes.clustering import Clustering


def pairwise(data, labels):
    groups = set(labels.values())
    if not 2 <= len(groups) < len(data):
        return None
    scores = []
    for key, row in data.items():
        distances = {j: [] for j in groups}
        for other, vector in data.items():
            if key != other:
                distances[labels[other]].append(sum(x != y for x, y in zip(row, vector)))
        own = distances.pop(labels[key])
        if not own:
            scores.append(0)
            continue
        a = sum(own) / len(own)
        b = min(sum(group) / len(group) for group in distances.values())
        scores.append((b - a) / max(a, b) if a or b else 0)
    return sum(scores) / len(scores)


class EvaluationTests(unittest.TestCase):
    def test_errors(self):
        model = Clustering({0: [1, 0], 1: [1, 1], 2: [0, 0]}, 1)
        result = model.run()
        self.assertEqual(hamming_errors(model, result), (2 / 3, 1 / 3, (2,)))
        with self.assertRaises(ValueError):
            hamming_errors(model, replace(result, objective=0))

    def test_perfect_repetitions_and_empty_clusters(self):
        model = Clustering({0: [0], 1: [0], 2: [1], 3: [1]}, 4)
        result = model.run()
        self.assertEqual(len(result.empty_clusters), 2)
        self.assertEqual(hamming_errors(model, result), (0, 0, (0, 0, 0, 0)))
        self.assertEqual(hamming_silhouette(model, result), 1)

    def test_singleton(self):
        model = Clustering({0: [0], 1: [0], 2: [1]}, 3)
        self.assertAlmostEqual(hamming_silhouette(model, model.run()), 2 / 3)

    def test_undefined(self):
        for k in (1, 2):
            model = Clustering({0: [0], 1: [1]}, k)
            self.assertIsNone(hamming_silhouette(model, model.run()))

    def test_overlapping_groups_and_zero_denominator(self):
        # Prescribe labels to exercise overlap even when deterministic ties
        # would normally keep identical observations in the same cluster.
        for bits, expected in [([0, 1, 0, 1], -0.5), ([0, 0, 0, 0], 0)]:
            model = Clustering(dict(enumerate([[b] for b in bits])), 2)
            for j, c in enumerate(model.centroids):
                c.update(model.data_points_all[2*j:2*j+2])
            result = SimpleNamespace(assignments=(0, 0, 1, 1), cluster_sizes=(2, 2), insertion_count=4)
            self.assertAlmostEqual(hamming_silhouette(model, result), expected)

    def test_pairwise_reference_and_cluster_sums(self):
        vectors = list(product(range(2), repeat=2))
        for rows in product(vectors, repeat=4):
            data = dict(enumerate(rows))
            model = Clustering(data, 3, max_iterations=1)
            result = model.run()
            before = repr(result)
            mean, normalized, costs = hamming_errors(model, result)
            direct = [0, 0, 0]
            for key, row in data.items():
                j = result.assignments[key]
                direct[j] += sum(a != b for a, b in zip(row, result.representatives[j]))
            self.assertEqual(tuple(direct), costs)
            self.assertEqual(sum(costs), result.objective)
            self.assertEqual(mean, sum(direct) / 4)
            self.assertTrue(0 <= normalized <= 1)
            score = hamming_silhouette(model, result)
            expected = pairwise(data, result.assignments)
            if expected is None:
                self.assertIsNone(score)
            else:
                self.assertAlmostEqual(score, expected)
                self.assertTrue(-1 <= score <= 1)
            self.assertEqual(before, repr(result))
