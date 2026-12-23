"""Exact binary Hamming statistics for a completed model and its latest result."""

from math import fsum


def _distance_sum(vector, centroid, size):
    # The fitted core maintains these counts even on a final assignment-only step.
    return sum(size - ones if bit else ones
               for bit, ones in zip(vector, centroid._ones, strict=True))


def hamming_errors(model, result):
    """Return mean error, normalized error and objectives in cluster index order."""
    n = result.insertion_count
    d = len(result.representatives[0])
    costs = tuple(
        _distance_sum(vector, centroid, size)
        for vector, centroid, size in zip(
            result.representatives, model.centroids, result.cluster_sizes, strict=True
        )
    )
    if sum(costs) != result.objective:
        raise ValueError("Cluster objectives disagree with the fitted result.")
    return result.objective / n, result.objective / (n * d), costs


def hamming_silhouette(model, result):
    """Mean silhouette in binary feature space, or None when undefined."""
    sizes = result.cluster_sizes
    populated = [j for j, size in enumerate(sizes) if size]
    n = result.insertion_count
    if not 2 <= len(populated) < n:
        return None

    def score(point):
        own = result.assignments[point.name]
        if sizes[own] == 1:
            return 0.0
        # Self-distance contributes zero, so only the denominator changes.
        a = _distance_sum(point.coordinates, model.centroids[own], sizes[own]) / (sizes[own] - 1)
        b = min(
            _distance_sum(point.coordinates, model.centroids[j], sizes[j]) / sizes[j]
            for j in populated if j != own
        )
        scale = max(a, b)
        return (b - a) / scale if scale else 0.0

    return fsum(score(point) for point in model.data_points_all) / n
