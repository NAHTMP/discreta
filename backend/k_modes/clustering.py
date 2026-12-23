import random
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from .centroid import Centroid
from .data_point import DataPoint


@dataclass(frozen=True)
class ClusteringResult:
    """Detached snapshot. All cluster indices are zero-based."""

    assignments: Mapping[str | int, int]
    representatives: tuple[tuple[int, ...], ...]
    cluster_sizes: tuple[int, ...]
    empty_clusters: tuple[int, ...]
    objective: int
    insertion_count: int
    refinement_iterations: int
    converged: bool
    termination_reason: str
    seed: int
    objective_history: tuple[int, ...] | None


class Clustering:
    """Ordered binary observations, incremental insertion and fixed-data refinement.

    Keys are nonblank strings or integers. Feature lists/tuples contain only
    integer bits or booleans. A mapping cannot reveal previously overwritten keys.
    k, seed and max_iterations are built-in integers, excluding booleans.
    Sampling distinct observations may give identical modes and empty clusters.
    """

    def __init__(self, data_dict, k, seed=42, max_iterations=100):
        if not isinstance(data_dict, Mapping) or not data_dict:
            raise ValueError("Expected a nonempty mapping of identifiers to feature vectors.")
        if type(k) is not int or not 1 <= k <= len(data_dict):
            raise ValueError("k must be an integer between 1 and the observation count.")
        if type(seed) is not int:
            raise ValueError("seed must be an integer.")
        if type(max_iterations) is not int or max_iterations < 1:
            raise ValueError("max_iterations must be a positive integer.")
        self.k = k
        self.seed = seed
        self.max_iterations = max_iterations
        self.data_points_all = []
        for name, features in data_dict.items():
            if type(name) is not int and (type(name) is not str or not name.strip()):
                raise ValueError("Observation identifiers must be nonblank strings or integers.")
            point = DataPoint(name, features)
            if self.data_points_all and len(point.coordinates) != len(self.data_points_all[0].coordinates):
                raise ValueError(f"Inconsistent feature dimensions for observation {name!r}.")
            self.data_points_all.append(point)
        sample = random.Random(seed).sample(self.data_points_all, k)
        self._initial = tuple(p.coordinates for p in sample)
        self.centroids = [Centroid(vector) for vector in self._initial]

    def _assign(self, points):
        groups = {c: [] for c in self.centroids}
        for point in points:
            # Validated equal dimensions make packed values exact vector keys.
            closest = self._nearest.get(point._packed)
            if closest is None:
                # min selects the lowest index among equal distances.
                closest = min(self.centroids, key=point.distance)
                self._nearest[point._packed] = closest
            previous = point.assigned_centroid
            if closest is not previous:
                if previous is not None:
                    previous._adjust(point, -1)
                closest._adjust(point, 1)
                point.assign_to(closest)
            groups[closest].append(point)
        return groups

    def _update(self, groups):
        changed = False
        for centroid, members in groups.items():
            if centroid._update_from_counts(len(members)):
                changed = True
        if changed:
            # A change to any mode can change the winner, including on ties.
            self._nearest.clear()
        return changed

    def _insert(self, verbose):
        self._nearest = {}
        active = []
        for point in self.data_points_all:
            point.assigned_centroid = None
            active.append(point)
            groups = self._assign(active)
            self._update(groups)
            if verbose:
                print(f"Insertion {len(active)}: sizes {[len(g) for g in groups.values()]}")

    def _objective(self):
        return sum(p.distance(p.assigned_centroid) for p in self.data_points_all)

    def run(self, *, record_history=False, verbose=False):
        """Restart from the sampled modes. History starts at the full insertion state.

        Unchanged modes certify a fixed point under deterministic assignment.
        At the cap, reassign once for nearest labels. Modes may then be stale.
        History includes this final assignment-only cost when capped.
        """
        self.centroids = [Centroid(vector) for vector in self._initial]
        self._insert(verbose)
        history = [self._objective()] if record_history else None
        for iteration in range(1, self.max_iterations + 1):
            groups = self._assign(self.data_points_all)
            converged = not self._update(groups)
            if history is not None:
                history.append(self._objective())
            if verbose:
                print(f"Refinement {iteration}: sizes {[len(g) for g in groups.values()]}")
            if converged:
                break

        if not converged:
            groups = self._assign(self.data_points_all)
            if history is not None:
                history.append(self._objective())

        self._nearest.clear()
        indices = {c: i for i, c in enumerate(self.centroids)}
        labels = {p.name: indices[p.assigned_centroid] for p in self.data_points_all}
        sizes = tuple(len(groups[c]) for c in self.centroids)
        return ClusteringResult(
            assignments=MappingProxyType(labels),
            representatives=tuple(c.coordinates for c in self.centroids),
            cluster_sizes=sizes,
            empty_clusters=tuple(i for i, size in enumerate(sizes) if not size),
            objective=self._objective(),
            insertion_count=len(self.data_points_all),
            refinement_iterations=iteration,
            converged=converged,
            termination_reason="stable_representatives" if converged else "iteration_limit",
            seed=self.seed,
            objective_history=tuple(history) if history is not None else None,
        )
