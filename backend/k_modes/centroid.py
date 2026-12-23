from .point import Point


class Centroid(Point):
    def __init__(self, coordinates):
        super().__init__(coordinates)
        self._ones = [0] * len(self.coordinates)

    def _adjust(self, point, delta):
        """Add or remove one observation when its membership changes."""
        for i, bit in enumerate(point.coordinates):
            self._ones[i] += delta * bit

    def update(self, data_points):
        """Keep empty modes unchanged and choose zero on a tied coordinate."""
        size = len(data_points)
        if any(len(p.coordinates) != len(self.coordinates) for p in data_points):
            raise ValueError("Mode updates require equal vector dimensions.")
        self._ones = [sum(p.coordinates[i] for p in data_points)
                      for i in range(len(self.coordinates))]
        return self._update_from_counts(size)

    def _update_from_counts(self, size):
        if not size:
            return False
        mode = tuple(int(2 * ones > size) for ones in self._ones)
        changed = mode != self.coordinates
        if changed:
            self.coordinates = mode
        return changed

    def __repr__(self):
        return f"Centroid(coordinates={self.coordinates})"
