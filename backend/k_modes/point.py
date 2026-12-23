class Point:
    """A nonempty binary list or tuple, copied into an immutable integer tuple."""

    def __init__(self, coordinates):
        self.coordinates = coordinates

    @property
    def coordinates(self):
        return self._coordinates

    @coordinates.setter
    def coordinates(self, coordinates):
        if not isinstance(coordinates, (list, tuple)) or not coordinates:
            raise ValueError("Features must be a nonempty list or tuple.")
        for index, value in enumerate(coordinates):
            if type(value) not in (int, bool) or value not in (0, 1):
                raise ValueError(f"Feature {index} must be an integer 0 or 1, or a boolean.")
        bits = tuple(map(int, coordinates))
        # The tuple retains the dimension even when the packed value starts with zeros.
        packed = int("".join(map(str, bits)), 2)
        self._coordinates, self._packed = bits, packed

    def distance(self, other):
        """Raw Hamming distance between compatible binary points."""
        if not isinstance(other, Point):
            raise TypeError("Hamming distance requires another Point.")
        if len(self._coordinates) != len(other._coordinates):
            raise ValueError("Hamming distance requires equal vector dimensions.")
        return (self._packed ^ other._packed).bit_count()

    def __repr__(self):
        return f"Point({self.coordinates})"
