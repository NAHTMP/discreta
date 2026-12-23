from .point import Point

class DataPoint(Point):
    def __init__(self, name, coordinates):
        super().__init__(coordinates)
        self.name = name
        self.assigned_centroid = None

    def assign_to(self, centroid):
        self.assigned_centroid = centroid

    def __repr__(self):
        return f"DataPoint(name={self.name}, coordinates={self.coordinates})"
