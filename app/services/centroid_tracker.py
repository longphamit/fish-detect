# app/services/centroid_tracker.py
import math
from collections import OrderedDict

class CentroidTracker:
    """
    Simple but powerful centroid-based tracker using BBOX CENTROID DISPLACEMENT
    Perfect for slow-moving objects like angelfish
    """
    def __init__(self, max_disappeared=20):
        self.next_object_id = 0
        self.objects = OrderedDict()        # id -> centroid (x, y)
        self.disappeared = OrderedDict()    # id -> frames disappeared
        self.max_disappeared = max_disappeared

    def register(self, centroid):
        self.objects[self.next_object_id] = centroid
        self.disappeared[self.next_object_id] = 0
        self.next_object_id += 1

    def deregister(self, object_id):
        del self.objects[object_id]
        del self.disappeared[object_id]

    def update(self, bounding_boxes):
        """
        Input: list of (x1, y1, x2, y2)
        Output: dict of {object_id: (cx, cy)}
        """
        if len(bounding_boxes) == 0:
            for obj_id in list(self.disappeared.keys()):
                self.disappeared[obj_id] += 1
                if self.disappeared[obj_id] > self.max_disappeared:
                    self.deregister(obj_id)
            return self.objects

        input_centroids = []
        for (x1, y1, x2, y2) in bounding_boxes:
            cx = int((x1 + x2) / 2.0)
            cy = int((y1 + y2) / 2.0)
            input_centroids.append((cx, cy))

        if len(self.objects) == 0:
            for centroid in input_centroids:
                self.register(centroid)
        else:
            object_ids = list(self.objects.keys())
            object_centroids = list(self.objects.values())

            # Compute distance matrix
            distances = []
            for obj_c in object_centroids:
                row = [math.hypot(obj_c[0] - in_c[0], obj_c[1] - in_c[1]) for in_c in input_centroids]
                distances.append(row)

            # Greedy matching
            rows = range(len(object_centroids))
            cols = range(len(input_centroids))

            used_rows = set()
            used_cols = set()

            for _ in range(min(len(object_centroids), len(input_centroids))):
                min_dist = float("inf")
                match = None
                for r in rows:
                    if r in used_rows: continue
                    for c in cols:
                        if c in used_cols: continue
                        if distances[r][c] < min_dist:
                            min_dist = distances[r][c]
                            match = (r, c)
                if match:
                    r, c = match
                    obj_id = object_ids[r]
                    self.objects[obj_id] = input_centroids[c]
                    self.disappeared[obj_id] = 0
                    used_rows.add(r)
                    used_cols.add(c)

            # Handle disappeared & new objects
            for r in set(rows) - used_rows:
                obj_id = object_ids[r]
                self.disappeared[obj_id] += 1
                if self.disappeared[obj_id] > self.max_disappeared:
                    self.deregister(obj_id)

            for c in set(cols) - used_cols:
                self.register(input_centroids[c])

        return self.objects