import math


class EuclideanDistTracker:
    def __init__(self, max_distance=35, max_disappeared=12):
        # Active tracks by id:
        # {id: {"center": (cx, cy), "missed": int, "class_idx": int}}
        self.tracks = {}
        self.id_count = 0
        self.max_distance = max_distance
        self.max_disappeared = max_disappeared

    def _register(self, cx, cy, class_idx):
        object_id = self.id_count
        self.tracks[object_id] = {
            "center": (cx, cy),
            "missed": 0,
            "class_idx": class_idx,
        }
        self.id_count += 1
        return object_id

    def update(self, objects_rect):
        # Output format: [x, y, w, h, object_id, class_idx]
        objects_bbs_ids = []

        if not objects_rect:
            # No detections this frame: age existing tracks.
            for object_id in list(self.tracks.keys()):
                self.tracks[object_id]["missed"] += 1
                if self.tracks[object_id]["missed"] > self.max_disappeared:
                    del self.tracks[object_id]
            return objects_bbs_ids

        unmatched_tracks = set(self.tracks.keys())

        for rect in objects_rect:
            x, y, w, h, class_idx = rect
            cx = (x + x + w) // 2
            cy = (y + y + h) // 2

            matched_track_id = None
            best_distance = float("inf")

            # Match to nearest track of the same class.
            for object_id in unmatched_tracks:
                track = self.tracks[object_id]
                if track["class_idx"] != class_idx:
                    continue
                tx, ty = track["center"]
                distance = math.hypot(cx - tx, cy - ty)
                if distance < self.max_distance and distance < best_distance:
                    best_distance = distance
                    matched_track_id = object_id

            if matched_track_id is None:
                matched_track_id = self._register(cx, cy, class_idx)
            else:
                self.tracks[matched_track_id]["center"] = (cx, cy)
                self.tracks[matched_track_id]["missed"] = 0
                unmatched_tracks.remove(matched_track_id)

            objects_bbs_ids.append([x, y, w, h, matched_track_id, class_idx])

        # Age and remove unmatched tracks.
        for object_id in list(unmatched_tracks):
            self.tracks[object_id]["missed"] += 1
            if self.tracks[object_id]["missed"] > self.max_disappeared:
                del self.tracks[object_id]

        return objects_bbs_ids
