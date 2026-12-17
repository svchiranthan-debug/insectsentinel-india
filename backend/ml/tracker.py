"""
ML Multi-Object Tracking Abstraction Layer
Provides interface for ByteTrack / SORT tracking algorithms.
Maintains persistent track IDs to prevent over-counting a single insect re-triggering frames.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any
import random

class BaseTracker(ABC):
    @abstractmethod
    def update(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Assign track IDs to detections based on Kalman filtering & IoU matching"""
        pass


class MockByteTrack(BaseTracker):
    """
    Demo AI inference tracker representing ByteTrack.
    Maintains simulated active tracklet IDs.
    """

    def __init__(self):
        self._next_track_id = 101
        self.active_tracks: Dict[int, int] = {}  # track_id -> frame_hits

    def update(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        tracked = []
        for det in detections:
            # 80% chance of a new unique track, 20% continuation
            if self.active_tracks and random.random() < 0.20:
                track_id = random.choice(list(self.active_tracks.keys()))
                self.active_tracks[track_id] += 1
            else:
                track_id = self._next_track_id
                self._next_track_id += 1
                self.active_tracks[track_id] = 1

            # Prune ancient tracks
            if len(self.active_tracks) > 50:
                oldest = list(self.active_tracks.keys())[0]
                del self.active_tracks[oldest]

            det_copy = dict(det)
            det_copy["track_id"] = track_id
            tracked.append(det_copy)
        return tracked

default_tracker = MockByteTrack()
