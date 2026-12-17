"""
Geospatial Clustering Module for InsectSentinel India
Implements Haversine distance clustering (DBSCAN principles) to identify potential regional pest hotspots.
Distinguishes AI-detected clusters from field-verified clusters with configurable parameters.
"""

from typing import List, Dict, Any, Tuple
import math
from backend.config import settings

def haversine_distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculates great-circle distance between two coordinates in kilometers"""
    R = 6371.0  # Earth radius in kilometers
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (
        math.sin(dlat / 2.0) ** 2 +
        math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return R * c

class SpatialClusterer:
    """
    Groups geocoded observations into potential regional clusters based on distance and minimum density.
    """

    def __init__(self, eps_km: float = settings.DBSCAN_EPS_KM, min_samples: int = settings.DBSCAN_MIN_SAMPLES):
        self.eps_km = eps_km
        self.min_samples = min_samples

    def cluster_observations(
        self,
        observations: List[Dict[str, Any]],
        eps_km: float = None,
        min_samples: int = None
    ) -> List[Dict[str, Any]]:
        radius = eps_km if eps_km is not None else self.eps_km
        min_pts = min_samples if min_samples is not None else self.min_samples

        if not observations:
            return []

        visited = set()
        clusters = []

        for i, obs in enumerate(observations):
            if i in visited:
                continue

            # Find neighbors within radius
            neighbors = []
            for j, other in enumerate(observations):
                d = haversine_distance_km(obs["latitude"], obs["longitude"], other["latitude"], other["longitude"])
                if d <= radius:
                    neighbors.append(j)

            if len(neighbors) >= min_pts:
                # Form new cluster
                cluster_indices = set(neighbors)
                queue = list(neighbors)

                while queue:
                    curr_idx = queue.pop(0)
                    if curr_idx not in visited:
                        visited.add(curr_idx)
                        curr_neighbors = []
                        for k, candidate in enumerate(observations):
                            d = haversine_distance_km(
                                observations[curr_idx]["latitude"],
                                observations[curr_idx]["longitude"],
                                candidate["latitude"],
                                candidate["longitude"]
                            )
                            if d <= radius:
                                curr_neighbors.append(k)
                        if len(curr_neighbors) >= min_pts:
                            for n_idx in curr_neighbors:
                                if n_idx not in cluster_indices:
                                    cluster_indices.add(n_idx)
                                    queue.append(n_idx)
                    else:
                        cluster_indices.add(curr_idx)

                # Compute cluster metadata
                cluster_obs = [observations[idx] for idx in cluster_indices]
                avg_lat = sum(o["latitude"] for o in cluster_obs) / len(cluster_obs)
                avg_lon = sum(o["longitude"] for o in cluster_obs) / len(cluster_obs)

                # Species distribution in cluster
                sp_counts: Dict[str, int] = {}
                verified_count = 0
                for o in cluster_obs:
                    sp = o.get("species", "Unknown")
                    sp_counts[sp] = sp_counts.get(sp, 0) + 1
                    if o.get("verification_status") == "FIELD_VERIFIED":
                        verified_count += 1

                dominant_species = max(sp_counts, key=sp_counts.get)
                dominant_count = sp_counts[dominant_species]

                # Hotspot risk status
                if verified_count >= 2:
                    hotspot_status = "FIELD_VERIFIED_HOTSPOT"
                    color = "#b91c1c"
                elif len(cluster_obs) >= 8:
                    hotspot_status = "CRITICAL_SURVEILLANCE_HOTSPOT"
                    color = "#dc2626"
                else:
                    hotspot_status = "POTENTIAL_HOTSPOT"
                    color = "#f59e0b"

                clusters.append({
                    "cluster_id": f"CLUST-{len(clusters)+1:02d}",
                    "latitude": round(avg_lat, 5),
                    "longitude": round(avg_lon, 5),
                    "radius_km": radius,
                    "observation_count": len(cluster_obs),
                    "field_verified_count": verified_count,
                    "dominant_species": dominant_species,
                    "dominant_count": dominant_count,
                    "hotspot_status": hotspot_status,
                    "color": color,
                    "state": cluster_obs[0].get("state", "Regional Belt"),
                    "disclaimer": "Cluster indicates potential regional surveillance density, not confirmed agricultural invasion."
                })

        return clusters

spatial_clusterer = SpatialClusterer()
