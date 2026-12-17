/**
 * InsectSentinel India - Core GIS Data & Clustering Engine
 * Pure, deterministic spatial data transformations and clustering logic.
 * Powers SpatialMapView and IndiaMapView with rigorous, testable state transitions.
 */

/**
 * Filter observations using multi-parameter scientific criteria
 */
export function filterObservations(observations = [], filters = {}) {
  const {
    species = 'ALL',
    category = 'ALL',
    risk = 'ALL',
    verification = 'ALL',
    dataStatus = 'ALL', // Section 5: DATA STATUS radio (ALL | FIELD_VERIFIED | AI_DETECTED | PENDING_REVIEW)
    station = 'ALL',
    timeWindow = 'ALL', // 'ALL' | '30D' | '7D' | '24H'
    searchQuery = ''
  } = filters;

  const now = new Date();

  return observations.filter((obs) => {
    // 1. Species Filter
    if (species !== 'ALL' && obs.species !== species) {
      return false;
    }

    // 2. Category Filter
    if (category !== 'ALL') {
      if (category === 'Agricultural Pest') {
        if (!obs.category || !obs.category.includes('Pest')) return false;
      } else if (obs.category !== category) {
        return false;
      }
    }

    // 3. Risk Priority Filter
    if (risk !== 'ALL') {
      if (obs.risk_level !== risk) return false;
    }

    // 4. Verification Status Filter (from dropdown)
    if (verification !== 'ALL') {
      if (obs.verification_status !== verification) return false;
    }

    // 5. Data Status Filter (from Section 5 radio: ALL, FIELD_VERIFIED, AI_DETECTED, PENDING_REVIEW)
    if (dataStatus !== 'ALL') {
      if (dataStatus === 'FIELD_VERIFIED' && obs.verification_status !== 'FIELD_VERIFIED') {
        return false;
      }
      if (dataStatus === 'AI_DETECTED' && obs.verification_status !== 'AI_DETECTED') {
        return false;
      }
      if (dataStatus === 'PENDING_REVIEW' && obs.verification_status !== 'PENDING_REVIEW') {
        return false;
      }
    }

    // 6. Monitoring Station Filter
    if (station !== 'ALL') {
      const obsStation = obs.camera_id || obs.station_id;
      if (obsStation !== station) return false;
    }

    // 7. Time Window Filter (using record timestamp)
    if (timeWindow !== 'ALL' && obs.timestamp) {
      const obsDate = new Date(obs.timestamp);
      const diffMs = now.getTime() - obsDate.getTime();
      const diffHours = diffMs / (1000 * 60 * 60);
      const diffDays = diffHours / 24;

      if (timeWindow === '24H' && diffHours > 24) return false;
      if (timeWindow === '7D' && diffDays > 7) return false;
      if (timeWindow === '30D' && diffDays > 30) return false;
    }

    // 8. Search Query Filter
    if (searchQuery && searchQuery.trim()) {
      const q = searchQuery.toLowerCase().trim();
      const matchesSpecies = obs.species && obs.species.toLowerCase().includes(q);
      const matchesStation = (obs.camera_id && obs.camera_id.toLowerCase().includes(q)) || 
                             (obs.station_id && obs.station_id.toLowerCase().includes(q));
      const matchesLocation = obs.location_name && obs.location_name.toLowerCase().includes(q);
      const matchesState = obs.state && obs.state.toLowerCase().includes(q);
      const matchesId = String(obs.id) === q || `#${obs.id}` === q;

      if (!matchesSpecies && !matchesStation && !matchesLocation && !matchesState && !matchesId) {
        return false;
      }
    }

    return true;
  });
}

/**
 * Station metadata lookup table
 */
export const STATION_METADATA = {
  'BLR-001': { code: 'BLR', name: 'Bengaluru Peri-Urban', lat: 13.0768, lon: 77.5753, state: 'Karnataka', isProxy: true },
  'KOL-002': { code: 'KOL', name: 'Kolar Commercial', lat: 13.1362, lon: 78.1291, state: 'Karnataka', isProxy: false },
  'MYS-003': { code: 'MYS', name: 'Mysuru Research', lat: 12.3789, lon: 76.6542, state: 'Karnataka', isProxy: false },
  'PNA-004': { code: 'PNA', name: 'Pune Semi-Arid', lat: 18.1519, lon: 74.5768, state: 'Maharashtra', isProxy: false },
  'HYD-005': { code: 'HYD', name: 'Hyderabad Horticulture', lat: 17.5111, lon: 78.2750, state: 'Telangana', isProxy: false },
  'COI-006': { code: 'COI', name: 'Coimbatore Agro-Forestry', lat: 11.0125, lon: 76.9356, state: 'Tamil Nadu', isProxy: false }
};

/**
 * Compute geographic clusters and spiderfy layout based on map zoom
 */
export function computeMapClusters(observations = [], zoomLevel = 6) {
  if (!observations || observations.length === 0) {
    return { clusters: [], singles: [], spiderfied: [] };
  }

  // At country / regional zoom (Z <= 11), group observations into regional station clusters
  if (zoomLevel <= 11) {
    const stationGroups = {};

    observations.forEach((obs) => {
      const stId = obs.camera_id || obs.station_id || 'UNKNOWN';
      if (!stationGroups[stId]) {
        const meta = STATION_METADATA[stId] || {
          code: stId.substring(0, 3).toUpperCase(),
          name: obs.location_name || stId,
          lat: obs.latitude,
          lon: obs.longitude,
          isProxy: false
        };
        stationGroups[stId] = {
          id: `cluster-${stId}`,
          stationId: stId,
          code: meta.code,
          name: meta.name,
          lat: meta.lat || obs.latitude,
          lon: meta.lon || obs.longitude,
          isProxy: meta.isProxy,
          points: [],
          speciesCounts: {},
          hasHighRisk: false
        };
      }

      const group = stationGroups[stId];
      group.points.push(obs);
      group.speciesCounts[obs.species] = (group.speciesCounts[obs.species] || 0) + 1;
      if (obs.risk_level === 'CRITICAL' || obs.risk_level === 'HIGH') {
        group.hasHighRisk = true;
      }
    });

    const clusters = Object.values(stationGroups).map((g) => {
      const dominant = Object.entries(g.speciesCounts).sort((a, b) => b[1] - a[1])[0] || ['Mixed', 0];
      return {
        id: g.id,
        stationId: g.stationId,
        code: g.code,
        name: g.name,
        lat: g.lat,
        lon: g.lon,
        count: g.points.length,
        hasHighRisk: g.hasHighRisk,
        dominantSpecies: dominant[0],
        dominantCount: dominant[1],
        points: g.points
      };
    });

    return { clusters, singles: [], spiderfied: [] };
  }

  // At high zoom (Z >= 12), inspect individual observations and spiderfy proximate points
  // Distance threshold: ~150 meters optical trap buffer
  const coordGroups = [];

  observations.forEach((obs) => {
    let matched = false;
    for (const cg of coordGroups) {
      const dLat = (obs.latitude - cg.lat) * 111000;
      const dLon = (obs.longitude - cg.lon) * 111000 * Math.cos((cg.lat * Math.PI) / 180);
      const distM = Math.hypot(dLat, dLon);
      if (distM <= 150) {
        cg.points.push(obs);
        matched = true;
        break;
      }
    }
    if (!matched) {
      coordGroups.push({
        lat: obs.latitude,
        lon: obs.longitude,
        points: [obs]
      });
    }
  });

  const singles = [];
  const spiderfied = [];

  coordGroups.forEach((cg) => {
    if (cg.points.length === 1) {
      singles.push({
        id: `single-${cg.points[0].id}`,
        lat: cg.points[0].latitude,
        lon: cg.points[0].longitude,
        obs: cg.points[0]
      });
    } else {
      // Multiple co-located points: radial spiderfy dispersion
      const count = cg.points.length;
      const radiusDeg = 0.00045 + Math.min(0.0006, count * 0.00003); // ~50m ground dispersion

      cg.points.forEach((obs, idx) => {
        const angle = (idx / count) * 2 * Math.PI;
        const dispLat = cg.lat + radiusDeg * Math.sin(angle);
        const dispLon = cg.lon + radiusDeg * Math.cos(angle);

        spiderfied.push({
          id: `spider-${obs.id}`,
          obsId: obs.id,
          centerLat: cg.lat,
          centerLon: cg.lon,
          lat: dispLat,
          lon: dispLon,
          obs
        });
      });
    }
  });

  return { clusters: [], singles, spiderfied };
}

/**
 * Filter DBSCAN hotspots to only those containing active filtered observations
 */
export function filterHotspots(backendHotspots = [], filteredObservations = []) {
  if (!backendHotspots || backendHotspots.length === 0) return [];
  if (!filteredObservations || filteredObservations.length === 0) return [];

  const activeObsIds = new Set(filteredObservations.map((o) => o.id));

  return backendHotspots.map((hs) => {
    // Check observations within hotspot buffer (~45km)
    const matchingObs = filteredObservations.filter((obs) => {
      const dLat = (obs.latitude - hs.latitude) * 111;
      const dLon = (obs.longitude - hs.longitude) * 111 * Math.cos((hs.latitude * Math.PI) / 180);
      const distKm = Math.hypot(dLat, dLon);
      return distKm <= (hs.radius_km || 45.0);
    });

    if (matchingObs.length === 0) {
      return null; // Hotspot has zero observations under active filter
    }

    // Recalculate dominant species for active filter
    const spCounts = {};
    matchingObs.forEach((o) => {
      spCounts[o.species] = (spCounts[o.species] || 0) + 1;
    });
    const dominant = Object.entries(spCounts).sort((a, b) => b[1] - a[1])[0] || [hs.dominant_species, 0];

    return {
      ...hs,
      observation_count: matchingObs.length,
      dominant_species: dominant[0],
      dominant_count: dominant[1],
      verified_count: matchingObs.filter((o) => o.verification_status === 'FIELD_VERIFIED').length,
      has_high_risk: matchingObs.some((o) => o.risk_level === 'CRITICAL' || o.risk_level === 'HIGH')
    };
  }).filter(Boolean);
}

/**
 * Search resolution for Map View
 */
export function resolveMapSearch(query, observations = [], stations = []) {
  if (!query || !query.trim()) return { matchType: 'none' };
  const q = query.toLowerCase().trim();

  // 1. Station ID Match
  const stationMatch = stations.find((s) => {
    const sId = (s.id || s.station_id || '').toLowerCase();
    return sId === q || sId.includes(q);
  });
  if (stationMatch) {
    const sId = stationMatch.id || stationMatch.station_id || '';
    return {
      matchType: 'station',
      target: stationMatch,
      lat: stationMatch.latitude,
      lon: stationMatch.longitude,
      zoom: 11,
      label: `${stationMatch.name} (${sId})`
    };
  }

  // 2. Observation ID Match
  const numericId = parseInt(q.replace('#', ''), 10);
  if (!isNaN(numericId)) {
    const obsMatch = observations.find((o) => o.id === numericId);
    if (obsMatch) {
      return {
        matchType: 'observation',
        target: obsMatch,
        lat: obsMatch.latitude,
        lon: obsMatch.longitude,
        zoom: 15,
        label: `Observation #${obsMatch.id} (${obsMatch.species})`
      };
    }
  }

  // 3. Species Name Match
  const speciesMatches = observations.filter((o) => o.species && o.species.toLowerCase().includes(q));
  if (speciesMatches.length > 0) {
    const lats = speciesMatches.map((o) => o.latitude);
    const lons = speciesMatches.map((o) => o.longitude);
    return {
      matchType: 'species',
      count: speciesMatches.length,
      species: speciesMatches[0].species,
      bounds: [
        [Math.min(...lats), Math.min(...lons)],
        [Math.max(...lats), Math.max(...lons)]
      ],
      label: `${speciesMatches[0].species} (${speciesMatches.length} records)`
    };
  }

  // 4. State / District Match
  const locMatches = observations.filter((o) => 
    (o.location_name && o.location_name.toLowerCase().includes(q)) ||
    (o.state && o.state.toLowerCase().includes(q))
  );
  if (locMatches.length > 0) {
    const lats = locMatches.map((o) => o.latitude);
    const lons = locMatches.map((o) => o.longitude);
    return {
      matchType: 'location',
      count: locMatches.length,
      bounds: [
        [Math.min(...lats), Math.min(...lons)],
        [Math.max(...lats), Math.max(...lons)]
      ],
      label: `${locMatches.length} records matching "${query}"`
    };
  }

  return { matchType: 'no_match', label: `No records matching "${query}"` };
}
