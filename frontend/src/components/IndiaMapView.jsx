import React, { useEffect, useRef, useState, useCallback } from 'react';
import L from 'leaflet';

// Safeguard Leaflet against pane disposal during rapid zoom/unmount transitions (Leaflet #3689)
if (typeof window !== 'undefined' && L && L.Map && L.Map.prototype) {
  const origGetMapPanePos = L.Map.prototype._getMapPanePos;
  if (origGetMapPanePos && !L.Map.prototype._safePatched) {
    L.Map.prototype._safePatched = true;
    L.Map.prototype._getMapPanePos = function() {
      if (!this._mapPane) return new L.Point(0, 0);
      try {
        return origGetMapPanePos.call(this) || new L.Point(0, 0);
      } catch (e) {
        return new L.Point(0, 0);
      }
    };
    const origOnZoomTransitionEnd = L.Map.prototype._onZoomTransitionEnd;
    if (origOnZoomTransitionEnd) {
      L.Map.prototype._onZoomTransitionEnd = function() {
        if (!this._animatingZoom || !this._mapPane) {
          this._animatingZoom = false;
          return;
        }
        try {
          origOnZoomTransitionEnd.call(this);
        } catch (e) {
          this._animatingZoom = false;
        }
      };
    }
  }
}
import { 
  MapPin, 
  Eye, 
  ShieldCheck, 
  Flame, 
  Cpu, 
  X, 
  Search, 
  RotateCcw,
  AlertTriangle,
  CheckCircle,
  ExternalLink
} from 'lucide-react';
import { computeMapClusters, STATION_METADATA } from '../utils/gisDataEngine';

const BASEMAP_TILES = {
  satellite: {
    name: 'Satellite',
    url: 'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
    attribution: 'Tiles &copy; Esri, Maxar, Earthstar Geographics &bull; WGS84 GPS Context',
    maxZoom: 19
  },
  hybrid: {
    name: 'Hybrid',
    url: 'https://{s}.basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}{r}.png',
    attribution: '&copy; CARTO, OpenStreetMap contributors',
    maxZoom: 19
  },
  street: {
    name: 'Street',
    url: 'https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png',
    attribution: '&copy; CARTO, OpenStreetMap contributors',
    maxZoom: 19
  }
};

const STATE_BOUNDARIES = [
  {
    name: 'Karnataka Agricultural Corridor',
    coords: [
      [11.6, 75.8], [11.8, 77.1], [12.8, 77.8], [13.4, 78.4], 
      [14.2, 77.5], [15.3, 76.8], [16.8, 77.2], [17.5, 77.1],
      [17.3, 76.0], [16.5, 74.8], [15.2, 74.3], [14.0, 74.5], 
      [12.8, 74.8], [11.9, 75.4], [11.6, 75.8]
    ]
  },
  {
    name: 'Maharashtra Agro-Ecological Zone',
    coords: [
      [16.0, 73.5], [16.8, 74.5], [17.8, 75.8], [18.8, 76.5],
      [19.8, 78.5], [21.5, 79.0], [21.8, 77.0], [21.2, 74.5],
      [20.0, 73.0], [18.5, 72.8], [16.0, 73.5]
    ]
  },
  {
    name: 'Telangana Seed & Horticulture Belt',
    coords: [
      [15.8, 78.2], [16.5, 79.8], [17.5, 80.5], [18.8, 80.2],
      [19.8, 79.2], [19.2, 77.8], [18.0, 77.5], [16.5, 77.6],
      [15.8, 78.2]
    ]
  },
  {
    name: 'Tamil Nadu Agro-Forestry Zone',
    coords: [
      [8.1, 77.5], [10.0, 79.8], [11.8, 80.2], [13.2, 80.3],
      [13.0, 79.2], [12.0, 78.5], [11.2, 76.9], [10.0, 77.0],
      [8.8, 77.2], [8.1, 77.5]
    ]
  }
];

export default function IndiaMapView({ 
  stations = [], 
  observations = [], 
  clusters = [],
  height = '100%', 
  onSelectStation,
  onSelectObservation,
  activeBasemap: propActiveBasemap,
  defaultBasemap = 'satellite',
  onClearFilters = null,
  activeEntity = null,
  onCloseDrawer = null,
  onVerifyObservation = null,
  autoFit = true,
  // Layer visibility props (controlled by parent)
  showStations = true,
  showObservations = true,
  showHotspots = true,
  showAdminBoundaries = false,
  mapFocus = null // { lat, lon, zoom, bounds }
}) {
  const activeBasemap = propActiveBasemap || defaultBasemap || 'satellite';
  const mapContainerRef = useRef(null);
  const mapInstanceRef = useRef(null);
  const tileLayerRef = useRef(null);
  const stationsLayerRef = useRef(null);
  const observationsLayerRef = useRef(null);
  const hotspotsLayerRef = useRef(null);
  const boundariesLayerRef = useRef(null);
  const isInitialLoadRef = useRef(true);

  // Internal drawer state if parent does not control activeEntity
  const [internalSelectedEntity, setInternalSelectedEntity] = useState(null);
  const selectedEntity = activeEntity !== undefined ? activeEntity : internalSelectedEntity;

  const handleSelectEntity = (entity) => {
    if (onSelectObservation && entity?.type === 'observation') {
      onSelectObservation(entity.data);
    } else if (onSelectStation && entity?.type === 'station') {
      onSelectStation(entity.data);
    }
    setInternalSelectedEntity(entity);
  };

  const handleCloseDrawer = () => {
    if (onCloseDrawer) onCloseDrawer();
    setInternalSelectedEntity(null);
  };

  // 1. Initialize Leaflet Map Instance
  useEffect(() => {
    if (!mapContainerRef.current) return;

    if (mapInstanceRef.current) {
      mapInstanceRef.current.remove();
      mapInstanceRef.current = null;
    }
    if (mapContainerRef.current._leaflet_id) {
      mapContainerRef.current._leaflet_id = null;
    }

    const map = L.map(mapContainerRef.current, {
      center: [16.0, 77.5],
      zoom: 6,
      minZoom: 4,
      maxZoom: 18,
      scrollWheelZoom: true,
      zoomControl: false
    });
    mapInstanceRef.current = map;

    // Zoom control at top-right
    L.control.zoom({ position: 'topright' }).addTo(map);

    // Initial Satellite Tile Layer
    const baseConfig = BASEMAP_TILES[activeBasemap] || BASEMAP_TILES.satellite;
    tileLayerRef.current = L.tileLayer(baseConfig.url, {
      attribution: baseConfig.attribution,
      maxZoom: baseConfig.maxZoom
    }).addTo(map);

    // Create Dedicated Feature Layer Groups
    boundariesLayerRef.current = L.layerGroup().addTo(map);
    hotspotsLayerRef.current = L.layerGroup().addTo(map);
    stationsLayerRef.current = L.layerGroup().addTo(map);
    observationsLayerRef.current = L.layerGroup().addTo(map);

    // Initial Bounds for India Regional Surveillance
    map.fitBounds([
      [9.5, 73.0],
      [21.5, 82.0]
    ], { padding: [20, 20] });

    // Invalidate size shortly after mount to ensure layout calculation in flex containers
    const initTimer = setTimeout(() => {
      if (mapInstanceRef.current) {
        mapInstanceRef.current.invalidateSize();
      }
    }, 60);

    // Handle container resize
    const resizeObserver = new ResizeObserver(() => {
      if (mapInstanceRef.current) {
        mapInstanceRef.current.invalidateSize();
      }
    });
    resizeObserver.observe(mapContainerRef.current);

    return () => {
      clearTimeout(initTimer);
      resizeObserver.disconnect();
      if (mapInstanceRef.current) {
        mapInstanceRef.current._animatingZoom = false;
        mapInstanceRef.current.remove();
        mapInstanceRef.current = null;
      }
      if (mapContainerRef.current) {
        mapContainerRef.current._leaflet_id = null;
      }
    };
  }, []);

  // 2. Basemap Tile Switching
  useEffect(() => {
    const map = mapInstanceRef.current;
    if (!map) return;

    if (tileLayerRef.current) {
      map.removeLayer(tileLayerRef.current);
    }
    const baseConfig = BASEMAP_TILES[activeBasemap] || BASEMAP_TILES.satellite;
    tileLayerRef.current = L.tileLayer(baseConfig.url, {
      attribution: baseConfig.attribution,
      maxZoom: baseConfig.maxZoom
    }).addTo(map);
    tileLayerRef.current.bringToBack();
  }, [activeBasemap]);

  // 3. Map Focus / Search Positioning
  useEffect(() => {
    const map = mapInstanceRef.current;
    if (!map || !mapFocus) return;

    if (mapFocus.bounds) {
      map.fitBounds(mapFocus.bounds, { padding: [60, 60], maxZoom: 14, duration: 0.8 });
    } else if (typeof mapFocus.lat === 'number' && typeof mapFocus.lon === 'number') {
      map.flyTo([mapFocus.lat, mapFocus.lon], mapFocus.zoom || 12, { duration: 0.8 });
    }
  }, [mapFocus]);

  // 4. Auto-Fit Map Bounds on Observation Dataset Change
  useEffect(() => {
    const map = mapInstanceRef.current;
    if (!map || !autoFit) return;

    if (isInitialLoadRef.current) {
      isInitialLoadRef.current = false;
      return;
    }

    const validCoords = observations.filter(
      (o) => typeof o.latitude === 'number' && typeof o.longitude === 'number' && !isNaN(o.latitude) && !isNaN(o.longitude)
    );

    if (validCoords.length > 0) {
      if (validCoords.length === 1) {
        map.flyTo([validCoords[0].latitude, validCoords[0].longitude], 11, { duration: 0.6 });
      } else {
        const bounds = L.latLngBounds(validCoords.map((o) => [o.latitude, o.longitude]));
        map.fitBounds(bounds, { padding: [40, 40], maxZoom: 12, animate: true, duration: 0.6 });
      }
    }
  }, [observations, autoFit]);

  // 5. Render Administrative Boundaries Layer
  useEffect(() => {
    const layer = boundariesLayerRef.current;
    if (!layer) return;
    layer.clearLayers();

    if (showAdminBoundaries) {
      STATE_BOUNDARIES.forEach((sb) => {
        const poly = L.polygon(sb.coords, {
          color: '#38BDF8',
          weight: 1.5,
          dashArray: '5, 5',
          fillColor: '#38BDF8',
          fillOpacity: 0.04
        }).addTo(layer);

        poly.bindTooltip(sb.name, {
          permanent: false,
          direction: 'center',
          className: 'gis-boundary-tooltip'
        });
      });
    }
  }, [showAdminBoundaries]);

  // 6. Render Data-Driven Hotspots Layer
  useEffect(() => {
    const layer = hotspotsLayerRef.current;
    if (!layer) return;
    layer.clearLayers();

    if (showHotspots && clusters && clusters.length > 0) {
      clusters.forEach((c) => {
        const lat = c.latitude;
        const lon = c.longitude;
        if (typeof lat !== 'number' || typeof lon !== 'number') return;

        const count = c.observation_count || 0;
        if (count === 0) return; // Do not render empty hotspot

        const isFieldVerified = c.hotspot_status === 'FIELD_VERIFIED_HOTSPOT';
        const outerColor = isFieldVerified ? '#DC2626' : '#D97706';

        // Outer surveillance buffer (45km)
        const outerCircle = L.circle([lat, lon], {
          radius: (c.radius_km || 45) * 1000,
          fillColor: outerColor,
          fillOpacity: 0.09,
          color: outerColor,
          weight: 1.5,
          dashArray: '4, 4'
        }).addTo(layer);

        // Inner core (20km)
        const innerCircle = L.circle([lat, lon], {
          radius: 20000,
          fillColor: outerColor,
          fillOpacity: 0.18,
          color: outerColor,
          weight: 1.5
        }).addTo(layer);

        const openHotspot = () => {
          handleSelectEntity({
            type: 'hotspot',
            data: {
              cluster_id: c.cluster_id,
              location_name: c.location_name || `${c.state} Surveillance Cluster`,
              state: c.state,
              latitude: lat,
              longitude: lon,
              observation_count: count,
              dominant_species: c.dominant_species,
              dominant_count: c.dominant_count,
              verified_count: c.field_verified_count || c.verified_count || 0,
              radius_km: c.radius_km || 45,
              status: c.hotspot_status || 'POTENTIAL_HOTSPOT'
            }
          });
        };

        outerCircle.on('click', openHotspot);
        innerCircle.on('click', openHotspot);

        outerCircle.bindTooltip(`
          <div style="font-size:11px; font-family:'Inter',sans-serif; padding:2px 4px;">
            <strong>Potential Surveillance Hotspot (${c.cluster_id})</strong><br/>
            <span style="color:${outerColor}; font-weight:600;">${count} active observations</span> &bull; ${c.dominant_species}
          </div>
        `, { direction: 'top', offset: [0, -6] });
      });
    }
  }, [showHotspots, clusters]);

  // 7. Render Monitoring Stations Layer
  useEffect(() => {
    const layer = stationsLayerRef.current;
    if (!layer) return;
    layer.clearLayers();

    if (showStations && stations && stations.length > 0) {
      stations.forEach((st) => {
        if (typeof st.latitude !== 'number' || typeof st.longitude !== 'number') return;

        const stationId = st.id || st.station_id || 'ST';
        const stationName = st.name || 'Monitoring Station';
        const isRealProxy = stationId === 'BLR-001';
        const markerBg = isRealProxy ? '#166534' : '#1E293B';
        const markerBorder = isRealProxy ? '#22C55E' : '#64748B';

        const stationIcon = L.divIcon({
          className: 'gis-station-node',
          html: `
            <div style="
              position: relative;
              width: 22px;
              height: 22px;
              background-color: ${markerBg};
              border: 2px solid ${markerBorder};
              border-radius: 4px;
              display: flex;
              align-items: center;
              justify-content: center;
              color: #FFFFFF;
              font-size: 10px;
              font-weight: 800;
              font-family: 'JetBrains Mono', monospace;
              box-shadow: 0 2px 6px rgba(0,0,0,0.5);
              cursor: pointer;
            ">
              ${stationId.substring(0, 1)}
              ${isRealProxy ? `
                <span style="
                  position: absolute;
                  top: -4px;
                  right: -4px;
                  width: 7px;
                  height: 7px;
                  border-radius: 50%;
                  background-color: #22C55E;
                  border: 1px solid #FFFFFF;
                "></span>
              ` : ''}
            </div>
          `,
          iconSize: [22, 22],
          iconAnchor: [11, 11]
        });

        const marker = L.marker([st.latitude, st.longitude], { icon: stationIcon });

        marker.on('click', () => {
          handleSelectEntity({ type: 'station', data: { ...st, id: stationId, name: stationName } });
        });

        marker.bindTooltip(`
          <div style="font-size:11px; font-family:'Inter',sans-serif; padding:3px 6px;">
            <strong>${stationName}</strong> (${stationId})<br/>
            <span style="color:#94A3B8;">${isRealProxy ? 'Physical Host Development Proxy' : 'Field-Emulated Station'}</span><br/>
            <span style="color:#38BDF8; font-weight:600; font-size:10px;">${st.today_detections || st.recent_detections || 0} detections today</span>
          </div>
        `, { direction: 'top', offset: [0, -12] });

        marker.addTo(layer);
      });
    }
  }, [showStations, stations]);

  // 8. Render Observations Layer with Clustering & Spiderfy
  const renderObservations = useCallback(() => {
    const map = mapInstanceRef.current;
    const layer = observationsLayerRef.current;
    if (!map || !layer) return;

    layer.clearLayers();

    if (!showObservations || !observations || observations.length === 0) {
      return;
    }

    const currentZoom = map.getZoom();
    const { clusters: obsClusters, singles, spiderfied } = computeMapClusters(observations, currentZoom);

    // A. Regional Clusters (Zoom <= 11)
    obsClusters.forEach((cl) => {
      const hasHighRisk = cl.hasHighRisk;
      const badgeBg = hasHighRisk ? '#881337' : '#143823';
      const badgeBorder = hasHighRisk ? '#F43F5E' : '#22C55E';
      const size = cl.count < 10 ? 32 : (cl.count < 40 ? 38 : 44);

      const clusterIcon = L.divIcon({
        className: 'gis-cluster-badge',
        html: `
          <div style="
            width: ${size}px;
            height: ${size}px;
            border-radius: 50%;
            background: ${badgeBg};
            border: 2px solid ${badgeBorder};
            color: #FFFFFF;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            box-shadow: 0 0 0 3px ${hasHighRisk ? 'rgba(244,63,94,0.3)' : 'rgba(34,197,94,0.25)'}, 0 2px 8px rgba(0,0,0,0.6);
            cursor: pointer;
            line-height: 1.1;
          ">
            <span style="font-size: 9px; font-weight: 800; font-family: 'JetBrains Mono', monospace; opacity: 0.9;">
              ${cl.code}
            </span>
            <span style="font-size: 12px; font-weight: 700; font-family: 'JetBrains Mono', monospace;">
              ${cl.count}
            </span>
          </div>
        `,
        iconSize: [size, size],
        iconAnchor: [size / 2, size / 2]
      });

      // Position observation cluster slightly offset from station coordinate to avoid visual overlap
      const offsetLat = cl.lat + 0.08;
      const marker = L.marker([offsetLat, cl.lon], { icon: clusterIcon });

      marker.on('click', () => {
        map.flyTo([cl.lat, cl.lon], 13, { duration: 0.6 });
      });

      marker.bindTooltip(`
        <div style="font-size:11px; font-family:'Inter',sans-serif; padding:3px 6px;">
          <strong>${cl.name} (${cl.code})</strong><br/>
          <span style="color:#22C55E; font-weight:600;">${cl.count} Observations</span><br/>
          <span style="color:#94A3B8;">Dominant: ${cl.dominantSpecies} (${cl.dominantCount})</span><br/>
          <span style="color:#38BDF8; font-size:10px;">Click to zoom into field points</span>
        </div>
      `, { direction: 'top', offset: [0, -size / 2] });

      marker.addTo(layer);
    });

    // B. Individual Isolated Points (Zoom >= 12)
    singles.forEach((s) => {
      const obs = s.obs;
      const isVerified = obs.verification_status === 'FIELD_VERIFIED';
      const isHighRisk = obs.risk_level === 'CRITICAL' || obs.risk_level === 'HIGH';
      const isModerate = obs.risk_level === 'MODERATE';

      let fill = '#3B82F6';
      if (isHighRisk) fill = '#DC2626';
      else if (isModerate) fill = '#D97706';
      else if (isVerified) fill = '#16A34A';

      const singleIcon = L.divIcon({
        className: 'gis-single-point',
        html: `
          <div style="
            width: 12px;
            height: 12px;
            border-radius: 50%;
            background-color: ${fill};
            border: 2px solid #FFFFFF;
            box-shadow: 0 0 0 ${isVerified ? '3px rgba(34,197,94,0.45)' : '1px rgba(0,0,0,0.4)'};
            cursor: pointer;
          "></div>
        `,
        iconSize: [12, 12],
        iconAnchor: [6, 6]
      });

      const marker = L.marker([s.lat, s.lon], { icon: singleIcon });
      marker.on('click', () => {
        handleSelectEntity({ type: 'observation', data: obs });
      });

      marker.bindTooltip(`
        <div style="font-size:11px; font-family:'Inter',sans-serif; padding:2px 5px;">
          <strong>${obs.species}</strong> &bull; [${obs.risk_level}]<br/>
          <span style="color:#94A3B8;">${isVerified ? 'Field Verified' : 'AI Detection'}</span>
        </div>
      `, { direction: 'top', offset: [0, -6] });

      marker.addTo(layer);
    });

    // C. Spiderfied Co-Located Observations (Zoom >= 12)
    spiderfied.forEach((sp) => {
      const obs = sp.obs;
      const isVerified = obs.verification_status === 'FIELD_VERIFIED';
      const isHighRisk = obs.risk_level === 'CRITICAL' || obs.risk_level === 'HIGH';
      const fill = isHighRisk ? '#DC2626' : (isVerified ? '#16A34A' : '#3B82F6');

      // Connecting line from station center
      L.polyline([[sp.centerLat, sp.centerLon], [sp.lat, sp.lon]], {
        color: '#94A3B8',
        weight: 1,
        opacity: 0.5
      }).addTo(layer);

      const marker = L.marker([sp.lat, sp.lon], {
        icon: L.divIcon({
          className: 'gis-spider-point',
          html: `
            <div style="
              width: 11px;
              height: 11px;
              border-radius: 50%;
              background-color: ${fill};
              border: 1.5px solid #FFFFFF;
              box-shadow: 0 1px 4px rgba(0,0,0,0.4);
              cursor: pointer;
            "></div>
          `,
          iconSize: [11, 11],
          iconAnchor: [5.5, 5.5]
        })
      });

      marker.on('click', () => {
        handleSelectEntity({ type: 'observation', data: obs });
      });

      marker.bindTooltip(`
        <div style="font-size:11px; font-family:'Inter',sans-serif; padding:2px 5px;">
          <strong>${obs.species}</strong> (#${obs.id})<br/>
          <span style="color:${fill}; font-weight:600;">[${obs.risk_level}]</span> &bull; 
          <span>${isVerified ? 'Field Verified' : 'AI Detection'}</span>
        </div>
      `, { direction: 'top', offset: [0, -6] });

      marker.addTo(layer);
    });

  }, [showObservations, observations]);

  // Hook Leaflet Map Zoom/Pan Events to Recalculate Dynamic Clustering
  useEffect(() => {
    const map = mapInstanceRef.current;
    if (!map) return;

    renderObservations();

    const handleMove = () => {
      renderObservations();
    };

    map.on('zoomend', handleMove);
    map.on('moveend', handleMove);

    return () => {
      map.off('zoomend', handleMove);
      map.off('moveend', handleMove);
    };
  }, [renderObservations]);

  const containerHeight = typeof height === 'number' ? `${height}px` : height;
  const containerMinHeight = typeof height === 'number' ? `${height}px` : '420px';

  return (
    <div style={{ 
      position: 'relative', 
      width: '100%', 
      height: containerHeight, 
      minHeight: containerMinHeight, 
      borderRadius: 'var(--radius-md)', 
      overflow: 'hidden', 
      border: '1px solid var(--border-color)', 
      backgroundColor: '#17221C' 
    }}>
      {/* 1. Leaflet Canvas Element */}
      <div 
        ref={mapContainerRef} 
        style={{ height: '100%', width: '100%' }} 
      />

      {/* 2. Empty State Overlay (Only shown when filter yields 0 records AND onClearFilters exists) */}
      {showObservations && observations.length === 0 && onClearFilters && (
        <div style={{
          position: 'absolute',
          top: '50%',
          left: '50%',
          transform: 'translate(-50%, -50%)',
          zIndex: 1000,
          backgroundColor: 'rgba(255, 255, 255, 0.98)',
          backdropFilter: 'blur(6px)',
          border: '1px solid var(--border-color)',
          borderRadius: 'var(--radius-md)',
          padding: '24px 32px',
          boxShadow: 'var(--shadow-drawer)',
          textAlign: 'center',
          maxWidth: '380px'
        }}>
          <AlertTriangle size={32} style={{ color: 'var(--risk-high)', margin: '0 auto 10px' }} />
          <h4 style={{ fontSize: '15px', fontWeight: 700, color: 'var(--text-primary)', marginBottom: '6px' }}>
            No observations match current filters
          </h4>
          <p style={{ fontSize: '12px', color: 'var(--text-secondary)', marginBottom: '16px', lineHeight: 1.4 }}>
            Zero observation records match the active criteria. Click Clear Filters to restore the full surveillance dataset.
          </p>
          <button 
            onClick={onClearFilters} 
            className="btn btn-primary btn-sm"
            style={{ display: 'inline-flex', alignItems: 'center', gap: '6px' }}
          >
            <RotateCcw size={13} />
            <span>Clear Filters</span>
          </button>
        </div>
      )}

      {/* 3. Bottom-Left: Scientific GIS Legend */}
      <div style={{
        position: 'absolute',
        bottom: 12,
        left: 12,
        zIndex: 1000,
        backgroundColor: 'rgba(23, 34, 28, 0.92)',
        backdropFilter: 'blur(4px)',
        border: '1px solid rgba(255, 255, 255, 0.15)',
        borderRadius: 'var(--radius-sm)',
        padding: '8px 12px',
        fontSize: '11px',
        color: '#E2E8F0',
        boxShadow: '0 2px 8px rgba(0,0,0,0.5)',
        display: 'flex',
        flexDirection: 'column',
        gap: '4px',
        maxWidth: '240px'
      }}>
        <div style={{ fontWeight: 700, color: '#FFFFFF', marginBottom: '2px', fontSize: '11px', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
          GIS Symbology
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
          <span style={{ width: 8, height: 8, borderRadius: '2px', backgroundColor: '#166534', border: '1px solid #22C55E' }}></span>
          <span>Station (BLR-001 Proxy)</span>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
          <span style={{ width: 8, height: 8, borderRadius: '2px', backgroundColor: '#1E293B', border: '1px solid #64748B' }}></span>
          <span>Field-Emulated Station</span>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
          <span style={{ width: 8, height: 8, borderRadius: '50%', backgroundColor: '#16A34A', border: '1px solid #FFFFFF' }}></span>
          <span>Field Verified Observation</span>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
          <span style={{ width: 8, height: 8, borderRadius: '50%', backgroundColor: '#DC2626', border: '1px solid #FFFFFF' }}></span>
          <span>High/Critical Risk Point</span>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
          <span style={{ width: 14, height: 14, borderRadius: '50%', backgroundColor: '#143823', border: '1px solid #22C55E', color: '#FFF', fontSize: '8px', fontWeight: 'bold', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>47</span>
          <span>Regional Cluster (Zoom to expand)</span>
        </div>
      </div>

      {/* 4. Bottom-Right: Context Notice */}
      <div style={{
        position: 'absolute',
        bottom: 12,
        right: 12,
        zIndex: 1000,
        backgroundColor: 'rgba(23, 34, 28, 0.88)',
        border: '1px solid rgba(255, 255, 255, 0.12)',
        borderRadius: 'var(--radius-sm)',
        padding: '3px 8px',
        fontSize: '10px',
        color: '#94A3B8'
      }}>
        WGS84 GPS Metadata &bull; Esri World Imagery (Satellite Context)
      </div>

      {/* 5. Slide-Out Inspection Drawer (Only visible when an item is selected) */}
      {selectedEntity && (
        <div style={{
          position: 'absolute',
          top: 0,
          right: 0,
          width: '340px',
          height: '100%',
          backgroundColor: 'var(--bg-surface)',
          borderLeft: '1px solid var(--border-color)',
          boxShadow: 'var(--shadow-drawer)',
          zIndex: 2000,
          display: 'flex',
          flexDirection: 'column',
          animation: 'slideInRight 0.2s ease-out'
        }}>
          {/* Drawer Header */}
          <div style={{
            padding: '12px 16px',
            borderBottom: '1px solid var(--border-color)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            backgroundColor: 'var(--bg-app)'
          }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              {selectedEntity.type === 'hotspot' && <Flame size={15} style={{ color: 'var(--risk-high)' }} />}
              {selectedEntity.type === 'station' && <Cpu size={15} style={{ color: 'var(--accent-primary)' }} />}
              {selectedEntity.type === 'observation' && <Eye size={15} style={{ color: 'var(--accent-secondary)' }} />}
              <span style={{ fontSize: '12px', fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.04em' }}>
                {selectedEntity.type === 'hotspot' ? 'Surveillance Hotspot' : (selectedEntity.type === 'station' ? 'Station Telemetry' : 'Observation Record')}
              </span>
            </div>
            <button 
              onClick={handleCloseDrawer} 
              style={{ border: 'none', background: 'none', cursor: 'pointer', color: 'var(--text-secondary)', padding: '2px' }}
            >
              <X size={16} />
            </button>
          </div>

          {/* Drawer Body */}
          <div style={{ flex: 1, padding: '16px', overflowY: 'auto', fontSize: '13px' }}>
            {/* OBSERVATION DETAILS */}
            {selectedEntity.type === 'observation' && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
                <div>
                  <div style={{ fontSize: '11px', color: 'var(--text-secondary)' }}>Record #{selectedEntity.data.id}</div>
                  <strong style={{ fontSize: '16px', color: 'var(--text-primary)' }}>
                    {selectedEntity.data.species}
                  </strong>
                  <div style={{ display: 'flex', gap: '6px', marginTop: '6px' }}>
                    <span className={`tag ${selectedEntity.data.verification_status === 'FIELD_VERIFIED' ? 'tag-low' : 'tag-neutral'}`}>
                      {selectedEntity.data.verification_status === 'FIELD_VERIFIED' ? 'FIELD VERIFIED' : 'AI DETECTION'}
                    </span>
                    <span className={`tag ${selectedEntity.data.risk_level === 'CRITICAL' || selectedEntity.data.risk_level === 'HIGH' ? 'tag-high' : 'tag-neutral'}`}>
                      {selectedEntity.data.risk_level} RISK
                    </span>
                  </div>
                </div>

                {/* Evidence Image */}
                <div style={{ background: 'var(--bg-app)', borderRadius: 'var(--radius-sm)', padding: '8px', border: '1px solid var(--border-color)', textAlign: 'center' }}>
                  {selectedEntity.data.image_url || selectedEntity.data.image_path ? (
                    <img 
                      src={selectedEntity.data.image_url || selectedEntity.data.image_path} 
                      alt={selectedEntity.data.species} 
                      style={{ maxHeight: '140px', maxWidth: '100%', objectFit: 'contain', borderRadius: '4px' }}
                      onError={(e) => {
                        e.target.style.display = 'none';
                        if (e.target.nextSibling) e.target.nextSibling.style.display = 'block';
                      }}
                    />
                  ) : null}
                  <div style={{ display: (selectedEntity.data.image_url || selectedEntity.data.image_path) ? 'none' : 'block', padding: '20px 8px', color: 'var(--text-muted)', fontSize: '12px' }}>
                    [Optical Crop &bull; Specimen #{selectedEntity.data.id}]
                  </div>
                </div>

                <div style={{ display: 'flex', justifyContent: 'space-between', padding: '5px 0', borderBottom: '1px solid var(--border-subtle)' }}>
                  <span style={{ color: 'var(--text-secondary)' }}>Ecological Role:</span>
                  <span>{selectedEntity.data.category || 'Agricultural Pest'}</span>
                </div>

                <div style={{ display: 'flex', justifyContent: 'space-between', padding: '5px 0', borderBottom: '1px solid var(--border-subtle)' }}>
                  <span style={{ color: 'var(--text-secondary)' }}>Confidence:</span>
                  <strong style={{ fontFamily: 'var(--font-mono)' }}>{(selectedEntity.data.confidence * 100).toFixed(1)}%</strong>
                </div>

                <div style={{ display: 'flex', justifyContent: 'space-between', padding: '5px 0', borderBottom: '1px solid var(--border-subtle)' }}>
                  <span style={{ color: 'var(--text-secondary)' }}>Station Node:</span>
                  <span>{selectedEntity.data.camera_id || selectedEntity.data.station_id}</span>
                </div>

                <div style={{ display: 'flex', justifyContent: 'space-between', padding: '5px 0', borderBottom: '1px solid var(--border-subtle)' }}>
                  <span style={{ color: 'var(--text-secondary)' }}>Location:</span>
                  <span>{selectedEntity.data.location_name || 'Field Station'}</span>
                </div>

                <div style={{ display: 'flex', justifyContent: 'space-between', padding: '5px 0', borderBottom: '1px solid var(--border-subtle)' }}>
                  <span style={{ color: 'var(--text-secondary)' }}>Coordinates:</span>
                  <span style={{ fontFamily: 'var(--font-mono)', fontSize: '11px' }}>
                    {selectedEntity.data.latitude?.toFixed(4)}° N, {selectedEntity.data.longitude?.toFixed(4)}° E
                  </span>
                </div>

                <div style={{ display: 'flex', justifyContent: 'space-between', padding: '5px 0', borderBottom: '1px solid var(--border-subtle)' }}>
                  <span style={{ color: 'var(--text-secondary)' }}>Viewpoint:</span>
                  <span>{selectedEntity.data.viewpoint || 'Dorsal'}</span>
                </div>

                <div style={{ display: 'flex', justifyContent: 'space-between', padding: '5px 0' }}>
                  <span style={{ color: 'var(--text-secondary)' }}>Timestamp:</span>
                  <span style={{ fontSize: '11px' }}>
                    {selectedEntity.data.timestamp ? new Date(selectedEntity.data.timestamp).toLocaleString('en-IN') : 'N/A'}
                  </span>
                </div>
              </div>
            )}

            {/* STATION DETAILS */}
            {selectedEntity.type === 'station' && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
                <div>
                  <div style={{ fontSize: '11px', color: 'var(--text-secondary)' }}>Monitoring Station</div>
                  <strong style={{ fontSize: '16px', color: 'var(--text-primary)' }}>
                    {selectedEntity.data.name} ({selectedEntity.data.id})
                  </strong>
                  <div style={{ marginTop: '6px' }}>
                    <span className={`tag ${selectedEntity.data.id === 'BLR-001' ? 'tag-real' : 'tag-sim'}`}>
                      {selectedEntity.data.id === 'BLR-001' ? 'PHYSICAL HOST PROXY' : 'FIELD-EMULATED STATION'}
                    </span>
                  </div>
                </div>

                <div style={{ display: 'flex', justifyContent: 'space-between', padding: '5px 0', borderBottom: '1px solid var(--border-subtle)' }}>
                  <span style={{ color: 'var(--text-secondary)' }}>Location:</span>
                  <span>{selectedEntity.data.location_name}, {selectedEntity.data.state}</span>
                </div>

                <div style={{ display: 'flex', justifyContent: 'space-between', padding: '5px 0', borderBottom: '1px solid var(--border-subtle)' }}>
                  <span style={{ color: 'var(--text-secondary)' }}>Status:</span>
                  <span style={{ color: 'var(--risk-low)', fontWeight: 600 }}>ONLINE</span>
                </div>

                <div style={{ display: 'flex', justifyContent: 'space-between', padding: '5px 0', borderBottom: '1px solid var(--border-subtle)' }}>
                  <span style={{ color: 'var(--text-secondary)' }}>Today Detections:</span>
                  <strong style={{ fontFamily: 'var(--font-mono)' }}>{selectedEntity.data.today_detections || 0}</strong>
                </div>

                <div style={{ display: 'flex', justifyContent: 'space-between', padding: '5px 0' }}>
                  <span style={{ color: 'var(--text-secondary)' }}>Hardware:</span>
                  <span>{selectedEntity.data.edge_hardware || 'Raspberry Pi 5 + Hailo-8'}</span>
                </div>
              </div>
            )}

            {/* HOTSPOT DETAILS */}
            {selectedEntity.type === 'hotspot' && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
                <div>
                  <div style={{ fontSize: '11px', color: 'var(--text-secondary)' }}>Density Hotspot Buffer</div>
                  <strong style={{ fontSize: '16px', color: 'var(--text-primary)' }}>
                    {selectedEntity.data.location_name}
                  </strong>
                  <div style={{ fontSize: '11px', color: 'var(--risk-high)', marginTop: '2px', fontWeight: 600 }}>
                    Surveillance Density Warning ({selectedEntity.data.cluster_id})
                  </div>
                </div>

                <div style={{ display: 'flex', justifyContent: 'space-between', padding: '5px 0', borderBottom: '1px solid var(--border-subtle)' }}>
                  <span style={{ color: 'var(--text-secondary)' }}>Active Observations:</span>
                  <strong style={{ fontFamily: 'var(--font-mono)' }}>{selectedEntity.data.observation_count}</strong>
                </div>

                <div style={{ display: 'flex', justifyContent: 'space-between', padding: '5px 0', borderBottom: '1px solid var(--border-subtle)' }}>
                  <span style={{ color: 'var(--text-secondary)' }}>Dominant Taxon:</span>
                  <strong>{selectedEntity.data.dominant_species}</strong>
                </div>

                <div style={{ display: 'flex', justifyContent: 'space-between', padding: '5px 0', borderBottom: '1px solid var(--border-subtle)' }}>
                  <span style={{ color: 'var(--text-secondary)' }}>Field Verified:</span>
                  <span>{selectedEntity.data.verified_count} verified</span>
                </div>

                <div style={{ display: 'flex', justifyContent: 'space-between', padding: '5px 0' }}>
                  <span style={{ color: 'var(--text-secondary)' }}>Spatial Buffer Radius:</span>
                  <span>{selectedEntity.data.radius_km} km</span>
                </div>
              </div>
            )}
          </div>

          {/* Drawer Footer Actions */}
          <div style={{
            padding: '12px 16px',
            borderTop: '1px solid var(--border-color)',
            backgroundColor: 'var(--bg-app)',
            display: 'flex',
            justifyContent: 'flex-end',
            gap: '8px'
          }}>
            <button 
              onClick={handleCloseDrawer} 
              className="btn btn-secondary btn-sm"
            >
              Dismiss
            </button>

            {selectedEntity.type === 'observation' && onVerifyObservation && (
              <button 
                onClick={() => {
                  onVerifyObservation(selectedEntity.data);
                }} 
                className="btn btn-secondary btn-sm"
                style={{ display: 'inline-flex', alignItems: 'center', gap: '4px' }}
              >
                <CheckCircle size={12} style={{ color: 'var(--risk-low)' }} />
                <span>Verify</span>
              </button>
            )}

            {selectedEntity.type === 'observation' && onSelectObservation && (
              <button 
                onClick={() => {
                  onSelectObservation(selectedEntity.data);
                }} 
                className="btn btn-primary btn-sm"
                style={{ display: 'inline-flex', alignItems: 'center', gap: '4px' }}
              >
                <span>Open Record</span>
                <ExternalLink size={12} />
              </button>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
