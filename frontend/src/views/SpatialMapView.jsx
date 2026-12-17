import React, { useState, useEffect, useMemo } from 'react';
import { 
  MapPin, 
  Layers, 
  Search, 
  RotateCcw, 
  CheckSquare, 
  Square, 
  Radio, 
  SlidersHorizontal, 
  X, 
  Flame, 
  ShieldCheck, 
  Cpu, 
  Compass,
  AlertTriangle
} from 'lucide-react';
import IndiaMapView from '../components/IndiaMapView';
import { 
  filterObservations, 
  filterHotspots, 
  resolveMapSearch,
  STATION_METADATA 
} from '../utils/gisDataEngine';

export default function SpatialMapView({ 
  stations = [], 
  observations = [], 
  onSelectObservation 
}) {
  // 1. Basemap State (Default: Satellite)
  const [activeBasemap, setActiveBasemap] = useState('satellite');

  // 2. Search & Map Focus State
  const [searchQuery, setSearchQuery] = useState('');
  const [mapFocus, setMapFocus] = useState(null);

  // 3. Layer Toggles (Section 5)
  const [showObservations, setShowObservations] = useState(true);
  const [showStations, setShowStations] = useState(true);
  const [showHotspots, setShowHotspots] = useState(true);
  const [showAdminBoundaries, setShowAdminBoundaries] = useState(false);

  // 4. Data Status Radio (Section 5: ALL | FIELD_VERIFIED | AI_DETECTED | PENDING_REVIEW)
  const [dataStatus, setDataStatus] = useState('ALL');

  // 5. Observation Filters
  const [selectedSpecies, setSelectedSpecies] = useState('ALL');
  const [selectedCategory, setSelectedCategory] = useState('ALL');
  const [selectedRisk, setSelectedRisk] = useState('ALL');
  const [selectedStation, setSelectedStation] = useState('ALL');
  const [timeWindow, setTimeWindow] = useState('ALL'); // 'ALL' | '30D' | '7D' | '24H'

  // 6. Selected Inspection Entity
  const [activeEntity, setActiveEntity] = useState(null);

  // 7. Backend DBSCAN Hotspots
  const [rawHotspots, setRawHotspots] = useState([]);

  useEffect(() => {
    fetch('/api/analytics/spatial-clusters?verified_only=false')
      .then((res) => res.json())
      .then((data) => {
        if (data.clusters) setRawHotspots(data.clusters);
      })
      .catch(console.error);
  }, []);

  // Compute Filtered Observations using Pure Data Engine
  const filteredObservations = useMemo(() => {
    return filterObservations(observations, {
      species: selectedSpecies,
      category: selectedCategory,
      risk: selectedRisk,
      dataStatus,
      station: selectedStation,
      timeWindow,
      searchQuery
    });
  }, [
    observations, 
    selectedSpecies, 
    selectedCategory, 
    selectedRisk, 
    dataStatus, 
    selectedStation, 
    timeWindow, 
    searchQuery
  ]);

  // Compute Active Hotspots linked to Filtered Observations
  const activeHotspots = useMemo(() => {
    return filterHotspots(rawHotspots, filteredObservations);
  }, [rawHotspots, filteredObservations]);

  // Unique lists for dropdowns
  const speciesList = useMemo(() => {
    const s = new Set();
    observations.forEach((o) => o.species && s.add(o.species));
    return Array.from(s).sort();
  }, [observations]);

  const categoryList = useMemo(() => {
    const c = new Set();
    observations.forEach((o) => o.category && c.add(o.category));
    return Array.from(c).sort();
  }, [observations]);

  // Check if any filter is active
  const isAnyFilterActive = useMemo(() => {
    return (
      selectedSpecies !== 'ALL' ||
      selectedCategory !== 'ALL' ||
      selectedRisk !== 'ALL' ||
      dataStatus !== 'ALL' ||
      selectedStation !== 'ALL' ||
      timeWindow !== 'ALL' ||
      searchQuery.trim() !== ''
    );
  }, [selectedSpecies, selectedCategory, selectedRisk, dataStatus, selectedStation, timeWindow, searchQuery]);

  // Reset all filters to default
  const handleClearFilters = () => {
    setSelectedSpecies('ALL');
    setSelectedCategory('ALL');
    setSelectedRisk('ALL');
    setDataStatus('ALL');
    setSelectedStation('ALL');
    setTimeWindow('ALL');
    setSearchQuery('');
    setMapFocus({ lat: 16.0, lon: 77.5, zoom: 6 });
  };

  // Reset view to national bounds
  const handleResetView = () => {
    setMapFocus({
      bounds: [
        [9.5, 73.0],
        [21.5, 82.0]
      ]
    });
  };

  // Handle Search Execution
  const handleSearchSubmit = (e) => {
    e.preventDefault();
    if (!searchQuery.trim()) return;

    const result = resolveMapSearch(searchQuery, observations, stations);
    if (result.matchType === 'station') {
      setMapFocus({ lat: result.lat, lon: result.lon, zoom: result.zoom });
      setActiveEntity({ type: 'station', data: result.target });
    } else if (result.matchType === 'observation') {
      setMapFocus({ lat: result.lat, lon: result.lon, zoom: result.zoom });
      setActiveEntity({ type: 'observation', data: result.target });
    } else if (result.matchType === 'species' || result.matchType === 'location') {
      setMapFocus({ bounds: result.bounds });
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
      {/* 1. TOP MAP TOOLBAR (Section 14) */}
      <div style={{
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between',
        flexWrap: 'wrap',
        gap: '10px',
        backgroundColor: 'var(--bg-surface)',
        border: '1px solid var(--border-color)',
        borderRadius: 'var(--radius-sm)',
        padding: '8px 14px',
        boxShadow: 'var(--shadow-subtle)'
      }}>
        {/* Left: Search Input Box */}
        <form onSubmit={handleSearchSubmit} style={{ position: 'relative', width: '320px', maxWidth: '100%' }}>
          <Search size={14} style={{ position: 'absolute', left: '10px', top: '8px', color: 'var(--text-muted)' }} />
          <input
            type="text"
            placeholder="Search location, species, station (e.g. HYD-005)..."
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            className="control-input"
            style={{ width: '100%', paddingLeft: '32px', paddingRight: '28px', height: '30px', fontSize: '12px' }}
          />
          {searchQuery && (
            <button 
              type="button"
              onClick={() => setSearchQuery('')}
              style={{ position: 'absolute', right: '8px', top: '7px', border: 'none', background: 'none', cursor: 'pointer', color: 'var(--text-muted)' }}
            >
              <X size={13} />
            </button>
          )}
        </form>

        {/* Center: Real Basemap Switcher Buttons (Section 3) */}
        <div style={{
          display: 'flex',
          backgroundColor: 'var(--bg-app)',
          border: '1px solid var(--border-color)',
          borderRadius: 'var(--radius-sm)',
          padding: '2px',
          gap: '2px'
        }}>
          {[
            { id: 'satellite', label: 'SATELLITE' },
            { id: 'hybrid', label: 'HYBRID' },
            { id: 'street', label: 'STREET' }
          ].map((b) => (
            <button
              key={b.id}
              onClick={() => setActiveBasemap(b.id)}
              style={{
                border: 'none',
                background: activeBasemap === b.id ? 'var(--accent-primary)' : 'transparent',
                color: activeBasemap === b.id ? '#FFFFFF' : 'var(--text-secondary)',
                padding: '4px 10px',
                borderRadius: '2px',
                cursor: 'pointer',
                fontSize: '11px',
                fontWeight: activeBasemap === b.id ? 700 : 500,
                fontFamily: 'inherit',
                transition: 'all 0.1s ease'
              }}
            >
              {b.label}
            </button>
          ))}
        </div>

        {/* Right: Reset View & Clear Filters Buttons */}
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
          <button
            onClick={handleResetView}
            className="btn btn-secondary btn-sm"
            style={{ display: 'flex', alignItems: 'center', gap: '5px', fontSize: '11px', padding: '4px 10px' }}
            title="Reset Map Bounds to National Overview"
          >
            <Compass size={13} />
            <span>Reset View</span>
          </button>

          {isAnyFilterActive && (
            <button
              onClick={handleClearFilters}
              className="btn btn-secondary btn-sm"
              style={{ display: 'flex', alignItems: 'center', gap: '5px', fontSize: '11px', padding: '4px 10px', color: 'var(--risk-crit)' }}
              title="Clear All Observation Filters"
            >
              <RotateCcw size={13} />
              <span>Clear Filters</span>
            </button>
          )}
        </div>
      </div>

      {/* 2. MAIN WORKSPACE: LEFT CONTROL RAIL + CENTER SATELLITE MAP */}
      <div style={{
        display: 'flex',
        gap: '10px',
        height: 'calc(100vh - 190px)',
        minHeight: '640px',
        alignItems: 'stretch'
      }}>
        {/* LEFT COMPACT CONTROL RAIL (240px wide) */}
        <div style={{
          width: '240px',
          flexShrink: 0,
          backgroundColor: 'var(--bg-surface)',
          border: '1px solid var(--border-color)',
          borderRadius: 'var(--radius-sm)',
          padding: '12px',
          display: 'flex',
          flexDirection: 'column',
          gap: '12px',
          overflowY: 'auto',
          fontSize: '12px',
          boxShadow: 'var(--shadow-subtle)'
        }}>
          {/* SECTION A: DATA LAYERS (Section 5) */}
          <div style={{ borderBottom: '1px solid var(--border-subtle)', paddingBottom: '10px' }}>
            <div style={{ fontSize: '11px', fontWeight: 700, color: 'var(--text-secondary)', textTransform: 'uppercase', letterSpacing: '0.04em', marginBottom: '8px', display: 'flex', alignItems: 'center', gap: '6px' }}>
              <Layers size={13} style={{ color: 'var(--accent-primary)' }} />
              <span>Data Layers</span>
            </div>

            <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
              <label style={{ display: 'flex', alignItems: 'center', gap: '8px', cursor: 'pointer' }}>
                <input 
                  type="checkbox" 
                  checked={showObservations} 
                  onChange={(e) => setShowObservations(e.target.checked)} 
                />
                <span>Observations Layer</span>
              </label>

              <label style={{ display: 'flex', alignItems: 'center', gap: '8px', cursor: 'pointer' }}>
                <input 
                  type="checkbox" 
                  checked={showStations} 
                  onChange={(e) => setShowStations(e.target.checked)} 
                />
                <span>Monitoring Stations</span>
              </label>

              <label style={{ display: 'flex', alignItems: 'center', gap: '8px', cursor: 'pointer' }}>
                <input 
                  type="checkbox" 
                  checked={showHotspots} 
                  onChange={(e) => setShowHotspots(e.target.checked)} 
                />
                <span>Potential Hotspots</span>
              </label>

              <label style={{ display: 'flex', alignItems: 'center', gap: '8px', cursor: 'pointer' }}>
                <input 
                  type="checkbox" 
                  checked={showAdminBoundaries} 
                  onChange={(e) => setShowAdminBoundaries(e.target.checked)} 
                />
                <span>Admin Boundaries</span>
              </label>
            </div>
          </div>

          {/* SECTION B: DATA STATUS RADIO (Section 5) */}
          <div style={{ borderBottom: '1px solid var(--border-subtle)', paddingBottom: '10px' }}>
            <div style={{ fontSize: '11px', fontWeight: 700, color: 'var(--text-secondary)', textTransform: 'uppercase', letterSpacing: '0.04em', marginBottom: '8px', display: 'flex', alignItems: 'center', gap: '6px' }}>
              <ShieldCheck size={13} style={{ color: 'var(--risk-low)' }} />
              <span>Data Status</span>
            </div>

            <div style={{ display: 'flex', flexDirection: 'column', gap: '5px' }}>
              {[
                { id: 'ALL', label: 'All observations' },
                { id: 'FIELD_VERIFIED', label: 'Field verified' },
                { id: 'AI_DETECTED', label: 'AI detected' },
                { id: 'PENDING_REVIEW', label: 'Pending review' }
              ].map((s) => (
                <label key={s.id} style={{ display: 'flex', alignItems: 'center', gap: '8px', cursor: 'pointer' }}>
                  <input 
                    type="radio" 
                    name="dataStatus" 
                    value={s.id} 
                    checked={dataStatus === s.id} 
                    onChange={() => setDataStatus(s.id)} 
                  />
                  <span>{s.label}</span>
                </label>
              ))}
            </div>
          </div>

          {/* SECTION C: OBSERVATION FILTERS (Section 4 & 14) */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
            <div style={{ fontSize: '11px', fontWeight: 700, color: 'var(--text-secondary)', textTransform: 'uppercase', letterSpacing: '0.04em', display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
              <span style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                <SlidersHorizontal size={13} style={{ color: 'var(--accent-primary)' }} />
                <span>Filters</span>
              </span>
              {isAnyFilterActive && (
                <button 
                  onClick={handleClearFilters}
                  style={{ border: 'none', background: 'none', color: 'var(--risk-crit)', fontSize: '10px', fontWeight: 600, cursor: 'pointer' }}
                >
                  Reset
                </button>
              )}
            </div>

            {/* Species Select */}
            <div style={{ display: 'flex', flexDirection: 'column', gap: '3px' }}>
              <label style={{ fontSize: '11px', color: 'var(--text-secondary)', fontWeight: 600 }}>Species</label>
              <select 
                value={selectedSpecies} 
                onChange={(e) => setSelectedSpecies(e.target.value)} 
                className="control-select"
                style={{ width: '100%', fontSize: '11px', height: '28px' }}
              >
                <option value="ALL">All Species ({speciesList.length})</option>
                {speciesList.map((sp) => (
                  <option key={sp} value={sp}>{sp}</option>
                ))}
              </select>
            </div>

            {/* Category Select */}
            <div style={{ display: 'flex', flexDirection: 'column', gap: '3px' }}>
              <label style={{ fontSize: '11px', color: 'var(--text-secondary)', fontWeight: 600 }}>Category</label>
              <select 
                value={selectedCategory} 
                onChange={(e) => setSelectedCategory(e.target.value)} 
                className="control-select"
                style={{ width: '100%', fontSize: '11px', height: '28px' }}
              >
                <option value="ALL">All Categories</option>
                <option value="Agricultural Pest">Agricultural Pest</option>
                <option value="Invasive / Agricultural Pest">Invasive / Agricultural Pest</option>
                <option value="Beneficial">Beneficial (Pollinators)</option>
                <option value="Predatory">Predatory</option>
                <option value="Unknown / Other Insect">Unknown / Other Insect</option>
              </select>
            </div>

            {/* Risk Select */}
            <div style={{ display: 'flex', flexDirection: 'column', gap: '3px' }}>
              <label style={{ fontSize: '11px', color: 'var(--text-secondary)', fontWeight: 600 }}>Risk Priority</label>
              <select 
                value={selectedRisk} 
                onChange={(e) => setSelectedRisk(e.target.value)} 
                className="control-select"
                style={{ width: '100%', fontSize: '11px', height: '28px' }}
              >
                <option value="ALL">All Risk Levels</option>
                <option value="CRITICAL">Critical</option>
                <option value="HIGH">High</option>
                <option value="MODERATE">Moderate</option>
                <option value="LOW">Low</option>
              </select>
            </div>

            {/* Station Select */}
            <div style={{ display: 'flex', flexDirection: 'column', gap: '3px' }}>
              <label style={{ fontSize: '11px', color: 'var(--text-secondary)', fontWeight: 600 }}>Monitoring Station</label>
              <select 
                value={selectedStation} 
                onChange={(e) => setSelectedStation(e.target.value)} 
                className="control-select"
                style={{ width: '100%', fontSize: '11px', height: '28px' }}
              >
                <option value="ALL">All Stations ({stations.length})</option>
                {stations.map((st) => {
                  const sId = st.id || st.station_id || '';
                  const sName = (st.name || '').split(' ')[0] || sId;
                  return (
                    <option key={sId} value={sId}>{sId} - {sName}</option>
                  );
                })}
              </select>
            </div>

            {/* Time Window Buttons */}
            <div style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
              <label style={{ fontSize: '11px', color: 'var(--text-secondary)', fontWeight: 600 }}>Time Window</label>
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '4px' }}>
                {[
                  { id: 'ALL', label: 'All Time' },
                  { id: '30D', label: '30 Days' },
                  { id: '7D', label: '7 Days' },
                  { id: '24H', label: '24 Hours' }
                ].map((t) => (
                  <button
                    key={t.id}
                    onClick={() => setTimeWindow(t.id)}
                    style={{
                      border: '1px solid var(--border-color)',
                      background: timeWindow === t.id ? 'var(--accent-primary)' : 'var(--bg-app)',
                      color: timeWindow === t.id ? '#FFFFFF' : 'var(--text-secondary)',
                      fontSize: '10px',
                      fontWeight: timeWindow === t.id ? 700 : 500,
                      padding: '4px 0',
                      borderRadius: '2px',
                      cursor: 'pointer'
                    }}
                  >
                    {t.label}
                  </button>
                ))}
              </div>
            </div>
          </div>

          {/* TELEMETRY SUMMARY */}
          <div style={{ marginTop: 'auto', paddingTop: '10px', borderTop: '1px solid var(--border-subtle)', fontSize: '11px' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '2px' }}>
              <span style={{ color: 'var(--text-muted)' }}>Visible Records:</span>
              <strong style={{ fontFamily: 'var(--font-mono)' }}>{filteredObservations.length} / {observations.length}</strong>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '2px' }}>
              <span style={{ color: 'var(--text-muted)' }}>Active Nodes:</span>
              <strong style={{ fontFamily: 'var(--font-mono)' }}>{stations.length}</strong>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span style={{ color: 'var(--text-muted)' }}>Active Hotspots:</span>
              <strong style={{ fontFamily: 'var(--font-mono)', color: 'var(--risk-high)' }}>{activeHotspots.length}</strong>
            </div>
          </div>
        </div>

        {/* CENTER SATELLITE MAP WORKSPACE */}
        <div style={{ flex: 1, minWidth: 0, height: '100%', position: 'relative' }}>
          <IndiaMapView 
            stations={stations}
            observations={filteredObservations}
            clusters={activeHotspots}
            height="100%"
            activeBasemap={activeBasemap}
            showStations={showStations}
            showObservations={showObservations}
            showHotspots={showHotspots}
            showAdminBoundaries={showAdminBoundaries}
            mapFocus={mapFocus}
            activeEntity={activeEntity}
            onSelectObservation={(obs) => {
              setActiveEntity({ type: 'observation', data: obs });
              if (onSelectObservation) onSelectObservation(obs);
            }}
            onSelectStation={(st) => {
              setActiveEntity({ type: 'station', data: st });
            }}
            onCloseDrawer={() => setActiveEntity(null)}
            onVerifyObservation={(obs) => {
              if (onSelectObservation) onSelectObservation(obs);
            }}
            onClearFilters={handleClearFilters}
            autoFit={true}
          />
        </div>
      </div>

      {/* 3. BOTTOM RESULT INDICATOR & FILTER SUMMARY */}
      <div style={{
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between',
        flexWrap: 'wrap',
        gap: '8px',
        backgroundColor: 'var(--bg-surface)',
        border: '1px solid var(--border-color)',
        borderRadius: 'var(--radius-sm)',
        padding: '5px 12px',
        fontSize: '11px',
        color: 'var(--text-secondary)'
      }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
          <span style={{ color: 'var(--text-primary)', fontWeight: 600 }}>
            Showing <strong style={{ fontFamily: 'var(--font-mono)' }}>{filteredObservations.length}</strong> of {observations.length} observations
          </span>

          {isAnyFilterActive && <span style={{ color: 'var(--text-muted)' }}>&bull;</span>}

          {/* Active Filter Chips */}
          {selectedSpecies !== 'ALL' && (
            <span className="tag tag-neutral" style={{ display: 'inline-flex', alignItems: 'center', gap: '4px' }}>
              <span>Species: {selectedSpecies}</span>
              <button onClick={() => setSelectedSpecies('ALL')} style={{ border: 'none', background: 'none', cursor: 'pointer', padding: 0 }}>✕</button>
            </span>
          )}

          {selectedCategory !== 'ALL' && (
            <span className="tag tag-neutral" style={{ display: 'inline-flex', alignItems: 'center', gap: '4px' }}>
              <span>Category: {selectedCategory}</span>
              <button onClick={() => setSelectedCategory('ALL')} style={{ border: 'none', background: 'none', cursor: 'pointer', padding: 0 }}>✕</button>
            </span>
          )}

          {selectedRisk !== 'ALL' && (
            <span className="tag tag-neutral" style={{ display: 'inline-flex', alignItems: 'center', gap: '4px' }}>
              <span>Risk: {selectedRisk}</span>
              <button onClick={() => setSelectedRisk('ALL')} style={{ border: 'none', background: 'none', cursor: 'pointer', padding: 0 }}>✕</button>
            </span>
          )}

          {dataStatus !== 'ALL' && (
            <span className="tag tag-neutral" style={{ display: 'inline-flex', alignItems: 'center', gap: '4px' }}>
              <span>Status: {dataStatus}</span>
              <button onClick={() => setDataStatus('ALL')} style={{ border: 'none', background: 'none', cursor: 'pointer', padding: 0 }}>✕</button>
            </span>
          )}

          {selectedStation !== 'ALL' && (
            <span className="tag tag-neutral" style={{ display: 'inline-flex', alignItems: 'center', gap: '4px' }}>
              <span>Station: {selectedStation}</span>
              <button onClick={() => setSelectedStation('ALL')} style={{ border: 'none', background: 'none', cursor: 'pointer', padding: 0 }}>✕</button>
            </span>
          )}

          {timeWindow !== 'ALL' && (
            <span className="tag tag-neutral" style={{ display: 'inline-flex', alignItems: 'center', gap: '4px' }}>
              <span>Time: {timeWindow}</span>
              <button onClick={() => setTimeWindow('ALL')} style={{ border: 'none', background: 'none', cursor: 'pointer', padding: 0 }}>✕</button>
            </span>
          )}

          {searchQuery && (
            <span className="tag tag-neutral" style={{ display: 'inline-flex', alignItems: 'center', gap: '4px' }}>
              <span>Search: "{searchQuery}"</span>
              <button onClick={() => setSearchQuery('')} style={{ border: 'none', background: 'none', cursor: 'pointer', padding: 0 }}>✕</button>
            </span>
          )}
        </div>

        <div>
          <span>WGS84 GPS Sensor Metadata &bull; Esri World Imagery (Satellite Context)</span>
        </div>
      </div>
    </div>
  );
}
