import React, { useState, useMemo } from 'react';
import { 
  Database, 
  Download, 
  Search, 
  Filter, 
  RefreshCw, 
  Eye, 
  CheckCircle,
  X,
  Calendar,
  ExternalLink
} from 'lucide-react';

export default function DataExplorerView({ observations = [], onSelectObservation, onRefresh }) {
  const [searchTerm, setSearchTerm] = useState('');
  const [categoryFilter, setCategoryFilter] = useState('ALL');
  const [riskFilter, setRiskFilter] = useState('ALL');
  const [verificationFilter, setVerificationFilter] = useState('ALL');
  
  // Drawer state for selected observation
  const [activeDrawerObs, setActiveDrawerObs] = useState(null);

  const filteredObservations = useMemo(() => {
    return observations.filter((obs) => {
      if (searchTerm) {
        const q = searchTerm.toLowerCase();
        const matchSpecies = obs.species && obs.species.toLowerCase().includes(q);
        const matchLoc = obs.location_name && obs.location_name.toLowerCase().includes(q);
        const matchStation = (obs.station_id || obs.camera_id) && (obs.station_id || obs.camera_id).toLowerCase().includes(q);
        if (!matchSpecies && !matchLoc && !matchStation) return false;
      }

      if (categoryFilter !== 'ALL' && !obs.category.includes(categoryFilter)) return false;
      if (riskFilter !== 'ALL' && obs.risk_level !== riskFilter) return false;
      if (verificationFilter !== 'ALL' && obs.verification_status !== verificationFilter) return false;

      return true;
    });
  }, [observations, searchTerm, categoryFilter, riskFilter, verificationFilter]);

  const handleExportCsv = () => {
    window.location.href = '/api/observations/export/csv';
  };

  return (
    <div>
      {/* 1. Scientific Header & Operational Controls */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-end', marginBottom: '14px' }}>
        <div>
          <h2 style={{ fontSize: '20px', fontWeight: 700, color: 'var(--text-primary)', display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Database size={20} style={{ color: 'var(--accent-secondary)' }} />
            <span>Field Observations Ledger</span>
          </h2>
          <p style={{ fontSize: '12px', color: 'var(--text-secondary)', marginTop: '2px' }}>
            Permanent surveillance ledger &bull; Edge inferences, viewpoint metadata &bull; RFC-4180 CSV export
          </p>
        </div>

        <div style={{ display: 'flex', gap: '8px' }}>
          <button onClick={onRefresh} className="btn btn-secondary btn-sm" title="Refresh records">
            <RefreshCw size={13} />
            <span>Refresh</span>
          </button>
          <button onClick={handleExportCsv} className="btn btn-primary btn-sm" title="Download standard CSV export">
            <Download size={13} />
            <span>Export CSV</span>
          </button>
        </div>
      </div>

      {/* 2. Structured Search & Filters */}
      <div className="panel" style={{ marginBottom: '16px', padding: '10px 16px' }}>
        <div style={{ display: 'grid', gridTemplateColumns: '1.5fr repeat(3, 1fr)', gap: '10px' }}>
          <div style={{ position: 'relative' }}>
            <Search size={14} style={{ position: 'absolute', left: '10px', top: '9px', color: 'var(--text-secondary)' }} />
            <input
              type="text"
              placeholder="Search species, station, location..."
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              className="control-input"
              style={{ width: '100%', paddingLeft: '32px' }}
            />
          </div>

          <select 
            value={categoryFilter} 
            onChange={(e) => setCategoryFilter(e.target.value)} 
            className="control-select"
          >
            <option value="ALL">All Categories</option>
            <option value="Pest">Agricultural Pest</option>
            <option value="Beneficial">Beneficial Pollinator</option>
            <option value="Invasive">Invasive Taxa</option>
            <option value="Predatory">Predatory Vector</option>
          </select>

          <select 
            value={riskFilter} 
            onChange={(e) => setRiskFilter(e.target.value)} 
            className="control-select"
          >
            <option value="ALL">All Risk Levels</option>
            <option value="CRITICAL">Critical</option>
            <option value="HIGH">High</option>
            <option value="MODERATE">Moderate</option>
            <option value="LOW">Low</option>
          </select>

          <select 
            value={verificationFilter} 
            onChange={(e) => setVerificationFilter(e.target.value)} 
            className="control-select"
          >
            <option value="ALL">All Verification Statuses</option>
            <option value="FIELD_VERIFIED">Field Verified</option>
            <option value="AI_DETECTED">AI Detected (Unverified)</option>
            <option value="FALSE_ALERT">False Alert</option>
          </select>
        </div>
      </div>

      {/* 3. Scientific Observation Table */}
      <div className="data-table-container">
        <table className="data-table">
          <thead>
            <tr>
              <th style={{ width: '130px' }}>Timestamp</th>
              <th>Species Identification</th>
              <th>Ecological Category</th>
              <th>Station Node</th>
              <th>Confidence</th>
              <th>Risk Level</th>
              <th>Verification</th>
            </tr>
          </thead>
          <tbody>
            {filteredObservations.length === 0 ? (
              <tr>
                <td colSpan="7" style={{ textAlign: 'center', padding: '32px', color: 'var(--text-muted)' }}>
                  No field observations match current filter criteria.
                </td>
              </tr>
            ) : (
              filteredObservations.map((obs) => {
                const isVerified = obs.verification_status === 'FIELD_VERIFIED';
                const isCrit = obs.risk_level === 'CRITICAL';
                const isHigh = obs.risk_level === 'HIGH';

                return (
                  <tr key={obs.id} onClick={() => setActiveDrawerObs(obs)}>
                    <td style={{ fontFamily: 'var(--font-mono)', fontSize: '12px', color: 'var(--text-secondary)' }}>
                      {obs.timestamp ? obs.timestamp.split('T')[0] + ' ' + (obs.timestamp.split('T')[1]?.substring(0, 5) || '') : '2026-09-08 11:30'}
                    </td>
                    <td>
                      <strong style={{ color: 'var(--text-primary)' }}>{obs.species}</strong>
                      <div style={{ fontSize: '11px', color: 'var(--text-muted)' }}>{obs.location_name || 'GKVK Corridor'}</div>
                    </td>
                    <td>
                      <span className="tag tag-neutral">{obs.category}</span>
                    </td>
                    <td style={{ fontFamily: 'var(--font-mono)', fontSize: '12px' }}>
                      {obs.camera_id || obs.station_id || 'BLR-001'}
                    </td>
                    <td style={{ fontFamily: 'var(--font-mono)', fontSize: '12px' }}>
                      {(obs.confidence * 100).toFixed(1)}%
                    </td>
                    <td>
                      <span className={`tag ${isCrit ? 'tag-crit' : (isHigh ? 'tag-high' : 'tag-neutral')}`}>
                        {obs.risk_level || 'LOW'}
                      </span>
                    </td>
                    <td>
                      <span className={`tag ${isVerified ? 'tag-low' : 'tag-neutral'}`}>
                        {isVerified ? 'FIELD VERIFIED' : 'AI ONLY'}
                      </span>
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>

      {/* 4. Slide-Out Observation Detail Drawer */}
      {activeDrawerObs && (
        <div className="drawer-backdrop" onClick={() => setActiveDrawerObs(null)}>
          <div className="drawer-panel" onClick={(e) => e.stopPropagation()}>
            <div className="drawer-header">
              <div>
                <div style={{ fontSize: '11px', color: 'var(--text-secondary)', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
                  Observation Evidence #{activeDrawerObs.id}
                </div>
                <strong style={{ fontSize: '15px', color: 'var(--text-primary)' }}>
                  {activeDrawerObs.species}
                </strong>
              </div>
              <button onClick={() => setActiveDrawerObs(null)} className="btn btn-ghost btn-sm">✕</button>
            </div>

            <div className="drawer-body" style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
              {/* Evidence Crop Image */}
              <div style={{ background: 'var(--bg-app)', border: '1px solid var(--border-color)', borderRadius: 'var(--radius-sm)', padding: '12px', textAlign: 'center' }}>
                {activeDrawerObs.image_path ? (
                  <img 
                    src={activeDrawerObs.image_path} 
                    alt={activeDrawerObs.species} 
                    style={{ maxHeight: '180px', maxWidth: '100%', objectFit: 'contain', borderRadius: '4px' }}
                    onError={(e) => {
                      e.target.style.display = 'none';
                      e.target.nextSibling.style.display = 'block';
                    }}
                  />
                ) : null}
                <div style={{ display: activeDrawerObs.image_path ? 'none' : 'block', padding: '24px 8px', color: 'var(--text-muted)', fontSize: '12px' }}>
                  [Optical Trap Crop Logged &bull; Sensor Resolution 4056x3040]
                </div>
              </div>

              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '10px' }}>
                <div style={{ background: 'var(--bg-app)', padding: '10px', borderRadius: 'var(--radius-sm)' }}>
                  <div style={{ fontSize: '11px', color: 'var(--text-secondary)' }}>Model Confidence</div>
                  <div style={{ fontSize: '15px', fontWeight: 700, fontFamily: 'var(--font-mono)' }}>
                    {(activeDrawerObs.confidence * 100).toFixed(1)}%
                  </div>
                </div>
                <div style={{ background: 'var(--bg-app)', padding: '10px', borderRadius: 'var(--radius-sm)' }}>
                  <div style={{ fontSize: '11px', color: 'var(--text-secondary)' }}>Viewpoint Angle</div>
                  <div style={{ fontSize: '13px', fontWeight: 600 }}>
                    {activeDrawerObs.viewpoint || 'Dorsal (0°)'}
                  </div>
                </div>
              </div>

              <div style={{ display: 'flex', justifyContent: 'space-between', padding: '8px 0', borderBottom: '1px solid var(--border-subtle)' }}>
                <span style={{ color: 'var(--text-secondary)' }}>Station Node:</span>
                <strong>{activeDrawerObs.camera_id || activeDrawerObs.station_id || 'BLR-001'}</strong>
              </div>

              <div style={{ display: 'flex', justifyContent: 'space-between', padding: '8px 0', borderBottom: '1px solid var(--border-subtle)' }}>
                <span style={{ color: 'var(--text-secondary)' }}>Location:</span>
                <span>{activeDrawerObs.location_name}, {activeDrawerObs.state}</span>
              </div>

              <div style={{ display: 'flex', justifyContent: 'space-between', padding: '8px 0', borderBottom: '1px solid var(--border-subtle)' }}>
                <span style={{ color: 'var(--text-secondary)' }}>Sensor Coordinates:</span>
                <span style={{ fontFamily: 'var(--font-mono)' }}>{activeDrawerObs.latitude}° N, {activeDrawerObs.longitude}° E</span>
              </div>

              <div style={{ display: 'flex', justifyContent: 'space-between', padding: '8px 0', borderBottom: '1px solid var(--border-subtle)' }}>
                <span style={{ color: 'var(--text-secondary)' }}>Risk Score Contribution:</span>
                <strong style={{ fontFamily: 'var(--font-mono)' }}>{activeDrawerObs.activity_score || 25}</strong>
              </div>

              <div style={{ display: 'flex', justifyContent: 'space-between', padding: '8px 0' }}>
                <span style={{ color: 'var(--text-secondary)' }}>Verification Status:</span>
                <span className={`tag ${activeDrawerObs.verification_status === 'FIELD_VERIFIED' ? 'tag-low' : 'tag-neutral'}`}>
                  {activeDrawerObs.verification_status}
                </span>
              </div>
            </div>

            <div className="drawer-footer">
              <button onClick={() => setActiveDrawerObs(null)} className="btn btn-secondary btn-sm">
                Close
              </button>
              <button 
                onClick={() => {
                  const obs = activeDrawerObs;
                  setActiveDrawerObs(null);
                  if (onSelectObservation) onSelectObservation(obs);
                }} 
                className="btn btn-primary btn-sm"
              >
                Launch Verification Modal
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
