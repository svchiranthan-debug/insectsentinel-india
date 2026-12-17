import React from 'react';
import { 
  AlertTriangle, 
  ArrowRight, 
  Clock, 
  MapPin, 
  TrendingUp, 
  Activity, 
  ShieldCheck, 
  Eye, 
  Cpu, 
  Flame 
} from 'lucide-react';
import IndiaMapView from '../components/IndiaMapView';
import { TrendAreaChart } from '../components/ChartComponents';

export default function DashboardView({ 
  kpis, 
  stations = [], 
  spatialData, 
  recentTrends = [], 
  alerts = [], 
  recentObservations = [],
  onSelectObservation,
  onNavigateTab
}) {
  const currentDateStr = new Date().toLocaleDateString('en-IN', {
    weekday: 'short',
    year: 'numeric',
    month: 'short',
    day: 'numeric'
  });

  return (
    <div>
      {/* 1. Header: Institutional System Status & Surveillance Scope */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-end', marginBottom: '14px' }}>
        <div>
          <h2 style={{ fontSize: '20px', fontWeight: 700, color: 'var(--text-primary)', letterSpacing: '-0.01em' }}>
            National Insect Surveillance
          </h2>
          <p style={{ fontSize: '12px', color: 'var(--text-secondary)', marginTop: '2px' }}>
            Multi-station optical trap telemetry &bull; Agro-climatic corridors &bull; Automated computer-vision detection
          </p>
        </div>
        <div style={{ fontSize: '11px', color: 'var(--text-secondary)', textAlign: 'right' }}>
          <div><strong>Surveillance Date:</strong> {currentDateStr}</div>
          <div style={{ color: 'var(--risk-low)', fontWeight: 600, display: 'flex', alignItems: 'center', justifyContent: 'flex-end', gap: '4px', marginTop: '2px' }}>
            <span style={{ width: 6, height: 6, borderRadius: '50%', backgroundColor: 'var(--risk-low)' }}></span>
            <span>Sensor Ingestion Active &bull; BLR-001 Online</span>
          </div>
        </div>
      </div>

      {/* 2. Compact KPI Strip (Inline, Non-Floating Cards) */}
      <div className="kpi-strip">
        <div className="kpi-strip-item">
          <div className="kpi-strip-label">
            <Eye size={12} style={{ color: 'var(--accent-secondary)' }} />
            <span>Observations</span>
          </div>
          <div className="kpi-strip-val-group">
            <span className="kpi-strip-value">{kpis?.total_observations?.toLocaleString() || '---'}</span>
            <span className="kpi-strip-note">total logged</span>
          </div>
        </div>

        <div className="kpi-strip-item">
          <div className="kpi-strip-label">
            <AlertTriangle size={12} style={{ color: 'var(--risk-crit)' }} />
            <span>Early-Warning Signals</span>
          </div>
          <div className="kpi-strip-val-group">
            <span className="kpi-strip-value" style={{ color: kpis?.high_risk_alerts > 0 ? 'var(--risk-crit)' : 'var(--text-primary)' }}>
              {kpis?.high_risk_alerts || 0}
            </span>
            <span className="kpi-strip-note">active surges</span>
          </div>
        </div>

        <div className="kpi-strip-item">
          <div className="kpi-strip-label">
            <Flame size={12} style={{ color: 'var(--risk-high)' }} />
            <span>Risk Hotspots</span>
          </div>
          <div className="kpi-strip-val-group">
            <span className="kpi-strip-value">{kpis?.potential_hotspots || 0}</span>
            <span className="kpi-strip-note">DBSCAN clusters</span>
          </div>
        </div>

        <div className="kpi-strip-item">
          <div className="kpi-strip-label">
            <Cpu size={12} style={{ color: 'var(--accent-primary)' }} />
            <span>Active Stations</span>
          </div>
          <div className="kpi-strip-val-group">
            <span className="kpi-strip-value">1 / 5</span>
            <span className="kpi-strip-note">1 Real &bull; 5 Emulated</span>
          </div>
        </div>

        <div className="kpi-strip-item">
          <div className="kpi-strip-label">
            <ShieldCheck size={12} style={{ color: 'var(--risk-low)' }} />
            <span>Verified Rate</span>
          </div>
          <div className="kpi-strip-val-group">
            <span className="kpi-strip-value">{kpis?.verification_rate_pct || 0}%</span>
            <span className="kpi-strip-note">{kpis?.verified_detections || 0} verified</span>
          </div>
        </div>
      </div>

      {/* 3. Main Area: Dominant GIS Map (72%) + Active Signals (28%) */}
      <div style={{ display: 'grid', gridTemplateColumns: '72% 28%', gap: '16px', alignItems: 'stretch', marginBottom: '20px' }}>
        {/* Left/Center: Large Dominant India GIS Map */}
        <div className="panel" style={{ display: 'flex', flexDirection: 'column' }}>
          <div className="panel-header">
            <div>
              <div className="panel-title">
                <MapPin size={15} style={{ color: 'var(--accent-primary)' }} />
                <span>National Geospatial Radar</span>
              </div>
              <div className="panel-subtitle">
                Real-time satellite surveillance map &bull; Default Esri World Imagery &bull; GPS-derived coordinates
              </div>
            </div>
            <button 
              onClick={() => onNavigateTab('map')} 
              className="btn btn-secondary btn-sm"
              style={{ gap: '4px' }}
            >
              <span>Full GIS Radar</span>
              <ArrowRight size={13} />
            </button>
          </div>

          <div style={{ flex: 1, padding: '12px' }}>
            <IndiaMapView 
              stations={spatialData?.stations || stations} 
              observations={spatialData?.recent_observations || recentObservations}
              clusters={spatialData?.clusters || []}
              height={560}
              onSelectObservation={onSelectObservation}
              onSelectStation={() => onNavigateTab('stations')}
              defaultBasemap="satellite"
            />
          </div>
        </div>

        {/* Right: Active Signals Panel */}
        <div className="panel" style={{ display: 'flex', flexDirection: 'column' }}>
          <div className="panel-header">
            <div>
              <div className="panel-title">
                <AlertTriangle size={15} style={{ color: 'var(--risk-high)' }} />
                <span>Active Signals ({alerts.length})</span>
              </div>
              <div className="panel-subtitle">
                Potential early-warning alerts requiring field scouting
              </div>
            </div>
            <button 
              onClick={() => onNavigateTab('alerts')} 
              className="btn btn-ghost btn-sm"
            >
              All Alerts
            </button>
          </div>

          <div style={{ flex: 1, padding: '12px', overflowY: 'auto', display: 'flex', flexDirection: 'column', gap: '8px', maxHeight: '600px' }}>
            {alerts.length === 0 ? (
              <div style={{ color: 'var(--text-muted)', fontSize: '12px', textAlign: 'center', padding: '32px 16px' }}>
                No active potential early-warning signals. Activity within baseline thresholds.
              </div>
            ) : (
              alerts.map((alt) => {
                const isCrit = alt.risk_level === 'CRITICAL';
                const isHigh = alt.risk_level === 'HIGH';
                return (
                  <div
                    key={alt.id}
                    onClick={() => onNavigateTab('alerts')}
                    style={{
                      padding: '10px 12px',
                      backgroundColor: 'var(--bg-app)',
                      border: '1px solid var(--border-color)',
                      borderRadius: 'var(--radius-sm)',
                      cursor: 'pointer',
                      transition: 'border-color 0.1s ease'
                    }}
                    onMouseEnter={(e) => e.currentTarget.style.borderColor = 'var(--text-muted)'}
                    onMouseLeave={(e) => e.currentTarget.style.borderColor = 'var(--border-color)'}
                  >
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '4px' }}>
                      <span className={`tag ${isCrit ? 'tag-crit' : (isHigh ? 'tag-high' : 'tag-mod')}`}>
                        {alt.risk_level}
                      </span>
                      <span style={{ fontSize: '11px', color: 'var(--text-muted)', fontFamily: 'var(--font-mono)' }}>
                        Score: {alt.risk_score}
                      </span>
                    </div>

                    <strong style={{ fontSize: '13px', color: 'var(--text-primary)', display: 'block' }}>
                      {alt.species}
                    </strong>

                    <div style={{ fontSize: '11px', color: 'var(--text-secondary)', marginTop: '2px' }}>
                      {alt.location_name} &bull; <span style={{ color: 'var(--risk-high)', fontWeight: 600 }}>{alt.trigger_reason?.split(';')[0] || '+38% surge'}</span>
                    </div>

                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: '10px', color: 'var(--text-muted)', marginTop: '6px', paddingTop: '4px', borderTop: '1px solid var(--border-subtle)' }}>
                      <span>Status: {alt.verification_status}</span>
                      <span>Review →</span>
                    </div>
                  </div>
                );
              })
            )}
          </div>
        </div>
      </div>

      {/* 4. Bottom Area: Secondary Operational Intelligence (Activity Trend & Recent Observations Table) */}
      <div style={{ display: 'grid', gridTemplateColumns: '40% 60%', gap: '16px', alignItems: 'start' }}>
        {/* Activity Trend (14-Day Baseline) */}
        <div className="panel">
          <div className="panel-header">
            <div>
              <div className="panel-title">
                <TrendingUp size={15} style={{ color: 'var(--accent-primary)' }} />
                <span>14-Day Activity Trend</span>
              </div>
              <div className="panel-subtitle">Sensor-aggregated daily insect detections</div>
            </div>
            <button onClick={() => onNavigateTab('analytics')} className="btn btn-ghost btn-sm">
              Analytics
            </button>
          </div>
          <div style={{ padding: '16px' }}>
            <TrendAreaChart data={recentTrends} />
          </div>
        </div>

        {/* Recent Observations Ledger Table */}
        <div className="panel">
          <div className="panel-header">
            <div>
              <div className="panel-title">
                <Activity size={15} style={{ color: 'var(--accent-secondary)' }} />
                <span>Recent Field Observations</span>
              </div>
              <div className="panel-subtitle">Latest sensor log records from optical traps</div>
            </div>
            <button onClick={() => onNavigateTab('observations')} className="btn btn-ghost btn-sm">
              View All
            </button>
          </div>

          <div className="data-table-container" style={{ border: 'none', borderRadius: 0 }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Timestamp</th>
                  <th>Species</th>
                  <th>Station</th>
                  <th>Confidence</th>
                  <th>Verification</th>
                </tr>
              </thead>
              <tbody>
                {recentObservations.slice(0, 6).map((obs) => (
                  <tr key={obs.id} onClick={() => onSelectObservation(obs)}>
                    <td style={{ fontFamily: 'var(--font-mono)', fontSize: '11px', color: 'var(--text-secondary)' }}>
                      {obs.timestamp ? obs.timestamp.split('T')[1]?.substring(0, 5) || '11:30' : '11:30'} IST
                    </td>
                    <td>
                      <strong style={{ color: 'var(--text-primary)' }}>{obs.species}</strong>
                      <div style={{ fontSize: '11px', color: 'var(--text-muted)' }}>{obs.category}</div>
                    </td>
                    <td style={{ fontSize: '12px', color: 'var(--text-secondary)' }}>
                      {obs.location_name?.split(' ')[0] || 'GKVK'}
                    </td>
                    <td style={{ fontFamily: 'var(--font-mono)', fontSize: '12px' }}>
                      {(obs.confidence * 100).toFixed(0)}%
                    </td>
                    <td>
                      <span className={`tag ${obs.verification_status === 'FIELD_VERIFIED' ? 'tag-low' : 'tag-neutral'}`}>
                        {obs.verification_status === 'FIELD_VERIFIED' ? 'VERIFIED' : 'AI ONLY'}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
