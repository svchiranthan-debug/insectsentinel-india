import React, { useState, useEffect } from 'react';
import { 
  Cpu, 
  Wifi, 
  Clock, 
  CheckCircle, 
  AlertTriangle, 
  ArrowRight, 
  Database, 
  HardDrive, 
  RefreshCw,
  X,
  Server,
  Activity
} from 'lucide-react';
import IndiaMapView from '../components/IndiaMapView';

export default function StationsView({ stations = [], onSelectObservation }) {
  const [selectedStation, setSelectedStation] = useState(null);
  const [realHealth, setRealHealth] = useState(null);
  const [drawerStation, setDrawerStation] = useState(null);

  const fetchHealth = () => {
    fetch('/api/stations/BLR-001/health')
      .then(r => r.json())
      .then(d => setRealHealth(d))
      .catch(err => console.error("Telemetry fetch error:", err));
  };

  useEffect(() => {
    fetchHealth();
    const interval = setInterval(fetchHealth, 10000);
    return () => clearInterval(interval);
  }, []);

  return (
    <div>
      {/* 1. Header: Monitoring Network Overview */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-end', marginBottom: '14px' }}>
        <div>
          <h2 style={{ fontSize: '20px', fontWeight: 700, color: 'var(--text-primary)', display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Cpu size={20} style={{ color: 'var(--accent-primary)' }} />
            <span>Field Monitoring Stations &amp; Edge Hardware</span>
          </h2>
          <p style={{ fontSize: '12px', color: 'var(--text-secondary)', marginTop: '2px' }}>
            Distributed sensor nodes &bull; Real Raspberry Pi 5 / Hailo-8 telemetry daemon &bull; Emulated regional network
          </p>
        </div>

        <div style={{ display: 'flex', gap: '8px' }}>
          <div className="tag tag-real" style={{ padding: '4px 10px' }}>
            1 PHYSICAL DEVELOPMENT PROXY (BLR-001)
          </div>
          <div className="tag tag-sim" style={{ padding: '4px 10px' }}>
            5 FIELD-EMULATED STATIONS
          </div>
        </div>
      </div>

      {/* 2. Physical Development Proxy Live Telemetry Banner (BLR-001) */}
      {realHealth && (
        <div className="panel" style={{ marginBottom: '16px', borderLeft: '3px solid var(--accent-primary)', padding: '14px 18px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '10px', marginBottom: '10px' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              <span className="tag tag-real">
                LIVE HARDWARE PROXY: {realHealth.station_id}
              </span>
              <strong style={{ fontSize: '14px', color: 'var(--text-primary)' }}>{realHealth.station_name}</strong>
              <span style={{ fontSize: '11px', color: 'var(--text-secondary)' }}>
                ({realHealth.telemetry_source})
              </span>
            </div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '6px', fontSize: '11px', color: 'var(--risk-low)', fontWeight: 600 }}>
              <span style={{ width: 6, height: 6, borderRadius: '50%', backgroundColor: 'var(--risk-low)' }}></span>
              <span>Heartbeat Active &bull; Uptime: {realHealth.uptime_human}</span>
            </div>
          </div>

          {/* Key Hardware Metrics */}
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: '10px' }}>
            <div style={{ background: 'var(--bg-app)', padding: '8px 12px', borderRadius: 'var(--radius-sm)' }}>
              <div style={{ fontSize: '11px', color: 'var(--text-secondary)' }}>CPU Load &bull; Temp</div>
              <div style={{ fontSize: '14px', fontWeight: 700, fontFamily: 'var(--font-mono)' }}>
                {realHealth.cpu_usage_pct}% &bull; {realHealth.cpu_temperature_c}
              </div>
            </div>

            <div style={{ background: 'var(--bg-app)', padding: '8px 12px', borderRadius: 'var(--radius-sm)' }}>
              <div style={{ fontSize: '11px', color: 'var(--text-secondary)' }}>RAM Footprint</div>
              <div style={{ fontSize: '14px', fontWeight: 700, fontFamily: 'var(--font-mono)' }}>
                {realHealth.ram_used_mb} MB ({realHealth.ram_usage_pct}%)
              </div>
            </div>

            <div style={{ background: 'var(--bg-app)', padding: '8px 12px', borderRadius: 'var(--radius-sm)' }}>
              <div style={{ fontSize: '11px', color: 'var(--text-secondary)' }}>Local NVMe Buffer</div>
              <div style={{ fontSize: '14px', fontWeight: 700, fontFamily: 'var(--font-mono)' }}>
                {realHealth.buffered_observations_count} queued events
              </div>
            </div>

            <div style={{ background: 'var(--bg-app)', padding: '8px 12px', borderRadius: 'var(--radius-sm)' }}>
              <div style={{ fontSize: '11px', color: 'var(--text-secondary)' }}>Inference Hardware</div>
              <div style={{ fontSize: '13px', fontWeight: 600, color: 'var(--accent-primary)' }}>
                {realHealth.hardware_model || 'Raspberry Pi 5 + Hailo-8'}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* 3. Main Split: Stations Table (60%) + Network Map (40%) */}
      <div style={{ display: 'grid', gridTemplateColumns: '58% 42%', gap: '16px', alignItems: 'start' }}>
        {/* Stations Table */}
        <div className="panel">
          <div className="panel-header">
            <div className="panel-title">
              <span>National Surveillance Nodes</span>
            </div>
            <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
              {stations.length} Registered Sensor Sites
            </span>
          </div>

          <div className="data-table-container" style={{ border: 'none', borderRadius: 0 }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Station ID</th>
                  <th>Location</th>
                  <th>Type</th>
                  <th>Status</th>
                  <th>Camera / Optic</th>
                  <th>Inference</th>
                  <th>Buffer</th>
                </tr>
              </thead>
              <tbody>
                {stations.map((st) => {
                  const isReal = st.id === 'BLR-001';
                  return (
                    <tr key={st.id} onClick={() => setDrawerStation(st)}>
                      <td style={{ fontFamily: 'var(--font-mono)', fontWeight: 600 }}>
                        {st.id}
                      </td>
                      <td>
                        <strong style={{ color: 'var(--text-primary)' }}>{st.location_name}</strong>
                        <div style={{ fontSize: '11px', color: 'var(--text-muted)' }}>{st.state}</div>
                      </td>
                      <td>
                        <span className={`tag ${isReal ? 'tag-real' : 'tag-sim'}`}>
                          {isReal ? 'PHYSICAL PROXY' : 'EMULATED'}
                        </span>
                      </td>
                      <td>
                        <span style={{ fontSize: '11px', color: 'var(--risk-low)', fontWeight: 600, display: 'flex', alignItems: 'center', gap: '4px' }}>
                          <span style={{ width: 5, height: 5, borderRadius: '50%', backgroundColor: 'var(--risk-low)' }}></span>
                          ONLINE
                        </span>
                      </td>
                      <td style={{ fontSize: '11px', color: 'var(--text-secondary)' }}>
                        {isReal ? 'Sony IMX477' : 'CMOS Trap'}
                      </td>
                      <td style={{ fontSize: '11px', color: 'var(--text-secondary)' }}>
                        {isReal ? 'Hailo-8 (26 TOPS)' : 'Simulated'}
                      </td>
                      <td style={{ fontFamily: 'var(--font-mono)', fontSize: '11px' }}>
                        {isReal && realHealth ? realHealth.buffered_observations_count : 0}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>

        {/* Network Mini-Map */}
        <div className="panel">
          <div className="panel-header">
            <div className="panel-title">
              <span>Geographic Distribution</span>
            </div>
            <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
              Agro-Climatic Zones
            </span>
          </div>
          <div style={{ padding: '8px' }}>
            <IndiaMapView 
              stations={stations}
              observations={[]}
              clusters={[]}
              height={460}
              showControls={false}
              defaultBasemap="street"
            />
          </div>
        </div>
      </div>

      {/* 4. Slide-Out Station Detail Drawer */}
      {drawerStation && (
        <div className="drawer-backdrop" onClick={() => setDrawerStation(null)}>
          <div className="drawer-panel" onClick={(e) => e.stopPropagation()}>
            <div className="drawer-header">
              <div>
                <div style={{ fontSize: '11px', color: 'var(--text-secondary)', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
                  Station Specification
                </div>
                <strong style={{ fontSize: '15px', color: 'var(--text-primary)' }}>
                  {drawerStation.name} ({drawerStation.id})
                </strong>
              </div>
              <button onClick={() => setDrawerStation(null)} className="btn btn-ghost btn-sm">✕</button>
            </div>

            <div className="drawer-body" style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
              <div>
                <span className={`tag ${drawerStation.id === 'BLR-001' ? 'tag-real' : 'tag-sim'}`}>
                  {drawerStation.id === 'BLR-001' ? 'PHYSICAL DEVELOPMENT PROXY' : 'FIELD-EMULATED STATION'}
                </span>
              </div>

              <div style={{ display: 'flex', justifyContent: 'space-between', padding: '8px 0', borderBottom: '1px solid var(--border-subtle)' }}>
                <span style={{ color: 'var(--text-secondary)' }}>Region &amp; Corridor:</span>
                <strong>{drawerStation.location_name}, {drawerStation.state}</strong>
              </div>

              <div style={{ display: 'flex', justifyContent: 'space-between', padding: '8px 0', borderBottom: '1px solid var(--border-subtle)' }}>
                <span style={{ color: 'var(--text-secondary)' }}>Coordinates:</span>
                <span style={{ fontFamily: 'var(--font-mono)' }}>{drawerStation.latitude}° N, {drawerStation.longitude}° E</span>
              </div>

              <div style={{ display: 'flex', justifyContent: 'space-between', padding: '8px 0', borderBottom: '1px solid var(--border-subtle)' }}>
                <span style={{ color: 'var(--text-secondary)' }}>Today's Observations:</span>
                <strong style={{ fontFamily: 'var(--font-mono)' }}>{drawerStation.today_detections || 0}</strong>
              </div>

              <div style={{ display: 'flex', justifyContent: 'space-between', padding: '8px 0', borderBottom: '1px solid var(--border-subtle)' }}>
                <span style={{ color: 'var(--text-secondary)' }}>Camera Optics:</span>
                <span>Sony IMX477 12.3MP HQ Camera</span>
              </div>

              <div style={{ display: 'flex', justifyContent: 'space-between', padding: '8px 0', borderBottom: '1px solid var(--border-subtle)' }}>
                <span style={{ color: 'var(--text-secondary)' }}>Edge Accelerator:</span>
                <span>{drawerStation.id === 'BLR-001' ? 'Hailo-8 M.2 (26 TOPS)' : 'Simulated Inference'}</span>
              </div>

              <div style={{ display: 'flex', justifyContent: 'space-between', padding: '8px 0' }}>
                <span style={{ color: 'var(--text-secondary)' }}>Protocol:</span>
                <span>Low-Bandwidth HTTP Event Ingest</span>
              </div>
            </div>

            <div className="drawer-footer">
              <button onClick={() => setDrawerStation(null)} className="btn btn-secondary btn-sm">
                Close
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
