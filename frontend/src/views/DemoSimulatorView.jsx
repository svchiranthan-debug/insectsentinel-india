import React, { useState } from 'react';
import { PlayCircle, Zap, RotateCcw, CheckCircle2, AlertTriangle, ArrowRight, ShieldCheck, Cpu } from 'lucide-react';

export default function DemoSimulatorView({ onDetectionSimulated, onSpikeSimulated, onDatabaseReset }) {
  const [selectedSpecies, setSelectedSpecies] = useState('Tuta absoluta');
  const [selectedStation, setSelectedStation] = useState('BLR-001');
  const [selectedViewpoint, setSelectedViewpoint] = useState('Top');
  const [spikeSpecies, setSpikeSpecies] = useState('Tuta absoluta');
  
  const [simLog, setSimLog] = useState([]);
  const [loadingDetection, setLoadingDetection] = useState(false);
  const [loadingSpike, setLoadingSpike] = useState(false);
  const [loadingReset, setLoadingReset] = useState(false);

  const appendLog = (action, details, type = 'info') => {
    const timestamp = new Date().toLocaleTimeString();
    setSimLog(prev => [{ timestamp, action, details, type }, ...prev]);
  };

  const handleSimulateSingle = async () => {
    setLoadingDetection(true);
    appendLog('Pipeline Triggered', `Initiating edge optical detection at ${selectedStation}...`, 'info');
    try {
      const res = await fetch('/api/demo/simulate-detection', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          species: selectedSpecies,
          station_id: selectedStation,
          viewpoint: selectedViewpoint
        })
      });
      const data = await res.json();
      
      appendLog(
        'Detection Complete', 
        `Classified ${data.observation.species} (${data.observation.viewpoint} view, ${(data.observation.confidence*100).toFixed(1)}% conf). Risk Score: ${data.risk_breakdown.score} (${data.risk_breakdown.level}).`, 
        data.risk_breakdown.level === 'CRITICAL' || data.risk_breakdown.level === 'HIGH' ? 'danger' : 'success'
      );

      if (data.early_warning_alert_triggered) {
        appendLog(
          'Early Warning Triggered!', 
          `Automated Early Warning Alert [${data.early_warning_alert_triggered.alert_id}] dispatched. Recommended Action: ${data.early_warning_alert_triggered.recommended_action}`, 
          'warning'
        );
      }

      if (onDetectionSimulated) onDetectionSimulated(data);
    } catch (err) {
      appendLog('Pipeline Error', err.message, 'danger');
    } finally {
      setLoadingDetection(false);
    }
  };

  const handleSimulateSpike = async () => {
    setLoadingSpike(true);
    appendLog('Spike Ingestion', `Injecting 5-day escalating activity surge for ${spikeSpecies}...`, 'warning');
    try {
      const res = await fetch('/api/demo/simulate-spike', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          species: spikeSpecies,
          station_id: selectedStation
        })
      });
      const data = await res.json();
      
      appendLog(
        'Spike Anomaly Created', 
        `Injected ${data.new_observations_created} observations across 5 days. Moving average spiked by ${data.alert_triggered.seven_day_change_pct}!`, 
        'danger'
      );
      appendLog(
        'Early Warning Alert Created', 
        `Alert [${data.alert_triggered.id}] status: CRITICAL (${data.alert_triggered.risk_score} pts). Ready for entomologist ground review.`, 
        'warning'
      );

      if (onSpikeSimulated) onSpikeSimulated(data);
    } catch (err) {
      appendLog('Spike Error', err.message, 'danger');
    } finally {
      setLoadingSpike(false);
    }
  };

  const handleReset = async () => {
    if (!window.confirm('Reset database to clean seed state?')) return;
    setLoadingReset(true);
    try {
      const res = await fetch('/api/demo/reset', { method: 'POST' });
      const data = await res.json();
      appendLog('Database Reset', data.message, 'success');
      if (onDatabaseReset) onDatabaseReset();
    } catch (err) {
      appendLog('Reset Error', err.message, 'danger');
    } finally {
      setLoadingReset(false);
    }
  };

  return (
    <div>
      {/* Title Panel */}
      <div className="panel" style={{ marginBottom: '20px', padding: '16px 20px' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '12px' }}>
          <div>
            <h2 style={{ fontSize: '16px', fontWeight: 700, display: 'flex', alignItems: 'center', gap: '8px' }}>
              <PlayCircle size={18} style={{ color: 'var(--brand-primary)' }} />
              <span>Viva Demonstration & Scenario Simulation Cockpit</span>
            </h2>
            <p style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
              Inject single insect camera observations or multi-day pest population spikes to validate the surveillance pipeline in real-time
            </p>
          </div>
          <button 
            onClick={handleReset} 
            disabled={loadingReset}
            className="btn btn-secondary btn-sm"
            style={{ color: '#dc2626' }}
          >
            <RotateCcw size={13} />
            <span>{loadingReset ? 'Resetting...' : 'Reset to Clean Seed'}</span>
          </button>
        </div>
      </div>

      {/* Control Grids */}
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '20px', marginBottom: '24px' }}>
        {/* Scenario 1: Single Camera Capture */}
        <div className="panel" style={{ margin: 0 }}>
          <div className="panel-header">
            <div>
              <div className="panel-title">
                <PlayCircle size={16} style={{ color: 'var(--brand-primary)' }} />
                <span>Scenario 1: Simulate Live Edge Detection</span>
              </div>
              <div className="panel-subtitle">
                Captures frame, runs mock YOLO + Classifier + Tracker, evaluates risk, logs event
              </div>
            </div>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '12px', marginBottom: '16px' }}>
            <div>
              <label style={{ display: 'block', fontSize: '11px', fontWeight: 600, color: 'var(--text-secondary)', marginBottom: '4px' }}>
                Insect Specimen:
              </label>
              <select 
                value={selectedSpecies} 
                onChange={(e) => setSelectedSpecies(e.target.value)}
                className="role-select"
                style={{ width: '100%' }}
              >
                <option value="Tuta absoluta">Tuta absoluta (Invasive Tomato Leafminer)</option>
                <option value="Spodoptera frugiperda">Spodoptera frugiperda (Fall Armyworm)</option>
                <option value="Schistocerca gregaria">Schistocerca gregaria (Desert Locust)</option>
                <option value="Vespa velutina">Vespa velutina (Asian Hornet - Bee Predator)</option>
                <option value="Apis cerana">Apis cerana (Indian Honey Bee - Beneficial)</option>
                <option value="Tetragonula spp.">Tetragonula spp. (Stingless Bee - Beneficial)</option>
                <option value="Unknown / Other Insect">Unknown / Non-Target Insect (OOD Rejection)</option>
              </select>
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '10px' }}>
              <div>
                <label style={{ display: 'block', fontSize: '11px', fontWeight: 600, color: 'var(--text-secondary)', marginBottom: '4px' }}>
                  Field Station:
                </label>
                <select 
                  value={selectedStation} 
                  onChange={(e) => setSelectedStation(e.target.value)}
                  className="role-select"
                  style={{ width: '100%' }}
                >
                  <option value="BLR-001">BLR-001 Bengaluru</option>
                  <option value="KOL-002">KOL-002 Kolar Farm</option>
                  <option value="MYS-003">MYS-003 Mysuru Apiary</option>
                  <option value="PNA-004">PNA-004 Pune Corn Belt</option>
                  <option value="HYD-005">HYD-005 Hyderabad</option>
                  <option value="COI-006">COI-006 Coimbatore</option>
                </select>
              </div>

              <div>
                <label style={{ display: 'block', fontSize: '11px', fontWeight: 600, color: 'var(--text-secondary)', marginBottom: '4px' }}>
                  Camera Presentation Aspect:
                </label>
                <select 
                  value={selectedViewpoint} 
                  onChange={(e) => setSelectedViewpoint(e.target.value)}
                  className="role-select"
                  style={{ width: '100%' }}
                >
                  <option value="Top">Top (Dorsal - Highest Conf)</option>
                  <option value="Diagonal">Diagonal (45° Angle)</option>
                  <option value="Left">Left Lateral</option>
                  <option value="Right">Right Lateral</option>
                  <option value="Front">Front (Cephalic)</option>
                  <option value="Rear">Rear (Caudal)</option>
                  <option value="Bottom">Bottom (Ventral - Shadows)</option>
                </select>
              </div>
            </div>
          </div>

          <button 
            onClick={handleSimulateSingle}
            disabled={loadingDetection}
            className="btn btn-primary"
            style={{ width: '100%' }}
          >
            <PlayCircle size={15} />
            <span>{loadingDetection ? 'Processing ML Pipeline...' : 'Simulate Single Camera Detection'}</span>
          </button>
        </div>

        {/* Scenario 2: Multi-Day Activity Spike */}
        <div className="panel" style={{ margin: 0 }}>
          <div className="panel-header">
            <div>
              <div className="panel-title">
                <Zap size={16} style={{ color: '#d97706' }} />
                <span>Scenario 2: Simulate Pest Activity Spike</span>
              </div>
              <div className="panel-subtitle">
                Injects 5-day exponential surge (+148%) to demonstrate automated Early-Warning creation
              </div>
            </div>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '12px', marginBottom: '16px' }}>
            <div>
              <label style={{ display: 'block', fontSize: '11px', fontWeight: 600, color: 'var(--text-secondary)', marginBottom: '4px' }}>
                Surge Target Species:
              </label>
              <select 
                value={spikeSpecies} 
                onChange={(e) => setSpikeSpecies(e.target.value)}
                className="role-select"
                style={{ width: '100%' }}
              >
                <option value="Tuta absoluta">Tuta absoluta (Tomato Leafminer - Invasive)</option>
                <option value="Spodoptera frugiperda">Spodoptera frugiperda (Fall Armyworm - Invasive)</option>
                <option value="Schistocerca gregaria">Schistocerca gregaria (Desert Locust - Migratory)</option>
              </select>
            </div>

            <div style={{ background: '#fffbeb', border: '1px solid #fde68a', padding: '10px', borderRadius: '6px', fontSize: '11px', color: '#92400e' }}>
              <strong>Demonstration Expected Result:</strong>
              <p style={{ marginTop: '4px' }}>
                Injects 68 cumulative detections over 5 days (4 → 7 → 12 → 19 → 28). The temporal analyzer detects <strong>+148% surge</strong> and <strong>+3.6σ baseline deviation</strong>, immediately creating a <strong>CRITICAL Early Warning Alert</strong> for KVK field scouting.
              </p>
            </div>
          </div>

          <button 
            onClick={handleSimulateSpike}
            disabled={loadingSpike}
            className="btn btn-danger"
            style={{ width: '100%', backgroundColor: '#dc2626' }}
          >
            <Zap size={15} />
            <span>{loadingSpike ? 'Simulating 5-Day Spike...' : 'Simulate 5-Day Pest Spike (Trigger Warning)'}</span>
          </button>
        </div>
      </div>

      {/* Live Simulation Audit Log */}
      <div className="panel">
        <div className="panel-header">
          <div>
            <div className="panel-title">
              <Cpu size={16} style={{ color: 'var(--brand-primary)' }} />
              <span>Real-Time Pipeline Execution Log</span>
            </div>
            <div className="panel-subtitle">Step-by-step tracing of event generation, risk scoring, and alert triggers</div>
          </div>
          <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
            {simLog.length} events logged
          </span>
        </div>

        <div style={{ maxHeight: '240px', overflowY: 'auto', display: 'flex', flexDirection: 'column', gap: '8px' }}>
          {simLog.length === 0 ? (
            <div style={{ color: 'var(--text-muted)', fontSize: '12px', fontStyle: 'italic', padding: '20px', textAlign: 'center' }}>
              Click either simulation button above to observe pipeline event logs in real-time.
            </div>
          ) : (
            simLog.map((log, i) => {
              let tagBg = '#eff6ff';
              let tagColor = '#1d4ed8';
              if (log.type === 'danger') { tagBg = '#fef2f2'; tagColor = '#dc2626'; }
              if (log.type === 'warning') { tagBg = '#fffbeb'; tagColor = '#d97706'; }
              if (log.type === 'success') { tagBg = '#f0fdf4'; tagColor = '#16a34a'; }

              return (
                <div 
                  key={i} 
                  style={{ 
                    padding: '8px 12px', 
                    borderRadius: '4px', 
                    backgroundColor: tagBg, 
                    border: '1px solid #e2e8f0', 
                    fontSize: '12px',
                    display: 'flex',
                    gap: '12px'
                  }}
                >
                  <span style={{ fontFamily: 'monospace', color: '#64748b', fontSize: '11px', whiteSpace: 'nowrap' }}>
                    [{log.timestamp}]
                  </span>
                  <div>
                    <strong style={{ color: tagColor, marginRight: '8px' }}>{log.action}:</strong>
                    <span style={{ color: '#334155' }}>{log.details}</span>
                  </div>
                </div>
              );
            })
          )}
        </div>
      </div>
    </div>
  );
}
