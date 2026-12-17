import React, { useState } from 'react';
import { 
  AlertTriangle, 
  ShieldCheck, 
  Filter, 
  X, 
  CheckCircle, 
  Clock, 
  MapPin, 
  ArrowUpRight,
  TrendingUp,
  Flame,
  Check
} from 'lucide-react';

export default function AlertCenterView({ alerts = [], onRefreshAlerts, onInspectAlert }) {
  const [filterPriority, setFilterPriority] = useState('ALL');
  const [filterStatus, setFilterStatus] = useState('ALL');
  const [selectedAlert, setSelectedAlert] = useState(null);
  const [actionLoading, setActionLoading] = useState(false);
  const [notesInput, setNotesInput] = useState('');

  const handleVerifyAlert = async (alertId, newStatus) => {
    setActionLoading(true);
    try {
      const res = await fetch(`/api/alerts/${alertId}/verify`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          verification_status: newStatus,
          decision_notes: notesInput || `Decision recorded as ${newStatus} via Alert Investigation Console`,
          verifier_name: 'Dr. Entomologist / KVK Squad'
        })
      });

      if (res.ok) {
        if (onRefreshAlerts) onRefreshAlerts();
        setSelectedAlert(null);
        setNotesInput('');
      }
    } catch (err) {
      console.error('Alert update error:', err);
    } finally {
      setActionLoading(false);
    }
  };

  const filteredAlerts = alerts.filter(alt => {
    if (filterPriority !== 'ALL' && alt.risk_level !== filterPriority) return false;
    if (filterStatus !== 'ALL') {
      if (filterStatus === 'PENDING' && !alt.verification_status.includes('PENDING')) return false;
      if (filterStatus === 'FIELD_VERIFIED' && alt.verification_status !== 'FIELD_VERIFIED') return false;
      if (filterStatus === 'FALSE_ALERT' && alt.verification_status !== 'FALSE_ALERT') return false;
    }
    return true;
  });

  return (
    <div>
      {/* 1. Header: Institutional Title & Active Counter */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-end', marginBottom: '14px' }}>
        <div>
          <h2 style={{ fontSize: '20px', fontWeight: 700, color: 'var(--text-primary)', display: 'flex', alignItems: 'center', gap: '8px' }}>
            <AlertTriangle size={20} style={{ color: 'var(--risk-high)' }} />
            <span>Potential Early-Warning Signals</span>
          </h2>
          <p style={{ fontSize: '12px', color: 'var(--text-secondary)', marginTop: '2px' }}>
            Statistical surge triggers &bull; Ground scouting verification workflow &bull; ISO 17025 entomological audit ledger
          </p>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
          <div style={{ backgroundColor: 'var(--bg-surface)', border: '1px solid var(--border-color)', padding: '5px 12px', borderRadius: 'var(--radius-sm)', fontSize: '12px' }}>
            <span style={{ color: 'var(--text-secondary)' }}>Active Signals:</span>{' '}
            <strong style={{ color: 'var(--risk-crit)', fontFamily: 'var(--font-mono)' }}>{alerts.length} active</strong>
          </div>
        </div>
      </div>

      {/* 2. Structured Filters Bar */}
      <div className="panel" style={{ marginBottom: '16px', padding: '10px 16px' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '16px', flexWrap: 'wrap', fontSize: '12px' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '6px', fontWeight: 600, color: 'var(--text-secondary)' }}>
            <Filter size={14} style={{ color: 'var(--accent-primary)' }} />
            <span>Filter Signals:</span>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
            <label style={{ color: 'var(--text-secondary)' }}>Priority:</label>
            <select 
              value={filterPriority} 
              onChange={(e) => setFilterPriority(e.target.value)}
              className="control-select"
            >
              <option value="ALL">All Priorities</option>
              <option value="CRITICAL">Critical Priority</option>
              <option value="HIGH">High Priority</option>
              <option value="MODERATE">Moderate Priority</option>
            </select>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
            <label style={{ color: 'var(--text-secondary)' }}>Verification Status:</label>
            <select 
              value={filterStatus} 
              onChange={(e) => setFilterStatus(e.target.value)}
              className="control-select"
            >
              <option value="ALL">All Statuses</option>
              <option value="PENDING">Pending Review</option>
              <option value="FIELD_VERIFIED">Field Verified</option>
              <option value="FALSE_ALERT">False Alert</option>
            </select>
          </div>
        </div>
      </div>

      {/* 3. Professional Investigation Table */}
      <div className="data-table-container">
        <table className="data-table">
          <thead>
            <tr>
              <th style={{ width: '90px' }}>Priority</th>
              <th>Species</th>
              <th>Surveillance Location</th>
              <th>Activity Surge</th>
              <th>Detected At</th>
              <th>Verification</th>
              <th style={{ textAlign: 'right' }}>Action</th>
            </tr>
          </thead>
          <tbody>
            {filteredAlerts.length === 0 ? (
              <tr>
                <td colSpan="7" style={{ textAlign: 'center', padding: '32px', color: 'var(--text-muted)' }}>
                  No potential early-warning signals match current filter criteria.
                </td>
              </tr>
            ) : (
              filteredAlerts.map((alt) => {
                const isCrit = alt.risk_level === 'CRITICAL';
                const isHigh = alt.risk_level === 'HIGH';
                const isPending = alt.verification_status.includes('PENDING');
                const isVerified = alt.verification_status === 'FIELD_VERIFIED';

                return (
                  <tr key={alt.id} onClick={() => setSelectedAlert(alt)}>
                    <td>
                      <span className={`tag ${isCrit ? 'tag-crit' : (isHigh ? 'tag-high' : 'tag-mod')}`}>
                        {alt.risk_level}
                      </span>
                    </td>
                    <td>
                      <strong style={{ color: 'var(--text-primary)' }}>{alt.species}</strong>
                      <div style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                        Score: {alt.risk_score} / 100
                      </div>
                    </td>
                    <td>
                      <div style={{ color: 'var(--text-primary)' }}>{alt.location_name}</div>
                      <div style={{ fontSize: '11px', color: 'var(--text-muted)' }}>{alt.state || 'Karnataka'}</div>
                    </td>
                    <td>
                      <strong style={{ color: isCrit || isHigh ? 'var(--risk-high)' : 'var(--text-primary)', fontFamily: 'var(--font-mono)' }}>
                        {alt.trigger_reason?.split(';')[0] || '+42% vs baseline'}
                      </strong>
                    </td>
                    <td style={{ fontFamily: 'var(--font-mono)', fontSize: '12px', color: 'var(--text-secondary)' }}>
                      {alt.created_at ? new Date(alt.created_at).toLocaleTimeString('en-IN', { hour: '2-digit', minute: '2-digit' }) : '10:42'} IST
                    </td>
                    <td>
                      <span className={`tag ${isVerified ? 'tag-low' : (isPending ? 'tag-mod' : 'tag-neutral')}`}>
                        {isVerified ? 'FIELD VERIFIED' : (isPending ? 'PENDING' : 'FALSE ALERT')}
                      </span>
                    </td>
                    <td style={{ textAlign: 'right' }}>
                      <button 
                        onClick={(e) => {
                          e.stopPropagation();
                          setSelectedAlert(alt);
                        }}
                        className="btn btn-secondary btn-sm"
                      >
                        Review
                      </button>
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>

      {/* 4. Slide-Out Alert Investigation Drawer */}
      {selectedAlert && (
        <div className="drawer-backdrop" onClick={() => setSelectedAlert(null)}>
          <div className="drawer-panel" onClick={(e) => e.stopPropagation()}>
            <div className="drawer-header">
              <div>
                <div style={{ fontSize: '11px', color: 'var(--text-secondary)', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
                  Signal Investigation #{selectedAlert.id}
                </div>
                <strong style={{ fontSize: '15px', color: 'var(--text-primary)' }}>
                  {selectedAlert.species}
                </strong>
              </div>
              <button onClick={() => setSelectedAlert(null)} className="btn btn-ghost btn-sm">✕</button>
            </div>

            <div className="drawer-body" style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '10px' }}>
                <div style={{ background: 'var(--bg-app)', padding: '10px', borderRadius: 'var(--radius-sm)' }}>
                  <div style={{ fontSize: '11px', color: 'var(--text-secondary)' }}>Priority Tier</div>
                  <span className={`tag ${selectedAlert.risk_level === 'CRITICAL' ? 'tag-crit' : 'tag-high'}`} style={{ marginTop: '4px' }}>
                    {selectedAlert.risk_level} ({selectedAlert.risk_score}/100)
                  </span>
                </div>
                <div style={{ background: 'var(--bg-app)', padding: '10px', borderRadius: 'var(--radius-sm)' }}>
                  <div style={{ fontSize: '11px', color: 'var(--text-secondary)' }}>Current Status</div>
                  <div style={{ fontSize: '13px', fontWeight: 600, color: 'var(--text-primary)', marginTop: '4px' }}>
                    {selectedAlert.verification_status}
                  </div>
                </div>
              </div>

              <div style={{ background: 'var(--bg-app)', padding: '12px', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-color)' }}>
                <div style={{ fontSize: '11px', color: 'var(--text-secondary)', fontWeight: 600 }}>TRIGGER EXPLANATION</div>
                <p style={{ fontSize: '13px', color: 'var(--text-primary)', marginTop: '4px' }}>
                  {selectedAlert.trigger_reason}
                </p>
              </div>

              <div style={{ display: 'flex', justifyContent: 'space-between', padding: '8px 0', borderBottom: '1px solid var(--border-subtle)' }}>
                <span style={{ color: 'var(--text-secondary)' }}>Surveillance Location:</span>
                <strong>{selectedAlert.location_name}</strong>
              </div>

              <div style={{ display: 'flex', justifyContent: 'space-between', padding: '8px 0', borderBottom: '1px solid var(--border-subtle)' }}>
                <span style={{ color: 'var(--text-secondary)' }}>Coordinates:</span>
                <span style={{ fontFamily: 'var(--font-mono)' }}>{selectedAlert.latitude}° N, {selectedAlert.longitude}° E</span>
              </div>

              <div style={{ display: 'flex', justifyContent: 'space-between', padding: '8px 0', borderBottom: '1px solid var(--border-subtle)' }}>
                <span style={{ color: 'var(--text-secondary)' }}>Initial Detection:</span>
                <span>{selectedAlert.created_at ? new Date(selectedAlert.created_at).toLocaleString('en-IN') : 'N/A'}</span>
              </div>

              {/* Entomologist Decision Input */}
              <div style={{ marginTop: '8px' }}>
                <label style={{ fontSize: '12px', fontWeight: 600, color: 'var(--text-primary)', display: 'block', marginBottom: '6px' }}>
                  Field Verification Notes &amp; Action Plan:
                </label>
                <textarea
                  value={notesInput}
                  onChange={(e) => setNotesInput(e.target.value)}
                  placeholder="Record trap inspection findings, field confirmation, or false anomaly reasoning..."
                  style={{
                    width: '100%',
                    height: '80px',
                    padding: '8px',
                    fontSize: '12px',
                    fontFamily: 'inherit',
                    borderRadius: 'var(--radius-sm)',
                    border: '1px solid var(--border-color)',
                    backgroundColor: 'var(--bg-surface)'
                  }}
                />
              </div>
            </div>

            <div className="drawer-footer">
              <button 
                onClick={() => setSelectedAlert(null)} 
                className="btn btn-secondary btn-sm"
              >
                Cancel
              </button>
              <button
                disabled={actionLoading}
                onClick={() => handleVerifyAlert(selectedAlert.id, 'FALSE_ALERT')}
                className="btn btn-secondary btn-sm"
                style={{ color: 'var(--text-secondary)' }}
              >
                Mark False Alert
              </button>
              <button
                disabled={actionLoading}
                onClick={() => handleVerifyAlert(selectedAlert.id, 'FIELD_VERIFIED')}
                className="btn btn-primary btn-sm"
              >
                <Check size={13} />
                <span>Confirm Field Verified</span>
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
