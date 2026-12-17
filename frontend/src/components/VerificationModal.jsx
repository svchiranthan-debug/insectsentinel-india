import React, { useState } from 'react';
import { X, CheckCircle, AlertOctagon, HelpCircle, Eye, ShieldCheck, MapPin, Camera } from 'lucide-react';

export default function VerificationModal({ observation, onClose, onVerifySuccess }) {
  const [decision, setDecision] = useState('FIELD_VERIFIED');
  const [verifierName, setVerifierName] = useState('Dr. R. Sharma (Senior Entomologist, KVK)');
  const [verifierRole, setVerifierRole] = useState('Researcher / KVK Officer');
  const [notes, setNotes] = useState('');
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState('');

  if (!observation) return null;

  const handleSubmit = async (e) => {
    e.preventDefault();
    setIsSubmitting(true);
    setErrorMsg('');

    try {
      const res = await fetch('/api/verification', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          observation_id: observation.id,
          decision: decision,
          verifier_role: verifierRole,
          verifier_name: verifierName,
          notes: notes || `Verified via InsectSentinel inspection portal.`
        })
      });

      if (!res.ok) throw new Error('Verification submission failed');
      const data = await res.json();
      if (onVerifySuccess) onVerifySuccess(data);
      onClose();
    } catch (err) {
      setErrorMsg(err.message || 'Failed to submit verification');
    } finally {
      setIsSubmitting(false);
    }
  };

  const getStatusBadge = (status) => {
    if (status === 'FIELD_VERIFIED') return <span className="badge badge-normal"><CheckCircle size={12} /> FIELD VERIFIED</span>;
    if (status === 'FALSE_ALERT') return <span className="badge badge-danger"><AlertOctagon size={12} /> FALSE ALERT</span>;
    if (status === 'PENDING_REVIEW') return <span className="badge badge-warning"><HelpCircle size={12} /> PENDING REVIEW</span>;
    return <span className="badge badge-info"><Eye size={12} /> AI DETECTED</span>;
  };

  const evidenceUrl = `/api/demo/evidence-image?species=${encodeURIComponent(observation.species)}&vp=${encodeURIComponent(observation.viewpoint || 'Top')}`;

  return (
    <div className="modal-overlay" onClick={onClose}>
      <div className="modal-dialog" onClick={(e) => e.stopPropagation()} style={{ maxWidth: '840px' }}>
        <div className="modal-header">
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              <h2 style={{ fontSize: '16px', fontWeight: 700 }}>Human Taxonomic Verification Inspection</h2>
              {getStatusBadge(observation.verification_status)}
            </div>
            <p style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
              Observation Event #{observation.id} &bull; Station {observation.camera_id} &bull; Timestamp: {new Date(observation.timestamp).toLocaleString('en-IN')}
            </p>
          </div>
          <button onClick={onClose} className="btn btn-secondary btn-sm" style={{ padding: '4px 8px' }}>
            <X size={16} />
          </button>
        </div>

        <div className="modal-body" style={{ display: 'grid', gridTemplateColumns: '1.2fr 1fr', gap: '20px' }}>
          {/* Left Column: Evidence Image & Optical Overlay */}
          <div>
            <div style={{ 
              borderRadius: '8px', 
              overflow: 'hidden', 
              border: '1px solid var(--border-subtle)',
              backgroundColor: '#0f172a',
              position: 'relative'
            }}>
              <img 
                src={evidenceUrl} 
                alt="Optical Evidence" 
                style={{ width: '100%', height: 'auto', display: 'block' }} 
              />
            </div>
            <div style={{ marginTop: '10px', fontSize: '11px', color: 'var(--text-muted)', display: 'flex', justifyContent: 'space-between' }}>
              <span>Optical Crop: {observation.viewpoint} Viewpoint</span>
              <span>Lighting: {observation.lighting || 'Daylight'}</span>
            </div>
          </div>

          {/* Right Column: Taxonomic & Verification Details */}
          <div>
            <div style={{ background: 'var(--bg-surface)', padding: '14px', borderRadius: '8px', border: '1px solid var(--border-subtle)', marginBottom: '16px' }}>
              <h3 style={{ fontSize: '14px', fontWeight: 700, color: 'var(--brand-primary)', marginBottom: '4px' }}>
                {observation.species}
              </h3>
              <div style={{ fontSize: '12px', color: 'var(--text-secondary)', marginBottom: '8px' }}>
                <strong>Classification:</strong> {observation.genus} &bull; {observation.family} &bull; <em>{observation.category}</em>
              </div>

              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '8px', fontSize: '11px' }}>
                <div>
                  <span style={{ color: 'var(--text-muted)' }}>AI Confidence:</span><br />
                  <strong style={{ fontSize: '13px' }}>{(observation.confidence * 100).toFixed(1)}%</strong>
                </div>
                <div>
                  <span style={{ color: 'var(--text-muted)' }}>Viewpoint Aspect:</span><br />
                  <strong style={{ fontSize: '13px' }}>{observation.viewpoint}</strong>
                </div>
                <div>
                  <span style={{ color: 'var(--text-muted)' }}>Assigned Risk Tier:</span><br />
                  <strong style={{ color: observation.risk_level === 'CRITICAL' ? '#dc2626' : (observation.risk_level === 'HIGH' ? '#d97706' : '#059669') }}>
                    {observation.risk_level} ({observation.activity_score})
                  </strong>
                </div>
                <div>
                  <span style={{ color: 'var(--text-muted)' }}>Location:</span><br />
                  <span>{observation.state}</span>
                </div>
              </div>
            </div>

            {/* Verification Form */}
            <form onSubmit={handleSubmit}>
              <div style={{ marginBottom: '12px' }}>
                <label style={{ display: 'block', fontSize: '12px', fontWeight: 600, marginBottom: '6px' }}>
                  Verification Audit Action:
                </label>
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: '8px' }}>
                  <button
                    type="button"
                    onClick={() => setDecision('FIELD_VERIFIED')}
                    className={`btn btn-sm ${decision === 'FIELD_VERIFIED' ? 'btn-success' : 'btn-secondary'}`}
                    style={{ fontSize: '11px', padding: '6px' }}
                  >
                    <CheckCircle size={13} /> Confirm
                  </button>
                  <button
                    type="button"
                    onClick={() => setDecision('FALSE_ALERT')}
                    className={`btn btn-sm ${decision === 'FALSE_ALERT' ? 'btn-danger' : 'btn-secondary'}`}
                    style={{ fontSize: '11px', padding: '6px' }}
                  >
                    <AlertOctagon size={13} /> Reject
                  </button>
                  <button
                    type="button"
                    onClick={() => setDecision('PENDING_REVIEW')}
                    className={`btn btn-sm ${decision === 'PENDING_REVIEW' ? 'btn-primary' : 'btn-secondary'}`}
                    style={{ fontSize: '11px', padding: '6px' }}
                  >
                    <HelpCircle size={13} /> Uncertain
                  </button>
                </div>
              </div>

              <div style={{ marginBottom: '12px' }}>
                <label style={{ display: 'block', fontSize: '11px', fontWeight: 600, color: 'var(--text-secondary)', marginBottom: '4px' }}>
                  Verifier Name & Affiliation:
                </label>
                <input
                  type="text"
                  value={verifierName}
                  onChange={(e) => setVerifierName(e.target.value)}
                  style={{ width: '100%', padding: '6px 10px', fontSize: '12px', border: '1px solid var(--border-subtle)', borderRadius: '4px' }}
                  required
                />
              </div>

              <div style={{ marginBottom: '16px' }}>
                <label style={{ display: 'block', fontSize: '11px', fontWeight: 600, color: 'var(--text-secondary)', marginBottom: '4px' }}>
                  Field Notes & Diagnostic Morphological Keys:
                </label>
                <textarea
                  value={notes}
                  onChange={(e) => setNotes(e.target.value)}
                  placeholder="e.g., Physical sweep netting confirmed serpentine mines on tomato foliage."
                  rows={3}
                  style={{ width: '100%', padding: '8px 10px', fontSize: '12px', border: '1px solid var(--border-subtle)', borderRadius: '4px' }}
                />
              </div>

              {errorMsg && (
                <div style={{ color: '#dc2626', fontSize: '12px', marginBottom: '10px' }}>
                  {errorMsg}
                </div>
              )}

              <div style={{ display: 'flex', justifyContent: 'flex-end', gap: '8px' }}>
                <button type="button" onClick={onClose} className="btn btn-secondary btn-sm">
                  Cancel
                </button>
                <button type="submit" disabled={isSubmitting} className="btn btn-primary btn-sm">
                  <ShieldCheck size={14} />
                  <span>{isSubmitting ? 'Recording...' : 'Commit Verification'}</span>
                </button>
              </div>
            </form>
          </div>
        </div>

        <div className="modal-footer" style={{ fontSize: '11px', color: 'var(--text-muted)', justifyContent: 'space-between' }}>
          <span>Protocol: ISO 17025 Human-in-the-Loop Taxonomic Audit Standard</span>
          <span>Verified records feed back into OOD calibration threshold weights</span>
        </div>
      </div>
    </div>
  );
}
