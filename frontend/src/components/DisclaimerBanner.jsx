import React from 'react';
import { ShieldCheck, Info } from 'lucide-react';

export default function DisclaimerBanner({ userRole }) {
  const roleGuidance = {
    farmer: "Farmer Mode: Displaying verified advisories, confirmed species records, and non-chemical IPM scouting guidelines.",
    researcher: "Researcher / KVK Mode: Displaying raw multi-view confidence metrics, taxonomic distributions, and entomological verification audit controls.",
    authority: "Authority Mode: Macro-level state surveillance, regional DBSCAN hotspot indices, and potential early-warning signal escalations.",
    engineer: "Engineer Mode: Edge camera pipeline telemetry, Hailo-8 NPU inference latency, and hardware buffer diagnostics."
  };

  return (
    <div style={{
      backgroundColor: 'var(--bg-surface)',
      borderBottom: '1px solid var(--border-color)',
      padding: '7px 28px',
      fontSize: '12px',
      color: 'var(--text-secondary)',
      display: 'flex',
      alignItems: 'center',
      justifyContent: 'space-between',
      flexWrap: 'wrap',
      gap: '12px'
    }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
        <ShieldCheck size={14} style={{ color: 'var(--accent-primary)' }} />
        <span>
          <strong style={{ color: 'var(--text-primary)' }}>Scientific Protocol:</strong> AI observations represent potential surveillance signals and baseline fluctuations. AI detection alone <em>does not prove</em> infestation or invasion without certified field verification.
        </span>
      </div>
      <div style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
        {roleGuidance[userRole] || roleGuidance.researcher}
      </div>
    </div>
  );
}
