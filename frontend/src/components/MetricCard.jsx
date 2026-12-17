import React from 'react';

export default function MetricCard({ title, value, subtitle, delta, deltaType = 'neutral', color = 'blue', icon: Icon }) {
  const getDeltaStyle = () => {
    if (deltaType === 'positive') return { color: '#059669' };
    if (deltaType === 'negative') return { color: '#dc2626' };
    if (deltaType === 'warning') return { color: '#d97706' };
    return { color: 'var(--text-muted)' };
  };

  return (
    <div className={`kpi-card ${color}`}>
      <div className="kpi-label">
        <span>{title}</span>
        {Icon && <Icon size={16} style={{ opacity: 0.7 }} />}
      </div>
      <div className="kpi-value">{value}</div>
      <div className="kpi-delta">
        {delta && <span style={{ fontWeight: 600, ...getDeltaStyle() }}>{delta}</span>}
        <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>{subtitle}</span>
      </div>
    </div>
  );
}
