import React from 'react';

export function TrendAreaChart({ data = [], height = 180, title = '14-Day Activity Trend' }) {
  if (!data || data.length === 0) {
    return (
      <div style={{ height, display: 'flex', alignItems: 'center', justifyContent: 'center', color: 'var(--text-muted)', fontSize: '12px' }}>
        No activity trend data available
      </div>
    );
  }

  const paddingX = 40;
  const paddingY = 25;
  const svgWidth = 600;
  const svgHeight = height;

  const maxVal = Math.max(...data.map(d => d.total || (d.Beneficial + d.Pest + d.Predatory + d.Migratory + d.Unknown) || 1), 10);
  const chartWidth = svgWidth - paddingX * 2;
  const chartHeight = svgHeight - paddingY * 2;

  const points = data.map((d, idx) => {
    const x = paddingX + (idx / Math.max(1, data.length - 1)) * chartWidth;
    const val = d.total || (d.Beneficial + d.Pest + d.Predatory + d.Migratory + d.Unknown) || 0;
    const y = svgHeight - paddingY - (val / maxVal) * chartHeight;
    return { x, y, val, date: d.date };
  });

  const pathD = points.length > 0
    ? `M ${points[0].x} ${points[0].y} ` + points.slice(1).map(p => `L ${p.x} ${p.y}`).join(' ')
    : '';

  const areaD = points.length > 0
    ? `${pathD} L ${points[points.length - 1].x} ${svgHeight - paddingY} L ${points[0].x} ${svgHeight - paddingY} Z`
    : '';

  return (
    <div style={{ width: '100%', overflow: 'hidden' }}>
      <svg viewBox={`0 0 ${svgWidth} ${svgHeight}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
        <defs>
          <linearGradient id="instAreaGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#20402E" stopOpacity="0.18" />
            <stop offset="100%" stopColor="#20402E" stopOpacity="0.01" />
          </linearGradient>
        </defs>

        {/* Horizontal grid lines */}
        {[0, 0.25, 0.5, 0.75, 1].map((pct, i) => {
          const y = svgHeight - paddingY - pct * chartHeight;
          const label = Math.round(pct * maxVal);
          return (
            <g key={i}>
              <line x1={paddingX} y1={y} x2={svgWidth - paddingX} y2={y} stroke="#DDE2DC" strokeDasharray="3,3" strokeWidth="1" />
              <text x={paddingX - 8} y={y + 3} textAnchor="end" fontSize="10" fill="#66716A" fontFamily="var(--font-mono)">
                {label}
              </text>
            </g>
          );
        })}

        {/* Shaded Area & Line */}
        <path d={areaD} fill="url(#instAreaGrad)" />
        <path d={pathD} fill="none" stroke="#20402E" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />

        {/* Data points */}
        {points.map((p, i) => (
          <circle key={i} cx={p.x} cy={p.y} r={2.5} fill="#FFFFFF" stroke="#20402E" strokeWidth="1.5" />
        ))}

        {/* Date labels */}
        {points.filter((_, idx) => idx % 3 === 0 || idx === points.length - 1).map((p, i) => {
          const formatted = p.date ? p.date.substring(5) : '';
          return (
            <text key={i} x={p.x} y={svgHeight - 6} textAnchor="middle" fontSize="10" fill="#66716A" fontFamily="var(--font-mono)">
              {formatted}
            </text>
          );
        })}
      </svg>
    </div>
  );
}

export function HorizontalBarChart({ items = [], labelKey = 'category', valKey = 'count' }) {
  if (!items || items.length === 0) return null;
  const maxVal = Math.max(...items.map(it => it[valKey] || 1), 1);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
      {items.map((item, idx) => {
        const pct = Math.round(((item[valKey] || 0) / maxVal) * 100);
        const isPest = item[labelKey] && item[labelKey].includes('Pest');
        const isBeneficial = item[labelKey] && item[labelKey].includes('Beneficial');
        
        let barColor = '#2B3E4A';
        if (isBeneficial) barColor = '#3D7A53';
        if (isPest) barColor = '#A85517';

        return (
          <div key={idx} style={{ fontSize: '12px' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '3px' }}>
              <span style={{ fontWeight: 500, color: 'var(--text-primary)' }}>{item[labelKey]}</span>
              <span style={{ fontFamily: 'var(--font-mono)', color: 'var(--text-secondary)' }}>{item[valKey]}</span>
            </div>
            <div style={{ height: '6px', background: 'var(--bg-app)', borderRadius: '2px', overflow: 'hidden', border: '1px solid var(--border-subtle)' }}>
              <div 
                style={{ 
                  width: `${pct}%`, 
                  height: '100%', 
                  background: barColor, 
                  borderRadius: '2px',
                  transition: 'width 0.3s ease'
                }} 
              />
            </div>
          </div>
        );
      })}
    </div>
  );
}

export function SpeciesBarChart({ data = [], height = 300 }) {
  const items = Array.isArray(data) ? data : (data?.top_species || data?.by_category || []);
  if (!items || items.length === 0) {
    return <div style={{ height, display: 'flex', alignItems: 'center', justifyContent: 'center', color: 'var(--text-muted)' }}>No species distribution data</div>;
  }

  const maxVal = Math.max(...items.map(d => d.count || 1), 1);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
      {items.slice(0, 8).map((sp, idx) => {
        const pct = Math.round(((sp.count || 0) / maxVal) * 100);
        const isPest = sp.category && sp.category.includes('Pest');
        const isBeneficial = sp.category && sp.category.includes('Beneficial');
        const barColor = isPest ? '#A85517' : (isBeneficial ? '#3D7A53' : '#2B3E4A');

        return (
          <div key={idx}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: '12px', marginBottom: '3px' }}>
              <div>
                <strong style={{ color: 'var(--text-primary)' }}>{sp.species || sp.name}</strong>
                <span style={{ color: 'var(--text-muted)', marginLeft: '6px', fontSize: '11px' }}>({sp.category})</span>
              </div>
              <span style={{ fontFamily: 'var(--font-mono)', color: 'var(--text-secondary)' }}>
                {sp.count} observations ({pct}%)
              </span>
            </div>
            <div style={{ height: '7px', backgroundColor: 'var(--bg-app)', borderRadius: '2px', overflow: 'hidden', border: '1px solid var(--border-color)' }}>
              <div 
                style={{ 
                  width: `${pct}%`, 
                  height: '100%', 
                  backgroundColor: barColor,
                  borderRadius: '2px',
                  transition: 'width 0.3s ease'
                }} 
              />
            </div>
          </div>
        );
      })}
    </div>
  );
}
