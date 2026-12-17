import React, { useState, useEffect, useRef } from 'react';
import { 
  Activity, 
  MapPin, 
  AlertTriangle, 
  Cpu, 
  Database, 
  TrendingUp, 
  ChevronDown,
  Bug,
  FlaskConical,
  BarChart2,
  Layers,
  BookOpen,
  HardDrive,
  PlayCircle
} from 'lucide-react';

export default function Navbar({ 
  activeTab, 
  setActiveTab, 
  userRole, 
  setUserRole, 
  mlStatus 
}) {
  const [timeStr, setTimeStr] = useState('');
  const [isToolsOpen, setIsToolsOpen] = useState(false);
  const toolsMenuRef = useRef(null);

  useEffect(() => {
    const updateTime = () => {
      const now = new Date();
      setTimeStr(now.toLocaleTimeString('en-IN', { timeZone: 'Asia/Kolkata', hour12: false }) + ' IST');
    };
    updateTime();
    const interval = setInterval(updateTime, 1000);
    return () => clearInterval(interval);
  }, []);

  // Close dropdown on click outside
  useEffect(() => {
    const handleClickOutside = (event) => {
      if (toolsMenuRef.current && !toolsMenuRef.current.contains(event.target)) {
        setIsToolsOpen(false);
      }
    };
    document.addEventListener('mousedown', handleClickOutside);
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, []);

  // 1. Primary Operational Navigation Items (EXACTLY 6 items in exact order)
  const primaryNavItems = [
    { id: 'overview', label: 'Overview', icon: Activity },
    { id: 'map', label: 'Live Map', icon: MapPin },
    { id: 'observations', label: 'Observations', icon: Database },
    { id: 'alerts', label: 'Alerts', icon: AlertTriangle },
    { id: 'stations', label: 'Stations', icon: Cpu },
    { id: 'analytics', label: 'Analytics', icon: TrendingUp }
  ];

  // 2. Secondary Research & Tools (Strictly Non-Duplicate Research & System Items)
  const researchItems = [
    { id: 'species', label: 'Species Catalogue', icon: Bug },
    { id: 'lab', label: 'AI Inference Lab', icon: FlaskConical },
    { id: 'model-perf', label: 'Model Evaluation', icon: BarChart2 },
    { id: 'research', label: 'Multi-View Research', icon: Layers }
  ];

  const systemItems = [
    { id: 'architecture', label: 'System Architecture', icon: BookOpen },
    { id: 'edge-diag', label: 'Edge Diagnostics', icon: HardDrive },
    { id: 'demo', label: 'Demo Mode', icon: PlayCircle }
  ];

  const allSecondaryIds = [...researchItems, ...systemItems].map(i => i.id);
  const isSecondaryActive = allSecondaryIds.includes(activeTab);
  const isRealModel = mlStatus?.is_real_model;

  return (
    <header className="inst-navbar">
      {/* Institutional Branding (Left) */}
      <div className="nav-brand-group">
        <div className="nav-emblem" title="InsectSentinel National Surveillance">
          <Bug size={18} />
        </div>
        <div className="nav-titles">
          <h1>INSECTSENTINEL INDIA</h1>
          <p>National Insect Surveillance &amp; Early-Warning System</p>
        </div>
      </div>

      {/* Primary Navigation (Center) */}
      <nav className="nav-menu" aria-label="Primary Navigation">
        {primaryNavItems.map((item) => {
          const Icon = item.icon;
          const isActive = activeTab === item.id || (item.id === 'overview' && activeTab === 'dashboard') || (item.id === 'dashboard' && activeTab === 'overview');
          return (
            <button
              key={item.id}
              className={`nav-link-btn ${isActive ? 'active' : ''}`}
              onClick={() => {
                setActiveTab(item.id);
                setIsToolsOpen(false);
              }}
              id={`nav-btn-${item.id}`}
            >
              <Icon size={14} />
              <span>{item.label}</span>
            </button>
          );
        })}

        {/* Secondary Menu Dropdown (Compact, Grouped) */}
        <div ref={toolsMenuRef} style={{ position: 'relative' }}>
          <button
            className={`nav-link-btn ${isSecondaryActive ? 'active' : ''}`}
            onClick={() => setIsToolsOpen(!isToolsOpen)}
            id="nav-btn-secondary"
            style={{ display: 'flex', alignItems: 'center', gap: '4px' }}
          >
            <span>Research &amp; Tools</span>
            <ChevronDown size={12} style={{ transform: isToolsOpen ? 'rotate(180deg)' : 'none', transition: 'transform 0.15s' }} />
          </button>

          {isToolsOpen && (
            <div style={{
              position: 'absolute',
              top: 'calc(100% + 6px)',
              right: 0,
              width: '240px',
              backgroundColor: 'var(--bg-surface)',
              borderRadius: 'var(--radius-md)',
              boxShadow: '0 4px 16px rgba(23, 34, 28, 0.12)',
              border: '1px solid var(--border-color)',
              zIndex: 3000,
              padding: '6px'
            }}>
              {/* RESEARCH GROUP */}
              <div style={{ padding: '6px 10px 4px', fontSize: '10px', fontWeight: 700, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
                Research
              </div>
              {researchItems.map((item) => {
                const Icon = item.icon;
                const isItemActive = activeTab === item.id;
                return (
                  <button
                    key={item.id}
                    onClick={() => {
                      setActiveTab(item.id);
                      setIsToolsOpen(false);
                    }}
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      gap: '8px',
                      padding: '6px 10px',
                      borderRadius: 'var(--radius-sm)',
                      border: 'none',
                      backgroundColor: isItemActive ? 'var(--bg-subtle)' : 'transparent',
                      color: isItemActive ? 'var(--accent-primary)' : 'var(--text-primary)',
                      textAlign: 'left',
                      cursor: 'pointer',
                      width: '100%',
                      fontFamily: 'inherit',
                      fontSize: '12px',
                      fontWeight: isItemActive ? 600 : 400
                    }}
                    onMouseEnter={(e) => { if (!isItemActive) e.currentTarget.style.backgroundColor = 'var(--bg-hover)'; }}
                    onMouseLeave={(e) => { if (!isItemActive) e.currentTarget.style.backgroundColor = 'transparent'; }}
                  >
                    <Icon size={14} style={{ color: isItemActive ? 'var(--accent-primary)' : 'var(--text-secondary)' }} />
                    <span>{item.label}</span>
                  </button>
                );
              })}

              <div style={{ height: '1px', backgroundColor: 'var(--border-subtle)', margin: '4px 0' }} />

              {/* SYSTEM GROUP */}
              <div style={{ padding: '6px 10px 4px', fontSize: '10px', fontWeight: 700, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
                System
              </div>
              {systemItems.map((item) => {
                const Icon = item.icon;
                const isItemActive = activeTab === item.id;
                return (
                  <button
                    key={item.id}
                    onClick={() => {
                      setActiveTab(item.id);
                      setIsToolsOpen(false);
                    }}
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      gap: '8px',
                      padding: '6px 10px',
                      borderRadius: 'var(--radius-sm)',
                      border: 'none',
                      backgroundColor: isItemActive ? 'var(--bg-subtle)' : 'transparent',
                      color: isItemActive ? 'var(--accent-primary)' : 'var(--text-primary)',
                      textAlign: 'left',
                      cursor: 'pointer',
                      width: '100%',
                      fontFamily: 'inherit',
                      fontSize: '12px',
                      fontWeight: isItemActive ? 600 : 400
                    }}
                    onMouseEnter={(e) => { if (!isItemActive) e.currentTarget.style.backgroundColor = 'var(--bg-hover)'; }}
                    onMouseLeave={(e) => { if (!isItemActive) e.currentTarget.style.backgroundColor = 'transparent'; }}
                  >
                    <Icon size={14} style={{ color: isItemActive ? 'var(--accent-primary)' : 'var(--text-secondary)' }} />
                    <span>{item.label}</span>
                  </button>
                );
              })}
            </div>
          )}
        </div>
      </nav>

      {/* Right Telemetry Controls */}
      <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
        {/* Real Model Indicator */}
        <div 
          onClick={() => setActiveTab('lab')}
          className={`tag ${isRealModel ? 'tag-real' : 'tag-sim'}`}
          style={{ cursor: 'pointer', fontSize: '10px', padding: '3px 8px' }}
          title={isRealModel ? "Ultralytics YOLOv8n active" : "Demo simulation active"}
        >
          <span style={{ width: 5, height: 5, borderRadius: '50%', backgroundColor: isRealModel ? '#2E7D32' : '#8D6E63' }}></span>
          <span>{isRealModel ? 'YOLOv8n (REAL)' : 'DEMO MODE'}</span>
        </div>

        {/* Stakeholder Role Selector */}
        <div style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
          <label htmlFor="role-select" style={{ fontSize: '11px', color: 'var(--text-secondary)' }}>Role:</label>
          <select 
            id="role-select"
            value={userRole} 
            onChange={(e) => setUserRole(e.target.value)}
            className="control-select"
            style={{ padding: '3px 6px', fontSize: '11px' }}
          >
            <option value="researcher">Entomologist / KVK Officer</option>
            <option value="authority">Agricultural Authority</option>
            <option value="farmer">Progressive Farmer</option>
            <option value="engineer">ML &amp; Edge Engineer</option>
          </select>
        </div>

        {/* Live IST Clock */}
        <div style={{ fontSize: '11px', color: 'var(--text-secondary)', fontFamily: 'var(--font-mono)', paddingLeft: '8px', borderLeft: '1px solid var(--border-color)', display: 'flex', flexDirection: 'column', alignItems: 'flex-end' }}>
          <span>{timeStr}</span>
          <span style={{ fontSize: '9px', color: 'var(--risk-low)', fontWeight: 600, display: 'flex', alignItems: 'center', gap: '3px' }}>
            <span style={{ width: 4, height: 4, borderRadius: '50%', backgroundColor: 'var(--risk-low)' }}></span>
            OPERATIONAL
          </span>
        </div>
      </div>
    </header>
  );
}
