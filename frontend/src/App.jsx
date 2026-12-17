import React, { useState, useEffect } from 'react';
import Navbar from './components/Navbar';
import DisclaimerBanner from './components/DisclaimerBanner';
import VerificationModal from './components/VerificationModal';

import DashboardView from './views/DashboardView';
import InferenceLabView from './views/InferenceLabView';
import SpatialMapView from './views/SpatialMapView';
import SpeciesDirectoryView from './views/SpeciesDirectoryView';
import AlertCenterView from './views/AlertCenterView';
import StationsView from './views/StationsView';
import ResearchAnalyticsView from './views/ResearchAnalyticsView';
import DataExplorerView from './views/DataExplorerView';
import DemoSimulatorView from './views/DemoSimulatorView';
import ArchitectureGuideView from './views/ArchitectureGuideView';
import EdgeDiagnosticsView from './views/EdgeDiagnosticsView';

export default function App() {
  const [activeTab, setActiveTab] = useState('overview');
  const [userRole, setUserRole] = useState('researcher');

  // Sync activeTab with URL hash for direct accessibility
  useEffect(() => {
    const handleHash = () => {
      const rawHash = window.location.hash.replace(/^#\/?/, '').replace(/\/$/, '').toLowerCase();
      if (!rawHash || ['overview', 'dashboard'].includes(rawHash)) {
        setActiveTab('overview');
      } else if (rawHash === 'map') {
        setActiveTab('map');
      } else if (['observations', 'explorer'].includes(rawHash)) {
        setActiveTab('observations');
      } else if (rawHash === 'alerts') {
        setActiveTab('alerts');
      } else if (rawHash === 'stations') {
        setActiveTab('stations');
      } else if (rawHash === 'analytics') {
        setActiveTab('analytics');
      } else if (['species', 'catalogue'].includes(rawHash)) {
        setActiveTab('species');
      } else if (['lab', 'inference'].includes(rawHash)) {
        setActiveTab('lab');
      } else if (rawHash === 'model-perf') {
        setActiveTab('model-perf');
      } else if (rawHash === 'research') {
        setActiveTab('research');
      } else if (['architecture', 'system'].includes(rawHash)) {
        setActiveTab('architecture');
      } else if (rawHash === 'edge-diag') {
        setActiveTab('edge-diag');
      } else if (['demo', 'simulator'].includes(rawHash)) {
        setActiveTab('demo');
      }
    };
    handleHash();
    window.addEventListener('hashchange', handleHash);
    return () => window.removeEventListener('hashchange', handleHash);
  }, []);

  const handleTabChange = (newTab) => {
    const canonicalTab = newTab === 'dashboard' ? 'overview' : newTab;
    setActiveTab(canonicalTab);
    window.location.hash = `#/${canonicalTab}`;
  };

  // Core Data States
  const [kpis, setKpis] = useState(null);
  const [speciesDist, setSpeciesDist] = useState(null);
  const [recentTrends, setRecentTrends] = useState([]);
  const [spatialData, setSpatialData] = useState(null);
  const [speciesList, setSpeciesList] = useState([]);
  const [stations, setStations] = useState([]);
  const [alerts, setAlerts] = useState([]);
  const [observations, setObservations] = useState([]);
  const [mlStatus, setMlStatus] = useState(null);
  
  // UI Interaction States
  const [inspectingObs, setInspectingObs] = useState(null);
  const [isSimulating, setIsSimulating] = useState(false);
  const [toastMessage, setToastMessage] = useState(null);

  const showToast = (msg, type = 'info') => {
    setToastMessage({ msg, type });
    setTimeout(() => setToastMessage(null), 4000);
  };

  // Master Data Refresh Function
  const fetchAllData = async () => {
    try {
      const [
        statsRes,
        distRes,
        trendRes,
        spatialRes,
        speciesRes,
        stationsRes,
        alertsRes,
        obsRes,
        statusRes
      ] = await Promise.all([
        fetch('/api/dashboard/stats').then(r => r.json()),
        fetch('/api/dashboard/species-distribution').then(r => r.json()),
        fetch('/api/dashboard/recent-trends').then(r => r.json()),
        fetch('/api/analytics/spatial').then(r => r.json()),
        fetch('/api/species').then(r => r.json()),
        fetch('/api/stations').then(r => r.json()),
        fetch('/api/alerts').then(r => r.json()),
        fetch('/api/observations?limit=500').then(r => r.json()),
        fetch('/api/ml/status').then(r => r.json())
      ]);

      setKpis(statsRes);
      setSpeciesDist(distRes);
      setRecentTrends(trendRes);
      setSpatialData(spatialRes);
      setSpeciesList(speciesRes);
      setStations(stationsRes);
      setAlerts(alertsRes);
      setObservations(obsRes);
      setMlStatus(statusRes);
    } catch (err) {
      console.error('Data fetch error:', err);
    }
  };

  useEffect(() => {
    fetchAllData();
  }, []);

  // Quick Simulation handler directly from Navbar
  const handleQuickSimulate = async () => {
    setIsSimulating(true);
    try {
      const res = await fetch('/api/demo/simulate-detection', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({})
      });
      const data = await res.json();
      await fetchAllData();
      showToast(`Detected ${data.observation.species} (${data.observation.viewpoint} view, ${(data.observation.confidence*100).toFixed(0)}% conf). Risk Score: ${data.observation.activity_score}`, 'success');
    } catch (err) {
      showToast('Simulation trigger failed: ' + err.message, 'danger');
    } finally {
      setIsSimulating(false);
    }
  };

  return (
    <div className="app-container">
      {/* Institutional Navigation Header */}
      <Navbar
        activeTab={activeTab}
        setActiveTab={handleTabChange}
        userRole={userRole}
        setUserRole={setUserRole}
        onQuickSimulate={handleQuickSimulate}
        isSimulating={isSimulating}
        mlStatus={mlStatus}
      />

      {/* Scientific Protocol Guidance Banner (Only shown on Research, Lab, and Analytics views) */}
      {['analytics', 'model-perf', 'research', 'lab'].includes(activeTab) && (
        <DisclaimerBanner userRole={userRole} />
      )}

      {/* Toast Notification Banner */}
      {toastMessage && (
        <div style={{
          backgroundColor: toastMessage.type === 'danger' ? '#fef2f2' : '#f0fdf4',
          color: toastMessage.type === 'danger' ? '#b91c1c' : '#15803d',
          borderBottom: `1px solid ${toastMessage.type === 'danger' ? '#fca5a5' : '#bbf7d0'}`,
          padding: '8px 32px',
          fontSize: '12px',
          fontWeight: 600,
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center'
        }}>
          <span>⚡ {toastMessage.msg}</span>
          <button onClick={() => setToastMessage(null)} style={{ border: 'none', background: 'none', cursor: 'pointer', color: 'inherit' }}>✕</button>
        </div>
      )}

      {/* Main Operational & Research Workstation Views */}
      <main className="main-content">
        {(activeTab === 'dashboard' || activeTab === 'overview') && (
          <DashboardView
            kpis={kpis}
            stations={stations}
            spatialData={spatialData}
            recentTrends={recentTrends}
            speciesDist={speciesDist}
            alerts={alerts}
            recentObservations={observations}
            onSelectObservation={(obs) => setInspectingObs(obs)}
            onNavigateTab={(tab) => handleTabChange(tab)}
          />
        )}

        {activeTab === 'map' && (
          <SpatialMapView
            stations={stations.length > 0 ? stations : (spatialData?.stations || [])}
            observations={observations.length > 0 ? observations : (spatialData?.recent_observations || [])}
            onSelectObservation={(obs) => setInspectingObs(obs)}
          />
        )}

        {(activeTab === 'observations' || activeTab === 'explorer') && (
          <DataExplorerView
            observations={observations}
            onSelectObservation={(obs) => setInspectingObs(obs)}
            onRefresh={fetchAllData}
          />
        )}

        {activeTab === 'alerts' && (
          <AlertCenterView
            alerts={alerts}
            onRefreshAlerts={fetchAllData}
            onInspectAlert={(alt) => {}}
          />
        )}

        {activeTab === 'stations' && (
          <StationsView
            stations={stations}
            onSelectObservation={(obs) => setInspectingObs(obs)}
          />
        )}

        {activeTab === 'analytics' && (
          <ResearchAnalyticsView initialSection="trends" />
        )}

        {activeTab === 'model-perf' && (
          <ResearchAnalyticsView initialSection="model" />
        )}

        {activeTab === 'research' && (
          <ResearchAnalyticsView initialSection="multiview" />
        )}

        {activeTab === 'species' && (
          <SpeciesDirectoryView
            speciesList={speciesList}
          />
        )}

        {activeTab === 'lab' && (
          <InferenceLabView
            onObservationIngested={() => {
              fetchAllData();
              showToast('Observation ingested into active surveillance ledger.', 'success');
            }}
          />
        )}

        {activeTab === 'architecture' && (
          <ArchitectureGuideView />
        )}

        {activeTab === 'edge-diag' && (
          <EdgeDiagnosticsView />
        )}

        {activeTab === 'demo' && (
          <DemoSimulatorView
            onDetectionSimulated={fetchAllData}
            onSpikeSimulated={fetchAllData}
            onDatabaseReset={fetchAllData}
          />
        )}
      </main>

      {/* Evidence Inspection & Taxonomic Verification Modal */}
      {inspectingObs && (
        <VerificationModal
          observation={inspectingObs}
          onClose={() => setInspectingObs(null)}
          onVerifySuccess={() => {
            fetchAllData();
            showToast('Taxonomic verification recorded in audit ledger.', 'success');
          }}
        />
      )}

      {/* Institutional Footer */}
      <footer className="app-footer">
        <div>
          <strong>INSECTSENTINEL INDIA</strong> &bull; AI Multi-Species Insect Surveillance Platform
        </div>
        <div>
          Deployment Architecture: Edge Raspberry Pi 5 + Hailo-8 &bull; Low-Bandwidth Event Ingestion &bull; ISO 17025 Human-in-the-Loop Audit
        </div>
        <div style={{ fontStyle: 'italic' }}>
          Final Year Engineering Research Prototype
        </div>
      </footer>
    </div>
  );
}
