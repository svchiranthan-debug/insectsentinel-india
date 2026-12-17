import React, { useState } from 'react';
import { 
  Camera, 
  Cpu, 
  Scan, 
  Bug, 
  HelpCircle, 
  Database, 
  TrendingUp, 
  Flame, 
  AlertTriangle, 
  ShieldCheck,
  CheckCircle,
  ArrowDown,
  Info,
  ChevronRight,
  ExternalLink
} from 'lucide-react';

const PIPELINE_NODES = [
  {
    id: 'camera',
    title: 'Camera / Optic Sensor',
    shortTitle: 'CAMERA',
    category: 'Sensing Hardware',
    icon: Camera,
    purpose: 'Autonomous high-resolution optical image acquisition within solar-powered insect trap enclosure.',
    input: 'Physical insect presence inside illumination corridor; scheduled interval trigger.',
    algorithm: 'Sony IMX477 12.3MP sensor with 6mm CS-mount lens & ring LED diffused illumination.',
    output: 'RAW/JPEG 4056x3040 image frame with hardware timestamp and station metadata.',
    failureHandling: 'Lens occlusion detection; automatic white balance fallback; underexposure rejection.',
    realVsSimulated: 'REAL on BLR-001 (Sony IMX477 hardware interface); emulated on nodes 2-6.'
  },
  {
    id: 'edge_ai',
    title: 'Edge AI Compute Unit',
    shortTitle: 'EDGE AI',
    category: 'Edge Infrastructure',
    icon: Cpu,
    purpose: 'Low-power on-site compute execution running real-time neural network inference.',
    input: 'Uncompressed image frames from camera buffer.',
    algorithm: 'Raspberry Pi 5 (Broadcom BCM2712 quad-core ARM Cortex-A76 @ 2.4GHz) + Hailo-8 M.2 (26 TOPS).',
    output: 'Quantized INT8 tensor streams with sub-15ms inference latency.',
    failureHandling: 'Watchdog timer restart; thermal throttling control; fallback to CPU INT8 if NPU busy.',
    realVsSimulated: 'REAL on host node BLR-001 (daemon monitoring /api/stations/BLR-001/health).'
  },
  {
    id: 'detection',
    title: 'Object Detection',
    shortTitle: 'OBJECT DETECTION',
    category: 'Vision Pipeline',
    icon: Scan,
    purpose: 'Localization of insect bounding boxes and foreground-background separation.',
    input: 'Resized 640x640x3 normalized RGB tensor.',
    algorithm: 'YOLOv8n (Ultralytics) trained on held-out agricultural dataset (5.92MB, 3.2M params).',
    output: 'Normalized bounding box coordinates [xmin, ymin, xmax, ymax], objectness score, class label.',
    failureHandling: 'Non-Maximum Suppression (IoU > 0.45); rejection of boxes with confidence < 0.35.',
    realVsSimulated: 'REAL trained model weights (backend/models/weights/best.pt) actively serving.'
  },
  {
    id: 'classification',
    title: 'Species Classification',
    shortTitle: 'SPECIES CLASSIFICATION',
    category: 'Vision Pipeline',
    icon: Bug,
    purpose: 'Fine-grained taxonomic species identification for localized insect crops.',
    input: 'Cropped 224x224 bounding box crops from detection layer.',
    algorithm: 'EfficientNet-B0 backbone with cosine-annealed learning rate and label smoothing.',
    output: 'Top-1 species label, softmax probability distribution over Indian agricultural taxa.',
    failureHandling: 'Flagged for human review if softmax margin between top-1 and top-2 is < 0.15.',
    realVsSimulated: 'REAL model architecture benchmarked on zero-session-leakage split.'
  },
  {
    id: 'ood',
    title: 'Out-of-Distribution Rejection',
    shortTitle: 'OOD REJECTION',
    category: 'Safety & Reliability',
    icon: HelpCircle,
    purpose: 'Detection and rejection of unknown insect species, debris, and optical artifacts.',
    input: 'Logit vectors and latent feature embeddings from classifier penultimate layer.',
    algorithm: 'Energy-Based OOD scoring (E(x) = -T * log &sum; e^(f_i/T)) with empirical threshold.',
    output: 'Binary decision: KNOWN_TAXON vs UNKNOWN_REJECTED (entropy score &Eta;).',
    failureHandling: 'Rejected samples stored in quarantine ledger with UNKNOWN label for entomologist review.',
    realVsSimulated: 'REAL mathematical thresholding implemented in backend inference router.'
  },
  {
    id: 'observation',
    title: 'Surveillance Observation',
    shortTitle: 'OBSERVATION',
    category: 'Data Ledger',
    icon: Database,
    purpose: 'Creation of immutable georeferenced audit record in national surveillance database.',
    input: 'Taxonomic label, confidence, crop image, sensor GPS metadata, station ID, timestamp.',
    algorithm: 'SQLite relational persistence with schema validation and low-bandwidth JSON serialization.',
    output: 'Surveillance ledger event (e.g. ID #225, Spodoptera frugiperda, Varanasi, 11:30 IST).',
    failureHandling: 'Local SQLite/NVMe spooling on station during cellular network disconnects.',
    realVsSimulated: 'REAL database records stored in SQLite backend.'
  },
  {
    id: 'analytics',
    title: 'Temporal & Spatial Analysis',
    shortTitle: 'TEMPORAL + SPATIAL ANALYSIS',
    category: 'Intelligence Engine',
    icon: TrendingUp,
    purpose: 'Cross-station trend aggregation, baseline calculation, and geospatial cluster detection.',
    input: 'Historical observation events stream over sliding 72-hour and 14-day temporal windows.',
    algorithm: 'Rolling Z-score anomaly detection + Haversine DBSCAN (&epsilon;=45km, MinPts=3).',
    output: 'Standardized anomaly sigma values, spatial density centroid coordinates, cluster radius.',
    failureHandling: 'Fallback to historical seasonal average when station telemetry has missing intervals.',
    realVsSimulated: 'REAL analytics router computing live stats on database records.'
  },
  {
    id: 'risk',
    title: 'Surveillance Risk Engine',
    shortTitle: 'RISK ENGINE',
    category: 'Intelligence Engine',
    icon: Flame,
    purpose: 'Multivariate risk scoring combining ecological severity, surge magnitude, and crop proximity.',
    input: 'Observation count, species pest tier, temporal surge Z-score, spatial cluster membership.',
    algorithm: 'Deterministic weighted formulation: Risk = 0.4*Severity + 0.35*Surge + 0.25*Proximity.',
    output: 'Continuous Risk Score [0-100] categorized into Low, Moderate, High, Critical.',
    failureHandling: 'Conservative fail-safe (defaults to Moderate priority if crop data missing).',
    realVsSimulated: 'REAL mathematical engine executing in backend/services/risk_engine.py.'
  },
  {
    id: 'early_warning',
    title: 'Potential Early-Warning Signal',
    shortTitle: 'POTENTIAL EARLY-WARNING SIGNAL',
    category: 'Alert Dispatch',
    icon: AlertTriangle,
    purpose: 'Actionable advisory dispatch to KVK agricultural officers and regional authorities.',
    input: 'High or Critical risk score events (Risk Score &ge; 50).',
    algorithm: 'Rule-based notification dispatch with trigger justification and explainable delta metrics.',
    output: 'Surveillance alert notification with recommended ground scouting radius.',
    failureHandling: 'Deduplication window (no redundant alerts within 6 hours for same station/species).',
    realVsSimulated: 'REAL alert dispatch and management ledger in database.'
  },
  {
    id: 'human_verification',
    title: 'Human Entomologist Verification',
    shortTitle: 'HUMAN VERIFICATION',
    category: 'Human-in-the-Loop',
    icon: ShieldCheck,
    purpose: 'ISO 17025 scientific audit and field confirmation by certified agricultural experts.',
    input: 'Optical crop evidence, AI detection telemetry, and ground scouting field reports.',
    algorithm: 'Expert taxonomic inspection with status assignment: FIELD_VERIFIED vs FALSE_ALERT.',
    output: 'Permanent immutable audit ledger entry with verifier identity and timestamp.',
    failureHandling: 'Flagged as UNCERTAIN if specimen damage prevents definitive visual diagnosis.',
    realVsSimulated: 'REAL verification workflow updating database audit status.'
  }
];

export default function ArchitectureGuideView() {
  const [selectedNodeId, setSelectedNodeId] = useState('camera');
  const selectedNode = PIPELINE_NODES.find(n => n.id === selectedNodeId) || PIPELINE_NODES[0];

  return (
    <div>
      {/* 1. Page Header */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-end', marginBottom: '16px' }}>
        <div>
          <h2 style={{ fontSize: '20px', fontWeight: 700, color: 'var(--text-primary)', display: 'flex', alignItems: 'center', gap: '8px' }}>
            <span>System Architecture &amp; Data Pipeline</span>
          </h2>
          <p style={{ fontSize: '12px', color: 'var(--text-secondary)', marginTop: '2px' }}>
            10-stage end-to-end technical pipeline &bull; Camera optics to entomological verification
          </p>
        </div>
        <div className="tag tag-neutral">
          Pipeline Specification: v4.2
        </div>
      </div>

      {/* 2. Main Workstation Split: Interactive Diagram (65%) + Technical Detail Panel (35%) */}
      <div style={{ display: 'grid', gridTemplateColumns: '62% 38%', gap: '16px', alignItems: 'start' }}>
        {/* Left: Visually Dominant Linear Connected Pipeline Diagram */}
        <div className="panel" style={{ padding: '20px' }}>
          <div style={{ marginBottom: '16px', borderBottom: '1px solid var(--border-subtle)', paddingBottom: '10px' }}>
            <strong style={{ fontSize: '13px', color: 'var(--text-primary)' }}>Interactive Processing Pipeline</strong>
            <p style={{ fontSize: '11px', color: 'var(--text-secondary)' }}>Click any node to inspect algorithms, data schemas, and edge failure modes</p>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '8px' }}>
            {PIPELINE_NODES.map((node, index) => {
              const Icon = node.icon;
              const isSelected = selectedNodeId === node.id;
              const isLast = index === PIPELINE_NODES.length - 1;

              return (
                <React.Fragment key={node.id}>
                  {/* Node Button Card */}
                  <div
                    onClick={() => setSelectedNodeId(node.id)}
                    style={{
                      width: '100%',
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                      padding: '10px 16px',
                      backgroundColor: isSelected ? 'var(--bg-app)' : 'var(--bg-surface)',
                      border: `1px solid ${isSelected ? 'var(--accent-primary)' : 'var(--border-color)'}`,
                      borderRadius: 'var(--radius-sm)',
                      cursor: 'pointer',
                      transition: 'all 0.15s ease',
                      boxShadow: isSelected ? 'var(--shadow-panel)' : 'none'
                    }}
                    onMouseEnter={(e) => { if (!isSelected) e.currentTarget.style.borderColor = 'var(--text-muted)'; }}
                    onMouseLeave={(e) => { if (!isSelected) e.currentTarget.style.borderColor = 'var(--border-color)'; }}
                  >
                    <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
                      <div style={{
                        width: '32px',
                        height: '32px',
                        borderRadius: 'var(--radius-sm)',
                        backgroundColor: isSelected ? 'var(--accent-primary)' : 'var(--bg-subtle)',
                        color: isSelected ? '#FFFFFF' : 'var(--accent-secondary)',
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'center'
                      }}>
                        <Icon size={16} />
                      </div>
                      <div>
                        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                          <span style={{ fontSize: '11px', color: 'var(--text-muted)', fontFamily: 'var(--font-mono)' }}>
                            {(index + 1).toString().padStart(2, '0')}.
                          </span>
                          <strong style={{ fontSize: '13px', color: isSelected ? 'var(--accent-primary)' : 'var(--text-primary)' }}>
                            {node.shortTitle}
                          </strong>
                        </div>
                        <div style={{ fontSize: '11px', color: 'var(--text-secondary)' }}>
                          {node.category}
                        </div>
                      </div>
                    </div>

                    <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                      {node.id === 'camera' || node.id === 'edge_ai' || node.id === 'detection' ? (
                        <span className="tag tag-real" style={{ fontSize: '10px' }}>REAL</span>
                      ) : (
                        <span className="tag tag-neutral" style={{ fontSize: '10px' }}>SYSTEM</span>
                      )}
                      <ChevronRight size={14} style={{ color: isSelected ? 'var(--accent-primary)' : 'var(--text-muted)' }} />
                    </div>
                  </div>

                  {/* Connecting Line / Arrow */}
                  {!isLast && (
                    <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', height: '14px' }}>
                      <ArrowDown size={14} style={{ color: 'var(--border-strong)' }} />
                    </div>
                  )}
                </React.Fragment>
              );
            })}
          </div>
        </div>

        {/* Right: Technical Specification & Architectural Inspector */}
        <div className="panel" style={{ padding: '18px', position: 'sticky', top: '70px' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '10px', marginBottom: '14px', borderBottom: '1px solid var(--border-subtle)', paddingBottom: '12px' }}>
            <div style={{
              width: '36px',
              height: '36px',
              borderRadius: 'var(--radius-sm)',
              backgroundColor: 'var(--accent-primary)',
              color: '#FFFFFF',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center'
            }}>
              {React.createElement(selectedNode.icon, { size: 18 })}
            </div>
            <div>
              <div style={{ fontSize: '11px', color: 'var(--text-secondary)', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
                {selectedNode.category}
              </div>
              <strong style={{ fontSize: '16px', color: 'var(--text-primary)' }}>
                {selectedNode.title}
              </strong>
            </div>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '12px', fontSize: '13px' }}>
            {/* Purpose */}
            <div>
              <div style={{ fontSize: '11px', fontWeight: 600, color: 'var(--text-secondary)', textTransform: 'uppercase' }}>
                Stage Purpose
              </div>
              <p style={{ color: 'var(--text-primary)', marginTop: '2px', lineHeight: '1.5' }}>
                {selectedNode.purpose}
              </p>
            </div>

            {/* Input Data Schema */}
            <div style={{ background: 'var(--bg-app)', padding: '10px 12px', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-color)' }}>
              <div style={{ fontSize: '11px', fontWeight: 600, color: 'var(--text-secondary)', textTransform: 'uppercase' }}>
                Technical Input Schema
              </div>
              <div style={{ color: 'var(--text-primary)', marginTop: '3px', fontSize: '12px' }}>
                {selectedNode.input}
              </div>
            </div>

            {/* Algorithm / Hardware Specs */}
            <div style={{ background: 'var(--bg-app)', padding: '10px 12px', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-color)' }}>
              <div style={{ fontSize: '11px', fontWeight: 600, color: 'var(--text-secondary)', textTransform: 'uppercase' }}>
                Algorithm / Hardware Engine
              </div>
              <div style={{ color: 'var(--accent-primary)', fontWeight: 600, marginTop: '3px', fontSize: '12px' }}>
                {selectedNode.algorithm}
              </div>
            </div>

            {/* Output Artifact */}
            <div style={{ background: 'var(--bg-app)', padding: '10px 12px', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-color)' }}>
              <div style={{ fontSize: '11px', fontWeight: 600, color: 'var(--text-secondary)', textTransform: 'uppercase' }}>
                Output Artifact
              </div>
              <div style={{ color: 'var(--text-primary)', marginTop: '3px', fontSize: '12px' }}>
                {selectedNode.output}
              </div>
            </div>

            {/* Failure Mode & Edge Fallback */}
            <div>
              <div style={{ fontSize: '11px', fontWeight: 600, color: 'var(--text-secondary)', textTransform: 'uppercase' }}>
                Failure Mode &amp; Edge Fallback
              </div>
              <p style={{ color: 'var(--text-secondary)', marginTop: '2px', fontSize: '12px', lineHeight: '1.5' }}>
                {selectedNode.failureHandling}
              </p>
            </div>

            {/* Real vs Simulated Demarcation */}
            <div style={{ borderTop: '1px solid var(--border-subtle)', paddingTop: '10px' }}>
              <div style={{ fontSize: '11px', fontWeight: 600, color: 'var(--text-secondary)', textTransform: 'uppercase' }}>
                Real vs. Simulated Demarcation
              </div>
              <div style={{ fontSize: '12px', color: 'var(--text-primary)', marginTop: '2px' }}>
                {selectedNode.realVsSimulated}
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
