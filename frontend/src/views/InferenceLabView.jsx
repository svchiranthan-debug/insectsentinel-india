import React, { useState, useEffect, useRef } from 'react';
import { 
  UploadCloud, 
  Cpu, 
  HelpCircle, 
  CheckCircle, 
  AlertTriangle, 
  Eye, 
  Camera, 
  ArrowRight,
  ShieldCheck,
  Info,
  RefreshCw,
  Layers,
  Sparkles,
  Database
} from 'lucide-react';

const DEMO_SPECIMENS = [
  { name: 'Tuta absoluta', label: 'Tuta absoluta (Pest)', viewpoint: 'Top', file: 'tuta_absoluta_top.jpg' },
  { name: 'Spodoptera frugiperda', label: 'Spodoptera frugiperda (Pest)', viewpoint: 'Lateral', file: 'spodoptera_frugiperda_lateral.jpg' },
  { name: 'Apis cerana indica', label: 'Apis cerana indica (Pollinator)', viewpoint: 'Top', file: 'apis_cerana_top.jpg' },
  { name: 'Vespa velutina', label: 'Vespa velutina (Invasive)', viewpoint: 'Dorsal', file: 'vespa_velutina_dorsal.jpg' },
  { name: 'Helicoverpa armigera', label: 'Helicoverpa armigera (Bollworm)', viewpoint: 'Top', file: 'helicoverpa_top.jpg' },
  { name: 'Unknown Forest Beetle', label: 'Unknown Forest Beetle (OOD Specimen)', viewpoint: 'Top', file: 'unknown_beetle.jpg' }
];

export default function InferenceLabView({ onObservationIngested }) {
  const [mlStatus, setMlStatus] = useState(null);
  const [selectedFile, setSelectedFile] = useState(null);
  const [selectedSpecimen, setSelectedSpecimen] = useState(DEMO_SPECIMENS[0]);
  const [imagePreviewUrl, setImagePreviewUrl] = useState(`/api/demo/evidence-image?species=${encodeURIComponent(DEMO_SPECIMENS[0].name)}&vp=Top`);
  const [threshold, setThreshold] = useState(0.65);
  const [viewpoint, setViewpoint] = useState('Top');
  
  const [inferenceResult, setInferenceResult] = useState(null);
  const [isInferring, setIsInferring] = useState(false);
  const [inferenceError, setInferenceError] = useState(null);
  const [isIngesting, setIsIngesting] = useState(false);
  const [ingestSuccess, setIngestSuccess] = useState(null);

  const fileInputRef = useRef(null);
  const selectedFileRef = useRef(null);

  useEffect(() => {
    fetch('/api/ml/status')
      .then(res => res.json())
      .then(data => {
        setMlStatus(data);
        if (data.ood_confidence_threshold) {
          setThreshold(data.ood_confidence_threshold);
        }
      })
      .catch(console.error);
  }, []);

  const handleFileChange = (e) => {
    const files = e.target.files;
    if (!files || files.length === 0) {
      return; // User cancelled file picker — preserve existing selection
    }
    const file = files[0];
    if (file instanceof File) {
      const isImage = file.type ? file.type.startsWith('image/') : /\.(jpe?g|png|webp)$/i.test(file.name);
      if (!isImage) {
        setInferenceError('Selected file is not a supported image. Please choose a JPG, PNG, or WebP file.');
        return;
      }
      if (file.size === 0) {
        setInferenceError('Selected file is empty (0 bytes). Please choose a valid image.');
        return;
      }
      setSelectedFile(file);
      selectedFileRef.current = file;
      setSelectedSpecimen(null);
      setImagePreviewUrl(URL.createObjectURL(file));
      setInferenceResult(null);
      setInferenceError(null);
      setIngestSuccess(null);
    }
  };

  const handleSelectDemo = (specimen) => {
    setSelectedFile(null);
    selectedFileRef.current = null;
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
    setSelectedSpecimen(specimen);
    setViewpoint(specimen.viewpoint);
    setImagePreviewUrl(`/api/demo/evidence-image?species=${encodeURIComponent(specimen.name)}&vp=${specimen.viewpoint}`);
    setInferenceResult(null);
    setInferenceError(null);
    setIngestSuccess(null);
  };

  const runInference = async () => {
    setIngestSuccess(null);
    setInferenceError(null);

    // Resolve file: state -> ref -> input element
    const activeFile = (selectedFile instanceof File ? selectedFile : null) || 
                       (selectedFileRef.current instanceof File ? selectedFileRef.current : null) || 
                       (fileInputRef.current?.files?.[0] instanceof File ? fileInputRef.current.files[0] : null);

    if (activeFile) {
      if (selectedFile !== activeFile) {
        setSelectedFile(activeFile);
        selectedFileRef.current = activeFile;
      }
      const isImage = activeFile.type ? activeFile.type.startsWith('image/') : /\.(jpe?g|png|webp)$/i.test(activeFile.name);
      if (!isImage) {
        setInferenceError('Selected file is not an image (expected image/jpeg, image/png, or image/webp).');
        return;
      }
      if (activeFile.size <= 0) {
        setInferenceError('Selected file is empty (0 bytes). Please select a valid image.');
        return;
      }
    } else if (!selectedSpecimen) {
      setInferenceError('Please upload an image or select a demo specimen before running inference.');
      return;
    }

    setIsInferring(true);
    try {
      const formData = new FormData();
      if (activeFile) {
        formData.append('file', activeFile);
      }
      formData.append('threshold', threshold.toString());
      formData.append('viewpoint', viewpoint || 'Top');
      if (selectedSpecimen && !activeFile) {
        formData.append('forced_species', selectedSpecimen.name);
      }

      const res = await fetch('/api/ml/predict', {
        method: 'POST',
        body: formData
      });

      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || `Inference service responded with status ${res.status}`);
      }
      const data = await res.json();
      setInferenceResult(data);
      if (data.evidence_image_data_uri) {
        setImagePreviewUrl(data.evidence_image_data_uri);
      }
    } catch (err) {
      setInferenceError(err.message || 'Inference pipeline failed to process the image.');
    } finally {
      setIsInferring(false);
    }
  };

  const handleIngestObservation = async () => {
    if (!inferenceResult) return;
    setIsIngesting(true);
    try {
      const species = inferenceResult.classification?.species || inferenceResult.classification?.scientific_name || inferenceResult.species || 'Unknown Specimen';
      const confidence = typeof inferenceResult.classification?.confidence === 'number' 
        ? inferenceResult.classification.confidence 
        : (typeof inferenceResult.confidence === 'number' ? inferenceResult.confidence : 0.85);
      const isOOD = Boolean(inferenceResult.classification?.is_ood_rejected ?? inferenceResult.ood?.is_ood);
      const category = inferenceResult.classification?.category || 'Agricultural Pest';
      const riskLevel = inferenceResult.risk_assessment?.level || inferenceResult.risk?.level || 'LOW';

      const payload = {
        species: species,
        category: category,
        confidence: confidence,
        viewpoint: viewpoint || 'Top',
        camera_id: 'BLR-001',
        location_name: 'Bengaluru GKVK Research Farm',
        state: 'Karnataka',
        latitude: 13.0768,
        longitude: 77.5753,
        verification_status: isOOD ? 'UNCERTAIN' : 'AI_DETECTED',
        risk_level: riskLevel,
        notes: `Direct inference ingestion from AI Inference Lab (${isOOD ? 'Novel/OOD' : 'In-Distribution'})`
      };

      const res = await fetch('/api/observations', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });

      if (res.ok) {
        const created = await res.json();
        setIngestSuccess(`Event #${created.id} successfully committed to active surveillance ledger.`);
        if (onObservationIngested) onObservationIngested(created);
      } else {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || `Failed to commit observation (HTTP ${res.status})`);
      }
    } catch (err) {
      alert('Failed to ingest observation: ' + err.message);
    } finally {
      setIsIngesting(false);
    }
  };

  const isRealModel = Boolean(
    inferenceResult?.inference_engine?.is_real_model ?? 
    inferenceResult?.is_real_inference ?? 
    mlStatus?.is_real_model
  );

  return (
    <div>
      {/* 1. Header */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-end', marginBottom: '14px' }}>
        <div>
          <h2 style={{ fontSize: '20px', fontWeight: 700, color: 'var(--text-primary)', display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Cpu size={20} style={{ color: 'var(--accent-primary)' }} />
            <span>AI Inference Lab</span>
          </h2>
          <p style={{ fontSize: '12px', color: 'var(--text-secondary)', marginTop: '2px' }}>
            Live computer-vision inference pipeline &bull; YOLOv8n object detection &bull; OOD entropy rejection
          </p>
        </div>

        <div className={`tag ${isRealModel ? 'tag-real' : 'tag-sim'}`} style={{ padding: '4px 10px' }}>
          {isRealModel ? 'REAL YOLOv8n WEIGHTS (5.92MB)' : 'DEMO EMULATED WEIGHTS'}
        </div>
      </div>

      {/* 2. Main Dominant Workstation: Input & Configuration (35%) vs Image & Result (65%) */}
      <div style={{ display: 'grid', gridTemplateColumns: '32% 68%', gap: '16px', alignItems: 'start' }}>
        {/* Left Column: Input Selection Controls */}
        <div className="panel" style={{ padding: '16px', display: 'flex', flexDirection: 'column', gap: '16px' }}>
          {/* Upload Section */}
          <div>
            <div style={{ fontSize: '11px', fontWeight: 600, color: 'var(--text-secondary)', textTransform: 'uppercase', marginBottom: '8px' }}>
              1. Upload Custom Image
            </div>
            <input 
              type="file" 
              id="specimen-file-input"
              ref={fileInputRef} 
              onClick={(e) => { e.target.value = null; }}
              onChange={handleFileChange} 
              accept="image/*" 
              style={{ display: 'none' }} 
            />
            <button 
              id="select-file-btn"
              onClick={() => fileInputRef.current?.click()} 
              className="btn btn-secondary"
              style={{ width: '100%', padding: '10px', gap: '8px' }}
            >
              <UploadCloud size={16} />
              <span>{selectedFile ? selectedFile.name : 'Select Image File (JPG/PNG)'}</span>
            </button>
          </div>

          {/* Preset Specimen Select */}
          <div>
            <div style={{ fontSize: '11px', fontWeight: 600, color: 'var(--text-secondary)', textTransform: 'uppercase', marginBottom: '8px' }}>
              Or Select Demo Specimen
            </div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
              {DEMO_SPECIMENS.map((spec) => {
                const isSelected = selectedSpecimen?.name === spec.name && !selectedFile;
                return (
                  <button
                    key={spec.name}
                    onClick={() => handleSelectDemo(spec)}
                    style={{
                      padding: '7px 10px',
                      borderRadius: 'var(--radius-sm)',
                      border: `1px solid ${isSelected ? 'var(--accent-primary)' : 'var(--border-color)'}`,
                      backgroundColor: isSelected ? 'var(--bg-app)' : 'var(--bg-surface)',
                      color: isSelected ? 'var(--accent-primary)' : 'var(--text-primary)',
                      textAlign: 'left',
                      fontSize: '12px',
                      cursor: 'pointer',
                      fontFamily: 'inherit',
                      fontWeight: isSelected ? 600 : 400
                    }}
                  >
                    {spec.label}
                  </button>
                );
              })}
            </div>
          </div>

          {/* Viewpoint & OOD Threshold Controls */}
          <div style={{ borderTop: '1px solid var(--border-subtle)', paddingTop: '12px', display: 'flex', flexDirection: 'column', gap: '10px' }}>
            <div>
              <label style={{ fontSize: '11px', color: 'var(--text-secondary)', fontWeight: 600, display: 'block', marginBottom: '4px' }}>
                Camera Viewpoint Angle:
              </label>
              <select 
                value={viewpoint} 
                onChange={(e) => setViewpoint(e.target.value)}
                className="control-select"
                style={{ width: '100%' }}
              >
                <option value="Top">Dorsal (Top Overhead 0°)</option>
                <option value="Lateral">Lateral (45° Oblique)</option>
                <option value="Ventral">Ventral (Inverted 180°)</option>
              </select>
            </div>

            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '11px', color: 'var(--text-secondary)', marginBottom: '4px' }}>
                <span style={{ fontWeight: 600 }}>OOD Rejection Threshold:</span>
                <span style={{ fontFamily: 'var(--font-mono)' }}>{threshold.toFixed(2)}</span>
              </div>
              <input 
                type="range" 
                min="0.30" 
                max="0.95" 
                step="0.05" 
                value={threshold} 
                onChange={(e) => setThreshold(parseFloat(e.target.value))}
                style={{ width: '100%' }}
              />
            </div>
          </div>

          {/* Run Inference Action Button */}
          <button 
            id="run-inference-btn"
            onClick={runInference} 
            disabled={isInferring}
            className="btn btn-primary"
            style={{ width: '100%', padding: '10px', marginTop: '4px' }}
          >
            {isInferring ? <RefreshCw size={14} className="spin" /> : <Camera size={14} />}
            <span>{isInferring ? 'Executing Inference...' : 'Run Vision Pipeline'}</span>
          </button>
        </div>

        {/* Right Column: Dominant Visual Inspection & Inference Results */}
        <div className="panel" style={{ padding: '20px', display: 'flex', flexDirection: 'column', gap: '16px' }}>
          <div className="panel-header" style={{ padding: '0 0 12px 0' }}>
            <div className="panel-title">
              <span>Specimen Inspection Canvas &amp; Telemetry</span>
            </div>
            {inferenceResult && (
              <span className={`tag ${inferenceResult.inference_engine?.is_real_model || inferenceResult.is_real_inference ? 'tag-real' : 'tag-sim'}`}>
                {inferenceResult.inference_engine?.is_real_model || inferenceResult.is_real_inference 
                  ? `${inferenceResult.inference_engine?.framework || 'Ultralytics YOLOv8n'} (REAL)` 
                  : 'SIMULATED INFERENCE'}
              </span>
            )}
          </div>

          {/* Inference Error Banner */}
          {inferenceError && (
            <div style={{
              padding: '12px 14px',
              borderRadius: 'var(--radius-sm)',
              backgroundColor: 'rgba(239, 68, 68, 0.12)',
              border: '1px solid var(--risk-high)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              gap: '10px'
            }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px', color: 'var(--text-primary)', fontSize: '13px' }}>
                <AlertTriangle size={16} style={{ color: 'var(--risk-high)', flexShrink: 0 }} />
                <div>
                  <strong style={{ color: 'var(--risk-high)' }}>Inference Failure:</strong> {inferenceError}
                </div>
              </div>
              <button
                onClick={runInference}
                className="btn btn-secondary btn-sm"
                style={{ fontSize: '11px', padding: '4px 10px', height: 'auto' }}
              >
                Retry
              </button>
            </div>
          )}

          {/* Dominant Image Viewer with Bounding Box Overlay */}
          <div style={{
            position: 'relative',
            width: '100%',
            height: '380px',
            backgroundColor: '#17221C',
            borderRadius: 'var(--radius-sm)',
            overflow: 'hidden',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            border: '1px solid var(--border-color)'
          }}>
            {imagePreviewUrl ? (
              <img 
                src={imagePreviewUrl} 
                alt="Specimen preview" 
                style={{ maxHeight: '100%', maxWidth: '100%', objectFit: 'contain' }} 
              />
            ) : (
              <span style={{ color: 'var(--text-muted)', fontSize: '13px' }}>No specimen selected</span>
            )}

            {/* Bounding Box Overlay if Inference Completed and not already baked into evidence_image */}
            {(() => {
              if (!inferenceResult?.detection) return null;
              if (inferenceResult.evidence_image_data_uri && imagePreviewUrl === inferenceResult.evidence_image_data_uri) {
                return null; // Already drawn onto canvas image by backend
              }

              let normBox = null;
              if (Array.isArray(inferenceResult.detection.bbox) && inferenceResult.detection.bbox.length === 4) {
                const [bx, by, bw, bh] = inferenceResult.detection.bbox;
                normBox = { top: by * 100, left: bx * 100, width: bw * 100, height: bh * 100 };
              } else if (inferenceResult.detection.boxes?.[0]) {
                const b = inferenceResult.detection.boxes[0];
                normBox = {
                  top: b.ymin * 100,
                  left: b.xmin * 100,
                  width: (b.xmax - b.xmin) * 100,
                  height: (b.ymax - b.ymin) * 100
                };
              }

              if (!normBox) return null;

              const species = inferenceResult.classification?.species || inferenceResult.species || 'Specimen';
              const conf = typeof inferenceResult.classification?.confidence === 'number'
                ? inferenceResult.classification.confidence
                : (typeof inferenceResult.confidence === 'number' ? inferenceResult.confidence : 0);

              return (
                <div style={{
                  position: 'absolute',
                  top: `${normBox.top}%`,
                  left: `${normBox.left}%`,
                  width: `${normBox.width}%`,
                  height: `${normBox.height}%`,
                  border: '2px solid #22c55e',
                  backgroundColor: 'rgba(34, 197, 94, 0.15)',
                  pointerEvents: 'none',
                  boxShadow: '0 0 8px rgba(34, 197, 94, 0.5)'
                }}>
                  <span style={{
                    position: 'absolute',
                    top: '-20px',
                    left: 0,
                    backgroundColor: '#22c55e',
                    color: '#FFFFFF',
                    fontSize: '10px',
                    fontWeight: 700,
                    padding: '1px 6px',
                    borderRadius: '2px',
                    fontFamily: 'var(--font-mono)'
                  }}>
                    {species} ({(conf * 100).toFixed(0)}%)
                  </span>
                </div>
              );
            })()}
          </div>

          {/* Inference Diagnostic Results */}
          {inferenceResult ? (() => {
            const species = inferenceResult.classification?.species || inferenceResult.classification?.scientific_name || inferenceResult.species || 'Unknown Specimen';
            const confidence = typeof inferenceResult.classification?.confidence === 'number'
              ? inferenceResult.classification.confidence
              : (typeof inferenceResult.confidence === 'number' ? inferenceResult.confidence : 0);
            const isOOD = Boolean(inferenceResult.classification?.is_ood_rejected ?? inferenceResult.ood?.is_ood ?? inferenceResult.is_ood_rejected);
            const riskLevel = inferenceResult.risk_assessment?.level || inferenceResult.risk?.level || 'LOW';
            const riskScore = typeof inferenceResult.risk_assessment?.score === 'number'
              ? Math.round(inferenceResult.risk_assessment.score)
              : (typeof inferenceResult.risk?.score === 'number' ? Math.round(inferenceResult.risk.score) : 0);

            return (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: '10px' }}>
                  <div style={{ background: 'var(--bg-app)', padding: '10px', borderRadius: 'var(--radius-sm)' }}>
                    <div style={{ fontSize: '11px', color: 'var(--text-secondary)' }}>Classified Taxon</div>
                    <strong style={{ fontSize: '14px', color: 'var(--text-primary)', display: 'block', marginTop: '2px' }}>
                      {species}
                    </strong>
                  </div>

                  <div style={{ background: 'var(--bg-app)', padding: '10px', borderRadius: 'var(--radius-sm)' }}>
                    <div style={{ fontSize: '11px', color: 'var(--text-secondary)' }}>Confidence</div>
                    <div style={{ fontSize: '16px', fontWeight: 700, fontFamily: 'var(--font-mono)', marginTop: '2px' }}>
                      {(confidence * 100).toFixed(1)}%
                    </div>
                  </div>

                  <div style={{ background: 'var(--bg-app)', padding: '10px', borderRadius: 'var(--radius-sm)' }}>
                    <div style={{ fontSize: '11px', color: 'var(--text-secondary)' }}>OOD Decision</div>
                    <span className={`tag ${isOOD ? 'tag-crit' : 'tag-low'}`} style={{ marginTop: '4px' }}>
                      {isOOD ? 'REJECTED (OOD)' : 'IN-DISTRIBUTION'}
                    </span>
                  </div>

                  <div style={{ background: 'var(--bg-app)', padding: '10px', borderRadius: 'var(--radius-sm)' }}>
                    <div style={{ fontSize: '11px', color: 'var(--text-secondary)' }}>Surveillance Risk</div>
                    <span className={`tag ${riskLevel === 'CRITICAL' || riskLevel === 'HIGH' ? 'tag-high' : 'tag-low'}`} style={{ marginTop: '4px' }}>
                      {riskLevel} ({riskScore}/100)
                    </span>
                  </div>
                </div>

                {/* Ingestion to Surveillance Ledger Action */}
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', borderTop: '1px solid var(--border-subtle)', paddingTop: '12px' }}>
                  <div style={{ fontSize: '12px', color: 'var(--text-secondary)' }}>
                    {ingestSuccess ? (
                      <span style={{ color: 'var(--risk-low)', fontWeight: 600 }}>✓ {ingestSuccess}</span>
                    ) : (
                      <span>Commit specimen detection to live agricultural surveillance ledger</span>
                    )}
                  </div>

                  <button 
                    onClick={handleIngestObservation}
                    disabled={isIngesting}
                    className="btn btn-secondary btn-sm"
                  >
                    <Database size={13} />
                    <span>{isIngesting ? 'Committed...' : 'Ingest to Ledger'}</span>
                  </button>
                </div>
              </div>
            );
          })() : (
            <div style={{ textAlign: 'center', padding: '16px', color: 'var(--text-muted)', fontSize: '12px' }}>
              Click <strong>Run Vision Pipeline</strong> to run YOLOv8 object localization and fine-grained taxonomic inference.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
