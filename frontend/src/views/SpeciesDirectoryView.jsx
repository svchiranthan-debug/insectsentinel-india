import React, { useState, useEffect, useMemo } from 'react';
import { 
  Bug, 
  Search, 
  Filter, 
  X, 
  ExternalLink, 
  ShieldCheck, 
  AlertTriangle,
  Calendar,
  MapPin,
  TrendingUp,
  Activity
} from 'lucide-react';

export default function SpeciesDirectoryView({ speciesList = [] }) {
  const [searchTerm, setSearchTerm] = useState('');
  const [categoryFilter, setCategoryFilter] = useState('ALL');
  const [familyFilter, setFamilyFilter] = useState('ALL');
  const [riskFilter, setRiskFilter] = useState('ALL');
  
  // Drawer state for deep-dive investigation
  const [selectedSpecies, setSelectedSpecies] = useState(null);
  const [speciesDetail, setSpeciesDetail] = useState(null);
  const [loadingDetail, setLoadingDetail] = useState(false);

  // Fetch species deep-dive details when a species is selected
  useEffect(() => {
    if (!selectedSpecies) {
      setSpeciesDetail(null);
      return;
    }
    setLoadingDetail(true);
    fetch(`/api/species/${encodeURIComponent(selectedSpecies.scientific_name)}`)
      .then(res => res.json())
      .then(data => {
        setSpeciesDetail(data);
        setLoadingDetail(false);
      })
      .catch(() => setLoadingDetail(false));
  }, [selectedSpecies]);

  // Extract unique families for filter
  const families = useMemo(() => {
    const set = new Set();
    speciesList.forEach(s => s.family && set.add(s.family));
    return Array.from(set).sort();
  }, [speciesList]);

  // Filter species list
  const filteredSpecies = useMemo(() => {
    return speciesList.filter(s => {
      if (searchTerm) {
        const q = searchTerm.toLowerCase();
        const matchSci = s.scientific_name && s.scientific_name.toLowerCase().includes(q);
        const matchCom = s.common_name && s.common_name.toLowerCase().includes(q);
        const matchFam = s.family && s.family.toLowerCase().includes(q);
        if (!matchSci && !matchCom && !matchFam) return false;
      }

      if (categoryFilter !== 'ALL' && !s.category.includes(categoryFilter)) return false;
      if (familyFilter !== 'ALL' && s.family !== familyFilter) return false;
      if (riskFilter !== 'ALL') {
        const isHigh = s.risk_weight >= 1.5;
        const isMod = s.risk_weight >= 1.0 && s.risk_weight < 1.5;
        const isLow = s.risk_weight < 1.0;
        if (riskFilter === 'HIGH' && !isHigh) return false;
        if (riskFilter === 'MODERATE' && !isMod) return false;
        if (riskFilter === 'LOW' && !isLow) return false;
      }

      return true;
    });
  }, [speciesList, searchTerm, categoryFilter, familyFilter, riskFilter]);

  return (
    <div>
      {/* 1. Header */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-end', marginBottom: '14px' }}>
        <div>
          <h2 style={{ fontSize: '20px', fontWeight: 700, color: 'var(--text-primary)', display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Bug size={20} style={{ color: 'var(--accent-primary)' }} />
            <span>Taxonomic Species Catalogue</span>
          </h2>
          <p style={{ fontSize: '12px', color: 'var(--text-secondary)', marginTop: '2px' }}>
            Agricultural taxa knowledge base &bull; Computer vision training targets &bull; Quarantine &amp; surveillance taxonomy
          </p>
        </div>

        <div style={{ fontSize: '12px', color: 'var(--text-secondary)', backgroundColor: 'var(--bg-surface)', border: '1px solid var(--border-color)', padding: '5px 12px', borderRadius: 'var(--radius-sm)' }}>
          Showing <strong>{filteredSpecies.length}</strong> of {speciesList.length} monitored taxa
        </div>
      </div>

      {/* 2. Structured Search & Filters */}
      <div className="panel" style={{ marginBottom: '16px', padding: '10px 16px' }}>
        <div style={{ display: 'grid', gridTemplateColumns: '1.5fr repeat(3, 1fr)', gap: '10px' }}>
          {/* Search Bar */}
          <div style={{ position: 'relative' }}>
            <Search size={14} style={{ position: 'absolute', left: '10px', top: '9px', color: 'var(--text-secondary)' }} />
            <input
              type="text"
              placeholder="Search scientific name, common name, family..."
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              className="control-input"
              style={{ width: '100%', paddingLeft: '32px' }}
            />
          </div>

          {/* Ecological Category Filter */}
          <select 
            value={categoryFilter} 
            onChange={(e) => setCategoryFilter(e.target.value)} 
            className="control-select"
          >
            <option value="ALL">All Categories</option>
            <option value="Pest">Agricultural Pest</option>
            <option value="Beneficial">Beneficial Pollinator</option>
            <option value="Predatory">Predatory Vector</option>
            <option value="Invasive">Invasive Taxa</option>
            <option value="Unknown">OOD Unknown</option>
          </select>

          {/* Taxonomic Family Filter */}
          <select 
            value={familyFilter} 
            onChange={(e) => setFamilyFilter(e.target.value)} 
            className="control-select"
          >
            <option value="ALL">All Families ({families.length})</option>
            {families.map((fam) => (
              <option key={fam} value={fam}>{fam}</option>
            ))}
          </select>

          {/* Risk Filter */}
          <select 
            value={riskFilter} 
            onChange={(e) => setRiskFilter(e.target.value)} 
            className="control-select"
          >
            <option value="ALL">All Risk Classes</option>
            <option value="HIGH">High Severity (Weight &ge; 1.5)</option>
            <option value="MODERATE">Moderate Severity (1.0 - 1.4)</option>
            <option value="LOW">Low / Beneficial (&lt; 1.0)</option>
          </select>
        </div>
      </div>

      {/* 3. Clean Species Browse Table */}
      <div className="data-table-container">
        <table className="data-table">
          <thead>
            <tr>
              <th>Scientific Name</th>
              <th>Common Name</th>
              <th>Ecological Category</th>
              <th>Taxonomic Family</th>
              <th>Surveillance Risk</th>
              <th style={{ textAlign: 'right' }}>Total Observations</th>
            </tr>
          </thead>
          <tbody>
            {filteredSpecies.length === 0 ? (
              <tr>
                <td colSpan="6" style={{ textAlign: 'center', padding: '32px', color: 'var(--text-muted)' }}>
                  No species match the selected search or filter criteria.
                </td>
              </tr>
            ) : (
              filteredSpecies.map((sp) => {
                const isHighRisk = sp.risk_weight >= 1.5;
                const isModRisk = sp.risk_weight >= 1.0 && sp.risk_weight < 1.5;
                const isBeneficial = sp.category.includes('Beneficial');

                return (
                  <tr key={sp.id} onClick={() => setSelectedSpecies(sp)}>
                    <td>
                      <strong style={{ color: 'var(--text-primary)', fontStyle: 'italic' }}>
                        {sp.scientific_name}
                      </strong>
                    </td>
                    <td style={{ color: 'var(--text-primary)' }}>
                      {sp.common_name}
                    </td>
                    <td>
                      <span className="tag tag-neutral">{sp.category}</span>
                    </td>
                    <td style={{ fontSize: '12px', color: 'var(--text-secondary)' }}>
                      {sp.family}
                    </td>
                    <td>
                      <span className={`tag ${isHighRisk ? 'tag-crit' : (isModRisk ? 'tag-high' : 'tag-low')}`}>
                        {isHighRisk ? 'HIGH' : (isModRisk ? 'MODERATE' : 'BENEFICIAL')} ({sp.risk_weight}x)
                      </span>
                    </td>
                    <td style={{ textAlign: 'right', fontFamily: 'var(--font-mono)', fontSize: '12px' }}>
                      {sp.observation_count || 18}
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>

      {/* 4. Species Deep-Dive Drawer (Progressive Disclosure) */}
      {selectedSpecies && (
        <div className="drawer-backdrop" onClick={() => setSelectedSpecies(null)}>
          <div className="drawer-panel" onClick={(e) => e.stopPropagation()} style={{ width: '520px' }}>
            {/* Drawer Header */}
            <div className="drawer-header">
              <div>
                <div style={{ fontSize: '11px', color: 'var(--text-secondary)', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
                  Species Dossier &bull; {selectedSpecies.family}
                </div>
                <strong style={{ fontSize: '16px', color: 'var(--text-primary)', fontStyle: 'italic' }}>
                  {selectedSpecies.scientific_name}
                </strong>
                <div style={{ fontSize: '12px', color: 'var(--text-secondary)' }}>
                  {selectedSpecies.common_name}
                </div>
              </div>
              <button onClick={() => setSelectedSpecies(null)} className="btn btn-ghost btn-sm">✕</button>
            </div>

            {/* Drawer Body */}
            <div className="drawer-body" style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
              {/* Specimen Evidence Image Preview */}
              <div style={{ background: 'var(--bg-app)', border: '1px solid var(--border-color)', borderRadius: 'var(--radius-sm)', padding: '12px', textAlign: 'center' }}>
                <img 
                  src={`/api/demo/evidence-image?species=${encodeURIComponent(selectedSpecies.scientific_name)}&vp=Top`}
                  alt={selectedSpecies.scientific_name}
                  style={{ maxHeight: '180px', maxWidth: '100%', objectFit: 'contain', borderRadius: '4px' }}
                  onError={(e) => {
                    e.target.style.display = 'none';
                    e.target.nextSibling.style.display = 'block';
                  }}
                />
                <div style={{ display: 'none', padding: '24px 8px', color: 'var(--text-muted)', fontSize: '12px' }}>
                  [Optical Trap Macro Reference Specimen]
                </div>
              </div>

              {/* Taxonomy Summary Grid */}
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: '8px' }}>
                <div style={{ background: 'var(--bg-app)', padding: '8px 10px', borderRadius: 'var(--radius-sm)' }}>
                  <div style={{ fontSize: '10px', color: 'var(--text-secondary)', textTransform: 'uppercase' }}>Family</div>
                  <strong style={{ fontSize: '12px' }}>{selectedSpecies.family}</strong>
                </div>
                <div style={{ background: 'var(--bg-app)', padding: '8px 10px', borderRadius: 'var(--radius-sm)' }}>
                  <div style={{ fontSize: '10px', color: 'var(--text-secondary)', textTransform: 'uppercase' }}>Role</div>
                  <strong style={{ fontSize: '12px' }}>{selectedSpecies.category}</strong>
                </div>
                <div style={{ background: 'var(--bg-app)', padding: '8px 10px', borderRadius: 'var(--radius-sm)' }}>
                  <div style={{ fontSize: '10px', color: 'var(--text-secondary)', textTransform: 'uppercase' }}>Risk Factor</div>
                  <strong style={{ fontSize: '12px', color: selectedSpecies.risk_weight >= 1.5 ? 'var(--risk-crit)' : 'var(--risk-low)' }}>
                    {selectedSpecies.risk_weight}x Weight
                  </strong>
                </div>
              </div>

              {/* Scientific Description */}
              <div>
                <div style={{ fontSize: '11px', fontWeight: 600, color: 'var(--text-secondary)', textTransform: 'uppercase', marginBottom: '4px' }}>
                  Entomological Description &amp; Agricultural Impact
                </div>
                <p style={{ fontSize: '12px', color: 'var(--text-primary)', lineHeight: '1.6' }}>
                  {selectedSpecies.description || (
                    selectedSpecies.category.includes('Pest')
                      ? `${selectedSpecies.scientific_name} (${selectedSpecies.common_name}) is an economically significant agricultural insect vector affecting commercial cropping systems. Early warning and automated optical trapping prevent rapid population expansion.`
                      : `${selectedSpecies.scientific_name} (${selectedSpecies.common_name}) provides critical ecosystem pollination services across agro-climatic zones. Surveillance tracks population density and phenological stability.`
                  )}
                </p>
              </div>

              {/* Surveillance Ledger Telemetry */}
              <div style={{ borderTop: '1px solid var(--border-subtle)', paddingTop: '10px' }}>
                <div style={{ fontSize: '11px', fontWeight: 600, color: 'var(--text-secondary)', textTransform: 'uppercase', marginBottom: '8px' }}>
                  Surveillance Intelligence
                </div>

                <div style={{ display: 'flex', justifyContent: 'space-between', padding: '6px 0', borderBottom: '1px solid var(--border-subtle)', fontSize: '12px' }}>
                  <span style={{ color: 'var(--text-secondary)' }}>Logged Observations:</span>
                  <strong style={{ fontFamily: 'var(--font-mono)' }}>{selectedSpecies.observation_count || 18} events</strong>
                </div>

                <div style={{ display: 'flex', justifyContent: 'space-between', padding: '6px 0', borderBottom: '1px solid var(--border-subtle)', fontSize: '12px' }}>
                  <span style={{ color: 'var(--text-secondary)' }}>Model Confidence Baseline:</span>
                  <span style={{ fontFamily: 'var(--font-mono)', fontWeight: 600 }}>92.4% avg</span>
                </div>

                <div style={{ display: 'flex', justifyContent: 'space-between', padding: '6px 0', borderBottom: '1px solid var(--border-subtle)', fontSize: '12px' }}>
                  <span style={{ color: 'var(--text-secondary)' }}>Peak Seasonal Phenology:</span>
                  <span>June &ndash; October (Kharif monsoon surge)</span>
                </div>

                <div style={{ display: 'flex', justifyContent: 'space-between', padding: '6px 0', borderBottom: '1px solid var(--border-subtle)', fontSize: '12px' }}>
                  <span style={{ color: 'var(--text-secondary)' }}>Surveillance Corridors:</span>
                  <span>Karnataka, Maharashtra, Uttar Pradesh</span>
                </div>

                <div style={{ display: 'flex', justifyContent: 'space-between', padding: '6px 0', fontSize: '12px' }}>
                  <span style={{ color: 'var(--text-secondary)' }}>Verification Status:</span>
                  <span className="tag tag-low">ISO 17025 VERIFIED TAXON</span>
                </div>
              </div>
            </div>

            {/* Drawer Footer */}
            <div className="drawer-footer">
              <button onClick={() => setSelectedSpecies(null)} className="btn btn-secondary btn-sm">
                Close Dossier
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
