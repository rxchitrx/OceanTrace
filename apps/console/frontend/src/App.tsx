import { useEffect, useMemo, useState } from 'react';
import { MaritimeMap } from './components/MaritimeMap';
import {
  AttributionResponse,
  CaseSummary,
  InspectorTab,
  LayerVisibility,
  SarViewMode,
} from './types';

function formatDist(km: number): string {
  if (km < 1) return `${Math.round(km * 1000)} m`;
  return `${km.toFixed(2)} km`;
}

function formatUtc(value: string): string {
  const d = new Date(value);
  if (Number.isNaN(d.getTime())) return value;
  return `${d.toLocaleString('en-GB', {
    day: '2-digit',
    month: 'short',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
    timeZone: 'UTC',
  })} UTC`;
}

export default function App() {
  const [cases, setCases] = useState<CaseSummary[]>([]);
  const [selectedCase, setSelectedCase] = useState<string>('Case6_HairpinTurn_palsar_3037');
  const [tGapInput, setTGapInput] = useState<number>(15);
  const [tGapQuery, setTGapQuery] = useState<number>(15);
  const [threshInput, setThreshInput] = useState<number>(0.5);
  const [threshQuery, setThreshQuery] = useState<number>(0.5);

  const [data, setData] = useState<AttributionResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  const [selectedMmsi, setSelectedMmsi] = useState<number | null>(null);
  const [mmsiFilter, setMmsiFilter] = useState<string>('');
  const [tab, setTab] = useState<InspectorTab>('attribution');
  const [sarView, setSarView] = useState<SarViewMode>('overlay');
  const [timeStep, setTimeStep] = useState<number>(44);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [recenterNonce, setRecenterNonce] = useState<number>(0);
  const [fullSceneZoomNonce, setFullSceneZoomNonce] = useState<number>(0);

  const [layers, setLayers] = useState<LayerVisibility>({
    fullScene: true,
    sarPatch: true,
    slickMask: true,
    corridor: true,
    groundTruth: true,
    hermite: true,
    linear: true,
    distractors: true,
  });

  useEffect(() => {
    fetch('/api/cases')
      .then((r) => r.json())
      .then((res) => {
        if (Array.isArray(res.cases) && res.cases.length > 0) {
          setCases(res.cases);
          setSelectedCase(res.cases[0].name);
        }
      })
      .catch((err) => setError(err.message));
  }, []);

  useEffect(() => {
    const id = window.setTimeout(() => setTGapQuery(tGapInput), 160);
    return () => window.clearTimeout(id);
  }, [tGapInput]);

  useEffect(() => {
    const id = window.setTimeout(() => setThreshQuery(threshInput), 160);
    return () => window.clearTimeout(id);
  }, [threshInput]);

  useEffect(() => {
    if (!selectedCase) return;
    let cancelled = false;
    setLoading(true);
    setError(null);

    const qs = new URLSearchParams({
      case_name: selectedCase,
      t_gap: String(tGapQuery),
      mask_thresh: threshQuery.toFixed(2),
    });

    fetch(`/api/attribution?${qs.toString()}`)
      .then(async (r) => {
        const json = await r.json();
        if (!r.ok) throw new Error(json.error || `HTTP ${r.status}`);
        return json as AttributionResponse;
      })
      .then((res) => {
        if (cancelled) return;
        setData(res);
        setSelectedMmsi((prev) =>
          prev && res.vessels.some((v) => v.mmsi === prev) ? prev : (res.vessels[0]?.mmsi ?? null)
        );
        setLoading(false);
      })
      .catch((err) => {
        if (cancelled) return;
        setError(err.message);
        setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [selectedCase, tGapQuery, threshQuery]);

  useEffect(() => {
    if (!isPlaying) return;
    const id = window.setInterval(() => {
      setTimeStep((prev) => {
        if (prev >= 44) {
          setIsPlaying(false);
          return 44;
        }
        return prev + 1;
      });
    }, 180);
    return () => window.clearInterval(id);
  }, [isPlaying]);

  const toggleLayer = (key: keyof LayerVisibility) => {
    setLayers((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  const filteredVessels = useMemo(() => {
    if (!data) return [];
    const q = mmsiFilter.trim();
    if (!q) return data.vessels.slice(0, 20);
    return data.vessels.filter((v) => String(v.mmsi).includes(q)).slice(0, 20);
  }, [data, mmsiFilter]);

  const selectedVessel = useMemo(() => {
    if (!data) return null;
    return data.vessels.find((v) => v.mmsi === selectedMmsi) || data.vessels[0] || null;
  }, [data, selectedMmsi]);

  const tPre = data?.params.t_pre ?? 30 - tGapInput;
  const phase = timeStep < tPre ? 'pre' : timeStep < 30 ? 'blackout' : 'post';

  const sarSrc = data
    ? sarView === 'raw'
      ? data.slick.raw_png_b64
      : sarView === 'heatmap'
        ? data.slick.heatmap_png_b64
        : data.slick.overlay_png_b64
    : null;

  const maxAde = selectedVessel
    ? Math.max(selectedVessel.ade_m_v4, selectedVessel.ade_m_hermite, selectedVessel.ade_m_linear, 10)
    : 100;

  const maxDistKm = selectedVessel
    ? Math.max(selectedVessel.dist_km_v4, selectedVessel.dist_km_hermite, selectedVessel.dist_km_linear, 0.05)
    : 1;

  return (
    <div className="shell">
      {/* Compact Top Bar */}
      <header className="header">
        <div className="header-left">
          <div className="wordmark">
            <span className={`status-dot ${loading ? 'busy' : ''}`} />
            OceanTrace
          </div>

          <nav className="case-tabs" aria-label="Incident cases">
            {cases.map((c) => (
              <button
                key={c.name}
                className={`case-tab ${selectedCase === c.name ? 'active' : ''}`}
                onClick={() => {
                  setSelectedCase(c.name);
                  setSelectedMmsi(null);
                  setMmsiFilter('');
                  setIsPlaying(false);
                  setTimeStep(44);
                }}
              >
                {c.short_title}
              </button>
            ))}
          </nav>
        </div>

        <div className="header-right">
          <label className="inline-param">
            <span>Blackout</span>
            <input
              type="range"
              min={8}
              max={20}
              step={1}
              value={tGapInput}
              onChange={(e) => setTGapInput(Number(e.target.value))}
            />
            <strong>{tGapInput}m</strong>
          </label>

          <button className="btn-ghost" onClick={() => setFullSceneZoomNonce((n) => n + 1)}>
            Full Scene
          </button>
          <button className="btn-ghost" onClick={() => setRecenterNonce((n) => n + 1)}>
            Focus Patch
          </button>
        </div>
      </header>

      {/* Map-Dominant 2-Column Workspace */}
      <div className="body-grid">
        <section className="map-pane">
          <div className="map-wrap">
            <MaritimeMap
              data={data}
              selectedMmsi={selectedMmsi}
              onSelectMmsi={setSelectedMmsi}
              layers={layers}
              timeStep={timeStep}
              recenterNonce={recenterNonce}
              fullSceneZoomNonce={fullSceneZoomNonce}
            />

            {/* Minimal Layer Toggle Bar */}
            <div className="map-layer-bar">
              <button className={`layer-chip ${layers.fullScene ? 'on' : ''}`} onClick={() => toggleLayer('fullScene')}>
                <span className="dot" style={{ background: '#94a3b8' }} /> Satellite Scene
              </button>
              <button className={`layer-chip ${layers.sarPatch ? 'on' : ''}`} onClick={() => toggleLayer('sarPatch')}>
                <span className="dot" style={{ background: '#e2e8f0' }} /> Patch
              </button>
              <button className={`layer-chip ${layers.slickMask ? 'on' : ''}`} onClick={() => toggleLayer('slickMask')}>
                <span className="dot" style={{ background: '#ff6b35' }} /> Orange Slick
              </button>
              <button className={`layer-chip ${layers.corridor ? 'on' : ''}`} onClick={() => toggleLayer('corridor')}>
                <span className="dot" style={{ background: '#10b981' }} /> Corridor
              </button>
              <button className={`layer-chip ${layers.groundTruth ? 'on' : ''}`} onClick={() => toggleLayer('groundTruth')}>
                <span className="dot" style={{ background: '#f59e0b' }} /> Truth
              </button>
              <button className={`layer-chip ${layers.hermite ? 'on' : ''}`} onClick={() => toggleLayer('hermite')}>
                <span className="dot" style={{ background: '#a78bfa' }} /> Hermite
              </button>
              <button className={`layer-chip ${layers.linear ? 'on' : ''}`} onClick={() => toggleLayer('linear')}>
                <span className="dot" style={{ background: '#94a3b8' }} /> Linear
              </button>
              <button className={`layer-chip ${layers.distractors ? 'on' : ''}`} onClick={() => toggleLayer('distractors')}>
                <span className="dot" style={{ background: '#475569' }} /> Ships
              </button>
            </div>
          </div>

          {/* Single-Row Playback Timeline */}
          <div className="timeline-bar">
            <button
              className="play-toggle"
              onClick={() => {
                if (timeStep >= 44) setTimeStep(0);
                setIsPlaying((p) => !p);
              }}
            >
              {isPlaying ? 'Pause' : 'Play'}
            </button>

            <span className="time-readout">t = {String(timeStep).padStart(2, '0')} / 44m</span>

            <input
              type="range"
              min={0}
              max={44}
              step={1}
              value={timeStep}
              onChange={(e) => {
                setIsPlaying(false);
                setTimeStep(Number(e.target.value));
              }}
            />

            <span className={`phase-label ${phase === 'blackout' ? 'blackout' : ''}`}>
              {phase === 'pre'
                ? 'AIS OBSERVED'
                : phase === 'blackout'
                  ? 'AIS BLACKOUT'
                  : 'AIS REACQUIRED'}
            </span>
          </div>
        </section>

        {/* Clean 3-Tab Right Inspector */}
        <aside className="inspector">
          <div className="inspector-tabs">
            <button
              className={`inspector-tab ${tab === 'attribution' ? 'active' : ''}`}
              onClick={() => setTab('attribution')}
            >
              Attribution
            </button>
            <button
              className={`inspector-tab ${tab === 'benchmarks' ? 'active' : ''}`}
              onClick={() => setTab('benchmarks')}
            >
              Benchmarks
            </button>
            <button
              className={`inspector-tab ${tab === 'sar' ? 'active' : ''}`}
              onClick={() => setTab('sar')}
            >
              SAR Mask
            </button>
          </div>

          <div className="inspector-body">
            {error && <div className="error-box">{error}</div>}

            {data && (
              <div className="case-header">
                <h2>{data.case.title}</h2>
                <p>{data.case.subtitle}</p>
                <div className="case-meta-line">
                  {data.case.split} · {data.case.scene} · {formatUtc(data.case.acq_utc)}
                </div>
              </div>
            )}

            {tab === 'attribution' && data && (
              <>
                <div className="stat-row">
                  <div className="stat-card">
                    <div className="stat-label">v4 Rank</div>
                    <div className="stat-val good">
                      #{data.summary.target_rank_v4}/{data.summary.num_candidates}
                    </div>
                  </div>
                  <div className="stat-card">
                    <div className="stat-label">Mahalanobis</div>
                    <div className="stat-val">{data.summary.target_mahal_v4.toFixed(2)}</div>
                  </div>
                  <div className="stat-card">
                    <div className="stat-label">Turn Angle</div>
                    <div className="stat-val">{data.summary.target_turn_deg.toFixed(0)}°</div>
                  </div>
                </div>

                {data.summary.num_candidates > 10 && (
                  <input
                    type="text"
                    className="search-box"
                    placeholder="Filter MMSI..."
                    value={mmsiFilter}
                    onChange={(e) => setMmsiFilter(e.target.value)}
                  />
                )}

                <div className="vessel-list">
                  {filteredVessels.map((v) => (
                    <button
                      key={v.mmsi}
                      className={`vessel-item ${selectedVessel?.mmsi === v.mmsi ? 'selected' : ''}`}
                      onClick={() => setSelectedMmsi(v.mmsi)}
                    >
                      <span className="v-rank">#{v.rank}</span>
                      <span className="v-main">
                        <span className="v-mmsi">
                          {v.mmsi}
                          {v.is_target && <span className="culprit-pill">SIM TARGET</span>}
                        </span>
                        <span className="v-sub">
                          d_M {v.mahal_v4.toFixed(2)} · {formatDist(v.dist_km_v4)} · {v.turn_deg.toFixed(0)}° turn
                        </span>
                      </span>
                      <span className="v-prob">{(v.attribution_prob * 100).toFixed(1)}%</span>
                    </button>
                  ))}
                </div>

                {selectedVessel && (
                  <div className="bench-card">
                    <div className="bench-title">Estimated Origin / CPA · MMSI {selectedVessel.mmsi}</div>
                    <div className="case-meta-line" style={{ marginTop: 0 }}>
                      Release pt: {selectedVessel.cpa_slick[0].toFixed(4)}°N, {Math.abs(selectedVessel.cpa_slick[1]).toFixed(4)}°W
                    </div>
                    <div className="case-meta-line" style={{ marginTop: 0 }}>
                      Timing: t={selectedVessel.cpa_t_min}m (
                      {selectedVessel.cpa_rel_sar_min <= 0
                        ? `${Math.abs(selectedVessel.cpa_rel_sar_min).toFixed(0)} min before SAR pass`
                        : `+${selectedVessel.cpa_rel_sar_min.toFixed(0)} min after SAR pass`}
                      ) · Slick axis {data.slick.bearing_deg.toFixed(0)}°
                    </div>
                  </div>
                )}

                <div className="case-meta-line" style={{ marginTop: 2 }}>
                  Unattributed / drift residual: {(data.summary.unattributed_prob * 100).toFixed(1)}%
                </div>
              </>
            )}

            {tab === 'benchmarks' && selectedVessel && (
              <>
                <div className="stat-row">
                  <div className="stat-card">
                    <div className="stat-label">v4 ADE</div>
                    <div className="stat-val good">{Math.round(selectedVessel.ade_m_v4)} m</div>
                  </div>
                  <div className="stat-card">
                    <div className="stat-label">Hermite ADE</div>
                    <div className="stat-val">{Math.round(selectedVessel.ade_m_hermite)} m</div>
                  </div>
                  <div className="stat-card">
                    <div className="stat-label">Linear ADE</div>
                    <div className="stat-val">{Math.round(selectedVessel.ade_m_linear)} m</div>
                  </div>
                </div>

                <div className="bench-card">
                  <div className="bench-title">
                    Blackout Path Error (ADE) · MMSI {selectedVessel.mmsi}
                  </div>

                  <div className="bar-row">
                    <div className="bar-head">
                      <span>GapFillBiLSTMv4</span>
                      <strong style={{ color: '#10b981' }}>
                        {Math.round(selectedVessel.ade_m_v4)} m (max {Math.round(selectedVessel.max_err_m_v4)} m)
                      </strong>
                    </div>
                    <div className="bar-track">
                      <div
                        className="bar-fill"
                        style={{
                          width: `${Math.max(4, (selectedVessel.ade_m_v4 / maxAde) * 100)}%`,
                          background: '#10b981',
                        }}
                      />
                    </div>
                  </div>

                  <div className="bar-row">
                    <div className="bar-head">
                      <span>Cubic Hermite</span>
                      <strong style={{ color: '#a78bfa' }}>
                        {Math.round(selectedVessel.ade_m_hermite)} m (max {Math.round(selectedVessel.max_err_m_hermite)} m)
                      </strong>
                    </div>
                    <div className="bar-track">
                      <div
                        className="bar-fill"
                        style={{
                          width: `${Math.max(4, (selectedVessel.ade_m_hermite / maxAde) * 100)}%`,
                          background: '#a78bfa',
                        }}
                      />
                    </div>
                  </div>

                  <div className="bar-row">
                    <div className="bar-head">
                      <span>Linear Bridge</span>
                      <strong style={{ color: '#94a3b8' }}>
                        {Math.round(selectedVessel.ade_m_linear)} m (max {Math.round(selectedVessel.max_err_m_linear)} m)
                      </strong>
                    </div>
                    <div className="bar-track">
                      <div
                        className="bar-fill"
                        style={{
                          width: `${Math.max(4, (selectedVessel.ade_m_linear / maxAde) * 100)}%`,
                          background: '#94a3b8',
                        }}
                      />
                    </div>
                  </div>
                </div>

                <div className="bench-card">
                  <div className="bench-title">Min Distance to Oil Slick</div>

                  <div className="bar-row">
                    <div className="bar-head">
                      <span>GapFillBiLSTMv4 (Rank #{selectedVessel.rank})</span>
                      <strong>{formatDist(selectedVessel.dist_km_v4)}</strong>
                    </div>
                    <div className="bar-track">
                      <div
                        className="bar-fill"
                        style={{
                          width: `${Math.max(4, (selectedVessel.dist_km_v4 / maxDistKm) * 100)}%`,
                          background: '#10b981',
                        }}
                      />
                    </div>
                  </div>

                  <div className="bar-row">
                    <div className="bar-head">
                      <span>Cubic Hermite (Rank #{selectedVessel.rank_hermite})</span>
                      <strong>{formatDist(selectedVessel.dist_km_hermite)}</strong>
                    </div>
                    <div className="bar-track">
                      <div
                        className="bar-fill"
                        style={{
                          width: `${Math.max(4, (selectedVessel.dist_km_hermite / maxDistKm) * 100)}%`,
                          background: '#a78bfa',
                        }}
                      />
                    </div>
                  </div>

                  <div className="bar-row">
                    <div className="bar-head">
                      <span>Linear Bridge (Rank #{selectedVessel.rank_linear})</span>
                      <strong>{formatDist(selectedVessel.dist_km_linear)}</strong>
                    </div>
                    <div className="bar-track">
                      <div
                        className="bar-fill"
                        style={{
                          width: `${Math.max(4, (selectedVessel.dist_km_linear / maxDistKm) * 100)}%`,
                          background: '#94a3b8',
                        }}
                      />
                    </div>
                  </div>
                </div>
              </>
            )}

            {tab === 'sar' && data && (
              <>
                <div className="seg-row">
                  {(['raw', 'heatmap', 'overlay'] as SarViewMode[]).map((m) => (
                    <button
                      key={m}
                      className={`seg-btn ${sarView === m ? 'active' : ''}`}
                      onClick={() => setSarView(m)}
                    >
                      {m === 'raw' ? 'Raw SAR' : m === 'heatmap' ? 'Prob Map' : 'Slick Mask'}
                    </button>
                  ))}
                </div>

                <div className="sar-frame">
                  {sarSrc && <img src={sarSrc} alt="SAR patch" />}
                </div>

                <div className="bench-card">
                  <div className="bar-head">
                    <span>DeepLabv3+ Threshold</span>
                    <strong>{threshInput.toFixed(2)}</strong>
                  </div>
                  <input
                    type="range"
                    min={0.3}
                    max={0.7}
                    step={0.05}
                    value={threshInput}
                    onChange={(e) => setThreshInput(Number(e.target.value))}
                    style={{ width: '100%', accentColor: '#f43f5e' }}
                  />
                  <div className="case-meta-line" style={{ marginTop: 2 }}>
                    Slick area: {data.slick.area_pct.toFixed(1)}% ({data.slick.pixel_count.toLocaleString()} px)
                  </div>
                  <div className="case-meta-line" style={{ marginTop: 0 }}>
                    WGS84: {data.bbox[0].toFixed(4)}°N–{data.bbox[2].toFixed(4)}°N,{' '}
                    {data.bbox[1].toFixed(4)}°W–{data.bbox[3].toFixed(4)}°W
                  </div>
                </div>
              </>
            )}
          </div>
        </aside>
      </div>
    </div>
  );
}
