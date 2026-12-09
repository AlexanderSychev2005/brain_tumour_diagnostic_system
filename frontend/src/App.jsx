import { useState, useRef, useEffect } from 'react';
import './index.css';
import MeshViewer from './MeshViewer';

// The backend on the machine that serves this page; set VITE_API_URL to point elsewhere (e.g. from a headset).
const API = import.meta.env.VITE_API_URL || `http://${window.location.hostname}:8000`;

function App() {
  const [theme, setTheme] = useState(localStorage.getItem('theme') || 'light');
  const [activeTab, setActiveTab] = useState('2d'); // '2d' or '3d'
  
  // ==============================
  // 2D State
  // ==============================
  const [file2d, setFile2d] = useState(null);
  const [previewSrc2d, setPreviewSrc2d] = useState(null);
  const [loading2d, setLoading2d] = useState(false);
  const [results2d, setResults2d] = useState(null);
  const [showMask2d, setShowMask2d] = useState(false);
  const fileInputRef2d = useRef(null);

  // ==============================
  // 3D State
  // ==============================
  const [files3d, setFiles3d] = useState([]);
  const [loading3d, setLoading3d] = useState(false);
  const [results3d, setResults3d] = useState(null);
  const [zSlice, setZSlice] = useState(75);
  const [layer3d, setLayer3d] = useState('mask'); // 'mask' | 'uncertainty' | 'raw'
  const [view3d, setView3d] = useState('slices'); // 'slices' | 'model'
  const [tta, setTta] = useState(1);
  const [meshLayers, setMeshLayers] = useState({ brain: true, wt: true, tc: true, et: true });
  const [meshUncertainty, setMeshUncertainty] = useState(false);
  const [zoomLevel, setZoomLevel] = useState(1);
  const fileInputRef3d = useRef(null);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    localStorage.setItem('theme', theme);
  }, [theme]);

  const toggleTheme = () => {
    setTheme(prev => prev === 'dark' ? 'light' : 'dark');
  };

  // ==============================
  // 2D Logic
  // ==============================
  const handleFileChange2d = (e) => {
    if (e.target.files && e.target.files.length > 0) {
      const selected = e.target.files[0];
      if (!selected.type.startsWith('image/')) return;
      setFile2d(selected);
      setResults2d(null);
      setShowMask2d(false);
      
      const reader = new FileReader();
      reader.onload = (ev) => setPreviewSrc2d(ev.target.result);
      reader.readAsDataURL(selected);
    }
  };

  const handleReset2d = () => {
    setFile2d(null);
    setPreviewSrc2d(null);
    setResults2d(null);
    setShowMask2d(false);
    if (fileInputRef2d.current) fileInputRef2d.current.value = "";
  };

  const handleAnalyze2d = async () => {
    if (!file2d) return;
    setLoading2d(true);
    setResults2d(null);
    const formData = new FormData();
    formData.append("file", file2d);
    try {
      const response = await fetch(`${API}/predict/2d`, {
        method: "POST", body: formData
      });
      if (!response.ok) throw new Error("API Error");
      const data = await response.json();
      setResults2d(data);
      if (data.overlay_base64) setShowMask2d(true);
    } catch (error) {
      console.error(error);
      alert("Error analyzing image.");
    } finally {
      setLoading2d(false);
    }
  };

  const currentImage2d = (showMask2d && results2d?.overlay_base64) 
    ? results2d.overlay_base64 
    : (results2d?.image_base64 || previewSrc2d);

  // ==============================
  // 3D Logic
  // ==============================
  const handleFileChange3d = (e) => {
    if (e.target.files && e.target.files.length > 0) {
      setFiles3d(Array.from(e.target.files));
      setResults3d(null);
    }
  };

  const handleReset3d = () => {
    setFiles3d([]);
    setResults3d(null);
    setZSlice(75);
    setView3d('slices');
    setLayer3d('mask');
    if (fileInputRef3d.current) fileInputRef3d.current.value = "";
  };

  const handleAnalyze3d = async () => {
    if (files3d.length === 0) return;
    setLoading3d(true);
    setResults3d(null);
    const formData = new FormData();
    files3d.forEach(f => formData.append("files", f));
    try {
      const response = await fetch(`${API}/predict/3d?tta=${tta}`, {
        method: "POST", body: formData
      });
      if (!response.ok) throw new Error((await response.json().catch(() => ({}))).detail || "API Error");
      const data = await response.json();
      setResults3d(data);
      setZSlice(Math.floor(data.z_dim / 2));
    } catch (error) {
      console.error(error);
      alert(`Error analyzing files: ${error.message}`);
    } finally {
      setLoading3d(false);
    }
  };

  const slicesByLayer = { mask: results3d?.slices, uncertainty: results3d?.unc_slices, raw: results3d?.raw_slices };
  const currentImage3d = results3d ? slicesByLayer[layer3d][zSlice] : null;

  return (
    <>
      <header className="header">
        <div className="logo-container">
          <img src="/logo.jpg" alt="St. Bonaventure Logo" className="logo" />
          <div style={{flexGrow: 1}}>
            <h1>ST. BONAVENTURE HOSPITAL</h1>
            <p className="subtitle">Neurology Department • AI Diagnostic Platform</p>
          </div>
          
          <div className="tabs-container">
             <button 
                className={`tab-btn ${activeTab === '2d' ? 'active' : ''}`}
                onClick={() => setActiveTab('2d')}
             >
                2D DIAGNOSTICS
             </button>
             <button 
                className={`tab-btn ${activeTab === '3d' ? 'active' : ''}`}
                onClick={() => setActiveTab('3d')}
             >
                3D SEGMENTATION
             </button>
          </div>

          <button className="theme-toggle" onClick={toggleTheme} aria-label="Toggle Dark Mode">
            <span>{theme === 'dark' ? '☀️' : '🌙'}</span>
          </button>
        </div>
      </header>

      {/* 2D WORKSTATION */}
      {activeTab === '2d' && (
        <main className="workstation-layout animate-fade">
          <div className="viewport-section">
            <div className="viewport-header" style={{flexDirection: 'column', alignItems: 'stretch', gap: '1rem', marginBottom: '1rem'}}>
              <div style={{display: 'flex', justifyContent: 'space-between', width: '100%'}}>
                  <h3>2D MRI SCAN VIEWER</h3>
                  {results2d?.overlay_base64 && (
                    <div className="mask-toggle-container">
                      <span className="switch-label">TUMOR MASK</span>
                      <label className="switch">
                        <input type="checkbox" checked={showMask2d} onChange={(e) => setShowMask2d(e.target.checked)} />
                        <span className="slider round"></span>
                      </label>
                    </div>
                  )}
              </div>
            </div>
            
            <div className="viewport-frame">
              {!previewSrc2d && !loading2d && (
                <div className="viewport-empty">
                  <span>AWAITING SCAN UPLOAD</span>
                </div>
              )}
              
              {currentImage2d && (
                <div style={{width: '100%', height: '100%', overflow: 'hidden', display: 'flex', justifyContent: 'center', alignItems: 'center'}}>
                  <img 
                    id="image-preview" 
                    src={currentImage2d} 
                    alt="MRI Scan" 
                  />
                </div>
              )}

              {loading2d && (
                <div className="loader">
                  <div className="spinner"></div>
                  <p>AI Neural Network Processing...</p>
                </div>
              )}
            </div>
          </div>

          <div className="control-panel">
            <div className="panel-section">
              <h2>IMAGE ACQUISITION</h2>
              <div className="upload-controls">
                <button className="btn secondary" onClick={() => fileInputRef2d.current?.click()}>
                  Select MRI Scan
                </button>
                <input 
                  type="file" 
                  ref={fileInputRef2d} 
                  accept="image/jpeg, image/png, image/jpg" 
                  onChange={handleFileChange2d}
                  hidden 
                />
                
                {file2d && (
                  <div className="selected-files-list">
                      <h4 style={{fontSize: '0.8rem', color: 'var(--text-muted)', marginBottom: '0.5rem'}}>Selected File:</h4>
                      <ul style={{listStyle: 'none', fontSize: '0.8rem', color: 'var(--text-main)', marginBottom: '1rem'}}>
                          <li>✓ {file2d.name}</li>
                      </ul>
                  </div>
                )}

                {!results2d && (
                  <button 
                    className="btn primary" 
                    disabled={!file2d || loading2d} 
                    onClick={handleAnalyze2d}
                  >
                    Run 2D Diagnostics
                  </button>
                )}
                {file2d && !loading2d && (
                  <button className="btn secondary" onClick={handleReset2d}>
                    Clear Session
                  </button>
                )}
              </div>
            </div>

            <div className="panel-section results-section">
              <h2>DIAGNOSTIC REPORT</h2>
              
              {!results2d && !loading2d && (
                <div className="empty-state">
                  No data available.
                </div>
              )}

              {results2d && (
                <div className="results-content">
                  <div className="primary-diagnosis">
                    <h3>PRIMARY FINDING</h3>
                    <div className={`diagnosis-badge ${results2d.prediction.toLowerCase() === 'notumor' ? 'healthy' : 'tumor'}`}>
                      {results2d.prediction.toLowerCase() === 'notumor' ? 'Healthy (No Tumor)' : results2d.prediction.toUpperCase()}
                    </div>
                  </div>

                  <div className="confidence-meters">
                    <h3>CONFIDENCE METRICS</h3>
                    {['notumor', 'meningioma', 'glioma', 'pituitary'].map(cls => {
                      const prob = results2d.probabilities[cls];
                      const percentage = prob ? (prob * 100).toFixed(1) + "%" : "0%";
                      const label = cls.toLowerCase() === 'notumor' ? 'Healthy (No Tumor)' : cls.charAt(0).toUpperCase() + cls.slice(1);
                      return (
                        <div className="meter-group" key={cls}>
                          <div className="meter-label">
                            <span>{label}</span> 
                            <span>{percentage}</span>
                          </div>
                          <div className="meter-track">
                            <div className="meter-fill" style={{ width: percentage }}></div>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}
            </div>
            <div style={{minHeight: '4rem', flexShrink: 0}}></div>
          </div>
        </main>
      )}

      {/* 3D WORKSTATION */}
      {activeTab === '3d' && (
        <main className="workstation-layout animate-fade">
          <div className="viewport-section">
            <div className="viewport-header" style={{flexDirection: 'column', alignItems: 'stretch', gap: '1rem', marginBottom: '1rem'}}>
              <div style={{display: 'flex', justifyContent: 'space-between', width: '100%'}}>
                  <h3>{view3d === 'slices' ? '3D MRI VIEWER (AXIAL PLANE)' : '3D TUMOR MODEL'}</h3>
                  {results3d && (
                    <div style={{display: 'flex', gap: '0.5rem'}}>
                      {[['slices', 'Slices'], ['model', '3D / VR']].map(([id, label]) => (
                        <button key={id} className={`btn toggle-btn ${view3d === id ? 'active' : ''}`}
                                onClick={() => setView3d(id)}>{label}</button>
                      ))}
                    </div>
                  )}
              </div>

              {results3d && view3d === 'slices' && (
                <div style={{display: 'flex', gap: '0.5rem'}}>
                  {[['mask', 'Tumor mask'], ['uncertainty', 'Uncertainty'], ['raw', 'MRI only']].map(([id, label]) => (
                    <button key={id} className={`btn toggle-btn ${layer3d === id ? 'active' : ''}`}
                            onClick={() => setLayer3d(id)}>{label}</button>
                  ))}
                </div>
              )}

              {results3d && view3d === 'model' && (
                <div style={{display: 'flex', gap: '0.5rem', flexWrap: 'wrap'}}>
                  {[['brain', 'Brain'], ['wt', 'Whole tumor'], ['tc', 'Tumor core'], ['et', 'Enhancing']]
                    .filter(([id]) => results3d.meshes[id])
                    .map(([id, label]) => (
                      <button key={id} className={`btn toggle-btn ${meshLayers[id] ? 'active' : ''}`}
                              onClick={() => setMeshLayers(prev => ({ ...prev, [id]: !prev[id] }))}>{label}</button>
                  ))}
                  <button className={`btn toggle-btn ${meshUncertainty ? 'active' : ''}`}
                          onClick={() => setMeshUncertainty(prev => !prev)}
                          title="Colour = how fuzzy the boundary is: dark where the models agree on a sharp edge, bright where a wide band is uncertain">
                    Boundary uncertainty
                  </button>
                </div>
              )}

              {results3d && view3d === 'slices' && (
                <div className="slice-slider-container" style={{marginTop: 0}}>
                  <span>Slice Z: {zSlice} / {results3d.z_dim - 1}</span>
                  <input 
                    type="range" 
                    className="slice-slider"
                    min="0" 
                    max={results3d.z_dim - 1} 
                    value={zSlice} 
                    onChange={(e) => setZSlice(parseInt(e.target.value))} 
                  />
                </div>
              )}
            </div>
            
            <div 
              className="viewport-frame" 
              onWheel={(e) => {
                  if (!results3d || view3d !== 'slices') return;
                  if (e.shiftKey) {
                    const zoomDelta = e.deltaY > 0 ? -0.1 : 0.1;
                    setZoomLevel(prev => Math.max(1, Math.min(prev + zoomDelta, 5)));
                  } else {
                    const direction = e.deltaY > 0 ? 1 : -1;
                    let nextSlice = zSlice + direction;
                    if (nextSlice < 0) nextSlice = 0;
                    if (nextSlice >= results3d.z_dim) nextSlice = results3d.z_dim - 1;
                    setZSlice(nextSlice);
                  }
              }}
            >
              <div style={{position: 'absolute', top: 10, left: 10, color: 'var(--text-muted)', fontSize: '0.8rem', zIndex: 10}}>
                {view3d === 'slices' ? 'Hold Shift + Scroll to Zoom' : 'Drag to rotate, scroll to zoom. VR button: needs a WebXR headset or emulator.'}
              </div>
              {files3d.length === 0 && !loading3d && (
                <div className="viewport-empty">
                  <span>AWAITING 3D SCAN UPLOAD</span>
                </div>
              )}
              
              {files3d.length > 0 && !loading3d && !results3d && (
                <div className="viewport-empty">
                  <span>{files3d.length} FILES LOADED. READY FOR DIAGNOSTICS.</span>
                </div>
              )}
              
              {results3d && view3d === 'model' && (
                <MeshViewer meshes={results3d.meshes} visible={meshLayers} byUncertainty={meshUncertainty} />
              )}

              {currentImage3d && view3d === 'slices' && (
                <div style={{width: '100%', height: '100%', overflow: 'hidden', display: 'flex', justifyContent: 'center', alignItems: 'center'}}>
                  <img 
                    id="image-preview" 
                    src={currentImage3d} 
                    alt="MRI Slice" 
                    style={{
                      transform: `scale(${zoomLevel})`, 
                      transition: 'transform 0.1s ease-out',
                      cursor: 'grab'
                    }} 
                  />
                </div>
              )}

              {loading3d && (
                <div className="loader">
                  <div className="spinner"></div>
                  <p>3D Neural Network Processing...</p>
                  <p style={{fontSize: '0.7rem', color: '#009CA6'}}>This may take a minute</p>
                </div>
              )}
            </div>
          </div>

          <div className="control-panel">
            <div className="panel-section">
              <h2>DATA ACQUISITION</h2>
              <div className="upload-controls">
                <button className="btn secondary" onClick={() => fileInputRef3d.current?.click()}>
                  Select MRI Sequences (4)
                </button>
                <input 
                  type="file" 
                  multiple
                  ref={fileInputRef3d} 
                  accept=".nii.gz, .nii" 
                  onChange={handleFileChange3d}
                  hidden 
                />
                
                {files3d.length > 0 && (
                  <div className="selected-files-list">
                      <h4 style={{fontSize: '0.8rem', color: 'var(--text-muted)', marginBottom: '0.5rem'}}>Selected Files:</h4>
                      <ul style={{listStyle: 'none', fontSize: '0.8rem', color: 'var(--text-main)', marginBottom: '1rem'}}>
                          {files3d.map((f, i) => (
                              <li key={i}>✓ {f.name}</li>
                          ))}
                      </ul>
                  </div>
                )}

                {!results3d && (
                  <label style={{display: 'block', fontSize: '0.8rem', color: 'var(--text-muted)', marginBottom: '0.5rem'}}>
                    Uncertainty estimate (mirrored passes)
                    <select value={tta} onChange={(e) => setTta(Number(e.target.value))} disabled={loading3d}
                            style={{width: '100%', marginTop: '0.25rem', padding: '0.4rem'}}>
                      <option value={1}>Fast: 1 pass</option>
                      <option value={4}>Standard: 4 passes</option>
                      <option value={8}>Detailed: 8 passes (slowest)</option>
                    </select>
                  </label>
                )}

                {!results3d && (
                  <button
                    className="btn primary"
                    disabled={files3d.length === 0 || loading3d}
                    onClick={handleAnalyze3d}
                  >
                    Run 3D Segmentation
                  </button>
                )}
                {files3d.length > 0 && !loading3d && (
                  <button className="btn secondary" onClick={handleReset3d}>
                    Clear Session
                  </button>
                )}
              </div>
            </div>

            <div className="panel-section results-section">
              <h2>DIAGNOSTIC REPORT</h2>
              
              {!results3d && !loading3d && (
                <div className="empty-state">
                  No volumetric data analyzed yet.
                </div>
              )}

              {results3d && (
                <div className="results-content">
                  <div className="primary-diagnosis" style={{marginBottom: '1rem'}}>
                    <h3>TISSUE CLASSIFICATION</h3>
                    <div className={`diagnosis-badge ${results3d.tumor_detected ? 'tumor' : 'healthy'}`}>
                      {results3d.tumor_detected ? 'TUMOR DETECTED' : 'NO TUMOR FOUND'}
                    </div>
                  </div>

                  <div style={{fontSize: '0.85rem', marginBottom: '1.5rem', lineHeight: 1.6}}>
                    <h3 style={{fontSize: '0.8rem', color: 'var(--text-muted)', marginBottom: '0.5rem'}}>PREDICTED VOLUME</h3>
                    Whole tumor {results3d.volumes_ml.wt.toFixed(1)} mL · core {results3d.volumes_ml.tc.toFixed(1)} mL · enhancing {results3d.volumes_ml.et.toFixed(1)} mL
                    {results3d.mean_uncertainty !== null && (
                      <div style={{color: 'var(--text-muted)'}}>
                        Mean uncertainty inside the tumor: {results3d.mean_uncertainty.toFixed(2)} (0 sure, 1 coin flip), {results3d.passes} pass{results3d.passes > 1 ? 'es' : ''}
                      </div>
                    )}
                    <div style={{color: 'var(--text-muted)'}}>Research prototype, not a medical device.</div>
                  </div>

                  <div className="legend-section">
                      <h3 style={{fontSize: '0.8rem', color: 'var(--text-muted)', marginBottom: '1rem'}}>COLOR LEGEND</h3>
                      
                      <div style={{display: 'flex', alignItems: 'center', gap: '10px', marginBottom: '8px'}}>
                          <div style={{width: '20px', height: '20px', backgroundColor: 'red', borderRadius: '4px'}}></div>
                          <span style={{fontSize: '0.9rem', fontWeight: 600}}>Tumor Core (TC)</span>
                      </div>
                      <p style={{fontSize: '0.75rem', color: 'var(--text-muted)', marginBottom: '1rem', marginLeft: '30px'}}>Enhancing, non-enhancing and cystic tumor (everything except edema).</p>
                      
                      <div style={{display: 'flex', alignItems: 'center', gap: '10px', marginBottom: '8px'}}>
                          <div style={{width: '20px', height: '20px', backgroundColor: 'green', borderRadius: '4px'}}></div>
                          <span style={{fontSize: '0.9rem', fontWeight: 600}}>Whole Tumor (WT)</span>
                      </div>
                      <p style={{fontSize: '0.75rem', color: 'var(--text-muted)', marginBottom: '1rem', marginLeft: '30px'}}>Tumor core plus the surrounding peritumoral edema.</p>
                      
                      <div style={{display: 'flex', alignItems: 'center', gap: '10px', marginBottom: '8px'}}>
                          <div style={{width: '20px', height: '20px', backgroundColor: '#0064ff', borderRadius: '4px'}}></div>
                          <span style={{fontSize: '0.9rem', fontWeight: 600}}>Enhancing Tumor (ET)</span>
                      </div>
                      <p style={{fontSize: '0.75rem', color: 'var(--text-muted)', marginBottom: '1rem', marginLeft: '30px'}}>Active, contrast-enhancing tumor regions. The regions are nested: blue inside red inside green.</p>

                      <h3 style={{fontSize: '0.8rem', color: 'var(--text-muted)', marginBottom: '0.5rem'}}>UNCERTAINTY</h3>
                      <div style={{height: '12px', borderRadius: '4px', background: 'linear-gradient(90deg, #000004, #781c6d, #ed6925, #fcffa4)'}}></div>
                      <div style={{display: 'flex', justifyContent: 'space-between', fontSize: '0.7rem', color: 'var(--text-muted)'}}>
                        <span>sure</span><span>unsure</span>
                      </div>
                  </div>
                </div>
              )}
            </div>
            <div style={{minHeight: '4rem', flexShrink: 0}}></div>
          </div>
        </main>
      )}
    </>
  );
}

export default App;
