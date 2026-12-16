import { useEffect, useRef, useState } from 'react';

const MAX_BYTES = 10 * 1024 * 1024;
const CLASSES = ['Non-Demented', 'Very Mild Demented', 'Mild Demented', 'Moderate Demented'];
const DISCLAIMER = 'Research prototype only. This is not a medical diagnosis.';
const SCORE_LABELS = {
  softmax: 'Softmax class scores',
  sigmoid: 'Sigmoid class scores',
  raw: 'Raw model scores',
};

function fileSize(bytes) {
  return bytes < 1024 * 1024
    ? `${(bytes / 1024).toFixed(1)} KB`
    : `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function scoreLabel(model, index) {
  return model.score_type === 'raw'
    ? Number(model.raw_scores[index]).toPrecision(4)
    : `${Number(model.scores[index]).toFixed(2)}%`;
}

function ModelResult({ name, model, result }) {
  const gradcam = model.gradcam;
  const [opacity, setOpacity] = useState(Math.round((gradcam?.opacity ?? 0.55) * 100));

  return (
    <article className="model-result" aria-labelledby="model-name">
      <header className="model-heading">
        <h4 id="model-name">{name}</h4>
        <p>Predicted class <strong>{model.prediction}</strong></p>
      </header>
      <div className="model-details">
        <div className="score-panel">
          <h5>{SCORE_LABELS[model.score_type] ?? 'Class scores'}</h5>
          <dl>
            {result.classes.map((className, index) => (
              <div className="result-row" key={className}>
                <dt>{className}</dt>
                <dd>{scoreLabel(model, index)}</dd>
              </div>
            ))}
          </dl>
          <p className="analysis-note">Scores are model outputs without clinical calibration.</p>
        </div>
        <div className="xai-panel">
          <h5>Grad-CAM</h5>
          {gradcam?.available ? (
            <p>Explained class <strong>{gradcam.target_class}</strong>. Brighter areas contributed more positive influence.</p>
          ) : (
            <p>Visualization unavailable. {gradcam?.reason}</p>
          )}
          <div className="scan-grid">
            <figure>
              <div className="scan-frame"><img src={result.image.src} alt="Original uploaded MRI" /></div>
              <figcaption>Original MRI</figcaption>
            </figure>
            {gradcam?.available && (
              <>
                <figure>
                  <div className="scan-frame"><img src={gradcam.heatmap} alt={`${name} Grad-CAM heatmap`} /></div>
                  <figcaption>Heatmap</figcaption>
                </figure>
                <figure>
                  <div className="scan-frame">
                    <img src={result.image.src} alt="" />
                    <img className="scan-layer" src={gradcam.heatmap}
                      alt={`${name} Grad-CAM overlay`} style={{ opacity: opacity / 100 }} />
                  </div>
                  <figcaption>Overlay</figcaption>
                </figure>
              </>
            )}
          </div>
          {gradcam?.available && (
            <div className="opacity-control">
              <label htmlFor="overlay-opacity">Overlay opacity</label>
              <input id="overlay-opacity" type="range" min="0" max="100" value={opacity}
                onChange={(event) => setOpacity(Number(event.target.value))} />
              <output htmlFor="overlay-opacity">{opacity}%</output>
            </div>
          )}
        </div>
      </div>
    </article>
  );
}

function Results({ phase, result, onDownload, pdfStatus }) {
  const [selected, setSelected] = useState(null);
  const predictions = Object.entries(result?.predictions ?? {});
  const [name, model] = predictions.find(([modelName]) => modelName === selected) ?? predictions[0] ?? [];
  const state = {
    idle: ['Waiting for MRI', 'Select an MRI image to begin.'],
    loading: ['Analyzing', 'The three models are processing your image.'],
    error: ['Analysis failed', 'Check the upload message and try again.'],
    success: ['Complete', ''],
  }[phase];

  return (
    <section className="section results" id="results" aria-labelledby="results-heading">
      <div className="section-heading">
        <h2 id="results-heading">MRI Scan Results</h2>
        <p>Compare model predictions and inspect the regions that influenced their scores.</p>
      </div>
      <div className="result-card" aria-busy={phase === 'loading'}>
        <div className="result-header">
          <h3>MRI Classification</h3>
          <span className="pending-label" data-phase={phase}>{state[0]}</span>
        </div>
        {model ? (
          <>
            <div className="report-bar">
              <div>
                <p><strong>Predictions at a glance</strong></p>
                <ul className="prediction-summary">
                  {predictions.map(([modelName, prediction]) => (
                    <li key={modelName}><strong>{modelName}</strong> {prediction.prediction}</li>
                  ))}
                </ul>
              </div>
              <div>
                <button type="button" className="secondary-button report-button"
                  disabled={!result.report || pdfStatus === 'downloading'} onClick={onDownload}>
                  {pdfStatus === 'downloading' ? 'Downloading…' : 'Download PDF report'}
                </button>
                <p className="analysis-note" role="status">
                  {!result.report ? 'Report unavailable for this analysis.' : pdfStatus === 'downloading' ? '' : pdfStatus}
                </p>
              </div>
            </div>
            <div className="model-switch" role="group" aria-label="Choose a model">
              {predictions.map(([modelName]) => (
                <button type="button" key={modelName} aria-pressed={name === modelName}
                  onClick={() => setSelected(modelName)}>{modelName}</button>
              ))}
            </div>
            <ModelResult key={name} name={name} model={model} result={result} />
            <p className="analysis-note">{result.explainability_disclaimer}</p>
          </>
        ) : <p>{state[1]}</p>}
        <p className="result-disclaimer">{result?.disclaimer ?? DISCLAIMER}</p>
      </div>
    </section>
  );
}

export default function Analysis() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [target, setTarget] = useState('');
  const [phase, setPhase] = useState('idle');
  const [result, setResult] = useState(null);
  const [message, setMessage] = useState('');
  const [pdfStatus, setPdfStatus] = useState('');
  const [dragging, setDragging] = useState(false);
  const input = useRef(null);
  const browse = useRef(null);
  const dragDepth = useRef(0);
  const analysisRequest = useRef(null);
  const pdfRequest = useRef(null);

  useEffect(() => {
    if (!file) {
      setPreview(null);
      return;
    }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  useEffect(() => () => {
    analysisRequest.current?.abort();
    pdfRequest.current?.abort();
  }, []);

  function clearResult() {
    analysisRequest.current?.abort();
    analysisRequest.current = null;
    pdfRequest.current?.abort();
    pdfRequest.current = null;
    setPhase('idle');
    setMessage('');
    setPdfStatus('');
    setResult(null);
  }

  function selectFile(files) {
    clearResult();
    setPreview(null);
    const candidate = files[0];
    if (files.length !== 1 || !candidate || !/\.(jpe?g|png)$/i.test(candidate.name)
      || (candidate.type && !['image/jpeg', 'image/png'].includes(candidate.type))
      || candidate.size === 0 || candidate.size > MAX_BYTES) {
      setFile(null);
      setPhase('error');
      setMessage('Choose one nonempty JPG or PNG image no larger than 10 MB.');
      return;
    }
    setFile(candidate);
    setMessage('Image selected.');
  }

  async function analyze(event) {
    event.preventDefault();
    if (!file || analysisRequest.current) return;
    clearResult();
    const controller = new AbortController();
    analysisRequest.current = controller;
    const body = new FormData();
    body.append('mri', file);
    body.append('target_class', target);
    setPhase('loading');
    setMessage('Analyzing image. The first analysis may take longer while the models load.');
    try {
      const response = await fetch('/api/upload-mri', { method: 'POST', body, signal: controller.signal });
      const data = await response.json().catch(() => null);
      if (analysisRequest.current !== controller) return;
      if (!response.ok) throw new Error(data?.error || 'The analysis service is unavailable. Try again.');
      if (!data?.image?.src || !data?.predictions || !Array.isArray(data.classes)) {
        throw new Error('The analysis service returned an incomplete response.');
      }
      setResult(data);
      setPhase('success');
      setMessage('Analysis complete.');
    } catch (error) {
      if (analysisRequest.current !== controller) return;
      setPhase('error');
      setMessage(error instanceof TypeError ? 'Could not reach the analysis service. Try again.' : error.message);
    } finally {
      if (analysisRequest.current === controller) analysisRequest.current = null;
    }
  }

  async function downloadReport() {
    if (!result?.report || pdfRequest.current) return;
    const controller = new AbortController();
    pdfRequest.current = controller;
    setPdfStatus('downloading');
    try {
      const response = await fetch(result.report.url, { signal: controller.signal, cache: 'no-store' });
      if (!response.ok) {
        const error = await response.json().catch(() => null);
        throw new Error(error?.error || 'Could not download the report. Try again.');
      }
      if (!(response.headers.get('content-type') ?? '').startsWith('application/pdf')) {
        throw new Error('The report service returned an unexpected response.');
      }
      const blob = await response.blob();
      if (pdfRequest.current !== controller) return;
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.download = `mindcare-ai-${result.report.id}.pdf`;
      document.body.appendChild(link);
      link.click();
      link.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
      setPdfStatus('Report downloaded.');
    } catch (error) {
      if (pdfRequest.current === controller) setPdfStatus(error.message);
    } finally {
      if (pdfRequest.current === controller) pdfRequest.current = null;
    }
  }

  return (
    <>
      <section className="section mri-upload-section" id="mri-upload" aria-labelledby="upload-heading">
        <div className="section-heading">
          <h2 id="upload-heading">Upload MRI Scan</h2>
          <p>Choose a single-frame brain MRI in JPG or PNG format. Use de-identified research images.</p>
        </div>
        <form className="assessment-form" onSubmit={analyze}>
          <input type="file" id="mriInput" name="mri" accept=".jpg,.jpeg,.png" hidden ref={input}
            aria-label="Select MRI image" onChange={(event) => {
              if (event.target.files.length) selectFile(event.target.files);
              event.target.value = '';
            }} />
          <div className={`upload-zone${dragging ? ' is-dragging' : ''}`}
            onDragEnter={(event) => {
              event.preventDefault();
              if (event.dataTransfer.types.includes('Files')) {
                dragDepth.current += 1;
                setDragging(true);
              }
            }}
            onDragOver={(event) => {
              event.preventDefault();
              event.dataTransfer.dropEffect = 'copy';
            }}
            onDragLeave={() => {
              dragDepth.current = Math.max(0, dragDepth.current - 1);
              if (!dragDepth.current) setDragging(false);
            }}
            onDrop={(event) => {
              event.preventDefault();
              dragDepth.current = 0;
              setDragging(false);
              selectFile(event.dataTransfer.files);
            }}>
            {file && preview ? (
              <div className="upload-preview">
                <img src={preview} alt="Preview of selected MRI" />
                <div>
                  <p className="upload-filename">{file.name}</p>
                  <p className="analysis-note">{file.name.split('.').pop().toUpperCase()} · {fileSize(file.size)}</p>
                </div>
              </div>
            ) : (
              <div className="upload-prompt">
                <span aria-hidden="true" className="upload-symbol">↑</span>
                <p><strong>Drag and drop your MRI image</strong></p>
                <p id="file-requirements" className="analysis-note">JPG or PNG · up to 10 MB and 25 megapixels</p>
              </div>
            )}
            <div className="upload-actions">
              <button type="button" className="secondary-button" ref={browse}
                aria-describedby={file ? undefined : 'file-requirements'} onClick={() => input.current.click()}>
                {file ? 'Replace image' : 'Browse files'}
              </button>
              {file && <button type="button" className="text-button" onClick={() => {
                clearResult();
                setFile(null);
                setMessage('Image removed.');
                browse.current.focus();
              }}>Remove image</button>}
            </div>
          </div>
          <div className="analysis-controls">
            <div className="xai-target">
              <label htmlFor="target-class">Grad-CAM target class</label>
              <select id="target-class" value={target} onChange={(event) => {
                setTarget(event.target.value);
                clearResult();
              }}>
                <option value="">Each model’s predicted class</option>
                {CLASSES.map((className, index) => <option key={className} value={index}>{className}</option>)}
              </select>
            </div>
            <button type="submit" className="primary-button submit-button" disabled={!file || phase === 'loading'}>
              {phase === 'loading' ? 'Analyzing…' : 'Analyze MRI'}
            </button>
          </div>
          <p id="uploadStatus" role="status" aria-atomic="true" data-phase={phase}>
            {message}{phase === 'success' && <> <a href="#results">View results</a></>}
          </p>
        </form>
      </section>
      <Results key={result?.report?.id ?? phase} phase={phase} result={result}
        onDownload={downloadReport} pdfStatus={pdfStatus} />
    </>
  );
}
