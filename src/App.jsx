import { useEffect, useRef, useState } from 'react';
import { startHeroShader } from './heroShader.js';

const maxImageBytes = 10 * 1024 * 1024;
const acceptedExtension = /\.(jpe?g|png)$/i;

function Brand() {
  return <a href="#home" className="logo">MindCare <span>AI</span></a>;
}

function Hero() {
  const canvas = useRef(null);

  useEffect(() => startHeroShader(canvas.current), []);

  return (
    <section className="hero" id="home">
      <canvas id="shaderCanvas" ref={canvas} aria-hidden="true" />
      <div className="hero-overlay" />
      <div className="hero-content">
        <h1>Explore Brain MRI Patterns <span>With AI</span></h1>
        <p>
          A research prototype for comparing three deep learning models on brain MRI images.
        </p>
        <div className="hero-buttons">
          <a href="#mri-upload" className="primary-button">Upload MRI Scan</a>
          <a href="#results" className="secondary-button">View Results</a>
        </div>
      </div>
    </section>
  );
}

function Results({ phase, result }) {
  const byPhase = {
    idle: ['Waiting for MRI', 'Upload an MRI scan to begin.'],
    loading: ['Analyzing', 'The models are processing your image.'],
    error: ['Analysis failed', 'Check the upload message and try again.'],
    success: ['Complete', ''],
  };
  const [label, message] = byPhase[phase];

  return (
    <section className="section results" id="results" aria-labelledby="results-heading">
      <div className="section-heading">
        <h2 id="results-heading">MRI Scan Results</h2>
        <p>Compare the predicted class and scores from each model.</p>
      </div>
      <div className="result-card" aria-busy={phase === 'loading'}>
        <div className="result-header">
          <h3>MRI Classification</h3>
          <span className="pending-label" data-phase={phase}>{label}</span>
        </div>
        {result ? Object.entries(result.predictions).map(([modelName, model]) => (
          <div className="model-result" key={modelName}>
            <h4>{modelName}</h4>
            <p>Predicted class <strong>{model.prediction}</strong></p>
            <dl>
              {result.classes.map((name, index) => (
                <div className="result-row" key={name}>
                  <dt>{name}</dt>
                  <dd>{model.scores[index]}%</dd>
                </div>
              ))}
            </dl>
          </div>
        )) : <p>{message}</p>}
        <p className="result-disclaimer">
          {result?.disclaimer || 'Research prototype only. This is not a medical diagnosis.'}
        </p>
      </div>
    </section>
  );
}

export default function App() {
  const [phase, setPhase] = useState('idle');
  const [message, setMessage] = useState('');
  const [result, setResult] = useState(null);

  function resetAnalysis() {
    setPhase('idle');
    setMessage('');
    setResult(null);
  }

  async function handleUpload(event) {
    event.preventDefault();
    if (phase === 'loading') return;

    const file = event.currentTarget.elements.mri.files[0];
    setResult(null);

    if (!file || !acceptedExtension.test(file.name) || file.size > maxImageBytes) {
      setPhase('error');
      setMessage('Select a JPG or PNG image no larger than 10 MB.');
      return;
    }

    const body = new FormData();
    body.append('mri', file);
    setPhase('loading');
    setMessage('Analyzing image. The first run may take longer while the models load.');

    try {
      const response = await fetch('/api/upload-mri', { method: 'POST', body });
      const data = await response.json().catch(() => null);
      if (!response.ok) {
        setMessage(data?.error || 'The analysis service is unavailable. Try again.');
        setPhase('error');
        return;
      }
      if (!data?.predictions || !Array.isArray(data.classes)) {
        setMessage('The analysis service returned an incomplete response.');
        setPhase('error');
        return;
      }

      setResult(data);
      setPhase('success');
      setMessage('Analysis complete.');
    } catch {
      setMessage('Could not reach the analysis service. Try again.');
      setPhase('error');
    }
  }

  return (
    <>
      <header className="navbar">
        <Brand />
        <nav aria-label="Main navigation">
          <a href="#home">Home</a>
          <a href="#mri-upload">MRI Upload</a>
          <a href="#results">Results</a>
        </nav>
        <a href="#mri-upload" className="nav-button">Upload MRI</a>
      </header>
      <main>
        <Hero />
        <section className="section mri-upload-section" id="mri-upload" aria-labelledby="upload-heading">
          <div className="section-heading">
            <h2 id="upload-heading">Upload MRI Scan</h2>
            <p>Choose a JPG or PNG brain MRI image up to 10 MB.</p>
          </div>
          <form className="assessment-form" onSubmit={handleUpload}>
            <div className="form-group">
              <label htmlFor="mriInput">Select MRI Image</label>
              <input
                type="file"
                id="mriInput"
                name="mri"
                accept=".jpg,.jpeg,.png"
                onChange={resetAnalysis}
                disabled={phase === 'loading'}
                required
              />
            </div>
            <button type="submit" className="primary-button submit-button" disabled={phase === 'loading'}>
              {phase === 'loading' ? 'Analyzing…' : 'Analyze MRI'}
            </button>
            <p id="uploadStatus" role="status" data-phase={phase}>
              {message}{phase === 'success' && <> <a href="#results">View results</a></>}
            </p>
          </form>
        </section>
        <Results phase={phase} result={result} />
      </main>
      <footer className="footer">
        <Brand />
        <p>An academic research prototype for Alzheimer’s research using brain MRI images.</p>
      </footer>
    </>
  );
}
