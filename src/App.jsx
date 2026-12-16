import { useEffect, useRef } from 'react';
import Analysis from './Analysis.jsx';
import { startHeroShader } from './heroShader.js';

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

export default function App() {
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
        <Analysis />
      </main>
      <footer className="footer">
        <Brand />
        <p>An academic research prototype for Alzheimer’s research using brain MRI images.</p>
      </footer>
    </>
  );
}
