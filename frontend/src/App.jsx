import { useEffect, useRef, useState } from "react";
import { getHealth, predictPdf, predictText } from "./api.js";
import InputPanel from "./components/InputPanel.jsx";
import ResultPanel from "./components/ResultPanel.jsx";
import ThemeMenu from "./components/ThemeMenu.jsx";

function waitForMinimumAnalysisTime(startedAt, signal) {
  if (signal.aborted) {
    return Promise.reject(signal.reason || new DOMException("Analysis cancelled.", "AbortError"));
  }
  const remaining = Math.max(0, 11_000 - (Date.now() - startedAt));
  if (!remaining) return Promise.resolve();
  return new Promise((resolve, reject) => {
    const timer = window.setTimeout(() => {
      signal.removeEventListener("abort", cancel);
      resolve();
    }, remaining);
    function cancel() {
      window.clearTimeout(timer);
      reject(signal.reason || new DOMException("Analysis cancelled.", "AbortError"));
    }
    signal.addEventListener("abort", cancel, { once: true });
  });
}

export default function App() {
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [backendStatus, setBackendStatus] = useState("checking");
  const [inputKey, setInputKey] = useState(0);
  const [theme, setTheme] = useState(() =>
    localStorage.getItem("resume_match_theme") === "dark" ? "dark" : "light"
  );
  const healthCheckRef = useRef(null);
  const activeRequestRef = useRef(null);
  const mountedRef = useRef(true);

  useEffect(() => {
    let active = true;
    mountedRef.current = true;
    if (!healthCheckRef.current) healthCheckRef.current = getHealth();
    healthCheckRef.current
      .then((health) => {
        if (active) setBackendStatus(health.status === "ok" ? "online" : "offline");
      })
      .catch(() => {
        if (active) setBackendStatus("offline");
      });
    return () => {
      active = false;
      mountedRef.current = false;
      activeRequestRef.current?.abort();
    };
  }, []);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);

  function applyTheme(nextTheme) {
    setTheme(nextTheme);
    localStorage.setItem("resume_match_theme", nextTheme);
  }

  function cancelAnalysis() {
    activeRequestRef.current?.abort();
  }

  async function handleSubmit({ resumeMode, resumeText, resumePdf, jdMode, jobDescription, jdPdf }) {
    if (activeRequestRef.current) return;
    setLoading(true);
    setError("");
    setResult(null);
    const controller = new AbortController();
    activeRequestRef.current = controller;
    const startedAt = Date.now();

    try {
      const apiPromise =
        resumeMode === "pdf" || jdMode === "pdf"
          ? predictPdf({
              resumeFile: resumeMode === "pdf" ? resumePdf : null,
              resumeText: resumeMode === "text" ? resumeText : "",
              jobDescriptionFile: jdMode === "pdf" ? jdPdf : null,
              jobDescription: jdMode === "text" ? jobDescription : "",
            }, controller.signal)
          : predictText(resumeText, jobDescription, controller.signal);

      const data = await apiPromise;
      await waitForMinimumAnalysisTime(startedAt, controller.signal);
      if (!mountedRef.current || controller.signal.aborted) return;
      setResult(data);
      setBackendStatus("online");
    } catch (e) {
      if (e.name === "AbortError") return;
      if (!mountedRef.current) return;
      setResult(null);
      setError(e.message || "Could not analyze the resume.");
    } finally {
      if (mountedRef.current) setLoading(false);
      activeRequestRef.current = null;
    }
  }

  function analyzeAnother() {
    setResult(null);
    setError("");
    setInputKey((key) => key + 1);
  }

  return (
    <div className="app-shell">
      <div className="page">
        <header className="topbar">
          <div className="app-brand">
            <div className="brand-mark small-mark" aria-hidden="true">R</div>
            <div>
              <h1>Resume Match</h1>
              <p className="subtitle">AI-powered career fit analysis</p>
            </div>
          </div>
          <div className="topbar-actions">
            <div className={`service-status ${backendStatus}`} role="status" aria-live="polite">
              <span className="service-dot" aria-hidden="true" />
              {backendStatus === "checking" ? "Checking service" : backendStatus === "online" ? "Service online" : "Service unavailable"}
            </div>
            <ThemeMenu theme={theme} onThemeChange={applyTheme} />
          </div>
        </header>

        <section className="welcome-banner">
          <div className="welcome-copy">
            <span className="eyebrow">AI-POWERED RESUME INTELLIGENCE</span>
            <h2>Make your next move <span>with clarity.</span></h2>
            <p>Compare a resume with a role and get a thoughtful breakdown of skills, experience, and fit.</p>
          </div>
          <div className="workflow-steps" aria-label="Analysis steps">
            <span><b>01</b> Resume</span>
            <i aria-hidden="true" />
            <span><b>02</b> Role</span>
            <i aria-hidden="true" />
            <span><b>03</b> Insights</span>
          </div>
        </section>

        {backendStatus === "offline" && (
          <div className="connection-alert" role="status">
            <span aria-hidden="true">!</span>
            <p><strong>Analysis service is unavailable.</strong> Check that the FastAPI backend is running and try again.</p>
          </div>
        )}

        <main className="dashboard-grid">
          <InputPanel key={inputKey} loading={loading} onSubmit={handleSubmit} />
          <ResultPanel
            result={result}
            error={error}
            loading={loading}
            onCancel={cancelAnalysis}
            onAnalyzeAnother={analyzeAnother}
          />
        </main>
        <footer className="page-footer">
          <span>Thoughtful insights for your next opportunity.</span>
          <span>PDF files up to 5 MB · Text up to 100,000 characters</span>
        </footer>
      </div>
    </div>
  );
}
