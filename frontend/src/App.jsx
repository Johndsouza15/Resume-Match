import { useEffect, useRef, useState } from "react";
import { getProfile, logout as apiLogout, predictPdf, predictText } from "./api.js";
import InputPanel from "./components/InputPanel.jsx";
import ResultPanel from "./components/ResultPanel.jsx";
import AuthPage from "./components/AuthPage.jsx";
import ProfileMenu from "./components/ProfileMenu.jsx";

export default function App() {
  const [authReady, setAuthReady] = useState(false);
  const [user, setUser] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [theme, setTheme] = useState(() => localStorage.getItem("resume_match_theme") || "light");
  const activeRequestRef = useRef(null);
  const mountedRef = useRef(true);

  useEffect(() => {
    return () => {
      mountedRef.current = false;
      activeRequestRef.current?.abort();
    };
  }, []);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);

  useEffect(() => {
    const token = localStorage.getItem("resume_match_token");
    if (!token) {
      setAuthReady(true);
      return;
    }
    getProfile()
      .then(({ user: profile }) => {
        setUser(profile);
        if (profile.theme) {
          setTheme(profile.theme);
          localStorage.setItem("resume_match_theme", profile.theme);
        }
      })
      .catch(() => {
        localStorage.removeItem("resume_match_token");
      })
      .finally(() => setAuthReady(true));
  }, []);

  function applyTheme(nextTheme) {
    setTheme(nextTheme);
    localStorage.setItem("resume_match_theme", nextTheme);
  }

  function handleAuthenticated(data) {
    localStorage.setItem("resume_match_token", data.access_token);
    setUser(data.user);
    applyTheme(data.user.theme || "light");
  }

  async function handleLogout() {
    try {
      await apiLogout();
    } catch {
      // Local logout remains valid even if the server is temporarily unreachable.
    }
    localStorage.removeItem("resume_match_token");
    setUser(null);
    setResult(null);
  }

  function cancelAnalysis() {
    activeRequestRef.current?.abort();
  }

  async function handleSubmit({ resumeMode, resumeText, resumePdf, jdMode, jobDescription, jdPdf }) {
    setLoading(true);
    setError("");
    setResult(null);
    const controller = new AbortController();
    activeRequestRef.current = controller;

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

      const minimumDelay = new Promise((resolve) => setTimeout(resolve, 11000));
      const data = await apiPromise;
      await minimumDelay;
      if (!mountedRef.current || controller.signal.aborted) return;
      setResult(data);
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

  if (!authReady) return <main className="auth-shell"><div className="auth-loading">Loading…</div></main>;

  const resetMatch = window.location.pathname.match(/^\/reset-password\/([^/]+)$/);
  if (!user) {
    if (resetMatch) window.history.replaceState({}, "", `/reset-password/${resetMatch[1]}`);
    return (
      <AuthPage
        onAuthenticated={handleAuthenticated}
        initialResetToken={resetMatch ? decodeURIComponent(resetMatch[1]) : null}
      />
    );
  }

  return (
    <div className="page">
      <header className="topbar">
        <div className="app-brand">
          <div className="brand-mark small-mark">R</div>
          <div>
            <h1>Resume Match</h1>
            <p className="subtitle">Understand how your resume matches a job opportunity.</p>
          </div>
        </div>
        <ProfileMenu
          user={user}
          theme={theme}
          onThemeChange={applyTheme}
          onLogout={handleLogout}
        />
      </header>

      <main className="grid">
        <InputPanel loading={loading} onSubmit={handleSubmit} />
        <ResultPanel result={result} error={error} loading={loading} onCancel={cancelAnalysis} />
      </main>
    </div>
  );
}
