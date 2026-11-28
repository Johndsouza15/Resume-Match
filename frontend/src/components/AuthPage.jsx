import { useState } from "react";
import { forgotPassword, login, resetPassword, signup } from "../api.js";

export default function AuthPage({ onAuthenticated, initialResetToken }) {
  const [mode, setMode] = useState(initialResetToken ? "reset" : "login");
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");

  async function submit(event) {
    event.preventDefault();
    setError("");
    setMessage("");
    if (mode === "forgot") {
      if (!email.trim()) return setError("Enter your email address.");
      setLoading(true);
      try {
        const data = await forgotPassword(email);
        setMessage(data.message);
      } catch (e) {
        setError(e.message);
      } finally {
        setLoading(false);
      }
      return;
    }
    if (mode === "reset") {
      if (!password) return setError("Enter a new password.");
      setLoading(true);
      try {
        const data = await resetPassword(initialResetToken, password);
        setMessage(data.message);
        setMode("login");
      } catch (e) {
        setError(e.message);
      } finally {
        setLoading(false);
      }
      return;
    }
    if (!email.trim()) return setError("Enter your email address.");
    if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) return setError("Enter a valid email address.");
    if (!password) return setError("Enter your password.");
    if (mode === "signup" && name.trim().length < 2) return setError("Enter your name.");
    setLoading(true);
    try {
      const data = mode === "signup" ? await signup(name, email, password) : await login(email, password);
      onAuthenticated(data);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }

  const titles = {
    login: ["Welcome back", "Sign in to continue to Resume Match."],
    signup: ["Create your account", "Start matching resumes with job opportunities."],
    forgot: ["Reset your password", "Enter your registered email address."],
    reset: ["Choose a new password", "Use 8 or more characters with a number and uppercase letter."],
  };

  return (
    <main className="auth-shell">
      <section className="auth-brand" aria-label="Resume Match">
        <div className="brand-mark">R</div>
        <div>
          <h1>Resume Match</h1>
          <p>Understand how your resume matches a job opportunity.</p>
        </div>
      </section>
      <section className="auth-card">
        <div className="auth-heading">
          <h2>{titles[mode][0]}</h2>
          <p>{titles[mode][1]}</p>
        </div>
        {error && <div className="auth-alert" role="alert">{error}</div>}
        {message && <div className="auth-success" role="status">{message}</div>}
        <form onSubmit={submit}>
          {mode === "signup" && (
            <label className="field">
              <span>Full name</span>
              <input value={name} onChange={(e) => setName(e.target.value)} autoComplete="name" />
            </label>
          )}
          {(mode === "login" || mode === "signup" || mode === "forgot") && (
            <label className="field">
              <span>Email address</span>
              <input type="email" value={email} onChange={(e) => setEmail(e.target.value)} autoComplete="email" />
            </label>
          )}
          {(mode === "login" || mode === "signup" || mode === "reset") && (
            <label className="field">
              <span>{mode === "reset" ? "New password" : "Password"}</span>
              <div className="password-wrap">
                <input
                  type={showPassword ? "text" : "password"}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  autoComplete={mode === "login" ? "current-password" : "new-password"}
                />
                <button type="button" onClick={() => setShowPassword((v) => !v)}>
                  {showPassword ? "Hide" : "Show"}
                </button>
              </div>
            </label>
          )}
          {mode === "login" && (
            <div className="auth-options">
              <button type="button" className="text-button" onClick={() => { setMode("forgot"); setError(""); setMessage(""); }}>
                Forgot password?
              </button>
            </div>
          )}
          <button className="primary auth-submit" disabled={loading}>
            {loading
              ? "Please wait…"
              : mode === "login"
                ? "Sign in"
                : mode === "signup"
                  ? "Create account"
                  : mode === "forgot"
                    ? "Send reset link"
                    : "Reset password"}
          </button>
        </form>
        {mode !== "reset" && (
          <p className="auth-switch">
            {mode === "login" ? "New to Resume Match?" : "Already have an account?"}
            <button
              type="button"
              className="text-button"
              onClick={() => {
                setMode(mode === "login" ? "signup" : "login");
                setError("");
                setMessage("");
              }}
            >
              {mode === "login" ? "Create an account" : "Sign in"}
            </button>
          </p>
        )}
        {mode === "forgot" && (
          <button type="button" className="text-button back-link" onClick={() => setMode("login")}>Back to sign in</button>
        )}
      </section>
    </main>
  );
}
