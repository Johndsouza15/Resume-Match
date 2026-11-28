// Thin client for the FastAPI backend. All calls go to /api (proxied in dev).

async function request(url, options = {}) {
  const token = localStorage.getItem("resume_match_token");
  const headers = new Headers(options.headers || {});
  if (token) headers.set("Authorization", `Bearer ${token}`);
  let res;
  try {
    res = await fetch(url, { ...options, headers });
  } catch {
    throw new Error("Cannot reach the server. Is the backend running on port 8000?");
  }
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (typeof body.detail === "string") detail = body.detail;
      else if (Array.isArray(body.detail)) detail = "Input is too long or invalid.";
    } catch { /* non-JSON error body */ }
    throw new Error(detail);
  }
  return res.json();
}

export const getHealth = () => request("/api/health");

export const login = (email, password) =>
  request("/api/auth/login", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email, password }),
  });

export const signup = (name, email, password) =>
  request("/api/auth/signup", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name, email, password }),
  });

export const forgotPassword = (email) =>
  request("/api/auth/forgot-password", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email }),
  });

export const resetPassword = (token, password) =>
  request("/api/auth/reset-password", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ token, password }),
  });

export const getProfile = () => request("/api/auth/me");

export const setThemePreference = (theme) =>
  request("/api/auth/theme", {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ theme }),
  });

export const logout = () => request("/api/auth/logout", { method: "POST" });

export const predictText = (resumeText, jobDescription) =>
  request("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ resume_text: resumeText, job_description: jobDescription }),
  });

export const predictPdf = (file, jobDescription) => {
  const form = new FormData();
  form.append("resume_pdf", file);
  form.append("job_description", jobDescription);
  return request("/api/predict/pdf", { method: "POST", body: form });
};
