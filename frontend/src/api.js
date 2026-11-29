const API_BASE_URL = import.meta.env.PROD
  ? (import.meta.env.VITE_API_BASE_URL || "").replace(/\/+$/, "")
  : "";
const DEFAULT_TIMEOUT_MS = 60_000;

async function request(path, options = {}, timeoutMs = DEFAULT_TIMEOUT_MS) {
  const controller = new AbortController();
  const externalSignal = options.signal;
  let timedOut = false;
  const timeoutId = window.setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);
  const abortFromCaller = () => controller.abort(externalSignal.reason);
  if (externalSignal?.aborted) abortFromCaller();
  else externalSignal?.addEventListener("abort", abortFromCaller, { once: true });

  let response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      ...options,
      signal: controller.signal,
    });
  } catch (error) {
    if (externalSignal?.aborted) throw error;
    if (timedOut) {
      throw new Error("The request timed out. Please try again.");
    }
    if (error?.name === "AbortError") throw error;
    throw new Error("Unable to reach the analysis server. Check your connection and backend status.");
  } finally {
    window.clearTimeout(timeoutId);
    externalSignal?.removeEventListener("abort", abortFromCaller);
  }

  if (!response.ok) {
    let detail = "";
    try {
      const body = await response.json();
      if (typeof body.detail === "string") detail = body.detail;
      else if (Array.isArray(body.detail)) {
        detail = body.detail.map((item) => item.msg).filter(Boolean).join(" ");
      }
    } catch {
      // Use a status-specific message when the server does not return JSON.
    }

    if (response.status === 401) {
      throw new Error("The request was not authorized. Check the API deployment configuration.");
    }
    if (response.status === 413) {
      throw new Error(detail || "The uploaded file is too large.");
    }
    if (response.status === 415) {
      throw new Error(detail || "Upload a valid PDF file.");
    }
    if (response.status === 422) {
      throw new Error(detail || "Please check that both inputs are valid and within the size limits.");
    }
    if (response.status === 503) {
      throw new Error("The analysis service is temporarily unavailable. Please try again shortly.");
    }
    if (response.status >= 500) {
      throw new Error("The server could not complete the analysis. Please try again.");
    }
    throw new Error(detail || `Request failed (${response.status}).`);
  }
  try {
    return await response.json();
  } catch {
    throw new Error("The server returned an unreadable response. Please try again.");
  }
}

export const getHealth = () => request("/api/health", {}, 5_000);

export const predictText = (resumeText, jobDescription, signal) =>
  request("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ resume_text: resumeText, job_description: jobDescription }),
    signal,
  });

export const predictPdf = ({ resumeFile, resumeText = "", jobDescriptionFile, jobDescription = "" }, signal) => {
  const form = new FormData();
  if (resumeFile) form.append("resume_pdf", resumeFile);
  if (resumeText) form.append("resume_text", resumeText);
  if (jobDescriptionFile) form.append("job_description_pdf", jobDescriptionFile);
  form.append("job_description", jobDescription);
  return request("/api/predict/pdf", { method: "POST", body: form, signal });
};
