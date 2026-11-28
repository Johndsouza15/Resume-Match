import { useRef, useState } from "react";

const MAX_PDF_MB = 5;

export default function InputPanel({ loading, onSubmit }) {
  const [mode, setMode] = useState("text");
  const [resumeText, setResumeText] = useState("");
  const [jobDescription, setJobDescription] = useState("");
  const [pdfFile, setPdfFile] = useState(null);
  const [fileError, setFileError] = useState("");
  const fileRef = useRef(null);

  function pickFile(e) {
    const f = e.target.files?.[0];
    setFileError("");
    if (!f) return setPdfFile(null);
    if (!f.name.toLowerCase().endsWith(".pdf")) {
      setPdfFile(null);
      return setFileError("Please choose a .pdf file.");
    }
    if (f.size > MAX_PDF_MB * 1024 * 1024) {
      setPdfFile(null);
      return setFileError(`PDF must be under ${MAX_PDF_MB} MB.`);
    }
    setPdfFile(f);
  }

  const resumeReady = mode === "pdf" ? !!pdfFile : resumeText.trim().length > 0;
  const canSubmit = resumeReady && jobDescription.trim().length > 0 && !loading;

  return (
    <section className="card">
      <div className="row between">
        <h2>Resume &amp; Job Details</h2>
      </div>

      <label className="label">Resume</label>
      <div className="tabs" role="tablist">
        <button role="tab" aria-selected={mode === "text"} className={mode === "text" ? "tab active" : "tab"} onClick={() => setMode("text")}>
          Paste text
        </button>
        <button role="tab" aria-selected={mode === "pdf"} className={mode === "pdf" ? "tab active" : "tab"} onClick={() => setMode("pdf")}>
          Upload PDF
        </button>
      </div>

      {mode === "text" ? (
        <textarea
          rows={11}
          value={resumeText}
          onChange={(e) => setResumeText(e.target.value)}
          placeholder="Paste the resume text here…"
        />
      ) : (
        <div className="dropzone" onClick={() => fileRef.current?.click()}>
          <input ref={fileRef} type="file" accept="application/pdf,.pdf" hidden onChange={pickFile} />
          {pdfFile ? (
            <p><strong>{pdfFile.name}</strong><br /><span className="muted small">{(pdfFile.size / 1024).toFixed(0)} KB · click to change</span></p>
          ) : (
            <p>Click to choose a resume PDF<br /><span className="muted small">Text-based PDFs only, max {MAX_PDF_MB} MB</span></p>
          )}
          {fileError && <p className="err small">{fileError}</p>}
        </div>
      )}

      <label className="label">Job description</label>
      <textarea
        rows={9}
        value={jobDescription}
        onChange={(e) => setJobDescription(e.target.value)}
        placeholder="Paste the job description here…"
      />

      <button
        className="primary"
        disabled={!canSubmit}
        onClick={() => onSubmit({ mode, resumeText, pdfFile, jobDescription })}
      >
        {loading ? "Analyzing…" : "Analyze match"}
      </button>
    </section>
  );
}
