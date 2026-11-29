import { useRef, useState } from "react";

const MAX_PDF_MB = 5;

export default function InputPanel({ loading, onSubmit }) {
  const [resumeMode, setResumeMode] = useState("text");
  const [jdMode, setJdMode] = useState("text");
  const [resumeText, setResumeText] = useState("");
  const [jobDescription, setJobDescription] = useState("");
  const [resumePdf, setResumePdf] = useState(null);
  const [jdPdf, setJdPdf] = useState(null);
  const [resumeFileError, setResumeFileError] = useState("");
  const [jdFileError, setJdFileError] = useState("");
  const resumeFileRef = useRef(null);
  const jdFileRef = useRef(null);

  function pickPdf(e, kind) {
    const f = e.target.files?.[0];
    const setError = kind === "resume" ? setResumeFileError : setJdFileError;
    const setFile = kind === "resume" ? setResumePdf : setJdPdf;
    setError("");
    if (!f) return setFile(null);
    if (!f.name.toLowerCase().endsWith(".pdf")) {
      setFile(null);
      return setError("Please choose a .pdf file.");
    }
    if (f.size > MAX_PDF_MB * 1024 * 1024) {
      setFile(null);
      return setError(`PDF must be under ${MAX_PDF_MB} MB.`);
    }
    setFile(f);
  }

  const resumeReady = resumeMode === "pdf" ? !!resumePdf : resumeText.trim().length > 0;
  const jdReady = jdMode === "pdf" ? !!jdPdf : jobDescription.trim().length > 0;
  const canSubmit = resumeReady && jdReady && !loading;

  function submit() {
    onSubmit({
      resumeMode,
      resumeText,
      resumePdf,
      jdMode,
      jobDescription,
      jdPdf,
    });
  }

  return (
    <section className="card">
      <div className="row between">
        <h2>Resume &amp; Job Details</h2>
      </div>

      <label className="label">Resume</label>
      <div className="tabs" role="tablist">
        <button role="tab" aria-selected={resumeMode === "text"} className={resumeMode === "text" ? "tab active" : "tab"} onClick={() => setResumeMode("text")}>
          Paste text
        </button>
        <button role="tab" aria-selected={resumeMode === "pdf"} className={resumeMode === "pdf" ? "tab active" : "tab"} onClick={() => setResumeMode("pdf")}>
          Upload PDF
        </button>
      </div>

      {resumeMode === "text" ? (
        <textarea
          rows={11}
          value={resumeText}
          onChange={(e) => setResumeText(e.target.value)}
          placeholder="Paste the resume text here…"
        />
      ) : (
        <div className="dropzone" onClick={() => resumeFileRef.current?.click()}>
          <input ref={resumeFileRef} type="file" accept="application/pdf,.pdf" hidden onChange={(e) => pickPdf(e, "resume")} />
          {resumePdf ? (
            <p><strong>{resumePdf.name}</strong><br /><span className="muted small">{(resumePdf.size / 1024).toFixed(0)} KB · click to change</span></p>
          ) : (
            <p>Click to choose a resume PDF<br /><span className="muted small">Text-based PDFs only, max {MAX_PDF_MB} MB</span></p>
          )}
          {resumePdf && (
            <button type="button" className="text-button" onClick={(e) => { e.stopPropagation(); setResumePdf(null); resumeFileRef.current.value = ""; }}>
              Remove resume PDF
            </button>
          )}
          {resumeFileError && <p className="err small">{resumeFileError}</p>}
        </div>
      )}

      <label className="label">Job description</label>
      <div className="tabs" role="tablist">
        <button role="tab" aria-selected={jdMode === "text"} className={jdMode === "text" ? "tab active" : "tab"} onClick={() => setJdMode("text")}>Paste text</button>
        <button role="tab" aria-selected={jdMode === "pdf"} className={jdMode === "pdf" ? "tab active" : "tab"} onClick={() => setJdMode("pdf")}>Upload PDF</button>
      </div>
      {jdMode === "text" ? (
        <textarea
          rows={9}
          value={jobDescription}
          onChange={(e) => setJobDescription(e.target.value)}
          placeholder="Paste the job description here…"
        />
      ) : (
        <div className="dropzone" onClick={() => jdFileRef.current?.click()}>
          <input ref={jdFileRef} type="file" accept="application/pdf,.pdf" hidden onChange={(e) => pickPdf(e, "jd")} />
          {jdPdf ? (
            <p><strong>{jdPdf.name}</strong><br /><span className="muted small">{(jdPdf.size / 1024).toFixed(0)} KB · click to change</span></p>
          ) : (
            <p>Click to choose a job description PDF<br /><span className="muted small">Text-based PDFs only, max {MAX_PDF_MB} MB</span></p>
          )}
          {jdPdf && (
            <button type="button" className="text-button" onClick={(e) => { e.stopPropagation(); setJdPdf(null); jdFileRef.current.value = ""; }}>
              Remove job description PDF
            </button>
          )}
          {jdFileError && <p className="err small">{jdFileError}</p>}
        </div>
      )}

      <button
        className="primary"
        disabled={!canSubmit}
        onClick={submit}
      >
        {loading ? "Analyzing…" : "Analyze match"}
      </button>
    </section>
  );
}
