import { useRef, useState } from "react";

const MAX_PDF_MB = 5;
const MAX_TEXT_CHARS = 100_000;

function ModeSwitch({ label, mode, onChange, disabled }) {
  return (
    <div className="mode-switch" role="tablist" aria-label={`${label} input mode`}>
      <button
        type="button"
        role="tab"
        aria-selected={mode === "text"}
        className={mode === "text" ? "mode-tab active" : "mode-tab"}
        disabled={disabled}
        onClick={() => onChange("text")}
      >
        <span aria-hidden="true">T</span> Paste text
      </button>
      <button
        type="button"
        role="tab"
        aria-selected={mode === "pdf"}
        className={mode === "pdf" ? "mode-tab active" : "mode-tab"}
        disabled={disabled}
        onClick={() => onChange("pdf")}
      >
        <span aria-hidden="true">↑</span> Upload PDF
      </button>
    </div>
  );
}

function UploadControl({ kind, file, error, inputRef, onChange, onRemove, disabled }) {
  const label = kind === "resume" ? "resume" : "job description";
  return (
    <>
      <input
        ref={inputRef}
        className="visually-hidden"
        type="file"
        accept="application/pdf,.pdf"
        aria-label={`Choose ${label} PDF`}
        onChange={onChange}
        disabled={disabled}
      />
      <div className={`upload-zone ${file ? "has-file" : ""}`}>
        <span className="upload-icon" aria-hidden="true">{file ? "✓" : "↑"}</span>
        <div className="upload-copy">
          <strong>{file ? file.name : `Choose a ${label} PDF`}</strong>
          <span>
            {file
              ? `${(file.size / 1024).toFixed(0)} KB · PDF ready to analyze`
              : `Text-based PDFs only · up to ${MAX_PDF_MB} MB`}
          </span>
        </div>
        <div className="upload-actions">
          <button
            type="button"
            className="secondary-button"
            onClick={() => inputRef.current?.click()}
            disabled={disabled}
          >
            {file ? "Replace" : "Browse files"}
          </button>
          {file && (
            <button type="button" className="remove-button" onClick={onRemove} disabled={disabled}>
              Remove
            </button>
          )}
        </div>
      </div>
      {error && <p className="field-error" role="alert">{error}</p>}
    </>
  );
}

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

  function pickPdf(event, kind) {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;

    const setError = kind === "resume" ? setResumeFileError : setJdFileError;
    const setFile = kind === "resume" ? setResumePdf : setJdPdf;
    setError("");
    if (!file.name.toLowerCase().endsWith(".pdf")) {
      setFile(null);
      setError("Choose a file with the .pdf extension.");
      return;
    }
    if (file.size > MAX_PDF_MB * 1024 * 1024) {
      setFile(null);
      setError(`PDF must be no larger than ${MAX_PDF_MB} MB.`);
      return;
    }
    setFile(file);
  }

  const resumeReady = resumeMode === "pdf" ? !!resumePdf : !!resumeText.trim();
  const jdReady = jdMode === "pdf" ? !!jdPdf : !!jobDescription.trim();
  const canSubmit = resumeReady && jdReady && !loading;

  function submit(event) {
    event.preventDefault();
    if (!canSubmit) return;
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
    <section className="panel-card input-card" aria-labelledby="input-title">
      <header className="panel-heading">
        <div className="panel-heading-icon" aria-hidden="true">✦</div>
        <div>
          <span className="eyebrow">01 / YOUR MATERIALS</span>
          <h2 id="input-title">Build your comparison</h2>
          <p>Share a resume and the role you have in mind.</p>
        </div>
      </header>

      <form onSubmit={submit}>
        <section className="input-section" aria-labelledby="resume-label">
          <div className="input-section-heading">
            <label id="resume-label" className="field-label">Your resume <span>Required</span></label>
            <ModeSwitch label="Resume" mode={resumeMode} onChange={setResumeMode} disabled={loading} />
          </div>
          {resumeMode === "text" ? (
            <div className="textarea-wrap">
              <textarea
                rows={11}
                maxLength={MAX_TEXT_CHARS}
                value={resumeText}
                onChange={(event) => setResumeText(event.target.value)}
                placeholder="Paste your resume text here..."
                aria-labelledby="resume-label"
                disabled={loading}
              />
              <span className="character-count">{resumeText.length.toLocaleString()} / {MAX_TEXT_CHARS.toLocaleString()}</span>
            </div>
          ) : (
            <UploadControl
              kind="resume"
              file={resumePdf}
              error={resumeFileError}
              inputRef={resumeFileRef}
              onChange={(event) => pickPdf(event, "resume")}
              onRemove={() => { setResumePdf(null); setResumeFileError(""); }}
              disabled={loading}
            />
          )}
          {!resumeReady && (
            <p className="field-hint" role="status">Add resume text or choose a PDF to continue.</p>
          )}
        </section>

        <section className="input-section" aria-labelledby="job-label">
          <div className="input-section-heading">
            <label id="job-label" className="field-label">Job description <span>Required</span></label>
            <ModeSwitch label="Job description" mode={jdMode} onChange={setJdMode} disabled={loading} />
          </div>
          {jdMode === "text" ? (
            <div className="textarea-wrap">
              <textarea
                rows={9}
                maxLength={MAX_TEXT_CHARS}
                value={jobDescription}
                onChange={(event) => setJobDescription(event.target.value)}
                placeholder="Paste the job description here..."
                aria-labelledby="job-label"
                disabled={loading}
              />
              <span className="character-count">{jobDescription.length.toLocaleString()} / {MAX_TEXT_CHARS.toLocaleString()}</span>
            </div>
          ) : (
            <UploadControl
              kind="job"
              file={jdPdf}
              error={jdFileError}
              inputRef={jdFileRef}
              onChange={(event) => pickPdf(event, "jd")}
              onRemove={() => { setJdPdf(null); setJdFileError(""); }}
              disabled={loading}
            />
          )}
          {!jdReady && (
            <p className="field-hint" role="status">Add job description text or choose a PDF to continue.</p>
          )}
        </section>

        <button className="primary analyze-button" type="submit" disabled={!canSubmit}>
          <span aria-hidden="true">✦</span>
          {loading ? "Analysis in progress..." : "Analyze match"}
          {!loading && <span className="button-arrow" aria-hidden="true">→</span>}
        </button>
        <p className="privacy-note"><span aria-hidden="true">◇</span> Your materials are analyzed for this match only.</p>
      </form>
    </section>
  );
}
