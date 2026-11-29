import { useEffect, useState } from "react";
import ScoreRing from "./ScoreRing.jsx";

const SUIT_CLASS = {
  Suitable: "good",
  "Partially Suitable": "warn",
  Unsuitable: "bad",
};

const STATUS = {
  confirmed_match: { label: "Confirmed match", cls: "good" },
  confirmed_mismatch: { label: "Confirmed mismatch", cls: "bad" },
  experience_gap: { label: "Experience gap", cls: "bad" },
  minor_gap: { label: "Minor gap", cls: "warn" },
  internship_detected: { label: "Internship detected", cls: "neutral" },
  explicit_zero: { label: "Explicitly no experience", cls: "neutral" },
  information_missing: { label: "Information missing", cls: "neutral" },
  no_explicit_requirement: { label: "No explicit requirement", cls: "neutral" },
  preferred_experience: { label: "Preferred experience", cls: "neutral" },
};

function StatusCard({ title, data, rows, icon }) {
  const status = STATUS[data.status] || { label: data.status, cls: "neutral" };
  return (
    <article className="assessment-card">
      <header className="assessment-heading">
        <span className="assessment-icon" aria-hidden="true">{icon}</span>
        <h3>{title}</h3>
        <span className={`badge ${status.cls}`}>{status.label}</span>
      </header>
      <dl className="assessment-rows">
        {rows.map(([label, value]) => (
          <div key={label} className="kv">
            <dt>{label}</dt>
            <dd>{value ?? <span className="muted">Information unavailable</span>}</dd>
          </div>
        ))}
      </dl>
      <p className="assessment-copy">{data.assessment}</p>
    </article>
  );
}

export default function ResultPanel({ result, error, loading, onCancel, onAnalyzeAnother }) {
  const messages = [
    "Reading the resume and role requirements...",
    "Comparing skills and qualifications...",
    "Assessing experience fit...",
    "Preparing your match report...",
  ];
  const [messageIndex, setMessageIndex] = useState(0);

  useEffect(() => {
    if (!loading) {
      setMessageIndex(0);
      return undefined;
    }
    const interval = window.setInterval(() => {
      setMessageIndex((current) => (current + 1) % messages.length);
    }, 2600);
    return () => window.clearInterval(interval);
  }, [loading]);

  if (loading) {
    return (
      <section className="panel-card result-panel analysis-loading" aria-live="polite">
        <div className="loading-orbit" aria-hidden="true"><span /><i /><b /></div>
        <span className="eyebrow">YOUR MATCH IS TAKING SHAPE</span>
        <h2>Analyzing your materials</h2>
        <p className="loading-message">{messages[messageIndex]}</p>
        <div className="loading-dots" aria-hidden="true"><i /><i /><i /></div>
        <p className="loading-note">This can take a few moments while we compare the details.</p>
        {onCancel && (
          <button type="button" className="text-button cancel-button" onClick={onCancel}>
            Cancel analysis
          </button>
        )}
      </section>
    );
  }

  if (error) {
    return (
      <section className="panel-card result-panel result-message" role="alert">
        <div className="message-symbol error-symbol" aria-hidden="true">!</div>
        <span className="eyebrow">ANALYSIS COULD NOT FINISH</span>
        <h2>Let’s try that again</h2>
        <p>{error}</p>
        <span className="muted small">Your entries are still available. Review them and submit again.</span>
      </section>
    );
  }

  if (!result) {
    return (
      <section className="panel-card result-panel result-empty">
        <div className="empty-illustration" aria-hidden="true">
          <span className="empty-page page-one">CV</span>
          <span className="empty-page page-two">JD</span>
          <span className="empty-spark">✦</span>
        </div>
        <span className="eyebrow">02 / MATCH REPORT</span>
        <h2>Your insights will appear here</h2>
        <p>Once both materials are ready, start an analysis to see the score and a clear breakdown of the match.</p>
        <div className="empty-checklist">
          <span><i>01</i> Skills overlap</span>
          <span><i>02</i> Experience fit</span>
          <span><i>03</i> Qualification insights</span>
        </div>
      </section>
    );
  }

  const exp = result.experience_assessment;
  const qual = result.qualification_assessment;

  return (
    <section className="panel-card result-panel results-panel" aria-labelledby="results-title">
      <header className="results-header">
        <div>
          <span className="eyebrow">02 / MATCH REPORT</span>
          <h2 id="results-title">Your analysis</h2>
        </div>
        <button type="button" className="secondary-button another-button" onClick={onAnalyzeAnother}>
          <span aria-hidden="true">＋</span> Analyze another
        </button>
      </header>

      <div className="score-overview">
        <div className="score-ring-wrap">
          <ScoreRing score={result.matching_score} cls={SUIT_CLASS[result.suitability]} />
        </div>
        <div className="score-copy">
          <span className="eyebrow">OVERALL MATCH SCORE</span>
          <span className={`badge big ${SUIT_CLASS[result.suitability]}`}>{result.suitability}</span>
          <p>Based on the skills, qualifications, and experience available in the supplied materials.</p>
        </div>
        <div className="score-decoration" aria-hidden="true">✦</div>
      </div>

      <div className="skills-grid">
        <article className="skills-card">
          <header className="section-title">
            <span className="section-icon matched-icon" aria-hidden="true">✓</span>
            <h3>Matched skills</h3>
            <span className="count-pill">{result.matched_skills.length}</span>
          </header>
          {result.matched_skills.length ? (
            <div className="chips">
              {result.matched_skills.map((skill) => <span key={skill} className="chip good">{skill}</span>)}
            </div>
          ) : <p className="muted small">No overlapping skills were identified.</p>}
        </article>
        <article className="skills-card">
          <header className="section-title">
            <span className="section-icon missing-icon" aria-hidden="true">−</span>
            <h3>Missing mandatory skills</h3>
            <span className="count-pill">{result.missing_mandatory_requirements.length}</span>
          </header>
          {result.missing_mandatory_requirements.length ? (
            <div className="chips">
              {result.missing_mandatory_requirements.map((skill) => <span key={skill} className="chip bad">{skill}</span>)}
            </div>
          ) : <p className="muted small">No missing mandatory skills were identified.</p>}
        </article>
      </div>

      <div className="assessments-grid">
        <StatusCard
          title="Experience"
          icon="◷"
          data={exp}
          rows={[
            ["Candidate experience", exp.candidate_experience_years != null
              ? (exp.internship_experience_years != null
                ? `${exp.internship_experience_years} yrs internship`
                : `${exp.candidate_experience_years} yrs${exp.is_approximate ? " (approximate)" : ""}`)
              : exp.status === "explicit_zero"
                ? "0 yrs professional experience"
                : null],
            ["Required experience", exp.experience_range
              ? `${exp.experience_range[0]}–${exp.experience_range[1]} yrs`
              : exp.required_experience_minimum != null
                ? `Minimum ${exp.required_experience_minimum} yrs`
                : exp.status === "no_explicit_requirement"
                  ? "No explicit requirement"
                  : exp.status === "preferred_experience"
                    ? "Preferred, not mandatory"
                    : null],
            ["Experience difference", exp.delta_years != null
              ? `${exp.delta_years > 0 ? "+" : ""}${exp.delta_years} yrs`
              : exp.status === "information_missing"
                ? "Not applicable — information missing"
                : exp.status === "no_explicit_requirement" || exp.status === "preferred_experience"
                  ? "Not applicable"
                  : null],
          ]}
        />
        <StatusCard
          title="Qualification"
          icon="◇"
          data={qual}
          rows={[
            ["Candidate qualification", qual.candidate_qualification],
            ["Accepted qualifications", qual.accepted_qualifications?.length
              ? qual.accepted_qualifications.join(", ")
              : qual.required_qualification],
          ]}
        />
      </div>

      <article className="explanation-card">
        <header className="section-title">
          <span className="section-icon explanation-icon" aria-hidden="true">✦</span>
          <h3>Why this score</h3>
        </header>
        <p>{result.prediction_explanation}</p>
      </article>
    </section>
  );
}
