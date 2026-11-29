import { useEffect, useState } from "react";
import ScoreRing from "./ScoreRing.jsx";

const SUIT_CLASS = {
  "Suitable": "good",
  "Partially Suitable": "warn",
  "Unsuitable": "bad",
};

// Each status gets its own label + color so "missing info" is never shown as a mismatch.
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

function StatusCard({ title, data, rows }) {
  const s = STATUS[data.status] || { label: data.status, cls: "neutral" };
  return (
    <div className="subcard">
      <div className="row between">
        <h3>{title}</h3>
        <span className={`badge ${s.cls}`}>{s.label}</span>
      </div>
      <dl>
        {rows.map(([k, v]) => (
          <div key={k} className="kv">
            <dt>{k}</dt>
            <dd>{v ?? <span className="muted">Information unavailable</span>}</dd>
          </div>
        ))}
      </dl>
      <p className="small">{data.assessment}</p>
    </div>
  );
}

export default function ResultPanel({ result, error, loading, onCancel }) {
  const messages = [
    "Analyzing resume and job requirements...",
    "Checking qualification compatibility...",
    "Evaluating skills and experience...",
    "Preparing your match report...",
  ];
  const [messageIndex, setMessageIndex] = useState(0);

  useEffect(() => {
    if (!loading) {
      setMessageIndex(0);
      return;
    }
    const interval = window.setInterval(() => {
      setMessageIndex((current) => (current + 1) % messages.length);
    }, 2600);
    return () => window.clearInterval(interval);
  }, [loading]);

  if (loading) return (
    <section className="card center analysis-loading" aria-live="polite">
      <div className="analysis-spinner" aria-hidden="true"><span /></div>
      <h2>Analyzing match</h2>
      <p className="muted">{messages[messageIndex]}</p>
      {onCancel && <button type="button" className="text-button" onClick={onCancel}>Cancel analysis</button>}
    </section>
  );

  if (error) {
    return (
      <section className="card">
        <div className="alert" role="alert"><strong>Could not analyze:</strong> {error}</div>
      </section>
    );
  }

  if (!result) {
    return (
      <section className="card center muted">
        <p>Add a resume and a job description, then click <strong>Analyze match</strong>.</p>
      </section>
    );
  }

  const exp = result.experience_assessment;
  const qual = result.qualification_assessment;

  return (
    <section className="card">
      <div className="hero">
        <ScoreRing score={result.matching_score} cls={SUIT_CLASS[result.suitability]} />
        <div>
          <span className={`badge big ${SUIT_CLASS[result.suitability]}`}>{result.suitability}</span>
          <p className="muted small">Match score</p>
        </div>
      </div>

      <div className="two">
        <div className="subcard">
          <h3>Matched skills ({result.matched_skills.length})</h3>
          {result.matched_skills.length ? (
            <div className="chips">{result.matched_skills.map((s) => <span key={s} className="chip good">{s}</span>)}</div>
          ) : <p className="muted small">No overlapping skills found.</p>}
        </div>
        <div className="subcard">
          <h3>Missing mandatory requirements ({result.missing_mandatory_requirements.length})</h3>
          {result.missing_mandatory_requirements.length ? (
            <div className="chips">{result.missing_mandatory_requirements.map((s) => <span key={s} className="chip bad">{s}</span>)}</div>
          ) : <p className="muted small">None: all identified mandatory skills are covered.</p>}
        </div>
      </div>

      <div className="two">
        <StatusCard
          title="Experience"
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
              ? `${exp.experience_range[0]}-${exp.experience_range[1]} yrs`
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
          data={qual}
          rows={[
            ["Candidate", qual.candidate_qualification],
            ["Accepted", qual.accepted_qualifications?.length
              ? qual.accepted_qualifications.join(", ")
              : qual.required_qualification],
          ]}
        />
      </div>
    </section>
  );
}
