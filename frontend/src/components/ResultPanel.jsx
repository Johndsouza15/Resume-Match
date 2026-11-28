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
  information_missing: { label: "Information missing", cls: "neutral" },
  no_explicit_requirement: { label: "No explicit requirement", cls: "neutral" },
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
            <dd>{v ?? <span className="muted">not detected</span>}</dd>
          </div>
        ))}
      </dl>
      <p className="small">{data.assessment}</p>
    </div>
  );
}

export default function ResultPanel({ result, error, loading }) {
  if (loading) return <section className="card center muted">Analyzing…</section>;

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
            ["Candidate", exp.candidate_experience_years != null ? `${exp.candidate_experience_years} yrs` : null],
            ["Required", exp.required_experience_years != null ? `${exp.required_experience_years} yrs` : null],
            ["Difference", exp.delta_years != null ? `${exp.delta_years > 0 ? "+" : ""}${exp.delta_years} yrs` : null],
          ]}
        />
        <StatusCard
          title="Qualification"
          data={qual}
          rows={[
            ["Candidate", qual.candidate_qualification],
            ["Required", qual.required_qualification],
          ]}
        />
      </div>
    </section>
  );
}
