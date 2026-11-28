export default function ScoreRing({ score, cls }) {
  const r = 52;
  const c = 2 * Math.PI * r;
  const pct = Math.max(0, Math.min(100, score));
  return (
    <svg className={`ring ${cls}`} viewBox="0 0 120 120" role="img" aria-label={`Matching score ${score} out of 100`}>
      <circle cx="60" cy="60" r={r} className="ring-bg" />
      <circle
        cx="60" cy="60" r={r} className="ring-fg"
        strokeDasharray={`${(pct / 100) * c} ${c}`}
        transform="rotate(-90 60 60)"
      />
      <text x="60" y="58" textAnchor="middle" className="ring-num">{score}</text>
      <text x="60" y="76" textAnchor="middle" className="ring-sub">/ 100</text>
    </svg>
  );
}
