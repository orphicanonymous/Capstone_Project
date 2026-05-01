export default function ResultCard({ result }) {
  const isFake   = result.verdict === "FAKE";
  const color    = isFake ? "#e74c3c" : "#2ecc71";
  const bgColor  = isFake ? "#1a0808" : "#081a0e";
  const borderC  = isFake ? "#c0392b" : "#27ae60";

  const ev = result.evidence || {};

  const scores = [
    { label: "Visual artifact score",   value: ev.visual_artifact_score   ?? 0 },
    { label: "Audio mismatch score",    value: ev.audio_mismatch_score    ?? 0 },
    { label: "rPPG biological signal",  value: ev.rppg_biological_score   ?? 0 },
    { label: "Lip sync consistency",    value: ev.lip_sync_score          ?? 0 },
  ];

  return (
    <div style={{ marginTop: "2rem" }}>
      {/* Verdict banner */}
      <div style={{
        background: bgColor,
        border: `1px solid ${borderC}`,
        borderRadius: 12,
        padding: "1.5rem 2rem",
        display: "flex",
        alignItems: "center",
        justifyContent: "space-between",
        flexWrap: "wrap",
        gap: "1rem",
      }}>
        <div>
          <div style={{ fontSize: 13, color: "#888", marginBottom: 4 }}>VERDICT</div>
          <div style={{ fontSize: 36, fontWeight: 700, color, letterSpacing: 2 }}>
            {result.verdict}
          </div>
          <div style={{ fontSize: 14, color: "#aaa", marginTop: 4 }}>
            {result.confidence}% confidence
          </div>
        </div>

        <div style={{ textAlign: "right" }}>
          <div style={{ fontSize: 13, color: "#888" }}>rPPG Score</div>
          <div style={{ fontSize: 24, fontWeight: 600, color: result.rppg_score > 0.3 ? "#2ecc71" : "#e74c3c" }}>
            {(result.rppg_score * 100).toFixed(1)}%
          </div>
          <div style={{ fontSize: 12, color: "#666" }}>
            {result.rppg_score > 0.3 ? "Biological signal detected" : "No heartbeat signal"}
          </div>
        </div>
      </div>

      {/* Evidence scores */}
      <div style={{ marginTop: "1.5rem", background: "#16161e", borderRadius: 12, padding: "1.5rem", border: "1px solid #2a2a3a" }}>
        <h3 style={{ margin: "0 0 1rem", fontSize: 15, color: "#ccc" }}>Forensic Evidence Breakdown</h3>
        {scores.map((s) => (
          <div key={s.label} style={{ marginBottom: "0.75rem" }}>
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 13, marginBottom: 4 }}>
              <span style={{ color: "#aaa" }}>{s.label}</span>
              <span style={{ color: s.value > 50 ? "#e74c3c" : "#2ecc71", fontWeight: 600 }}>{s.value.toFixed(1)}%</span>
            </div>
            <div style={{ height: 6, background: "#2a2a3a", borderRadius: 3, overflow: "hidden" }}>
              <div style={{
                height: "100%",
                width: `${s.value}%`,
                background: s.value > 50 ? "#e74c3c" : "#2ecc71",
                borderRadius: 3,
                transition: "width 0.6s ease",
              }} />
            </div>
          </div>
        ))}
      </div>

      {/* Heatmap */}
      {result.heatmap_url && (
        <div style={{ marginTop: "1.5rem", background: "#16161e", borderRadius: 12, padding: "1.5rem", border: "1px solid #2a2a3a" }}>
          <h3 style={{ margin: "0 0 1rem", fontSize: 15, color: "#ccc" }}>Artifact Heatmap (Grad-CAM)</h3>
          <img
            src={`http://localhost:8000${result.heatmap_url}`}
            alt="Grad-CAM Heatmap"
            style={{ width: "100%", maxWidth: 400, borderRadius: 8, display: "block" }}
          />
          <p style={{ margin: "8px 0 0", fontSize: 12, color: "#555" }}>
            Red regions = high artifact probability. Blue = low.
          </p>
        </div>
      )}

      {/* Summary */}
      {ev.summary && (
        <div style={{ marginTop: "1.5rem", padding: "1rem 1.5rem", background: "#16161e", border: "1px solid #2a2a3a", borderRadius: 12 }}>
          <p style={{ margin: 0, fontSize: 14, color: "#aaa", lineHeight: 1.6 }}>
            {ev.summary}
          </p>
        </div>
      )}
    </div>
  );
}
