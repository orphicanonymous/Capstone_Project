import { useState, useRef } from "react";

export default function UploadZone({ onDetect, loading }) {
  const [dragging, setDragging] = useState(false);
  const [fileName, setFileName] = useState(null);
  const inputRef = useRef(null);

  const handle = (file) => {
    if (!file) return;
    setFileName(file.name);
    onDetect(file);
  };

  return (
    <div>
      <div
        onClick={() => inputRef.current.click()}
        onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => { e.preventDefault(); setDragging(false); handle(e.dataTransfer.files[0]); }}
        style={{
          border: `2px dashed ${dragging ? "#7c3aed" : "#2a2a3a"}`,
          borderRadius: 12,
          padding: "3rem 2rem",
          textAlign: "center",
          cursor: "pointer",
          background: dragging ? "#1a1230" : "#16161e",
          transition: "all 0.2s",
        }}
      >
        <div style={{ fontSize: 40, marginBottom: 12 }}>🎬</div>
        <p style={{ margin: 0, fontSize: 16, color: "#ccc" }}>
          {loading ? "Analyzing..." : "Drop video / audio here or click to browse"}
        </p>
        {fileName && !loading && (
          <p style={{ margin: "8px 0 0", fontSize: 13, color: "#7c3aed" }}>{fileName}</p>
        )}
        <p style={{ margin: "8px 0 0", fontSize: 12, color: "#555" }}>
          Supports MP4, AVI, MOV, MKV, WAV, MP3
        </p>
      </div>

      <input
        ref={inputRef}
        type="file"
        accept="video/*,audio/*"
        style={{ display: "none" }}
        onChange={(e) => handle(e.target.files[0])}
      />

      {loading && (
        <div style={{ marginTop: "1.5rem", textAlign: "center" }}>
          <div style={{ display: "inline-block", width: 40, height: 40, border: "3px solid #2a2a3a", borderTopColor: "#7c3aed", borderRadius: "50%", animation: "spin 0.8s linear infinite" }} />
          <p style={{ color: "#888", marginTop: 8, fontSize: 14 }}>
            Running forensic analysis — this may take 20–40 seconds…
          </p>
          <style>{`@keyframes spin { to { transform: rotate(360deg); } }`}</style>
        </div>
      )}
    </div>
  );
}
