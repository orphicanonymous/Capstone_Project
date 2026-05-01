export default function Header() {
  return (
    <header style={{
      background: "#16161e",
      borderBottom: "1px solid #2a2a3a",
      padding: "1rem 2rem",
      display: "flex",
      alignItems: "center",
      gap: "1rem"
    }}>
      <div style={{ width: 36, height: 36, background: "linear-gradient(135deg,#7c3aed,#2563eb)", borderRadius: 8 }} />
      <div>
        <h1 style={{ margin: 0, fontSize: 20, fontWeight: 600, color: "#fff" }}>Deep Trace</h1>
        <p style={{ margin: 0, fontSize: 12, color: "#888" }}>Forensic Detection of AI-Generated Audio-Video Content</p>
      </div>
    </header>
  );
}
