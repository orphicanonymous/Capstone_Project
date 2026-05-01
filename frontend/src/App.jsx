import LandingPage from "./components/LandingPage";
import SplashCursor from "./components/SplashCursor";

export default function App() {
  return (
    <>
      <SplashCursor />
      <div className="app-content">
        <LandingPage />
      </div>
    </>
  );
}
