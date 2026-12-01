import { StrictMode, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter, NavLink, Route, Routes, useLocation } from "react-router-dom";
import "./styles.css";
import Advisor from "./pages/Advisor";
import Compare from "./pages/Compare";
import Dashboard from "./pages/Dashboard";
import DatasetDetail from "./pages/DatasetDetail";
import Datasets from "./pages/Datasets";
import Hardware from "./pages/Hardware";
import JobPage from "./pages/Job";
import Models from "./pages/Models";
import NewExperiment from "./pages/NewExperiment";
import ResultDetail from "./pages/ResultDetail";
import Results from "./pages/Results";
import Settings, { applyTheme, savedTheme } from "./pages/Settings";
import { ErrorBoundary } from "./ui";

const NAV: [string, string][] = [
  ["/", "Dashboard"],
  ["/datasets", "Datasets"],
  ["/models", "Models"],
  ["/experiments/new", "New experiment"],
  ["/results", "History"],
  ["/advisor", "Advisor"],
  ["/hardware", "Hardware"],
  ["/settings", "Settings & docs"],
];

function NotFound() {
  return (
    <div>
      <h1>Page not found</h1>
      <p>
        <NavLink to="/">Back to the dashboard</NavLink>
      </p>
    </div>
  );
}

function App() {
  const [menuOpen, setMenuOpen] = useState(false);
  useEffect(() => applyTheme(savedTheme()), []);
  return (
    <BrowserRouter>
      <a className="skip-link" href="#main">
        Skip to content
      </a>
      <div className="shell">
        <aside className={menuOpen ? "sidebar open" : "sidebar"}>
          <div className="brand">
            <span className="brand-mark" aria-hidden>
              ◆
            </span>{" "}
            MetaPerformance<wbr />Analyzer
          </div>
          <button className="menu-toggle" aria-expanded={menuOpen} aria-controls="nav" onClick={() => setMenuOpen(!menuOpen)}>
            Menu
          </button>
          <nav id="nav" aria-label="Main">
            {NAV.map(([to, label]) => (
              <NavLink key={to} to={to} end={to === "/"} onClick={() => setMenuOpen(false)}>
                {label}
              </NavLink>
            ))}
          </nav>
        </aside>
        <main id="main" tabIndex={-1}>
          <Pages />
        </main>
      </div>
    </BrowserRouter>
  );
}

function Pages() {
  const loc = useLocation();
  return (
    <ErrorBoundary resetKey={loc.pathname}>
          <Routes>
            <Route path="/" element={<Dashboard />} />
            <Route path="/datasets" element={<Datasets />} />
            <Route path="/datasets/:id" element={<DatasetDetail />} />
            <Route path="/models" element={<Models />} />
            <Route path="/experiments/new" element={<NewExperiment />} />
            <Route path="/jobs/:id" element={<JobPage />} />
            <Route path="/results" element={<Results />} />
            <Route path="/results/:id" element={<ResultDetail />} />
            <Route path="/compare" element={<Compare />} />
            <Route path="/advisor" element={<Advisor />} />
            <Route path="/hardware" element={<Hardware />} />
            <Route path="/settings" element={<Settings />} />
            <Route path="*" element={<NotFound />} />
          </Routes>
    </ErrorBoundary>
  );
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
