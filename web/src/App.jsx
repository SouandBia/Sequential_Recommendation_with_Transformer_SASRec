// Owner: Student B
import React, { useEffect, useState } from "react";
import WatchHistoryPanel from "./components/WatchHistoryPanel.jsx";
import ModelComparisonGrid from "./components/ModelComparisonGrid.jsx";

const API_BASE = import.meta.env.VITE_API_URL || "";

export default function App() {
  const [health, setHealth] = useState(null);
  const [query, setQuery] = useState("");
  const [searchResults, setSearchResults] = useState([]);
  const [searching, setSearching] = useState(false);

  const [history, setHistory] = useState([]);
  const [result, setResult] = useState(null);
  const [loadingRecs, setLoadingRecs] = useState(false);
  const [error, setError] = useState("");

  // Check API health and checkpoint status once on mount
  useEffect(() => {
    fetch(`${API_BASE}/api/health`)
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (data) setHealth(data);
      })
      .catch(() => {
        setHealth(null);
      });
  }, []);

  // Search MovieLens-1M titles whenever the search box changes
  useEffect(() => {
    let cancelled = false;
    setSearching(true);
    const params = new URLSearchParams({ q: query, limit: "20" });

    fetch(`${API_BASE}/api/movies?${params.toString()}`)
      .then((res) => {
        if (!res.ok) throw new Error(`Movie search failed (${res.status})`);
        return res.json();
      })
      .then((movies) => {
        if (!cancelled) {
          setSearchResults(movies);
          setError("");
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setError(
            `Cannot reach FastAPI backend (${err.message}). Start it with: uvicorn api.main:app --reload`
          );
        }
      })
      .finally(() => {
        if (!cancelled) setSearching(false);
      });

    return () => {
      cancelled = true;
    };
  }, [query]);

  function handleAddMovie(movie) {
    setHistory((prev) => {
      if (prev.some((m) => m.item_id === movie.item_id)) {
        return prev;
      }
      return [...prev, movie];
    });
  }

  function handleMoveMovie(index, delta) {
    setHistory((prev) => {
      const target = index + delta;
      if (target < 0 || target >= prev.length) return prev;
      const copy = [...prev];
      const [moved] = copy.splice(index, 1);
      copy.splice(target, 0, moved);
      return copy;
    });
  }

  function handleRemoveMovie(index) {
    setHistory((prev) => prev.filter((_, idx) => idx !== index));
  }

  function handleClearHistory() {
    setHistory([]);
    setResult(null);
  }

  async function handleGetRecommendations() {
    if (history.length === 0) return;
    setLoadingRecs(true);
    setError("");
    try {
      const response = await fetch(`${API_BASE}/api/recommend`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          history_ids: history.map((m) => m.item_id),
          top_k: 10,
        }),
      });
      if (!response.ok) {
        const text = await response.text();
        throw new Error(text || `Request failed (${response.status})`);
      }
      const data = await response.json();
      setResult(data);
    } catch (err) {
      setError(`Failed to fetch recommendations: ${err.message}`);
    } finally {
      setLoadingRecs(false);
    }
  }

  const allModelsLoaded =
    health &&
    health.models_loaded &&
    health.models_loaded.sasrec &&
    health.models_loaded.gru4rec &&
    health.models_loaded.popular;

  return (
    <div className="app-shell">
      <header className="top-header">
        <div className="header-title-group">
          <h1>MovieLens-1M Sequential Recommendation Demo</h1>
          <p className="header-subtitle">
            Team 39 (Project 8) · SASRec vs. GRU4Rec vs. Most-Popular · Full-Catalog Top-10
          </p>
        </div>

        <div className="header-badges">
          {health && (
            <span className={`status-pill ${allModelsLoaded ? "live" : "mock"}`}>
              {allModelsLoaded
                ? `Live Checkpoints (${health.catalog_size.toLocaleString()} movies)`
                : `Fallback Mode (${health.catalog_size.toLocaleString()} movies)`}
            </span>
          )}
          <span className="latency-badge">
            Latency: {result ? `${result.latency_ms.toFixed(2)} ms` : "-- ms"}
          </span>
        </div>
      </header>

      <main className="dashboard-layout">
        <WatchHistoryPanel
          query={query}
          onQueryChange={setQuery}
          searchResults={searchResults}
          searching={searching}
          history={history}
          onAddMovie={handleAddMovie}
          onMoveMovie={handleMoveMovie}
          onRemoveMovie={handleRemoveMovie}
          onClearHistory={handleClearHistory}
          onGetRecommendations={handleGetRecommendations}
          loadingRecs={loadingRecs}
          attention={result ? result.attention : null}
        />

        <div>
          {error && <div className="error-banner">{error}</div>}
          <ModelComparisonGrid result={result} loading={loadingRecs} />
        </div>
      </main>
    </div>
  );
}
