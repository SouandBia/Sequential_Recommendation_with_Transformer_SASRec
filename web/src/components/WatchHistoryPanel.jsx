// Owner: Student B
import React from "react";

export default function WatchHistoryPanel({
  query,
  onQueryChange,
  searchResults,
  searching,
  history,
  onAddMovie,
  onMoveMovie,
  onRemoveMovie,
  onClearHistory,
  onGetRecommendations,
  loadingRecs,
  attention,
}) {
  const historyIdSet = new Set(history.map((m) => m.item_id));

  return (
    <aside className="sidebar-stack">
      {/* MovieLens-1M Search Card */}
      <section className="panel-card">
        <h2 className="section-heading">1. Search MovieLens-1M</h2>
        <div className="search-box-wrap">
          <input
            type="text"
            className="search-input"
            value={query}
            onChange={(e) => onQueryChange(e.target.value)}
            placeholder="Type a title (e.g., Star Wars, Matrix, Toy Story)..."
            aria-label="Search MovieLens-1M movies"
          />
        </div>

        <div className="search-results">
          {searching ? (
            <div className="placeholder-state">Searching catalog...</div>
          ) : searchResults.length === 0 ? (
            <div className="placeholder-state">No matching titles found.</div>
          ) : (
            searchResults.map((movie) => {
              const alreadyAdded = historyIdSet.has(movie.item_id);
              return (
                <button
                  key={movie.item_id}
                  type="button"
                  className="search-result-row"
                  onClick={() => onAddMovie(movie)}
                >
                  <div>
                    <span className="search-result-title">{movie.title}</span>
                    <span className="search-result-genres">
                      {movie.genres.join(" · ") || "Uncategorized"}
                    </span>
                  </div>
                  <span className={`add-tag ${alreadyAdded ? "added" : ""}`}>
                    {alreadyAdded ? "Added" : "+ Add"}
                  </span>
                </button>
              );
            })
          )}
        </div>
      </section>

      {/* Ordered Watch History Card */}
      <section className="panel-card">
        <div className="history-header">
          <h2 className="section-heading" style={{ margin: 0 }}>
            2. Watch History (In Order)
          </h2>
          <span className="history-count">{history.length} movies</span>
        </div>

        {history.length === 0 ? (
          <div className="empty-hint">
            Add 1 or more movies in viewing order above. Sequence order directly changes
            SASRec and GRU4Rec predictions.
          </div>
        ) : (
          <ol className="history-list">
            {history.map((movie, index) => (
              <li key={`${movie.item_id}-${index}`} className="history-item">
                <span className="history-order">{index + 1}</span>
                <div className="history-meta">
                  <div className="history-title" title={movie.title}>
                    {movie.title}
                  </div>
                  <div className="history-genres">
                    {movie.genres.join(", ") || "No genres"}
                  </div>
                </div>
                <div className="history-controls">
                  <button
                    type="button"
                    className="icon-btn"
                    title="Move earlier"
                    disabled={index === 0}
                    onClick={() => onMoveMovie(index, -1)}
                  >
                    ↑
                  </button>
                  <button
                    type="button"
                    className="icon-btn"
                    title="Move later"
                    disabled={index === history.length - 1}
                    onClick={() => onMoveMovie(index, 1)}
                  >
                    ↓
                  </button>
                  <button
                    type="button"
                    className="icon-btn danger"
                    title="Remove movie"
                    onClick={() => onRemoveMovie(index)}
                  >
                    ×
                  </button>
                </div>
              </li>
            ))}
          </ol>
        )}

        <div className="history-actions">
          <button
            type="button"
            className="btn-primary"
            disabled={history.length === 0 || loadingRecs}
            onClick={onGetRecommendations}
          >
            {loadingRecs ? "Running Models..." : "Get Recommendations"}
          </button>
          <button
            type="button"
            className="btn-secondary"
            disabled={history.length === 0 || loadingRecs}
            onClick={onClearHistory}
          >
            Clear
          </button>
        </div>
      </section>

      {/* Optional SASRec Attention Weights Card */}
      {attention && attention.weights && attention.weights.length > 0 && (
        <section className="panel-card">
          <h2 className="section-heading">
            SASRec Attention (Layer {attention.layer}, Head {attention.head})
          </h2>
          <div className="attention-list">
            {attention.weights.map((weight, idx) => {
              const recentSlice = history.slice(-attention.weights.length);
              const movie = recentSlice[idx];
              const pct = Math.max(2, Math.min(100, Math.round(weight * 100)));
              return (
                <div key={idx} className="attention-row">
                  <div className="attention-label-row">
                    <span className="attention-movie">
                      {idx + 1}. {movie ? movie.title : `Position ${idx + 1}`}
                    </span>
                    <span className="attention-value">{weight.toFixed(3)}</span>
                  </div>
                  <div className="attention-track">
                    <div className="attention-fill" style={{ width: `${pct}%` }} />
                  </div>
                </div>
              );
            })}
          </div>
        </section>
      )}
    </aside>
  );
}
