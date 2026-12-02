// Owner: Student B
import React from "react";

const MODEL_COLUMNS = [
  {
    key: "sasrec_recommendations",
    variant: "sasrec",
    title: "SASRec",
    badge: "Transformer",
    description: "Causal self-attention over full watch history (raw next-item logit)",
    isIntegerScore: false,
  },
  {
    key: "gru4rec_recommendations",
    variant: "gru4rec",
    title: "GRU4Rec",
    badge: "RNN Baseline",
    description: "Gated recurrent unit sequential baseline (raw next-item logit)",
    isIntegerScore: false,
  },
  {
    key: "popular_recommendations",
    variant: "popular",
    title: "Most-Popular",
    badge: "Frequency",
    description: "Global train-split interaction count (excludes already-watched items)",
    isIntegerScore: true,
  },
];

function formatScore(score, isIntegerScore) {
  if (typeof score !== "number" || Number.isNaN(score)) return "-";
  return isIntegerScore ? Math.round(score).toLocaleString() : score.toFixed(3);
}

export default function ModelComparisonGrid({ result, loading }) {
  return (
    <div className="comparison-grid">
      {MODEL_COLUMNS.map((col) => {
        const items = result ? result[col.key] || [] : [];
        return (
          <section key={col.key} className={`model-column ${col.variant}`}>
            <header className="model-column-header">
              <div className="model-header-top">
                <h2 className="model-name">{col.title}</h2>
                <span className={`model-chip ${col.variant}`}>{col.badge}</span>
              </div>
              <p className="model-desc">{col.description}</p>
            </header>

            {loading ? (
              <div className="placeholder-state">Scoring full catalog...</div>
            ) : items.length === 0 ? (
              <div className="placeholder-state">
                Add movies to Watch History and click{" "}
                <strong>Get Recommendations</strong> to compare Top-10 predictions.
              </div>
            ) : (
              <ol className="rec-list">
                {items.map((item, idx) => (
                  <li key={`${col.key}-${item.item_id}`} className="rec-row">
                    <div className="rec-left">
                      <span className="rec-rank">#{idx + 1}</span>
                      <div className="rec-info">
                        <div className="rec-title">{item.title}</div>
                        <div className="genre-row">
                          {(item.genres || []).map((genre) => (
                            <span key={genre} className="genre-chip">
                              {genre}
                            </span>
                          ))}
                        </div>
                      </div>
                    </div>
                    <div className="rec-score-box">
                      <span className="score-label">Model Score</span>
                      <span className="score-value">
                        {formatScore(item.score, col.isIntegerScore)}
                      </span>
                    </div>
                  </li>
                ))}
              </ol>
            )}
          </section>
        );
      })}
    </div>
  );
}
