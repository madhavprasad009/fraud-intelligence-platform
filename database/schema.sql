-- Works on PostgreSQL and SQLite
CREATE TABLE IF NOT EXISTS predictions (
    id               INTEGER PRIMARY KEY,        -- use SERIAL on PostgreSQL if you prefer
    txn_id           TEXT NOT NULL,
    created_at       TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    txn_type         TEXT NOT NULL,
    amount           DOUBLE PRECISION NOT NULL,
    name_orig        TEXT,
    name_dest        TEXT,
    fraud_probability DOUBLE PRECISION NOT NULL,
    decision         TEXT NOT NULL,              -- BLOCKED / REVIEW / APPROVED
    top_reasons      TEXT                        -- JSON list
);
CREATE INDEX IF NOT EXISTS idx_pred_decision ON predictions (decision);
CREATE INDEX IF NOT EXISTS idx_pred_dest ON predictions (name_dest);

-- Useful analyst queries
-- 1) Blocked amount today
-- SELECT SUM(amount) FROM predictions WHERE decision='BLOCKED' AND DATE(created_at)=CURRENT_DATE;
-- 2) Receivers with most flagged transfers
-- SELECT name_dest, COUNT(*) n FROM predictions WHERE decision<>'APPROVED' GROUP BY name_dest ORDER BY n DESC LIMIT 10;
