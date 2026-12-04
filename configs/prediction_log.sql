CREATE TABLE IF NOT EXISTS prediction_log (
    request_id uuid NOT NULL,
    position integer NOT NULL CHECK (position >= 0),
    created_at timestamptz NOT NULL DEFAULT now(),
    model_version text NOT NULL,
    cancel_proba double precision NOT NULL CHECK (cancel_proba BETWEEN 0 AND 1),
    risk_segment text NOT NULL CHECK (risk_segment IN ('low', 'medium', 'high')),
    action text NOT NULL CHECK (action IN ('standard', 'reminder', 'prepayment')),
    PRIMARY KEY (request_id, position)
);
