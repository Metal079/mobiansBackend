-- Operational incidents only; no prompts, images, credits, or queue edits.
CREATE TABLE IF NOT EXISTS public.image_worker_admission_state (
    worker_key text NOT NULL,
    model text NOT NULL,
    first_blocked_at timestamptz NOT NULL,
    last_blocked_at timestamptz NOT NULL,
    attempts bigint NOT NULL CHECK (attempts > 0),
    job_id text,
    reason text NOT NULL,
    resolved_at timestamptz,
    updated_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (worker_key, model)
);
