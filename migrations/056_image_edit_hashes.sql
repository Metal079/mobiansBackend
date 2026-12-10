-- Prompt lookup for shared edited images. Keep edits separate from hashes:
-- get_image_by_hash uses that original table to retrieve generation source pixels.
CREATE TABLE IF NOT EXISTS public.image_edit_hashes (
    job_id uuid NOT NULL,
    finished_images_index integer NOT NULL,
    hash bigint NOT NULL,
    instruction text NOT NULL,
    seed bigint,
    cfg double precision,
    model text NOT NULL,
    created_date timestamp without time zone NOT NULL DEFAULT now(),
    edit_provenance jsonb NOT NULL DEFAULT '{}'::jsonb,
    PRIMARY KEY (job_id, finished_images_index)
);

CREATE INDEX IF NOT EXISTS idx_image_edit_hashes_hash_bktree
    ON public.image_edit_hashes USING spgist (hash bktree_ops);
