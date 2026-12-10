-- Migration: Add user-created community dynamic prompt templates
-- Date: 2026-05-07

CREATE SCHEMA IF NOT EXISTS dynamic_prompt;

CREATE TABLE IF NOT EXISTS dynamic_prompt.templates (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL REFERENCES public.users(id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    template TEXT NOT NULL,
    tags TEXT[] NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'private',
    rejection_reason TEXT,
    source_template_id UUID REFERENCES dynamic_prompt.templates(id) ON DELETE SET NULL,
    source_snapshot_updated_at TIMESTAMPTZ,
    upvote_count INTEGER NOT NULL DEFAULT 0,
    import_count INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    submitted_at TIMESTAMPTZ,
    approved_at TIMESTAMPTZ,
    hidden_at TIMESTAMPTZ,
    CONSTRAINT dynamic_prompt_templates_status_check
        CHECK (status IN ('private', 'pending', 'approved', 'rejected', 'hidden')),
    CONSTRAINT dynamic_prompt_templates_counts_check
        CHECK (upvote_count >= 0 AND import_count >= 0)
);

CREATE TABLE IF NOT EXISTS dynamic_prompt.template_votes (
    template_id UUID NOT NULL REFERENCES dynamic_prompt.templates(id) ON DELETE CASCADE,
    user_id UUID NOT NULL REFERENCES public.users(id) ON DELETE CASCADE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (template_id, user_id)
);

CREATE TABLE IF NOT EXISTS dynamic_prompt.template_imports (
    original_template_id UUID NOT NULL REFERENCES dynamic_prompt.templates(id) ON DELETE CASCADE,
    imported_template_id UUID NOT NULL REFERENCES dynamic_prompt.templates(id) ON DELETE CASCADE,
    user_id UUID NOT NULL REFERENCES public.users(id) ON DELETE CASCADE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (original_template_id, user_id),
    UNIQUE (imported_template_id)
);

CREATE INDEX IF NOT EXISTS idx_dynamic_prompt_templates_status_created
    ON dynamic_prompt.templates(status, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_dynamic_prompt_templates_status_upvotes
    ON dynamic_prompt.templates(status, upvote_count DESC, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_dynamic_prompt_templates_status_imports
    ON dynamic_prompt.templates(status, import_count DESC, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_dynamic_prompt_templates_user_updated
    ON dynamic_prompt.templates(user_id, updated_at DESC);

CREATE INDEX IF NOT EXISTS idx_dynamic_prompt_templates_tags
    ON dynamic_prompt.templates USING GIN(tags);

CREATE INDEX IF NOT EXISTS idx_dynamic_prompt_votes_user
    ON dynamic_prompt.template_votes(user_id, created_at DESC);

COMMENT ON TABLE dynamic_prompt.templates IS
    'User-created dynamic prompt templates. Public discovery is limited to approved rows.';
COMMENT ON TABLE dynamic_prompt.template_votes IS
    'One positive upvote per user per approved dynamic prompt template.';
COMMENT ON TABLE dynamic_prompt.template_imports IS
    'Snapshot imports from approved community templates into a user private library.';
