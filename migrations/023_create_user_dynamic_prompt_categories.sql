-- Migration: Add user-created dynamic prompt categories
-- Date: 2026-05-12

CREATE SCHEMA IF NOT EXISTS dynamic_prompt;

CREATE TABLE IF NOT EXISTS dynamic_prompt.custom_categories (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL REFERENCES public.users(id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    token TEXT NOT NULL UNIQUE,
    tags TEXT[] NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'private',
    source_category_id UUID REFERENCES dynamic_prompt.custom_categories(id) ON DELETE SET NULL,
    source_snapshot_updated_at TIMESTAMPTZ,
    upvote_count INTEGER NOT NULL DEFAULT 0,
    import_count INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT custom_categories_status_check
        CHECK (status IN ('private', 'public', 'hidden')),
    CONSTRAINT custom_categories_counts_check
        CHECK (upvote_count >= 0 AND import_count >= 0)
);

CREATE TABLE IF NOT EXISTS dynamic_prompt.custom_category_items (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    category_id UUID NOT NULL REFERENCES dynamic_prompt.custom_categories(id) ON DELETE CASCADE,
    value TEXT NOT NULL,
    display_order INTEGER NOT NULL DEFAULT 0,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (category_id, value)
);

CREATE TABLE IF NOT EXISTS dynamic_prompt.custom_category_votes (
    category_id UUID NOT NULL REFERENCES dynamic_prompt.custom_categories(id) ON DELETE CASCADE,
    user_id UUID NOT NULL REFERENCES public.users(id) ON DELETE CASCADE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (category_id, user_id)
);

CREATE TABLE IF NOT EXISTS dynamic_prompt.custom_category_imports (
    original_category_id UUID NOT NULL REFERENCES dynamic_prompt.custom_categories(id) ON DELETE CASCADE,
    imported_category_id UUID NOT NULL REFERENCES dynamic_prompt.custom_categories(id) ON DELETE CASCADE,
    user_id UUID NOT NULL REFERENCES public.users(id) ON DELETE CASCADE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (original_category_id, user_id),
    UNIQUE (imported_category_id)
);

CREATE INDEX IF NOT EXISTS idx_dynamic_prompt_custom_categories_status_created
    ON dynamic_prompt.custom_categories(status, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_dynamic_prompt_custom_categories_status_upvotes
    ON dynamic_prompt.custom_categories(status, upvote_count DESC, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_dynamic_prompt_custom_categories_status_imports
    ON dynamic_prompt.custom_categories(status, import_count DESC, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_dynamic_prompt_custom_categories_user_updated
    ON dynamic_prompt.custom_categories(user_id, updated_at DESC);

CREATE INDEX IF NOT EXISTS idx_dynamic_prompt_custom_categories_tags
    ON dynamic_prompt.custom_categories USING GIN(tags);

CREATE INDEX IF NOT EXISTS idx_dynamic_prompt_custom_items_category_order
    ON dynamic_prompt.custom_category_items(category_id, display_order)
    WHERE is_active;

CREATE INDEX IF NOT EXISTS idx_dynamic_prompt_custom_votes_user
    ON dynamic_prompt.custom_category_votes(user_id, created_at DESC);

COMMENT ON TABLE dynamic_prompt.custom_categories IS
    'User-created dynamic prompt wildcard categories. Public rows can be discovered and imported by other users.';
COMMENT ON TABLE dynamic_prompt.custom_category_items IS
    'Prompt choices belonging to user-created dynamic prompt categories.';