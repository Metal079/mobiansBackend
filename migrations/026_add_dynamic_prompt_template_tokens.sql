-- Migration: Add inline template tokens and migrate category syntax
-- Date: 2026-05-22

CREATE SCHEMA IF NOT EXISTS dynamic_prompt;

ALTER TABLE dynamic_prompt.starter_templates
    ADD COLUMN IF NOT EXISTS token TEXT;

ALTER TABLE dynamic_prompt.templates
    ADD COLUMN IF NOT EXISTS token TEXT;

UPDATE dynamic_prompt.categories
SET token = '_' || TRIM(BOTH '_' FROM token) || '_',
    updated_at = NOW()
WHERE token ~ '^__[-A-Za-z0-9_/]+__$';

UPDATE dynamic_prompt.custom_categories
SET token = '_' || TRIM(BOTH '_' FROM token) || '_',
    token_aliases = '{}',
    updated_at = NOW()
WHERE token ~ '^__[-A-Za-z0-9_/]+__$';

UPDATE dynamic_prompt.starter_templates
SET token = '__mobian/' || id || '__',
    template = regexp_replace(template, '__([-A-Za-z0-9_/]+)__', '_\1_', 'g'),
    updated_at = NOW()
WHERE token IS NULL OR token = '';

UPDATE dynamic_prompt.templates
SET token = '__user-' || SUBSTRING(REPLACE(user_id::text, '-', '') FROM 1 FOR 8)
    || '/'
    || COALESCE(
        NULLIF(
            TRIM(BOTH '-' FROM REGEXP_REPLACE(LOWER(title), '[^a-z0-9]+', '-', 'g')),
            ''
        ),
        'template'
    )
    || '-'
    || SUBSTRING(REPLACE(id::text, '-', '') FROM 1 FOR 8)
    || '__',
    template = regexp_replace(template, '__([-A-Za-z0-9_/]+)__', '_\1_', 'g'),
    updated_at = NOW()
WHERE token IS NULL OR token = '';

ALTER TABLE dynamic_prompt.starter_templates
    ALTER COLUMN token SET NOT NULL;

ALTER TABLE dynamic_prompt.templates
    ALTER COLUMN token SET NOT NULL;

CREATE UNIQUE INDEX IF NOT EXISTS idx_dynamic_prompt_starter_templates_token
    ON dynamic_prompt.starter_templates(token);

CREATE UNIQUE INDEX IF NOT EXISTS idx_dynamic_prompt_templates_token
    ON dynamic_prompt.templates(token);
