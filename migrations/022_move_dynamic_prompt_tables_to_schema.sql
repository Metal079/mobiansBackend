-- Migration: Move dynamic prompt tables into their own schema
-- Date: 2026-05-12
-- Description: Preserves existing dynamic prompt data if migrations 019 or 021 were already run before the schema split.

CREATE SCHEMA IF NOT EXISTS dynamic_prompt;

DO $$
BEGIN
    IF to_regclass('public.dynamic_prompt_categories') IS NOT NULL
        AND to_regclass('dynamic_prompt.categories') IS NULL THEN
        ALTER TABLE public.dynamic_prompt_categories SET SCHEMA dynamic_prompt;
        ALTER TABLE dynamic_prompt.dynamic_prompt_categories RENAME TO categories;
    END IF;

    IF to_regclass('public.dynamic_prompt_items') IS NOT NULL
        AND to_regclass('dynamic_prompt.items') IS NULL THEN
        ALTER TABLE public.dynamic_prompt_items SET SCHEMA dynamic_prompt;
        ALTER TABLE dynamic_prompt.dynamic_prompt_items RENAME TO items;
    END IF;

    IF to_regclass('public.dynamic_prompt_starter_templates') IS NOT NULL
        AND to_regclass('dynamic_prompt.starter_templates') IS NULL THEN
        ALTER TABLE public.dynamic_prompt_starter_templates SET SCHEMA dynamic_prompt;
        ALTER TABLE dynamic_prompt.dynamic_prompt_starter_templates RENAME TO starter_templates;
    END IF;

    IF to_regclass('public.dynamic_prompt_templates') IS NOT NULL
        AND to_regclass('dynamic_prompt.templates') IS NULL THEN
        ALTER TABLE public.dynamic_prompt_templates SET SCHEMA dynamic_prompt;
        ALTER TABLE dynamic_prompt.dynamic_prompt_templates RENAME TO templates;
    END IF;

    IF to_regclass('public.dynamic_prompt_template_votes') IS NOT NULL
        AND to_regclass('dynamic_prompt.template_votes') IS NULL THEN
        ALTER TABLE public.dynamic_prompt_template_votes SET SCHEMA dynamic_prompt;
        ALTER TABLE dynamic_prompt.dynamic_prompt_template_votes RENAME TO template_votes;
    END IF;

    IF to_regclass('public.dynamic_prompt_template_imports') IS NOT NULL
        AND to_regclass('dynamic_prompt.template_imports') IS NULL THEN
        ALTER TABLE public.dynamic_prompt_template_imports SET SCHEMA dynamic_prompt;
        ALTER TABLE dynamic_prompt.dynamic_prompt_template_imports RENAME TO template_imports;
    END IF;
END $$;

COMMENT ON SCHEMA dynamic_prompt IS
    'Dynamic prompt library and community prompt sharing objects.';