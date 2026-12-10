-- Migration: Add custom category token aliases and identity-scoped primary tokens
-- Date: 2026-05-15

ALTER TABLE dynamic_prompt.custom_categories
    ADD COLUMN IF NOT EXISTS token_aliases TEXT[] NOT NULL DEFAULT '{}';

WITH category_inputs AS (
    SELECT
        c.id,
        c.user_id,
        c.token AS old_token,
        c.created_at,
        LEFT(
            CASE
                WHEN POSITION('@' IN COALESCE(TRIM(u.display_name), '')) = 0
                    THEN REGEXP_REPLACE(LOWER(TRIM(u.display_name)), '[^a-z0-9]+', '', 'g')
                ELSE ''
            END,
            32
        ) AS display_namespace,
        LEFT(
            REGEXP_REPLACE(
                LOWER(
                    CASE
                        WHEN POSITION('@' IN COALESCE(TRIM(u.username), '')) > 0
                            THEN SPLIT_PART(TRIM(u.username), '@', 1)
                        ELSE COALESCE(TRIM(u.username), '')
                    END
                ),
                '[^a-z0-9]+', '', 'g'
            ),
            32
        ) AS username_namespace,
        'user-' || REPLACE(LEFT(c.user_id::text, 9), '-', '') AS fallback_namespace,
        'user-' || REPLACE(LEFT(c.user_id::text, 13), '-', '') AS fallback_namespace_long,
        COALESCE(
            NULLIF(
                TRIM(BOTH '-' FROM LEFT(
                    REGEXP_REPLACE(
                        REGEXP_REPLACE(
                            LOWER(
                                CASE
                                    WHEN c.token ~ '^__custom/[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}__$'
                                        THEN c.title
                                    ELSE COALESCE(SUBSTRING(c.token FROM '^__custom/(.*)__$'), c.title)
                                END
                            ),
                            '[^a-z0-9]+', '-', 'g'
                        ),
                        '-+', '-', 'g'
                    ),
                    56
                )),
                ''
            ),
            'category'
        ) AS base_slug
    FROM dynamic_prompt.custom_categories c
    JOIN public.users u ON u.id = c.user_id
    WHERE c.token ~ '^__custom/.+__$'
), namespace_slugs AS (
    SELECT category_inputs.*
    FROM category_inputs
), user_inputs AS (
    SELECT
        user_id,
        display_namespace,
        username_namespace,
        fallback_namespace,
        fallback_namespace_long,
        MIN(created_at) AS first_category_at
    FROM namespace_slugs
    GROUP BY user_id, display_namespace, username_namespace, fallback_namespace, fallback_namespace_long
), raw_namespace_candidates AS (
    SELECT
        user_id,
        first_category_at,
        candidate_namespace,
        candidate_priority
    FROM user_inputs
    CROSS JOIN LATERAL (
        VALUES
            (display_namespace, 1),
            (username_namespace, 2),
            (fallback_namespace, 3),
            (fallback_namespace_long, 4)
    ) AS candidate(candidate_namespace, candidate_priority)
    WHERE candidate_namespace <> ''
      AND candidate_namespace NOT IN ('admin', 'api', 'community', 'custom', 'dynamic', 'dynamic-prompt', 'dynamic-prompts', 'mobian', 'public', 'system')
), namespace_candidates AS (
    SELECT
        user_id,
        candidate_namespace,
        MIN(candidate_priority) AS candidate_priority,
        MIN(first_category_at) AS first_category_at
    FROM raw_namespace_candidates
    GROUP BY user_id, candidate_namespace
), namespace_claims AS (
    SELECT
        namespace_candidates.*,
        ROW_NUMBER() OVER (
            PARTITION BY candidate_namespace
            ORDER BY candidate_priority, first_category_at, user_id
        ) AS namespace_claim_rank
    FROM namespace_candidates
), assigned_namespaces AS (
    SELECT user_id, candidate_namespace AS namespace_slug
    FROM (
        SELECT
            namespace_claims.*,
            ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY candidate_priority, candidate_namespace) AS user_choice_rank
        FROM namespace_claims
        WHERE namespace_claim_rank = 1
    ) ranked_claims
    WHERE user_choice_rank = 1
), missing_assigned_namespaces AS (
    SELECT
        user_id,
        'user-' || REPLACE(LEFT(user_id::text, 17), '-', '') AS namespace_slug
    FROM user_inputs
    WHERE NOT EXISTS (
        SELECT 1 FROM assigned_namespaces WHERE assigned_namespaces.user_id = user_inputs.user_id
    )
), final_assigned_namespaces AS (
    SELECT * FROM assigned_namespaces
    UNION ALL
    SELECT * FROM missing_assigned_namespaces
), category_slugs AS (
    SELECT
        namespace_slugs.id,
        namespace_slugs.old_token,
        namespace_slugs.base_slug,
        final_assigned_namespaces.namespace_slug,
        ROW_NUMBER() OVER (
            PARTITION BY final_assigned_namespaces.namespace_slug, namespace_slugs.base_slug
            ORDER BY namespace_slugs.created_at, namespace_slugs.id
        ) AS slug_rank
    FROM namespace_slugs
    JOIN final_assigned_namespaces ON final_assigned_namespaces.user_id = namespace_slugs.user_id
), reassigned_tokens AS (
    SELECT
        category_slugs.id,
        category_slugs.old_token,
        CASE
            WHEN category_slugs.slug_rank = 1 AND NOT EXISTS (
                SELECT 1
                FROM dynamic_prompt.custom_categories existing
                WHERE existing.id <> category_slugs.id
                  AND existing.token = '__' || category_slugs.namespace_slug || '/' || category_slugs.base_slug || '__'
            ) THEN '__' || category_slugs.namespace_slug || '/' || category_slugs.base_slug || '__'
            ELSE '__' || category_slugs.namespace_slug || '/' || LEFT(category_slugs.base_slug, 43) || '-' || REPLACE(LEFT(category_slugs.id::text, 13), '-', '') || '__'
        END AS new_token
    FROM category_slugs
)
UPDATE dynamic_prompt.custom_categories category
SET
    token = reassigned_tokens.new_token,
    token_aliases = ARRAY(
        SELECT DISTINCT alias_value
        FROM UNNEST(category.token_aliases || ARRAY[reassigned_tokens.old_token]) AS aliases(alias_value)
        WHERE alias_value <> reassigned_tokens.new_token
    ),
    updated_at = NOW()
FROM reassigned_tokens
WHERE category.id = reassigned_tokens.id;