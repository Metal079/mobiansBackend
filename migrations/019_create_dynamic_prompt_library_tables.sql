-- Migration: Add database-backed dynamic prompt library
-- Date: 2026-05-05

CREATE SCHEMA IF NOT EXISTS dynamic_prompt;

CREATE TABLE IF NOT EXISTS dynamic_prompt.categories (
    id TEXT PRIMARY KEY,
    wildcard_set TEXT NOT NULL DEFAULT 'mobians-v1',
    label TEXT NOT NULL,
    token TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    display_order INTEGER NOT NULL DEFAULT 0,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS dynamic_prompt.items (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    category_id TEXT NOT NULL REFERENCES dynamic_prompt.categories(id) ON DELETE CASCADE,
    value TEXT NOT NULL,
    display_order INTEGER NOT NULL DEFAULT 0,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (category_id, value)
);

CREATE TABLE IF NOT EXISTS dynamic_prompt.starter_templates (
    id TEXT PRIMARY KEY,
    wildcard_set TEXT NOT NULL DEFAULT 'mobians-v1',
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    token TEXT,
    template TEXT NOT NULL,
    display_order INTEGER NOT NULL DEFAULT 0,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_dynamic_prompt_items_category_order
    ON dynamic_prompt.items(category_id, display_order)
    WHERE is_active;

CREATE INDEX IF NOT EXISTS idx_dynamic_prompt_starters_order
    ON dynamic_prompt.starter_templates(wildcard_set, display_order)
    WHERE is_active;

INSERT INTO dynamic_prompt.categories (id, wildcard_set, label, token, description, display_order, is_active)
VALUES
    ('mobian/characters', 'mobians-v1', 'Characters', '_mobian/characters_', 'Recognized Mobian and Sonic character names.', 10, TRUE),
    ('mobian/oc_types', 'mobians-v1', 'OC Types', '_mobian/oc_types_', 'Original-character starting points and silhouettes.', 20, TRUE),
    ('mobian/expressions', 'mobians-v1', 'Expressions', '_mobian/expressions_', 'Readable face and mood cues.', 30, TRUE),
    ('mobian/poses', 'mobians-v1', 'Actions', '_mobian/poses_', 'Action ideas that work well for character generation.', 40, TRUE),
    ('mobian/outfits', 'mobians-v1', 'Outfits', '_mobian/outfits_', 'SFW outfit and accessory prompts.', 50, TRUE),
    ('mobian/scenes', 'mobians-v1', 'Scenes', '_mobian/scenes_', 'Backgrounds and locations for prompt variety.', 60, TRUE),
    ('mobian/styles', 'mobians-v1', 'Styles', '_mobian/styles_', 'Visual direction without naming specific artists.', 70, TRUE),
    ('mobian/lighting', 'mobians-v1', 'Lighting', '_mobian/lighting_', 'Lighting and camera mood modifiers.', 80, TRUE),
    ('mobian/quality', 'mobians-v1', 'Quality', '_mobian/quality_', 'Safe quality modifiers for polished results.', 90, TRUE)
ON CONFLICT (id) DO UPDATE SET
    wildcard_set = EXCLUDED.wildcard_set,
    label = EXCLUDED.label,
    token = EXCLUDED.token,
    description = EXCLUDED.description,
    display_order = EXCLUDED.display_order,
    updated_at = NOW();

WITH seeded_items(category_id, value, display_order) AS (
    VALUES
    ('mobian/characters', 'Sonic the hedgehog', 10),
    ('mobian/characters', 'Amy Rose', 20),
    ('mobian/characters', 'Tails the fox', 30),
    ('mobian/characters', 'Knuckles the echidna', 40),
    ('mobian/characters', 'Shadow the hedgehog', 50),
    ('mobian/characters', 'Silver the hedgehog', 60),
    ('mobian/characters', 'Blaze the cat', 70),
    ('mobian/characters', 'Cream the rabbit', 80),
    ('mobian/characters', 'Rouge the bat', 90),
    ('mobian/characters', 'Big the cat', 100),
    ('mobian/characters', 'Vector the crocodile', 110),
    ('mobian/characters', 'Espio the chameleon', 120),
    ('mobian/characters', 'Charmy the bee', 130),
    ('mobian/characters', 'Mighty the armadillo', 140),
    ('mobian/characters', 'Ray the flying squirrel', 150),
    ('mobian/characters', 'Sally Acorn', 160),
    ('mobian/characters', 'Bunnie Rabbot', 170),
    ('mobian/characters', 'Whisper the wolf', 180),
    ('mobian/characters', 'Tangle the lemur', 190),
    ('mobian/characters', 'Surge the tenrec', 200),
    ('mobian/characters', 'Lanolin the sheep', 210),
    ('mobian/characters', 'Marine the Raccoon', 220),
    ('mobian/characters', 'Metal Sonic', 230),
    ('mobian/characters', 'Neo Metal Sonic', 240),
    ('mobian/characters', 'Sage', 250),
    ('mobian/characters', 'Nicole the Lynx', 260),
    ('mobian/characters', 'Jet the hawk', 270),
    ('mobian/characters', 'Wave the swallow', 280),
    ('mobian/characters', 'Storm the albatross', 290),
    ('mobian/characters', 'Mobian', 300),
    ('mobian/oc_types', 'blue hedgehog mobian', 10),
    ('mobian/oc_types', 'red echidna guardian', 20),
    ('mobian/oc_types', 'fox inventor mobian', 30),
    ('mobian/oc_types', 'cat treasure hunter mobian', 40),
    ('mobian/oc_types', 'wolf scout mobian', 50),
    ('mobian/oc_types', 'rabbit hero mobian', 60),
    ('mobian/oc_types', 'armadillo traveler mobian', 70),
    ('mobian/oc_types', 'chameleon ninja mobian', 80),
    ('mobian/oc_types', 'hawk racer mobian', 90),
    ('mobian/oc_types', 'robot guardian', 100),
    ('mobian/oc_types', 'android companion', 110),
    ('mobian/oc_types', 'chaos-powered hero', 120),
    ('mobian/oc_types', 'speedster original character', 130),
    ('mobian/oc_types', 'gadgeteer original character', 140),
    ('mobian/oc_types', 'forest ranger mobian', 150),
    ('mobian/expressions', 'confident smile', 10),
    ('mobian/expressions', 'determined stare', 20),
    ('mobian/expressions', 'playful grin', 30),
    ('mobian/expressions', 'focused expression', 40),
    ('mobian/expressions', 'bright cheerful look', 50),
    ('mobian/expressions', 'calm heroic pose', 60),
    ('mobian/expressions', 'curious glance', 70),
    ('mobian/expressions', 'excited grin', 80),
    ('mobian/expressions', 'brave expression', 90),
    ('mobian/expressions', 'friendly smile', 100),
    ('mobian/expressions', 'serious battle-ready look', 110),
    ('mobian/poses', 'running along a loop', 10),
    ('mobian/poses', 'posing with a chaos emerald', 20),
    ('mobian/poses', 'leaping over a spring pad', 30),
    ('mobian/poses', 'standing on a cliff edge', 40),
    ('mobian/poses', 'skating through sparks', 50),
    ('mobian/poses', 'holding a glowing gadget', 60),
    ('mobian/poses', 'ready for a race', 70),
    ('mobian/poses', 'landing from a jump', 80),
    ('mobian/poses', 'pointing toward the horizon', 90),
    ('mobian/poses', 'charging up with energy', 100),
    ('mobian/poses', 'balancing on a rail', 110),
    ('mobian/poses', 'celebrating a victory', 120),
    ('mobian/outfits', 'adventurer jacket', 10),
    ('mobian/outfits', 'racing gloves', 20),
    ('mobian/outfits', 'cozy hoodie', 30),
    ('mobian/outfits', 'pilot scarf', 40),
    ('mobian/outfits', 'utility belt', 50),
    ('mobian/outfits', 'sleek hero suit', 60),
    ('mobian/outfits', 'festival outfit', 70),
    ('mobian/outfits', 'engineer goggles', 80),
    ('mobian/outfits', 'light armor pieces', 90),
    ('mobian/outfits', 'colorful sneakers', 100),
    ('mobian/outfits', 'team jacket', 110),
    ('mobian/outfits', 'travel cloak', 120),
    ('mobian/scenes', 'Green Hill inspired meadow', 10),
    ('mobian/scenes', 'neon city rooftop', 20),
    ('mobian/scenes', 'ancient ruins with glowing gems', 30),
    ('mobian/scenes', 'sunset beach boardwalk', 40),
    ('mobian/scenes', 'floating island temple', 50),
    ('mobian/scenes', 'workshop full of gadgets', 60),
    ('mobian/scenes', 'crystal cave path', 70),
    ('mobian/scenes', 'speedway track at dusk', 80),
    ('mobian/scenes', 'forest trail with ring monitors', 90),
    ('mobian/scenes', 'snowy mountain overlook', 100),
    ('mobian/scenes', 'airship deck above the clouds', 110),
    ('mobian/scenes', 'arcade-lit city street', 120),
    ('mobian/styles', 'clean anime illustration', 10),
    ('mobian/styles', 'dynamic comic cover', 20),
    ('mobian/styles', 'colorful cel shaded art', 30),
    ('mobian/styles', 'polished character concept art', 40),
    ('mobian/styles', 'expressive game splash art', 50),
    ('mobian/styles', 'soft painterly illustration', 60),
    ('mobian/styles', 'bold lineart with vibrant colors', 70),
    ('mobian/styles', 'storybook adventure illustration', 80),
    ('mobian/styles', 'high-energy action poster', 90),
    ('mobian/styles', 'retro game promo art', 100),
    ('mobian/lighting', 'golden hour lighting', 10),
    ('mobian/lighting', 'cinematic rim light', 20),
    ('mobian/lighting', 'bright daylight', 30),
    ('mobian/lighting', 'soft studio lighting', 40),
    ('mobian/lighting', 'dramatic backlight', 50),
    ('mobian/lighting', 'neon glow', 60),
    ('mobian/lighting', 'warm sunset glow', 70),
    ('mobian/lighting', 'cool moonlit atmosphere', 80),
    ('mobian/lighting', 'sparkling energy highlights', 90),
    ('mobian/lighting', 'clear sky lighting', 100),
    ('mobian/quality', 'high detail', 10),
    ('mobian/quality', 'clean linework', 20),
    ('mobian/quality', 'sharp focus', 30),
    ('mobian/quality', 'vibrant colors', 40),
    ('mobian/quality', 'polished shading', 50),
    ('mobian/quality', 'balanced composition', 60),
    ('mobian/quality', 'expressive character design', 70),
    ('mobian/quality', 'crisp details', 80),
    ('mobian/quality', 'clear silhouette', 90),
    ('mobian/quality', 'smooth rendering', 100)
)
INSERT INTO dynamic_prompt.items (category_id, value, display_order, is_active)
SELECT category_id, value, display_order, TRUE
FROM seeded_items
ON CONFLICT (category_id, value) DO UPDATE SET
    display_order = EXCLUDED.display_order,
    is_active = TRUE,
    updated_at = NOW();

INSERT INTO dynamic_prompt.starter_templates (id, wildcard_set, name, description, token, template, display_order, is_active)
VALUES
    ('character-spotlight', 'mobians-v1', 'Character Spotlight', 'A clean character prompt with pose, scene, and finish.', '__mobian/character-spotlight__', '_mobian/characters_, _mobian/expressions_, _mobian/poses_, _mobian/scenes_, _mobian/styles_, _mobian/lighting_, _mobian/quality_', 10, TRUE),
    ('oc-builder', 'mobians-v1', 'OC Builder', 'Build a fresh Mobian OC with a readable outfit and setting.', '__mobian/oc-builder__', '_mobian/oc_types_, _mobian/expressions_, wearing _mobian/outfits_, _mobian/poses_, _mobian/scenes_, _mobian/styles_, _mobian/quality_', 20, TRUE),
    ('style-sampler', 'mobians-v1', 'Style Sampler', 'Try one character across styles and lighting choices.', '__mobian/style-sampler__', '{Sonic the hedgehog|Amy Rose|Tails the fox|Shadow the hedgehog}, {heroic|cheerful|focused} portrait, _mobian/styles_, _mobian/lighting_, _mobian/quality_', 30, TRUE),
    ('scene-randomizer', 'mobians-v1', 'Scene Randomizer', 'Quick background-driven ideas for when the prompt box feels empty.', '__mobian/scene-randomizer__', '_mobian/characters_ in _mobian/scenes_, {wide shot|medium shot|portrait framing}, _mobian/lighting_, _mobian/styles_, _mobian/quality_', 40, TRUE)
ON CONFLICT (id) DO UPDATE SET
    wildcard_set = EXCLUDED.wildcard_set,
    name = EXCLUDED.name,
    description = EXCLUDED.description,
    token = EXCLUDED.token,
    template = EXCLUDED.template,
    display_order = EXCLUDED.display_order,
    updated_at = NOW();