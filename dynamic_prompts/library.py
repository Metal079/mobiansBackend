from __future__ import annotations

from copy import deepcopy
from typing import Any


WILDCARD_SET_ID = "mobians-v1"
DEFAULT_PREVIEW_COUNT = 4

DEFAULT_WILDCARD_ITEMS: dict[str, list[str]] = {
    "mobian/characters": [
        "Sonic the hedgehog",
        "Amy Rose",
        "Tails the fox",
        "Knuckles the echidna",
        "Shadow the hedgehog",
        "Silver the hedgehog",
        "Blaze the cat",
        "Cream the rabbit",
        "Rouge the bat",
        "Big the cat",
        "Vector the crocodile",
        "Espio the chameleon",
        "Charmy the bee",
        "Mighty the armadillo",
        "Ray the flying squirrel",
        "Sally Acorn",
        "Bunnie Rabbot",
        "Whisper the wolf",
        "Tangle the lemur",
        "Surge the tenrec",
        "Lanolin the sheep",
        "Marine the Raccoon",
        "Metal Sonic",
        "Neo Metal Sonic",
        "Sage",
        "Nicole the Lynx",
        "Jet the hawk",
        "Wave the swallow",
        "Storm the albatross",
        "Mobian",
    ],
    "mobian/oc_types": [
        "blue hedgehog mobian",
        "red echidna guardian",
        "fox inventor mobian",
        "cat treasure hunter mobian",
        "wolf scout mobian",
        "rabbit hero mobian",
        "armadillo traveler mobian",
        "chameleon ninja mobian",
        "hawk racer mobian",
        "robot guardian",
        "android companion",
        "chaos-powered hero",
        "speedster original character",
        "gadgeteer original character",
        "forest ranger mobian",
    ],
    "mobian/expressions": [
        "confident smile",
        "determined stare",
        "playful grin",
        "focused expression",
        "bright cheerful look",
        "calm heroic pose",
        "curious glance",
        "excited grin",
        "brave expression",
        "friendly smile",
        "serious battle-ready look",
    ],
    "mobian/poses": [
        "running along a loop",
        "posing with a chaos emerald",
        "leaping over a spring pad",
        "standing on a cliff edge",
        "skating through sparks",
        "holding a glowing gadget",
        "ready for a race",
        "landing from a jump",
        "pointing toward the horizon",
        "charging up with energy",
        "balancing on a rail",
        "celebrating a victory",
    ],
    "mobian/outfits": [
        "adventurer jacket",
        "racing gloves",
        "cozy hoodie",
        "pilot scarf",
        "utility belt",
        "sleek hero suit",
        "festival outfit",
        "engineer goggles",
        "light armor pieces",
        "colorful sneakers",
        "team jacket",
        "travel cloak",
    ],
    "mobian/scenes": [
        "Green Hill inspired meadow",
        "neon city rooftop",
        "ancient ruins with glowing gems",
        "sunset beach boardwalk",
        "floating island temple",
        "workshop full of gadgets",
        "crystal cave path",
        "speedway track at dusk",
        "forest trail with ring monitors",
        "snowy mountain overlook",
        "airship deck above the clouds",
        "arcade-lit city street",
    ],
    "mobian/styles": [
        "clean anime illustration",
        "dynamic comic cover",
        "colorful cel shaded art",
        "polished character concept art",
        "expressive game splash art",
        "soft painterly illustration",
        "bold lineart with vibrant colors",
        "storybook adventure illustration",
        "high-energy action poster",
        "retro game promo art",
    ],
    "mobian/lighting": [
        "golden hour lighting",
        "cinematic rim light",
        "bright daylight",
        "soft studio lighting",
        "dramatic backlight",
        "neon glow",
        "warm sunset glow",
        "cool moonlit atmosphere",
        "sparkling energy highlights",
        "clear sky lighting",
    ],
    "mobian/quality": [
        "high detail",
        "clean linework",
        "sharp focus",
        "vibrant colors",
        "polished shading",
        "balanced composition",
        "expressive character design",
        "crisp details",
        "clear silhouette",
        "smooth rendering",
    ],
}

DEFAULT_CATEGORIES = [
    {
        "id": "mobian/characters",
        "label": "Characters",
        "token": "_mobian/characters_",
        "description": "Recognized Mobian and Sonic character names.",
    },
    {
        "id": "mobian/oc_types",
        "label": "OC Types",
        "token": "_mobian/oc_types_",
        "description": "Original-character starting points and silhouettes.",
    },
    {
        "id": "mobian/expressions",
        "label": "Expressions",
        "token": "_mobian/expressions_",
        "description": "Readable face and mood cues.",
    },
    {
        "id": "mobian/poses",
        "label": "Actions",
        "token": "_mobian/poses_",
        "description": "Action ideas that work well for character generation.",
    },
    {
        "id": "mobian/outfits",
        "label": "Outfits",
        "token": "_mobian/outfits_",
        "description": "SFW outfit and accessory prompts.",
    },
    {
        "id": "mobian/scenes",
        "label": "Scenes",
        "token": "_mobian/scenes_",
        "description": "Backgrounds and locations for prompt variety.",
    },
    {
        "id": "mobian/styles",
        "label": "Styles",
        "token": "_mobian/styles_",
        "description": "Visual direction without naming specific artists.",
    },
    {
        "id": "mobian/lighting",
        "label": "Lighting",
        "token": "_mobian/lighting_",
        "description": "Lighting and camera mood modifiers.",
    },
    {
        "id": "mobian/quality",
        "label": "Quality",
        "token": "_mobian/quality_",
        "description": "Safe quality modifiers for polished results.",
    },
]

DEFAULT_STARTER_TEMPLATES = [
    {
        "id": "character-spotlight",
        "name": "Character Spotlight",
        "description": "A clean character prompt with pose, scene, and finish.",
        "token": "__mobian/character-spotlight__",
        "template": "_mobian/characters_, _mobian/expressions_, _mobian/poses_, _mobian/scenes_, _mobian/styles_, _mobian/lighting_, _mobian/quality_",
    },
    {
        "id": "oc-builder",
        "name": "OC Builder",
        "description": "Build a fresh Mobian OC with a readable outfit and setting.",
        "token": "__mobian/oc-builder__",
        "template": "_mobian/oc_types_, _mobian/expressions_, wearing _mobian/outfits_, _mobian/poses_, _mobian/scenes_, _mobian/styles_, _mobian/quality_",
    },
    {
        "id": "style-sampler",
        "name": "Style Sampler",
        "description": "Try one character across styles and lighting choices.",
        "token": "__mobian/style-sampler__",
        "template": "{Sonic the hedgehog|Amy Rose|Tails the fox|Shadow the hedgehog}, {heroic|cheerful|focused} portrait, _mobian/styles_, _mobian/lighting_, _mobian/quality_",
    },
    {
        "id": "scene-randomizer",
        "name": "Scene Randomizer",
        "description": "Quick background-driven ideas for when the prompt box feels empty.",
        "token": "__mobian/scene-randomizer__",
        "template": "_mobian/characters_ in _mobian/scenes_, {wide shot|medium shot|portrait framing}, _mobian/lighting_, _mobian/styles_, _mobian/quality_",
    },
]

SYNTAX_EXAMPLES = [
    {
        "label": "Variants",
        "template": "A {heroic|playful|dramatic} Sonic-style portrait",
    },
    {
        "label": "Wildcards",
        "template": "_mobian/characters_, _mobian/poses_, _mobian/scenes_",
    },
    {
        "label": "Pick Two",
        "template": "{2$$speed lines|sparkles|wind trail|motion blur}, _mobian/quality_",
    },
]


def wildcard_root_map(items_by_category: dict[str, list[str]] | None = None) -> dict[str, list[dict[str, list[str]]]]:
    source_items = DEFAULT_WILDCARD_ITEMS if items_by_category is None else items_by_category
    return {"": [deepcopy(source_items)]}


def public_library(
    categories: list[dict[str, Any]] | None = None,
    starter_templates: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    category_payload = []
    source_categories = DEFAULT_CATEGORIES if categories is None else categories
    source_starters = DEFAULT_STARTER_TEMPLATES if starter_templates is None else starter_templates

    for category in deepcopy(source_categories):
        category_id = category["id"]
        category.setdefault("examples", DEFAULT_WILDCARD_ITEMS.get(category_id, [])[:3])
        category_payload.append(category)

    return {
        "wildcard_set": WILDCARD_SET_ID,
        "categories": category_payload,
        "starter_templates": deepcopy(source_starters),
        "syntax_examples": deepcopy(SYNTAX_EXAMPLES),
        "defaults": {
            "preview_count": DEFAULT_PREVIEW_COUNT,
        },
    }
