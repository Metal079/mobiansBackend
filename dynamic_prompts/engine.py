from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from dynamicprompts.generators import CombinatorialPromptGenerator, RandomPromptGenerator
from dynamicprompts.generators.promptgenerator import GeneratorException
from dynamicprompts.wildcards import WildcardManager
from pyparsing import ParseBaseException

from .library import DEFAULT_PREVIEW_COUNT, WILDCARD_SET_ID, wildcard_root_map


MAX_TEMPLATE_LENGTH = 3000
MAX_PREVIEW_COUNT = 12
MAX_COMBINATORIAL_PROMPTS = 100
DEFAULT_MAX_GENERATIONS = 32
DEFAULT_SEED = 1


class DynamicPromptError(ValueError):
    pass


@dataclass(frozen=True)
class DynamicPromptExpansion:
    template: str
    expanded_prompt: str
    previews: list[str]
    seed: int
    mode: str
    selected_preview_index: int
    wildcard_set: str = WILDCARD_SET_ID

    def metadata(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "mode": self.mode,
            "seed": self.seed,
            "selected_preview_index": self.selected_preview_index,
            "wildcard_set": self.wildcard_set,
            "preview_count": len(self.previews),
        }


def _normalize_template(template: str | None) -> str:
    normalized = (template or "").strip()
    if not normalized:
        raise DynamicPromptError("Enter a dynamic prompt template first.")
    if len(normalized) > MAX_TEMPLATE_LENGTH:
        raise DynamicPromptError(
            f"Dynamic prompt templates are limited to {MAX_TEMPLATE_LENGTH} characters."
        )
    return normalized


def _normalize_mode(mode: str | None) -> str:
    normalized = (mode or "random").strip().lower()
    if normalized not in {"random", "combinatorial"}:
        raise DynamicPromptError("Dynamic prompt mode must be random or combinatorial.")
    return normalized


def _normalize_seed(seed: int | None) -> int:
    if seed is None:
        return DEFAULT_SEED
    try:
        return int(seed) % (2**32)
    except (TypeError, ValueError) as exc:
        raise DynamicPromptError("Dynamic prompt seed must be a number.") from exc


def _bounded_int(value: int | None, default: int, minimum: int, maximum: int, label: str) -> int:
    if value is None:
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise DynamicPromptError(f"{label} must be a number.") from exc
    return max(minimum, min(maximum, parsed))


def _wildcard_manager(root_map: dict[str, Any] | None = None) -> WildcardManager:
    return WildcardManager(root_map=root_map or wildcard_root_map())


def _random_previews(
    template: str,
    seed: int,
    preview_count: int,
    wildcard_root_map: dict[str, Any] | None = None,
) -> list[str]:
    unique_previews: list[str] = []
    seen_previews: set[str] = set()
    duplicate_fallbacks: list[str] = []
    attempt_limit = max(preview_count * 8, preview_count)
    wildcard_manager = _wildcard_manager(wildcard_root_map)

    for seed_offset in range(attempt_limit):
        generator = RandomPromptGenerator(
            wildcard_manager,
            seed=(seed + seed_offset) % (2**32),
        )
        generated = generator.generate(template, 1)
        if not generated:
            continue
        preview = generated[0]
        if preview in seen_previews:
            duplicate_fallbacks.append(preview)
            continue
        seen_previews.add(preview)
        unique_previews.append(preview)
        if len(unique_previews) >= preview_count:
            return unique_previews

    if len(unique_previews) < preview_count:
        remaining = preview_count - len(unique_previews)
        unique_previews.extend(duplicate_fallbacks[:remaining])

    return unique_previews


def preview_dynamic_prompt(
    template: str | None,
    mode: str | None = "random",
    seed: int | None = None,
    preview_count: int | None = DEFAULT_PREVIEW_COUNT,
    max_generations: int | None = DEFAULT_MAX_GENERATIONS,
    wildcard_root_map: dict[str, Any] | None = None,
) -> DynamicPromptExpansion:
    normalized_template = _normalize_template(template)
    normalized_mode = _normalize_mode(mode)
    normalized_seed = _normalize_seed(seed)
    normalized_count = _bounded_int(
        preview_count,
        DEFAULT_PREVIEW_COUNT,
        1,
        MAX_PREVIEW_COUNT,
        "Preview count",
    )
    normalized_max = _bounded_int(
        max_generations,
        DEFAULT_MAX_GENERATIONS,
        1,
        MAX_COMBINATORIAL_PROMPTS,
        "Max generations",
    )

    try:
        if normalized_mode == "combinatorial":
            generator = CombinatorialPromptGenerator(_wildcard_manager(wildcard_root_map))
            previews = generator.generate(normalized_template, max_prompts=normalized_max)
            previews = previews[:normalized_count]
        else:
            previews = _random_previews(
                normalized_template,
                normalized_seed,
                normalized_count,
                wildcard_root_map,
            )
    except (GeneratorException, OSError, ValueError) as exc:
        raise DynamicPromptError(str(exc) or "Unable to expand this dynamic prompt.") from exc
    except ParseBaseException as exc:
        # Unbalanced braces and similar typos: a user error (400), never an unhandled 500.
        raise DynamicPromptError(
            f"Dynamic prompt syntax error near character {int(getattr(exc, 'loc', 0) or 0) + 1}: "
            "check that every { has a matching } and options are separated by |."
        ) from exc
    except RuntimeError as exc:
        # NotImplementedError for some unsupported constructs (e.g. "${x=}"), RecursionError for deep nesting.
        raise DynamicPromptError("Unable to expand this dynamic prompt. Check its syntax.") from exc
    except KeyError as exc:
        # dynamicprompts raises KeyError for a variable used before it is set (e.g. "${color}" alone).
        raise DynamicPromptError(
            "This dynamic prompt uses a variable that is not defined; set it first, e.g. ${color={red|blue}}."
        ) from exc

    if not previews:
        raise DynamicPromptError("This template did not produce any prompt previews.")

    return DynamicPromptExpansion(
        template=normalized_template,
        expanded_prompt=previews[0],
        previews=previews,
        seed=normalized_seed,
        mode=normalized_mode,
        selected_preview_index=0,
    )


def expand_dynamic_prompt(
    template: str | None,
    config: dict[str, Any] | None = None,
    fallback_seed: int | None = None,
    wildcard_root_map: dict[str, Any] | None = None,
) -> DynamicPromptExpansion:
    config = config or {}
    selected_index = _bounded_int(
        config.get("selected_preview_index"),
        0,
        0,
        MAX_PREVIEW_COUNT - 1,
        "Selected preview",
    )
    preview_count = max(
        _bounded_int(
            config.get("preview_count"),
            DEFAULT_PREVIEW_COUNT,
            1,
            MAX_PREVIEW_COUNT,
            "Preview count",
        ),
        selected_index + 1,
    )
    seed = config.get("expansion_seed", fallback_seed)
    preview = preview_dynamic_prompt(
        template=template,
        mode=config.get("mode", "random"),
        seed=seed,
        preview_count=preview_count,
        max_generations=config.get("max_generations", DEFAULT_MAX_GENERATIONS),
        wildcard_root_map=wildcard_root_map,
    )

    if selected_index >= len(preview.previews):
        selected_index = 0

    return DynamicPromptExpansion(
        template=preview.template,
        expanded_prompt=preview.previews[selected_index],
        previews=preview.previews,
        seed=preview.seed,
        mode=preview.mode,
        selected_preview_index=selected_index,
    )