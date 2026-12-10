"""Bound the prompt text of a submitted generation job.

The generators' prompt parser takes time that grows with the square of the length of a run of blank
characters: prompts padded with up to 235,000 of them froze a worker for half an hour at a time. Runs of
65 or more blank characters are collapsed to one space, the same rule as the generator's own guard
(mobians_generator/gpu1_39/generation.py), so ordinary prompts pass through unchanged, byte for byte.
Text that is still longer than the limit is refused before anything is charged or queued. Regional prompts have
their own, lower limit (regional_payload.MAX_REGION_TEXT_CHARS), checked here for enabled settings so oversized
text is refused before any lookup; regional_payload validates everything else once the model is known.
"""
import json
import re

from fastapi import HTTPException

from regional_payload import MAX_REGION_TEXT_CHARS, REGIONAL_PREFIX

MAX_PROMPT_CHARS = 8000
_LONG_BLANK_RUN = re.compile(r"\s{65,}")
_REGION_FIELDS = ("prompt", "negative_prompt")


def collapse_long_blank_runs(text):
    if isinstance(text, str) and len(text) > 64:
        return _LONG_BLANK_RUN.sub(" ", text)
    return text


def _regions(config) -> list[dict]:
    regions = config.get("regions") if isinstance(config, dict) else None
    return [region for region in regions if isinstance(region, dict)] if isinstance(regions, list) else []


def _regional_control(job):
    """Regional settings a client sent inside control_image, or None when that field holds something else."""
    control = getattr(job, "control_image", None)
    if not isinstance(control, str) or not control.startswith(REGIONAL_PREFIX):
        return None
    try:
        return json.loads(control[len(REGIONAL_PREFIX):])
    except (ValueError, RecursionError):  # not JSON, or absurdly deep nesting: regional_payload refuses it
        return None


def _collapse_regions(config) -> bool:
    changed = False
    for region in _regions(config):
        for field in _REGION_FIELDS:
            cleaned = collapse_long_blank_runs(region.get(field))
            if cleaned != region.get(field):
                region[field], changed = cleaned, True
    return changed


def normalize_job_prompts(job) -> None:
    """Collapse padded blank runs in every prompt field of a job, in place."""
    job.prompt = collapse_long_blank_runs(job.prompt)
    job.negative_prompt = collapse_long_blank_runs(job.negative_prompt)
    dynamic = getattr(job, "dynamic_prompting", None)
    if dynamic is not None:
        dynamic.template = collapse_long_blank_runs(dynamic.template)
    _collapse_regions(getattr(job, "regional_prompting", None))
    control = _regional_control(job)
    if _collapse_regions(control):
        job.control_image = REGIONAL_PREFIX + json.dumps(control)


def validate_job_prompt_lengths(job, *, expanded: bool = False) -> None:
    """Refuse prompt text longer than the limit; call after normalize_job_prompts.

    With expanded=True only the text that dynamic prompts can lengthen is checked again: the prompt and the
    regional prompts.
    """
    def refuse(what: str, limit: int = MAX_PROMPT_CHARS) -> None:
        tail = " after dynamic prompts are expanded" if expanded else ""
        raise HTTPException(status_code=400, detail=f"{what} must be at most {limit:,} characters{tail}.")

    def too_long(text, limit: int = MAX_PROMPT_CHARS) -> bool:
        return isinstance(text, str) and len(text) > limit

    if too_long(job.prompt):
        refuse("Prompts")
    if not expanded:
        if too_long(job.negative_prompt):
            refuse("Negative prompts")
        dynamic = getattr(job, "dynamic_prompting", None)
        if dynamic is not None and too_long(dynamic.template):
            refuse("Dynamic prompt templates")
    for config in (getattr(job, "regional_prompting", None), _regional_control(job)):
        if not (isinstance(config, dict) and config.get("enabled")):
            continue  # disabled settings are never queued
        if any(too_long(region.get(field), MAX_REGION_TEXT_CHARS)
               for region in _regions(config) for field in _REGION_FIELDS):
            refuse("Regional prompts", MAX_REGION_TEXT_CHARS)
