"""Regional prompting payloads: one validator and normaliser for every model.

Contract: artifacts/regional_prompting_20261117/SPEC.md, sections 1 and 4.

A request carries its regions in ``regional_prompting`` (the site) or, from old API callers, in ``control_image`` as
``"__regional_prompting__:" + json``. Both are read here; an enabled ``regional_prompting`` wins, otherwise a prefixed
``control_image`` is used (that is what the queue used to store). Version 1 (no ``version`` key) and version 2 are
accepted and always come out as the canonical version-2 dict below, which also carries the version-1 fields
(``denoise_strength`` = strength, ``opacity`` = 1) so workers that only know version 1 keep working:

    {"enabled": True, "version": 2, "separation": "balanced", "layout_hints": False,
     "regions": [{"id", "name", "prompt", "negative_prompt", "x", "y", "width", "height", "strength",
                  "feather", "inherit_base_prompt", "denoise_strength", "opacity", "loras"}, ...]}

Anything malformed is refused with a 400 that names the region and the field. Unknown keys are dropped, so nothing
a client invents (file paths, masks, ...) reaches a worker. Regions whose prompt is empty, or whose strength is 0
("region off"), are removed; with none left the payload is ``{"enabled": False, "regions": []}``.

LoRAs per region (SDXL and Anima only, see ``model_supports_region_loras``): a request names catalog LoRAs by
``id`` / ``version_id``; ``resolve_region_loras`` looks every one up in ``lora_metadata`` and stores
``{"id", "version_id", "name", "version", "file_path", "strength"}`` from the database row (a client's file path,
name or version is never used). Other models drop them unread and the submit response says so.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

from fastapi import HTTPException

REGIONAL_PREFIX = "__regional_prompting__:"
CURRENT_VERSION = 2
MAX_REGIONS = 8
MAX_REGION_TEXT_CHARS = 4000
MAX_REGION_NAME_CHARS = 60
MAX_REGION_ID_CHARS = 40
SEPARATIONS = ("soft", "balanced", "strict")
DEFAULT_SEPARATION = "balanced"
_TOLERANCE = 1e-6  # client-side float noise just outside a range is clamped, not refused

# LoRAs per region (SDXL and Anima workers apply them inside their box only).
MAX_REGION_LORAS = 2              # per region
MAX_REGION_LORA_ENTRIES = 4       # per job, all regions together
# Job LoRAs + region-LoRA entries. The site's existing per-image LoRA limit is 3 (the LoRA panel's
# `selectedModelSettings.max_loras ?? 3`); a catalog row's own `max_loras` wins. Raise it here and the site follows
# (`/models` reports it as `regional.max_total_loras`).
DEFAULT_MAX_JOB_LORAS = 3
REGION_LORA_MIN_STRENGTH = 0.0
REGION_LORA_MAX_STRENGTH = 1.5    # the LoRA panel's strength slider range
DEFAULT_REGION_LORA_STRENGTH = 0.8
REGION_LORA_FAMILIES = ("sdxl", "anima")
_MAX_DB_ID = 2 ** 63 - 1          # bigint


@dataclass(frozen=True)
class RegionLimits:
    """Numeric and count limits for one model family (SPEC section 1).

    ``min_size`` / ``max_feather`` are what a request may send (the SPEC range, the same for every model); values
    outside them are refused. ``fit_min_size`` / ``fit_max_feather`` are what the family's workers take: accepted
    values are moved into that range instead of being refused (Kroma's version-1 worker fails a job on a box under 5%
    or an edge blend over 96 px, while the site's editor allows 3% and 160 px for every model).
    """
    max_regions: int = MAX_REGIONS
    max_text_chars: int = MAX_REGION_TEXT_CHARS
    min_size: float = 0.03
    max_feather: float = 160
    fit_min_size: float = 0.03
    fit_max_feather: float = 160


REGION_LIMITS = RegionLimits()


def disabled_payload() -> dict:
    return {"enabled": False, "regions": []}


class RegionalPayloadError(HTTPException):
    """A 400 with a message the site shows as it is."""

    def __init__(self, detail: str):
        super().__init__(status_code=400, detail=detail)


# ---------------------------------------------------------------------------------------------------------------
# Model capabilities (/models and the submit path share them)
# ---------------------------------------------------------------------------------------------------------------

# Job types each family applies regions to. These are the version-2 worker targets (SPEC 2.2/2.3: every standard
# job type). The backend must only ship after the workers that serve these models understand version 2; if one
# still runs version-1 code at deploy time, trim its family here (v1 SDXL drops regions for inpainting; v1 Anima
# also for img2img, upscale and the hires refine).
REGIONAL_JOB_TYPES = {
    "sdxl": ["txt2img", "img2img", "inpainting", "upscale", "txt2img_upscale"],
    "anima": ["txt2img", "img2img", "inpainting", "upscale", "txt2img_upscale"],
    "krea": ["txt2img", "img2img", "inpainting", "upscale", "txt2img_upscale"],
    "h3": ["txt2img"],      # MiniMax H3 Image in the model select makes pictures from a prompt only
}
# Feather (pixels) a region gets when it does not say: what each family's worker always assumed (SPEC section 1).
DEFAULT_FEATHER = {"sdxl": 6, "anima": 6, "krea": 32, "sd15": 6, "h3": 32}
# Version 2 (SPEC section 1): a missing feather means the editor's default, which both v2 workers also use.
# DEFAULT_FEATHER above is the version-1 meaning (what each family's v1 worker did with a missing value).
V2_DEFAULT_FEATHER = 24
# Families whose model reads every prompt in one pass with no negative pass (CFG 1): Krea 2 and MiniMax H3 Image.
# A region negative would do nothing there, and their text encoders read plain-language position hints.
ONE_PASS_FAMILIES = ("krea", "h3")


def regional_family(model_setting: Optional[dict]) -> str:
    """'krea', 'h3', 'anima', 'sd15' or 'sdxl' (Illustrious, SDXL, Pony and anything else) from the catalog row."""
    base = str((model_setting or {}).get("base_model") or "").strip().lower().replace(" ", "")
    if base.startswith("krea"):
        return "krea"
    if base.startswith("minimaxh3"):
        return "h3"
    if base.startswith("anima"):
        return "anima"
    if base in ("sd1.5", "sd15", "sd1"):
        return "sd15"
    return "sdxl"


def model_supports_regional(model_setting: Optional[dict]) -> bool:
    return bool((model_setting or {}).get("supports_regional_prompting"))


def default_feather_for(model_setting: Optional[dict]) -> int:
    return DEFAULT_FEATHER[regional_family(model_setting)]


def regional_job_types(model_setting: Optional[dict]) -> list[str]:
    if not model_supports_regional(model_setting):
        return []
    family = regional_family(model_setting)
    job_types = REGIONAL_JOB_TYPES.get(family, [])
    operations = (model_setting or {}).get("supported_operations")
    if isinstance(operations, list):
        job_types = [job_type for job_type in job_types if job_type in operations]
    return list(job_types)


def model_supports_region_loras(model_setting: Optional[dict]) -> bool:
    """LoRAs per region: the SDXL family and the Anima family (their workers apply them inside the box only)."""
    return (model_supports_regional(model_setting)
            and regional_family(model_setting) in REGION_LORA_FAMILIES
            and (model_setting or {}).get("supports_loras", True) is not False)


def max_job_loras(model_setting: Optional[dict]) -> int:
    """Most LoRAs one job may use, job LoRAs and region-LoRA entries together."""
    value = _as_float((model_setting or {}).get("max_loras"))
    if value is None or not math.isfinite(value) or value < 1:
        return DEFAULT_MAX_JOB_LORAS
    return int(value)


def regional_capabilities(model_setting: Optional[dict]) -> dict:
    """The per-model ``regional`` object of /models (SPEC 4.6)."""
    family = regional_family(model_setting)
    supported = model_supports_regional(model_setting)
    region_loras = model_supports_region_loras(model_setting)
    return {
        "supported": supported,
        "max_regions": MAX_REGIONS if supported else 0,
        # Krea 2 and MiniMax H3 Image run at CFG 1: there is no negative pass, so region negatives would do nothing.
        "negative_prompts": supported and family not in ONE_PASS_FAMILIES,
        # Plain-language position hints are read by the models with an LLM text encoder.
        # Only the Krea worker reads the payload flag; the Anima worker keeps hints behind a lab setting (GPU tests
        # 2026-11-17 found no gain with region masks on), so the editor shows the toggle for Krea and H3 only (the
        # H3 worker reads the same flag).
        "layout_hints": supported and family in ONE_PASS_FAMILIES,
        "job_types": regional_job_types(model_setting),
        # LoRAs per region (Krea 2 and models without regional support drop them, see resolve_region_loras).
        "region_loras": region_loras,
        "max_region_loras": MAX_REGION_LORAS if region_loras else 0,
        # Job LoRAs + region-LoRA entries per image (additive key; the site falls back to max_loras or 3).
        "max_total_loras": max_job_loras(model_setting),
    }


# ---------------------------------------------------------------------------------------------------------------
# Reading the request
# ---------------------------------------------------------------------------------------------------------------

def _enabled_flag(value: Any, where: str) -> bool:
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    raise RegionalPayloadError(f"{where}: enabled must be true or false.")


def _is_enabled_dict(value: Any) -> bool:
    return isinstance(value, dict) and value.get("enabled") not in (None, False, 0)


def parse_regional_control(control_image: Any) -> Any:
    """The JSON inside a prefixed control_image (any JSON value), or raise a 400 when it is not JSON."""
    try:
        return json.loads(control_image[len(REGIONAL_PREFIX):])
    except (ValueError, TypeError, RecursionError):  # RecursionError: absurdly deep nesting
        raise RegionalPayloadError("Regional prompt settings are not valid JSON.") from None


def is_regional_control(control_image: Any) -> bool:
    return isinstance(control_image, str) and control_image.startswith(REGIONAL_PREFIX)


def take_regional_input(job) -> tuple[Any, bool]:
    """Return (raw settings, present) for a job and consume a prefixed control_image.

    An enabled ``regional_prompting`` wins; otherwise a prefixed ``control_image`` is used (old API callers), and
    otherwise a disabled ``regional_prompting``. A prefixed ``control_image`` is always cleared from the job, so the
    queue only ever stores what this module produced. Any other ``control_image`` is left alone.
    """
    regional = getattr(job, "regional_prompting", None)
    control = getattr(job, "control_image", None)
    from_control = is_regional_control(control)
    if from_control:
        job.control_image = None
    if regional is not None and _is_enabled_dict(regional):
        return regional, True
    if from_control:
        return parse_regional_control(control), True
    if regional is not None:
        return regional, True
    return None, False


# ---------------------------------------------------------------------------------------------------------------
# Validation and normalisation
# ---------------------------------------------------------------------------------------------------------------

def _as_float(value: Any) -> Optional[float]:
    """A JSON number as a float (inf for an integer too large for one), or None for anything else."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        return float(value)
    except OverflowError:  # an integer with hundreds of digits
        return math.inf


def _number(region: dict, key: str, default: float, low: float, high: float, label: str) -> float:
    value = region.get(key)
    if value is None:
        return float(default)
    value = _as_float(value)
    if value is None:
        raise RegionalPayloadError(f"{label}: {key} must be a number.")
    if not math.isfinite(value):
        raise RegionalPayloadError(f"{label}: {key} must be a finite number.")
    if value < low - _TOLERANCE or value > high + _TOLERANCE:
        raise RegionalPayloadError(f"{label}: {key} must be between {low:g} and {high:g}.")
    return float(min(high, max(low, value)))  # float() even when a bound wins (max(0, 0.0) is the int 0)


def _text(region: dict, key: str, cap: int, label: str, what: str) -> str:
    value = region.get(key)
    if value is None:
        return ""
    if not isinstance(value, str):
        raise RegionalPayloadError(f"{label}: {what} must be text.")
    value = value.strip()
    if len(value) > cap:
        raise RegionalPayloadError(f"{label}: {what} must be at most {cap:,} characters.")
    return value


def _region_id(region: dict, index: int, label: str) -> str:
    value = region.get("id")
    if value is None or value == "":
        return f"r-{index + 1}"
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise RegionalPayloadError(f"{label}: id must be text.")
    # Ids only pair a region with the editor's box; a long one (old history entries) is cut, never refused.
    value = str(value).strip()[:MAX_REGION_ID_CHARS]
    return value or f"r-{index + 1}"


def _flag(value: Any, default: bool, message: str) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    raise RegionalPayloadError(message)


def _version(raw: dict) -> int:
    value = raw.get("version")
    if value is None:
        return 1
    if _as_float(value) in (1.0, 2.0):
        return int(value)
    raise RegionalPayloadError("Regional prompt settings: version must be 1 or 2.")


def _separation(raw: dict) -> str:
    value = raw.get("separation")
    if value is None:
        return DEFAULT_SEPARATION
    if isinstance(value, str) and value.strip().lower() in SEPARATIONS:
        return value.strip().lower()
    raise RegionalPayloadError("Regional prompt settings: separation must be soft, balanced or strict.")


def _lora_identifier(value: Any) -> Optional[int]:
    """A catalog id (a positive whole JSON number or digit string), None when absent; ValueError when unusable."""
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError
    if isinstance(value, str):
        value = value.strip()
        if not value.isdigit():
            raise ValueError
        number = int(value)
    elif isinstance(value, int):
        number = value
    elif isinstance(value, float) and math.isfinite(value) and value.is_integer():
        number = int(value)
    else:
        raise ValueError
    if not 0 < number <= _MAX_DB_ID:
        raise ValueError
    return number


def _short_text(value: Any) -> str:
    return value.strip()[:200] if isinstance(value, str) else ""


def _region_lora_requests(raw: Any, label: str) -> list[dict]:
    """The LoRAs a region asks for, as ``{"id", "version_id", "name", "version", "strength"}`` (not yet resolved).

    Only ``id`` / ``version_id`` and ``strength`` are used; ``name`` / ``version`` serve error messages until the
    database row replaces them. Entries at strength 0 do nothing and are left out (they would only be charged).
    """
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise RegionalPayloadError(f"{label}: loras must be a list.")
    if len(raw) > MAX_REGION_LORAS:
        raise RegionalPayloadError(
            f"{label}: use at most {MAX_REGION_LORAS} LoRAs per region (this one has {len(raw)}).")
    requests = []
    for entry in raw:
        if not isinstance(entry, dict):
            raise RegionalPayloadError(f"{label} LoRA: choose a LoRA from the catalog.")
        try:
            row_id = _lora_identifier(entry.get("id"))
            version_id = _lora_identifier(entry.get("version_id"))
        except ValueError:
            raise RegionalPayloadError(f"{label} LoRA: the LoRA id must be a whole number.") from None
        if row_id is None and version_id is None:
            raise RegionalPayloadError(f"{label} LoRA: choose a LoRA from the catalog.")
        strength = _number(entry, "strength", DEFAULT_REGION_LORA_STRENGTH, REGION_LORA_MIN_STRENGTH,
                           REGION_LORA_MAX_STRENGTH, f"{label} LoRA")
        if strength <= 0:
            continue
        requests.append({"id": row_id, "version_id": version_id, "name": _short_text(entry.get("name")),
                         "version": _short_text(entry.get("version")), "strength": strength})
    return requests


def count_requested_region_loras(raw: Any) -> int:
    """How many region LoRAs a raw request names (never raises: used for payloads that are dropped unread)."""
    try:
        regions = raw.get("regions") if isinstance(raw, dict) else None
        if not isinstance(regions, list):
            return 0
        return sum(len(region["loras"]) for region in regions[:MAX_REGIONS * 4]
                   if isinstance(region, dict) and isinstance(region.get("loras"), list))
    except Exception:
        return 0


def _normalize_region(region: Any, index: int, limits: RegionLimits, default_feather: float, version: int,
                      region_loras: bool = False) -> dict:
    label = f"Region {index + 1}"
    if not isinstance(region, dict):
        raise RegionalPayloadError(f"{label} must be an object with a prompt and a position.")
    region_id = _region_id(region, index, label)
    name = _text(region, "name", MAX_REGION_NAME_CHARS, label, "name")
    prompt = _text(region, "prompt", limits.max_text_chars, label, "prompt")
    negative = _text(region, "negative_prompt", limits.max_text_chars, label, "negative prompt")
    x = _number(region, "x", 0, 0, 1, label)
    y = _number(region, "y", 0, 0, 1, label)
    width = _number(region, "width", 0.25, limits.min_size, 1, label)
    height = _number(region, "height", 0.25, limits.min_size, 1, label)
    feather = _number(region, "feather", default_feather if version == 1 else V2_DEFAULT_FEATHER, 0,
                      limits.max_feather, label)
    denoise = _number(region, "denoise_strength", 1, 0, 1, label)
    opacity = _number(region, "opacity", 1, 0, 1, label)
    # Version 1 has no strength: it is denoise_strength * opacity. Version 2 sends strength (same default).
    strength = denoise * opacity if version == 1 else _number(region, "strength", denoise * opacity, 0, 1, label)
    inherit = _flag(region.get("inherit_base_prompt"), True, f"{label}: inherit_base_prompt must be true or false.")
    # Models without LoRAs per region drop them unread (the submit response says so).
    loras = _region_lora_requests(region.get("loras"), label) if region_loras else []
    # Accepted values the family's workers cannot take are moved into their range (see RegionLimits).
    width = max(width, float(limits.fit_min_size))
    height = max(height, float(limits.fit_min_size))
    feather = min(feather, float(limits.fit_max_feather))
    # Keep the box inside the image the way every client and worker always did: slide it back in.
    if x + width > 1:
        x = max(0.0, 1.0 - width)
    if y + height > 1:
        y = max(0.0, 1.0 - height)
    return {
        "id": region_id,
        "name": name,
        "prompt": prompt,
        "negative_prompt": negative,
        "x": x,
        "y": y,
        "width": width,
        "height": height,
        "strength": strength,
        "feather": int(round(feather)),
        "inherit_base_prompt": inherit,
        # Version-1 fields for workers that do not read strength yet.
        "denoise_strength": strength,
        "opacity": 1.0,
        # Requests here; resolve_region_loras replaces them with the catalog rows before the job is queued.
        "loras": loras,
    }


def _make_ids_unique(regions: list[dict]) -> None:
    """Give a repeated id a suffix, so the submit response can name each region (expanded_regions) unambiguously."""
    used: set = set()
    for index, region in enumerate(regions):
        candidate, attempt = region["id"], 0
        while candidate in used:
            attempt += 1
            tail = f"-{index + 1}" + (f"-{attempt}" if attempt > 1 else "")
            candidate = region["id"][:MAX_REGION_ID_CHARS - len(tail)] + tail
        region["id"] = candidate
        used.add(candidate)


@dataclass
class NormalizedRegional:
    payload: dict
    requested_enabled: bool = False
    removed_empty: int = 0
    removed_off: int = 0
    # 1-based position in the request of each kept region (messages name regions the way the request numbered them).
    region_numbers: list = field(default_factory=list)


def normalize_regional_payload(
    raw: Any,
    *,
    limits: RegionLimits = REGION_LIMITS,
    default_feather: float = DEFAULT_FEATHER["sdxl"],
    region_loras: bool = False,
) -> NormalizedRegional:
    """Validate version-1 or version-2 settings and return the canonical version-2 payload (or raise a 400).

    ``region_loras``: read the regions' LoRA requests (models with LoRAs per region); otherwise they are dropped
    unread and every region gets ``"loras": []``.
    """
    if raw is None:
        return NormalizedRegional(disabled_payload())
    if not isinstance(raw, dict):
        raise RegionalPayloadError("Regional prompt settings must be a JSON object.")
    if not _enabled_flag(raw.get("enabled"), "Regional prompt settings"):
        return NormalizedRegional(disabled_payload())
    version = _version(raw)
    if version == 1:
        # SPEC section 1: version 1 means balanced separation and no layout hints.
        separation, layout_hints = DEFAULT_SEPARATION, False
    else:
        separation = _separation(raw)
        layout_hints = _flag(raw.get("layout_hints"), False,
                             "Regional prompt settings: layout_hints must be true or false.")
    regions = raw.get("regions")
    if regions is None:
        regions = []
    if not isinstance(regions, list):
        raise RegionalPayloadError("Regional prompt settings: regions must be a list.")
    if len(regions) > limits.max_regions:
        raise RegionalPayloadError(
            f"Use at most {limits.max_regions} regions (this request has {len(regions)}).")
    clean = [_normalize_region(region, index, limits, default_feather, version, region_loras)
             for index, region in enumerate(regions)]
    numbers = [index + 1 for index, region in enumerate(clean) if region["prompt"] and region["strength"] > 0]
    kept = [region for region in clean if region["prompt"] and region["strength"] > 0]
    _make_ids_unique(kept)
    result = NormalizedRegional(
        disabled_payload(),
        requested_enabled=True,
        removed_empty=sum(1 for region in clean if not region["prompt"]),
        removed_off=sum(1 for region in clean if region["prompt"] and region["strength"] <= 0),
        region_numbers=numbers,
    )
    if kept:
        result.payload = {
            "enabled": True,
            "version": CURRENT_VERSION,
            "separation": separation,
            "layout_hints": layout_hints,
            "regions": kept,
        }
    return result


def payload_regions(payload: Any) -> list[dict]:
    """Regions of an enabled canonical payload (empty list otherwise)."""
    if not isinstance(payload, dict) or not payload.get("enabled"):
        return []
    regions = payload.get("regions")
    return [region for region in regions if isinstance(region, dict)] if isinstance(regions, list) else []


def remove_empty_regions(payload: Any) -> tuple[Any, int]:
    """Drop regions whose prompt became empty (after expansion or filtering); disable the payload if none remain."""
    regions = payload_regions(payload)
    if not regions:
        return payload, 0
    kept = [region for region in regions if str(region.get("prompt") or "").strip()]
    removed = len(regions) - len(kept)
    if not removed:
        return payload, 0
    if not kept:
        return disabled_payload(), removed
    return {**payload, "regions": kept}, removed


def regional_lora_entries(payload: Any) -> list[dict]:
    """Every region-LoRA entry of an enabled payload (each one is charged like a job LoRA)."""
    return [entry for region in payload_regions(payload)
            for entry in (region.get("loras") if isinstance(region.get("loras"), list) else [])]


def serialize_regional_payload(payload: Any) -> Optional[str]:
    """What generation_queue.control_image stores: the prefix + JSON for an enabled payload, else None."""
    regions = payload_regions(payload)
    if not regions:
        return None
    # Defensive: a region LoRA that resolve_region_loras did not resolve (no catalog file path) never reaches a worker.
    payload = {**payload, "regions": [
        {**region, "loras": [entry for entry in (region.get("loras") or [])
                             if isinstance(entry, dict) and entry.get("file_path")]}
        for region in regions]}
    return REGIONAL_PREFIX + json.dumps(payload, allow_nan=False)


# ---------------------------------------------------------------------------------------------------------------
# Submit-path bookkeeping (what the response reports, SPEC 4.5)
# ---------------------------------------------------------------------------------------------------------------

@dataclass
class RegionalOutcome:
    requested: bool = False
    removed_empty: int = 0
    removed_off: int = 0
    reason: Optional[str] = None
    expanded_ids: set = field(default_factory=set)  # regions whose text dynamic prompts expanded
    region_numbers: list = field(default_factory=list)  # request position of each kept region (for messages)
    region_loras_requested: int = 0                     # region LoRAs the request named
    region_loras_dropped: Optional[str] = None          # why all of them were dropped (e.g. model_not_supported)
    region_lora_duplicates: list = field(default_factory=list)  # region copies of job LoRAs that were dropped

    def response(self, payload: Any) -> dict:
        """The submit response's ``regional`` object for the payload that was queued."""
        regions = payload_regions(payload)
        answer = {"applied": bool(regions), "regions": len(regions), "removed_empty": self.removed_empty}
        if self.removed_off:
            answer["removed_off"] = self.removed_off
        if not regions:
            answer["reason"] = self.reason or "no_regions"
        if self.region_loras_requested:
            # Region-LoRA entries applied (what was charged), plus why any the request named were not.
            answer["region_loras"] = len(regional_lora_entries(payload))
            if self.region_loras_dropped:
                answer["region_loras_dropped"] = self.region_loras_dropped
            if self.region_lora_duplicates:
                answer["region_lora_duplicates"] = list(self.region_lora_duplicates)
        expanded = [{"id": region["id"], "prompt": region["prompt"], "negative_prompt": region["negative_prompt"]}
                    for region in regions if region.get("id") in self.expanded_ids]
        if expanded:
            # The text as queued (expanded, then filtered), so history can store what was generated.
            answer["expanded_regions"] = expanded
        return answer


def prepare_job_regional(
    job,
    model_setting: Optional[dict],
    *,
    limits: RegionLimits = REGION_LIMITS,
) -> RegionalOutcome:
    """Validate and normalise a job's regional settings in place for the model it will run on.

    Afterwards ``job.regional_prompting`` is the canonical payload (or None when the request had none) and a
    prefixed ``job.control_image`` is gone. Models without regional support get the payload disabled, unread.
    """
    supported = model_supports_regional(model_setting)
    unreadable = False
    try:
        raw, present = take_regional_input(job)
    except RegionalPayloadError:
        if supported:
            raise
        # The prefixed control_image is already consumed; an unsupported model never reads it (SPEC 4.4).
        raw, present, unreadable = None, True, True
    outcome = RegionalOutcome(requested=present)
    if not present:
        job.regional_prompting = None
        return outcome
    region_loras = model_supports_region_loras(model_setting)
    if _is_enabled_dict(raw):
        outcome.region_loras_requested = count_requested_region_loras(raw)
        if outcome.region_loras_requested and not region_loras:
            outcome.region_loras_dropped = "model_not_supported"
    if not supported:
        job.regional_prompting = disabled_payload()
        outcome.reason = "model_not_supported" if unreadable or _is_enabled_dict(raw) else "disabled"
        return outcome
    result = normalize_regional_payload(raw, limits=limits, default_feather=default_feather_for(model_setting),
                                        region_loras=region_loras)
    job.regional_prompting = result.payload
    outcome.removed_empty = result.removed_empty
    outcome.removed_off = result.removed_off
    outcome.region_numbers = result.region_numbers
    if not result.payload["enabled"]:
        outcome.reason = "no_regions" if result.requested_enabled else "disabled"
    return outcome


def restrict_regional_job_type(job, model_setting: Optional[dict], outcome: RegionalOutcome) -> None:
    """Disable the payload when the model does not apply regions to this job type."""
    if payload_regions(job.regional_prompting) and job.job_type not in regional_job_types(model_setting):
        job.regional_prompting = disabled_payload()
        outcome.reason = "job_type_not_supported"


# ---------------------------------------------------------------------------------------------------------------
# LoRAs per region: resolved from the catalog, checked against the model and the limits
# ---------------------------------------------------------------------------------------------------------------

# fetch_rows(version_ids, row_ids) -> rows of lora_metadata as dicts with
# id, version_id, name, version, base_model, file_path, is_active.
LoraRowFetcher = Callable[[list, list], Awaitable[list]]


def _lora_keys(entry: Any) -> set:
    """("v", version_id) / ("i", id) identities of a job or region LoRA (ids that are not numbers are ignored)."""
    keys = set()
    if not isinstance(entry, dict):
        return keys
    for kind, key in (("v", "version_id"), ("i", "id")):
        try:
            value = _lora_identifier(entry.get(key))
        except ValueError:
            value = None
        if value is not None:
            keys.add((kind, value))
    return keys


async def resolve_region_loras(
    payload: Any,
    *,
    job_loras: Any,
    model_setting: Optional[dict],
    fetch_rows: LoraRowFetcher,
    outcome: Optional[RegionalOutcome] = None,
) -> None:
    """Replace every region's LoRA requests (in place) with the catalog rows they name.

    Each LoRA is looked up by version_id, else id, in lora_metadata: unknown or inactive, without a file, or made for
    another base model than the job's model is a 400 naming the region. A region copy of a job LoRA (same version_id
    or id) is dropped and reported; so is a repeat inside one region. Afterwards the limits apply: at most
    MAX_REGION_LORA_ENTRIES region-LoRA entries, and job LoRAs + region-LoRA entries at most max_job_loras(model).
    """
    regions = payload_regions(payload)
    if not any(region.get("loras") for region in regions):
        for region in regions:
            region["loras"] = []
        return
    numbers = list(outcome.region_numbers) if outcome and outcome.region_numbers else []
    version_ids = sorted({entry["version_id"] for region in regions for entry in region["loras"]
                          if entry.get("version_id") is not None})
    row_ids = sorted({entry["id"] for region in regions for entry in region["loras"] if entry.get("id") is not None})
    by_version: dict = {}
    by_id: dict = {}
    for row in await fetch_rows(version_ids, row_ids):
        if row.get("version_id") is not None:
            by_version[int(row["version_id"])] = row
        if row.get("id") is not None:
            by_id[int(row["id"])] = row
    model_base = str((model_setting or {}).get("base_model") or "").strip()
    model_name = str((model_setting or {}).get("display_name") or (model_setting or {}).get("model_id") or "this model")
    job_keys = set().union(*(_lora_keys(lora) for lora in (job_loras if isinstance(job_loras, list) else [])))
    duplicates = []
    for position, region in enumerate(regions):
        number = numbers[position] if position < len(numbers) else position + 1
        label = f"Region {number} LoRA"
        kept, kept_keys = [], set()
        for request in region["loras"]:
            # version_id names one exact file; id is the fallback (the contract: "by version_id or id").
            row = by_version.get(request["version_id"]) if request.get("version_id") is not None else None
            if row is None and request.get("id") is not None:
                row = by_id.get(request["id"])
            shown = (row or {}).get("name") or request.get("name") or "the selected LoRA"
            if row is None or row.get("is_active") is False:
                raise RegionalPayloadError(f"{label}: {shown} is not available any more. Choose another LoRA.")
            if not row.get("file_path"):
                raise RegionalPayloadError(f"{label}: {shown} is missing its file. Choose another LoRA.")
            row_base = str(row.get("base_model") or "").strip()
            if row_base != model_base:
                raise RegionalPayloadError(
                    f"{label}: {shown} is made for {row_base or 'another model type'} and does not work with "
                    f"{model_name} ({model_base or 'unknown model type'}).")
            entry = {"id": row.get("id"), "version_id": row.get("version_id"), "name": row.get("name") or "",
                     "version": row.get("version") or "", "file_path": row["file_path"], "strength": request["strength"]}
            keys = _lora_keys(entry)
            if keys & job_keys or keys & kept_keys:
                duplicates.append({"region": number, "region_id": region.get("id"), "id": entry["id"],
                                   "version_id": entry["version_id"], "name": entry["name"],
                                   "reason": "job_lora" if keys & job_keys else "repeated"})
                continue
            kept_keys |= keys
            kept.append(entry)
        region["loras"] = kept
    entries = sum(len(region["loras"]) for region in regions)
    if entries > MAX_REGION_LORA_ENTRIES:
        raise RegionalPayloadError(
            f"Use at most {MAX_REGION_LORA_ENTRIES} region LoRAs per image (this request has {entries}).")
    job_count = len(job_loras) if isinstance(job_loras, list) else 0
    limit = max_job_loras(model_setting)
    if job_count + entries > limit:
        raise RegionalPayloadError(
            f"Use at most {limit} LoRAs per image in total: {job_count} for the whole image plus {entries} in "
            f"regions is {job_count + entries}.")
    if outcome is not None:
        outcome.region_lora_duplicates = duplicates


# ---------------------------------------------------------------------------------------------------------------
# Presets (/regional-presets): same limits, but clamped instead of refused (a sync replaces the whole set)
# ---------------------------------------------------------------------------------------------------------------

PRESET_SETTINGS_KEY = "preset_settings"  # preset-level settings ride on the first stored region (no DB column)
PRESET_DEFAULT_FEATHER = 32              # the editor's default; presets are not tied to a model


def _clamped(value: Any, default: float, low: float, high: float) -> float:
    value = _as_float(value)
    if value is None or not math.isfinite(value):
        return float(default)
    return float(min(high, max(low, value)))


def _capped_text(value: Any, cap: int) -> str:
    return value.strip()[:cap] if isinstance(value, str) else ""


def sanitize_preset_loras(loras: Any) -> list[dict]:
    """A preset region's LoRAs: at most MAX_REGION_LORAS catalog references ``{id, version_id, name, version,
    strength}``. No file path is stored; generation resolves them again from the catalog."""
    clean = []
    for entry in loras if isinstance(loras, list) else []:
        if not isinstance(entry, dict):
            continue
        try:
            row_id, version_id = _lora_identifier(entry.get("id")), _lora_identifier(entry.get("version_id"))
        except ValueError:
            continue
        if row_id is None and version_id is None:
            continue
        clean.append({"id": row_id, "version_id": version_id, "name": _short_text(entry.get("name")),
                      "version": _short_text(entry.get("version")),
                      "strength": _clamped(entry.get("strength"), DEFAULT_REGION_LORA_STRENGTH,
                                           REGION_LORA_MIN_STRENGTH, REGION_LORA_MAX_STRENGTH)})
        if len(clean) >= MAX_REGION_LORAS:
            break
    return clean


def sanitize_preset_region(region: Any, index: int) -> Optional[dict]:
    """One stored preset region with every field present and in range, or None for a non-object."""
    if not isinstance(region, dict):
        return None
    raw_id = region.get("id")
    region_id = (str(raw_id).strip() if isinstance(raw_id, (str, int)) and not isinstance(raw_id, bool) else "")
    width = _clamped(region.get("width"), 0.25, REGION_LIMITS.min_size, 1)
    height = _clamped(region.get("height"), 0.25, REGION_LIMITS.min_size, 1)
    x = _clamped(region.get("x"), 0, 0, 1)
    y = _clamped(region.get("y"), 0, 0, 1)
    if x + width > 1:
        x = max(0.0, 1.0 - width)
    if y + height > 1:
        y = max(0.0, 1.0 - height)
    denoise = _clamped(region.get("denoise_strength"), 1, 0, 1)
    opacity = _clamped(region.get("opacity"), 1, 0, 1)
    strength = _clamped(region.get("strength"), denoise * opacity, 0, 1)
    inherit = region.get("inherit_base_prompt")
    loras = sanitize_preset_loras(region.get("loras"))
    return {
        "id": region_id[:MAX_REGION_ID_CHARS] or f"r-{index + 1}",
        "name": _capped_text(region.get("name"), MAX_REGION_NAME_CHARS),
        "prompt": _capped_text(region.get("prompt"), MAX_REGION_TEXT_CHARS),
        "negative_prompt": _capped_text(region.get("negative_prompt"), MAX_REGION_TEXT_CHARS),
        "x": x,
        "y": y,
        "width": width,
        "height": height,
        "strength": strength,
        "feather": int(round(_clamped(region.get("feather"), PRESET_DEFAULT_FEATHER, 0, REGION_LIMITS.max_feather))),
        "inherit_base_prompt": inherit if isinstance(inherit, bool) else True,
        "denoise_strength": strength,
        "opacity": 1.0,
        # Only when the region has LoRAs, so presets without them are stored exactly as before.
        **({"loras": loras} if loras else {}),
    }


def sanitize_preset_settings(version: Any = None, separation: Any = None, layout_hints: Any = None) -> dict:
    """Preset-level settings worth keeping (only valid, explicitly given values)."""
    settings: dict = {}
    if _as_float(version) in (1.0, 2.0):
        settings["version"] = int(version)
    if isinstance(separation, str) and separation.strip().lower() in SEPARATIONS:
        settings["separation"] = separation.strip().lower()
    if isinstance(layout_hints, bool):
        settings["layout_hints"] = layout_hints
    return settings


def sanitize_preset_regions(regions: Any, settings: Optional[dict] = None) -> list[dict]:
    """Stored form of a preset's regions: at most MAX_REGIONS clean regions, settings on the first one."""
    clean = []
    for index, region in enumerate(regions if isinstance(regions, list) else []):
        item = sanitize_preset_region(region, index)
        if item is not None:
            clean.append(item)
        if len(clean) >= MAX_REGIONS:
            break
    if clean and settings:
        clean[0][PRESET_SETTINGS_KEY] = dict(settings)
    return clean


def read_stored_preset(regions: Any) -> tuple[list[dict], dict]:
    """(regions, settings) from a stored preset, upgrading version-1 rows to the version-2 field set."""
    settings = {}
    if isinstance(regions, list) and regions and isinstance(regions[0], dict):
        stored = regions[0].get(PRESET_SETTINGS_KEY)
        if isinstance(stored, dict):
            settings = sanitize_preset_settings(stored.get("version"), stored.get("separation"),
                                                stored.get("layout_hints"))
    return sanitize_preset_regions(regions), settings
