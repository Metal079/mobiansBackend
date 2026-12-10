"""REF2V quotes calibrated to the September 2026 capped-reference benchmarks.

Existing 5-15s prices retain the original calibration. Longer outputs interpolate
reference surcharges toward the measured 20s endpoint by actual output frames.
See VIDEO_GENERATION.md for the calibration and pricing examples.
"""
from __future__ import annotations

import math
from video_core import (VIDEO_MAX_REFERENCE_IMAGES, VIDEO_MAX_REFERENCE_VIDEOS,
                        VIDEO_REFERENCE_MIN_SECONDS, VIDEO_REFERENCE_MAX_SECONDS, VIDEO_REFERENCE_DURATION_TOLERANCE_SECONDS,
                        VideoInputError, price_for_duration)

VIDEO_PRICING_VERSION = "ref2v-04mp-v5"
_FL_SECONDS_5 = 25.298
_FL_SECONDS_10 = 58.514
# Marginal execution seconds above FL2V, indexed by image count / usable frames.
_IMAGE_SECONDS_5 = ((0, 0), (1, 0), (3, 10.739), (6, 10.998), (9, 16.796))
_VIDEO_SECONDS_5 = ((0, 0), (22, 5.602), (124, 44.387), (248, 97.349), (372, 165.327))
# Full clips are decoded before the model clips their usable video frames.
_EXCESS_SECOND_COST = (75.687 - 69.685) / (15 - 124 / 24)
_VIDEO_SECONDS_10 = ((0, 0), (124, 107.082 - _FL_SECONDS_10),
                     (243, 174.497 - _FL_SECONDS_10 - (15 - 243 / 24) * _EXCESS_SECOND_COST))
_IMAGE_TIME_SCALE_10 = (75.929 - _FL_SECONDS_10) / 16.796
_MIXED_IMAGE_SECONDS_5 = (75.559 - 69.685) / 3

# September 14 production-profile measurements; uncached conditioning/sampling.
_FL_SECONDS_20 = 131.762
_IMAGE_TIME_SCALE_20 = (155.680 - _FL_SECONDS_20) / 16.796
_VIDEO_SECONDS_20 = ((0, 0), (124, 196.360 - _FL_SECONDS_20),
                     (345, 342.355 - _FL_SECONDS_20))
_OUTPUT_FRAMES_15 = 362
_OUTPUT_FRAMES_20 = 481


def _interpolate(points: tuple, value: float) -> float:
    for left, right in zip(points, points[1:]):
        if value <= right[0]:
            break
    return left[1] + (value - left[0]) * (right[1] - left[1]) / (right[0] - left[0])


def _legacy_reference_ratio(duration_seconds: int, reference_image_count: int,
                            durations: list[float], frames: list[int], output_frames: int) -> float:
    """Preserve the calibrated 5-15 second reference pricing exactly."""
    progress = (int(duration_seconds) - 5) / 5
    fl_seconds = _FL_SECONDS_5 + progress * (_FL_SECONDS_10 - _FL_SECONDS_5)
    image_scale = 1 + progress * (_IMAGE_TIME_SCALE_10 - 1)
    if durations:
        workload = sum(frames)
        five = _interpolate(_VIDEO_SECONDS_5, workload)
        ten = _interpolate(_VIDEO_SECONDS_10, workload)
        extra = five + progress * (ten - five)
        extra += sum(max(0, round(seconds, 2) - output_frames / 24) for seconds in durations) * _EXCESS_SECOND_COST
        extra += reference_image_count * _MIXED_IMAGE_SECONDS_5 * image_scale
    else:
        extra = _interpolate(_IMAGE_SECONDS_5, reference_image_count) * image_scale
    return extra / fl_seconds


def _long_reference_cost(reference_image_count: int, durations: list[float],
                         output_frames: int) -> float:
    # Each endpoint must use its own usable frames: long references are clipped
    # by the model to the requested output length. Beyond the measured 345-frame
    # reference, the existing 20s calibration extrapolates the marginal cost.
    anchor_frames = _usable_reference_frames(durations, _OUTPUT_FRAMES_15)
    target_frames = _usable_reference_frames(durations, _OUTPUT_FRAMES_20)
    anchor = price_for_duration(15) * _legacy_reference_ratio(
        15, reference_image_count, durations, anchor_frames, _OUTPUT_FRAMES_15)
    if durations:
        seconds = _interpolate(_VIDEO_SECONDS_20, sum(target_frames))
        seconds += sum(max(0, round(duration, 2) - _OUTPUT_FRAMES_20 / 24) for duration in durations) * _EXCESS_SECOND_COST
        # Mixed inputs retain the measured earlier per-image shape as an estimate.
        seconds += reference_image_count * _MIXED_IMAGE_SECONDS_5 * _IMAGE_TIME_SCALE_20
    else:
        seconds = _interpolate(_IMAGE_SECONDS_5, reference_image_count) * _IMAGE_TIME_SCALE_20
    target = price_for_duration(20) * seconds / _FL_SECONDS_20
    progress = (output_frames - _OUTPUT_FRAMES_15) / (_OUTPUT_FRAMES_20 - _OUTPUT_FRAMES_15)
    return anchor + progress * (max(anchor, target) - anchor)


def _usable_reference_frames(durations: list[float], output_frames: int) -> list[int]:
    return [max(5, (min(round(round(seconds, 2) * 24), output_frames) - 5) // 17 * 17 + 5)
            for seconds in durations]


def video_price_quote(duration_seconds: int, generation_mode: str = "fl2v",
                      reference_image_count: int = 0,
                      reference_video_seconds: list[float] | None = None,
                      original_audio_reference: int | None = None) -> dict:
    base = price_for_duration(duration_seconds, generation_mode)
    if generation_mode not in {"fl2v", "ref2v"}:
        raise VideoInputError("Generation mode must be fl2v or ref2v.")
    if (isinstance(reference_image_count, bool) or not isinstance(reference_image_count, int)
            or not 0 <= reference_image_count <= VIDEO_MAX_REFERENCE_IMAGES):
        raise VideoInputError("Use up to 9 reference images.")
    durations = [] if reference_video_seconds is None else reference_video_seconds
    if not isinstance(durations, list) or len(durations) > VIDEO_MAX_REFERENCE_VIDEOS:
        raise VideoInputError("Use up to 3 reference videos.")
    for seconds in durations:
        if (isinstance(seconds, bool) or not isinstance(seconds, (int, float))
                or not math.isfinite(seconds)
                or not VIDEO_REFERENCE_MIN_SECONDS <= seconds <= VIDEO_REFERENCE_MAX_SECONDS + VIDEO_REFERENCE_DURATION_TOLERANCE_SECONDS):
            raise VideoInputError(f"Reference videos must be between {VIDEO_REFERENCE_MIN_SECONDS:g} and {VIDEO_REFERENCE_MAX_SECONDS:g} seconds long.")
    if generation_mode == "fl2v" and (reference_image_count or durations):
        raise VideoInputError("Reference media belongs in Use references mode.")

    # Match the workflow's upward 17k+5 output grid and the reference node's
    # downward grid after clipping. Round duration metadata to FFmpeg precision.
    output_frames = int(duration_seconds) * 24
    output_frames += (5 - output_frames % 17) % 17
    if original_audio_reference is not None:
        if (generation_mode != "ref2v" or isinstance(original_audio_reference, bool)
                or not isinstance(original_audio_reference, int) or not 0 <= original_audio_reference < len(durations)):
            raise VideoInputError("Choose an uploaded reference video for the original audio.")
        durations = list(durations)
        source_frames = max(5, round(round(durations[original_audio_reference], 2) * 24))
        source_frames += (5 - source_frames % 17) % 17
        # The worker retains the end of the selected performance by padding to
        # its next valid reference grid, capped by the requested output length.
        durations[original_audio_reference] = min(output_frames, source_frames) / 24
    frames = _usable_reference_frames(durations, output_frames)
    effective_seconds = [count / 24 for count in frames]
    extra = 0.0
    if generation_mode == "ref2v":
        if int(duration_seconds) > 15:
            extra = _long_reference_cost(reference_image_count, durations, output_frames)
        else:
            # Below five seconds, retain the five-second marginal reference
            # calibration at the shorter usable frame count. Extrapolating the
            # 5–10s runtime model backwards produces distorted short-job prices.
            extra = base * _legacy_reference_ratio(max(5, duration_seconds), reference_image_count, durations, frames, output_frames)
    total = max(base, math.ceil((base + extra - 1e-8) / 10) * 10)
    return dict(pricing_version=VIDEO_PRICING_VERSION, credit_cost=total,
                base_cost=base, reference_cost=total-base,
                effective_video_seconds=[round(seconds, 3) for seconds in effective_seconds])
