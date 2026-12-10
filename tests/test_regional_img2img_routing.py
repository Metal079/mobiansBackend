import importlib.util
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image


BACKEND_ROOT = Path(__file__).resolve().parents[1]
GPU_PACKAGE_ROOT = BACKEND_ROOT / "mobians_generator" / "gpu1_39"
_MISSING = object()


class DotDict:
    def __init__(self, dictionary):
        self.__dict__.update(dictionary)

    def __getitem__(self, key):
        return self.__dict__[key]

    def __setitem__(self, key, value):
        self.__dict__[key] = value

    def get(self, key, default=None):
        return self.__dict__.get(key, default)


def _set_stub(name, module, previous_modules):
    previous_modules[name] = sys.modules.get(name, _MISSING)
    sys.modules[name] = module


def _restore_modules(previous_modules):
    for name, previous in previous_modules.items():
        if previous is _MISSING:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous


def _install_generation_import_stubs():
    previous_modules = {}

    package = types.ModuleType("mobians_generator")
    package.__path__ = [str(BACKEND_ROOT / "mobians_generator")]
    _set_stub("mobians_generator", package, previous_modules)

    gpu_package = types.ModuleType("mobians_generator.gpu1_39")
    gpu_package.__path__ = [str(GPU_PACKAGE_ROOT)]
    _set_stub("mobians_generator.gpu1_39", gpu_package, previous_modules)

    config = types.ModuleType("mobians_generator.gpu1_39.config")
    config.CLEANUP_CUDA_AFTER_EACH_JOB = False
    config.MOBIANS_PROFILE_JOBS = False
    config.device = "cuda:1"
    _set_stub("mobians_generator.gpu1_39.config", config, previous_modules)

    lora = types.ModuleType("mobians_generator.gpu1_39.lora")
    lora.load_lora_with_diffusers_cached = Mock()
    lora.set_lora_adapters_for_loaded_components = Mock(return_value={})
    _set_stub("mobians_generator.gpu1_39.lora", lora, previous_modules)

    models = types.ModuleType("mobians_generator.gpu1_39.models")
    models._normalize_generation_dimensions = lambda width, height, _multiple: (width, height)
    models._offload_model_family_to_cpu = Mock()
    models._resolve_anima_dimensions = lambda _model, width, height, _label: (width, height)
    models._resolve_anima_num_inference_steps = lambda _model_name, default: default
    models._sync_pipeline_execution_device = Mock()
    models._upgrade_legacy_default_dimensions = lambda width, height: (width, height)
    models.callback_dynamic_cfg = Mock()
    _set_stub("mobians_generator.gpu1_39.models", models, previous_modules)

    regional = types.ModuleType("mobians_generator.gpu1_39.regional")
    regional._apply_legacy_regional_prompting_overlays = Mock()
    regional._parse_regional_prompt_config = Mock()
    regional._prepare_anima_conditioning = Mock()
    regional._run_anima_regional_prompting = Mock()
    regional._run_sdxl_regional_img2img_prompting = Mock()
    regional._run_sdxl_regional_prompting = Mock()
    _set_stub("mobians_generator.gpu1_39.regional", regional, previous_modules)

    request = types.ModuleType("mobians_generator.gpu1_39.request")
    request.DotDict = DotDict
    request._resolve_num_images_per_prompt = lambda request_data, default=4: request_data.get(
        "num_images_per_prompt", default
    )
    _set_stub("mobians_generator.gpu1_39.request", request, previous_modules)

    runtime = types.ModuleType("mobians_generator.gpu1_39.runtime")
    runtime.get_runtime = Mock()
    _set_stub("mobians_generator.gpu1_39.runtime", runtime, previous_modules)

    helper_condition_prompts = types.ModuleType("helper_condition_prompts")
    helper_condition_prompts.bytea_to_tensor = lambda value: value
    helper_condition_prompts.condition_prompts_sd_embed = Mock()
    _set_stub("helper_condition_prompts", helper_condition_prompts, previous_modules)

    helper_functions = types.ModuleType("helper_functions")
    helper_functions.filter_image = lambda request_data: request_data
    helper_functions.resolve_upscale_dimensions = lambda width, height, scale_factor: (
        int(width * scale_factor),
        int(height * scale_factor),
    )
    _set_stub("helper_functions", helper_functions, previous_modules)

    diffusers = types.ModuleType("diffusers")
    diffusers.EulerDiscreteScheduler = type("EulerDiscreteScheduler", (), {})
    _set_stub("diffusers", diffusers, previous_modules)

    torch = types.ModuleType("torch")
    torch.cuda = SimpleNamespace(
        is_available=lambda: False,
        empty_cache=Mock(),
        reset_peak_memory_stats=Mock(),
        memory_allocated=Mock(return_value=0),
        memory_reserved=Mock(return_value=0),
        max_memory_allocated=Mock(return_value=0),
        max_memory_reserved=Mock(return_value=0),
        Stream=Mock,
        stream=lambda _stream: SimpleNamespace(
            __enter__=lambda self: None,
            __exit__=lambda self, exc_type, exc, tb: False,
        ),
        synchronize=Mock(),
    )
    torch.Generator = Mock
    _set_stub("torch", torch, previous_modules)
    return previous_modules


def _load_generation_module():
    previous_modules = _install_generation_import_stubs()
    module_name = "mobians_generator.gpu1_39.generation_test"
    previous_generation_module = sys.modules.pop(module_name, _MISSING)
    spec = importlib.util.spec_from_file_location(
        module_name,
        GPU_PACKAGE_ROOT / "generation.py",
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(module_name, None)
        if previous_generation_module is not _MISSING:
            sys.modules[module_name] = previous_generation_module
        _restore_modules(previous_modules)
    return module


generation = _load_generation_module()


class RegionalImg2ImgRoutingTests(unittest.TestCase):
    def test_sdxl_img2img_regional_uses_manual_regional_runner(self):
        request_data = DotDict(
            {
                "image": "encoded",
                "model": "sdxlModel",
                "strength": 0.62,
                "guidance_scale": 7.0,
                "prompt": "base prompt",
                "negative_prompt": "negative",
                "loras": [],
            }
        )
        regional_config = {
            "enabled": True,
            "regions": [{"prompt": "left region", "x": 0, "y": 0, "width": 0.5, "height": 1}],
        }
        model = Mock()
        runtime = SimpleNamespace(sdxl_models={"sdxlModel"})
        ctx = generation.GenerationContext(
            runtime=runtime,
            model=model,
            request_data=request_data,
            job_id="job-1",
            job_type="img2img",
            seed=object(),
            num_images_per_prompt=2,
            is_anima_model=False,
            anima_num_inference_steps=20,
            conditioning=object(),
            negative_conditioning=object(),
            pooled=object(),
            negative_pooled=object(),
            cross_attn_kwargs={},
            regional_prompt_config=regional_config,
        )

        with patch.object(
            generation,
            "_decode_base64_image",
            return_value=Image.new("RGB", (10, 12)),
        ), patch.object(
            generation,
            "_run_sdxl_regional_img2img_prompting",
            return_value=["regional-image"],
        ) as regional_runner:
            images = generation._handle_img2img(ctx)

        self.assertEqual(images, ["regional-image"])
        model.assert_not_called()
        regional_runner.assert_called_once()
        call_kwargs = regional_runner.call_args.kwargs
        self.assertEqual(call_kwargs["init_image"].size, (15, 18))
        self.assertEqual(call_kwargs["strength"], 0.62)
        self.assertIs(call_kwargs["regional_prompt_config"], regional_config)


if __name__ == "__main__":
    unittest.main()
