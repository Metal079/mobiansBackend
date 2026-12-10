from __future__ import annotations

from collections import OrderedDict


GENERATOR_MODEL_CONFIG = OrderedDict(
    {
        "novaFurryXL_ilV140": {
            "enabled": True,
            "family": "sdxl",
            "source": "novaFurryXL_ilV140.safetensors",
            "is_safetensors": True,
            "gpu": [0,1],
        },
        "novaMobianXL_v20": {
            "enabled": True,
            "family": "sdxl",
            "source": "novaMobianXL_v20.safetensors",
            "is_safetensors": True,
            "gpu": [0],
        },
        "Anima-baseV1": {
            "enabled": False,
            "family": "anima",
            "source": "./models/anima_baseV10.safetensors",
            "local_files_only": False,
            "anima_sampler": "euler",
            "anima_sigma_schedule": "beta",
            "anima_num_inference_steps": 20,
            "anima_er_sde_max_stage": 3,
            "gpu": [],
        },
        "autismMix": {
            "enabled": True,
            "family": "sdxl",
            "source": "autismMix",
            "is_safetensors": False,
            "gpu": [0],
        },
        "sonicDiffusionV4": {
            "enabled": True,
            "family": "sd15",
            "source": "sonicDiffusionV4",
            "is_safetensors": False,
            "gpu": [0],
        },
        "RDBT-Anima": {
            "enabled": True,
            "family": "anima",
            "source": "./models/rdbtAnima_ym1fV043.safetensors",
            "local_files_only": False,
            "anima_sampler": "euler",
            "anima_sigma_schedule": "beta",
            "anima_num_inference_steps": 16,
            "anima_er_sde_max_stage": 3,
            "gpu": [0,1],
        },
        "novaAnimeAM_v30": {
            "enabled": True,
            "family": "anima",
            "source": "./models/novaAnimeAM_v30.safetensors",
            "local_files_only": False,
            "anima_sampler": "euler",
            "anima_sigma_schedule": "beta",
            "anima_num_inference_steps": 20,
            "anima_er_sde_max_stage": 3,
            "gpu": [0,1],
        },
    }
)


SELF_TEST_LORA_FIXTURES = {
    "novaFurryXL_ilV140": [
        {
            "name": "Accurate Anatomy for Sonic Characters _Mobian Anatomy_",
            "version": "v2.0 _Illustrious_",
            "file_path": (
                "./loras/Illustrious/Accurate Anatomy for Sonic Characters _Mobian Anatomy_/"
                "Accurate Anatomy for Sonic Characters _Mobian Anatomy_-v2.0 _Illustrious_.safetensors"
            ),
            "strength": 0.6,
        },
        {
            "name": "Elias Acorn _ Sonic Archie Comics",
            "version": "v1.0",
            "file_path": (
                "./loras/Illustrious/Elias Acorn _ Sonic Archie Comics/"
                "Elias Acorn _ Sonic Archie Comics-v1.0.safetensors"
            ),
            "strength": 0.7,
        },
    ],
    "novaMobianXL_v20": [
        {
            "name": "Accurate Anatomy for Sonic Characters _Mobian Anatomy_",
            "version": "v2.0 _Illustrious_",
            "file_path": (
                "./loras/Illustrious/Accurate Anatomy for Sonic Characters _Mobian Anatomy_/"
                "Accurate Anatomy for Sonic Characters _Mobian Anatomy_-v2.0 _Illustrious_.safetensors"
            ),
            "strength": 0.6,
        },
        {
            "name": "Elias Acorn _ Sonic Archie Comics",
            "version": "v1.0",
            "file_path": (
                "./loras/Illustrious/Elias Acorn _ Sonic Archie Comics/"
                "Elias Acorn _ Sonic Archie Comics-v1.0.safetensors"
            ),
            "strength": 0.7,
        },
    ],
    "Anima-baseV1": [
        {
            "name": "Clover _ Totally Spies_ _ Anima LORA",
            "version": "v1.0",
            "file_path": (
                "./loras/Anima/Clover _ Totally Spies_ _ Anima LORA/"
                "Clover _ Totally Spies_ _ Anima LORA-v1.0.safetensors"
            ),
            "strength": 0.7,
        },
    ],
}


def get_enabled_model_configs(gpu_id: int | None = None) -> OrderedDict[str, dict]:
    return OrderedDict(
        (model_name, dict(config))
        for model_name, config in GENERATOR_MODEL_CONFIG.items()
        if config.get("enabled", False)
        and (gpu_id is None or gpu_id in config.get("gpu", [0, 1]))
    )
