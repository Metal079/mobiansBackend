"""Local browser QA only: real character routes and connection-local TEMP tables.

Run from mobiansBackend with MOBIANS_CHARACTER_TEST_DB=1. Never deploy this app.
Ancillary APIs are fixtures; no generation, credits, or persistent data are changed.
"""
import base64
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from test_characters_postgres import CharacterPostgresTests, TempPool
from test_characters import USER
from characters import register_character_routes

if os.environ.get("MOBIANS_CHARACTER_TEST_DB") != "1":
    raise RuntimeError("Explicit temporary database opt-in required")

@asynccontextmanager
async def lifespan(app):
    CharacterPostgresTests.setUpClass()
    conn = CharacterPostgresTests.conn
    conn.execute("INSERT INTO generation_models VALUES ('novaMobianXL_v20','Illustrious',true),('novaFurryXL_ilV140','Illustrious',true),('novaAnimeAM_v40','Anima',true)")
    conn.commit()
    app.state.pool = TempPool(conn)
    try:
        yield
    finally:
        conn.close()

app = FastAPI(lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["http://127.0.0.1:4200", "http://localhost:4200"], allow_methods=["*"], allow_headers=["*"])

async def owner(authorization: str = Header(default="")):
    if authorization != "Bearer character-qa-a":
        raise HTTPException(401, "Local QA identity required")
    return {"user_id": USER}

register_character_routes(app, pool_getter=lambda: app.state.pool, require_auth_dep=owner)
fixture = base64.b64encode((Path(__file__).resolve().parents[2] / "mobians.ai_angular/src/assets/Sanic.webp").read_bytes()).decode()

@app.get("/user/me")
async def me(): return {"status": "success", "user": {"user_id": USER, "credits": 1000, "is_banned": False}}

@app.get("/user/credits")
async def credits(): return {"status": "success", "credits": 1000, "can_claim_daily_bonus": False, "daily_bonus_streak": 0}

@app.get("/models")
async def models():
    return {"default_model": "novaMobianXL_v20", "models": [dict(model_id=id, display_name=name, base_model=family, default_cfg=4, credit_cost=15, lora_credit_cost=5, supports_sdxl_resolution=True, supports_regional_prompting=True, supports_upscale=True, is_active=True, is_default=i == 0, display_order=i) for i, (id, name, family) in enumerate([("novaMobianXL_v20", "Nova Mobian XL", "Illustrious"), ("novaFurryXL_ilV140", "Nova Furry XL", "Illustrious"), ("novaAnimeAM_v40", "Nova Anime", "Anima")])]}

@app.get("/get_loras/")
async def loras():
    return [dict(id=7, version_id=19, name="Fox", image_url="/lora-image/7", version="v1", base_model="Illustrious", file_path="test-fox.safetensors", is_active=True, tags=[], trigger_words=["fox character"], is_nsfw=False), dict(id=8, version_id=20, name="Fox Anima", image_url="/lora-image/7", version="v1", base_model="Anima", file_path="test-anima.safetensors", is_active=True, tags=[], trigger_words=[], is_nsfw=False), dict(id=9, version_id=21, name="Character Design Sheet (HELPER) with a long title", version="v2", base_model="Illustrious", is_active=True, is_nsfw=False), dict(id=10, version_id=22, name="Unavailable preview example", image_url="/lora-image/missing", version="v1", base_model="Illustrious", is_active=True, is_nsfw=False), dict(id=11, version_id=23, name="NSFW filter example", image_url="/lora-image/7", version="v1", base_model="Illustrious", is_active=True, is_nsfw=True)]

@app.get("/lora/preferences")
@app.get("/regional-presets")
@app.get("/history/sync/tags")
async def empty(): return []

@app.get("/dynamic-prompts/library")
async def dynamic(): return dict(wildcard_set="mobians-v1", categories=[], starter_templates=[], syntax_examples=[], defaults=dict(mode="random", preview_count=4, max_generations=32))

@app.get("/history/sync/status")
async def history_status(): return {"images_in_cloud": 1}

@app.get("/history/sync/images")
async def history():
    return [dict(image_uuid="22222222-2222-4222-8222-222222222222", prompt="blue hedgehog, green eyes, white gloves", negative_prompt="blurry", model="novaMobianXL_v10", seed=42, cfg=4, width=512, height=512, aspect_ratio="square", is_favorite=True, loras=[], tags=[], created_at="2026-09-05T18:00:00Z", image_blob=fixture)]

@app.post("/history/sync/images/blobs")
async def blobs(): return [dict(image_uuid="22222222-2222-4222-8222-222222222222", image_blob=fixture)]

@app.get("/video/config")
async def video_config():
    return dict(service=dict(feature_enabled=True, desired_state="available", effective_state="available", accepting_jobs=True, message="", worker_status="idle"), prices={"5": 80, "10": 160, "15": 240}, aspects={"square": dict(width=512, height=512, comfy_value="1:1"), "landscape": dict(width=768, height=512, comfy_value="3:2"), "portrait": dict(width=512, height=768, comfy_value="2:3")}, durations=[5, 10, 15], active_job_limit=3, retention_hours=24, max_frame_bytes=15728640, accepted_frame_types=["image/jpeg", "image/png", "image/webp"])

@app.get("/video/jobs")
async def jobs(): return {"jobs": []}



@app.get("/lora-image/7")
async def lora_preview():
    from fastapi.responses import Response
    return Response(base64.b64decode(fixture), media_type="image/webp")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8001)
