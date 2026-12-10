"""Isolated UI fixture: no backend imports, database, real credentials or generation."""
import base64
from pathlib import Path
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=['*'], allow_methods=['*'], allow_headers=['*'], expose_headers=['X-Request-ID'])
image = base64.b64encode((Path(__file__).resolve().parents[2] / 'mobians.ai_angular/src/assets/Sanic.webp').read_bytes()).decode()
requests, reports = [], []
USER = '00000000-0000-4000-8000-000000000001'

@app.middleware('http')
async def record(request: Request, call_next):
    if request.url.path.startswith('/history/'):
        requests.append(dict(path=request.url.path, bypass=request.headers.get('ngsw-bypass'), requestId=request.headers.get('X-Request-ID')))
    response = await call_next(request)
    response.headers['X-Request-ID'] = request.headers.get('X-Request-ID', 'fixture-response-id')
    return response

@app.get('/models')
async def models():
    return {'default_model': 'novaMobianXL_v20', 'models': [dict(model_id='novaMobianXL_v20', display_name='Nova Mobian XL',
        base_model='Illustrious', default_cfg=4, credit_cost=15, lora_credit_cost=5, supports_sdxl_resolution=True,
        supports_regional_prompting=True, supports_upscale=True, is_active=True, is_default=True, display_order=0)]}

@app.get('/get_loras/')
@app.get('/history/sync/tags')
@app.get('/lora/preferences')
@app.get('/regional-presets')
async def empty(): return []

@app.get('/dynamic-prompts/library')
async def dynamic(): return dict(wildcard_set='mobians-v1', categories=[], starter_templates=[], syntax_examples=[], defaults={})

@app.get('/user/me')
async def me(): return {'status': 'success', 'user': {'user_id': USER, 'credits': 1000, 'is_banned': False}}

@app.get('/user/credits')
async def credits(): return {'status': 'success', 'credits': 1000, 'can_claim_daily_bonus': False}

@app.get('/history/sync/status')
async def status(): return {'images_in_cloud': 1, 'quota_limit': 1500, 'synced_uuids': ['cloud-fixture']}

@app.get('/history/sync/images')
async def history(): return [dict(image_uuid='cloud-fixture', prompt='History recovery preview', width=512, height=512,
    aspect_ratio='square', is_favorite=True, tags=[], loras=[], created_at='2026-10-20T18:00:00Z')]

@app.post('/history/sync/images/blobs')
async def blobs(): return [dict(image_uuid='cloud-fixture', image_blob=image)]

@app.post('/history/diagnostics', status_code=202)
async def diagnostics(request: Request):
    reports.append(await request.json())
    return {'accepted': True}

@app.get('/__qa/state')
async def state(): return {'requests': requests[-100:], 'reports': reports[-30:]}

if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='127.0.0.1', port=8001)
