"""Local-only UI/GPU QA. Real video routes and worker, temporary SQL tables.
Run with MOBIANS_VIDEO_TEST_DB=1. /qa/run-next explicitly starts one GPU job.
"""
import asyncio
import base64
import os
import sys
from contextlib import asynccontextmanager, suppress
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import aiohttp
import uvicorn
from fastapi import Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from psycopg.rows import dict_row
from video_test_support import connect_temp, test_app, USER
import video_worker
from video_core import load_workflow_template

if os.environ.get("MOBIANS_VIDEO_TEST_DB") != "1": raise RuntimeError("Temporary database opt-in required")
conn=connect_temp()
app=test_app(conn)
worker=video_worker.VideoWorker.__new__(video_worker.VideoWorker)
worker.pool=app.state.pool
worker.template=load_workflow_template()
worker.health_valid_until=0.0
running=None

async def heartbeat():
    while True:
        await worker.comfy_health()
        conn.execute("""UPDATE video_service_state SET worker_heartbeat_at=NOW(),ref2v_short_heartbeat_at=NOW(),extension_heartbeat_at=NOW(),
            extension_v2_heartbeat_at=NOW(),extension_output_heartbeat_at=NOW(),original_audio_heartbeat_at=NOW(),
            original_audio_guidance_heartbeat_at=CASE WHEN %s THEN NOW() ELSE NULL END WHERE id=1""",
            (bool(getattr(worker,'original_audio_guidance_ready',False)),))
        conn.commit()
        await asyncio.sleep(5)

@asynccontextmanager
async def lifespan(app):
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None,connect=10,sock_read=60)) as session:
        worker.http=session
        app.state.http=session
        task=asyncio.create_task(heartbeat())
        try: yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError): await task
            conn.close()
app.router.lifespan_context=lifespan
app.add_middleware(CORSMiddleware,allow_origins=["http://localhost:4200","http://127.0.0.1:4200"],allow_methods=["*"],allow_headers=["*"])

@app.get("/user/me")
async def me():
    credits=conn.execute("SELECT credits FROM users WHERE id=%s",(USER,)).fetchone()[0]
    conn.commit()
    return {"status":"success","user":{"user_id":USER,"credits":credits,"is_banned":False}}

@app.get("/user/credits")
async def credits():
    data=await me()
    return {"status":"success","credits":data["user"]["credits"],"can_claim_daily_bonus":False,"daily_bonus_streak":0}

@app.get("/history/sync/status")
async def history_status(): return {"images_in_cloud":1}
@app.get("/history/sync/tags")
async def tags(): return []
@app.get("/history/sync/images")
async def history():
    fixture=base64.b64encode((Path(__file__).resolve().parents[2]/"mobians.ai_angular/src/assets/Sanic.webp").read_bytes()).decode()
    return [dict(image_uuid="22222222-2222-4222-8222-222222222222",prompt="blue cartoon hedgehog",model="novaMobianXL_v20",seed=42,cfg=4,width=512,height=512,aspect_ratio="square",is_favorite=False,loras=[],tags=[],created_at="2026-09-07T18:00:00Z",image_blob=fixture)]
@app.post("/history/sync/images/blobs")
async def blobs():
    items=await history()
    return [{"image_uuid":items[0]["image_uuid"],"image_blob":items[0]["image_blob"]}]

@app.post("/qa/run-next")
async def run_next(authorization: str=Header(default="")):
    global running
    if authorization!="Bearer video-qa": raise HTTPException(401)
    if running and not running.done(): raise HTTPException(409,"A QA generation is running")
    healthy,message=await worker.comfy_health(force=True)
    if not healthy: raise HTTPException(503,message)
    async with worker.http.get(f'{video_worker.COMFY_BASE_URL}/queue') as response:
        queue=await response.json()
    if queue.get('queue_running') or queue.get('queue_pending'):
        raise HTTPException(409,'ComfyUI is busy; retry when both queues are empty.')
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute("UPDATE video_generation_queue SET status='processing',started_at=NOW() WHERE id=(SELECT id FROM video_generation_queue WHERE status='pending' ORDER BY create_date LIMIT 1) RETURNING *")
        job=cur.fetchone()
    conn.commit()
    if not job: raise HTTPException(404,"No queued QA job")
    async def generate():
        try: await worker.process_job(dict(job))
        except Exception as exc:
            print(f"QA generation failed: {exc}",flush=True)
            await worker.fail_job(str(job["id"]),str(exc))
    running=asyncio.create_task(generate())
    return {"job_id":str(job["id"]),"mode":job["generation_mode"]}

@app.get("/qa/outputs")
async def outputs(authorization: str=Header(default="")):
    if authorization!="Bearer video-qa": raise HTTPException(401)
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute("SELECT id,generation_mode,status,output_filename,output_subfolder,first_input_name,last_input_name,error_message FROM video_generation_queue ORDER BY create_date")
        rows=cur.fetchall()
    conn.commit()
    return rows

if __name__=="__main__": uvicorn.run(app,host="127.0.0.1",port=8002)
