"""Private extension smoke session using real routes, media, SQL and GPU jobs."""
import os
import json
from pathlib import Path
from uuid import uuid4

from fastapi import Header, HTTPException
from fastapi.responses import FileResponse
import uvicorn

from serve_video_preview import app, conn, USER, worker

FIXTURE=Path(os.environ['VIDEO_EXTENSION_QA_FIXTURE']).resolve()
REFERENCE=Path(os.environ['VIDEO_EXTENSION_QA_REFERENCE']).resolve() if os.environ.get('VIDEO_EXTENSION_QA_REFERENCE') else None
if os.environ.get('VIDEO_EXTENSION_QA_ARTIFACTS'):
    artifacts=Path(os.environ['VIDEO_EXTENSION_QA_ARTIFACTS']).resolve()
    artifacts.mkdir(parents=True,exist_ok=True)
    original_submit=worker.submit_prompt
    async def record_submission(job_id, workflow, first_name, last_name):
        (artifacts / f'{job_id}.workflow.json').write_text(json.dumps(workflow,indent=2),encoding='utf-8')
        return await original_submit(job_id,workflow,first_name,last_name)
    worker.submit_prompt=record_submission

# Preserve a finished test source across a harness restart, without touching
# public rows or regenerating/charging that source a second time.
if os.environ.get('VIDEO_EXTENSION_QA_RESUME'):
    state=json.loads(Path(os.environ['VIDEO_EXTENSION_QA_RESUME']).read_text())
    for job in state['jobs']:
        output=next(row for row in state['outputs'] if row['id']==job['id'])
        conn.execute("""INSERT INTO video_generation_queue
          (id,user_id,status,prompt,audio_prompt,disable_sound,output_format,duration_seconds,aspect_ratio,
           width,height,seed,progress,credit_cost,generation_mode,output_filename,output_subfolder,output_type,
           output_mime,output_frame_count,output_has_audio,expires_at)
          VALUES (%s,%s,'completed',%s,%s,%s,'video',%s,'source',%s,%s,%s,100,%s,'extend',%s,%s,'output','video/mp4',%s,%s,NOW()+INTERVAL '24 hours')""",
          (job['id'],USER,job['prompt'],job['audio_prompt'],job['disable_sound'],job['duration_seconds'],
           job['width'],job['height'],job['seed'],job['credit_cost'],output['output_filename'],output['output_subfolder'],
           job['output_frame_count'],job['output_has_audio']))
        conn.execute("""INSERT INTO video_generation_extensions
          (job_id,user_id,request_id,request_fingerprint,source_frame_count,source_width,source_height,source_has_audio,added_frame_count)
          VALUES (%s,%s,%s,%s,%s,%s,%s,TRUE,%s)""",
          (job['id'],USER,str(uuid4()),'0'*64,round(job['source_duration_seconds']*24),job['width'],job['height'],round(job['added_duration_seconds']*24)))
    conn.execute('UPDATE users SET credits=%s WHERE id=%s',(state['accounting']['credits'],USER))
    for entry in state['accounting']['transactions']:
        conn.execute("INSERT INTO credit_transactions (user_id,amount,balance_after,transaction_type,job_id,description) VALUES (%s,%s,%s,%s,%s,'Restored completed smoke-test receipt')",
                     (USER,entry['amount'],state['accounting']['credits'],entry['type'],entry['job_id']))
    conn.commit()

@app.get('/qa/fixture')
async def fixture():
    return FileResponse(FIXTURE,media_type='image/gif' if FIXTURE.suffix.lower()=='.gif' else 'video/mp4')

@app.get('/qa/reference')
async def reference():
    if not REFERENCE: raise HTTPException(404)
    return FileResponse(REFERENCE,media_type='image/png')

@app.get('/qa/accounting')
async def accounting(authorization: str=Header(default='')):
    if authorization!='Bearer video-qa': raise HTTPException(401)
    balance=conn.execute('SELECT credits FROM users WHERE id=%s',(USER,)).fetchone()[0]
    transactions=conn.execute('SELECT amount,transaction_type,job_id FROM credit_transactions ORDER BY ctid').fetchall()
    conn.commit()
    return dict(credits=balance,transactions=[dict(amount=r[0],type=r[1],job_id=str(r[2])) for r in transactions])

if __name__=='__main__':uvicorn.run(app,host='127.0.0.1',port=8002)
