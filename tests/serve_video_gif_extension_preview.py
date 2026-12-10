"""GIF source smoke session: real routes/worker with temporary SQL and a QA-only GIF."""
import json
import shutil
from uuid import uuid4

from serve_video_extension_preview import app, conn, USER, FIXTURE, artifacts
import video_worker
from video_extension_core import normalize_uploaded_extension
import uvicorn

job_id = str(uuid4())
folder = (video_worker.COMFY_OUTPUT_ROOT / 'video/MiniMax_H3/gif_extension_qa' / job_id).resolve()
assert folder.parent == (video_worker.COMFY_OUTPUT_ROOT / 'video/MiniMax_H3/gif_extension_qa').resolve()
folder.mkdir(parents=True, exist_ok=False)
shutil.copyfile(FIXTURE, folder / 'source.gif')
normalized = normalize_uploaded_extension(FIXTURE.read_bytes())
info = normalized.info
conn.execute("""INSERT INTO video_generation_queue
    (id,user_id,status,prompt,duration_seconds,aspect_ratio,width,height,seed,credit_cost,
     output_filename,output_subfolder,output_type,output_mime,output_format,disable_sound,
     first_frame_thumbnail,first_thumbnail_mime,expires_at)
    VALUES (%s,%s,'completed','The character walks out of view.',5,'portrait',%s,%s,1,70,
     'source.gif',%s,'output','image/gif','gif',TRUE,%s,%s,NOW()+INTERVAL '24 hours')""",
    (job_id,USER,info.width,info.height,folder.relative_to(video_worker.COMFY_OUTPUT_ROOT).as_posix(),
     normalized.thumbnail,normalized.thumbnail_mime))
conn.commit()
(artifacts / 'gif-source.json').write_text(json.dumps(dict(job_id=job_id,shared_folder=str(folder),
    normalized_frames=info.frames,seconds=info.seconds),indent=2),encoding='utf-8')

if __name__=='__main__': uvicorn.run(app,host='127.0.0.1',port=8002)
