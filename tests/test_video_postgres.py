"""Real multipart/API/SQL tests using only session-local PostgreSQL tables."""
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
from unittest.mock import AsyncMock, patch
from psycopg.rows import dict_row
import video_worker
from video_core import load_workflow_template
import imageio_ffmpeg
from video_test_support import connect_temp, test_app, request, png, USER
from video_references import normalize_reference_video
from video_core import VideoInputError, VIDEO_PRICES, build_minimax_h3_workflow
from video_extension_core import run_ffmpeg
from video_pricing import VIDEO_PRICING_VERSION

BASE = {"prompt":"A gentle camera move", "duration_seconds":"5", "aspect_ratio":"square", "expected_credit_cost":"70", "pricing_version":VIDEO_PRICING_VERSION}

@unittest.skipUnless(os.environ.get("MOBIANS_VIDEO_TEST_DB") == "1", "Opt-in temporary PostgreSQL test")
class VideoPostgresTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.conn=connect_temp()
        self.addCleanup(self.conn.close)
        self.app=test_app(self.conn)

    async def test_config_and_quotes_share_the_reduced_duration_schedule(self):
        expected = dict(zip(map(str, range(5, 21)), [70, 110, 140, 160, 190, 210, 240, 270, 290, 320, 350, 410, 420, 470, 490, 520]))
        status, body = await request(self.app, "GET", "/video/config")
        self.assertEqual(status, 200, body)
        config = json.loads(body)
        self.assertEqual(config["prices"], expected)
        self.assertEqual(config["pricing_version"], "ref2v-04mp-v5")
        for seconds, credits in expected.items():
            for mode, images in [("fl2v", "0"), ("ref2v", "1")]:
                with self.subTest(seconds=seconds, mode=mode):
                    status, body = await request(self.app, "POST", "/video/quote", {
                        "duration_seconds": seconds, "generation_mode": mode, "reference_image_count": images,
                    })
                    self.assertEqual(status, 200, body)
                    quote = json.loads(body)
                    self.assertEqual((quote["credit_cost"], quote["base_cost"], quote["reference_cost"]), (credits, credits, 0))
                    self.assertEqual(quote["pricing_version"], config["pricing_version"])

    async def test_old_fl2v_price_is_rejected_before_charging(self):
        status, body = await request(self.app, "POST", "/video/jobs", {
            **BASE, "expected_credit_cost": "80", "pricing_version": "ref2v-04mp-v1",
        }, [("first_frame", ("first.png", png(), "image/png"))])
        self.assertEqual(status, 409, body)
        detail = json.loads(body)["detail"]
        self.assertEqual(detail["code"], "video_price_changed")
        self.assertEqual(detail["quote"]["credit_cost"], 70)
        self.assertEqual(self.conn.execute("SELECT credits FROM users WHERE id=%s", (USER,)).fetchone()[0], 10000)
        self.assertEqual(self.conn.execute("SELECT count(*) FROM video_generation_queue").fetchone()[0], 0)
        self.assertEqual(self.conn.execute("SELECT count(*) FROM credit_transactions").fetchone()[0], 0)

    async def test_twenty_second_jobs_quote_debit_build_and_refund_in_both_modes(self):
        for mode, field in [('fl2v', 'first_frame'), ('ref2v', 'reference_images')]:
            status, body = await request(self.app, 'POST', '/video/quote', {
                'duration_seconds': '20', 'generation_mode': mode,
                'reference_image_count': '1' if mode == 'ref2v' else '0',
            })
            self.assertEqual(status, 200, body)
            quote = json.loads(body)
            data = {**BASE, 'duration_seconds': '20', 'generation_mode': mode,
                    'expected_credit_cost': str(quote['credit_cost']), 'pricing_version': quote['pricing_version']}
            files = [(field, ('image.png', png(), 'image/png'))]
            status, body = await request(self.app, 'POST', '/video/jobs', {**data, 'expected_credit_cost': '350'}, files)
            self.assertEqual(status, 409, body)
            self.assertEqual(self.conn.execute('SELECT credits FROM users WHERE id=%s', (USER,)).fetchone()[0], 10000)
            status, body = await request(self.app, 'POST', '/video/jobs', data, files)
            self.assertEqual(status, 200, body)
            result = json.loads(body)
            job_id = result['job']['id']
            self.assertEqual(result['job']['duration_seconds'], 20)
            self.assertEqual(result['credits_used'], VIDEO_PRICES[20])
            self.assertEqual(result['credits_remaining'], 10000 - quote['credit_cost'])
            graph = build_minimax_h3_workflow(generation_mode=mode, duration_seconds=20,
                first_input_name='image.png' if mode == 'fl2v' else None,
                reference_images=['image.png'] if mode == 'ref2v' else [],
                prompt=BASE['prompt'], audio_prompt=None, aspect_ratio='square', seed=1, job_id=job_id)
            self.assertEqual(graph['132']['inputs']['value'], 20)
            status, body = await request(self.app, 'DELETE', f'/video/jobs/{job_id}')
            self.assertEqual(status, 200, body)
            self.assertEqual(json.loads(body)['credits_refunded'], quote['credit_cost'])
            self.assertEqual(self.conn.execute('SELECT credits FROM users WHERE id=%s', (USER,)).fetchone()[0], 10000)

    async def test_duration_boundaries_reject_without_any_debit(self):
        for duration in ['4', '21', '20.5']:
            status, body = await request(self.app, 'POST', '/video/jobs', {**BASE, 'duration_seconds': duration},
                [('first_frame', ('image.png', png(), 'image/png'))])
            self.assertIn(status, (400, 422), body)
        status, body = await request(self.app, 'POST', '/video/extensions/quote', {'duration_seconds': '20'})
        self.assertEqual(status, 400, body)
        self.assertEqual(self.conn.execute('SELECT count(*) FROM video_generation_queue').fetchone()[0], 0)
        self.assertEqual(self.conn.execute('SELECT count(*) FROM credit_transactions').fetchone()[0], 0)

    async def test_both_modes_store_ordered_inputs_and_cancel_refunds_once(self):
        status, body = await request(self.app,"POST","/video/jobs",BASE,[("first_frame",("first.png",png(),"image/png")),("last_frame",("last.png",png("red"),"image/png"))])
        self.assertEqual(status,200,body)
        self.assertEqual(json.loads(body)["job"]["generation_mode"],"fl2v")
        self.assertEqual(json.loads(body)["credits_used"],70)
        self.assertEqual(json.loads(body)["job"]["credit_cost"],70)
        status, body = await request(self.app,"POST","/video/jobs",{**BASE,"generation_mode":"ref2v","prompt":"<Picture 1> and <Picture 2>","reference_image_sources":'["history","upload"]',"expected_credit_cost":"90"},[("reference_images",("a.png",png(),"image/png")),("reference_images",("b.png",png("red"),"image/png"))])
        self.assertEqual(status,200,body)
        result=json.loads(body); job=result["job"]; job_id=job["id"]
        self.assertEqual(job["reference_image_count"],2)
        self.assertEqual((job["width"],job["height"]),(640,640))
        self.assertEqual(result["credits_used"],90)
        self.assertEqual(job["credit_cost"],90)
        self.assertEqual(result["credits_remaining"],9840)
        refs=self.conn.execute("SELECT position,media FROM video_generation_references WHERE job_id=%s ORDER BY position",(job_id,)).fetchall()
        self.assertEqual([row[0] for row in refs],[0,1])
        self.assertTrue(all(row[1] for row in refs))
        status,_=await request(self.app,"GET",f"/video/jobs/{job_id}",token="video-qa-other")
        self.assertEqual(status,404)
        status,body=await request(self.app,"DELETE",f"/video/jobs/{job_id}")
        self.assertEqual(status,200,body)
        self.assertEqual(json.loads(body)["credits_refunded"],90)
        self.assertEqual(self.conn.execute("SELECT count(*) FROM video_generation_references WHERE job_id=%s AND media IS NOT NULL",(job_id,)).fetchone()[0],0)
        status,_=await request(self.app,"DELETE",f"/video/jobs/{job_id}")
        self.assertEqual(status,409)
        self.assertEqual(self.conn.execute("SELECT credits FROM users WHERE id=%s",(USER,)).fetchone()[0],9930)

    async def test_invalid_inputs_do_not_charge_or_create_jobs(self):
        cases=[({**BASE,"generation_mode":"ref2v"},None),
               ({**BASE,"generation_mode":"unknown"},[("first_frame",("a.png",png(),"image/png"))]),
               ({**BASE,"generation_mode":"ref2v"},[("first_frame",("a.png",png(),"image/png")),("reference_images",("a.png",png(),"image/png"))]),
               ({**BASE,"generation_mode":"ref2v","prompt":"<Picture 2>"},[("reference_images",("a.png",png(),"image/png"))]),
               ({**BASE,"generation_mode":"ref2v","reference_image_sources":"{}"},[("reference_images",("a.png",png(),"image/png"))]),
               ({**BASE,"generation_mode":"ref2v"},[("reference_images",("bad.png",b"bad","image/png"))]),
               ({**BASE,"generation_mode":"ref2v"},[("reference_images",("a.png",png(),"image/png"))]*10)]
        for data,files in cases:
            status,body=await request(self.app,"POST","/video/jobs",data,files)
            self.assertEqual(status,400,body)
        self.assertEqual(self.conn.execute("SELECT credits FROM users WHERE id=%s",(USER,)).fetchone()[0],10000)
        self.assertEqual(self.conn.execute("SELECT count(*) FROM video_generation_queue").fetchone()[0],0)

    async def test_worker_routes_reference_uploads_and_cleans_expired_files(self):
        status,body=await request(self.app,"POST","/video/jobs",{**BASE,"generation_mode":"ref2v","expected_credit_cost":"90"},[("reference_images",("a.png",png(),"image/png")),("reference_images",("b.png",png("red"),"image/png"))])
        self.assertEqual(status,200,body)
        job_id=json.loads(body)["job"]["id"]
        with self.conn.cursor(row_factory=dict_row) as cur:
            cur.execute("UPDATE video_generation_queue SET status='processing' WHERE id=%s RETURNING *",(job_id,))
            job=dict(cur.fetchone())
        self.conn.commit()
        worker=video_worker.VideoWorker.__new__(video_worker.VideoWorker)
        worker.pool=self.app.state.pool
        worker.template=load_workflow_template()
        worker.upload_frame=AsyncMock(side_effect=["a.png","b.png"])
        worker.submit_prompt=AsyncMock(return_value=("prompt-id","client-id"))
        worker.wait_for_prompt=AsyncMock(return_value={"outputs":{"92":{"videos":[{"filename":"result.mp4","subfolder":"","type":"output"}]}}})
        with TemporaryDirectory() as directory:
            folder=Path(directory)
            run_ffmpeg(["-f", "lavfi", "-i", "color=c=blue:s=640x640:r=24:d=1",
                        "-c:v", "libx264", "-preset", "ultrafast", folder / "result.mp4"])
            with patch.object(video_worker,"COMFY_INPUT_ROOT",folder),patch.object(video_worker,"COMFY_OUTPUT_ROOT",folder):
                await worker.process_job(job)
                workflow=worker.submit_prompt.call_args.args[1]
                self.assertEqual(workflow["125"]["inputs"]["latent_image"],["136",1])
                self.assertEqual(worker.upload_frame.await_count,2)
                stored=self.conn.execute("SELECT status,output_filename,output_mime FROM video_generation_queue WHERE id=%s",(job_id,)).fetchone()
                self.assertEqual(stored, ("completed", "result.watermarked.mp4", "video/mp4"))
                self.assertTrue((folder / stored[1]).is_file())
                self.assertFalse((folder / "result.mp4").exists())
                status,body=await request(self.app,"GET",f"/video/jobs/{job_id}")
                self.assertEqual(status,200,body)
                self.assertEqual(json.loads(body)["job"]["status"],"completed")
                self.assertEqual(self.conn.execute("SELECT count(*) FROM video_generation_references WHERE media IS NOT NULL").fetchone()[0],0)
                for filename in ["a.png","b.png"]: (folder/filename).write_bytes(b"test")
                self.conn.execute("UPDATE video_generation_queue SET expires_at=NOW()-INTERVAL '1 hour' WHERE id=%s",(job_id,))
                self.conn.commit()
                await worker.cleanup_expired_files()
            self.assertFalse(any(folder.iterdir()))
        self.assertEqual(self.conn.execute("SELECT count(*) FROM video_generation_references").fetchone()[0],0)

    async def test_worker_failure_clears_reference_bytes_and_refunds_once(self):
        status,body=await request(self.app,"POST","/video/jobs",{**BASE,"generation_mode":"ref2v"},[("reference_images",("a.png",png(),"image/png"))])
        self.assertEqual(status,200,body)
        job_id=json.loads(body)["job"]["id"]
        worker=video_worker.VideoWorker.__new__(video_worker.VideoWorker)
        worker.pool=self.app.state.pool
        await worker.fail_job(job_id,"Test generation failure")
        await worker.fail_job(job_id,"Repeated callback")
        self.assertEqual(self.conn.execute("SELECT credits FROM users WHERE id=%s",(USER,)).fetchone()[0],10000)
        self.assertEqual(self.conn.execute("SELECT count(*) FROM credit_transactions WHERE transaction_type='video_refund'").fetchone()[0],1)
        self.assertEqual(self.conn.execute("SELECT count(*) FROM video_generation_references WHERE media IS NOT NULL").fetchone()[0],0)

    async def test_video_only_reference_is_normalized_with_audio_and_preview(self):
        with TemporaryDirectory() as directory:
            path=Path(directory)/"test.mp4"
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-y","-v","error","-f","lavfi","-i","color=c=blue:s=832x1248:r=30:d=1","-f","lavfi","-i","sine=frequency=440:duration=1","-c:v","libx264","-pix_fmt","yuv420p","-c:a","aac","-shortest",str(path)],check=True)
            data=path.read_bytes()
            normalized=normalize_reference_video(data,True)
            self.assertTrue(normalized.has_audio)
            silent=normalize_reference_video(data,False)
            self.assertFalse(silent.has_audio)
            status,body=await request(self.app,"POST","/video/jobs",{**BASE,"generation_mode":"ref2v","reference_video_audio":"[true]","expected_credit_cost":"90"},[("reference_videos",("test.mp4",data,"video/mp4"))])
            self.assertEqual(status,200,body)
            job=json.loads(body)["job"]
            self.assertEqual(job["reference_video_count"],1)
            self.assertEqual(job["reference_image_count"],0)
            self.assertEqual((job["width"],job["height"]),(640,640))
            media,use_audio=self.conn.execute("SELECT media,use_audio FROM video_generation_references WHERE job_id=%s",(job["id"],)).fetchone()
            path.write_bytes(bytes(media))
            reader=imageio_ffmpeg.read_frames(str(path))
            try:
                info=next(reader)
            finally:
                reader.close()
            self.assertEqual(info["size"],(512,768))
            self.assertEqual(info["fps"],24)
            self.assertTrue(info.get("audio_codec"))
            self.assertTrue(use_audio)
            row=self.conn.execute("SELECT first_frame,first_frame_thumbnail FROM video_generation_queue WHERE id=%s",(job["id"],)).fetchone()
            self.assertIsNone(row[0]); self.assertTrue(row[1])
        with self.assertRaises(VideoInputError): normalize_reference_video(b"not a video",False)

    async def test_quotes_match_file_validated_debits_and_original_refunds(self):
        status,body=await request(self.app,"POST","/video/quote",dict(generation_mode="ref2v",duration_seconds="5",reference_image_count="3"))
        self.assertEqual(status,200,body)
        quote=json.loads(body)
        self.assertEqual(quote["credit_cost"],100)
        files=[("reference_images",(f"ref{i}.png",png(),"image/png")) for i in range(3)]
        for expected,version in [(70,VIDEO_PRICING_VERSION),(100,"ref2v-04mp-v1"),(None,VIDEO_PRICING_VERSION)]:
            data={**BASE,"generation_mode":"ref2v","expected_credit_cost":expected,"pricing_version":version,
                  "reference_image_count":"1", "reference_video_seconds":"[]"}
            if expected is None: data.pop("expected_credit_cost")
            status,body=await request(self.app,"POST","/video/jobs",data,files)
            self.assertEqual(status,409,body)
            self.assertEqual(json.loads(body)["detail"]["quote"],quote)
        self.assertEqual(self.conn.execute("SELECT credits FROM users WHERE id=%s",(USER,)).fetchone()[0],10000)
        self.assertEqual(self.conn.execute("SELECT count(*) FROM video_generation_queue").fetchone()[0],0)
        self.assertEqual(self.conn.execute("SELECT count(*) FROM credit_transactions").fetchone()[0],0)
        status,body=await request(self.app,"POST","/video/jobs",{**BASE,"generation_mode":"ref2v","expected_credit_cost":"100"},files)
        self.assertEqual(status,200,body)
        result=json.loads(body);job_id=result["job"]["id"]
        self.assertEqual(result["credits_used"],100)
        self.assertEqual(result["job"]["credit_cost"],100)
        self.assertEqual(result["credits_remaining"],9900)
        # Refunds use the immutable job debit, even if today's pricing changes.
        with patch("video_generation.video_price_quote",return_value={"credit_cost":999}):
            status,body=await request(self.app,"DELETE",f"/video/jobs/{job_id}")
        self.assertEqual(status,200,body)
        self.assertEqual(json.loads(body)["credits_refunded"],100)
        self.assertEqual(json.loads(body)["credits_remaining"],10000)
        await request(self.app,"DELETE",f"/video/jobs/{job_id}")
        self.assertEqual(self.conn.execute("SELECT count(*) FROM credit_transactions WHERE transaction_type='video_refund'").fetchone()[0],1)

    async def test_video_price_uses_decoded_duration_not_client_claims(self):
        with TemporaryDirectory() as directory:
            path=Path(directory)/"one-second.mp4"
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-y","-v","error","-f","lavfi","-i","color=c=blue:s=832x1248:r=24:d=1","-c:v","libx264","-pix_fmt","yuv420p",str(path)],check=True)
            files=[("reference_videos",("one-second.mp4",path.read_bytes(),"video/mp4"))]
            data={**BASE,"generation_mode":"ref2v","reference_video_seconds":"[0.25]"}
            status,body=await request(self.app,"POST","/video/jobs",data,files)
            self.assertEqual(status,409,body)
            self.assertEqual(json.loads(body)["detail"]["quote"]["credit_cost"],90)
            self.conn.execute("UPDATE users SET credits=80 WHERE id=%s",(USER,));self.conn.commit()
            status,body=await request(self.app,"POST","/video/jobs",{**data,"expected_credit_cost":"90"},files)
            self.assertEqual(status,402,body)
            self.assertEqual(self.conn.execute("SELECT credits FROM users WHERE id=%s",(USER,)).fetchone()[0],80)
            self.assertEqual(self.conn.execute("SELECT count(*) FROM video_generation_queue").fetchone()[0],0)

    async def test_quote_endpoint_rejects_invalid_metadata(self):
        for durations in ['null','{}','[true]','["5"]','[NaN]','[-1]','[21]','[1,1,1,1]','bad-json']:
            status,body=await request(self.app,"POST","/video/quote",dict(generation_mode="ref2v",duration_seconds="5",reference_video_seconds=durations))
            self.assertEqual(status,400,body)

    async def test_generated_twenty_second_reference_preserves_frames_and_matches_quote(self):
        with TemporaryDirectory() as directory:
            path=Path(directory)/'reference.mp4'
            run_ffmpeg(['-f','lavfi','-i','testsrc2=s=128x96:r=24',
                '-frames:v',481,'-c:v','libx264','-preset','ultrafast',path])
            status,body=await request(self.app,'GET','/video/config')
            config=json.loads(body)
            self.assertEqual(config['reference_video_max_seconds'],20)
            self.assertEqual(config['reference_video_duration_tolerance_seconds'],0.05)
            status,body=await request(self.app,'POST','/video/quote',dict(
                generation_mode='ref2v',duration_seconds=20,reference_video_seconds=json.dumps([481/24])))
            self.assertEqual(status,200,body)
            quote=json.loads(body)
            self.assertEqual(quote['effective_video_seconds'],[20.042])
            status,body=await request(self.app,'POST','/video/jobs',
                {**BASE,'generation_mode':'ref2v','duration_seconds':20,'expected_credit_cost':quote['credit_cost']},
                [('reference_videos',('reference.mp4',path.read_bytes(),'video/mp4'))])
            self.assertEqual(status,200,body)
            result=json.loads(body);job_id=result['job']['id']
            self.assertEqual(result['credits_used'],quote['credit_cost'])
            media=self.conn.execute('SELECT media FROM video_generation_references WHERE job_id=%s',(job_id,)).fetchone()[0]
            path.write_bytes(bytes(media))
            self.assertEqual(imageio_ffmpeg.count_frames_and_secs(str(path))[0],481)
            status,body=await request(self.app,'DELETE',f'/video/jobs/{job_id}')
            self.assertEqual(status,200,body)
            self.assertEqual(json.loads(body)['credits_refunded'],quote['credit_cost'])

if __name__ == "__main__": unittest.main()
