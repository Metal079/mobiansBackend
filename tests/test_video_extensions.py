"""Extension API/worker integration using exclusively connection-local SQL tables."""
import asyncio
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from psycopg.rows import dict_row
from PIL import Image

import video_worker
from video_core import load_workflow_template
from video_extension_core import (EXTENSION_PRICING_VERSION, extension_quote,
    normalize_uploaded_extension, probe_extension_media, run_ffmpeg)
from video_test_support import USER, OTHER, connect_temp, request, test_app, png


@unittest.skipUnless(os.environ.get('MOBIANS_VIDEO_TEST_DB')=='1','Opt-in temporary PostgreSQL test')
class VideoExtensionApiTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.media_folder=tempfile.TemporaryDirectory()
        cls.media_path=Path(cls.media_folder.name)/'original.mp4'
        run_ffmpeg(['-f','lavfi','-i','testsrc2=s=640x360:r=24:d=5.166667',
                    '-f','lavfi','-i','sine=frequency=440:sample_rate=32000:duration=5.166667',
                    '-c:v','libx264','-preset','ultrafast','-crf','24','-pix_fmt','yuv420p',
                    '-r','24','-fps_mode','cfr','-video_track_timescale','24000','-frames:v','124',
                    '-c:a','aac','-ar','32000','-ac','2',cls.media_path])
        cls.raw=cls.media_path.read_bytes()
        cls.normalized=normalize_uploaded_extension(cls.raw)
        cls.gif_path=Path(cls.media_folder.name)/'animation.gif'
        Image.new('RGB',(640,360),'red').save(cls.gif_path,save_all=True,
            append_images=[Image.new('RGB',(640,360),'blue')],duration=[1000,1250],loop=0)
        cls.gif=cls.gif_path.read_bytes()

    @classmethod
    def tearDownClass(cls):
        cls.media_folder.cleanup()

    def setUp(self):
        self.conn=connect_temp()
        self.addCleanup(self.conn.close)
        self.app=test_app(self.conn)

    def payload(self, **changes):
        return {**dict(prompt='The character waves, then turns toward the path.',duration_seconds='5',
                    request_id=str(uuid4()),expected_credit_cost='110',pricing_version=EXTENSION_PRICING_VERSION,
                    continue_audio='true'),**changes}

    def files(self):
        return [('source_video',('original.mp4',self.raw,'video/mp4'))]

    def counts(self):
        return (
            self.conn.execute('SELECT credits FROM users WHERE id=%s',(USER,)).fetchone()[0],
            self.conn.execute("SELECT count(*) FROM video_generation_queue WHERE generation_mode='extend'").fetchone()[0],
            self.conn.execute('SELECT count(*) FROM credit_transactions').fetchone()[0],
        )

    def parent(self, **changes):
        job_id=str(uuid4())
        values={**dict(user_id=USER,status='completed',output_format='video',frames=self.normalized.info.frames),**changes}
        self.conn.execute("""INSERT INTO video_generation_queue
            (id,user_id,status,prompt,duration_seconds,aspect_ratio,width,height,seed,credit_cost,
             output_filename,output_subfolder,output_type,output_mime,output_format,output_frame_count,output_has_audio,expires_at)
            VALUES (%s,%s,%s,'Original clip',5,'landscape',640,360,1,70,'original.mp4','','output','video/mp4',%s,%s,TRUE,NOW()+INTERVAL '24 hours')""",
            (job_id,values['user_id'],values['status'],values['output_format'],values['frames']))
        self.conn.commit()
        return job_id

    def worker(self):
        worker=video_worker.VideoWorker.__new__(video_worker.VideoWorker)
        worker.pool=self.app.state.pool
        worker.template=load_workflow_template()
        worker.current_job_id=None
        worker.extension_ready=True
        return worker

    def row(self, job_id):
        with self.conn.cursor(row_factory=dict_row) as cur:
            cur.execute('SELECT * FROM video_generation_queue WHERE id=%s',(job_id,))
            return dict(cur.fetchone())

    async def test_quote_and_config_match_all_prices(self):
        status,body=await request(self.app,'GET','/video/config')
        self.assertEqual(status,200)
        config=json.loads(body)['extension']
        self.assertTrue(config['enabled'])
        self.assertEqual(config['max_source_seconds'],60)
        for duration in range(5,16):
            status,body=await request(self.app,'POST','/video/extensions/quote',{'duration_seconds':duration},token='not-signed-in')
            self.assertEqual(status,200,body)
            self.assertEqual(json.loads(body),extension_quote(duration))
            self.assertEqual(json.loads(body)['credit_cost'],config['prices'][str(duration)])

    async def test_uploaded_source_is_charged_and_cancellation_refunds_once(self):
        status,body=await request(self.app,'POST','/video/extensions',self.payload(),self.files())
        self.assertEqual(status,200,body)
        data=json.loads(body);job=data['job'];job_id=job['id']
        self.assertEqual(data['credits_used'],110);self.assertEqual(data['credits_remaining'],9890)
        self.assertEqual(job['generation_mode'],'extend');self.assertEqual(job['aspect_ratio'],'source')
        self.assertEqual(job['output_frame_count'],self.normalized.info.frames+119)
        self.assertEqual((job['width'],job['height']),(640,360))
        self.assertTrue(self.conn.execute('SELECT source_media IS NOT NULL FROM video_generation_extensions WHERE job_id=%s',(job_id,)).fetchone()[0])
        status,body=await request(self.app,'DELETE',f'/video/jobs/{job_id}')
        self.assertEqual(status,200,body)
        self.assertEqual(json.loads(body)['credits_refunded'],110)
        status,_=await request(self.app,'DELETE',f'/video/jobs/{job_id}')
        self.assertEqual(status,409)
        self.assertEqual(self.counts(),(10000,1,2))
        self.assertIsNone(self.conn.execute('SELECT source_media FROM video_generation_extensions WHERE job_id=%s',(job_id,)).fetchone()[0])

    async def test_retries_return_the_original_job_without_duplicate_debit(self):
        payload=self.payload()
        replies=[]
        for _ in range(2):
            status,body=await request(self.app,'POST','/video/extensions',payload,self.files())
            self.assertEqual(status,200,body);replies.append(json.loads(body))
        self.assertEqual(replies[0]['job']['id'],replies[1]['job']['id'])
        self.assertTrue(replies[1]['idempotent_replay'])
        self.assertEqual(self.counts(),(9890,1,1))
        status,_=await request(self.app,'POST','/video/extensions',{**payload,'prompt':'Changed prompt'},self.files())
        self.assertEqual(status,409)
        self.assertEqual(self.counts(),(9890,1,1))

    async def test_competing_normalizations_recheck_the_request_before_debit(self):
        barrier=threading.Barrier(2)
        def normalize(data):
            barrier.wait(timeout=10)
            return self.normalized
        payload=self.payload()
        with patch('video_extensions.normalize_uploaded_extension',side_effect=normalize):
            replies=await asyncio.gather(*[request(self.app,'POST','/video/extensions',payload,self.files()) for _ in range(2)])
        self.assertTrue(all(status==200 for status,_ in replies),replies)
        self.assertEqual(json.loads(replies[0][1])['job']['id'],json.loads(replies[1][1])['job']['id'])
        self.assertEqual(self.counts(),(9890,1,1))

    async def test_price_and_worker_readiness_are_rechecked_without_charging(self):
        for overrides in [{'expected_credit_cost':'70'},{'pricing_version':'old'}]:
            status,body=await request(self.app,'POST','/video/extensions',{**self.payload(),**overrides},self.files())
            self.assertEqual(status,409,body)
            self.assertEqual(json.loads(body)['detail']['quote']['credit_cost'],110)
        def pause_during_normalization(data):
            self.conn.execute("UPDATE video_service_state SET desired_state='maintenance' WHERE id=1")
            self.conn.commit()
            return self.normalized
        with patch('video_extensions.normalize_uploaded_extension',side_effect=pause_during_normalization):
            status,body=await request(self.app,'POST','/video/extensions',self.payload(),self.files())
        self.assertEqual(status,503,body)
        self.assertEqual(self.counts(),(10000,0,0))

    async def test_source_ownership_expiration_format_and_length_are_enforced(self):
        foreign=self.parent(user_id=OTHER)
        long=self.parent(frames=1441)
        expired=self.parent()
        self.conn.execute("UPDATE video_generation_queue SET expires_at=NOW()-INTERVAL '1 minute' WHERE id=%s",(expired,));self.conn.commit()
        for source,status_expected in [(foreign,404),(long,400),(expired,410)]:
            status,body=await request(self.app,'POST','/video/extensions',self.payload(source_job_id=source))
            self.assertEqual(status,status_expected,body)
        self.assertEqual(self.counts(),(10000,0,0))

    async def test_invalid_sources_and_insufficient_credits_do_not_book(self):
        for data,files in [(self.payload(),None),(self.payload(source_job_id=str(uuid4())),self.files()),
                           (self.payload(),[('source_video',('bad.mp4',b'bad','video/mp4'))])]:
            status,body=await request(self.app,'POST','/video/extensions',data,files)
            self.assertEqual(status,400,body)
        self.conn.execute('UPDATE users SET credits=100 WHERE id=%s',(USER,));self.conn.commit()
        status,body=await request(self.app,'POST','/video/extensions',self.payload(),self.files())
        self.assertEqual(status,402,body)
        self.assertEqual(self.counts(),(100,0,0))

    async def test_saved_source_is_pinned_and_worker_snapshot_survives_expiration(self):
        parent=self.parent()
        status,body=await request(self.app,'POST','/video/extensions',self.payload(source_job_id=parent))
        self.assertEqual(status,200,body)
        job_id=json.loads(body)['job']['id']
        worker=self.worker()
        with tempfile.TemporaryDirectory() as directory:
            inputs,outputs=Path(directory)/'input',Path(directory)/'output'
            inputs.mkdir();outputs.mkdir();(outputs/'original.mp4').write_bytes(self.normalized.media)
            self.conn.execute("UPDATE video_generation_queue SET expires_at=NOW()-INTERVAL '1 minute' WHERE id=%s",(parent,))
            self.conn.execute("UPDATE video_generation_queue SET status='processing' WHERE id=%s",(job_id,));self.conn.commit()
            with patch.object(video_worker,'COMFY_INPUT_ROOT',inputs),patch.object(video_worker,'COMFY_OUTPUT_ROOT',outputs):
                await worker.cleanup_expired_files()
                self.assertTrue((outputs/'original.mp4').exists())
                extension,info,guide,audio=await worker.prepare_extension_inputs(self.row(job_id))
                self.assertTrue((inputs/guide).exists());self.assertTrue(audio)
                self.assertEqual(info.frames,self.normalized.info.frames)
                self.assertIsNone(self.conn.execute('SELECT source_media FROM video_generation_extensions WHERE job_id=%s',(job_id,)).fetchone()[0])
                await worker.fail_job(job_id,'Test failure')
                await worker.fail_job(job_id,'Repeated callback')
                await worker.cleanup_expired_files()
                self.assertFalse((outputs/'original.mp4').exists())
        self.assertEqual(self.counts(),(10000,1,2))

    async def test_worker_recovers_inputs_before_submission_and_finishes_a_saved_window(self):
        status,body=await request(self.app,'POST','/video/extensions',self.payload(),self.files())
        self.assertEqual(status,200,body);job_id=json.loads(body)['job']['id']
        worker=self.worker();worker._comfy_queue_prompt_ids=AsyncMock(return_value=set())
        with tempfile.TemporaryDirectory() as directory:
            inputs,outputs=Path(directory)/'input',Path(directory)/'output';inputs.mkdir();outputs.mkdir()
            with patch.object(video_worker,'COMFY_INPUT_ROOT',inputs),patch.object(video_worker,'COMFY_OUTPUT_ROOT',outputs):
                self.conn.execute("UPDATE video_generation_queue SET status='processing' WHERE id=%s",(job_id,));self.conn.commit()
                await worker.reconcile_processing_jobs(skip_health_check=True)
                self.assertEqual(self.row(job_id)['status'],'pending')
                self.conn.execute("UPDATE video_generation_queue SET status='processing' WHERE id=%s",(job_id,));self.conn.commit()
                _,info,_,_=await worker.prepare_extension_inputs(self.row(job_id))
                folder=worker._extension_output_folder(job_id);folder.mkdir(parents=True)
                raw=folder/'raw_00001.mp4';cw,ch=info.canvas
                run_ffmpeg(['-f','lavfi','-i',f'color=c=blue:s={cw}x{ch}:r=24:d=6.583333',
                            '-f','lavfi','-i','sine=frequency=600:sample_rate=32000:duration=6.583333',
                            '-c:v','libx264','-preset','ultrafast','-r','24','-fps_mode','cfr','-video_track_timescale','24000',
                            '-frames:v','158','-c:a','aac','-ar','32000','-ac','2',raw])
                self.conn.execute("UPDATE video_generation_queue SET comfy_prompt_id='recovered-prompt' WHERE id=%s",(job_id,));self.conn.commit()
                history={'outputs':{'92':{'videos':[{'filename':raw.name,'subfolder':folder.relative_to(outputs).as_posix(),'type':'output'}]}}}
                worker._history=AsyncMock(return_value=history)
                await worker.reconcile_processing_jobs(skip_health_check=True)
                final=self.row(job_id)
                self.assertEqual(final['status'],'completed')
                self.assertEqual(final['output_frame_count'],info.frames+119)
                self.assertTrue((folder/'complete.mp4').exists())
                self.assertFalse(worker._extension_input_folder(job_id).exists())
                self.assertFalse(raw.exists())
                self.assertEqual(probe_extension_media(folder/'complete.mp4',validate_source=False).frames,info.frames+119)
        self.assertEqual(self.counts(),(9890,1,1))

    async def test_unconfirmed_comfy_submission_is_not_resubmitted_or_charged_again(self):
        status,body=await request(self.app,'POST','/video/extensions',self.payload(),self.files())
        self.assertEqual(status,200,body);job_id=json.loads(body)['job']['id']
        self.conn.execute("UPDATE video_generation_queue SET status='processing',started_at=NOW(),comfy_client_id='uncertain' WHERE id=%s",(job_id,));self.conn.commit()
        worker=self.worker()
        worker._comfy_queue_prompt_ids=AsyncMock(return_value=set())
        worker.recover_extension_submission=AsyncMock(return_value=(None,None))
        worker._publish_heartbeat=AsyncMock()
        worker.submit_prompt=AsyncMock()
        await worker.reconcile_processing_jobs(skip_health_check=True)
        self.assertEqual(self.row(job_id)['status'],'processing')
        worker.submit_prompt.assert_not_awaited()
        self.conn.execute("UPDATE video_generation_queue SET started_at=NOW()-INTERVAL '3 minutes' WHERE id=%s",(job_id,));self.conn.commit()
        await worker.reconcile_processing_jobs(skip_health_check=True)
        self.assertEqual(self.row(job_id)['status'],'failed')
        self.assertEqual(self.counts(),(10000,1,2))

    async def test_legacy_worker_heartbeat_disables_extensions(self):
        self.conn.execute("UPDATE video_service_state SET extension_heartbeat_at=NULL WHERE id=1");self.conn.commit()
        status,body=await request(self.app,'GET','/video/config')
        self.assertFalse(json.loads(body)['extension']['enabled'])
        status,body=await request(self.app,'POST','/video/extensions',self.payload(),self.files())
        self.assertEqual(status,503,body)
        self.assertEqual(self.counts(),(10000,0,0))

    async def test_old_extension_worker_cannot_accept_new_context(self):
        self.conn.execute('UPDATE video_service_state SET extension_v2_heartbeat_at=NULL WHERE id=1');self.conn.commit()
        status, body = await request(self.app, 'POST', '/video/extensions', self.payload(), self.files())
        self.assertEqual(status, 503, body)
        self.assertEqual(self.counts(), (10000, 0, 0))

    async def test_old_worker_cannot_accept_new_output_options(self):
        self.conn.execute('UPDATE video_service_state SET extension_output_heartbeat_at=NULL WHERE id=1');self.conn.commit()
        status,body=await request(self.app,'POST','/video/extensions',self.payload(output_format='gif'),self.files())
        self.assertEqual(status,503,body)
        self.assertEqual(self.counts(),(10000,0,0))

    async def test_gif_forces_sound_off_and_output_format_is_part_of_retry_identity(self):
        payload=self.payload(output_format='gif',continue_audio='true',disable_sound='false',audio_prompt='Should not be stored')
        for attempt in range(2):
            status,body=await request(self.app,'POST','/video/extensions',payload,self.files())
            self.assertEqual(status,200,body);data=json.loads(body)
            self.assertEqual(data['job']['output_format'],'gif');self.assertTrue(data['job']['disable_sound'])
            self.assertIsNone(data['job']['audio_prompt']);self.assertEqual(data['idempotent_replay'],bool(attempt))
        self.assertEqual(self.counts(),(9890,1,1))
        changed={**payload,'output_format':'video','disable_sound':'true'}
        status,body=await request(self.app,'POST','/video/extensions',changed,self.files())
        self.assertEqual(status,409,body);self.assertEqual(self.counts(),(9890,1,1))
        status,body=await request(self.app,'DELETE',"/video/jobs/"+data['job']['id'])
        self.assertEqual(status,200,body);self.assertEqual(self.counts(),(10000,1,2))

    async def test_disable_sound_is_authoritative_and_invalid_format_does_not_charge(self):
        status,body=await request(self.app,'POST','/video/extensions',self.payload(output_format='webm'),self.files())
        self.assertEqual(status,400,body);self.assertEqual(self.counts(),(10000,0,0))
        status,body=await request(self.app,'POST','/video/extensions',self.payload(disable_sound='true',continue_audio='true',audio_prompt='Wind'),self.files())
        self.assertEqual(status,200,body);job=json.loads(body)['job']
        self.assertTrue(job['disable_sound']);self.assertIsNone(job['audio_prompt'])

    async def test_reference_upload_price_idempotency_and_refund(self):
        files = self.files() + [('reference_images', ('one.png', png('red'), 'image/png')),
                                ('reference_images', ('two.png', png('blue'), 'image/png'))]
        quote = extension_quote(5, 2)
        payload = self.payload(expected_credit_cost=str(quote['credit_cost']))
        for attempt in range(2):
            status, body = await request(self.app, 'POST', '/video/extensions', payload, files)
            self.assertEqual(status, 200, body)
            result = json.loads(body)
            self.assertEqual(result['job']['reference_image_count'], 2)
            self.assertEqual(result['idempotent_replay'], bool(attempt))
        job_id = result['job']['id']
        self.assertEqual(self.counts(), (10000 - quote['credit_cost'], 1, 1))
        self.assertEqual(self.conn.execute('SELECT context_frame_count FROM video_generation_extensions WHERE job_id=%s', (job_id,)).fetchone()[0], 39)
        refs = self.conn.execute('SELECT position,media FROM video_generation_references WHERE job_id=%s ORDER BY position', (job_id,)).fetchall()
        self.assertEqual([row[0] for row in refs], [0, 1])
        self.assertTrue(all(row[1] for row in refs))
        status, body = await request(self.app, 'POST', '/video/extensions', payload, self.files() + list(reversed(files[1:])))
        self.assertEqual(status, 409, body)
        status, body = await request(self.app, 'DELETE', f'/video/jobs/{job_id}')
        self.assertEqual(status, 200, body)
        self.assertEqual(self.counts(), (10000, 1, 2))
        self.assertEqual(self.conn.execute('SELECT count(*) FROM video_generation_references WHERE job_id=%s AND media IS NOT NULL', (job_id,)).fetchone()[0], 0)

    async def test_invalid_references_and_stale_count_price_never_debit(self):
        for references, expected in [([b'invalid image'], 400), ([png()] * 9, 400), ([png()] * 2, 409)]:
            files = self.files() + [('reference_images', ('ref.png', data, 'image/png')) for data in references]
            status, body = await request(self.app, 'POST', '/video/extensions', self.payload(), files)
            self.assertEqual(status, expected, body)
        self.assertEqual(self.counts(), (10000, 0, 0))

    async def test_uploaded_gif_preview_and_booking_use_one_pass_without_debit_for_preview(self):
        files=[('source_video',('animation.gif',self.gif,'image/gif'))]
        status,body=await request(self.app,'POST','/video/extensions/gif-preview',files=files)
        self.assertEqual(status,200,body[:300]);self.assertEqual(body[4:8],b'ftyp')
        self.assertEqual(self.counts(),(10000,0,0))
        status,body=await request(self.app,'POST','/video/extensions',self.payload(),files)
        self.assertEqual(status,200,body)
        job=json.loads(body)['job']
        self.assertEqual(job['output_frame_count'],54+119)
        self.assertEqual(job['source_duration_seconds'],2.25)

    async def test_gif_preview_rejects_foreign_expired_static_and_non_gif_sources(self):
        foreign=self.parent(user_id=OTHER,output_format='gif')
        expired=self.parent(output_format='gif')
        self.conn.execute("UPDATE video_generation_queue SET expires_at=NOW()-INTERVAL '1 minute' WHERE id=%s",(expired,));self.conn.commit()
        for source,expected in [(foreign,404),(expired,410),(self.parent(),400)]:
            status,body=await request(self.app,'POST','/video/extensions/gif-preview',{'source_job_id':source})
            self.assertEqual(status,expected,body)
        for data,expected in [(self.raw,400),(b'GIF89a'+bytes(50),400)]:
            status,body=await request(self.app,'POST','/video/extensions/gif-preview',files=[('source_video',('source.gif',data,'image/gif'))])
            self.assertEqual(status,expected,body)
        status,_=await request(self.app,'POST','/video/extensions/gif-preview',files=[('source_video',('source.gif',self.gif,'image/gif'))],token='not-signed-in')
        self.assertEqual(status,401)
        self.assertEqual(self.counts(),(10000,0,0))

    async def test_saved_gif_booking_and_worker_snapshot_use_actual_duration(self):
        parent=self.parent(output_format='gif')
        self.conn.execute("UPDATE video_generation_queue SET output_filename='animation.gif',output_mime='image/gif',output_has_audio=FALSE WHERE id=%s",(parent,));self.conn.commit()
        status,body=await request(self.app,'POST','/video/extensions',self.payload(source_job_id=parent))
        self.assertEqual(status,200,body);job_id=json.loads(body)['job']['id']
        with tempfile.TemporaryDirectory() as directory:
            inputs,outputs=Path(directory)/'input',Path(directory)/'output';inputs.mkdir();outputs.mkdir()
            (outputs/'animation.gif').write_bytes(self.gif)
            self.conn.execute("UPDATE video_generation_queue SET status='processing' WHERE id=%s",(job_id,));self.conn.commit()
            with patch.object(video_worker,'COMFY_INPUT_ROOT',inputs),patch.object(video_worker,'COMFY_OUTPUT_ROOT',outputs):
                extension,info,guide,audio=await self.worker().prepare_extension_inputs(self.row(job_id))
                self.assertEqual(info.frames,54);self.assertFalse(audio)
                self.assertEqual((inputs/extension['source_input_name']).read_bytes()[4:8],b'ftyp')
                self.assertEqual(self.row(job_id)['output_frame_count'],173)
                self.assertEqual(probe_extension_media(inputs/guide,validate_source=False).frames,39)
