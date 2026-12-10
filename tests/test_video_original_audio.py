import asyncio
import json
import os
import subprocess
import unittest
import wave
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch

import imageio_ffmpeg
from psycopg.rows import dict_row

from video_core import load_workflow_template, build_minimax_h3_workflow, h3_video_frames, h3_audio_steps, duration_for_frames, VideoInputError
from video_extension_core import run_ffmpeg
from video_original_audio import extract_original_audio, replace_generated_audio, prepare_audio_guidance
from video_pricing import VIDEO_PRICING_VERSION, video_price_quote
from video_test_support import connect_temp, test_app, request, USER
import video_worker


def make_video(path, seconds=2, tone=440, codec='aac'):
    args=['-f','lavfi','-i',f'color=c=blue:s=128x96:r=24:d={seconds}']
    if tone: args+=['-f','lavfi','-i',f'sine=frequency={tone}:sample_rate=32000:duration={seconds}']
    args+=['-c:v','libx264','-preset','ultrafast']
    if tone: args+=['-c:a',codec]
    run_ffmpeg([*args,path])


def stream_hash(path, kind):
    command=[imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-i',str(path),'-map',f'0:{kind}:0',
             '-c:v','copy'] if kind=='v' else [imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-i',str(path),'-map','0:a:0','-c:a','pcm_s16le']
    return subprocess.run([*command,'-f','hash','-hash','sha256','-'],check=True,capture_output=True).stdout


class OriginalAudioMediaTests(unittest.TestCase):
    def test_combined_guidance_preserves_both_paths_and_locks_full_audio_grid(self):
        for seconds, frames, steps in [(5,124,207),(6,141,235),(20,481,802)]:
            with self.subTest(seconds=seconds):
                graph=build_minimax_h3_workflow(generation_mode='ref2v', reference_videos=[{'name':'first.mp4'},{'name':'selected.mp4'}],
                    original_audio_name='prepared.wav',original_audio_reference=1,output_frame_count=frames,
                    prompt='Preserve the performance.',audio_prompt=None,duration_seconds=seconds,aspect_ratio='square',seed=1,job_id='test')
                self.assertEqual(graph['136']['inputs']['length'],frames)
                self.assertEqual(graph['136']['inputs']['ref_video_audios.ref_video_audio_1'],['801',0])
                self.assertEqual(graph['125']['inputs']['latent_image'],['808',0])
                self.assertEqual(graph['808']['inputs']['video_latent'],['136',1])
                self.assertEqual(graph['807']['inputs'],dict(value=0.0,width=steps,height=2))
                self.assertIn('audio',graph['130']['inputs'])
        self.assertEqual(h3_video_frames(5.81),141)
        self.assertEqual(h3_video_frames(5.17),124)
        self.assertEqual(h3_video_frames(20.05),481)
        self.assertEqual(duration_for_frames(141),6)
        with self.assertRaises(VideoInputError):h3_audio_steps(140)

    def test_preparation_trims_or_pads_video_and_waveform_to_every_supported_grid(self):
        with TemporaryDirectory() as folder:
            root=Path(folder);original=root/'source.mp4';make_video(original,6,440)
            audio=extract_original_audio(original.read_bytes())
            # Covers a short target, the pilot's exact match, and the 20s limit.
            for frames in (73,90,107,124,141,481):
                video,wav=prepare_audio_guidance(original.read_bytes(),audio,root/str(frames),frames)
                self.assertEqual(imageio_ffmpeg.count_frames_and_secs(str(video))[0],min(frames,158))
                with wave.open(str(wav)) as stream:
                    self.assertEqual((stream.getframerate(),stream.getnchannels()),(32000,2))
                    self.assertEqual(stream.getnframes(),h3_audio_steps(frames)*800)
                    if frames==481:
                        stream.setpos(stream.getnframes()-32000)
                        self.assertEqual(set(stream.readframes(32000)),{0})

    def test_original_dialogue_and_video_packets_are_preserved(self):
        with TemporaryDirectory() as folder:
            root=Path(folder);original=root/'original.mp4';generated=root/'generated.mp4';result=root/'result.mp4'
            make_video(original,2,440);make_video(generated,3,880)
            replace_generated_audio(generated,result,extract_original_audio(original.read_bytes()))
            self.assertEqual(stream_hash(original,'a'),stream_hash(result,'a'))
            self.assertEqual(stream_hash(generated,'v'),stream_hash(result,'v'))
            self.assertEqual(imageio_ffmpeg.count_frames_and_secs(str(result))[0],72)

    def test_long_audio_is_trimmed_without_changing_video(self):
        with TemporaryDirectory() as folder:
            root=Path(folder);original=root/'original.mp4';generated=root/'generated.mp4';result=root/'result.mp4'
            make_video(original,3,440);make_video(generated,1,880)
            replace_generated_audio(generated,result,extract_original_audio(original.read_bytes()))
            self.assertEqual(stream_hash(generated,'v'),stream_hash(result,'v'))
            reader=imageio_ffmpeg.read_frames(str(result))
            try:self.assertLessEqual(next(reader)['duration'],1.06)
            finally:reader.close()

    def test_non_mp4_audio_is_converted_without_speech_generation(self):
        with TemporaryDirectory() as folder:
            source=Path(folder)/'source.mkv';target=Path(folder)/'soundtrack.m4a'
            make_video(source,1,440,'pcm_s16le')
            target.write_bytes(extract_original_audio(source.read_bytes()))
            self.assertGreater(target.stat().st_size,100)


@unittest.skipUnless(os.environ.get('MOBIANS_VIDEO_TEST_DB')=='1','Temporary SQL opt-in')
class OriginalAudioApiTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.conn=connect_temp();self.addCleanup(self.conn.close);self.app=test_app(self.conn)
        self.folder=TemporaryDirectory();self.addCleanup(self.folder.cleanup);self.root=Path(self.folder.name)
        self.source=self.root/'source.mp4';make_video(self.source)
        self.data=dict(prompt='Keep the interview performance.',generation_mode='ref2v',duration_seconds='5',aspect_ratio='square',
            pricing_version=VIDEO_PRICING_VERSION,expected_credit_cost=video_price_quote(5,'ref2v',0,[2],0)['credit_cost'],original_audio_reference='0')

    async def book(self, **changes):
        return await request(self.app,'POST','/video/jobs',{**self.data,**changes},
            [('reference_videos',('source.mp4',self.source.read_bytes(),'video/mp4'))])

    async def test_booking_preserves_original_and_cancel_releases_it(self):
        status,body=await self.book(audio_prompt='This direction should be ignored.')
        self.assertEqual(status,200,body);result=json.loads(body);job_id=result['job']['id']
        self.assertEqual(result['job']['original_audio_reference'],0)
        self.assertTrue(result['job']['original_audio_guidance'])
        self.assertEqual(result['job']['output_frame_count'],124)
        audio,prompt=self.conn.execute('SELECT original_audio,audio_prompt FROM video_generation_queue WHERE id=%s',(job_id,)).fetchone()
        self.assertTrue(audio);self.assertIsNone(prompt)
        self.assertTrue(self.conn.execute('SELECT use_audio FROM video_generation_references WHERE job_id=%s',(job_id,)).fetchone()[0])
        status,body=await request(self.app,'DELETE',f'/video/jobs/{job_id}')
        self.assertEqual(status,200,body)
        self.assertIsNone(self.conn.execute('SELECT original_audio FROM video_generation_queue WHERE id=%s',(job_id,)).fetchone()[0])
        self.assertEqual(self.conn.execute('SELECT credits FROM users WHERE id=%s',(USER,)).fetchone()[0],10000)

    async def test_missing_audio_invalid_options_and_old_worker_do_not_charge(self):
        for changes in [dict(original_audio_reference='-1'),dict(original_audio_reference='1'),dict(disable_sound='true'),dict(output_format='gif')]:
            status,body=await self.book(**changes);self.assertEqual(status,400,body)
        make_video(self.source,tone=None)
        status,body=await self.book();self.assertEqual(status,400,body);self.assertIn(b'no audio track',body)
        self.conn.execute('UPDATE video_service_state SET original_audio_heartbeat_at=NULL');self.conn.commit()
        status,body=await self.book();self.assertEqual(status,503,body)
        self.assertEqual(self.conn.execute('SELECT count(*) FROM credit_transactions').fetchone()[0],0)

    async def test_guidance_requires_new_worker_even_when_legacy_audio_is_available(self):
        for change in ('original_audio_guidance_heartbeat_at=NULL','original_audio_guidance_version=0'):
            self.conn.execute('UPDATE video_service_state SET original_audio_guidance_heartbeat_at=worker_heartbeat_at,original_audio_guidance_version=1')
            self.conn.execute('UPDATE video_service_state SET '+change);self.conn.commit()
            status,body=await self.book();self.assertEqual(status,503,body)
        self.assertEqual(self.conn.execute('SELECT count(*) FROM credit_transactions').fetchone()[0],0)

    async def test_matching_uses_server_source_duration_and_existing_price_tier(self):
        make_video(self.source,5.81,440)
        expected=video_price_quote(6,'ref2v',0,[5.83],0)['credit_cost']
        status,body=await self.book(match_original_audio_length='true',duration_seconds='20',expected_credit_cost=expected)
        self.assertEqual(status,200,body);job=json.loads(body)['job']
        self.assertEqual(job['duration_seconds'],6)
        self.assertEqual(job['output_frame_count'],141)
        self.assertEqual(job['output_duration_seconds'],5.875)
        self.assertTrue(job['match_original_audio_length'])

    async def test_matching_without_original_audio_is_rejected(self):
        status,body=await self.book(match_original_audio_length='true',original_audio_reference='')
        self.assertEqual(status,400,body)

    async def test_selected_second_video_supplies_the_soundtrack(self):
        second=self.root/'second.mp4';make_video(second,tone=660)
        data={**self.data,'original_audio_reference':'1','expected_credit_cost':video_price_quote(5,'ref2v',0,[2,2],1)['credit_cost']}
        status,body=await request(self.app,'POST','/video/jobs',data,
            [('reference_videos',('first.mp4',self.source.read_bytes(),'video/mp4')),
             ('reference_videos',('second.mp4',second.read_bytes(),'video/mp4'))])
        self.assertEqual(status,200,body);job_id=json.loads(body)['job']['id']
        target=self.root/'selected.m4a'
        target.write_bytes(bytes(self.conn.execute('SELECT original_audio FROM video_generation_queue WHERE id=%s',(job_id,)).fetchone()[0]))
        self.assertEqual(stream_hash(second,'a'),stream_hash(target,'a'))
        flags=self.conn.execute('SELECT use_audio FROM video_generation_references WHERE job_id=%s ORDER BY position',(job_id,)).fetchall()
        self.assertEqual(flags,[(False,),(True,)])

    async def test_worker_output_and_restart_recovery_keep_audio_and_clear_bytes(self):
        status,body=await self.book();self.assertEqual(status,200,body);job_id=json.loads(body)['job']['id']
        with self.conn.cursor(row_factory=dict_row) as cur:
            cur.execute("UPDATE video_generation_queue SET status='processing' WHERE id=%s RETURNING *",(job_id,));job=dict(cur.fetchone())
        self.conn.commit()
        generated=self.root/'generated.mp4';make_video(generated,124/24,880)
        worker=video_worker.VideoWorker.__new__(video_worker.VideoWorker)
        worker.pool=self.app.state.pool;worker.template=load_workflow_template();worker.update_progress=AsyncMock()
        worker.upload_frame=AsyncMock(return_value='source.mp4')
        worker.submit_prompt=AsyncMock(return_value=('test-prompt','test-client'))
        history={'outputs':{'92':{'videos':[{'filename':generated.name,'subfolder':'','type':'output'}]}}}
        worker.wait_for_prompt=AsyncMock(return_value=history)
        with patch.object(video_worker,'COMFY_OUTPUT_ROOT',self.root),patch.object(video_worker,'COMFY_INPUT_ROOT',self.root):
            await worker.process_job(job)
            workflow=worker.submit_prompt.call_args.args[1]
            self.assertIn('audio',workflow['130']['inputs'])
            self.assertEqual(workflow['125']['inputs']['latent_image'],['808',0])
            name,status,audio=self.conn.execute('SELECT output_filename,status,original_audio FROM video_generation_queue WHERE id=%s',(job_id,)).fetchone()
            self.assertEqual(status,'completed');self.assertIsNone(audio)
            self.assertEqual(stream_hash(self.source,'a'),stream_hash(self.root/name,'a'))
            # History still points to the now-removed raw file. Recovery must
            # reuse the finished artifact even after the original bytes cleared.
            again=await worker.prepare_output(job,history['outputs']['92']['videos'][0])
            self.assertEqual(again['filename'],name)

    async def test_failure_refunds_once_and_releases_original_audio(self):
        status,body=await self.book();self.assertEqual(status,200,body);job_id=json.loads(body)['job']['id']
        worker=video_worker.VideoWorker.__new__(video_worker.VideoWorker);worker.pool=self.app.state.pool
        await worker.fail_job(job_id,'Test failure');await worker.fail_job(job_id,'Duplicate failure')
        self.assertIsNone(self.conn.execute('SELECT original_audio FROM video_generation_queue WHERE id=%s',(job_id,)).fetchone()[0])
        self.assertEqual(self.conn.execute('SELECT credits FROM users WHERE id=%s',(USER,)).fetchone()[0],10000)
