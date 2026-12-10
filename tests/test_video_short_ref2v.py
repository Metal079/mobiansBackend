import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from video_core import REF2V_PRICES, VideoInputError, build_minimax_h3_workflow, duration_for_frames, h3_audio_steps, h3_video_frames, price_for_duration
from video_pricing import video_price_quote, VIDEO_PRICING_VERSION
from video_test_support import connect_temp, test_app, request, png, USER
from test_video_original_audio import make_video


class ShortRef2vCoreTests(unittest.TestCase):
    def test_only_ref2v_accepts_three_and_four_seconds(self):
        for seconds,frames in ((3,73),(4,107)):
            self.assertEqual(price_for_duration(seconds,'ref2v'),REF2V_PRICES[seconds])
            self.assertEqual(h3_video_frames(seconds),frames)
            with self.assertRaises(VideoInputError):price_for_duration(seconds)
            graph=build_minimax_h3_workflow(generation_mode='ref2v',reference_videos=[{'name':'source.mp4'}],
                original_audio_name='audio.wav',original_audio_reference=0,duration_seconds=seconds,
                prompt='Preserve the source performance.',audio_prompt=None,aspect_ratio='landscape',seed=1,job_id='test')
            self.assertEqual(graph['136']['inputs']['length'],frames)
            self.assertEqual(graph['807']['inputs']['width'],h3_audio_steps(frames))
        self.assertEqual(h3_audio_steps(73),122)
        self.assertEqual(h3_video_frames(3.13),90)
        self.assertEqual(duration_for_frames(90),4)
        self.assertEqual(h3_video_frames(.25),73)
        with self.assertRaises(VideoInputError):price_for_duration(2,'ref2v')

    def test_short_prices_remain_monotonic_and_nonnegative(self):
        for pictures in (0,1,3,9):
            for videos in ([],[.25],[3.13],[20.04],[20.04]*3):
                quotes=[video_price_quote(seconds,'ref2v',pictures,videos) for seconds in (3,4,5)]
                prices=[q['credit_cost'] for q in quotes]
                self.assertEqual(prices,sorted(prices))
                self.assertTrue(all(q['reference_cost']>=0 for q in quotes))


@unittest.skipUnless(os.environ.get('MOBIANS_VIDEO_TEST_DB')=='1','Temporary SQL opt-in')
class ShortRef2vApiTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.conn=connect_temp();self.addCleanup(self.conn.close);self.app=test_app(self.conn)

    async def test_mode_specific_config_booking_and_refund(self):
        status,body=await request(self.app,'GET','/video/config');self.assertEqual(status,200)
        config=json.loads(body)
        self.assertEqual(config['durations'],list(range(5,21)))
        self.assertEqual(config['ref2v_durations'],list(range(3,21)))
        for seconds in (3,4):
            data=dict(generation_mode='ref2v',duration_seconds=str(seconds),reference_image_count='1')
            status,body=await request(self.app,'POST','/video/quote',data);self.assertEqual(status,200,body)
            quote=json.loads(body)
            data.update(prompt='An animated character waves.',aspect_ratio='square',
                        pricing_version=quote['pricing_version'],expected_credit_cost=str(quote['credit_cost']))
            status,body=await request(self.app,'POST','/video/jobs',data,[('reference_images',('image.png',png(),'image/png'))])
            self.assertEqual(status,200,body);job=json.loads(body)['job']
            self.assertEqual(job['duration_seconds'],seconds)
            status,body=await request(self.app,'DELETE','/video/jobs/'+job['id']);self.assertEqual(status,200,body)
        self.assertEqual(self.conn.execute('SELECT credits FROM users WHERE id=%s',(USER,)).fetchone()[0],10000)

    async def test_old_worker_and_short_image_animation_are_rejected_without_charge(self):
        for seconds in (3,4):
            status,body=await request(self.app,'POST','/video/quote',dict(duration_seconds=seconds,generation_mode='fl2v'))
            self.assertEqual(status,400,body)
            status,body=await request(self.app,'POST','/video/jobs',dict(prompt='Move.',duration_seconds=seconds,aspect_ratio='square'),
                                     [('first_frame',('image.png',png(),'image/png'))])
            self.assertEqual(status,400,body)
        self.conn.execute('UPDATE video_service_state SET ref2v_short_heartbeat_at=NULL');self.conn.commit()
        status,body=await request(self.app,'GET','/video/config')
        self.assertEqual(json.loads(body)['ref2v_durations'],list(range(5,21)))
        status,body=await request(self.app,'POST','/video/jobs',dict(prompt='Move.',generation_mode='ref2v',duration_seconds=3,
            aspect_ratio='square',pricing_version=VIDEO_PRICING_VERSION,expected_credit_cost=REF2V_PRICES[3]),
            [('reference_images',('image.png',png(),'image/png'))])
        self.assertEqual(status,503,body)
        self.assertEqual(self.conn.execute('SELECT count(*) FROM credit_transactions').fetchone()[0],0)

    async def test_matching_three_second_source_uses_short_grid(self):
        with TemporaryDirectory() as folder:
            path=Path(folder)/'short.mp4';make_video(path,3.13)
            quote=video_price_quote(4,'ref2v',0,[3.17],0)
            status,body=await request(self.app,'POST','/video/jobs',dict(prompt='Keep the performance.',
                generation_mode='ref2v',duration_seconds=4,aspect_ratio='landscape',original_audio_reference=0,
                match_original_audio_length='true',pricing_version=VIDEO_PRICING_VERSION,expected_credit_cost=quote['credit_cost']),
                [('reference_videos',('short.mp4',path.read_bytes(),'video/mp4'))])
            self.assertEqual(status,200,body);job=json.loads(body)['job']
            self.assertEqual(job['output_frame_count'],90)
            self.assertEqual(job['output_duration_seconds'],3.75)
            self.assertEqual(job['duration_seconds'],4)
            self.assertTrue(job['original_audio_guidance'])
