import io
import tempfile
import unittest
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image

from video_core import VideoInputError
from video_extension_core import (EXTENSION_MAX_PIXELS, EXTENSION_PRICES, ExtensionMedia,
    build_extension_workflow, extension_dimensions, extension_quote, join_extension,
    normalize_uploaded_extension, prepare_extension_guide, probe_extension_media, run_ffmpeg)


class VideoExtensionCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.root = Path(cls.directory.name)
        cls.source = cls.root / 'source.mp4'
        run_ffmpeg(['-f','lavfi','-i','testsrc2=size=640x360:rate=24:duration=2',
                    '-f','lavfi','-i','sine=frequency=440:sample_rate=32000:duration=2',
                    '-c:v','libx264','-preset','ultrafast','-crf','20','-pix_fmt','yuv420p',
                    '-r','24','-fps_mode','cfr','-video_track_timescale','24000','-frames:v','48',
                    '-c:a','aac','-ar','32000','-ac','2',cls.source])
        cls.upload = normalize_uploaded_extension(cls.source.read_bytes())
        cls.normal = cls.root / 'normal.mp4'
        cls.normal.write_bytes(cls.upload.media)
        cls.silent = cls.root / 'silent.mp4'
        run_ffmpeg(['-i',cls.normal,'-map','0:v:0','-c:v','copy','-an',cls.silent])
        cw,ch = cls.upload.info.canvas
        cls.generated = cls.root / 'window.mp4'
        run_ffmpeg(['-f','lavfi','-i',f'testsrc2=size={cw}x{ch}:rate=24:duration=6.583333',
                    '-f','lavfi','-i','sine=frequency=880:sample_rate=32000:duration=6.583333',
                    '-c:v','libx264','-preset','ultrafast','-crf','20','-pix_fmt','yuv420p',
                    '-r','24','-fps_mode','cfr','-video_track_timescale','24000','-frames:v','158',
                    '-c:a','aac','-ar','32000','-ac','2',cls.generated])
        cls.generated_silent = cls.root / 'window-silent.mp4'
        run_ffmpeg(['-i',cls.generated,'-map','0:v:0','-c:v','copy','-an',cls.generated_silent])

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def frame(self, path, index):
        reader=imageio_ffmpeg.read_frames(str(path),pix_fmt='rgb24')
        try:
            meta=next(reader)
            for i,frame in enumerate(reader):
                if i==index: return Image.frombytes('RGB',meta['size'],frame)
        finally:
            reader.close()
        self.fail('Requested frame is absent')

    def test_authoritative_prices_and_frame_grid(self):
        self.assertEqual(list(EXTENSION_PRICES.values()),[110,140,190,220,250,270,300,330,330,380,420])
        for seconds, expected_frames in [(5,119),(6,136),(10,238),(15,357)]:
            quote=extension_quote(seconds)
            self.assertEqual(quote['added_frame_count'],expected_frames)
            self.assertEqual(quote['context_frame_count'],39)
            self.assertEqual(quote['added_duration_seconds'],round(expected_frames/24,6))
        for invalid in [4,16,True,5.5,'5',None]:
            with self.subTest(invalid=invalid),self.assertRaises(VideoInputError): extension_quote(invalid)

    def test_upload_preserves_aspect_and_bounds_canvas(self):
        info=self.upload.info
        self.assertEqual((info.width,info.height),(640,360))
        self.assertTrue(info.has_audio)
        self.assertEqual(info.frames,48)
        self.assertEqual(info.canvas,(640,384))
        for width,height in [(1920,1080),(1080,1920),(640,640),(512,768),(1280,720)]:
            w,h,cw,ch=extension_dimensions(width,height)
            self.assertLess(abs(w/h-width/height),.01)
            self.assertEqual(cw%32,0);self.assertEqual(ch%32,0)
            self.assertLessEqual(cw*ch,EXTENSION_MAX_PIXELS)
        with Image.open(io.BytesIO(self.upload.thumbnail)) as thumb:
            self.assertLessEqual(max(thumb.size),384)

    def test_reference_prices_reuse_ref2v_surcharge_and_include_first_image(self):
        from video_pricing import video_price_quote
        for seconds in range(5, 16):
            for count in range(9):
                quote = extension_quote(seconds, count)
                self.assertEqual(quote['credit_cost'], EXTENSION_PRICES[seconds] +
                    video_price_quote(seconds, 'ref2v', count)['reference_cost'])
                if count <= 1:
                    self.assertEqual(quote['reference_cost'], 0)
        for count in (-1, 9, True, 1.5, '1'):
            with self.assertRaises(VideoInputError): extension_quote(5, count)

    def test_reference_guides_preserve_image_order_and_unmasked_target(self):
        for count in (1, 8):
            graph = build_extension_workflow(guide_name='ending.mov', info=self.upload.info,
                duration_seconds=15, added_frames=357, context_frames=39, continue_audio=True,
                guide_has_audio=True, prompt='The character returns.', audio_prompt=None,
                seed=1, job_id='test', reference_images=[f'character{i}.png' for i in range(count)],
                scene_reference='scene.png')
            conditioning = graph['136']['inputs']
            self.assertEqual(conditioning['length'], 396)
            self.assertEqual(graph['125']['inputs']['latent_image'], ['136', 1])
            self.assertEqual(graph['202']['inputs']['positive'], ['136', 0])
            for i in range(count + 1):
                loader = conditioning[f'ref_images.ref_image_{i}'][0]
                self.assertEqual(graph[loader]['inputs']['image'], f'character{i}.png' if i < count else 'scene.png')
            self.assertEqual(graph['200']['inputs']['file'], 'ending.mov')
            self.assertFalse(any('mask' in str(node['inputs']).lower() for node in graph.values()))

    def test_legacy_context_bookings_still_build_and_prepare(self):
        guide = self.root / 'legacy-guide.mov'
        prepare_extension_guide(self.normal, guide, self.upload.info, continue_audio=False, context_frames=22)
        self.assertEqual(probe_extension_media(guide, validate_source=False).frames, 22)
        graph = build_extension_workflow(guide_name='legacy.mov', info=self.upload.info,
            duration_seconds=5, added_frames=119, context_frames=22, continue_audio=False,
            guide_has_audio=False, prompt='Continue.', audio_prompt=None, seed=1, job_id='legacy')
        self.assertEqual(graph['164']['inputs']['length'], 141)
        self.assertNotIn('audio', graph['202']['inputs'])

    def test_rejects_invalid_containers_and_overlong_sources(self):
        for data in [b'',b'not a video',b'GIF89a'+bytes(50)]:
            with self.assertRaises(VideoInputError): normalize_uploaded_extension(data)
        long_source=self.root/'long.mp4'
        run_ffmpeg(['-f','lavfi','-i','color=c=blue:s=64x64:r=24:d=61',
                    '-an','-c:v','libx264','-preset','ultrafast','-r','24',long_source])
        with self.assertRaisesRegex(VideoInputError,'60 seconds'):
            normalize_uploaded_extension(long_source.read_bytes())

    def test_gif_preserves_one_pass_and_variable_frame_delays(self):
        frames = [Image.new('RGB', (128, 96), color) for color in ('red', 'green', 'blue')]
        for loop in (0, 4):
            gif = self.root / f'loop-{loop}.gif'
            frames[0].save(gif, save_all=True, append_images=frames[1:], duration=[500, 750, 1000], loop=loop)
            result = normalize_uploaded_extension(gif.read_bytes())
            self.assertEqual(result.info.frames, 54)  # 2.25 seconds at 24 fps, once.
            self.assertFalse(result.info.has_audio)
            output = self.root / f'gif-{loop}.mp4'
            output.write_bytes(result.media)
            for index, expected in [(0, (255, 0, 0)), (13, (0, 128, 0)), (32, (0, 0, 255)), (53, (0, 0, 255))]:
                actual = self.frame(output, index).getpixel((64, 48))
                self.assertLess(max(abs(a-b) for a,b in zip(actual,expected)), 8)
            from video_extension_core import normalize_extension_source
            saved = self.root / f'saved-{loop}.mp4'
            self.assertEqual(normalize_extension_source(gif, saved, allow_copy=True).frames, 54)
            self.assertEqual(saved.read_bytes()[4:8], b'ftyp')

    def test_static_and_overlong_gifs_are_rejected(self):
        static = io.BytesIO();Image.new('RGB', (128, 96), 'blue').save(static, format='GIF')
        with self.assertRaisesRegex(VideoInputError, 'animated GIF'): normalize_uploaded_extension(static.getvalue())
        long = io.BytesIO()
        Image.new('RGB', (128, 96), 'red').save(long, format='GIF', save_all=True,
            append_images=[Image.new('RGB', (128, 96), 'blue')], duration=[31000,31000], loop=0)
        with self.assertRaisesRegex(VideoInputError, '60 seconds'): normalize_uploaded_extension(long.getvalue())

    def test_guide_uses_exact_tail_frames_and_pads_instead_of_stretching(self):
        guide=self.root/'guide.mov'
        info=self.upload.info
        self.assertTrue(prepare_extension_guide(self.normal,guide,info,continue_audio=True))
        observed=probe_extension_media(guide,validate_source=False)
        self.assertEqual(observed.frames,39)
        self.assertEqual((observed.width,observed.height),info.canvas)
        x,y=info.padding
        actual=self.frame(guide,38).crop((x,y,x+info.width,y+info.height))
        expected=self.frame(self.normal,info.frames-1)
        self.assertEqual(actual.tobytes(),expected.tobytes())

    def test_native_workflow_routes_the_guide_and_uses_expanded_window(self):
        graph=build_extension_workflow(guide_name='guide.mov',info=self.upload.info,duration_seconds=5,
            added_frames=119,context_frames=39,continue_audio=True,guide_has_audio=True,
            prompt='She waves.',audio_prompt='Soft footsteps.',seed=1,job_id='extension-test')
        self.assertEqual(graph['126']['inputs']['conditioning'],['202',0])
        self.assertEqual(graph['164']['inputs']['length'],158)
        self.assertEqual((graph['164']['inputs']['width'],graph['164']['inputs']['height']),self.upload.info.canvas)
        self.assertNotIn('first_frame',graph['164']['inputs'])
        self.assertNotIn('162',graph)
        self.assertIn('audio',graph['202']['inputs'])
        self.assertEqual(graph['124']['inputs']['steps'],8)

    def test_join_preserves_frame_order_duration_and_audio_choices(self):
        for source_audio in (True,False):
            for continue_audio in (True,False):
                with self.subTest(source_audio=source_audio,continue_audio=continue_audio):
                    source=self.normal if source_audio else self.silent
                    raw=self.generated if continue_audio else self.generated_silent
                    info=probe_extension_media(source)
                    out=self.root/f'join-{source_audio}-{continue_audio}.mp4'
                    result=join_extension(source,raw,out,info,added_frames=119,context_frames=39,continue_audio=continue_audio)
                    self.assertEqual(result.frames,info.frames+119)
                    self.assertEqual((result.width,result.height),(640,360))
                    self.assertEqual(result.has_audio,continue_audio)
                    x,y=info.padding
                    target=self.frame(raw,39).crop((x,y,x+info.width,y+info.height))
                    actual=self.frame(out,info.frames)
                    error=np.mean(np.abs(np.asarray(target,dtype=float)-np.asarray(actual,dtype=float)))
                    self.assertLess(error,6)
                    self.assertEqual(join_extension(source,raw,out,info,added_frames=119,context_frames=39,continue_audio=continue_audio),result)

    def test_recovery_mutes_an_already_joined_output_without_changing_original(self):
        out = self.root / 'recover-muted.mp4'
        joined = join_extension(self.normal,self.generated,out,self.upload.info,
            added_frames=119,context_frames=39,continue_audio=True)
        self.assertTrue(joined.has_audio)
        muted = join_extension(self.normal,self.generated,out,self.upload.info,
            added_frames=119,context_frames=39,continue_audio=False)
        self.assertFalse(muted.has_audio)
        self.assertEqual(muted.frames,joined.frames)
        self.assertTrue(probe_extension_media(self.normal).has_audio)
