import unittest
from video_core import VIDEO_PRICES, VideoInputError
from video_pricing import video_price_quote


class VideoPricingTests(unittest.TestCase):
    def test_guidance_quotes_only_the_selected_reference_grid_without_padding_to_long_output(self):
        quote=video_price_quote(20,'ref2v',2,[5.81,5.81],1)
        self.assertEqual(quote['effective_video_seconds'],[5.167,5.875])
        self.assertEqual(video_price_quote(6,'ref2v',2,[5.81],0)['effective_video_seconds'],[5.875])
        self.assertEqual(video_price_quote(20,'ref2v',2,[20.042],0)['effective_video_seconds'],[20.042])
        for invalid in (-1,1,True,'0'):
            with self.assertRaises(VideoInputError):video_price_quote(6,'ref2v',0,[5.81],invalid)

    def test_fl2v_and_single_image_quotes_use_the_reduced_duration_prices(self):
        for seconds, credits in VIDEO_PRICES.items():
            self.assertEqual(video_price_quote(seconds)["credit_cost"], credits)
            self.assertEqual(video_price_quote(seconds, "ref2v", 1)["credit_cost"], credits)

    def test_measured_reference_prices(self):
        for seconds, images, videos, expected in [
            (5, 2, [], 90), (5, 3, [], 100), (5, 6, [], 110), (5, 9, [], 120),
            (5, 0, [1], 90), (5, 0, [124/24], 200),
            (5, 0, [124/24]*2, 340), (5, 0, [124/24]*3, 530),
            (5, 3, [124/24], 210), (5, 0, [15], 210),
            (10, 9, [], 280), (10, 0, [124/24], 390), (10, 0, [15], 630),
            (20, 9, [], 620), (20, 0, [124/24], 780), (20, 0, [15], 1360),
        ]:
            with self.subTest(seconds=seconds, images=images, videos=videos):
                quote = video_price_quote(seconds, "ref2v", images, videos)
                self.assertEqual(quote["credit_cost"], expected)
                self.assertEqual(quote["base_cost"] + quote["reference_cost"], expected)

    def test_prices_never_decrease_with_more_inputs_or_longer_outputs(self):
        for output in range(5,21):
            for videos in [[], [1], [5], [15]*3, [20]*3, [481/24]*3]:
                prices = [video_price_quote(output,"ref2v",count,videos)["credit_cost"] for count in range(10)]
                self.assertEqual(prices,sorted(prices))
            for count in range(1,4):
                prices = [video_price_quote(output,"ref2v",3,[duration/4]*count)["credit_cost"] for duration in range(1,81)]
                self.assertEqual(prices,sorted(prices))
        for images in (0,1,3,9):
            for videos in ([],[1],[5],[15]*3,[20]*3,[481/24]*3):
                prices = [video_price_quote(output,"ref2v",images,videos)["credit_cost"] for output in range(5,21)]
                self.assertEqual(prices,sorted(prices))

    def test_usable_frames_are_clipped_and_metadata_precision_is_stable(self):
        self.assertEqual(video_price_quote(20,'ref2v',0,[20])['effective_video_seconds'],[19.333])
        self.assertEqual(video_price_quote(20,'ref2v',0,[481/24])['effective_video_seconds'],[20.042])
        self.assertEqual(video_price_quote(15,'ref2v',0,[20])['effective_video_seconds'],[15.083])
        with self.assertRaises(VideoInputError):
            video_price_quote(20,'ref2v',0,[20.1])
        self.assertEqual(video_price_quote(5,"ref2v",0,[15])["effective_video_seconds"], [5.167])
        self.assertEqual(video_price_quote(10,"ref2v",0,[15])["effective_video_seconds"], [10.125])
        self.assertEqual(video_price_quote(5,"ref2v",0,[5.166667]), video_price_quote(5,"ref2v",0,[5.17]))

    def test_invalid_pricing_inputs_are_rejected(self):
        for kwargs in [dict(duration_seconds=4), dict(duration_seconds=5,generation_mode="bad"),
                       dict(duration_seconds=5,reference_image_count=-1),
                       dict(duration_seconds=5,reference_image_count=True),
                       dict(duration_seconds=5,reference_image_count=10),
                       *[dict(duration_seconds=5,generation_mode="ref2v",reference_video_seconds=value)
                         for value in [[0.1],[21],[float("nan")],[float("inf")],[True],["5"],[1]*4,{}]]]:
            with self.subTest(kwargs=kwargs), self.assertRaises(VideoInputError):
                video_price_quote(**kwargs)
