"""backend.use_unmarked_edit_pictures: an editing picture the site handed out is edited without the site's mark: from
its stored copy, or with the mark computed away. The hash lookup is faked; recognising the picture, the mark and its
removal are the real ones."""
import base64
import io
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from PIL import Image, ImageFilter

import backend

H3, KLEIN = "MiniMax-H3-Image", "FLUX.2-klein-4B"


def picture(colour, size=(640, 480)):
    image = Image.new("RGB", size, colour)
    image.paste((40, 90, 160), (size[0] // 2, size[1] // 3, size[0] * 3 // 4, size[1] * 2 // 3))
    return image.filter(ImageFilter.GaussianBlur(3))


def encoded(image):
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def handed_out(image):
    return encoded(backend._add_watermark_sync(image).convert("RGB"))


class UnmarkedEditPictures(unittest.IsolatedAsyncioTestCase):
    async def test_image_1_and_every_further_picture_are_replaced_by_their_stored_copies(self):
        first, second, own = picture("gold"), picture("teal"), picture("pink")
        stored = {handed_out(first): [encoded(first)], handed_out(second): [encoded(second)]}
        sent = [handed_out(first), handed_out(second), encoded(own)]          # the third is the visitor's own upload
        job = SimpleNamespace(model=H3, image=sent[0], reference_images=sent[1:])
        edit_input = dict(reference_images=sent[1:])
        hashes = {await backend.twos_complement(str(backend.image_phash_from_base64(value)), 64): value for value in sent}
        lookup = AsyncMock(side_effect=lambda image_hash: stored.get(hashes[image_hash], []))
        with patch.object(backend, "stored_pictures_by_hash", lookup):
            await backend.use_unmarked_edit_pictures(job, edit_input)
        self.assertEqual(job.image, encoded(first))
        self.assertEqual(edit_input["reference_images"], [encoded(second), sent[2]])
        self.assertEqual(job.reference_images, edit_input["reference_images"])
        self.assertEqual(lookup.await_count, 3)

    async def test_without_a_stored_copy_the_mark_is_computed_away(self):
        original = picture("gold")
        upload = handed_out(original)
        # A stored picture with the same hash that is another picture is not used; neither is a lookup that fails.
        for lookup in (AsyncMock(return_value=[encoded(picture("teal"))]), AsyncMock(return_value=[]),
                       AsyncMock(side_effect=RuntimeError("database away"))):
            job, edit_input = SimpleNamespace(model=H3, image=upload, reference_images=[]), dict(reference_images=[])
            with patch.object(backend, "stored_pictures_by_hash", lookup):
                await backend.use_unmarked_edit_pictures(job, edit_input)
            with Image.open(io.BytesIO(base64.b64decode(job.image))) as clean:
                self.assertEqual(clean.size, original.size)
                worst = max(abs(a - b) for a, b in zip(clean.convert("RGB").tobytes(), original.tobytes()))
            self.assertLessEqual(worst, 2)                           # the picture as it was before the mark

    async def test_a_picture_without_the_mark_and_klein_are_left_as_sent(self):
        own, marked = encoded(picture("pink")), handed_out(picture("gold"))
        lookup = AsyncMock(return_value=[])
        job, edit_input = SimpleNamespace(model=H3, image=own, reference_images=[own]), dict(reference_images=[own])
        with patch.object(backend, "stored_pictures_by_hash", lookup):
            await backend.use_unmarked_edit_pictures(job, edit_input)
            self.assertEqual((job.image, edit_input["reference_images"]), (own, [own]))
            lookup.reset_mock()
            klein = SimpleNamespace(model=KLEIN, image=marked, reference_images=[])
            await backend.use_unmarked_edit_pictures(klein, dict(reference_images=[]))
            await backend.use_unmarked_edit_pictures(SimpleNamespace(model=H3, image=marked, reference_images=[]), None)
        self.assertEqual((klein.image, lookup.await_count), (marked, 0))


if __name__ == "__main__":
    unittest.main()
