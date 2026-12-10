"""Real ASGI routes with isolated payloads; startup/notifiers never run."""
import asyncio
import base64
import io
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock,patch

import httpx
from PIL import Image
import backend
from generation_delivery import GenerationDelivery,prepare_generation_image
from test_generation_delivery_api import details


class DeliveryHttpTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        raw=io.BytesIO()
        Image.new('RGB',(128,128),(30,80,140)).save(raw,format='PNG')
        self.encoded=base64.b64encode(raw.getvalue()).decode()
        self.details=details();self.details['finished_images']='{'+','.join([self.encoded]*4)+'}'
        self.load=AsyncMock(side_effect=lambda _:dict(self.details))
        self.persist=AsyncMock(return_value=True)
        self.service=GenerationDelivery(self.load,backend._job_image_hash_metadata,self.persist)
        self.addAsyncCleanup(self.service.close)
        for name,value in [('get_generation_status_details',AsyncMock(side_effect=lambda _:dict(self.details))),
                           ('_get_delivery_coordinator',lambda:self.service)]:
            guard=patch.object(backend,name,value);guard.start();self.addCleanup(guard.stop)
        backend.app.dependency_overrides[backend.get_current_user]=lambda:dict(user_id='owner')
        self.addCleanup(backend.app.dependency_overrides.pop,backend.get_current_user,None)
        backend._hash_persistence_scheduled_job_ids.clear()
        self.client=httpx.AsyncClient(transport=httpx.ASGITransport(app=backend.app),base_url='http://delivery.test')
        self.addAsyncCleanup(self.client.aclose)

    async def test_http_polls_downloads_and_fallback_share_exact_pixels_metadata_and_committed_hashes(self):
        polls=await asyncio.gather(*(self.client.post('/get_job_status/',json={'job_id':'job'}) for _ in range(10)))
        self.assertTrue(all(p.status_code==200 and p.json()=={'status':'completed'} for p in polls))
        images=await asyncio.gather(*(self.client.get(f'/get_job_image/job/{i}') for i in range(4)))
        expected=prepare_generation_image(self.encoded,backend._job_image_hash_metadata(self.details))
        for response in images:
            self.assertEqual(response.status_code,200);self.assertEqual(response.content,expected.data)
            self.assertTrue(response.headers['content-type'].startswith('image/png'))
        fallback=await self.client.post('/get_job/',json={'job_id':'job'})
        self.assertEqual(fallback.status_code,200)
        self.assertEqual(fallback.json()['result'],[base64.b64encode(expected.data).decode()]*4)
        await self.service.close()
        self.load.assert_awaited_once_with('job');self.persist.assert_awaited_once()
        self.assertEqual([i.image_hash for i in self.persist.await_args.args[1]],[expected.image_hash]*4)
        self.assertEqual(self.service.stats['prepared_images'],4)

    async def test_http_private_edit_authorizes_before_warm_cache_access(self):
        self.details.update(job_type='instruction_edit',model='FLUX.2-klein-4B',finished_images='{'+self.encoded+'}')
        allowed=await self.client.get('/get_job_image/job/0');self.assertEqual(allowed.status_code,200)
        backend.app.dependency_overrides[backend.get_current_user]=lambda:dict(user_id='stranger')
        for method,path,kwargs in [('GET','/get_job_image/job/0',{}),('POST','/get_job/',{'json':{'job_id':'job'}}),
                                   ('POST','/get_job_status/',{'json':{'job_id':'job'}})]:
            denied=await self.client.request(method,path,**kwargs)
            self.assertEqual(denied.status_code,404)
        self.load.assert_awaited_once()


if __name__=='__main__':unittest.main()
