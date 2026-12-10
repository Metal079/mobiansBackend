import asyncio
import base64
import importlib.util
import io
from pathlib import Path
import time
import unittest
from unittest.mock import AsyncMock
from unittest.mock import patch

from PIL import Image
from generation_delivery import GenerationDelivery, PreparedImage, prepare_generation_image


def payload(job_id='job', revision=1, count=4):
    return dict(id=job_id,status='completed',last_updated_date=revision,
                finished_images='{'+','.join(str(i) for i in range(count))+'}',
                prompt='prompt',model='model',user_id='owner')


def fake_prepare(value,metadata):
    return PreparedImage(value.encode(),'image/png',int(value))


class DeliveryCoordinatorTests(unittest.IsolatedAsyncioTestCase):
    async def coordinator(self, **kwargs):
        load=kwargs.pop('load',AsyncMock(side_effect=lambda job:payload(job)))
        persist=kwargs.pop('persist',AsyncMock(return_value=True))
        service=GenerationDelivery(load,lambda p:{'model':p['model']},persist,
                                   prepare=kwargs.pop('prepare',fake_prepare),**kwargs)
        self.addAsyncCleanup(service.close)
        return service,load,persist

    async def settle(self, service):
        while service.tasks:
            await asyncio.gather(*list(service.tasks),return_exceptions=True)

    async def test_repeated_polls_and_simultaneous_images_share_one_payload_and_preparation(self):
        service,load,persist=await self.coordinator()
        records=await asyncio.gather(*(service.get('job',1) for _ in range(12)))
        images=await asyncio.gather(*(records[0].image(i) for i in range(4)))
        await self.settle(service)
        self.assertTrue(all(r is records[0] for r in records))
        self.assertEqual([p.data for p in images],[b'0',b'1',b'2',b'3'])
        self.assertEqual(service.stats['prepared_images'],4)
        load.assert_awaited_once_with('job');persist.assert_awaited_once()
        await service.get('job',1)
        self.assertEqual(service.stats['payload_loads'],1)

    async def test_first_image_does_not_wait_for_hash_database_write(self):
        started=asyncio.Event();release=asyncio.Event()
        async def persist(*_):
            started.set();await release.wait();return True
        service,_,_=await self.coordinator(persist=persist)
        try:
            record=await service.get('job',1)
            self.assertEqual((await asyncio.wait_for(record.image(0),1)).data,b'0')
            await asyncio.wait_for(started.wait(),1)
            self.assertFalse(record.hash_success)
        finally:release.set()

    async def test_cancelled_client_does_not_cancel_shared_payload_flight(self):
        started=asyncio.Event();release=asyncio.Event()
        async def loader(job):
            started.set();await release.wait();return payload(job)
        service,_,_=await self.coordinator(load=loader)
        first=asyncio.create_task(service.get('job',1));await started.wait()
        first.cancel()
        with self.assertRaises(asyncio.CancelledError):await first
        release.set();second=await service.get('job',1)
        self.assertEqual(len(await second.all_images()),4)
        self.assertEqual(service.stats['payload_loads'],1)

    async def test_hash_failure_retries_without_reencoding_images(self):
        service,load,persist=await self.coordinator(persist=AsyncMock(side_effect=[False,True]))
        record=await service.get('job',1);await self.settle(service)
        self.assertFalse(record.hash_success)
        await service.get('job',1);await self.settle(service)
        self.assertTrue(record.hash_success);self.assertEqual(persist.await_count,2)
        self.assertEqual(service.stats['prepared_images'],4);load.assert_awaited_once()

    async def test_new_revision_invalidates_output_and_old_poll_redirects_to_current_payload(self):
        load=AsyncMock(return_value=payload(revision=2,count=1))
        service,_,_=await self.coordinator(load=load)
        record=await service.get('job',1);await self.settle(service)
        self.assertEqual(record.revision,'2')
        self.assertIs(await service.get('job',2),record)
        self.assertIs(await service.get('job',1),record)
        load.assert_awaited_once()
        load.return_value=payload(revision=3,count=2)
        newer=await service.get('job',3)
        self.assertEqual(len(await newer.all_images()),2)
        self.assertNotEqual(record.revision,newer.revision)

    async def test_stale_hash_refreshes_without_another_poll_and_without_admission_deadlock(self):
        load=AsyncMock(side_effect=[payload(revision=1,count=4),payload(revision=2,count=1)])
        persist=AsyncMock(side_effect=[False,True])
        revision=AsyncMock(return_value=2)
        service,_,_=await self.coordinator(load=load,persist=persist,
            current_revision=revision,admitted_jobs=1)
        old=await service.get('job',1)
        await asyncio.wait_for(self.settle(service),2)
        current=service.cache[('job','2')]
        self.assertTrue(current.hash_success)
        self.assertEqual(len(await old.all_images()),4)
        self.assertEqual(len(await current.all_images()),1)
        self.assertEqual([call.args[0].revision for call in persist.await_args_list],['1','2'])
        self.assertEqual(load.await_count,2)

    async def test_same_revision_hash_failure_does_not_loop_or_reload(self):
        service,load,persist=await self.coordinator(persist=AsyncMock(return_value=False),
            current_revision=AsyncMock(return_value=1))
        await service.get('job',1)
        await asyncio.wait_for(self.settle(service),2)
        load.assert_awaited_once();persist.assert_awaited_once()

    async def test_shutdown_drains_stale_revision_refresh(self):
        started=asyncio.Event();release=asyncio.Event()
        async def revision(_):
            started.set();await release.wait();return 2
        service,load,persist=await self.coordinator(
            load=AsyncMock(side_effect=[payload(revision=1),payload(revision=2)]),
            persist=AsyncMock(side_effect=[False,True]),current_revision=revision,admitted_jobs=1)
        await service.get('job',1);await started.wait()
        closing=asyncio.create_task(service.close());await asyncio.sleep(0)
        self.assertFalse(closing.done())
        release.set();await asyncio.wait_for(closing,2)
        self.assertEqual(load.await_count,2);self.assertEqual(persist.await_count,2)
        self.assertTrue(persist.await_args_list[-1].args[0].hash_success)

    async def test_ttl_and_lru_limits_release_cached_outputs(self):
        clock=[0]
        service,load,_=await self.coordinator(clock=lambda:clock[0],ttl=300,max_jobs=2,max_bytes=8)
        for job in ['a','b','c']:
            await service.get(job,1);await self.settle(service)
        self.assertEqual(list(service.cache),[('b','1'),('c','1')])
        self.assertLessEqual(service.bytes,8)
        clock[0]=301
        await service.get('b',1);await self.settle(service)
        self.assertEqual(load.await_count,4)

    async def test_oversized_output_is_served_but_not_cached(self):
        service,load,_=await self.coordinator(max_bytes=1)
        for _ in range(2):
            record=await service.get('job',1)
            self.assertEqual(len(await record.all_images()),4)
            await self.settle(service)
        self.assertFalse(service.cache);self.assertEqual(service.bytes,0)
        self.assertEqual(load.await_count,2)

    async def test_admission_precedes_loading_blob_payload(self):
        release=asyncio.Event();started=asyncio.Event();calls=[]
        async def loader(job):
            calls.append(job);started.set();await release.wait();return payload(job)
        service,_,_=await self.coordinator(load=loader,admitted_jobs=1)
        first=asyncio.create_task(service.get('a',1));await started.wait()
        second=asyncio.create_task(service.get('b',1));await asyncio.sleep(.01)
        try:self.assertEqual(calls,['a'])
        finally:release.set()
        await asyncio.gather(first,second)

    async def test_partial_decode_failure_keeps_successful_images_but_does_not_write_partial_hashes(self):
        def prepare(value,metadata):
            if value=='1':raise ValueError('corrupt image')
            return fake_prepare(value,metadata)
        service,load,persist=await self.coordinator(prepare=prepare)
        record=await service.get('job',1)
        self.assertEqual((await record.image(0)).data,b'0')
        with self.assertRaisesRegex(ValueError,'corrupt'):await record.image(1)
        self.assertEqual((await record.image(2)).data,b'2')
        await self.settle(service)
        persist.assert_not_awaited();self.assertFalse(service.cache)
        await service.get('job',1);await self.settle(service)
        self.assertEqual(load.await_count,2)

    async def test_shutdown_drains_preparation_and_hashing_before_returning(self):
        release=asyncio.Event();started=asyncio.Event()
        async def persist(*_):started.set();await release.wait();return True
        service,_,_=await self.coordinator(persist=persist)
        await service.get('job',1);await started.wait()
        closing=asyncio.create_task(service.close());await asyncio.sleep(0)
        try:
            self.assertFalse(closing.done())
            with self.assertRaisesRegex(RuntimeError,'shutting down'):await service.get('new',1)
        finally:release.set()
        await closing
        self.assertFalse(service.tasks);self.assertEqual(service.bytes,0)

    async def test_shutdown_handles_finished_tasks_with_done_callbacks_still_queued(self):
        service,_,_=await self.coordinator()
        task=asyncio.create_task(asyncio.sleep(0))
        await task
        service._track(task)
        original=asyncio.gather
        calls=0
        def bounded_gather(*args,**kwargs):
            nonlocal calls
            calls+=1
            if calls>3:raise AssertionError('Shutdown spins on a finished task')
            return original(*args,**kwargs)
        with patch('asyncio.gather',side_effect=bounded_gather):
            await service.close()
        self.assertFalse(service.tasks)


if __name__=='__main__':unittest.main()
