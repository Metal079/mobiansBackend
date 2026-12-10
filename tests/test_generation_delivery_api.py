import asyncio
import base64
from contextlib import asynccontextmanager
import json
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from fastapi import BackgroundTasks, HTTPException
import backend
from generation_delivery import GenerationDelivery, PreparedImage
from test_hash_persistence_guards import _FakeCursor, _FakeConnection, _FakePool


def details():
    return dict(id='job',status='completed',queue_position=None,last_updated_date=1,error_message=None,
        finished_images='{0,1,2,3}',prompt='fox in a jacket',prompt_template=None,
        negative_prompt='',seed=42,guidance_scale=7,job_type='txt2img',model='novaFurryXL_ilV140',
        loras=[],lossy_images=False,user_id='owner',credit_cost=0,refunded=False,
        control_image=None,edit_provenance=None)


class DeliveryEndpointTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.details=details()
        self.original_status=backend.get_generation_status_details
        self.load=AsyncMock(side_effect=lambda _:dict(self.details))
        self.persist=AsyncMock(return_value=True)
        self.service=GenerationDelivery(self.load,backend._job_image_hash_metadata,self.persist,
            prepare=lambda value,meta:PreparedImage(('image-'+value).encode(),'image/png',int(value)))
        self.addAsyncCleanup(self.service.close)
        self.status=AsyncMock(side_effect=lambda _:dict(self.details) if self.details is not None else None)
        self.status_patch=patch.object(backend,'get_generation_status_details',self.status)
        self.status_patch.start();self.addCleanup(self.status_patch.stop)
        self.factory=patch.object(backend,'_get_delivery_coordinator',return_value=self.service)
        self.factory.start();self.addCleanup(self.factory.stop)
        backend._hash_persistence_scheduled_job_ids.clear()

    async def test_status_response_does_not_fetch_images_inline(self):
        tasks=BackgroundTasks()
        response=await backend.get_job_status(SimpleNamespace(job_id='job'),tasks,None)
        self.assertEqual(json.loads(response.body),{'status':'completed'})
        self.load.assert_not_awaited();self.assertEqual(len(tasks.tasks),1)

    async def test_binary_download_and_legacy_fallback_share_exact_output(self):
        responses=await asyncio.gather(*(backend.get_job_image('job',i,None) for i in range(4)))
        result=await backend.get_job(SimpleNamespace(job_id='job'),BackgroundTasks(),None)
        self.assertEqual([base64.b64decode(x) for x in json.loads(result.body)['result']],
                         [x.body for x in responses])
        self.assertTrue(all(x.media_type=='image/png' for x in responses))
        self.assertTrue(all(x.headers['cache-control']=='private, max-age=3600' for x in responses))
        self.load.assert_awaited_once()

    async def test_owner_checks_run_before_cache_hits_and_recheck_replaced_payload(self):
        self.details.update(model='FLUX.2-klein-4B',job_type='instruction_edit')
        await backend.get_job_image('job',0,{'user_id':'owner'})
        for user,status in [(None,401),({'user_id':'other'},404),({'user_id':'owner','is_banned':True},403)]:
            with self.subTest(user=user),self.assertRaises(HTTPException) as error:
                await backend.get_job_image('job',0,user)
            self.assertEqual(error.exception.status_code,status)
        self.load.assert_awaited_once()

    async def test_owner_change_between_status_and_payload_is_not_served(self):
        self.load.side_effect=None
        self.load.return_value={**self.details,'model':'FLUX.2-klein-4B','user_id':'private-owner'}
        with self.assertRaises(HTTPException) as error:
            await backend.get_job_image('job',0,None)
        self.assertEqual(error.exception.status_code,401)

    async def test_single_image_edit_and_invalid_indices_keep_existing_responses(self):
        self.details.update(model='FLUX.2-klein-4B',job_type='instruction_edit',finished_images='{0}')
        self.assertEqual((await backend.get_job_image('job',0,{'user_id':'owner'})).body,b'image-0')
        for index,status in [(1,404),(-1,400),(4,400)]:
            with self.subTest(index=index),self.assertRaises(HTTPException) as error:
                await backend.get_job_image('job',index,{'user_id':'owner'})
            self.assertEqual(error.exception.status_code,status)

    async def test_pending_missing_and_empty_jobs_keep_protocol(self):
        self.details['status']='processing'
        with self.assertRaises(HTTPException) as error:await backend.get_job_image('job',0,None)
        self.assertEqual(error.exception.status_code,409)
        self.details.update(status='completed',finished_images='{}')
        with self.assertRaises(HTTPException) as error:await backend.get_job_image('job',0,None)
        self.assertEqual(error.exception.status_code,404)
        response=await backend.get_job(SimpleNamespace(job_id='job'),BackgroundTasks(),None)
        self.assertEqual(json.loads(response.body),dict(status='error',message='Job completed but no images found'))
        self.details=None
        with self.assertRaises(HTTPException) as error:await backend.get_job_image('job',0,None)
        self.assertEqual(error.exception.status_code,404)

    async def test_failed_job_refund_conditions_and_shape_are_preserved(self):
        self.details.update(status='failed',error_message='bad adapter',credit_cost=10)
        cursor=_FakeCursor(fetchone_results=[(True,100,10)])
        with patch.object(backend,'db_pool',_FakePool(_FakeConnection(cursor))):
            response=await backend.get_job(SimpleNamespace(job_id='job'),BackgroundTasks(),None)
        body=json.loads(response.body)
        self.assertEqual(body['status'],'failed');self.assertEqual(body['refund']['credits_refunded'],10)
        self.assertEqual(len(cursor.execute_calls),1)
        self.details['refunded']=True
        with patch.object(backend,'db_pool',None):
            response=await backend.get_job(SimpleNamespace(job_id='job'),BackgroundTasks(),None)
        self.assertEqual(json.loads(response.body),dict(status='failed',message='bad adapter'))

    async def test_status_sql_is_narrow_and_queue_position_only_runs_for_pending(self):
        for status in ['pending','completed']:
            with self.subTest(status=status):
                cursor=_FakeCursor(fetchone_results=[('job',status,None,False,'txt2img','model','error','owner',0,False,1)])
                @asynccontextmanager
                async def connection(*_):yield _FakeConnection(cursor)
                with patch.object(backend,'db_connection',connection), \
                     patch.object(backend,'get_pending_queue_position',AsyncMock(return_value=7)) as position:
                    value=await self.original_status('job')
                sql=cursor.execute_calls[0][0]
                for forbidden in ['finished_images','control_image','edit_input']:
                    self.assertNotIn(forbidden,sql)
                self.assertEqual(position.await_count,1 if status=='pending' else 0)
                self.assertEqual(value['queue_position'],7 if status=='pending' else None)

    async def test_stale_hash_revision_cannot_replace_current_rows(self):
        cursor=_FakeCursor(fetchone_results=[('completed','new')])
        connection=_FakeConnection(cursor)
        with patch.object(backend,'db_pool',_FakePool(connection)):
            result=await backend.insert_image_hashes([1],{},SimpleNamespace(job_id='job'),expected_revision='old')
        self.assertFalse(result)
        self.assertTrue(any('FOR SHARE' in q for q,_ in cursor.execute_calls))
        self.assertFalse(any('DELETE' in q for q,_ in cursor.execute_calls))
        self.assertFalse(cursor.executemany_calls)

    async def test_successful_revision_keeps_atomic_advisory_delete_insert_writer(self):
        cursor=_FakeCursor(fetchone_results=[('completed','same')]);connection=_FakeConnection(cursor)
        with patch.object(backend,'db_pool',_FakePool(connection)):
            result=await backend.insert_image_hashes([1,2],{},SimpleNamespace(job_id='job'),expected_revision='same')
        self.assertTrue(result);self.assertEqual(connection.commit_calls,1)
        queries=[q for q,_ in cursor.execute_calls]
        self.assertIn('pg_advisory_xact_lock',queries[0]);self.assertIn('FOR SHARE',queries[1])
        self.assertIn('DELETE FROM hashes',queries[2]);self.assertEqual(len(cursor.executemany_calls[0][1]),2)

    async def test_shutdown_drains_delivery_before_database_and_http_session(self):
        calls=[]
        async def delivery():calls.append('delivery')
        async def database():calls.append('database')
        async def session():calls.append('session')
        with patch.object(backend,'_delivery_coordinator',SimpleNamespace(close=delivery)), \
             patch.object(backend,'db_pool',SimpleNamespace(close=database)), \
             patch.object(backend,'session',SimpleNamespace(close=session)):
            await backend.shutdown_event()
        self.assertEqual(calls,['delivery','database','session'])


if __name__=='__main__':unittest.main()
