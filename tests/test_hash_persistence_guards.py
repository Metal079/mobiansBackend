import json
import base64
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi import BackgroundTasks

import backend
from generation_delivery import GenerationDelivery, PreparedImage


class _DummyImage:
    def convert(self, _mode):
        return self


class _FakeCursor:
    def __init__(self, fetchone_results=None):
        self.execute_calls = []
        self.executemany_calls = []
        self.fetchone_results = list(fetchone_results or [])

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def execute(self, query, params=None):
        self.execute_calls.append((query, params))

    async def executemany(self, query, values):
        self.executemany_calls.append((query, list(values)))

    async def fetchone(self):
        if self.fetchone_results:
            return self.fetchone_results.pop(0)
        return None


class _FakeConnection:
    def __init__(self, cursor):
        self._cursor = cursor
        self.commit_calls = 0

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    def cursor(self):
        return self._cursor

    async def commit(self):
        self.commit_calls += 1


class _FakePool:
    def __init__(self, connection):
        self._connection = connection

    def connection(self):
        return self._connection


def _completed_job_details():
    return {
        "status": "completed",
        "last_updated_date": 1,
        "queue_position": None,
        "error_message": None,
        "finished_images": "{img1,img2,img3,img4}",
        "prompt": "prompt",
        "prompt_template": None,
        "negative_prompt": "negative",
        "seed": 123,
        "guidance_scale": 7,
        "job_type": "txt2img",
        "model": "novaMobianXL_v20",
        "loras": [],
        "lossy_images": False,
        "user_id": "user-1",
        "credit_cost": 10,
        "refunded": False,
        "control_image": None,
    }


class HashPersistenceGuardTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        backend._hash_persistence_scheduled_job_ids.clear()

    async def test_schedule_hash_persistence_avoids_duplicate_in_process_work(self):
        background_tasks = BackgroundTasks()

        async def fake_task(*_args):
            return True

        first = backend._schedule_hash_persistence("job-1", background_tasks, fake_task)
        second = backend._schedule_hash_persistence("job-1", background_tasks, fake_task)

        self.assertTrue(first)
        self.assertFalse(second)
        self.assertEqual(len(background_tasks.tasks), 1)

    async def test_insert_image_hashes_replaces_rows_without_read_checks(self):
        cursor = _FakeCursor()
        connection = _FakeConnection(cursor)
        metadata = {
            "prompt": "prompt",
            "negative_prompt": "negative",
            "seed": 123,
            "guidance_scale": 7,
            "model": "novaMobianXL_v20",
            "loras": [],
        }

        with patch.object(backend, "db_pool", _FakePool(connection)):
            await backend.insert_image_hashes([11, 22, 33, 44], metadata, SimpleNamespace(job_id="job-1"))

        executed_queries = [query for query, _params in cursor.execute_calls]
        self.assertEqual(connection.commit_calls, 1)
        self.assertFalse(any("SELECT finished_images_index" in query for query in executed_queries))
        self.assertEqual(len(executed_queries), 2)
        self.assertIn("SELECT pg_advisory_xact_lock(%s)", executed_queries[0])
        self.assertIn("DELETE FROM hashes WHERE job_id = %s", executed_queries[1])
        insert_query, values = cursor.executemany_calls[0]
        self.assertNotIn("ON CONFLICT", insert_query)
        self.assertEqual(len(values), 4)
        self.assertEqual(len(cursor.executemany_calls), 1)

    async def test_get_job_status_skips_duplicate_background_task_in_process(self):
        background_tasks = BackgroundTasks()
        backend._hash_persistence_scheduled_job_ids.add("job-1")

        with patch.object(
            backend, "get_generation_status_details", AsyncMock(return_value=_completed_job_details())
        ):
            response = await backend.get_job_status(SimpleNamespace(job_id="job-1"), background_tasks)

        self.assertEqual(json.loads(response.body), {"status": "completed"})
        self.assertEqual(len(background_tasks.tasks), 0)

    async def test_get_job_status_schedules_first_background_task(self):
        background_tasks = BackgroundTasks()

        with patch.object(
            backend, "get_generation_status_details", AsyncMock(return_value=_completed_job_details())
        ):
            response = await backend.get_job_status(SimpleNamespace(job_id="job-1"), background_tasks)

        self.assertEqual(json.loads(response.body), {"status": "completed"})
        self.assertEqual(len(background_tasks.tasks), 1)

    async def test_edit_hashes_are_separate_and_exclude_private_inputs(self):
        cursor = _FakeCursor()
        connection = _FakeConnection(cursor)
        metadata = dict(prompt="Make the jacket red", seed=42, guidance_scale=1,
                        model="FLUX.2-klein-4B", job_type="instruction_edit",
                        edit_provenance={"instruction": "Make the jacket red", "steps": 4,
                                         "parent_image_uuid": "private-id", "reference_images": ["private-pixels"]})
        with patch.object(backend, "db_pool", _FakePool(connection)):
            await backend.insert_image_hashes([123], metadata, SimpleNamespace(job_id="job-1"))
        query, values = cursor.executemany_calls[0]
        self.assertIn("INSERT INTO public.image_edit_hashes", query)
        self.assertEqual(values[0][3], "Make the jacket red")
        self.assertEqual(json.loads(values[0][-1]), {"instruction": "Make the jacket red", "steps": 4})
        self.assertNotIn("private", str(values))
        self.assertEqual(connection.commit_calls, 1)

    async def test_completed_edit_endpoints_schedule_prompt_lookup_index(self):
        details={**_completed_job_details(),"job_type":"instruction_edit","model":"FLUX.2-klein-4B",
                 "prompt":"Make the jacket red","edit_provenance":{"instruction":"Make the jacket red","steps":4}}
        for endpoint in (backend.get_job,backend.get_job_status):
            with self.subTest(endpoint=endpoint.__name__):
                backend._hash_persistence_scheduled_job_ids.clear()
                persist=AsyncMock(return_value=True)
                service=GenerationDelivery(AsyncMock(return_value=details),backend._job_image_hash_metadata,persist,
                    prepare=lambda value,metadata:PreparedImage(b'watermarked','image/png',42))
                self.addAsyncCleanup(service.close)
                tasks=BackgroundTasks()
                with patch.object(backend,'get_generation_status_details',AsyncMock(return_value=details)), \
                     patch.object(backend,'_get_delivery_coordinator',return_value=service):
                    response=await endpoint(SimpleNamespace(job_id='job-1'),tasks,{'user_id':'user-1'})
                    await tasks()
                    await service.close()
                self.assertEqual(json.loads(response.body)['status'],'completed')
                persist.assert_awaited_once()
                self.assertEqual(persist.await_args.args[0].metadata['edit_provenance'],details['edit_provenance'])

    async def test_get_job_skips_duplicate_background_task_in_process(self):
        details=_completed_job_details();persist=AsyncMock(return_value=True)
        service=GenerationDelivery(AsyncMock(return_value=details),backend._job_image_hash_metadata,persist,
            prepare=lambda value,metadata:PreparedImage(('watermarked-'+value).encode(),'image/png',42))
        self.addAsyncCleanup(service.close)
        background_tasks=BackgroundTasks()
        backend._hash_persistence_scheduled_job_ids.add('job-1')
        with patch.object(backend,'get_generation_status_details',AsyncMock(return_value=details)), \
             patch.object(backend,'_get_delivery_coordinator',return_value=service):
            first=await backend.get_job(SimpleNamespace(job_id='job-1'),background_tasks)
            second=await backend.get_job(SimpleNamespace(job_id='job-1'),background_tasks)
            await service.close()
        expected=[base64.b64encode(('watermarked-img'+str(i)).encode()).decode() for i in range(1,5)]
        self.assertEqual(json.loads(first.body)['result'],expected)
        self.assertEqual(first.body,second.body)
        self.assertEqual(len(background_tasks.tasks),0)
        persist.assert_awaited_once()

    async def test_run_hash_persistence_task_clears_in_process_guard(self):
        backend._hash_persistence_scheduled_job_ids.add("job-1")
        task = AsyncMock(return_value=True)

        await backend._run_hash_persistence_task("job-1", task)

        self.assertNotIn("job-1", backend._hash_persistence_scheduled_job_ids)
        task.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
