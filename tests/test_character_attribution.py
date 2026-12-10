"""Image API metadata tests with fixture queues; no workers or credit writes."""
import json
import unittest
from unittest.mock import AsyncMock, patch
from uuid import UUID

import backend
from character_support import record_attributed_job
from test_hash_persistence_guards import _FakeCursor, _FakeConnection, _FakePool

OWNER = '11111111-1111-4111-8111-111111111111'
CHARACTER = '22222222-2222-4222-8222-222222222222'
LOOK = '33333333-3333-4333-8333-333333333333'


class CharacterAttributionTests(unittest.IsolatedAsyncioTestCase):
    async def test_tracking_failure_rolls_back_telemetry_without_failing_generation(self):
        cur = _FakeCursor()
        with patch('character_support.validate_attribution', AsyncMock(side_effect=RuntimeError('Fixture catalog failure'))), self.assertLogs(level='ERROR'):
            result = await record_attributed_job(cur, 'fixture-job', OWNER, CHARACTER, LOOK, 'priority', 15)
        self.assertIsNone(result)
        self.assertIn(('ROLLBACK TO SAVEPOINT character_tracking',None),cur.execute_calls)
        self.assertIn(('RELEASE SAVEPOINT character_tracking',None),cur.execute_calls)

    async def test_cancelled_outcomes_include_actual_refund_result(self):
        for refund_success in (True, False):
            with self.subTest(refunded=refund_success):
                cur = _FakeCursor([('fixture-job', OWNER, 'priority', 15), (refund_success, 100, 15)])
                conn = _FakeConnection(cur)
                with patch.object(backend,'db_pool',_FakePool(conn)):
                    response = await backend.cancel_job('fixture-job')
                self.assertEqual(json.loads(response.body)['credits_refunded'],15 if refund_success else 0)
                outcome = next(params for sql,params in cur.execute_calls if 'UPDATE character_job_usage' in sql)
                self.assertEqual(outcome,(refund_success,'fixture-job'))
                self.assertEqual(conn.commit_calls,1)

    async def test_history_sync_stores_owned_ids_and_ignores_invalid_attribution(self):
        for valid in (True,False):
            with self.subTest(valid=valid):
                cur = _FakeCursor([(0,),None, (LOOK,) if valid else None])
                request = backend.SyncImageRequest(image_uuid='fixture-image',width=512,height=512,aspect_ratio='square',image_blob='aW1hZ2U=',character_id=CHARACTER,character_look_id=LOOK)
                with patch.object(backend,'db_pool',_FakePool(_FakeConnection(cur))):
                    result = await backend.sync_image(request,{'user_id':OWNER})
                self.assertTrue(result['success'])
                sql,params = next((sql,params) for sql,params in cur.execute_calls if 'INSERT INTO user_synced_images' in sql)
                self.assertEqual(sql.count('%s'),len(params))
                self.assertEqual(params[-3:-1],(UUID(CHARACTER),UUID(LOOK)) if valid else (None,None))
                self.assertIsNone(params[-1])
                self.assertIn('coalesce(EXCLUDED.character_id, user_synced_images.character_id)',sql)


if __name__ == '__main__': unittest.main()
