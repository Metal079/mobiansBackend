"""Opt-in PostgreSQL integration test; all writes use connection-local TEMP tables.

Set MOBIANS_CHARACTER_TEST_DB=1 to use the backend .env connection settings.
No persistent schema, users, images, credits, or jobs are changed.
"""
import json
import os
import unittest
from pathlib import Path
from uuid import uuid4

import psycopg
from dotenv import dotenv_values
from fastapi import FastAPI

from characters import register_character_routes
from test_characters import USER, RECIPE, image_base64, request


class TempCursor:
    def __init__(self, cursor): self.cursor = cursor
    async def __aenter__(self): return self
    async def __aexit__(self, *args): self.cursor.close()
    async def execute(self, sql, params=None): self.cursor.execute(sql, params)
    async def fetchone(self): return self.cursor.fetchone()
    async def fetchall(self): return self.cursor.fetchall()


class TempPool:
    """Synchronous connection wrapped for the route protocol in isolated tests only."""
    def __init__(self, connection): self.conn = connection
    def connection(self): return self
    def cursor(self, **kwargs): return TempCursor(self.conn.cursor(**kwargs))
    async def __aenter__(self): return self
    async def __aexit__(self, exc_type, *args):
        if exc_type: self.conn.rollback()
        else: self.conn.commit()


@unittest.skipUnless(os.environ.get("MOBIANS_CHARACTER_TEST_DB") == "1", "Opt-in temporary PostgreSQL test")
class CharacterPostgresTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        settings = dotenv_values(Path(__file__).resolve().parents[1] / ".env")
        try:
            cls.conn = psycopg.connect(host=settings.get("DBHOST"), dbname=settings.get("DBNAME"),
                                       user=settings.get("DBUSER"), password=settings.get("DBPASS"),
                                       connect_timeout=10, application_name="characters_temp_test",
                                       options="-c statement_timeout=10000 -c lock_timeout=2000")
        except Exception:
            raise RuntimeError("Could not open temporary PostgreSQL test session.") from None
        cls.addClassCleanup(cls.conn.close)
        # Never include public in the search path. Every application table is temporary.
        cls.conn.execute("SET search_path TO pg_temp")
        cls.conn.execute("CREATE TEMP TABLE users (id uuid PRIMARY KEY)")
        cls.conn.execute("CREATE TEMP TABLE generation_models (model_id text PRIMARY KEY, base_model text, is_active boolean)")
        cls.conn.execute("CREATE TEMP TABLE lora_metadata (id int PRIMARY KEY, version_id int, name text, version text, base_model text, file_path text, is_active boolean)")
        migration = (Path(__file__).resolve().parents[1] / "migrations/037_create_user_characters.sql").read_text()
        cls.conn.execute(migration.replace("CREATE TABLE IF NOT EXISTS", "CREATE TEMP TABLE IF NOT EXISTS"))
        default_migration = (Path(__file__).resolve().parents[1] / "migrations/038_add_character_default_look.sql").read_text()
        cls.conn.execute(default_migration)
        cls.conn.execute(default_migration)  # Safe to repeat during deployment.
        readiness = (Path(__file__).resolve().parents[1] / "migrations/039_character_production_readiness.sql").read_text()
        cls.conn.execute(readiness.replace('CREATE TABLE IF NOT EXISTS', 'CREATE TEMP TABLE IF NOT EXISTS'))
        cls.conn.execute("CREATE TEMP TABLE generation_queue (id uuid PRIMARY KEY, user_id uuid, status text, refunded boolean default false)")
        outcomes = (Path(__file__).resolve().parents[1] / "migrations/040_character_job_outcomes.sql").read_text()
        cls.conn.execute(outcomes.replace('FUNCTION capture_character_job_outcome', 'FUNCTION pg_temp.capture_character_job_outcome'))
        cls.conn.execute('CREATE TEMP TABLE user_synced_images (id uuid PRIMARY KEY)')
        cls.conn.execute('CREATE TEMP TABLE credit_transactions (id uuid PRIMARY KEY,user_id uuid,job_id uuid,amount integer,transaction_type text,created_at timestamptz default now())')
        cls.conn.execute((Path(__file__).resolve().parents[1] / 'migrations/041_character_history_attribution.sql').read_text())
        sources = (Path(__file__).resolve().parents[1] / 'migrations/073_character_usage_sources.sql').read_text()
        cls.conn.execute(sources)
        cls.conn.execute(sources)  # Safe to repeat during deployment.
        for table in ("credit_transactions", "user_synced_images", "character_save_requests", "character_usage_events", "character_job_usage", "generation_queue", "users", "generation_models", "lora_metadata", "user_characters", "user_character_images"):
            persistence = cls.conn.execute("SELECT relpersistence FROM pg_class WHERE oid=to_regclass(%s)", (table,)).fetchone()[0]
            if persistence != "t": raise RuntimeError("Test isolation failed: expected only temporary tables")
        cls.conn.execute("INSERT INTO users VALUES (%s)", (USER,))
        cls.conn.execute("INSERT INTO generation_models VALUES ('illustrious','Illustrious',true),('anima','Anima',true)")
        cls.conn.execute("INSERT INTO lora_metadata VALUES (7,19,'Fox','v1','Illustrious','test-fox.safetensors',true),(8,20,'Fox Anima','v1','Anima','test-anima.safetensors',true)")
        cls.conn.commit()

    async def test_default_look_cover_order_ownership_and_deletion_fallback(self):
        pool = TempPool(self.conn)
        app, other_app = FastAPI(), FastAPI()
        async def owner(): return {"user_id": USER}
        async def other(): return {"user_id": str(uuid4())}
        register_character_routes(app, pool_getter=lambda: pool, require_auth_dep=owner)
        register_character_routes(other_app, pool_getter=lambda: pool, require_auth_dep=other)
        recipe = {**RECIPE, "model": "", "loras": []}
        status, _, body = await request(app, "POST", "/characters", {"name": "Default look test", "recipe": recipe, "image_base64": image_base64()})
        self.assertEqual(status, 201)
        first = json.loads(body); root = f"/characters/{first['id']}"
        status, _, body = await request(app, "GET", root)
        self.assertEqual(json.loads(body)["default_image_id"], first["image_id"])

        status, _, body = await request(app, "POST", f"{root}/images", {"recipe": {**recipe, "label": "Second look"}, "image_base64": image_base64("red")})
        self.assertEqual(status, 201); second = json.loads(body)["image_id"]
        status, _, body = await request(app, "POST", f"{root}/images", {"recipe": {**recipe, "label": "Third look"}, "image_base64": image_base64("green")})
        self.assertEqual(status, 201); third = json.loads(body)["image_id"]
        status, _, body = await request(app, "POST", "/characters", {"name": "Another character", "recipe": recipe, "image_base64": image_base64()})
        self.assertEqual(status, 201); foreign = json.loads(body)

        for invalid_image in (foreign["image_id"], str(uuid4())):
            self.assertEqual((await request(app, "PATCH", f"{root}/default-look", {"image_id": invalid_image}))[0], 404)
        self.assertEqual((await request(other_app, "PATCH", f"{root}/default-look", {"image_id": second}))[0], 404)
        status, _, body = await request(app, "GET", root)
        self.assertEqual(json.loads(body)["default_image_id"], first["image_id"])

        status, _, body = await request(app, "PATCH", f"{root}/default-look", {"image_id": second})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), {"id": first["id"], "default_image_id": second})
        status, _, body = await request(app, "GET", root)
        detail = json.loads(body)
        self.assertEqual(detail["default_image_id"], second)
        self.assertEqual([image["id"] for image in detail["images"]], [second, first["image_id"], third])
        status, _, body = await request(app, "GET", "/characters")
        summary = next(c for c in json.loads(body)["characters"] if c["id"] == first["id"])
        self.assertEqual(summary["default_image_id"], second)
        self.assertEqual(summary["thumbnail"], detail["images"][0]["thumbnail"])

        # Removing an ordinary look preserves the chosen default.
        self.assertEqual((await request(app, "DELETE", f"{root}/images/{third}"))[0], 204)
        status, _, body = await request(app, "GET", root)
        self.assertEqual(json.loads(body)["default_image_id"], second)
        # A pre-migration character with NULL selection still has a usable cover/default.
        self.conn.execute("UPDATE user_characters SET default_image_id=NULL WHERE id=%s", (first["id"],)); self.conn.commit()
        status, _, body = await request(app, "GET", root)
        self.assertEqual(json.loads(body)["default_image_id"], first["image_id"])
        status, _, body = await request(app, "GET", "/characters")
        summary = next(c for c in json.loads(body)["characters"] if c["id"] == first["id"])
        self.assertEqual(summary["default_image_id"], first["image_id"])

        self.assertEqual((await request(app, "PATCH", f"{root}/default-look", {"image_id": second}))[0], 200)
        self.assertEqual((await request(app, "DELETE", f"{root}/images/{second}"))[0], 204)
        status, _, body = await request(app, "GET", root)
        self.assertEqual(json.loads(body)["default_image_id"], first["image_id"])
        persisted = self.conn.execute("SELECT default_image_id FROM user_characters WHERE id=%s", (first["id"],)).fetchone()[0]
        self.assertEqual(str(persisted), first["image_id"]); self.conn.commit()
        self.assertEqual((await request(app, "DELETE", f"{root}/images/{first['image_id']}"))[0], 409)
        self.assertEqual((await request(app, "DELETE", root))[0], 204)
        self.assertEqual((await request(app, "DELETE", f"/characters/{foreign['id']}"))[0], 204)

    async def test_real_sql_crud_ownership_media_and_model_compatibility(self):
        pool = TempPool(self.conn)
        app, other_app = FastAPI(), FastAPI()
        async def owner(): return {"user_id": USER}
        async def other(): return {"user_id": str(uuid4())}
        register_character_routes(app, pool_getter=lambda: pool, require_auth_dep=owner)
        register_character_routes(other_app, pool_getter=lambda: pool, require_auth_dep=other)
        payload = {"name": "Ash", "recipe": {**RECIPE, "loras": [{"id": 7, "strength": .7}]}, "image_base64": image_base64()}

        # Reproduce an old history checkpoint, then explicitly choose a current model.
        obsolete = {**payload, "recipe": {**payload["recipe"], "model": "novaMobianXL_v10"}}
        self.assertEqual((await request(app, "POST", "/characters", obsolete))[0], 409)
        self.assertEqual(self.conn.execute("SELECT count(*) FROM user_characters").fetchone()[0], 0)
        self.conn.commit()

        status, _, body = await request(app, "POST", "/characters", payload)
        self.assertEqual(status, 201)
        ids = json.loads(body); character_id, image_id = ids["id"], ids["image_id"]
        root = f"/characters/{character_id}"
        status, headers, body = await request(app, "GET", "/characters")
        self.assertEqual(status, 200); self.assertEqual(len(json.loads(body)["characters"]), 1)
        self.assertEqual(headers[b"cache-control"], b"private, no-store")
        status, _, body = await request(app, "GET", root)
        self.assertEqual(json.loads(body)["images"][0]["recipe"]["loras"][0]["strength"], .7)
        self.assertEqual((await request(other_app, "GET", root))[0], 404)
        self.assertEqual((await request(other_app, "GET", f"{root}/images/{image_id}/media"))[0], 404)
        self.assertEqual((await request(other_app, "DELETE", root))[0], 404)

        self.assertEqual((await request(app, "PATCH", root, {"name": "Ash the Fox"}))[0], 200)
        status, _, body = await request(app, "GET", f"{root}/images/{image_id}/prepare")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["recipe"]["loras"][0]["file_path"], "test-fox.safetensors")
        changed = {**payload["recipe"], "scene": "wearing a raincoat", "loras": [{"id": 7, "strength": .45}]}
        self.assertEqual((await request(app, "PATCH", f"{root}/images/{image_id}", changed))[0], 200)
        status, _, body = await request(app, "GET", root)
        self.assertEqual(json.loads(body)["images"][0]["recipe"]["scene"], "wearing a raincoat")
        self.assertEqual(json.loads(body)["images"][0]["recipe"]["loras"][0]["strength"], .45)
        status, _, body = await request(app, "GET", f"{root}/images/{image_id}/prepare")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["recipe"]["loras"][0]["strength"], .45)

        wrong = {**payload, "recipe": {**RECIPE, "model": "anima", "loras": [{"id": 7}]}}
        self.assertEqual((await request(app, "POST", f"{root}/images", wrong))[0], 409)
        self.assertEqual(self.conn.execute("SELECT count(*) FROM user_character_images").fetchone()[0], 1)
        self.conn.commit()
        correct = {**wrong, "recipe": {**wrong["recipe"], "loras": [{"id": 8}]}}
        status, _, body = await request(app, "POST", f"{root}/images", correct)
        self.assertEqual(status, 201)
        second_id = json.loads(body)["image_id"]

        self.conn.execute("UPDATE generation_models SET is_active=false WHERE model_id='illustrious'"); self.conn.commit()
        self.assertEqual((await request(app, "GET", f"{root}/images/{image_id}/prepare"))[0], 409)
        # Detaching a retired model makes the existing character reusable as prompts.
        plain = {**changed, "model": "", "loras": []}
        self.assertEqual((await request(app, "PATCH", f"{root}/images/{image_id}", plain))[0], 200)
        status, _, body = await request(app, "GET", f"{root}/images/{image_id}/prepare")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["recipe"]["model"], "")
        self.assertEqual(json.loads(body)["recipe"]["loras"], [])
        status, _, body = await request(app, "GET", root)
        self.assertEqual(json.loads(body)["images"][0]["recipe"]["model"], "")
        status, headers, body = await request(app, "GET", f"{root}/images/{image_id}/media")
        self.assertEqual(status, 200); self.assertEqual(headers[b"content-type"], b"image/webp"); self.assertGreater(len(body), 10)
        self.assertEqual((await request(app, "DELETE", f"{root}/images/{image_id}"))[0], 204)
        self.assertEqual((await request(app, "DELETE", f"{root}/images/{second_id}"))[0], 409)
        self.assertEqual((await request(app, "DELETE", root))[0], 204)
        self.assertEqual(self.conn.execute("SELECT count(*) FROM user_character_images").fetchone()[0], 0)
        self.assertEqual(self.conn.execute("SELECT count(*) FROM user_characters").fetchone()[0], 0)
        self.conn.commit()

    async def test_unlimited_search_pages_and_exact_look(self):
        from urllib.parse import urlencode
        pool = TempPool(self.conn)
        app = FastAPI()
        async def owner(): return {"user_id": USER}
        register_character_routes(app, pool_getter=lambda: pool, require_auth_dep=owner)
        plain = {**RECIPE, "model": "", "appearance": "green eyes", "scene": "", "negative_prompt": "bikini"}
        async def create(name):
            status, _, body = await request(app, 'POST', '/characters', {"name": name, "recipe": plain, "image_base64": image_base64()})
            self.assertEqual(status, 201)
            return json.loads(body)
        amy = await create('Amy Rose')
        for index in range(31): await create(f'Other character {index}')
        status, _, body = await request(app, 'GET', '/characters?page_size=20')
        first = json.loads(body)
        self.assertEqual(len(first['characters']), 20)
        self.assertIsNone(first['limits']['characters'])
        status, _, body = await request(app, 'GET', '/characters?' + urlencode({'page_size':20, 'cursor':first['next_cursor']}))
        second = json.loads(body)
        self.assertGreaterEqual(len(second['characters']), 12)
        self.assertFalse(set(c['id'] for c in first['characters']) & set(c['id'] for c in second['characters']))
        looks = {}
        for index, (label, prompt) in enumerate([('Beach day','bikini'), ('Mission','spy outfit'), ('New hair','bangs')] + [(f'Look {i}', 'green eyes') for i in range(42)]):
            status, _, body = await request(app, 'POST', f"/characters/{amy['id']}/images", {'recipe':{**plain, 'label':label, 'appearance':prompt}, 'image_base64':image_base64()})
            self.assertEqual(status, 201)
            looks[label] = json.loads(body)['image_id']
        for query, label in [('bikini amy rose','Beach day'), ('ROSE SPY AMY','Mission'), ('bang amy ros','New hair')]:
            status, headers, body = await request(app, 'GET', '/characters/search?' + urlencode({'q': query}))
            self.assertEqual(status, 200)
            self.assertEqual(headers[b'cache-control'], b'private, no-store')
            self.assertEqual([i['id'] for i in json.loads(body)['items']], [looks[label]])
        _, _, body = await request(app, 'GET', '/characters/search?' + urlencode({'q':'spy bikini amy'}))
        self.assertEqual(json.loads(body)['items'], [])
        _, _, body = await request(app, 'GET', f"/characters/{amy['id']}?page_size=40&image_id={looks['Beach day']}")
        detail = json.loads(body)
        self.assertEqual(detail['image_count'], 46)
        self.assertIn(looks['Beach day'], [i['id'] for i in detail['images']])
        self.assertIn(amy['image_id'], [i['id'] for i in detail['images']])
        self.assertEqual((await request(app, 'GET', f"/characters/{amy['id']}?page_size=40&image_id={uuid4()}"))[0],404)
        _, _, body = await request(app, 'GET', '/characters/search?' + urlencode({'character_id':amy['id'],'page_size':40}))
        page = json.loads(body)
        self.assertEqual(len(page['items']), 40)
        _, _, body = await request(app, 'GET', '/characters/search?' + urlencode({'character_id':amy['id'],'page_size':40,'cursor':page['next_cursor']}))
        self.assertEqual(len(json.loads(body)['items']), 6)
        await request(app, 'PATCH', f"/characters/{amy['id']}", {'name':'Rosie'})
        _, _, body = await request(app, 'GET', '/characters/search?' + urlencode({'q':'rosie bikini'}))
        self.assertEqual(json.loads(body)['items'][0]['id'], looks['Beach day'])
        other_app = FastAPI()
        async def other(): return {'user_id': str(uuid4())}
        register_character_routes(other_app, pool_getter=lambda: pool, require_auth_dep=other)
        _, _, body = await request(other_app, 'GET', '/characters/search?q=rosie')
        self.assertEqual(json.loads(body)['items'], [])
        self.assertEqual((await request(app, 'GET', '/characters/search?cursor=invalid'))[0],400)
        named = await create('Bikini Rosie')
        _, _, body = await request(app, 'GET', '/characters/search?' + urlencode({'q':'rosie bikini'}))
        self.assertEqual(json.loads(body)['items'][0]['character_id'], named['id'])
        _, _, body = await request(app, 'GET', '/characters?' + urlencode({'q':'rosie','page_size':40}))
        destinations = json.loads(body)['characters']
        self.assertEqual(len(destinations), 2)
        self.assertEqual(len({c['id'] for c in destinations}), 2)
        self.conn.execute('DELETE FROM user_characters'); self.conn.commit()

    async def test_recovery_legacy_loras_retry_expiry_and_private_errors(self):
        from psycopg.types.json import Jsonb
        pool = TempPool(self.conn); app = FastAPI()
        async def owner(): return {'user_id':USER}
        register_character_routes(app, pool_getter=lambda: pool, require_auth_dep=owner)
        payload = {'name':'Legacy Amy', 'recipe':{**RECIPE,'model':'anima','loras':[{'id':8}]}, 'image_base64':image_base64(), 'request_id':str(uuid4())}
        status, _, body = await request(app,'POST','/characters',payload)
        self.assertEqual(status,201); saved = json.loads(body)
        root = f"/characters/{saved['id']}/images/{saved['image_id']}"
        self.conn.execute("UPDATE generation_models SET is_active=false WHERE model_id='anima'"); self.conn.commit()
        status, headers, _ = await request(app,'GET',root+'/prepare')
        self.assertEqual(status,409); self.assertEqual(headers[b'cache-control'],b'private, no-store')
        status, headers, body = await request(app,'GET',root+'/prepare?prompts_only=true')
        self.assertEqual(status,200); self.assertEqual(headers[b'cache-control'],b'private, no-store')
        plain = json.loads(body)['recipe']; self.assertEqual(plain['model'],''); self.assertEqual(plain['loras'],[])
        self.assertEqual(plain['appearance'],payload['recipe']['appearance'])
        original = self.conn.execute('SELECT recipe FROM user_character_images WHERE id=%s',(saved['image_id'],)).fetchone()[0]
        self.assertEqual(original['model'],'anima'); self.assertEqual(len(original['loras']),1)
        self.conn.execute("UPDATE generation_models SET is_active=true WHERE model_id='anima'")
        for index in range(100,104):
            self.conn.execute("INSERT INTO lora_metadata VALUES (%s,%s,'Legacy','v1','Anima','legacy.safetensors',true)",(index,index))
        legacy = {**original,'loras':[{'id':i,'strength':0.7} for i in range(100,104)]}
        self.conn.execute('UPDATE user_character_images SET recipe=%s WHERE id=%s',(Jsonb(legacy),saved['image_id'])); self.conn.commit()
        status, _, body = await request(app,'GET',root+'/prepare')
        self.assertEqual(status,200); self.assertEqual(len(json.loads(body)['recipe']['loras']),4)
        self.assertEqual((await request(app,'PATCH',root,legacy))[0],400)
        self.assertEqual(len(self.conn.execute('SELECT recipe FROM user_character_images WHERE id=%s',(saved['image_id'],)).fetchone()[0]['loras']),4)
        # Same UUID after successful creation returns IDs even if the saved look was subsequently edited.
        self.assertEqual(json.loads((await request(app,'POST','/characters',payload))[2]),saved)
        look_payload = {'recipe':{**RECIPE,'model':''}, 'image_base64':image_base64(), 'request_id':str(uuid4())}
        look_path = f"/characters/{saved['id']}/images"
        one = await request(app,'POST',look_path,look_payload)
        two = await request(app,'POST',look_path,look_payload)
        self.assertEqual(one[0],201); self.assertEqual(one[2],two[2])
        self.assertEqual((await request(app,'POST',look_path,{**look_payload,'image_base64':image_base64('red')}))[0],409)
        self.conn.execute("UPDATE character_save_requests SET created_at=now()-interval '25 hours' WHERE request_id=%s",(payload['request_id'],)); self.conn.commit()
        status, _, body = await request(app,'POST','/characters',payload)
        self.assertEqual(status,201); self.assertNotEqual(json.loads(body)['id'],saved['id'])
        for char_id in (saved['id'],json.loads(body)['id']): await request(app,'DELETE',f'/characters/{char_id}')

    async def test_save_retries_events_and_durable_job_outcomes(self):
        import asyncio
        from character_support import validate_attribution, record_attributed_job, capture_character_outcomes
        pool = TempPool(self.conn); app = FastAPI()
        async def owner(): return {'user_id':USER}
        register_character_routes(app, pool_getter=lambda: pool, require_auth_dep=owner)
        payload = {'name':'Retry Amy', 'recipe':{**RECIPE,'model':'','loras':[]},'image_base64':image_base64(), 'request_id':str(uuid4())}
        responses = await asyncio.gather(request(app,'POST','/characters',payload), request(app,'POST','/characters',payload))
        self.assertEqual(responses[0][0], 201); self.assertEqual(responses[1][0],201)
        saved = json.loads(responses[0][2]); self.assertEqual(saved,json.loads(responses[1][2]))
        self.assertEqual((await request(app,'POST','/characters',{**payload,'name':'Different'}))[0],409)
        self.assertEqual(self.conn.execute('SELECT count(*) FROM user_characters WHERE id=%s',(saved['id'],)).fetchone()[0],1)
        event = {'event_id':str(uuid4())}
        used = f"/characters/{saved['id']}/images/{saved['image_id']}/used"
        self.assertEqual((await request(app,'POST',used,event))[0],204)
        self.assertEqual((await request(app,'POST',used,event))[0],204)
        self.assertEqual(self.conn.execute('SELECT count(*) FROM character_usage_events WHERE character_id=%s',(saved['id'],)).fetchone()[0],2)
        async with pool.cursor() as cur:
            self.assertIsNone(await validate_attribution(cur, USER, 'invalid', saved['image_id']))
            self.assertIsNone(await validate_attribution(cur, str(uuid4()), saved['id'], saved['image_id']))
            self.assertIsNotNone(await validate_attribution(cur, USER, saved['id'], saved['image_id']))
        job = uuid4()
        self.conn.execute("INSERT INTO generation_queue (id,user_id,status) VALUES (%s,%s,'pending')",(job,USER))
        async with pool.cursor() as cur:
            for _ in range(2):
                self.assertIsNotNone(await record_attributed_job(cur, job, USER, saved['id'], saved['image_id'], 'priority', 15))
        self.conn.execute("UPDATE generation_queue SET status='completed' WHERE id=%s",(job,))
        self.conn.execute("UPDATE generation_queue SET refunded=true WHERE id=%s",(job,))
        async with pool.cursor() as cur:
            await capture_character_outcomes(cur)
            await capture_character_outcomes(cur)
        self.conn.execute('DELETE FROM generation_queue WHERE id=%s',(job,))
        outcome = self.conn.execute('SELECT status,refunded,completed_at FROM character_job_usage WHERE job_id=%s',(job,)).fetchone()
        self.assertEqual(outcome[:2],('completed',True)); self.assertIsNotNone(outcome[2])
        self.conn.commit()
        self.assertEqual((await request(app,'DELETE',f"/characters/{saved['id']}"))[0],204)
        self.assertEqual((await request(app,'POST','/characters',payload))[0],410)
        self.assertEqual(self.conn.execute('SELECT count(*) FROM character_job_usage WHERE job_id=%s',(job,)).fetchone()[0],1)
        self.conn.commit()

    async def test_usage_queries_report_repeat_use_outcomes_refunds_and_purchases(self):
        self.conn.execute('DELETE FROM character_usage_events')
        self.conn.execute('DELETE FROM character_job_usage')
        character_id,image_id,job_id = uuid4(),uuid4(),uuid4()
        for days in (1,2):
            self.conn.execute("INSERT INTO character_usage_events (user_id,event_id,event_type,character_id,image_id,created_at) VALUES (%s,%s,'loaded',%s,%s,now()-%s*interval '1 day')",(USER,uuid4(),character_id,image_id,days))
        self.conn.execute("INSERT INTO character_job_usage (job_id,user_id,character_id,image_id,queue_type,credit_cost,status,refunded,created_at,completed_at) VALUES (%s,%s,%s,%s,'priority',15,'completed',true,now()-interval '1 day',now()-interval '1 day')",(job_id,USER,character_id,image_id))
        for amount,kind in ((-15,'generation_anima'),(15,'refund'),(100,'purchase')):
            self.conn.execute("INSERT INTO credit_transactions (id,user_id,job_id,amount,transaction_type,created_at) VALUES (%s,%s,%s,%s,%s,now()-interval '1 day')",(uuid4(),USER,job_id if kind!='purchase' else None,amount,kind))
        self.conn.commit()
        report = self.usage_report()
        self.assertEqual(len(report),6)
        results = [rows[0] for rows in report[:4]]  # The first four queries return a single row each.
        self.assertEqual(results[0]['accounts_loading_on_multiple_days'],1)
        self.assertEqual(results[1]['completed_jobs'],1)
        self.assertEqual(results[1]['net_job_credits'],0)
        self.assertEqual(results[2]['net_ledger_credits_spent'],0)
        self.assertEqual(results[2]['paid_jobs_missing_linked_debits'],0)
        self.assertEqual(results[3]['purchase_transactions'],1)

    def usage_report(self):
        """Run CHARACTER_USAGE.sql on the TEMP tables: one list of rows per query, in file order."""
        sql = (Path(__file__).resolve().parents[1] / 'CHARACTER_USAGE.sql').read_text().replace('public.','pg_temp.').replace('BEGIN READ ONLY;','SET TRANSACTION READ ONLY;')
        cur = self.conn.execute(sql)
        results = []
        while True:
            if cur.description:
                names = [c.name for c in cur.description]
                results.append([dict(zip(names,row)) for row in cur.fetchall()])
            if not cur.nextset(): break
        return results

    async def test_usage_queries_report_events_and_jobs_per_load_by_source(self):
        self.conn.execute('DELETE FROM character_usage_events')
        self.conn.execute('DELETE FROM character_job_usage')
        other = uuid4()
        self.conn.execute('INSERT INTO users VALUES (%s)',(other,))
        character_id,look_a,look_b = uuid4(),uuid4(),uuid4()
        # Times are hours before now, so the fixture does not depend on the time of day it runs.
        def event(user,event_type,source,hours,look=look_a):
            ids = (character_id,look) if event_type=='loaded' else (None,None)
            self.conn.execute("INSERT INTO character_usage_events (user_id,event_id,event_type,character_id,image_id,source,created_at) VALUES (%s,%s,%s,%s,%s,%s,now()-%s*interval '1 hour')",(user,uuid4(),event_type,*ids,source,float(hours)))
        def job(user,look,hours):
            self.conn.execute("INSERT INTO character_job_usage (job_id,user_id,character_id,image_id,queue_type,credit_cost,status,created_at) VALUES (%s,%s,%s,%s,'free',0,'completed',now()-%s*interval '1 hour')",(uuid4(),user,character_id,look,float(hours)))
        for user,source in ((USER,'generator'),(USER,'generator'),(other,'generator'),(USER,'region')):
            event(user,'picker_opened',source,120)
        event(USER,'loaded','generator_add',120)             # Two jobs before the next load.
        event(USER,'loaded','region',119.5,look_b)           # Not reported, and does not end the load above.
        event(USER,'loaded','generator_replace',118,look_b)  # One job within 24 hours, one after.
        event(USER,'loaded',None,72)                         # Older client: no jobs.
        event(other,'loaded',None,72)                        # Older client: one job.
        event(USER,'loaded','generator_add',25)              # One job, then a job after the next load.
        event(USER,'loaded','character_page',2)              # Last 24 hours: excluded, but ends the load above.
        for user,look,hours in ((USER,look_a,119.75),(USER,look_a,119),(USER,look_a,117),(USER,look_b,117.5),(USER,look_b,90),(other,look_a,71),(USER,look_a,24.5),(USER,look_a,1.5)):
            job(user,look,hours)
        self.conn.commit()
        report = self.usage_report()
        self.assertEqual(len(report),6)
        by_source = {(row['event_type'],row['source']):(row['events'],row['accounts']) for row in report[4]}
        self.assertEqual(by_source[('picker_opened','generator')],(3,2))
        self.assertEqual(by_source[('picker_opened','region')],(1,1))
        self.assertEqual(by_source[('loaded','generator_add')],(2,1))
        self.assertEqual(by_source[('loaded','generator_replace')],(1,1))
        self.assertEqual(by_source[('loaded','region')],(1,1))
        self.assertEqual(by_source[('loaded',None)],(2,2))
        jobs = [(row['source'],row['loads'],row['loads_without_jobs'],row['loads_with_one_job'],row['loads_with_two_or_more_jobs'],float(row['average_jobs_per_load'])) for row in report[5]]
        self.assertEqual(jobs,[('generator_add',2,0,1,1,1.5),('generator_replace',1,0,1,0,1.0),(None,2,1,1,0,0.5)])
        self.conn.execute('DELETE FROM character_usage_events')
        self.conn.execute('DELETE FROM character_job_usage')
        self.conn.execute('DELETE FROM users WHERE id=%s',(other,))
        self.conn.commit()

    async def test_usage_events_allow_missing_ids_only_for_browser_event_types(self):
        checks = dict(self.conn.execute("SELECT conname,convalidated FROM pg_constraint WHERE conrelid=to_regclass('character_usage_events') AND contype='c'").fetchall())
        self.assertEqual(checks,{'character_usage_events_event_type_check':True,'character_usage_events_ids_check':True})
        insert = 'INSERT INTO character_usage_events (user_id,event_id,event_type,character_id,image_id,source) VALUES (%s,%s,%s,%s,%s,%s)'
        added = []
        for event_type in ('picker_opened','save_opened','animate_handoff','unlinked'):
            for ids in ((None,None),(uuid4(),uuid4())):
                added.append(uuid4())
                self.conn.execute(insert,(USER,added[-1],event_type,*ids,None))
        # The statement used by backends from before this release still works, and stores no source.
        added.append(uuid4())
        self.conn.execute("INSERT INTO character_usage_events (user_id,event_id,event_type,character_id,image_id) VALUES (%s,%s,'loaded',%s,%s) ON CONFLICT DO NOTHING",(USER,added[-1],uuid4(),uuid4()))
        self.assertIsNone(self.conn.execute('SELECT source FROM character_usage_events WHERE event_id=%s',(added[-1],)).fetchone()[0])
        self.conn.commit()
        rejected = [(event_type,ids) for event_type in ('character_saved','look_saved','loaded') for ids in ((None,None),(uuid4(),None),(None,uuid4()))]
        for event_type,ids in rejected + [('made_up',(uuid4(),uuid4()))]:
            with self.subTest(event_type=event_type,ids=ids), self.assertRaises(psycopg.errors.CheckViolation):
                self.conn.execute(insert,(USER,uuid4(),event_type,*ids,'history'))
            self.conn.rollback()
        self.conn.execute('DELETE FROM character_usage_events WHERE event_id = ANY(%s::uuid[])',(added,))
        self.conn.commit()

    async def test_usage_sources_browser_events_and_retries_with_another_source(self):
        pool = TempPool(self.conn); app, other_app = FastAPI(), FastAPI()
        other_id = str(uuid4())
        self.conn.execute('DELETE FROM character_usage_events')
        self.conn.execute('INSERT INTO users VALUES (%s)',(other_id,)); self.conn.commit()
        async def owner(): return {'user_id':USER}
        async def other(): return {'user_id':other_id}
        register_character_routes(app, pool_getter=lambda: pool, require_auth_dep=owner)
        register_character_routes(other_app, pool_getter=lambda: pool, require_auth_dep=other)
        plain = {**RECIPE,'model':'','loras':[]}
        payload = {'name':'Source Amy','recipe':plain,'image_base64':image_base64(),'request_id':str(uuid4()),'source':'history'}
        status, _, body = await request(app,'POST','/characters',payload)
        self.assertEqual(status,201); saved = json.loads(body)
        # A retry that reports another source, none, or nonsense is the same save: same IDs, no 409.
        for retry in ({**payload,'source':'editor'}, {key:value for key,value in payload.items() if key!='source'}, {**payload,'source':['history']}):
            status, _, body = await request(app,'POST','/characters',retry)
            self.assertEqual(status,201); self.assertEqual(json.loads(body),saved)
        self.assertEqual((await request(app,'POST','/characters',{**payload,'name':'Different'}))[0],409)
        status, _, body = await request(app,'POST',f"/characters/{saved['id']}/images",{'recipe':plain,'image_base64':image_base64('red'),'source':'x'*500})
        self.assertEqual(status,201); second = json.loads(body)['image_id']
        used = f"/characters/{saved['id']}/images/{saved['image_id']}/used"
        for extra in ({'source':'generator_add'},{'source':7},{}):
            self.assertEqual((await request(app,'POST',used,{'event_id':str(uuid4()),**extra}))[0],204)
        self.assertEqual((await request(other_app,'POST',used,{'event_id':str(uuid4()),'source':'generator_add'}))[0],404)
        def stored(types):
            rows = self.conn.execute('SELECT user_id::text,event_type,source,character_id::text,image_id::text FROM character_usage_events WHERE event_type = ANY(%s::text[])',(list(types),)).fetchall()
            self.conn.commit()
            return sorted(rows,key=repr)
        look = (saved['id'],saved['image_id'])
        self.assertEqual(stored(('character_saved','look_saved','loaded')),sorted([
            (USER,'character_saved','history',*look), (USER,'look_saved',None,saved['id'],second),
            (USER,'loaded','generator_add',*look), (USER,'loaded',None,*look), (USER,'loaded',None,*look)],key=repr))

        events = '/characters/events'; browser_types = ('picker_opened','save_opened','animate_handoff','unlinked')
        picker = {'event_id':str(uuid4()),'event_type':'picker_opened','source':'generator'}
        for _ in range(2):  # A repeated event ID is stored once.
            self.assertEqual((await request(app,'POST',events,picker))[0],204)
        ids = {'character_id':saved['id'],'image_id':saved['image_id']}
        self.assertEqual((await request(app,'POST',events,{'event_id':str(uuid4()),'event_type':'animate_handoff','source':'character_page',**ids}))[0],204)
        # Someone else's look, and a look that is not part of the character: stored without IDs.
        self.assertEqual((await request(other_app,'POST',events,{'event_id':str(uuid4()),'event_type':'unlinked','source':'undo',**ids}))[0],204)
        self.assertEqual((await request(app,'POST',events,{'event_id':str(uuid4()),'event_type':'save_opened','source':'not_a_source','character_id':saved['id'],'image_id':str(uuid4())}))[0],204)
        # Saves and loads cannot be claimed through this route; unknown types are ignored.
        for event_type in ('loaded','character_saved','look_saved','made_up'):
            self.assertEqual((await request(app,'POST',events,{'event_id':str(uuid4()),'event_type':event_type,'source':'history',**ids}))[0],204)
        self.assertEqual(stored(browser_types),sorted([
            (USER,'picker_opened','generator',None,None), (USER,'animate_handoff','character_page',*look),
            (other_id,'unlinked','undo',None,None), (USER,'save_opened',None,None,None)],key=repr))
        self.assertEqual(len(stored(('character_saved','look_saved','loaded'))),5)

        # Per-account cap: 120 browser events an hour, 1,000 a day. Saves and loads are never capped.
        def browser_events():
            total = self.conn.execute('SELECT count(*) FROM character_usage_events WHERE user_id=%s AND event_type = ANY(%s::text[])',(USER,list(browser_types))).fetchone()[0]
            self.conn.commit()
            return total
        async def unlink():
            self.assertEqual((await request(app,'POST',events,{'event_id':str(uuid4()),'event_type':'unlinked','source':'manual'}))[0],204)
            return browser_events()
        self.conn.execute("INSERT INTO character_usage_events (user_id,event_id,event_type) SELECT %s::uuid,gen_random_uuid(),'picker_opened' FROM generate_series(1,116)",(USER,)); self.conn.commit()
        self.assertEqual(browser_events(),119)
        self.assertEqual(await unlink(),120)
        self.assertEqual(await unlink(),120)  # Dropped, still 204.
        self.assertEqual((await request(app,'POST',used,{'event_id':str(uuid4()),'source':'reference'}))[0],204)
        self.assertEqual(len(stored(('loaded',))),4)
        self.conn.execute("UPDATE character_usage_events SET created_at=now()-interval '2 hours' WHERE user_id=%s AND event_type = ANY(%s::text[])",(USER,list(browser_types))); self.conn.commit()
        self.assertEqual(await unlink(),121)  # The hourly allowance is free again.
        self.conn.execute("INSERT INTO character_usage_events (user_id,event_id,event_type,created_at) SELECT %s::uuid,gen_random_uuid(),'save_opened',now()-interval '2 hours' FROM generate_series(1,879)",(USER,)); self.conn.commit()
        self.assertEqual(await unlink(),1000)  # 1,000 in the last day: dropped, still 204.

        self.assertEqual((await request(app,'DELETE',f"/characters/{saved['id']}"))[0],204)
        self.conn.execute('DELETE FROM character_usage_events')
        self.conn.execute('DELETE FROM users WHERE id=%s',(other_id,))
        self.conn.commit()

    async def test_without_the_source_column_saves_and_loads_are_still_recorded(self):
        # A new backend running before migration 073: the statement that names the source column is
        # refused, the savepoint is restored and the original statement records the event.
        pool = TempPool(self.conn); app = FastAPI()
        async def owner(): return {'user_id':USER}
        register_character_routes(app, pool_getter=lambda: pool, require_auth_dep=owner)
        self.conn.execute('DELETE FROM character_usage_events')
        self.conn.execute('ALTER TABLE character_usage_events RENAME COLUMN source TO source_not_added_yet'); self.conn.commit()
        try:
            payload = {'name':'Early Amy','recipe':{**RECIPE,'model':'','loras':[]},'image_base64':image_base64(),'request_id':str(uuid4()),'source':'history'}
            with self.assertLogs(level='ERROR'):
                status, _, body = await request(app,'POST','/characters',payload)
                self.assertEqual(status,201); saved = json.loads(body)
                self.assertEqual(json.loads((await request(app,'POST','/characters',{**payload,'source':'editor'}))[2]),saved)
                status, _, body = await request(app,'POST',f"/characters/{saved['id']}/images",{'recipe':payload['recipe'],'image_base64':image_base64('red'),'source':'editor'})
                self.assertEqual(status,201); second = json.loads(body)['image_id']
                used = f"/characters/{saved['id']}/images/{saved['image_id']}/used"
                self.assertEqual((await request(app,'POST',used,{'event_id':str(uuid4()),'source':'generator_add'}))[0],204)
                self.assertEqual((await request(app,'POST','/characters/events',{'event_id':str(uuid4()),'event_type':'picker_opened','source':'generator'}))[0],204)
            rows = self.conn.execute('SELECT event_type,image_id::text FROM character_usage_events').fetchall()
            self.assertEqual(sorted(rows),sorted([('character_saved',saved['image_id']),('look_saved',second),('loaded',saved['image_id'])]))
            self.assertEqual(self.conn.execute('SELECT count(*) FROM user_character_images WHERE character_id=%s',(saved['id'],)).fetchone()[0],2)
            self.conn.commit()
            self.assertEqual((await request(app,'DELETE',f"/characters/{saved['id']}"))[0],204)
        finally:
            self.conn.rollback()
            self.conn.execute('ALTER TABLE character_usage_events RENAME COLUMN source_not_added_yet TO source')
            self.conn.execute('DELETE FROM character_usage_events'); self.conn.commit()


if __name__ == "__main__": unittest.main()
