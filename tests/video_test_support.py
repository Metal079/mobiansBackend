"""Opt-in QA support: every SQL table and function is connection-local temporary."""
import io
import json
from pathlib import Path
from uuid import uuid4

import psycopg
import requests
from dotenv import dotenv_values
from fastapi import FastAPI, Header, HTTPException
from PIL import Image
import video_generation

USER = "11111111-1111-4111-8111-111111111111"
OTHER = "22222222-2222-4222-8222-222222222222"

class Cursor:
    def __init__(self, cursor): self.cursor = cursor
    async def __aenter__(self): return self
    async def __aexit__(self, *args): self.cursor.close()
    async def execute(self, sql, params=None): self.cursor.execute(sql.replace("FROM safe_refund_video_credits(", "FROM pg_temp.safe_refund_video_credits("), params)
    async def fetchone(self): return self.cursor.fetchone()
    async def fetchall(self): return self.cursor.fetchall()
    @property
    def rowcount(self): return self.cursor.rowcount

class TempPool:
    def __init__(self, connection): self.conn = connection
    def connection(self): return self
    def cursor(self, **kwargs): return Cursor(self.conn.cursor(**kwargs))
    async def execute(self, sql, params=None): self.conn.execute(sql, params)
    async def commit(self): self.conn.commit()
    async def __aenter__(self): return self
    async def __aexit__(self, exc_type, *args):
        if exc_type: self.conn.rollback()
        else: self.conn.commit()


def connect_temp():
    settings = dotenv_values(Path(__file__).resolve().parents[1] / ".env")
    conn = psycopg.connect(host=settings.get("DBHOST"), dbname=settings.get("DBNAME"),
                           user=settings.get("DBUSER"), password=settings.get("DBPASS"), connect_timeout=10,
                           application_name="video_temporary_qa", options="-c statement_timeout=15000 -c lock_timeout=2000")
    try:
        conn.execute("SET search_path TO pg_temp")
        conn.execute("CREATE TEMP TABLE users (id uuid PRIMARY KEY, credits integer NOT NULL)")
        conn.execute("CREATE TEMP TABLE credit_transactions (user_id uuid, amount integer, balance_after integer, transaction_type text, job_id uuid, description text)")
        folder = Path(__file__).resolve().parents[1] / "migrations"
        for name in ["033_create_video_generation.sql", "035_add_video_output_options.sql", "036_expand_video_duration_to_15_seconds.sql", "042_video_reference_inputs.sql", "043_video_extensions.sql", "044_video_extension_references.sql", "045_video_extension_output_options.sql", "046_expand_video_duration_to_20_seconds.sql", "047_video_original_audio.sql", "048_video_audio_guidance.sql", "049_ref2v_three_second_minimum.sql"]:
            sql = (folder / name).read_text(encoding="utf-8")
            sql = sql.replace("CREATE TABLE IF NOT EXISTS", "CREATE TEMP TABLE IF NOT EXISTS")
            sql = sql.replace("CREATE OR REPLACE FUNCTION safe_refund_video_credits", "CREATE OR REPLACE FUNCTION pg_temp.safe_refund_video_credits")
            conn.execute(sql)
        for table in ["users", "credit_transactions", "video_generation_queue", "video_generation_references", "video_generation_extensions", "video_service_state"]:
            assert conn.execute("SELECT relpersistence FROM pg_class WHERE oid=to_regclass(%s)", (table,)).fetchone()[0] == "t"
        conn.execute("INSERT INTO users VALUES (%s,10000),(%s,10000)", (USER, OTHER))
        conn.execute("UPDATE video_service_state SET desired_state='available', worker_status='idle', worker_heartbeat_at=NOW(), extension_heartbeat_at=NOW(),extension_v2_heartbeat_at=NOW(),extension_output_heartbeat_at=NOW(),original_audio_heartbeat_at=NOW(),original_audio_guidance_heartbeat_at=NOW(),original_audio_guidance_version=1,ref2v_short_heartbeat_at=NOW() WHERE id=1")
        conn.commit()
        return conn
    except BaseException:
        conn.close()
        raise


def test_app(conn):
    app = FastAPI()
    pool = TempPool(conn)
    async def owner(authorization: str = Header(default="")):
        if authorization == "Bearer video-qa": return {"user_id": USER}
        if authorization == "Bearer video-qa-other": return {"user_id": OTHER}
        raise HTTPException(401, "Temporary video QA identity required")
    async def optional_owner(authorization: str = Header(default="")):
        return await owner(authorization) if authorization else None
    video_generation.VIDEO_FEATURE_ENABLED = True
    video_generation.register_video_routes(app, pool_getter=lambda: pool, session_getter=lambda: app.state.http,
        require_auth_dep=owner, get_current_user_dep=optional_owner, require_admin_dep=owner, media_token_secret="local-video-qa-only-secret")
    app.state.pool = pool
    return app


def png(color="blue"):
    buffer = io.BytesIO()
    Image.new("RGB", (256, 256), color).save(buffer, format="PNG")
    return buffer.getvalue()


async def request(app, method, path, data=None, files=None, token="video-qa"):
    prepared = requests.Request(method, "http://test" + path, data=data, files=files,
                                headers={"Authorization": "Bearer " + token}).prepare()
    body = prepared.body or b""
    if isinstance(body, str): body = body.encode()
    scope = {"type":"http", "asgi":{"version":"3.0"}, "http_version":"1.1", "method":method,
             "scheme":"http", "path":path.split("?")[0], "raw_path":path.split("?")[0].encode(),
             "query_string":path.partition("?")[2].encode(), "headers":[(k.lower().encode(), v.encode()) for k,v in prepared.headers.items()],
             "client":("127.0.0.1", 12345), "server":("test",80)}
    messages=[]
    consumed=False
    async def receive():
        nonlocal consumed
        if consumed: return {"type":"http.disconnect"}
        consumed=True
        return {"type":"http.request", "body":body, "more_body":False}
    async def send(message): messages.append(message)
    await app(scope, receive, send)
    status=next(item["status"] for item in messages if item["type"]=="http.response.start")
    content=b"".join(item.get("body",b"") for item in messages if item["type"]=="http.response.body")
    return status, content
