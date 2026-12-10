"""Bounded image preparation shared by polling, downloads and hash persistence."""
from __future__ import annotations

import asyncio
import base64
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
import io
import json
import logging
import os
import time

import imagehash
from PIL import Image
from helper_functions import prepare_image_metadata


@dataclass(frozen=True, slots=True)
class PreparedImage:
    data: bytes
    media_type: str
    image_hash: int | None = None


def _encoded_image_hash(data):
    with Image.open(io.BytesIO(data)) as final:
        value = int(str(imagehash.phash(final)), 16)
    return value - (1 << 64) if value >= 1 << 63 else value


def prepare_generation_image(encoded, metadata, *, include_hash=True):
    """All decode/convert/watermark/encode/hash CPU work runs in the executor."""
    with Image.open(io.BytesIO(base64.b64decode(encoded))) as source:
        with source.convert('RGB') as rgb:
            data = prepare_image_metadata(rgb, metadata, metadata.get('lossy_images', False))
    value = _encoded_image_hash(data) if include_hash else None
    return PreparedImage(data, 'image/webp' if metadata.get('lossy_images') else 'image/png', value)


def _prepare_delivery_image(encoded, metadata):
    # Hash these exact immutable bytes after delivery futures are available.
    return prepare_generation_image(encoded, metadata, include_hash=False)


def _future():
    future = asyncio.get_running_loop().create_future()
    # A client can request only image zero; consume unobserved later failures
    # without changing what another client receives when it awaits that image.
    future.add_done_callback(lambda f: None if f.cancelled() else f.exception())
    return future


@dataclass(eq=False)
class PreparedJob:
    job_id: str
    revision: str
    loaded: asyncio.Future = field(default_factory=_future)
    details: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)
    images: list[asyncio.Future] = field(default_factory=list)
    ready: bool = False
    hash_success: bool = False
    hash_task: asyncio.Task | None = None
    size: int = 0
    expires: float = 0

    async def image(self, index):
        return await asyncio.shield(self.images[index])

    async def all_images(self):
        return await asyncio.gather(*(asyncio.shield(image) for image in self.images))


class GenerationDelivery:
    def __init__(self, load_job, make_metadata, persist_hashes, *,
                 current_revision=None,
                 prepare=_prepare_delivery_image, max_bytes=128*1024**2,
                 max_jobs=64, ttl=300, threads=2, admitted_jobs=4, clock=time.monotonic):
        self.load_job, self.make_metadata, self.persist_hashes = load_job, make_metadata, persist_hashes
        self.current_revision = current_revision
        self.prepare = prepare
        self.max_bytes, self.max_jobs, self.ttl, self.clock = max_bytes, max_jobs, ttl, clock
        self.executor = ThreadPoolExecutor(max_workers=threads, thread_name_prefix='generation-image')
        self.admission = asyncio.Semaphore(admitted_jobs)
        self.hash_admission = asyncio.Semaphore(admitted_jobs)
        self.cache = OrderedDict()
        self.aliases = OrderedDict()
        self.flights = {}
        self.tasks = set()
        self.bytes = 0
        self.closed = False
        self.stats = dict(payload_loads=0, prepared_images=0, hits=0, misses=0,
                          hash_failures=0, preparation_failures=0, stale_refreshes=0)

    def _track(self, task):
        self.tasks.add(task)
        def finished(value):
            self.tasks.discard(value)
            if not value.cancelled():
                value.exception()
        task.add_done_callback(finished)
        return task

    def _remove(self, key):
        old = self.cache.pop(key, None)
        if old is not None:
            self.bytes -= old.size

    def _lookup(self, key):
        record = self.cache.get(key)
        if record is not None:
            if record.expires <= self.clock():
                self._remove(key)
                return None
            self.cache.move_to_end(key)
        return record

    def _retain(self, record):
        if record.size > self.max_bytes or self.max_jobs <= 0 or self.max_bytes <= 0:
            return
        for key, cached in list(self.cache.items()):
            if cached.expires <= self.clock() or key[0] == record.job_id:
                self._remove(key)
        while self.cache and (len(self.cache) >= self.max_jobs or self.bytes+record.size > self.max_bytes):
            self._remove(next(iter(self.cache)))
        record.expires = self.clock()+self.ttl
        self.cache[(record.job_id,record.revision)] = record
        self.bytes += record.size

    async def get(self, job_id, revision):
        if self.closed:
            raise RuntimeError('Generation delivery is shutting down')
        return await self._get(job_id, revision)

    async def _get(self, job_id, revision):
        key=(str(job_id),str(revision))
        redirected=self.aliases.get(key)
        if redirected is not None:
            if self._lookup(redirected) is not None or redirected in self.flights:
                self.aliases.move_to_end(key)
                key=redirected
            else:
                self.aliases.pop(key,None)
        record=self._lookup(key)
        if record is not None:
            self.stats['hits'] += 1
        else:
            record=self.flights.get(key)
            if record is None:
                record=PreparedJob(*key)
                self.flights[key]=record
                self.stats['misses'] += 1
                self._track(asyncio.create_task(self._prepare_job(record,key)))
        while True:
            canonical=await asyncio.shield(record.loaded)
            if canonical is record:
                break
            record=canonical
        self._ensure_hash_task(record)
        return record

    def _ensure_hash_task(self, record):
        if record.ready and record.images and not record.hash_success and record.hash_task is None:
            record.hash_task=self._track(asyncio.create_task(self._persist(record)))
        return record.hash_task

    async def _persist(self, record):
        try:
            async with self.hash_admission:
                images=await record.all_images()
                loop=asyncio.get_running_loop()
                async def hashed(image):
                    if image.image_hash is not None:
                        return image
                    value=await loop.run_in_executor(self.executor,_encoded_image_hash,image.data)
                    return replace(image,image_hash=value)
                images=await asyncio.gather(*(hashed(image) for image in images))
                record.hash_success=bool(await self.persist_hashes(record,images))
                if not record.hash_success:
                    self.stats['hash_failures'] += 1
                    if self.current_revision is not None:
                        # Release both admission slots before another payload
                        # is prepared. The tracked refresh also drains at shutdown.
                        self._track(asyncio.create_task(self._refresh_stale(record)))
        except Exception:
            self.stats['hash_failures'] += 1
            logging.exception('Generation hash persistence failed job=%s',record.job_id)
        finally:
            record.hash_task=None

    async def _refresh_stale(self, record):
        try:
            revision = await self.current_revision(record.job_id)
            if revision is not None and str(revision) != record.revision:
                self.stats['stale_refreshes'] += 1
                await self._get(record.job_id, revision)
        except Exception:
            logging.exception('Generation hash revision refresh failed job=%s', record.job_id)

    async def _prepare_job(self, record, original_key):
        started=self.clock()
        try:
            async with self.admission:
                admitted=self.clock()
                payload=await self.load_job(record.job_id)
                self.stats['payload_loads'] += 1
                record.revision=str(payload.get('last_updated_date'))
                key=(record.job_id,record.revision)
                if key!=original_key:
                    self.aliases[original_key]=key
                    self.aliases.move_to_end(original_key)
                    while len(self.aliases)>64:self.aliases.popitem(last=False)
                canonical=self._lookup(key) or self.flights.get(key)
                if canonical is not None and canonical is not record:
                    record.loaded.set_result(canonical)
                    return
                self.flights[key]=record
                record.metadata=self.make_metadata(payload)
                record.details={k:v for k,v in payload.items()
                                if k not in {'finished_images','control_image','edit_input'}}
                encoded=[x for x in str(payload.get('finished_images') or '').strip('{}').split(',') if x]
                del payload
                record.images=[_future() for _ in encoded]
                record.loaded.set_result(record)
                loop=asyncio.get_running_loop()
                failures=[]
                first_at=None

                async def prepare_one(index):
                    nonlocal first_at
                    try:
                        image=await loop.run_in_executor(self.executor,self.prepare,encoded[index],record.metadata)
                        encoded[index]=None
                        record.size += len(image.data)
                        self.stats['prepared_images'] += 1
                        record.images[index].set_result(image)
                        if first_at is None:
                            first_at=self.clock()
                    except Exception as exc:
                        encoded[index]=None
                        failures.append(exc)
                        record.images[index].set_exception(exc)
                        logging.error('DELIVERY_IMAGE_PREPARATION_FAILED job=%s revision=%s index=%s type=%s',
                                      record.job_id,record.revision,index,type(exc).__name__)

                # The first result is never held behind the rest of the batch.
                if encoded:
                    await prepare_one(0)
                    await asyncio.gather(*(prepare_one(i) for i in range(1,len(encoded))))
                encoded.clear()
                if failures:
                    self.stats['preparation_failures'] += len(failures)
                    return
                record.ready=True
                self._retain(record)
                prepared_at=self.clock()
                task=self._ensure_hash_task(record)
                if task is not None:
                    await asyncio.shield(task)
                logging.info('DELIVERY_PREPARATION_METRICS %s',json.dumps(dict(
                    timestamp=datetime.now(timezone.utc).isoformat(),job_id=record.job_id,
                    process_id=os.getpid(),revision=record.revision,delivery_policy='shared-preparation-v2',
                    images=len(record.images),encoded_bytes=record.size,
                    admission_wait_seconds=admitted-started,
                    first_image_seconds=first_at-started if first_at is not None else None,
                    preparation_seconds=prepared_at-started,hash_success=record.hash_success,
                    cache_bytes=self.bytes,**self.stats)))
        except (Exception, asyncio.CancelledError) as exc:
            if not record.loaded.done():
                record.loaded.set_exception(exc)
            for future in record.images:
                if not future.done():
                    future.set_exception(exc)
        finally:
            for key,current in list(self.flights.items()):
                if current is record:
                    del self.flights[key]

    async def close(self):
        self.closed=True
        while self.tasks:
            pending=tuple(self.tasks)
            await asyncio.gather(*pending,return_exceptions=True)
            # gather() may complete synchronously for already finished tasks.
            # Their queued done callbacks must not be required to make this
            # loop progress, particularly during a single-image shutdown.
            self.tasks.difference_update(task for task in pending if task.done())
        await asyncio.to_thread(self.executor.shutdown,wait=True)
        self.cache.clear()
        self.aliases.clear()
        self.bytes=0
