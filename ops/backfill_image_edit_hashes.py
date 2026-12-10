"""Index retained edited images for Discord prompt lookup, without regenerating them.

Run from mobiansBackend: python ops/backfill_image_edit_hashes.py --limit 100 --apply
Omit --apply to only count candidates. Repeat until no candidates remain.
"""
import argparse
import asyncio
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import backend


async def backfill(limit, apply):
    backend.db_pool = await backend.get_db_pool()
    try:
        async with backend.db_pool.connection() as connection:
            async with connection.cursor() as cursor:
                await cursor.execute("""
                    SELECT g.id FROM generation_queue g
                    WHERE g.model = ANY(%s) AND g.status = 'completed'
                      AND coalesce(g.finished_images, '') NOT IN ('', '{}')
                      AND NOT EXISTS (SELECT 1 FROM public.image_edit_hashes h WHERE h.job_id = g.id)
                    ORDER BY g.create_date DESC LIMIT %s
                """, (list(backend.IMAGE_EDIT_MODEL_IDS), limit))
                jobs = [str(row[0]) for row in await cursor.fetchall()]
        print(f"Found {len(jobs)} unindexed edit jobs (limit {limit}).")
        if not apply:
            print("Dry run. Add --apply to index these retained outputs.")
            return
        for index, job_id in enumerate(jobs, start=1):
            details = await backend.get_generation_job_details(job_id)
            if not details or not details.get("finished_images"):
                continue
            success = await backend.process_finished_job_images_and_store_hashes(
                details["finished_images"], backend._job_image_hash_metadata(details), SimpleNamespace(job_id=job_id)
            )
            if not success:
                raise RuntimeError(f"Could not index edit job {job_id}; see backend logs.")
            print(f"Indexed {index}/{len(jobs)}")
    finally:
        await backend.db_pool.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.limit <= 10000:
        parser.error("--limit must be between 1 and 10000")
    asyncio.run(backfill(args.limit, args.apply))
