"""Bounded collection reads; the legacy endpoints keep their original shape."""
import hashlib
from uuid import UUID

from character_support import search_query, read_cursor, next_cursor


def thumbnail(blob):
    import base64
    return 'data:image/webp;base64,' + base64.b64encode(blob).decode('ascii') if blob else None


async def page(cur, owner, size, query='', cursor=None, character_id=None, *, characters=False):
    term = search_query(query)
    scope = hashlib.sha256(f'{owner}|{character_id}|{characters}|{term}'.encode()).hexdigest()[:24]
    after = read_cursor(cursor, scope)
    # Every ranked hit is one look. Terms cannot be distributed across siblings.
    source = """
      WITH args AS (SELECT CASE WHEN %s='' THEN NULL ELSE to_tsquery('simple',%s) END AS q),
      matches AS (
        SELECT i.id, i.character_id, c.name, i.recipe, i.thumbnail_blob, i.created_at, i.edit_provenance,
          (CASE WHEN to_tsvector('simple', c.name || ' ' || coalesce(i.recipe->>'label','')) @@ args.q THEN 1 ELSE 0 END
            + coalesce(ts_rank(i.search_document, args.q, 32),0))::double precision AS rank,
          c.default_image_id, c.created_at AS character_created_at
        FROM user_character_images i JOIN user_characters c ON c.id=i.character_id CROSS JOIN args
        WHERE c.user_id=%s AND (%s::uuid IS NULL OR c.id=%s::uuid)
          AND (args.q IS NULL OR i.search_document @@ args.q)
      )
    """
    params = [term, term, owner, character_id, character_id]
    if characters:
        # Search destination characters once, even if several looks match.
        source += """, chosen AS (
          SELECT DISTINCT ON (character_id) * FROM matches
          ORDER BY character_id, rank DESC, CASE WHEN id=default_image_id THEN 0 ELSE 1 END, created_at, id
        ), results AS (
          SELECT character_id AS id, name,
            (SELECT count(*) FROM user_character_images all_i WHERE all_i.character_id=chosen.character_id) AS image_count,
            default_image_id,
            character_created_at AS created_at, rank,
            (SELECT cover.thumbnail_blob FROM user_character_images cover WHERE cover.character_id=chosen.character_id
              ORDER BY CASE WHEN cover.id=chosen.default_image_id THEN 0 ELSE 1 END, cover.created_at, cover.id LIMIT 1) AS thumbnail_blob
          FROM chosen
        ) SELECT * FROM results
        """
    else:
        source += ' SELECT * FROM matches '
    if characters and not term:
        # Browse parents directly. A large character must not require sorting all
        # of its looks just to show one cover in an unfiltered collection.
        source = """
          SELECT c.id,c.name,c.created_at,c.updated_at,0::double precision AS rank,
            cover.id AS default_image_id,cover.thumbnail_blob,
            (SELECT count(*) FROM user_character_images i WHERE i.character_id=c.id) AS image_count
          FROM user_characters c
          LEFT JOIN LATERAL (SELECT i.id,i.thumbnail_blob FROM user_character_images i
            WHERE i.character_id=c.id ORDER BY CASE WHEN i.id=c.default_image_id THEN 0 ELSE 1 END,i.created_at,i.id LIMIT 1) cover ON true
          WHERE c.user_id=%s
        """
        params = [owner]
        if after:
            source += ' AND (c.created_at,c.id) < (%s::timestamptz,%s::uuid) '
            params += [after['created_at'], after['id']]
        after = None
    if after:
        source += ' WHERE (rank,created_at,id) < (%s,%s::timestamptz,%s::uuid) '
        params += [after.get('rank', 0), after['created_at'], after['id']]
    source += ' ORDER BY rank DESC, created_at DESC, id DESC LIMIT %s'
    params += [size + 1]
    await cur.execute(source, params)
    rows = await cur.fetchall()
    more = len(rows) > size
    rows = rows[:size]
    result = []
    for row in rows:
        item = {k: v for k, v in row.items() if k not in ('thumbnail_blob', 'rank', 'character_created_at')}
        item['thumbnail'] = thumbnail(row['thumbnail_blob'])
        if characters:
            item['updated_at'] = item['created_at']
        result.append(item)
    return {'items': result, 'next_cursor': next_cursor(rows[-1], scope, rank=True) if more else None}
