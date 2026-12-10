"""Switch the site's image editor between the editors it can run for visitors (image_edit.SITE_EDITORS).

    python ops/set_site_editor.py                           # which editor the site uses now
    python ops/set_site_editor.py MiniMax-H3-Image          # what the switch would change; nothing is written
    python ops/set_site_editor.py MiniMax-H3-Image --apply
    python ops/set_site_editor.py FLUX.2-klein-4B --apply   # and back

The site's editor is the first of SITE_EDITORS whose row in public.generation_models is active. This turns the
named editor's row on and the other editors' rows off, in one transaction, and prints the rows before and after.
It refuses an editor whose row is missing (apply its migration first: 074 for MiniMax H3 Image) or has no price.

The API reads the rows on every request, so the switch takes effect at once. An editor that is already open in a
browser offers the new editor the next time it is opened; a job it still sends to the old one is refused with a
message that says to refresh the page, before anything is charged.

Before switching to an editor: a worker that takes visitors' jobs must be serving it, and the running API must be
one that knows it (an older API would list its active row as an ordinary generation model).

Connection settings come from the backend's .env and are never printed.
"""
import sys
from pathlib import Path

import psycopg
from dotenv import dotenv_values

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
from image_edit import SITE_EDITORS, site_editor_id  # noqa: E402

settings = dotenv_values(BACKEND / ".env")
SHOW = ("SELECT model_id, display_name, credit_cost, is_active FROM public.generation_models "
        "WHERE model_id = ANY(%s) ORDER BY model_id FOR UPDATE")


def describe(rows):
    for model_id, name, price, active in rows:
        print(f"  {model_id:<20} {name:<20} priority {price:>3} credits   {'ON' if active else 'off'}")
    editor = site_editor_id(row[0] for row in rows if row[3])
    print(f"  the site's editor: {editor or 'none (editing is switched off)'}")
    return editor


def main(arguments):
    names = [argument for argument in arguments if not argument.startswith("--")]
    target = names[0] if names else None
    if len(names) > 1 or (target is not None and target not in SITE_EDITORS):
        raise SystemExit(f"Name one editor the site can use: {', '.join(SITE_EDITORS)}")
    with psycopg.connect(host=settings["DBHOST"], dbname=settings["DBNAME"], user=settings["DBUSER"],
                         password=settings["DBPASS"], connect_timeout=20,
                         options="-c statement_timeout=30000") as connection:
        with connection.cursor() as cursor:
            cursor.execute(SHOW, (list(SITE_EDITORS),))
            before = cursor.fetchall()
            print("now:")
            describe(before)
            if target is None:
                connection.rollback()
                return
            row = next((row for row in before if row[0] == target), None)
            if row is None:
                connection.rollback()
                raise SystemExit(f"{target} has no row in generation_models. Apply its migration first.")
            if row[2] <= 0:
                connection.rollback()
                raise SystemExit(f"{target} has no priority price in its row. Set credit_cost first.")
            cursor.execute("UPDATE public.generation_models SET is_active = (model_id = %s), updated_at = NOW() "
                           "WHERE model_id = ANY(%s) AND is_active IS DISTINCT FROM (model_id = %s)",
                           (target, list(SITE_EDITORS), target))
            changed = cursor.rowcount
            cursor.execute(SHOW, (list(SITE_EDITORS),))
            print(f"after ({changed} row{'s' if changed != 1 else ''} changed):")
            editor = describe(cursor.fetchall())
            if editor != target:
                connection.rollback()
                raise SystemExit(f"The rows would make {editor} the site's editor, not {target}; nothing was written.")
            if not "--apply" in arguments:
                connection.rollback()
                print("dry run: nothing was written. Add --apply to switch.")
                return
        connection.commit()
        print("switched." if changed else "nothing to change.")


if __name__ == "__main__":
    main(sys.argv[1:])
