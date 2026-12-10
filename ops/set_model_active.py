"""Switch a generation model's row on or off (generation_models.is_active). Dry run unless --apply.

    python ops/set_model_active.py <model_id> on|off [--apply]

For MiniMax-H3-Image-T2I (MiniMax H3 Image in the model select, h3_generation.py): on only while an API that knows
the id runs and an image worker claims its jobs. The site's editor is switched with ops/set_site_editor.py instead.
Connection settings come from .env and are never printed.
"""
import sys
from pathlib import Path

import psycopg
from dotenv import dotenv_values

BACKEND = Path(__file__).resolve().parent.parent
settings = dotenv_values(BACKEND / ".env")
ROW = "select model_id, display_name, credit_cost, is_active, is_default, display_order from generation_models where model_id = %s"


def main(arguments):
    names = [value for value in arguments if not value.startswith("--")]
    if len(names) != 2 or names[1] not in ("on", "off"):
        print(__doc__)
        return 2
    model_id, wanted = names[0], names[1] == "on"
    with psycopg.connect(host=settings["DBHOST"], dbname=settings["DBNAME"], user=settings["DBUSER"], password=settings["DBPASS"],
                         connect_timeout=20, options="-c statement_timeout=30000") as connection:
        with connection.cursor() as cursor:
            cursor.execute(ROW, (model_id,))
            row = cursor.fetchone()
            if row is None:
                print(f"No row for {model_id}.")
                return 1
            if row[4] and not wanted:
                print(f"{model_id} is the default model; choose another default first.")
                return 1
            print("now:  ", row)
            cursor.execute("update generation_models set is_active = %s where model_id = %s", (wanted, model_id))
            cursor.execute(ROW, (model_id,))
            print("after:", cursor.fetchone())
        if "--apply" in arguments:
            connection.commit()
            print("switched.")
        else:
            connection.rollback()
            print("dry run: nothing was written. Add --apply to switch.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
