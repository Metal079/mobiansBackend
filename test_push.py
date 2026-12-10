import os, json
from pywebpush import webpush, WebPushException
import psycopg
dsn=f"host={os.environ['DBHOST']} dbname={os.environ['DBNAME']} user={os.environ['DBUSER']} password={os.environ['DBPASS']}"
c=psycopg.connect(dsn); cur=c.cursor()
cur.execute("SELECT endpoint,p256dh,auth FROM push_subscriptions ORDER BY last_used_at DESC NULLS LAST LIMIT 3")
for ep,pk,au in cur.fetchall():
    try:
        r=webpush(subscription_info={"endpoint":ep,"keys":{"p256dh":pk,"auth":au}}, data=json.dumps({"notification":{"title":"diag","body":"diag"}}), ttl=60, vapid_private_key=os.environ["VAPID_PRIVATE_KEY"], vapid_claims={"sub":"mailto:admin@mobians.ai"})
        print("OK", r.status_code if hasattr(r,'status_code') else r, ep[:80])
    except WebPushException as e:
        print("FAIL", getattr(getattr(e,'response',None),'status_code',None), ep[:80], str(e)[:200])
