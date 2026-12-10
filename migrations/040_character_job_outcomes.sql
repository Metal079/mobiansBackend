-- Record outcomes in the same transaction as worker status/refund changes or cleanup.
CREATE OR REPLACE FUNCTION capture_character_job_outcome() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  IF TG_OP = 'DELETE' THEN
    UPDATE character_job_usage SET
      status=CASE WHEN OLD.status IN ('completed','failed','cancelled','canceled') THEN OLD.status ELSE 'expired' END,
      refunded=coalesce(OLD.refunded,false), completed_at=coalesce(completed_at,now())
    WHERE job_id=OLD.id;
    RETURN OLD;
  END IF;
  UPDATE character_job_usage SET status=NEW.status, refunded=coalesce(NEW.refunded,false),
    completed_at=CASE WHEN NEW.status IN ('completed','failed','cancelled','canceled') THEN coalesce(completed_at,now()) ELSE completed_at END
  WHERE job_id=NEW.id;
  RETURN NEW;
END;
$$;
DROP TRIGGER IF EXISTS character_job_outcome ON generation_queue;
CREATE TRIGGER character_job_outcome AFTER UPDATE OF status,refunded OR DELETE ON generation_queue
FOR EACH ROW EXECUTE FUNCTION capture_character_job_outcome();
