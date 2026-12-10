-- New extension jobs require whole-result audio muting and GIF finalization.
-- Matching the current heartbeat prevents older workers advertising support.
ALTER TABLE video_service_state ADD COLUMN IF NOT EXISTS extension_output_heartbeat_at TIMESTAMPTZ;
