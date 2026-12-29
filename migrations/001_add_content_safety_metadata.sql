-- FeelFlix: Add independent content-safety metadata.
-- Existing movies remain NULL (unreviewed/unknown).

BEGIN;

ALTER TABLE movies
ADD COLUMN content_safety_metadata JSONB NULL;

COMMENT ON COLUMN movies.content_safety_metadata IS
'Independent content-safety review metadata. NULL means not reviewed; it does not mean safe.';

COMMIT;
