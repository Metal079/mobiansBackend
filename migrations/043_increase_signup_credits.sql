-- Increase the default for future accounts; existing balances are unchanged.
ALTER TABLE users ALTER COLUMN credits SET DEFAULT 200;
