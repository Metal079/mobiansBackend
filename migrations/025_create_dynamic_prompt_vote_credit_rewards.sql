-- Migration: Track dynamic prompt vote credit rewards
-- Date: 2026-05-22

CREATE TABLE IF NOT EXISTS dynamic_prompt.vote_credit_rewards (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    content_type TEXT NOT NULL CHECK (content_type IN ('template', 'category')),
    content_id UUID NOT NULL,
    voter_user_id UUID NOT NULL REFERENCES public.users(id) ON DELETE CASCADE,
    creator_user_id UUID NOT NULL REFERENCES public.users(id) ON DELETE CASCADE,
    creator_credit_transaction_id UUID REFERENCES public.credit_transactions(id) ON DELETE SET NULL,
    voter_credit_transaction_id UUID REFERENCES public.credit_transactions(id) ON DELETE SET NULL,
    voter_reward_skipped_reason TEXT,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    UNIQUE (content_type, content_id, voter_user_id)
);

CREATE INDEX IF NOT EXISTS idx_vote_credit_rewards_creator
    ON dynamic_prompt.vote_credit_rewards(creator_user_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_vote_credit_rewards_voter
    ON dynamic_prompt.vote_credit_rewards(voter_user_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_vote_credit_rewards_content
    ON dynamic_prompt.vote_credit_rewards(content_type, content_id);

CREATE INDEX IF NOT EXISTS idx_credit_transactions_user_type_created
    ON public.credit_transactions(user_id, transaction_type, created_at DESC);
