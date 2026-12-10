"""Connecting a second sign-in method to an account, and the one-time Discord join reward.

Linking: someone signed in with Google connects their Discord account (or the other way round). The sign-in
method is attached to the account that is OPEN IN THE REQUEST'S SESSION, never to whichever account the
provider's code would otherwise sign in to. Before this module existed the "link" flag was ignored and
connecting created a second account with a second signup bonus.

Rules, deliberately strict:
  * no session, no link (401); a banned account cannot link (403);
  * a Discord/Google account that already has its own Mobians account is not connected; accounts are never
    merged (for Discord the join reward can still be paid, see below);
  * an account that already has a different account of that provider connected keeps it; the new one is not
    connected (for Discord the join reward can still be paid, see below);
  * connecting the same one again is fine and changes nothing;
  * linking never grants a signup bonus and never creates a session.
The frontend only sends link=true for a round trip it started itself (see auth.service.ts), which is what
stops a crafted link from attaching someone else's Discord to a victim's account.

Join reward: 100 credits once for an account whose connected Discord account is a member of the server.
The grant itself is the SQL function claim_discord_join_reward (migrations/067_discord_join_reward.sql).

When the Discord account cannot be connected, the reward is paid to the account they are signed in to anyway,
without connecting anything (claim_join_reward_without_linking). Two situations (CannotConnect.reason):
  * has_own_account: that Discord account already has its own Mobians account (people often have one made with
    Google that they use, and an older one made by signing in with Discord);
  * different_connected: this account already has a different Discord account connected (they joined the
    server with another Discord account than the one they first connected).
Either way Discord has just confirmed they own that Discord account and are in the server, which is all the
reward is for.
It can never be paid twice: every path records the reward in discord_join_rewards, whose two unique keys
allow one reward per website account and one per Discord account.
"""
from __future__ import annotations

import logging
import os
from typing import Any, Optional

from fastapi import HTTPException

logger = logging.getLogger(__name__)

PROVIDER_COLUMNS = {"discord": "discord_user_id", "google": "google_user_id"}
PROVIDER_NAMES = {"discord": "Discord", "google": "Google"}
DISCORD_JOIN_REWARD_CREDITS = 100       # shown in the UI; the amount actually paid is set in the SQL function
BOT_SECRET_ENV = "DISCORD_BOT_SHARED_SECRET"


class CannotConnect(HTTPException):
    """Connecting was refused; `reason` says why (see the module text)."""
    reason = ""


class ProviderOwnedByAnotherAccount(CannotConnect):
    """The Discord/Google account someone tried to connect already has its own Mobians account."""
    reason = "has_own_account"


class DifferentProviderConnected(CannotConnect):
    """This account already has a different Discord/Google account connected."""
    reason = "different_connected"


def bot_auth_headers() -> dict:
    """What the backend sends to the Discord bot's HTTP endpoints.

    With DISCORD_BOT_SHARED_SECRET set on both sides the bot refuses anything else. Until it is set, the old
    placeholder is sent so nothing changes for a bot that has not been updated yet.
    """
    secret = os.environ.get(BOT_SECRET_ENV)
    return {"Authorization": f"Bearer {secret}"} if secret else {"Authorization": "YourSecretToken"}


async def link_provider(aconn, acur, current_user: Optional[dict], provider: str, provider_user_id: Any,
                        *, email: Optional[str] = None) -> dict:
    """Attach `provider_user_id` to the signed-in account. Returns the account as the frontend expects it.

    Raises HTTPException with a message meant to be shown to the person.
    """
    name = PROVIDER_NAMES[provider]
    column = PROVIDER_COLUMNS[provider]
    if not current_user:
        raise HTTPException(status_code=401, detail=f"Sign in first, then connect your {name} account from the Account panel.")
    if current_user.get("is_banned"):
        raise HTTPException(status_code=403, detail="This account is banned.")
    if not provider_user_id:
        raise HTTPException(status_code=400, detail=f"{name} did not say which account this is. Please try again.")
    provider_user_id = str(provider_user_id)

    user = dict(current_user)
    already = user.get(column)
    if already and str(already) != provider_user_id:
        raise DifferentProviderConnected(status_code=409, detail=(
            f"This account already has a different {name} account connected."))
    if not already:
        taken = ProviderOwnedByAnotherAccount(status_code=409, detail=(
            f"That {name} account already has its own Mobians account. Sign out and sign in with {name} to use it; "
            "accounts can't be merged."))
        await acur.execute(f"SELECT id FROM users WHERE {column} = %s", (provider_user_id,))
        owner = await acur.fetchone()
        if owner is not None and str(owner[0]) != str(user["user_id"]):
            raise taken
        try:
            if provider == "google" and email:
                await acur.execute(
                    f"UPDATE users SET {column} = %s, email = COALESCE(email, %s) WHERE id = %s AND {column} IS NULL RETURNING id",
                    (provider_user_id, email, user["user_id"]))
            else:
                await acur.execute(
                    f"UPDATE users SET {column} = %s WHERE id = %s AND {column} IS NULL RETURNING id",
                    (provider_user_id, user["user_id"]))
            updated = await acur.fetchone()
        except Exception as error:
            # The UNIQUE constraint is the real guard: another request connected it in the meantime.
            await aconn.rollback()
            if "unique" in type(error).__name__.lower() or "unique" in str(error).lower():
                raise taken from None
            raise
        if updated is None:
            await aconn.rollback()
            raise DifferentProviderConnected(status_code=409, detail=f"This account already has a different {name} account connected.")
        await aconn.commit()
        user[column] = provider_user_id
        if provider == "google" and email and not user.get("email"):
            user["email"] = email
        logger.info("account_linked provider=%s user_id=%s", provider, user["user_id"])
    return user


async def claim_join_reward(aconn, acur, user_id: str, discord_user_id: Any, is_member: bool, source: str) -> dict:
    """Grant the join reward if it is due. Never raises: a sign-in must not fail over it."""
    if not is_member:
        return {"status": "not_member", "credits": DISCORD_JOIN_REWARD_CREDITS}
    try:
        await acur.execute("SELECT * FROM claim_discord_join_reward(%s, %s, %s)", (user_id, str(discord_user_id), source))
        row = await acur.fetchone()
        await aconn.commit()
    except Exception as error:
        logger.warning("discord_join_reward_unavailable error=%s", error)
        try:
            await aconn.rollback()
        except Exception:
            pass
        return {"status": "unavailable", "credits": DISCORD_JOIN_REWARD_CREDITS}
    if row and row[0]:
        logger.info("discord_join_reward_granted user_id=%s source=%s", user_id, source)
        return {"status": "granted", "credits": row[1], "new_balance": row[2]}
    return {"status": "already_claimed", "credits": DISCORD_JOIN_REWARD_CREDITS,
            "new_balance": row[2] if row else None}


# One statement, so it is all-or-nothing. ON CONFLICT DO NOTHING is what makes a second reward impossible: the
# insert is skipped if this website account (primary key) or this Discord account (unique) already has a row,
# including a row written at the same moment by another request or by the bot, and then nothing is paid.
# It never applies to this account's own connected Discord account (that goes through claim_discord_join_reward).
# Every value is given its type: each is used in several places and PostgreSQL refuses to guess.
REWARD_WITHOUT_LINKING_SQL = """
    WITH reward AS (
        INSERT INTO discord_join_rewards (user_id, discord_user_id, credits, source)
        SELECT %(user_id)s::uuid, %(discord_user_id)s::varchar, %(credits)s::integer, %(source)s::varchar
        WHERE NOT EXISTS (SELECT 1 FROM users me
                          WHERE me.id = %(user_id)s::uuid AND me.discord_user_id = %(discord_user_id)s::varchar)
        ON CONFLICT DO NOTHING
        RETURNING credits
    ), paid AS (
        UPDATE users SET credits = users.credits + reward.credits FROM reward WHERE users.id = %(user_id)s::uuid
        RETURNING users.credits AS balance, reward.credits AS amount
    ), recorded AS (
        INSERT INTO credit_transactions (user_id, amount, balance_after, transaction_type, description)
        SELECT %(user_id)s::uuid, amount, balance, 'discord_join_bonus', 'Joined the Mobians Discord' FROM paid
    )
    SELECT amount, balance FROM paid
"""


# What discord_join_rewards.source records for each reason connecting was refused.
REWARD_SOURCE_BY_REASON = {"has_own_account": "other_account", "different_connected": "second_discord"}


async def claim_join_reward_without_linking(aconn, acur, user_id: str, discord_user_id: Any, is_member: bool,
                                            reason: str = "has_own_account") -> dict:
    """The join reward for the signed-in account when the Discord account its owner just proved they have cannot
    be connected to it (`reason`, see CannotConnect). Never raises.

    status: granted | not_member | already_claimed (this account, or that Discord account, already had it)
            | unavailable (the database could not be asked).
    """
    if not is_member:
        return {"status": "not_member", "credits": DISCORD_JOIN_REWARD_CREDITS}
    source = REWARD_SOURCE_BY_REASON[reason]
    try:
        await acur.execute(REWARD_WITHOUT_LINKING_SQL, {
            "user_id": user_id, "discord_user_id": str(discord_user_id), "credits": DISCORD_JOIN_REWARD_CREDITS,
            "source": source})
        row = await acur.fetchone()
        await aconn.commit()
    except Exception as error:
        logger.warning("discord_join_reward_unavailable error=%s", error)
        try:
            await aconn.rollback()
        except Exception:
            pass
        return {"status": "unavailable", "credits": DISCORD_JOIN_REWARD_CREDITS}
    if row:
        logger.info("discord_join_reward_granted user_id=%s source=%s", user_id, source)
        return {"status": "granted", "credits": row[0], "new_balance": row[1]}
    return {"status": "already_claimed", "credits": DISCORD_JOIN_REWARD_CREDITS}


async def join_reward_state(acur, user_id: str) -> Optional[dict]:
    """For the Account panel: has this account had the reward? None when the table is not there yet."""
    try:
        await acur.execute("SELECT 1 FROM discord_join_rewards WHERE user_id = %s", (user_id,))
        return {"claimed": await acur.fetchone() is not None, "credits": DISCORD_JOIN_REWARD_CREDITS}
    except Exception as error:
        logger.debug("discord_join_reward_state_unavailable error=%s", error)
        return None


def linked_account_response(user: dict, token: str) -> dict:
    """The signed-in account after linking, in the shape the sign-in endpoints return (same session, no bonus)."""
    return {
        "status": "success",
        "linked": True,
        "is_new_user": False,
        "user_id": user["user_id"],
        "discord_user_id": user.get("discord_user_id"),
        "google_user_id": user.get("google_user_id"),
        "email": user.get("email"),
        "username": user.get("username"),
        "display_name": user.get("display_name"),
        "avatar_url": user.get("avatar_url"),
        "credits": user.get("credits"),
        "token": token,
        "last_daily_bonus": user.get("last_daily_bonus"),
        "daily_bonus_streak": user.get("daily_bonus_streak"),
    }
