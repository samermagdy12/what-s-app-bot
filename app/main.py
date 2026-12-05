import asyncio
import base64
import binascii
import hmac
import logging
import re
import sqlite3
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from time import perf_counter
from typing import AsyncIterator

import httpx
from fastapi import BackgroundTasks, FastAPI, Header, HTTPException

from app.bridge import WhatsAppBridge
from app.commands import (
    HELP_TEXT,
    KNOWN_COMMANDS,
    NOT_OWNER_TEXT,
    NotOwnerReplyThrottle,
    UNKNOWN_COMMAND_TEXT,
    is_owner,
    parse_command,
    whoami_response,
)
from app.config import Settings, get_settings
from app.database import MessageStore
from app.gemini import (
    GeminiClient,
    estimate_history_tokens,
    filter_sensitive_facts,
    trim_history_to_token_budget,
)
from app.models import IncomingMessage
from app.policy import (
    ReplyStatus,
    is_conversation_active,
    is_short_filler,
    should_quote_reply,
    should_reply,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger(__name__)

MAX_STICKER_BYTES = 300 * 1024
MAX_CHAT_FACTS = 40
SUMMARY_INPUT_TOKEN_BUDGET = 6000
MODELS_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models"


def _normalize_jid(jid: str) -> str:
    return re.sub(r":\d+@", "@", jid).casefold()


def _read_bool_setting(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    normalized = value.strip().casefold()
    if normalized in {"true", "1", "yes", "on"}:
        return True
    if normalized in {"false", "0", "no", "off"}:
        return False
    raise RuntimeError("Invalid persisted boolean setting")


def create_app(settings: Settings | None = None) -> FastAPI:
    config = settings or get_settings()
    store = MessageStore(config.database_path)
    persisted_model = store.get_setting("gemini_model")
    if persisted_model is not None:
        config.gemini_model = persisted_model
    config.group_ai_intent_check = _read_bool_setting(
        store.get_setting("group_ai_intent_check"),
        config.group_ai_intent_check,
    )
    runtime_paused = _read_bool_setting(store.get_setting("paused"), False)
    started_at = perf_counter()
    gemini = GeminiClient(config, usage_recorder=store.record_usage)
    bridge = WhatsAppBridge(config)
    model_cache_loaded_at = 0.0
    model_cache_models: list[str] = []
    model_cache_lock = asyncio.Lock()
    not_owner_reply_throttle = NotOwnerReplyThrottle()
    memory_locks: dict[str, asyncio.Lock] = {}
    memory_tasks: set[asyncio.Task[None]] = set()

    async def generation_models() -> list[str]:
        nonlocal model_cache_loaded_at, model_cache_models
        if (
            perf_counter() - model_cache_loaded_at < 600
            and model_cache_models
        ):
            return list(model_cache_models)

        async with model_cache_lock:
            if (
                perf_counter() - model_cache_loaded_at < 600
                and model_cache_models
            ):
                return list(model_cache_models)
            page_token: str | None = None
            available_models: set[str] = set()
            async with httpx.AsyncClient(timeout=10) as client:
                while True:
                    params = {"pageToken": page_token} if page_token else {}
                    response = await client.get(
                        MODELS_ENDPOINT,
                        headers={"x-goog-api-key": config.gemini_api_key},
                        params=params,
                    )
                    response.raise_for_status()
                    body = response.json()
                    for model in body.get("models", []):
                        if "generateContent" in model.get(
                            "supportedGenerationMethods", []
                        ):
                            name = model.get("name", "")
                            if name:
                                available_models.add(name.removeprefix("models/"))
                    page_token = body.get("nextPageToken")
                    if not page_token:
                        break
            models = sorted(available_models)
            model_cache_loaded_at = perf_counter()
            model_cache_models = models
            return models

    async def send_command_reply(chat_id: str, text: str) -> None:
        try:
            await bridge.send(chat_id, text[:1800])
        except httpx.HTTPError as exc:
            logger.warning(
                "Command response delivery failed (error_type=%s)",
                type(exc).__name__,
            )

    async def update_presence(chat_id: str, action: str) -> None:
        try:
            request = (
                bridge.start_presence(chat_id)
                if action == "start"
                else bridge.stop_presence(chat_id)
            )
            await asyncio.wait_for(request, timeout=2.5)
        except Exception as exc:
            logger.warning(
                "Presence %s failed (error_type=%s)",
                action,
                type(exc).__name__,
            )

    def usage_report(period: str) -> str:
        summary = store.usage_summary(period)
        total = summary["total"]
        lines = [
            (
                f"Gemini usage ({period}): {total['calls']} calls | "
                f"prompt {total['prompt_tokens']} / completion "
                f"{total['completion_tokens']} / thinking {total['thinking_tokens']}"
            )
        ]
        for item in summary["by_kind"]:
            lines.append(
                f"{item['kind']}: {item['calls']} calls | "
                f"{item['prompt_tokens']}/{item['completion_tokens']}/"
                f"{item['thinking_tokens']}"
            )
        for item in summary["by_model"]:
            lines.append(
                f"{item['model']}: {item['calls']} calls | "
                f"{item['prompt_tokens']}/{item['completion_tokens']}/"
                f"{item['thinking_tokens']}"
            )
        for index, item in enumerate(summary["top_chats"], start=1):
            lines.append(f"Chat {index}: {item['total_tokens']} tokens")
        return "\n".join(lines)[:1800]

    def uptime_text() -> str:
        elapsed_seconds = max(0, int(perf_counter() - started_at))
        hours, remainder = divmod(elapsed_seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        if hours:
            return f"{hours}h {minutes}m"
        if minutes:
            return f"{minutes}m {seconds}s"
        return f"{seconds}s"

    async def execute_command(
        message: IncomingMessage,
        command_name: str,
        arguments: tuple[str, ...],
    ) -> str:
        nonlocal runtime_paused
        response_text: str | None = None

        if command_name == "whoami":
            if not config.allow_whoami or message.is_group:
                return "ignored"
            response_text = whoami_response(
                list(dict.fromkeys([message.sender_id, *message.sender_ids]))
            )
        elif command_name == "help":
            response_text = HELP_TEXT
        elif command_name == "model":
            if not arguments:
                response_text = f"Current model: {config.gemini_model}"
            elif len(arguments) != 1:
                response_text = "Usage: /model or /model <name>."
            else:
                try:
                    available_models = await generation_models()
                except (httpx.HTTPError, ValueError):
                    logger.warning("Could not retrieve the model list for a command")
                    response_text = "Could not retrieve the model list right now."
                else:
                    requested_model = arguments[0].removeprefix("models/")
                    if requested_model not in available_models:
                        response_text = (
                            "Model not found. Use /models to list the available ones."
                        )
                    else:
                        try:
                            store.set_setting("gemini_model", requested_model)
                        except sqlite3.Error:
                            logger.exception("Could not persist current model")
                            response_text = "Could not save the model setting."
                        else:
                            config.gemini_model = requested_model
                            response_text = f"Model changed to {requested_model}."
        elif command_name == "models":
            try:
                available_models = await generation_models()
            except (httpx.HTTPError, ValueError):
                logger.warning("Could not retrieve the model list for a command")
                response_text = "Could not retrieve the model list right now."
            else:
                flash_models = [
                    model for model in available_models if "flash" in model.casefold()
                ]
                response_text = (
                    "\n".join(flash_models)
                    if flash_models
                    else "No Flash models are available."
                )
        elif command_name == "usage":
            period = arguments[0].casefold() if arguments else "today"
            if len(arguments) > 1 or period not in {"today", "week", "all"}:
                response_text = "Usage: /usage [today|week|all]."
            else:
                try:
                    response_text = usage_report(period)
                except sqlite3.Error:
                    logger.exception("Could not read Gemini usage")
                    response_text = "Could not read usage right now."
        elif command_name == "status":
            group_rate_limit = (
                "off"
                if config.group_max_replies == 0
                else (
                    f"{config.group_max_replies} replies/"
                    f"{config.group_window_minutes} min"
                )
            )
            response_text = (
                f"Model: {config.gemini_model} | Uptime: {uptime_text()} | "
                f"Private conversation: {config.active_conversation_minutes} min | "
                f"Group rate limit: {group_rate_limit} | "
                f"Group follow-up: {config.group_followup_minutes} min | "
                f"Private history budget: {config.history_token_budget} tokens | "
                f"Group history budget: {config.group_history_token_budget} tokens | "
                f"Group filler filter: "
                f"{'on' if config.group_ignored_fillers.strip() else 'off'} | "
                f"Group intent check: "
                f"{'on' if config.group_ai_intent_check else 'off'} | "
                f"Paused: {'yes' if runtime_paused else 'no'}"
            )
        elif command_name == "intent":
            if len(arguments) != 1 or arguments[0].casefold() not in {"on", "off"}:
                response_text = "Usage: /intent on|off."
            else:
                enabled = arguments[0].casefold() == "on"
                try:
                    store.set_setting("group_ai_intent_check", str(enabled).lower())
                except sqlite3.Error:
                    logger.exception("Could not persist intent-check setting")
                    response_text = "Could not save the setting."
                else:
                    config.group_ai_intent_check = enabled
                    response_text = (
                        f"Group intent check {'enabled' if enabled else 'disabled'}."
                    )
        elif command_name == "memory":
            if arguments:
                response_text = "Usage: /memory."
            else:
                try:
                    facts, summary = await asyncio.gather(
                        asyncio.to_thread(store.get_chat_facts, message.chat_id),
                        asyncio.to_thread(store.get_chat_summary, message.chat_id),
                    )
                except sqlite3.Error:
                    logger.exception("Could not read chat memory")
                    response_text = "Could not read this chat's memory."
                else:
                    lines = ["Saved facts:"]
                    lines.extend(
                        f"{index}. {fact['fact']}"
                        for index, fact in enumerate(facts, start=1)
                    )
                    if not facts:
                        lines.append("None.")
                    summary_words = (
                        len(summary["summary"].split()) if summary else 0
                    )
                    lines.append(f"Earlier summary: {summary_words} words.")
                    response_text = "\n".join(lines)
        elif command_name == "forget":
            chat_lock = memory_locks.setdefault(
                store.hash_chat_ref(message.chat_id),
                asyncio.Lock(),
            )
            if not arguments:
                try:
                    async with chat_lock:
                        await asyncio.to_thread(
                            store.clear_chat_memory,
                            message.chat_id,
                        )
                except sqlite3.Error:
                    logger.exception("Could not clear chat memory")
                    response_text = "Could not clear this chat's memory."
                else:
                    response_text = "Memory cleared for this chat."
            elif len(arguments) == 1 and arguments[0].isdigit():
                try:
                    async with chat_lock:
                        removed = await asyncio.to_thread(
                            store.delete_chat_fact_at,
                            message.chat_id,
                            int(arguments[0]),
                        )
                except sqlite3.Error:
                    logger.exception("Could not remove chat fact")
                    response_text = "Could not remove that fact."
                else:
                    response_text = (
                        f"Removed fact {arguments[0]}."
                        if removed
                        else "No fact found at that number."
                    )
            else:
                response_text = "Usage: /forget [fact number]."
        elif command_name == "remember":
            fact = " ".join(arguments).strip()
            if not fact:
                response_text = "Usage: /remember <text>."
            elif not filter_sensitive_facts([fact]):
                response_text = (
                    "This may contain sensitive information and was not saved."
                )
            else:
                chat_lock = memory_locks.setdefault(
                    store.hash_chat_ref(message.chat_id),
                    asyncio.Lock(),
                )
                try:
                    async with chat_lock:
                        added = await asyncio.to_thread(
                            store.add_chat_fact,
                            message.chat_id,
                            fact,
                            MAX_CHAT_FACTS,
                            message.sender_name if message.is_group else None,
                        )
                except sqlite3.Error:
                    logger.exception("Could not save chat fact")
                    response_text = "Could not save that fact."
                else:
                    response_text = (
                        "Fact saved for this chat."
                        if added
                        else "That fact is already saved."
                    )
        elif command_name == "pause":
            try:
                store.set_setting("paused", "true")
            except sqlite3.Error:
                logger.exception("Could not persist paused setting")
                response_text = "Could not save the setting."
            else:
                runtime_paused = True
                response_text = "Replies paused. Owner commands still work."
        elif command_name == "resume":
            try:
                store.set_setting("paused", "false")
            except sqlite3.Error:
                logger.exception("Could not persist paused setting")
                response_text = "Could not save the setting."
            else:
                runtime_paused = False
                response_text = "Replies resumed."
        else:
            response_text = UNKNOWN_COMMAND_TEXT

        if response_text is not None:
            await send_command_reply(message.chat_id, response_text)
        return "command"

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if not config.webhook_token or not config.bridge_token:
            raise RuntimeError("WEBHOOK_TOKEN and BRIDGE_TOKEN must be configured")
        if not config.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY must be configured")
        yield

    application = FastAPI(title="Egyptian Arabic WhatsApp Bot", lifespan=lifespan)
    application.state.store = store
    application.state.memory_tasks = memory_tasks
    application.state.memory_locks = memory_locks

    def log_total_time(message_id: str, started_at: float) -> None:
        logger.info(
            "Message total time_seconds=%.3f message_id=%s",
            perf_counter() - started_at,
            message_id,
        )

    async def load_chat_memory(message: IncomingMessage) -> tuple[list[str], str | None]:
        try:
            facts, summary = await asyncio.gather(
                asyncio.to_thread(store.get_chat_facts, message.chat_id),
                asyncio.to_thread(store.get_chat_summary, message.chat_id),
            )
        except sqlite3.Error as exc:
            logger.warning(
                "Could not load chat memory (error_type=%s)",
                type(exc).__name__,
            )
            return [], None
        return (
            [str(fact["fact"]) for fact in facts],
            summary["summary"] if summary else None,
        )

    def summary_batch(
        records: list[dict[str, object]],
    ) -> list[dict[str, str]]:
        batch: list[dict[str, str]] = []
        token_count = 0
        for record in records:
            item = {
                "role": str(record["role"]),
                "content": str(record["content"]),
            }
            item_tokens = estimate_history_tokens([item])
            if batch and token_count + item_tokens > SUMMARY_INPUT_TOKEN_BUDGET:
                break
            batch.append(item)
            token_count += item_tokens
        return batch

    async def maintain_chat_memory(message: IncomingMessage) -> None:
        lock_key = store.hash_chat_ref(message.chat_id)
        lock = memory_locks.setdefault(lock_key, asyncio.Lock())
        async with lock:
            try:
                records = await asyncio.to_thread(
                    store.memory_records,
                    message.chat_id,
                    message.is_group,
                )
                relevant_records = (
                    await asyncio.to_thread(
                        store.memory_records,
                        message.chat_id,
                        True,
                        sender_id=message.sender_id,
                    )
                    if message.is_group
                    else records
                )
                summary_state = await asyncio.to_thread(
                    store.get_chat_summary,
                    message.chat_id,
                )
            except sqlite3.Error as exc:
                logger.warning(
                    "Could not prepare chat memory update (error_type=%s)",
                    type(exc).__name__,
                )
                return

            recent, _ = trim_history_to_token_budget(
                [
                    {
                        "role": str(record["role"]),
                        "content": str(record["content"]),
                    }
                    for record in relevant_records
                ],
                (
                    config.group_history_token_budget
                    if message.is_group
                    else config.history_token_budget
                ),
            )
            recent_count = len(recent)
            recent_start_id = (
                int(relevant_records[-recent_count]["id"])
                if recent_count
                else (int(relevant_records[-1]["id"]) + 1 if relevant_records else 0)
            )
            summary_cursor = summary_state["last_message_id"] if summary_state else ""
            cursor_record = next(
                (
                    record
                    for record in records
                    if record["message_id"] == summary_cursor
                ),
                None,
            )
            cursor_id = int(cursor_record["id"]) if cursor_record else 0
            older_records = [
                record
                for record in records
                if cursor_id < int(record["id"]) < recent_start_id
            ]

            if len(older_records) > config.summary_trigger_messages:
                batch = summary_batch(older_records)
                if batch:
                    summary_started = perf_counter()
                    try:
                        updated_summary = await gemini.summarize_chat(
                            batch,
                            summary_state["summary"] if summary_state else "",
                            is_group=message.is_group,
                            chat_ref=lock_key,
                        )
                        last_message_id = str(
                            older_records[len(batch) - 1]["message_id"]
                        )
                        await asyncio.to_thread(
                            store.save_chat_summary,
                            message.chat_id,
                            updated_summary,
                            last_message_id,
                        )
                    except Exception as exc:
                        logger.warning(
                            "Chat summary job failed duration_seconds=%.3f "
                            "(error_type=%s)",
                            perf_counter() - summary_started,
                            type(exc).__name__,
                        )
                    else:
                        logger.info(
                            "Chat summary job completed duration_seconds=%.3f",
                            perf_counter() - summary_started,
                        )

            try:
                user_message_count = await asyncio.to_thread(
                    store.count_user_messages,
                    message.chat_id,
                    message.message_id,
                )
                if user_message_count % config.fact_extract_every_n_messages != 0:
                    return
                fact_records = await asyncio.to_thread(
                    store.memory_records,
                    message.chat_id,
                    message.is_group,
                    through_message_id=message.message_id,
                )
                user_records = [
                    record for record in fact_records if record["role"] == "user"
                ]
                recent_user_records = user_records[
                    -config.fact_extract_every_n_messages :
                ]
                if not recent_user_records:
                    return
                first_fact_record_id = int(recent_user_records[0]["id"])
                fact_records = [
                    record for record in fact_records
                    if int(record["id"]) >= first_fact_record_id
                ]
                existing_facts = await asyncio.to_thread(
                    store.get_chat_facts,
                    message.chat_id,
                )
            except sqlite3.Error as exc:
                logger.warning(
                    "Could not prepare fact extraction (error_type=%s)",
                    type(exc).__name__,
                )
                return

            facts_started = perf_counter()
            try:
                extracted_facts = await gemini.extract_chat_facts(
                    [
                        {
                            "role": str(record["role"]),
                            "content": str(record["content"]),
                        }
                        for record in fact_records
                    ],
                    [str(fact["fact"]) for fact in existing_facts],
                    is_group=message.is_group,
                    chat_ref=lock_key,
                )
                safe_facts = filter_sensitive_facts(extracted_facts)[:MAX_CHAT_FACTS]
                await asyncio.to_thread(
                    store.replace_chat_facts,
                    message.chat_id,
                    safe_facts,
                    MAX_CHAT_FACTS,
                )
            except Exception as exc:
                logger.warning(
                    "Chat fact extraction failed duration_seconds=%.3f "
                    "(error_type=%s)",
                    perf_counter() - facts_started,
                    type(exc).__name__,
                )
            else:
                logger.info(
                    "Chat fact extraction completed duration_seconds=%.3f",
                    perf_counter() - facts_started,
                )

    def schedule_memory_maintenance(message: IncomingMessage) -> None:
        task = asyncio.create_task(maintain_chat_memory(message))
        memory_tasks.add(task)

        def finish_memory_task(completed_task: asyncio.Task[None]) -> None:
            memory_tasks.discard(completed_task)
            if completed_task.cancelled():
                return
            error = completed_task.exception()
            if error is not None:
                logger.error(
                    "Chat memory background task failed (error_type=%s)",
                    type(error).__name__,
                )

        task.add_done_callback(finish_memory_task)

    application.state.maintain_chat_memory = maintain_chat_memory

    async def process_message(
        message: IncomingMessage,
        request_started_at: float,
        reply_history: list[dict[str, str]] | None = None,
    ) -> None:
        presence_start_task: asyncio.Task[None] | None = None
        if config.enable_typing_indicator:
            presence_start_task = asyncio.create_task(
                update_presence(message.chat_id, "start")
            )
        try:
            if presence_start_task is not None:
                await asyncio.sleep(0)
            await generate_and_send_reply(
                message,
                request_started_at,
                reply_history,
            )
        finally:
            if presence_start_task is not None:
                try:
                    await presence_start_task
                finally:
                    await update_presence(message.chat_id, "stop")

    async def generate_and_send_reply(
        message: IncomingMessage,
        request_started_at: float,
        reply_history: list[dict[str, str]] | None = None,
    ) -> None:
        try:
            if reply_history is None:
                if message.is_group:
                    history_task = asyncio.to_thread(
                        store.group_conversation_history,
                        message.chat_id,
                        message.sender_id,
                        None,
                        message.message_id,
                    )
                else:
                    history_task = asyncio.to_thread(
                        store.history,
                        message.chat_id,
                        False,
                        None,
                        message.message_id,
                    )
                reply_history, (memory_facts, memory_summary) = await asyncio.gather(
                    history_task,
                    load_chat_memory(message),
                )
            else:
                memory_facts, memory_summary = await load_chat_memory(message)
        except sqlite3.Error:
            logger.exception(
                "Could not load reply history (message_id=%s)",
                message.message_id,
            )
            store.release_message(message.message_id)
            log_total_time(message.message_id, request_started_at)
            return

        gemini_started_at = perf_counter()
        try:
            if message.sticker_base64 is not None:
                answer = await gemini.generate(
                    reply_history,
                    config.max_response_chars,
                    sticker_base64=message.sticker_base64,
                    sticker_mime_type=message.sticker_mime_type,
                    chat_ref=store.hash_chat_ref(message.chat_id),
                    memory_facts=memory_facts,
                    memory_summary=memory_summary,
                    is_group=message.is_group,
                )
            else:
                answer = await gemini.generate(
                    reply_history,
                    config.max_response_chars,
                    chat_ref=store.hash_chat_ref(message.chat_id),
                    memory_facts=memory_facts,
                    memory_summary=memory_summary,
                    is_group=message.is_group,
                )
        except (
            httpx.HTTPError,
            RuntimeError,
            ValueError,
            KeyError,
            IndexError,
            sqlite3.Error,
        ) as exc:
            logger.info(
                "%s time_seconds=%.3f result=error message_id=%s",
                "Sticker generation" if message.sticker_base64 is not None else "Gemini reply",
                perf_counter() - gemini_started_at,
                message.message_id,
            )
            if message.sticker_base64 is not None:
                logger.warning(
                    "Sticker processing failed quietly (error_type=%s)",
                    type(exc).__name__,
                )
            else:
                logger.exception(
                    "Message generation failed (message_id=%s, group=%s)",
                    message.message_id,
                    message.is_group,
                )
            store.release_message(message.message_id)
            log_total_time(message.message_id, request_started_at)
            return

        logger.info(
            "%s time_seconds=%.3f result=success message_id=%s",
            "Sticker generation" if message.sticker_base64 is not None else "Gemini reply",
            perf_counter() - gemini_started_at,
            message.message_id,
        )
        try:
            store.mark_processed(message.message_id)
        except sqlite3.Error:
            logger.exception(
                "Could not finalize generated message (message_id=%s)",
                message.message_id,
            )
            store.release_message(message.message_id)
            log_total_time(message.message_id, request_started_at)
            return

        bridge_started_at = perf_counter()
        try:
            reply_to_message_id: str | None = None
            private_needs_quote = False
            if (
                not message.is_group
                and config.quote_replies == "all"
            ):
                try:
                    private_needs_quote = await asyncio.to_thread(
                        store.private_reply_needs_quote,
                        message.chat_id,
                        message.message_id,
                        config.active_conversation_minutes,
                    )
                except sqlite3.Error:
                    logger.warning("Could not determine private reply quote")
            if should_quote_reply(
                is_group=message.is_group,
                quote_mode=config.quote_replies,
                private_conversation_needs_quote=private_needs_quote,
            ):
                reply_to_message_id = message.message_id
            await bridge.send(
                message.chat_id,
                answer,
                reply_to_message_id=reply_to_message_id,
            )
        except httpx.HTTPError:
            logger.info(
                "Bridge send time_seconds=%.3f result=error message_id=%s",
                perf_counter() - bridge_started_at,
                message.message_id,
            )
            logger.exception(
                "Reply delivery failed (message_id=%s, group=%s)",
                message.message_id,
                message.is_group,
            )
            log_total_time(message.message_id, request_started_at)
            return
        logger.info(
            "Bridge send time_seconds=%.3f result=success message_id=%s",
            perf_counter() - bridge_started_at,
            message.message_id,
        )

        try:
            store.add_assistant_message(
                message.chat_id,
                message.is_group,
                answer,
                reply_to_sender_id=message.sender_id if message.is_group else None,
            )
        except sqlite3.Error:
            logger.exception(
                "Could not save delivered reply to history (message_id=%s)",
                message.message_id,
            )
            log_total_time(message.message_id, request_started_at)
            return
        logger.info(
            "Replied (message_id=%s, group=%s)",
            message.message_id,
            message.is_group,
        )
        schedule_memory_maintenance(message)
        log_total_time(message.message_id, request_started_at)

    async def process_ambiguous_message(
        message: IncomingMessage,
        request_started_at: float,
    ) -> None:
        try:
            context, reply_history = await asyncio.gather(
                asyncio.to_thread(
                    store.group_conversation_history,
                    message.chat_id,
                    message.sender_id,
                    3,
                ),
                asyncio.to_thread(
                    store.group_conversation_history,
                    message.chat_id,
                    message.sender_id,
                    None,
                    message.message_id,
                ),
            )
        except sqlite3.Error:
            logger.exception(
                "Could not load classifier context (message_id=%s)",
                message.message_id,
            )
            store.release_message(message.message_id)
            log_total_time(message.message_id, request_started_at)
            return

        started_at = perf_counter()
        try:
            addressed = await gemini.is_group_message_addressed(
                context,
                message.text,
                chat_ref=store.hash_chat_ref(message.chat_id),
            )
        except Exception as exc:
            logger.warning(
                "Group intent classifier failed closed (error_type=%s)",
                type(exc).__name__,
            )
            addressed = False
        logger.info(
            "Classifier time_seconds=%.3f result=%s message_id=%s",
            perf_counter() - started_at,
            "YES" if addressed else "NO",
            message.message_id,
        )
        if not addressed:
            try:
                store.mark_processed(message.message_id)
            except sqlite3.Error:
                logger.exception(
                    "Could not finalize ignored ambiguous message (message_id=%s)",
                    message.message_id,
                )
                store.release_message(message.message_id)
                log_total_time(message.message_id, request_started_at)
                return
            logger.info(
                "Reply decision=IGNORE reason=classifier_no message_id=%s group=True",
                message.message_id,
            )
            log_total_time(message.message_id, request_started_at)
            return

        logger.info(
            "Reply decision=REPLY reason=classifier_yes message_id=%s group=True",
            message.message_id,
        )
        await process_message(message, request_started_at, reply_history)

    @application.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @application.post("/webhooks/whatsapp")
    async def receive_message(
        message: IncomingMessage,
        background_tasks: BackgroundTasks,
        x_webhook_token: str = Header(alias="X-Webhook-Token"),
    ) -> dict[str, str]:
        request_started_at = perf_counter()
        if not hmac.compare_digest(x_webhook_token, config.webhook_token):
            raise HTTPException(status_code=401, detail="Invalid webhook token")

        nonlocal runtime_paused
        decision_started_at = perf_counter()
        bot_jids = {_normalize_jid(jid) for jid in message.bot_jids if jid}
        mentioned_jids = {
            _normalize_jid(jid) for jid in message.mentioned_jids if jid
        }
        sender_ids = list(dict.fromkeys([message.sender_id, *message.sender_ids]))
        normalized_sender_ids = {_normalize_jid(jid) for jid in sender_ids if jid}
        sender_is_bot = bool(normalized_sender_ids & bot_jids)
        sender_is_owner = is_owner(sender_ids, config.owner_numbers)
        if sender_is_bot:
            logger.info(
                "Reply decision=IGNORE reason=bot_sender decision_time_seconds=%.3f "
                "message_id=%s group=%s",
                perf_counter() - decision_started_at,
                message.message_id,
                message.is_group,
            )
            log_total_time(message.message_id, request_started_at)
            return {"status": "ignored"}

        command = parse_command(message.text)
        if command is not None:
            if command.name != "help" and command.name not in KNOWN_COMMANDS:
                if not sender_is_owner:
                    return {"status": "ignored"}
            elif command.name != "help" and not sender_is_owner:
                if not not_owner_reply_throttle.allow(sender_ids, perf_counter()):
                    return {"status": "ignored"}
                await send_command_reply(message.chat_id, NOT_OWNER_TEXT)
                return {"status": "command"}

            result = await execute_command(
                message,
                command.name,
                command.arguments,
            )
            return {"status": result}

        is_mentioned = message.is_mentioned or bool(bot_jids & mentioned_jids)
        if bot_jids:
            mentions_other_user = any(jid not in bot_jids for jid in mentioned_jids)
        else:
            mentions_other_user = bool(mentioned_jids) and not message.is_mentioned
        quoted_participant = _normalize_jid(message.quoted_participant)
        is_reply_to_bot = message.is_reply_to_bot or (
            bool(quoted_participant) and quoted_participant in bot_jids
        )
        replies_to_other_user = bool(message.quoted_message_id) and not is_reply_to_bot

        is_sticker = message.sticker_base64 is not None
        message_text = message.text.strip()
        history_text = message_text or ("[sticker]" if is_sticker else "")
        payload = message.model_dump()
        payload["text"] = history_text
        payload["is_owner"] = sender_is_owner
        inserted = store.save_incoming(payload)
        if not inserted and store.is_processed(message.message_id):
            logger.info(
                "Reply decision=IGNORE reason=duplicate decision_time_seconds=%.3f "
                "message_id=%s group=%s",
                perf_counter() - decision_started_at,
                message.message_id,
                message.is_group,
            )
            log_total_time(message.message_id, request_started_at)
            return {"status": "duplicate"}
        if runtime_paused:
            store.mark_processed(message.message_id)
            logger.info(
                "Reply decision=IGNORE reason=paused message_id=%s group=%s",
                message.message_id,
                message.is_group,
            )
            log_total_time(message.message_id, request_started_at)
            return {"status": "ignored"}

        if is_sticker:
            if message.sticker_mime_type.casefold() != "image/webp":
                store.mark_processed(message.message_id)
                logger.info(
                    "Reply decision=IGNORE reason=unsupported_sticker_type message_id=%s",
                    message.message_id,
                )
                log_total_time(message.message_id, request_started_at)
                return {"status": "ignored"}
            try:
                sticker_bytes = base64.b64decode(
                    message.sticker_base64 or "",
                    validate=True,
                )
            except (binascii.Error, ValueError):
                store.mark_processed(message.message_id)
                logger.info(
                    "Reply decision=IGNORE reason=invalid_sticker_data message_id=%s",
                    message.message_id,
                )
                log_total_time(message.message_id, request_started_at)
                return {"status": "ignored"}
            if not sticker_bytes or len(sticker_bytes) > MAX_STICKER_BYTES:
                store.mark_processed(message.message_id)
                logger.info(
                    "Reply decision=IGNORE reason=sticker_size_limit message_id=%s",
                    message.message_id,
                )
                log_total_time(message.message_id, request_started_at)
                return {"status": "ignored"}

        now = datetime.now(timezone.utc)
        conversation_active = False
        rate_limited = False
        is_active_sender = False
        other_member_spoke_since_reply = False
        group_stopped = False
        if message.is_group:
            active_state_task = asyncio.to_thread(
                store.get_group_active_state,
                message.chat_id,
                config.group_followup_minutes,
                now=now,
                exclude_message_id=message.message_id,
            )
            if config.group_max_replies > 0:
                replies_since = now - timedelta(minutes=config.group_window_minutes)
                active_state, reply_count = await asyncio.gather(
                    active_state_task,
                    asyncio.to_thread(
                        store.count_group_replies_since,
                        message.chat_id,
                        replies_since,
                    ),
                )
                rate_limited = reply_count >= config.group_max_replies
            else:
                active_state = await active_state_task
            active_sender, other_member_spoke_since_reply, group_stopped = active_state
            is_active_sender = active_sender == message.sender_id
        else:
            last_bot_reply_at, last_message_at = await asyncio.gather(
                asyncio.to_thread(store.last_bot_reply_at, message.chat_id),
                asyncio.to_thread(
                    store.last_message_at,
                    message.chat_id,
                    message.message_id,
                ),
            )
            stopped_after_last_reply = (
                last_bot_reply_at is not None
                and await asyncio.to_thread(
                    store.has_stop_phrase_since,
                    message.chat_id,
                    last_bot_reply_at,
                )
            )
            conversation_active = is_conversation_active(
                last_message_at=last_message_at,
                last_bot_reply_at=last_bot_reply_at,
                stopped_after_last_reply=stopped_after_last_reply,
                now=now,
                window_minutes=config.active_conversation_minutes,
            )

        if is_sticker:
            sticker_addressed = (
                (is_mentioned or is_reply_to_bot)
                if message.is_group
                else (
                    conversation_active
                    or is_mentioned
                    or is_reply_to_bot
                )
            )
            if (
                not sticker_addressed
                or mentions_other_user
                or replies_to_other_user
            ):
                store.mark_processed(message.message_id)
                logger.info(
                    "Reply decision=IGNORE reason=sticker_not_addressed message_id=%s group=%s",
                    message.message_id,
                    message.is_group,
                )
                log_total_time(message.message_id, request_started_at)
                return {"status": "ignored"}

        decision = should_reply(
            history_text,
            is_group=message.is_group,
            is_mentioned=is_mentioned,
            is_reply_to_bot=is_reply_to_bot,
            bot_name=config.bot_name,
            conversation_active=conversation_active,
            rate_limited=rate_limited,
            rate_limit_enabled=config.group_max_replies > 0,
            is_active_sender=is_active_sender,
            other_member_spoke_since_reply=other_member_spoke_since_reply,
            group_stopped=group_stopped,
            mentions_other_user=mentions_other_user,
            replies_to_other_user=replies_to_other_user,
            is_filler=is_short_filler(
                history_text,
                config.group_ignored_fillers,
            ),
        )
        logger.info(
            "Reply decision=%s reason=%s message_id=%s group=%s",
            decision.status.value,
            decision.reason,
            message.message_id,
            message.is_group,
        )
        logger.info(
            "Decision time_seconds=%.3f message_id=%s",
            perf_counter() - decision_started_at,
            message.message_id,
        )

        if decision.status is ReplyStatus.IGNORE:
            store.mark_processed(message.message_id)
            log_total_time(message.message_id, request_started_at)
            return {"status": "ignored"}

        if decision.status is ReplyStatus.AMBIGUOUS and not config.group_ai_intent_check:
            store.mark_processed(message.message_id)
            logger.info(
                "Reply decision=IGNORE reason=classifier_disabled message_id=%s group=True",
                message.message_id,
            )
            log_total_time(message.message_id, request_started_at)
            return {"status": "ignored"}

        if not store.claim_message(message.message_id):
            log_total_time(message.message_id, request_started_at)
            return {"status": "processing"}

        if decision.status is ReplyStatus.AMBIGUOUS:
            background_tasks.add_task(
                process_ambiguous_message,
                message,
                request_started_at,
            )
        else:
            background_tasks.add_task(
                process_message,
                message,
                request_started_at,
            )
        return {"status": "accepted"}

    return application


app = create_app()
