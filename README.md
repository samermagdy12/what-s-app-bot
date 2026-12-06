# Egyptian Arabic WhatsApp Bot

Python/FastAPI handles reply policy, Gemini, and SQLite memory. A separate
Node.js Baileys process links to WhatsApp and relays messages to the API.

## Important WhatsApp limitations

The Baileys connector is an **unofficial WhatsApp Web integration**, not a
Meta-supported API. WhatsApp can change its protocol, disconnect linked
sessions, or restrict/ban the number. Use a dedicated number, understand the
risk, and do not use this for spam or unsolicited messaging. Keep the bot
visible and obtain group members' consent before storing their messages.

Meta's official Groups API is a separate option for eligible Official Business
Accounts. Meta's current documentation says Groups API groups have a maximum of
8 participants and are invite-only; it does not make arbitrary existing groups
available to every number. This implementation uses Baileys for existing
groups, and that capability remains unofficial and unsupported by Meta.

## Structure

```text
app/
  config.py       Environment configuration
  database.py     SQLite history, isolated by chat ID and group/private flag
  policy.py       Smart reply rules
  gemini.py       Gemini generateContent client and Egyptian Arabic persona
  bridge.py       Python-to-Node message delivery
  commands.py     Pure command parsing and owner-number matching
  main.py         FastAPI health check, commands, and authenticated webhook
  models.py       Incoming event validation
bridge/
  index.js        Baileys QR login, inbound relay, and outbound delivery
tests/
  test_*.py       Policy, SQLite, Gemini, and webhook tests
```

## Requirements and setup

- Python 3.11+
- Node.js 20+ (required by the current Baileys release)
- A Gemini API key
- A new/dedicated WhatsApp number, logged into WhatsApp on a phone

From the project directory in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
Copy-Item .env.example .env
```

Edit `.env`: set `GEMINI_API_KEY`, `WEBHOOK_TOKEN`, and `BRIDGE_TOKEN` to
private values (use different random values for the two tokens), and set
`OWNER_NUMBERS` to the owner's phone number in country-code format. Multiple
owners can be comma-separated. Do not commit `.env`. The same webhook and
bridge tokens must be available to both processes.
Set `ALLOW_WHOAMI=true` temporarily to enable `/whoami` in private chats. It
returns the sender's phone-number JID and LID JID when available; disable the
flag again after collecting the identifiers. The command does not log them.
`GEMINI_TIMEOUT_SECONDS` controls the Gemini response-read timeout and defaults
to 60 seconds. `GEMINI_THINKING_BUDGET` is optional; a budget is rejected for
Gemini 3.x and deprecated Gemini 2.5 aliases because Google documents
`thinking_level` for those models or their routed replacements.
`ENABLE_TYPING_INDICATOR` controls typing presence (default `true`).
`QUOTE_REPLIES` accepts `groups`, `all` (default), or `off`; private-chat
quotes in `all` mode are used only when there is newer activity or a gap in
the conversation.
To list models enabled for your Gemini API key, run this from the project root:

```powershell
.\.venv\Scripts\python.exe scripts\list_models.py
```

Choose a printed model name for `GEMINI_MODEL` in `.env`, without a `models/`
prefix. Restart the API after changing `.env`.

Install the JavaScript connector:

```powershell
Set-Location bridge
npm.cmd ci
Set-Location ..
```

Start the API in one terminal:

```powershell
.\.venv\Scripts\python.exe -m app
```

Start the connector in another terminal:

```powershell
Set-Location bridge
npm.cmd start
```

Scan the QR code using the dedicated WhatsApp account's **Linked devices**
screen. Baileys stores linked-session credentials in `bridge/auth_state` (or
`WHATSAPP_AUTH_DIR`); protect that folder and never share it. The bridge only
binds its send API to localhost by default.

For a remote deployment, keep the bridge/API on a private network or behind
TLS and firewall rules; do not expose the send endpoint publicly. The inbound
endpoint requires `X-Webhook-Token`, while the local send endpoint requires
`X-Bridge-Token`.

## Behavior and memory

- In private chats, questions, direct requests, bot addresses, mentions, and
  replies to the bot start a conversation window (`ACTIVE_CONVERSATION_MINUTES`,
  default 10). Every non-empty message is answered while the window is active;
  activity is read from SQLite so it survives restarts. Stop phrases such as
  `اسكت`, `كفاية`, and `stop` close the window until the next explicit trigger.
- Owner stop phrases mute that chat without a reply; while muted, only an
  owner's bot-name mention, real mention, reply to the bot, or owner command is
  processed. `/mute [minutes]`, `/unmute`, and `/muted` manage persistent mute
  state. `MUTE_DEFAULT_MINUTES=0` means owner stop phrases mute indefinitely;
  Arabic/English duration phrases can set a temporary mute.
- In groups, bot mentions, replies to the bot, the configured bot name, and
  owner messages are always considered. After it replies, the group stays
  active for `ACTIVE_WINDOW_SECONDS` (default 180), so each new message in that
  window is considered. Outside the window, unsolicited replies require at
  least `AUTO_REPLY_MIN_MESSAGE_CHARS` (default 15) of text, an enabled
  per-group `/autoreply` setting, the global `/intent` gate, a passed cooldown,
  available hourly reply capacity, and a successful `AUTO_REPLY_PROBABILITY`
  (default 0.25) draw.
  Stickers, emoji-only messages, and link-only messages are not unsolicited
  candidates. The owner can use `/autoreply on|off` in a group; its setting is
  persisted per group and shown by `/status` and `/usage`. Unsolicited prompts
  include the latest `AUTO_REPLY_HISTORY_LIMIT` (default 10) group messages.
  The reply model can return exactly `SKIP` to stay silent. Group history for
  other replies remains scoped to the current sender and bot replies, selected
  by `GROUP_HISTORY_TOKEN_BUDGET` (default 4000 estimated tokens). Private
  history uses
  `HISTORY_TOKEN_BUDGET` (default 6000 estimated tokens). The estimate is one
  token per three characters, plus small per-message overhead. Group reply rate
  limiting is off by default. Set `GROUP_MAX_REPLIES` to a positive number to
  cap replies per `GROUP_WINDOW_MINUTES` sliding window; `0` or an empty value
  disables the limit.
  The bridge filters messages sent by the bot itself before forwarding inbound
  events.
- Outgoing replies have punctuation normalized: sentence-ending periods become
  line breaks, repeated question/exclamation marks are reduced, and one final
  question or exclamation mark is stripped with probability
  `PUNCT_STRIP_PROBABILITY` (default 0.7). Code blocks, URLs, and quoted text
  are preserved.
- Conversation history is held in SQLite. Group JIDs and private-chat JIDs are
  queried independently; group history is never mixed with private history.
- Older messages are compacted into a per-chat rolling summary after
  `SUMMARY_TRIGGER_MESSAGES` older messages (default 20). Durable facts are
  extracted every `FACT_EXTRACT_EVERY_N_MESSAGES` user messages (default 15),
  with a maximum of 40 saved facts. Both jobs run after replies and keep chat
  data isolated. Extraction prompts exclude credentials, payment-card and ID
  numbers, health details, and information the speaker asked not to remember.
  Use `/memory`, `/remember <text>`, and `/forget [fact number]` in the relevant
  private chat or group to inspect or manage its memory; these commands are
  owner-only.
- Owner-managed contacts are stored in SQLite and matched by the sender's phone
  JID and LID. Reply to a person's message with `/name <name>`, or use
  `/name <phone_number> <name>` to add them directly. Saved names label that
  person's current and historical messages sent to Gemini. `/contacts` shows
  only the last four phone-number digits, and `/forget <name>` removes a saved
  contact. Contact names are sanitized and treated only as untrusted labels.
- Slash commands are handled before reply policy/model generation. Non-owners
  can use only `/help`; owner commands include `/model`, `/models`, `/usage`,
  `/status`, `/autoreply`, `/intent`, `/name`, `/contacts`, `/forget`,
  `/mute`, `/unmute`, `/muted`, `/pause`, and `/resume`.
  Current model, intent-check,
  and pause settings persist in SQLite. Gemini usage rows store a one-way
  truncated hash of each chat identifier rather than the identifier itself.
  `/help` displays the full command list to everyone. Other known commands get
  a rate-limited owner-only notice; unknown commands from non-owners are ignored.
  Contact commands from non-owners are silently ignored.
  Command responses are in English.
- Sticker messages are downloaded only when a group mention/reply makes them
  eligible, then capped at 300 KiB and sent as inline `image/webp` data. Only a
  `[sticker]` placeholder is saved in conversation history. Gemini's image docs
  list WebP support but do not specify animated-WebP frame handling, so animated
  stickers are treated as image input and their animation is not guaranteed to
  be interpreted.
- The personality prompt asks Gemini to use natural Egyptian colloquial
  Arabic, understand humor/sarcasm in context, and stay consistent. LLM
  interpretation cannot guarantee perfect sarcasm detection.
- The webhook stores each message and returns `accepted` before background
  generation and delivery. A processing claim prevents concurrent webhook
  retries from generating duplicate replies. A generation failure releases the
  claim so a later retry can try again. After generation succeeds, the message
  is marked processed before delivery to prevent duplicate sends; a delivery
  failure is logged and is not automatically retried.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
node --test bridge/index.test.js
```

Tests cover reply policy and stop phrases, active-window expiry, SQLite
conversation isolation and activity queries, mocked Gemini requests, and
authenticated webhook retries. A live Gemini request and WhatsApp account link
require credentials and are not exercised.

## Configuration

All configuration is read from `.env`; copy `.env.example` first. Values below
are placeholders only. For two independent long random tokens in PowerShell:

```powershell
[Convert]::ToBase64String((1..48 | ForEach-Object { Get-Random -Maximum 256 }))
```

| Variable | Purpose | Example / default |
| --- | --- | --- |
| `GEMINI_API_KEY` | Gemini API credential | `your-gemini-api-key` |
| `GEMINI_MODEL` | Gemini model name | `gemini-3.5-flash-lite` |
| `GEMINI_TIMEOUT_SECONDS` | Gemini HTTP timeout | `60` |
| `GEMINI_THINKING_BUDGET` | Optional model thinking budget | blank |
| `BOT_NAME` | Name used to address the bot | `your-bot-name` |
| `OWNER_NUMBERS` | Comma-separated owners in country-code format | `201234567890` |
| `ALLOW_WHOAMI` | Temporarily allow `/whoami` | `false` |
| `ENABLE_TYPING_INDICATOR` | Send typing presence while replying | `true` |
| `QUOTE_REPLIES` | Quote mode: `groups`, `all`, or `off` | `all` |
| `MAX_RESPONSE_CHARS` | Maximum reply length | `1800` |
| `ACTIVE_CONVERSATION_MINUTES` | Private-chat active window | `10` |
| `GROUP_MAX_REPLIES` | Group rate-limit count; `0` disables it | `0` |
| `GROUP_WINDOW_MINUTES` | Group rate-limit window | `10` |
| `ACTIVE_WINDOW_SECONDS` | Group-wide active window after a bot reply | `180` |
| `GROUP_COOLDOWN_SECONDS` | Minimum time after the last group bot reply before a random jump-in | `120` |
| `AUTO_REPLY_WINDOW_SECONDS` | Rolling window for unsolicited reply counts | `3600` |
| `AUTO_REPLY_MIN_MESSAGE_CHARS` | Minimum text length for unsolicited candidates | `15` |
| `AUTO_REPLY_HISTORY_LIMIT` | Recent group messages included for unsolicited replies | `10` |
| `MAX_AUTO_REPLIES_PER_HOUR` | Maximum unsolicited replies per group per rolling hour | `6` |
| `AUTO_REPLY_PROBABILITY` | Probability of considering an otherwise eligible unsolicited message | `0.25` |
| `PUNCT_STRIP_PROBABILITY` | Probability of removing one final `!`, `?`, or `؟` | `0.7` |
| `MUTE_DEFAULT_MINUTES` | Default duration for owner stop-phrase mutes; `0` is indefinite | `0` |
| `GROUP_AI_INTENT_CHECK` | Global gate for unsolicited group replies | `true` |
| `HISTORY_TOKEN_BUDGET` | Private recent-history token estimate budget | `6000` |
| `GROUP_HISTORY_TOKEN_BUDGET` | Group recent-history token estimate budget | `4000` |
| `SUMMARY_TRIGGER_MESSAGES` | Older messages before rolling summary | `20` |
| `SUMMARY_MODEL` | Model used for summary and fact updates | `gemini-3.5-flash-lite` |
| `FACT_EXTRACT_EVERY_N_MESSAGES` | User-message interval for fact updates | `15` |
| `GROUP_IGNORED_FILLERS` | Comma-separated group filler words | `ok,okay` |
| `HOST`, `PORT` | FastAPI bind address and port | `127.0.0.1`, `8000` |
| `DATABASE_PATH` | Relative SQLite database path | `data/whatsapp_bot.db` |
| `WEBHOOK_TOKEN` | Bridge-to-API token | generate a unique random value |
| `BRIDGE_TOKEN` | API-to-bridge token | generate a different random value |
| `API_URL`, `BRIDGE_URL`, `BRIDGE_PORT` | Local API/bridge addresses and port | localhost defaults |
| `WHATSAPP_AUTH_DIR` | WhatsApp linked-session directory | `auth_state` |
| `LOG_LEVEL` | Bridge log level | `info` |
| `NODE_ENV` | Bridge runtime environment | `development` |

## Security

Never commit `.env`, `auth_state`, SQLite files, or credential/token JSON.
They are ignored by Git. If any credential is leaked, rotate the Gemini API key,
`WEBHOOK_TOKEN`, and `BRIDGE_TOKEN`; if WhatsApp session files were exposed,
delete the exposed `auth_state` directory and link WhatsApp again.

## Troubleshooting

- If the bridge logs `WhatsApp connection closed` with code `405`, the local
  bridge API is running, but WhatsApp is closing the Baileys connection. Check
  that Node.js is 20 or newer and install the current Baileys dependency:

  ```powershell
  Set-Location bridge
  npm.cmd install
  npm.cmd list @whiskeysockets/baileys --depth=0
  npm.cmd start
  ```

  Stop the old bridge with `Ctrl+C` before installing. The expected Baileys
  version is 7.0.2 or newer within major version 7. The bridge logs the
  disconnect reason to help diagnose any remaining failures. Do not share the
  `auth_state` folder or its files when asking for help.
- A previously linked session is reused and normally will not show a new QR.
  Only remove `bridge/auth_state` if you intentionally want to unlink that
  local session and pair again.
