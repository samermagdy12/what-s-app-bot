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
  main.py         FastAPI health check and authenticated webhook
  models.py       Incoming event validation
bridge/
  index.js        Baileys QR login, inbound relay, and outbound delivery
tests/
  test_*.py       Policy, SQLite, Gemini, and webhook tests
```

## Requirements and setup

- Python 3.11+
- Node.js 18+ (for built-in `fetch`)
- A Gemini API key
- A new/dedicated WhatsApp number, logged into WhatsApp on a phone

From the project directory in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
Copy-Item .env.example .env
```

Edit `.env`: set `GEMINI_API_KEY`, `WEBHOOK_TOKEN`, and `BRIDGE_TOKEN` to
private values (use different random values for the two tokens). Do not commit
`.env`. The same webhook and bridge tokens must be available to both processes.

Install the JavaScript connector:

```powershell
Set-Location bridge
npm.cmd install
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

- In private chats, it responds to questions, direct requests, explicit bot
  addresses, and replies/mentions. Plain statements are stored but do not
  trigger a response.
- In groups, it responds only when WhatsApp identifies a bot mention or a reply
  to the bot. It does not answer every group message.
- Conversation history is held in SQLite. Group JIDs and private-chat JIDs are
  queried independently; group history is never mixed with private history.
- The personality prompt asks Gemini to use natural Egyptian colloquial
  Arabic, understand humor/sarcasm in context, and stay consistent. LLM
  interpretation cannot guarantee perfect sarcasm detection.
- If Gemini or WhatsApp delivery fails, the webhook reports an error and leaves
  the inbound message retryable. The bridge logs delivery failures; monitor
  logs and verify the link remains active.

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Tests cover deterministic reply decisions, SQLite isolation/retry context, a
mocked Gemini request, and the authenticated webhook. A live Gemini request
and WhatsApp account link require credentials and are not exercised.
