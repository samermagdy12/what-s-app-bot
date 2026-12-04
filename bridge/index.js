import express from 'express';
import { timingSafeEqual } from 'node:crypto';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import dotenv from 'dotenv';
import makeWASocket, {
  Browsers,
  DisconnectReason,
  useMultiFileAuthState,
} from '@whiskeysockets/baileys';
import pino from 'pino';
import qrcode from 'qrcode-terminal';

dotenv.config({ path: resolve(dirname(fileURLToPath(import.meta.url)), '../.env') });

const port = Number(process.env.BRIDGE_PORT || 3001);
const apiUrl = process.env.API_URL || 'http://127.0.0.1:8000';
const webhookToken = process.env.WEBHOOK_TOKEN;
const bridgeToken = process.env.BRIDGE_TOKEN;
const authDirectory = process.env.WHATSAPP_AUTH_DIR || 'auth_state';
const logger = pino({ level: process.env.LOG_LEVEL || 'info' });

if (!webhookToken || !bridgeToken) {
  throw new Error('WEBHOOK_TOKEN and BRIDGE_TOKEN must be configured');
}

let socket;
const app = express();
app.use(express.json({ limit: '1mb' }));

function extractText(message) {
  const content = message.message || {};
  return content.conversation
    || content.extendedTextMessage?.text
    || content.imageMessage?.caption
    || content.videoMessage?.caption
    || content.documentMessage?.caption
    || '';
}

function normalizedJid(jid) {
  return jid?.replace(/:\d+@/, '@') || '';
}

async function postInbound(event) {
  for (let attempt = 1; attempt <= 3; attempt += 1) {
    try {
      const response = await fetch(`${apiUrl}/webhooks/whatsapp`, {
        method: 'POST',
        headers: {
          'content-type': 'application/json',
          'X-Webhook-Token': webhookToken,
        },
        body: JSON.stringify(event),
        signal: AbortSignal.timeout(30000),
      });
      if (response.ok) return;
      const error = new Error(`API webhook returned ${response.status}`);
      if ((response.status < 500 && response.status !== 429) || attempt === 3) throw error;
      logger.warn({ attempt, messageId: event.message_id }, 'Webhook failed; retrying');
    } catch (error) {
      if (attempt === 3 || (error instanceof Error && error.message.startsWith('API webhook returned'))) throw error;
      logger.warn({ attempt, messageId: event.message_id }, 'Webhook failed; retrying');
    }
    await new Promise((resolve) => setTimeout(resolve, 500 * attempt));
  }
}

async function connect() {
  const { state, saveCreds } = await useMultiFileAuthState(authDirectory);
  socket = makeWASocket({
    auth: state,
    logger: pino({ level: 'silent' }),
    browser: Browsers.ubuntu('Chrome'),
    printQRInTerminal: false,
  });
  socket.ev.on('creds.update', saveCreds);
  socket.ev.on('connection.update', ({ connection, lastDisconnect, qr }) => {
    if (qr) {
      logger.info('Scan this QR with the dedicated WhatsApp number:');
      qrcode.generate(qr, { small: true });
    }
    if (connection === 'open') logger.info('WhatsApp connected');
    if (connection === 'close') {
      const code = lastDisconnect?.error?.output?.statusCode;
      logger.warn({ code }, 'WhatsApp connection closed');
      if (code !== DisconnectReason.loggedOut) {
        setTimeout(() => connect().catch((error) => logger.error(error)), 3000);
      } else {
        logger.error('WhatsApp session logged out; remove/relink the session manually');
      }
    }
  });
  socket.ev.on('messages.upsert', async ({ messages, type }) => {
    if (type !== 'notify') return;
    for (const message of messages) {
      if (!message.message || message.key.fromMe) continue;
      const chatId = message.key.remoteJid;
      if (!chatId || chatId === 'status@broadcast' || chatId.endsWith('@newsletter')) continue;
      const isGroup = chatId.endsWith('@g.us');
      const text = extractText(message).trim();
      if (!text) continue;

      const botJid = normalizedJid(socket.user?.id);
      const context = message.message.extendedTextMessage?.contextInfo
        || message.message.imageMessage?.contextInfo
        || message.message.videoMessage?.contextInfo
        || {};
      const mentions = (context.mentionedJid || []).map(normalizedJid);
      const isMentioned = botJid !== '' && mentions.includes(botJid);
      const quotedParticipant = normalizedJid(context.participant);
      const isReplyToBot = Boolean(context.stanzaId && quotedParticipant === botJid);
      const event = {
        message_id: message.key.id,
        chat_id: chatId,
        sender_id: message.key.participant || chatId,
        sender_name: message.pushName || '',
        text,
        is_group: isGroup,
        is_mentioned: isMentioned,
        is_reply_to_bot: isReplyToBot,
      };
      try {
        await postInbound(event);
      } catch (error) {
        logger.error({ error, messageId: event.message_id }, 'Could not deliver inbound message');
      }
    }
  });
}

app.post('/send', async (request, response) => {
  const token = request.get('X-Bridge-Token') || '';
  const provided = Buffer.from(token);
  const expected = Buffer.from(bridgeToken);
  if (provided.length !== expected.length || !timingSafeEqual(provided, expected)) {
    return response.status(401).json({ error: 'Invalid bridge token' });
  }
  const { chat_id: chatId, text } = request.body || {};
  if (typeof chatId !== 'string' || typeof text !== 'string' || !chatId || !text) {
    return response.status(400).json({ error: 'chat_id and text are required' });
  }
  if (!socket?.user) {
    return response.status(503).json({ error: 'WhatsApp is not connected' });
  }
  try {
    await socket.sendMessage(chatId, { text });
    return response.json({ status: 'sent' });
  } catch (error) {
    logger.error({ error, chatId }, 'WhatsApp send failed');
    return response.status(502).json({ error: 'WhatsApp send failed' });
  }
});

app.listen(port, '127.0.0.1', () => logger.info({ port }, 'Bridge API listening'));
connect().catch((error) => {
  logger.error(error, 'Could not start WhatsApp connection');
  process.exitCode = 1;
});
