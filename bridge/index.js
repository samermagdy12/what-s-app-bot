import express from 'express';
import { timingSafeEqual } from 'node:crypto';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import dotenv from 'dotenv';
import makeWASocket, {
  Browsers,
  DisconnectReason,
  downloadMediaMessage,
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
const MAX_STICKER_BYTES = 300 * 1024;
const RECENT_MESSAGE_LIMIT = 500;
const RECENT_MESSAGE_TTL_MS = 30 * 60 * 1000;
const PRESENCE_REFRESH_MS = 8 * 1000;
const PRESENCE_TIMEOUT_MS = 30 * 1000;
const mediaLogger = pino({ level: 'silent' });

if (process.env.NODE_ENV !== 'test' && (!webhookToken || !bridgeToken)) {
  throw new Error('WEBHOOK_TOKEN and BRIDGE_TOKEN must be configured');
}

let socket;
let reconnectAttempts = 0;
const app = express();
app.use(express.json({ limit: '1mb' }));
const recentMessages = new Map();
const activePresence = new Map();

export function getQuoteOptions(cache, messageId, chatId, now = Date.now()) {
  if (!messageId) return undefined;
  const cached = cache.get(messageId);
  if (!cached) return undefined;
  if (cached.expiresAt <= now || cached.chatId !== chatId) {
    if (cached.expiresAt <= now) cache.delete(messageId);
    return undefined;
  }
  return { quoted: cached.message };
}

function rememberMessageForQuote(message) {
  const messageId = message.key?.id;
  if (!messageId) return;
  const now = Date.now();
  for (const [cachedId, cached] of recentMessages) {
    if (cached.expiresAt <= now) recentMessages.delete(cachedId);
  }

  const key = {
    remoteJid: message.key.remoteJid,
    id: message.key.id,
    fromMe: message.key.fromMe,
    ...(message.key.participant ? { participant: message.key.participant } : {}),
    ...(message.key.remoteJidAlt ? { remoteJidAlt: message.key.remoteJidAlt } : {}),
    ...(message.key.participantAlt ? { participantAlt: message.key.participantAlt } : {}),
  };
  const quoteMessage = {
    key,
    message: message.message,
    ...(message.messageTimestamp !== undefined
      ? { messageTimestamp: message.messageTimestamp }
      : {}),
    ...(message.pushName ? { pushName: message.pushName } : {}),
  };
  recentMessages.delete(messageId);
  recentMessages.set(messageId, {
    chatId: message.key.remoteJid,
    message: quoteMessage,
    expiresAt: now + RECENT_MESSAGE_TTL_MS,
  });
  while (recentMessages.size > RECENT_MESSAGE_LIMIT) {
    recentMessages.delete(recentMessages.keys().next().value);
  }
}

function isAuthorized(request) {
  const provided = Buffer.from(request.get('X-Bridge-Token') || '');
  const expected = Buffer.from(bridgeToken || '');
  return provided.length === expected.length && timingSafeEqual(provided, expected);
}

function clearPresenceTimers(chatId) {
  const current = activePresence.get(chatId);
  if (!current) return false;
  clearInterval(current.interval);
  clearTimeout(current.timeout);
  activePresence.delete(chatId);
  return true;
}

async function stopPresence(chatId, force = false) {
  const wasActive = clearPresenceTimers(chatId);
  if (socket?.user && (force || wasActive)) {
    await socket.sendPresenceUpdate('paused', chatId);
  }
}

function logPresenceFailure(error, message) {
  logger.warn(
    { errorType: error instanceof Error ? error.name : 'Error' },
    message,
  );
}

async function startPresence(chatId) {
  clearPresenceTimers(chatId);
  const state = {};
  activePresence.set(chatId, state);
  state.interval = setInterval(() => {
    if (activePresence.get(chatId) !== state || !socket?.user) return;
    socket.sendPresenceUpdate('composing', chatId).catch((error) => {
      logPresenceFailure(error, 'Typing presence refresh failed');
    });
  }, PRESENCE_REFRESH_MS);
  state.timeout = setTimeout(() => {
    stopPresence(chatId).catch((error) => {
      logPresenceFailure(error, 'Typing presence timeout cleanup failed');
    });
  }, PRESENCE_TIMEOUT_MS);
  try {
    await socket.sendPresenceUpdate('composing', chatId);
  } catch (error) {
    await stopPresence(chatId).catch((stopError) => {
      logPresenceFailure(stopError, 'Typing presence cleanup failed');
    });
    throw error;
  }
}

function extractText(message) {
  return getText(unwrapMessageContent(message?.message || message));
}

function normalizedJid(jid) {
  return jid?.replace(/:\d+@/, '@') || '';
}

export function getContactIdentityIds(identifiers) {
  const normalized = [...new Set(identifiers.map(normalizedJid).filter(Boolean))]
    .map((identifier) => identifier.toLowerCase());
  return {
    jid: normalized.find((identifier) => /@(s\.whatsapp\.net|c\.us)$/.test(identifier)) || '',
    lid: normalized.find((identifier) => /@lid$/.test(identifier)) || '',
  };
}

export function getQuotedContactIdentityIds(context, isGroup, chatId) {
  if (!context.stanzaId && !context.quotedMessage) return { jid: '', lid: '' };
  return getContactIdentityIds([
    context.participant,
    context.participantAlt,
    ...(!isGroup
      ? [context.remoteJid, context.remoteJidAlt, chatId]
      : []),
  ]);
}

export function unwrapMessageContent(content) {
  let current = content || {};
  for (let depth = 0; depth < 10; depth += 1) {
    const wrapped = current.ephemeralMessage?.message
      || current.viewOnceMessage?.message
      || current.viewOnceMessageV2?.message
      || current.viewOnceMessageV2Extension?.message
      || current.documentWithCaptionMessage?.message;
    if (!wrapped) return current;
    current = wrapped;
  }
  return current;
}

function getContextInfo(content) {
  const messageContent = unwrapMessageContent(content);
  const containers = [
    messageContent.extendedTextMessage,
    messageContent.imageMessage,
    messageContent.videoMessage,
    messageContent.documentMessage,
    messageContent.audioMessage,
    messageContent.stickerMessage,
  ];
  return containers.find((container) => container?.contextInfo)?.contextInfo || {};
}

function getText(content) {
  return content.conversation
    || content.extendedTextMessage?.text
    || content.imageMessage?.caption
    || content.videoMessage?.caption
    || content.documentMessage?.caption
    || '';
}

function quotedContentDetails(content) {
  const messageContent = unwrapMessageContent(content);
  let mediaType = 'other';
  if (messageContent.imageMessage) mediaType = 'image';
  else if (messageContent.videoMessage) mediaType = 'video';
  else if (messageContent.audioMessage) mediaType = 'audio';
  else if (messageContent.stickerMessage) mediaType = 'sticker';
  else if (messageContent.documentMessage) mediaType = 'document';
  else if (messageContent.conversation || messageContent.extendedTextMessage?.text) {
    mediaType = 'text';
  }
  const text = getText(messageContent);
  return {
    text: typeof text === 'string' && text.length > 0
      ? text.slice(0, 1000)
      : null,
    media_type: mediaType,
  };
}

export function extractQuotedMessage(message, cachedQuote = null, botIdentifiers = []) {
  const content = unwrapMessageContent(message?.message || message);
  const context = getContextInfo(content);
  const quotedContent = context.quotedMessage;
  if (!quotedContent) return null;

  let identities = getQuotedContactIdentityIds(
    context,
    Boolean(message?.key?.remoteJid?.endsWith('@g.us')),
    message?.key?.remoteJid || '',
  );
  const cachedMessage = cachedQuote?.message;
  if (
    cachedMessage?.key
    && cachedQuote.chatId === message?.key?.remoteJid
    && cachedQuote.expiresAt > Date.now()
  ) {
    identities = cachedMessage.key.fromMe
      ? getContactIdentityIds(botIdentifiers)
      : getContactIdentityIds([
        cachedMessage.key.participant,
        cachedMessage.key.participantAlt,
        cachedMessage.key.remoteJid,
        cachedMessage.key.remoteJidAlt,
      ].filter(Boolean));
  }
  const details = quotedContentDetails(quotedContent);
  const username = [
    context.username,
    context.quotedUsername,
    quotedContent.username,
    quotedContent.pushName,
    cachedMessage?.pushName,
  ].find((value) => typeof value === 'string' && value.trim());
  return {
    stanza_id: context.stanzaId || '',
    ...(identities.jid ? { sender_jid: identities.jid } : {}),
    ...(identities.lid ? { sender_lid: identities.lid } : {}),
    ...(username ? { username: username.trim().slice(0, 128) } : {}),
    ...details,
  };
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
  });
  socket.ev.on('creds.update', saveCreds);
  socket.ev.on('connection.update', ({ connection, lastDisconnect, qr }) => {
    if (qr) {
      logger.info('Scan this QR with the dedicated WhatsApp number:');
      qrcode.generate(qr, { small: true });
    }
    if (connection === 'open') {
      reconnectAttempts = 0;
      logger.info('WhatsApp connected');
    }
    if (connection === 'close') {
      const disconnectError = lastDisconnect?.error;
      const code = disconnectError?.output?.statusCode;
      logger.warn(
        { code, errorType: disconnectError?.name },
        'WhatsApp connection closed',
      );
      if (code !== DisconnectReason.loggedOut) {
        const delay = Math.min(3000 * (2 ** reconnectAttempts), 60000);
        reconnectAttempts += 1;
        logger.info({ delay }, 'Retrying WhatsApp connection');
        setTimeout(() => connect().catch((error) => logger.error(error)), delay);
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
      const messageContent = unwrapMessageContent(message.message);
      const text = extractText(messageContent).trim();
      const stickerMessage = messageContent.stickerMessage;
      const context = getContextInfo(messageContent);
      const botJids = new Set(
        [socket.user?.id, socket.user?.lid, socket.user?.phoneNumber]
          .map(normalizedJid)
          .filter(Boolean),
      );
      const cachedQuote = context.stanzaId
        ? recentMessages.get(context.stanzaId)
        : null;
      const quoted = extractQuotedMessage(
        message,
        cachedQuote,
        [...botJids],
      );
      if (!text && !stickerMessage && !quoted) continue;

      const mentions = (context.mentionedJid || []).map(normalizedJid);
      const isMentioned = mentions.some((jid) => botJids.has(jid));
      const quotedParticipant = normalizedJid(context.participant);
      const isReplyToBot = Boolean(context.stanzaId && botJids.has(quotedParticipant));
      if (stickerMessage && isGroup && !isMentioned && !isReplyToBot) {
        logger.info(
          { messageId: message.key.id },
          'Unaddressed group sticker skipped',
        );
        continue;
      }

      let stickerBase64;
      if (stickerMessage) {
        const announcedLength = Number(stickerMessage.fileLength);
        if (Number.isFinite(announcedLength) && announcedLength > MAX_STICKER_BYTES) {
          logger.info(
            { messageId: message.key.id },
            'Oversize sticker skipped',
          );
          continue;
        }
        try {
          const downloaded = await downloadMediaMessage(
            message,
            'buffer',
            {},
            {
              logger: mediaLogger,
              reuploadRequest: socket.updateMediaMessage,
            },
          );
          const stickerBuffer = Buffer.from(downloaded);
          if (!stickerBuffer.length || stickerBuffer.length > MAX_STICKER_BYTES) {
            logger.info(
              { messageId: message.key.id },
              'Sticker skipped after size check',
            );
            continue;
          }
          stickerBase64 = stickerBuffer.toString('base64');
        } catch (error) {
          logger.warn(
            {
              messageId: message.key.id,
              errorType: error instanceof Error ? error.name : 'Error',
            },
            'Sticker download failed',
          );
          continue;
        }
      }

      const senderIds = [
        message.key.participant,
        message.key.participantAlt,
        message.key.remoteJid,
        message.key.remoteJidAlt,
      ]
        .map(normalizedJid)
        .filter(Boolean);
      const senderContactIds = getContactIdentityIds(senderIds);
      const quotedContactIds = getQuotedContactIdentityIds(
        context,
        isGroup,
        chatId,
      );
      const event = {
        message_id: message.key.id,
        chat_id: chatId,
        sender_id: message.key.participant || chatId,
        sender_ids: [...new Set(senderIds)],
        sender_name: message.pushName || '',
        sender_jid: senderContactIds.jid,
        sender_lid: senderContactIds.lid,
        text,
        is_group: isGroup,
        is_mentioned: isMentioned,
        is_reply_to_bot: isReplyToBot,
        mentioned_jids: mentions,
        bot_jids: [...botJids],
        quoted_participant: quotedParticipant,
        quoted_sender_jid: quotedContactIds.jid,
        quoted_sender_lid: quotedContactIds.lid,
        quoted_message_id: context.stanzaId || '',
        ...(quoted ? { quoted } : {}),
        ...(stickerBase64
          ? {
              sticker_base64: stickerBase64,
              sticker_mime_type: 'image/webp',
              sticker_is_animated: Boolean(stickerMessage.isAnimated),
            }
          : {}),
      };
      rememberMessageForQuote(message);
      try {
        await postInbound(event);
      } catch (error) {
        logger.error(
          {
            errorType: error instanceof Error ? error.name : 'Error',
            messageId: event.message_id,
          },
          'Could not deliver inbound message',
        );
      }
    }
  });
}

app.post('/send', async (request, response) => {
  if (!isAuthorized(request)) {
    return response.status(401).json({ error: 'Invalid bridge token' });
  }
  const {
    chat_id: chatId,
    text,
    reply_to_message_id: replyToMessageId,
  } = request.body || {};
  if (typeof chatId !== 'string' || typeof text !== 'string' || !chatId || !text) {
    return response.status(400).json({ error: 'chat_id and text are required' });
  }
  if (!socket?.user) {
    return response.status(503).json({ error: 'WhatsApp is not connected' });
  }
  try {
    const options = getQuoteOptions(
      recentMessages,
      replyToMessageId,
      chatId,
    );
    const sentMessage = await socket.sendMessage(
      chatId,
      { text },
      options,
    );
    if (sentMessage?.key?.id) rememberMessageForQuote(sentMessage);
    return response.json({ status: 'sent' });
  } catch (error) {
    logger.error(
      { errorType: error instanceof Error ? error.name : 'Error' },
      'WhatsApp send failed',
    );
    return response.status(502).json({ error: 'WhatsApp send failed' });
  } finally {
    try {
      await stopPresence(chatId);
    } catch (error) {
      logPresenceFailure(error, 'Could not stop typing after sending');
    }
  }
});

app.post('/presence/start', async (request, response) => {
  if (!isAuthorized(request)) {
    return response.status(401).json({ error: 'Invalid bridge token' });
  }
  const { chat_id: chatId } = request.body || {};
  if (typeof chatId !== 'string' || !chatId) {
    return response.status(400).json({ error: 'chat_id is required' });
  }
  if (!socket?.user) {
    return response.status(503).json({ error: 'WhatsApp is not connected' });
  }
  try {
    await startPresence(chatId);
    return response.json({ status: 'started' });
  } catch (error) {
    logPresenceFailure(error, 'Could not start typing presence');
    return response.status(502).json({ error: 'Presence update failed' });
  }
});

app.post('/presence/stop', async (request, response) => {
  if (!isAuthorized(request)) {
    return response.status(401).json({ error: 'Invalid bridge token' });
  }
  const { chat_id: chatId } = request.body || {};
  if (typeof chatId !== 'string' || !chatId) {
    return response.status(400).json({ error: 'chat_id is required' });
  }
  if (!socket?.user) {
    return response.status(503).json({ error: 'WhatsApp is not connected' });
  }
  try {
    await stopPresence(chatId, true);
    return response.json({ status: 'stopped' });
  } catch (error) {
    logPresenceFailure(error, 'Could not stop typing presence');
    return response.status(502).json({ error: 'Presence update failed' });
  }
});

if (process.env.NODE_ENV !== 'test') {
  app.listen(port, '127.0.0.1', () => logger.info({ port }, 'Bridge API listening'));
  connect().catch((error) => {
    logger.error(
      { errorType: error instanceof Error ? error.name : 'Error' },
      'Could not start WhatsApp connection',
    );
    process.exitCode = 1;
  });
}
