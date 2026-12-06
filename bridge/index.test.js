import assert from 'node:assert/strict';
import { test } from 'node:test';

process.env.NODE_ENV = 'test';

const {
  getContactIdentityIds,
  getQuoteOptions,
  getQuotedContactIdentityIds,
  extractQuotedMessage,
} = await import('./index.js');

test('contact identity extraction separates phone JIDs and LIDs', () => {
  assert.deepEqual(
    getContactIdentityIds([
      '1234567:4@s.whatsapp.net',
      '98765@lid',
      'group@g.us',
    ]),
    {
      jid: '1234567@s.whatsapp.net',
      lid: '98765@lid',
    },
  );
});

test('quoted contact identities include group aliases and private chat identity', () => {
  assert.deepEqual(
    getQuotedContactIdentityIds(
      {
        stanzaId: 'quoted-group-message',
        participant: '1234567:4@s.whatsapp.net',
        participantAlt: '98765@lid',
      },
      true,
      'group@g.us',
    ),
    {
      jid: '1234567@s.whatsapp.net',
      lid: '98765@lid',
    },
  );
  assert.deepEqual(
    getQuotedContactIdentityIds(
      { stanzaId: 'quoted-private-message' },
      false,
      '1234567@s.whatsapp.net',
    ),
    {
      jid: '1234567@s.whatsapp.net',
      lid: '',
    },
  );
  assert.deepEqual(
    getQuotedContactIdentityIds(
      { participant: '1234567@s.whatsapp.net' },
      false,
      '1234567@s.whatsapp.net',
    ),
    { jid: '', lid: '' },
  );
});

test('missing or expired quote messages fall back to an unquoted send', () => {
  const cache = new Map([
    ['expired', {
      chatId: 'private-chat',
      message: { key: { id: 'expired' } },
      expiresAt: 10,
    }],
  ]);

  assert.equal(getQuoteOptions(cache, 'missing', 'private-chat', 20), undefined);
  assert.equal(getQuoteOptions(cache, 'expired', 'private-chat', 20), undefined);
  assert.equal(cache.has('expired'), false);
});

test('quoted message is only returned for its original chat', () => {
  const originalMessage = { key: { id: 'message-1' } };
  const cache = new Map([
    ['message-1', {
      chatId: 'private-chat',
      message: originalMessage,
      expiresAt: 100,
    }],
  ]);

  assert.deepEqual(
    getQuoteOptions(cache, 'message-1', 'private-chat', 20),
    { quoted: originalMessage },
  );
  assert.equal(getQuoteOptions(cache, 'message-1', 'other-chat', 20), undefined);
});

test('quoted text and contact identities are extracted from extended text', () => {
  assert.deepEqual(
    extractQuotedMessage({
      key: { remoteJid: 'group@g.us' },
      message: {
        extendedTextMessage: {
          text: 'reply text',
          contextInfo: {
            stanzaId: 'original-1',
            participant: 'alice@s.whatsapp.net',
            quotedMessage: { conversation: 'quoted text' },
          },
        },
      },
    }),
    {
      stanza_id: 'original-1',
      sender_jid: 'alice@s.whatsapp.net',
      text: 'quoted text',
      media_type: 'text',
    },
  );
});

test('quoted image caption is forwarded with image media type', () => {
  assert.deepEqual(
    extractQuotedMessage({
      key: { remoteJid: 'group@g.us' },
      message: {
        imageMessage: {
          contextInfo: {
            stanzaId: 'original-image',
            quotedMessage: { imageMessage: { caption: 'image caption' } },
          },
        },
      },
    }),
    {
      stanza_id: 'original-image',
      text: 'image caption',
      media_type: 'image',
    },
  );
});

test('quoted media without text retains its media type', () => {
  assert.deepEqual(
    extractQuotedMessage({
      key: { remoteJid: 'private-chat@s.whatsapp.net' },
      message: {
        extendedTextMessage: {
          contextInfo: {
            stanzaId: 'original-audio',
            quotedMessage: { audioMessage: { mimetype: 'audio/ogg' } },
          },
        },
      },
    }),
    {
      stanza_id: 'original-audio',
      sender_jid: 'private-chat@s.whatsapp.net',
      text: null,
      media_type: 'audio',
    },
  );
});

test('quoted context is extracted through ephemeral and nested media wrappers', () => {
  assert.deepEqual(
    extractQuotedMessage({
      key: { remoteJid: 'group@g.us' },
      message: {
        ephemeralMessage: {
          message: {
            extendedTextMessage: {
              contextInfo: {
                stanzaId: 'original-wrapped',
                quotedMessage: {
                  documentWithCaptionMessage: {
                    message: {
                      documentMessage: { caption: 'wrapped caption' },
                    },
                  },
                },
              },
            },
          },
        },
      },
    }),
    {
      stanza_id: 'original-wrapped',
      text: 'wrapped caption',
      media_type: 'document',
    },
  );
});

test('quoted text is truncated to one thousand characters', () => {
  const quote = extractQuotedMessage({
    key: { remoteJid: 'group@g.us' },
    message: {
      extendedTextMessage: {
        contextInfo: {
          stanzaId: 'original-long',
          quotedMessage: { conversation: 'x'.repeat(1200) },
        },
      },
    },
  });

  assert.equal(quote.text.length, 1000);
});

test('cached bot messages identify the quoted sender in private chats', () => {
  const quote = extractQuotedMessage(
    {
      key: { remoteJid: 'user@s.whatsapp.net' },
      message: {
        extendedTextMessage: {
          contextInfo: {
            stanzaId: 'bot-message',
            quotedMessage: { conversation: 'Bot response' },
          },
        },
      },
    },
    {
      chatId: 'user@s.whatsapp.net',
      message: {
        key: {
          remoteJid: 'user@s.whatsapp.net',
          id: 'bot-message',
          fromMe: true,
        },
      },
      expiresAt: Date.now() + 1000,
    },
    ['bot@s.whatsapp.net', 'bot-lid@lid'],
  );

  assert.equal(quote.sender_jid, 'bot@s.whatsapp.net');
  assert.equal(quote.sender_lid, 'bot-lid@lid');
});
