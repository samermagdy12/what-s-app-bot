import assert from 'node:assert/strict';
import { test } from 'node:test';

process.env.NODE_ENV = 'test';

const {
  getContactIdentityIds,
  getQuoteOptions,
  getQuotedContactIdentityIds,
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
