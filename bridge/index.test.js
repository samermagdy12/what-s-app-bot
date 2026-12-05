import assert from 'node:assert/strict';
import { test } from 'node:test';

process.env.NODE_ENV = 'test';

const { getQuoteOptions } = await import('./index.js');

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
