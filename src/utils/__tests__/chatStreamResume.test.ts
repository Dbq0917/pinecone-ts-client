import { Readable } from 'stream';
import { ChatStream } from '../../assistant/chatStream';
import { InMemoryCheckpointStore } from '../checkpoint';

type Chunk = Record<string, unknown> & {
  fragmentId?: string;
  delta?: { content?: string };
};

const lines = (chunks: Array<Record<string, unknown>>) =>
  chunks.map((chunk) => `data: ${JSON.stringify(chunk)}\n`);

const source = (chunks: Array<Record<string, unknown>>) =>
  Readable.from(lines(chunks));

const collect = async <T>(
  stream: ChatStream<T>,
  limit?: number,
): Promise<T[]> => {
  const seen: T[] = [];
  for await (const chunk of stream) {
    seen.push(chunk);
    if (limit !== undefined && seen.length >= limit) {
      break;
    }
  }
  return seen;
};

const chunk = (id: string, fragmentId: string, content: string) => ({
  id,
  type: 'content_chunk',
  fragment_id: fragmentId,
  delta: { content },
});

describe('ChatStream durable resume', () => {
  test('a replay of the same request skips the delivered prefix', async () => {
    const store = new InMemoryCheckpointStore();
    const chunks = [
      chunk('response-1', 'fragment-1', 'Hello'),
      chunk('response-1', 'fragment-2', ' there'),
      chunk('response-1', 'fragment-3', '!'),
    ];
    const options = {
      conversationId: 'thread-1',
      requestFingerprint: 'request-1',
      store,
    };

    const first = await collect(
      new ChatStream<Chunk>(source(chunks), options),
      2,
    );
    expect(first.map((item) => item.fragmentId)).toEqual([
      'fragment-1',
      'fragment-2',
    ]);

    const second = await collect(
      new ChatStream<Chunk>(source(chunks), options),
    );
    expect(second.map((item) => item.fragmentId)).toEqual(['fragment-3']);
  });

  test('a source that starts at the cursor yields its first chunk', async () => {
    const store = new InMemoryCheckpointStore();
    const chunks = [
      chunk('response-1', 'fragment-1', 'Hello'),
      chunk('response-1', 'fragment-2', ' there'),
      chunk('response-1', 'fragment-3', '!'),
    ];
    const options = {
      conversationId: 'thread-2',
      requestFingerprint: 'request-2',
      store,
    };

    await collect(new ChatStream<Chunk>(source(chunks), options), 2);

    const second = await collect(
      new ChatStream<Chunk>(source(chunks.slice(2)), options),
    );
    expect(second.map((item) => item.fragmentId)).toEqual(['fragment-3']);
  });

  test('duplicate fragment identifiers are skipped', async () => {
    const store = new InMemoryCheckpointStore();
    const chunks = [
      chunk('response-1', 'fragment-1', 'Hello'),
      chunk('response-1', 'fragment-2', ' there'),
      chunk('response-1', 'fragment-2', ' there'),
      chunk('response-1', 'fragment-3', '!'),
    ];

    const seen = await collect(
      new ChatStream<Chunk>(source(chunks), {
        conversationId: 'thread-3',
        requestFingerprint: 'request-3',
        store,
      }),
    );
    expect(seen.map((item) => item.fragmentId)).toEqual([
      'fragment-1',
      'fragment-2',
      'fragment-3',
    ]);
  });

  test('a new request fingerprint resets the cursor', async () => {
    const store = new InMemoryCheckpointStore();
    const chunks = [
      chunk('response-1', 'fragment-1', 'Hello'),
      chunk('response-1', 'fragment-2', ' there'),
    ];

    await collect(
      new ChatStream<Chunk>(source(chunks), {
        conversationId: 'thread-4',
        requestFingerprint: 'request-4a',
        store,
      }),
      1,
    );

    const nextTurn = await collect(
      new ChatStream<Chunk>(source(chunks), {
        conversationId: 'thread-4',
        requestFingerprint: 'request-4b',
        store,
      }),
    );
    expect(nextTurn.map((item) => item.fragmentId)).toEqual([
      'fragment-1',
      'fragment-2',
    ]);
  });

  test('an implicit-id continuation is detected from the raw chunk digest', async () => {
    const store = new InMemoryCheckpointStore();
    const chunks = [
      { id: 'response-1', type: 'content_chunk', delta: { content: 'a' } },
      { id: 'response-1', type: 'content_chunk', delta: { content: 'b' } },
      { id: 'response-1', type: 'content_chunk', delta: { content: 'c' } },
    ];
    const options = {
      conversationId: 'thread-5',
      requestFingerprint: 'request-5',
      store,
    };

    await collect(new ChatStream<Chunk>(source(chunks), options), 2);
    const remainder = await collect(
      new ChatStream<Chunk>(source(chunks.slice(2)), options),
    );
    expect(remainder.map((item) => item.delta?.content)).toEqual(['c']);
  });
});
