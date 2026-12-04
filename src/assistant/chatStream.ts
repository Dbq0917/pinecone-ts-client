import { convertKeysToCamelCase } from '../utils/convertKeys';
import type { CheckpointStore } from '../utils/checkpoint';
import {
  fingerprintValue,
  getDefaultCheckpointStore,
} from '../utils/checkpoint';

const DEFAULT_MAX_DELIVERED_IDS = 10_000;

/**
 * Checkpoint configuration for a streamed conversation.
 *
 * @internal Constructed from the `conversationId`, `checkpointStore`,
 * `checkpointKey`, and `resume` options of a streaming chat call.
 */
export interface ChatStreamCheckpointOptions {
  /** Stable identifier for the conversation. */
  conversationId: string;
  /** Fingerprint of the request; a different turn starts a new cursor. */
  requestFingerprint: string;
  /** Durable store. Defaults to the process-local store. */
  store?: CheckpointStore;
  /** Overrides the checkpoint key. Defaults to `conversationId`. */
  key?: string;
  /** Whether to load a previous cursor. Defaults to `true`. */
  resume?: boolean;
  /** Caps retained fragment identifiers. */
  maxDeliveredIds?: number;
}

/**
 * Persisted per-conversation stream progress.
 *
 * `cursor` is the number of fragments confirmed for the current request.
 * `delivered` holds explicit fragment identifiers so an out-of-order replay of
 * an already-delivered fragment is dropped even when the cursor has moved on.
 */
export interface ChatStreamCheckpoint {
  /** Journal schema version. */
  version: 1;
  /** The conversation this cursor belongs to. */
  conversationId: string;
  /** Fingerprint of the request that produced the cursor. */
  requestFingerprint: string;
  /** Most recent upstream response identifier, when the chunk carries one. */
  responseId?: string;
  /** Number of fragments confirmed for `requestFingerprint`. */
  cursor: number;
  /** Confirmed explicit fragment identifiers, newest last. */
  delivered: Array<string>;
  /**
   * Hashes of confirmed raw chunks. This lets a stream that resumes mid-answer
   * distinguish "replaying the prefix" from "starting at the cursor".
   */
  deliveredDigests?: Array<string>;
  /** Last update time, in epoch milliseconds. */
  updatedAt: number;
}

interface ResolvedChatStreamCheckpoint {
  conversationId: string;
  requestFingerprint: string;
  store: CheckpointStore;
  key: string;
  resume: boolean;
  maxDeliveredIds: number;
}

type LooseChatStreamCheckpoint = Partial<ChatStreamCheckpoint> & {
  nextIndex?: number;
  position?: number;
  deliveredIds?: Array<string>;
  fragmentIds?: Array<string>;
  ids?: Array<string>;
  requestHash?: string;
  fingerprint?: string;
  digests?: Array<string>;
  deliveredHashes?: Array<string>;
};

/**
 * An async iterable of assistant response chunks.
 *
 * Obtain it from {@link Assistant.chatStream} or {@link Assistant.chatCompletionStream};
 * do not construct it directly. Unlike a complete chat response, it yields updates as they arrive.
 *
 * Supply `conversationId` and a durable `checkpointStore` on the chat options
 * to make the stream resumable. The SDK journals each delivered fragment and
 * skips it after a reconnect, so the user does not see the same text twice.
 * Repeated fragment identifiers are skipped as well.
 *
 * @typeParam Item - The response chunk yielded during iteration.
 * @example
 * ```typescript
 * import { Pinecone } from '@pinecone-database/pinecone';
 * const pc = new Pinecone();
 * const assistant = pc.assistant({ name: 'support-guide' });
 * const stream = await assistant.chatStream({
 *   messages: ['How do I return an order?'],
 *   conversationId: 'support-thread-42',
 * });
 * for await (const chunk of stream) console.log(chunk);
 * ```
 */
export class ChatStream<Item> implements AsyncIterable<Item> {
  private stream: AsyncIterable<Uint8Array | string>;
  private readonly checkpoint?: ResolvedChatStreamCheckpoint;

  /** @internal */
  constructor(
    stream: AsyncIterable<Uint8Array | string>,
    checkpoint?: ChatStreamCheckpointOptions,
  ) {
    this.stream = stream;
    if (checkpoint) {
      this.checkpoint = {
        conversationId: checkpoint.conversationId,
        requestFingerprint: checkpoint.requestFingerprint,
        store: checkpoint.store ?? getDefaultCheckpointStore(),
        key: checkpoint.key ?? checkpoint.conversationId,
        resume: checkpoint.resume ?? true,
        maxDeliveredIds:
          checkpoint.maxDeliveredIds ?? DEFAULT_MAX_DELIVERED_IDS,
      };
    }
  }

  /**
   * Stops the underlying response body.
   *
   * Breaking out of an iteration calls this automatically. It releases the
   * HTTP connection so the server stops producing chunks for an answer the
   * user has abandoned. The confirmed cursor is kept, so the next stream can
   * resume without replaying what was already delivered.
   */
  async close(): Promise<void> {
    const destroyable = this.stream as { destroy?: (error?: Error) => void };
    if (typeof destroyable.destroy === 'function') {
      try {
        destroyable.destroy();
      } catch {
        // A stream that has already been destroyed is still safely closed.
      }
    }
  }

  /**
   * Iterates over response chunks as they arrive.
   *
   * @returns An iterator over the response chunks.
   * @example
   * ```typescript
   * import { Pinecone } from '@pinecone-database/pinecone';
   * const pc = new Pinecone();
   * const assistant = pc.assistant({ name: 'support-guide' });
   * const stream = await assistant.chatStream({ messages: ['How do I return an order?'] });
   * for await (const chunk of stream) console.log(chunk);
   * ```
   */
  async *[Symbol.asyncIterator](): AsyncIterator<Item> {
    const checkpoint = this.checkpoint;
    let state: ChatStreamCheckpoint | undefined;
    let delivered = new Set<string>();
    let deliveredDigests = new Set<string>();
    let cursor = 0;

    if (checkpoint) {
      const stored = checkpoint.resume
        ? normalizeCheckpoint(
            await checkpoint.store.get<LooseChatStreamCheckpoint>(
              checkpoint.key,
            ),
            checkpoint,
          )
        : undefined;
      state = stored ?? freshCheckpoint(checkpoint);
      cursor = stored?.cursor ?? 0;
      delivered = new Set(stored?.delivered ?? []);
      deliveredDigests = new Set(stored?.deliveredDigests ?? []);
    }

    let position = 0;
    let skipPrefix = cursor;
    let first = true;
    let completed = false;
    let persistError: Error | undefined;
    let lastSignature = '';
    let pendingSnapshot: ChatStreamCheckpoint | undefined;
    let flushing = false;
    let flushPromise: Promise<void> = Promise.resolve();

    const flush = async (): Promise<void> => {
      if (!checkpoint) {
        return;
      }
      flushing = true;
      try {
        while (pendingSnapshot) {
          const snapshot = pendingSnapshot;
          pendingSnapshot = undefined;
          try {
            await checkpoint.store.set(checkpoint.key, snapshot);
          } catch (e) {
            persistError = e as Error;
          }
        }
      } finally {
        flushing = false;
      }
    };

    const queuePersist = (): void => {
      if (!checkpoint || !state) {
        return;
      }
      const snapshot: ChatStreamCheckpoint = {
        ...state,
        delivered: state.delivered.slice(),
        updatedAt: Date.now(),
      };
      const signature = fingerprintValue({
        ...snapshot,
        updatedAt: undefined,
      });
      if (signature === lastSignature) {
        return;
      }
      lastSignature = signature;
      pendingSnapshot = snapshot;
      if (!flushing) {
        flushPromise = flush();
      }
    };

    try {
      for await (const item of parseStream<Item>(this.stream)) {
        if (!checkpoint || !state) {
          yield item;
          continue;
        }

        const explicitId = explicitFragmentId(item);
        const digest = fingerprintValue(item);
        const initialKey =
          explicitId ?? fallbackFragmentId(checkpoint.requestFingerprint, 0);
        if (first) {
          first = false;
          // A replay starts with a fragment that is already recorded. A stream
          // that starts past the cursor is treated as a continuation instead,
          // so its first fragment is not skipped.
          const looksLikeReplay =
            cursor > 0 &&
            (explicitId !== undefined
              ? delivered.has(initialKey)
              : deliveredDigests.size > 0
                ? deliveredDigests.has(digest)
                : delivered.has(initialKey));
          if (!looksLikeReplay) {
            position = cursor;
            skipPrefix = 0;
          }
        }

        if (position < skipPrefix) {
          position += 1;
          continue;
        }

        const fragmentId =
          explicitId ??
          fallbackFragmentId(checkpoint.requestFingerprint, position);
        if (delivered.has(fragmentId)) {
          position += 1;
          state.cursor = Math.max(state.cursor, position);
          if (!deliveredDigests.has(digest)) {
            deliveredDigests.add(digest);
            state.deliveredDigests = Array.from(deliveredDigests).slice(
              -checkpoint.maxDeliveredIds,
            );
          }
          queuePersist();
          continue;
        }

        const responseId = responseIdOf(item);
        state.responseId = responseId ?? state.responseId;
        state.requestFingerprint = checkpoint.requestFingerprint;
        state.cursor = position + 1;
        delivered.add(fragmentId);
        state.delivered.push(fragmentId);
        deliveredDigests.add(digest);
        state.deliveredDigests = Array.from(deliveredDigests);
        if (state.delivered.length > checkpoint.maxDeliveredIds) {
          state.delivered.splice(
            0,
            state.delivered.length - checkpoint.maxDeliveredIds,
          );
          state.deliveredDigests.splice(
            0,
            state.deliveredDigests.length - checkpoint.maxDeliveredIds,
          );
        }
        position += 1;

        queuePersist();
        yield item;
      }
      completed = true;
    } finally {
      if (!completed) {
        await this.close();
      }
      if (checkpoint) {
        await flushPromise;
      }
    }
    if (persistError) {
      throw persistError;
    }
  }
}

const normalizeCheckpoint = (
  value: LooseChatStreamCheckpoint | undefined,
  options: ResolvedChatStreamCheckpoint,
): ChatStreamCheckpoint | undefined => {
  if (!value || typeof value !== 'object') {
    return undefined;
  }
  const recordedRequest =
    value.requestFingerprint ?? value.requestHash ?? value.fingerprint;
  if (
    recordedRequest !== undefined &&
    recordedRequest !== options.requestFingerprint
  ) {
    // A new turn in the same conversation starts a new cursor.
    return undefined;
  }
  const rawDelivered =
    value.delivered ??
    value.deliveredIds ??
    value.fragmentIds ??
    value.ids ??
    [];
  const deliveredList =
    typeof rawDelivered === 'string' ? [rawDelivered] : rawDelivered;
  if (!Array.isArray(deliveredList)) {
    return undefined;
  }
  const cursor = firstFiniteNumber(
    value.cursor,
    value.nextIndex,
    value.position,
  );
  const rawDigests =
    value.deliveredDigests ?? value.digests ?? value.deliveredHashes ?? [];
  return {
    version: 1,
    conversationId: options.conversationId,
    requestFingerprint:
      recordedRequest === undefined
        ? options.requestFingerprint
        : String(recordedRequest),
    responseId: value.responseId,
    cursor: Math.max(0, Math.floor(cursor ?? 0)),
    delivered: deliveredList
      .filter((id): id is string => typeof id === 'string')
      .slice(-options.maxDeliveredIds),
    deliveredDigests: Array.isArray(rawDigests)
      ? rawDigests
          .filter((digest): digest is string => typeof digest === 'string')
          .slice(-options.maxDeliveredIds)
      : [],
    updatedAt: value.updatedAt ?? Date.now(),
  };
};

const freshCheckpoint = (
  options: ResolvedChatStreamCheckpoint,
): ChatStreamCheckpoint => ({
  version: 1,
  conversationId: options.conversationId,
  requestFingerprint: options.requestFingerprint,
  cursor: 0,
  delivered: [],
  updatedAt: Date.now(),
});

const firstFiniteNumber = (...values: Array<unknown>): number | undefined => {
  for (const value of values) {
    if (typeof value === 'number' && Number.isFinite(value)) {
      return value;
    }
  }
  return undefined;
};

const fragmentIdFieldNames = [
  'fragmentId',
  'fragment_id',
  'chunkId',
  'chunk_id',
  'sequenceId',
  'sequence_id',
  'eventId',
  'event_id',
  'sequence',
];

const explicitFragmentId = (value: unknown): string | undefined => {
  if (!value || typeof value !== 'object') {
    return undefined;
  }
  const record = value as Record<string, unknown>;
  for (const field of fragmentIdFieldNames) {
    const candidate = record[field];
    if (typeof candidate === 'string' && candidate !== '') {
      return candidate;
    }
    if (typeof candidate === 'number' && Number.isFinite(candidate)) {
      return String(candidate);
    }
  }
  return undefined;
};

const responseIdOf = (value: unknown): string | undefined => {
  if (!value || typeof value !== 'object') {
    return undefined;
  }
  const id = (value as Record<string, unknown>).id;
  return typeof id === 'string' ? id : undefined;
};

const fallbackFragmentId = (
  requestFingerprint: string,
  position: number,
): string => `${requestFingerprint}:${position}`;

async function* parseStream<Item>(
  stream: AsyncIterable<Uint8Array | string>,
): AsyncGenerator<Item> {
  let buffer = '';
  const decoder = new TextDecoder();
  for await (const chunk of stream) {
    buffer +=
      typeof chunk === 'string'
        ? chunk
        : decoder.decode(chunk, { stream: true });
    let newlineIndex;
    while ((newlineIndex = buffer.indexOf('\n')) !== -1) {
      const line = buffer.slice(0, newlineIndex).trim();
      buffer = buffer.slice(newlineIndex + 1);
      const parsed = parseLine<Item>(line, false);
      if (parsed !== undefined) {
        yield parsed;
      }
    }
  }
  buffer += decoder.decode();
  const tail = buffer.trim();
  if (tail) {
    const parsed = parseLine<Item>(tail, true);
    if (parsed !== undefined) {
      yield parsed;
    }
  }
}

const parseLine = <Item>(
  line: string,
  allowUnprefixed: boolean,
): Item | undefined => {
  // each chunk of json should begin with 'data:'
  if (!line || (!allowUnprefixed && !line.startsWith('data:'))) {
    return undefined;
  }
  const json = line.startsWith('data:') ? line.slice(5).trim() : line;
  try {
    const parsedJson = JSON.parse(json);
    return convertKeysToCamelCase(parsedJson) as Item;
  } catch {
    console.debug(`Skipping malformed JSON:${line}`);
    return undefined;
  }
};
