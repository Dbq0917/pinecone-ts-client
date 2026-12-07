import type {
  DocumentOperationsApi,
  DocumentRecord,
} from '../../pinecone-generated-ts-fetch/db_data';
import {
  PineconeBatchUpsertError,
  PineconeBatchUpsertUnsentError,
} from '../../errors/batch';
import { PineconeCheckpointError } from '../../errors/checkpoint';
import { PineconeArgumentError } from '../../errors/validation';
import { upsertDocuments } from './upsertDocuments';
import {
  isPayloadTooLarge,
  isQuotaExhausted,
  MAX_SPLIT_DEPTH,
  PlannedRange,
  RangeFailure,
  RangeOutcome,
  resolveDurableOptions,
  resolveRetryBudget,
} from './batchUpsertDurable';
import {
  acquireLease,
  addInterval,
  BulkWriteCheckpoint,
  CheckpointStore,
  checkpointItemKey,
  fingerprintBatches,
  fingerprintDocuments,
  fingerprintItems,
  Interval,
  intervalLength,
  intervalsFromIndexes,
  LeaseHandle,
  LeaseOptions,
  LooseBulkWriteCheckpoint,
  mergeIntervals,
  NormalizedCheckpoint,
  normalizeCheckpoint,
  subtractIntervals,
  unconfirmedRanges,
  writeIfUnchanged,
} from '../../utils/checkpoint';

/** Documents sent per request when `batchSize` is omitted. */
export const DEFAULT_BATCH_UPSERT_BATCH_SIZE = 50;

/** Requests in flight at once when `maxConcurrency` is omitted. */
export const DEFAULT_BATCH_UPSERT_MAX_CONCURRENCY = 8;

const MAX_BATCH_SIZE = 1000;
const MAX_CONCURRENCY = 64;

/**
 * How a batch that did not succeed ended up in {@link BatchUpsertDocumentsResponse.errors}.
 *
 * - `rejected` — the request was sent and came back an error. The write may
 *   still have landed, since a response can be lost after Pinecone applied it;
 *   resending is safe because an upsert is idempotent by `_id`.
 * - `unsent` — the batch was never sent, because `totalTimeout` elapsed, a
 *   retry budget was exhausted, or an earlier batch failed under
 *   `onError: 'throw'`.
 *
 * More values may be added, so the union stays open: do not match on it
 * exhaustively.
 */
export type BatchUpsertDisposition = 'rejected' | 'unsent' | (string & {});

/**
 * What a batched upsert does when a batch fails.
 *
 * - `collect` (default) — keep going, and report every failure on the resolved
 *   {@link BatchUpsertDocumentsResponse}. When a retry budget is configured,
 *   an exhausted budget stops the run instead so quota is not spent on every
 *   remaining batch.
 * - `throw` — stop sending new batches and reject with a
 *   {@link Errors.PineconeBatchUpsertError} carrying the partial response.
 */
export type BatchUpsertErrorMode = 'collect' | 'throw';

/**
 * One failed batch within a batched upsert.
 */
export interface BatchUpsertDocumentsError {
  /** Zero-based position of this batch in the chunked sequence. */
  batchIndex: number;
  /** Half-open document interval `[start, end)` this failure covers, when known. */
  range?: Interval;
  /** How many payload-too-large splits preceded this attempt. */
  splitDepth?: number;
  /** How many requests were made for this range, including the first attempt. */
  attempts?: number;
  /** The documents this batch carried, ready to be passed back in for a retry. */
  documents: Array<DocumentRecord>;
  /** Whether sending was attempted. See {@link BatchUpsertDisposition}. */
  disposition: BatchUpsertDisposition;
  /** What the attempt produced, or a {@link Errors.PineconeBatchUpsertUnsentError} for an unsent batch. */
  error: Error;
  /** `error.message`, lifted out so a failure can be logged or serialized without unwrapping. */
  errorMessage: string;
}

/**
 * The outcome of a batched upsert.
 */
export interface BatchUpsertDocumentsResponse {
  /** How many documents were passed in. */
  totalCount: number;
  /**
   * How many documents Pinecone reported as upserted, summed across the
   * batches that succeeded. This is the server's own count, so it can be lower
   * than the number of documents those batches carried.
   */
  upsertedCount: number;
  /** How many documents were in batches that failed or were never sent. */
  failedCount: number;
  /** How many batches the documents were chunked into. */
  totalBatchCount: number;
  /** How many batches succeeded or were already confirmed. */
  successfulBatchCount: number;
  /** How many batches failed or were never sent. */
  failedBatchCount: number;
  /** One entry per failed batch, ordered by `batchIndex`. */
  errors: Array<BatchUpsertDocumentsError>;
  /**
   * Every document from every failed batch, flattened. Pass this straight back
   * to a batched upsert to retry failed or unsent batches. Failed requests may already have
   * applied.
   */
  failedItems: Array<DocumentRecord>;
  /** Whether `totalTimeout` elapsed with batches still unsent. */
  timedOut: boolean;
  /** The durable job key used for this run, when durable resume is enabled. */
  jobKey?: string;
  /** Whether this run started from a persisted checkpoint. */
  resumed?: boolean;
  /** How many documents were already confirmed and therefore not sent again. */
  skippedCount?: number;
  /** Confirmed document intervals after this run. */
  confirmedRanges?: Array<Interval>;
  /** How many requests were split because the server rejected their payload size. */
  splitCount?: number;
  /** How many previously successful documents were invalidated by changed content. */
  invalidatedCount?: number;
  /** Zero-based index of the batch that exhausted its retry budget and stopped the run. */
  stoppedAtBatchIndex?: number;
  /** One-based batch number suitable for progress messages. */
  stoppedAtBatch?: number;
  /** The retry budget used for each batch. */
  maxRetries?: number;
}

/**
 * Options for a batched document upsert.
 *
 * Controls request size, concurrency, retries, and how failures are collected.
 */
export interface BatchUpsertDocumentsOptions {
  /** The documents to upsert. An empty array resolves with zero counts and sends nothing. */
  documents: Array<DocumentRecord>;
  /**
   * Documents per request, 1–1000. Defaults to 50. Keep it at 96 or below for an
   * index with integrated embedding (a `string` field that declares `embed` or
   * `sparseEmbed`), which rejects larger requests.
   */
  batchSize?: number;
  /** Requests in flight at once, 1–64. Defaults to 8. */
  maxConcurrency?: number;
  /**
   * Deadline in **milliseconds** for the whole call. Once it elapses no further
   * batches are sent; batches already in flight are awaited rather than
   * cancelled, because dropping a request client-side does not stop Pinecone
   * from applying it. Defaults to no deadline.
   */
  totalTimeout?: number;
  /** What to do when a batch fails. Defaults to `collect`. */
  onError?: BatchUpsertErrorMode;
  /**
   * How many retries each batch gets after its first attempt. Defaults to 0,
   * preserving the one-attempt behavior of older callers. When retries are
   * configured, an exhausted batch stops the run by default so remaining quota
   * is not spent on every later batch.
   */
  maxRetries?: number;
  /** Alias for {@link BatchUpsertDocumentsOptions.maxRetries}. */
  retryLimit?: number;
  /** Alias for {@link BatchUpsertDocumentsOptions.maxRetries}. */
  retries?: number;
  /** Alias for {@link BatchUpsertDocumentsOptions.maxRetries}. */
  maxBatchRetries?: number;
  /** Alias for {@link BatchUpsertDocumentsOptions.maxRetries}. */
  retryAttempts?: number;
  /** Alias for {@link BatchUpsertDocumentsOptions.maxRetries}. */
  attempts?: number;
  /** Total attempts per batch, including the first. */
  maxAttempts?: number;
  /**
   * Whether an exhausted retry budget stops admitting new batches. Defaults to
   * `true` whenever `maxRetries > 0`; set to `false` to retain collect-all
   * behavior while still retrying each batch.
   */
  stopOnRetryExhausted?: boolean;
  /**
   * Stable identifier for a durable bulk write. Supplying a job key makes the
   * call resumable: confirmed document intervals are recorded in `store`, and a
   * later call with the same key sends only changed or unconfirmed documents.
   */
  jobKey?: string;
  /**
   * Durable checkpoint store for `jobKey`. Defaults to a process-local
   * in-memory store, which resumes within the process but not across a restart.
   * For cross-page or cross-restart resume, pass a persistent implementation.
   */
  store?: CheckpointStore;
  /** Alias for `store`. */
  checkpointStore?: CheckpointStore;
  /** Alias for `store` for integrations that name their progress journal. */
  progressStore?: CheckpointStore;
  /** Alias for `store` when the journal is used as a cache. */
  cache?: CheckpointStore;
  /**
   * Whether to resume already-confirmed work. Defaults to `true` when a
   * `jobKey` is supplied. Set to `false` to ignore the journal and start over.
   */
  resume?: boolean;
  /**
   * Single-writer lease options. Defaults to a 30 second lease with no wait.
   * Set to `false` to disable the lease; only do this when no two writers can
   * share the same job key.
   */
  lease?: LeaseOptions | false;
  /** Convenience alias for `lease.ttlMs`. */
  leaseTtlMs?: number;
  /** Convenience alias for `lease.ownerId`. */
  leaseOwnerId?: string;
  /** Convenience alias for `lease.waitMs`. */
  leaseWaitMs?: number;
}

const requireIntegerInRange = (
  name: string,
  value: number,
  min: number,
  max: number,
): void => {
  if (!Number.isInteger(value) || value < min || value > max) {
    throw new PineconeArgumentError(
      `\`${name}\` must be an integer between ${min} and ${max}, inclusive. Received: ${String(value)}.`,
    );
  }
};

const chunk = (
  documents: Array<DocumentRecord>,
  size: number,
): Array<Array<DocumentRecord>> => {
  const batches: Array<Array<DocumentRecord>> = [];
  for (let i = 0; i < documents.length; i += size) {
    batches.push(documents.slice(i, i + size));
  }
  return batches;
};

const emptyResponse = (): BatchUpsertDocumentsResponse => ({
  totalCount: 0,
  upsertedCount: 0,
  failedCount: 0,
  totalBatchCount: 0,
  successfulBatchCount: 0,
  failedBatchCount: 0,
  errors: [],
  failedItems: [],
  timedOut: false,
});

const unsentError = (
  batchIndex: number,
  documents: Array<DocumentRecord>,
  cause: string,
  range?: Interval,
  splitDepth?: number,
  attempts?: number,
): BatchUpsertDocumentsError => {
  const message = `Batch ${batchIndex} was not sent because ${cause}, so its ${documents.length} document(s) were not upserted. Retry them with the documents in \`failedItems\`.`;
  return {
    batchIndex,
    range,
    splitDepth,
    attempts,
    documents,
    disposition: 'unsent',
    error: new PineconeBatchUpsertUnsentError(message),
    errorMessage: message,
  };
};

const freshCheckpoint = (
  jobKey: string,
  fingerprint: string,
  totalCount: number,
): BulkWriteCheckpoint => ({
  version: 1,
  jobKey,
  fingerprint,
  totalCount,
  confirmed: [],
  complete: false,
  updatedAt: Date.now(),
  itemFingerprints: {},
  batchFingerprints: {},
});

/**
 * Upserts documents in chunked, concurrent requests, collecting per-batch
 * failures instead of abandoning the rest on the first one.
 *
 * At most `maxConcurrency` requests are in flight; a worker picks up the next
 * batch as soon as its own request settles.
 *
 * Supplying a `jobKey` and a durable `store` turns the call into a resumable
 * job. Confirmed document intervals are journaled after each successful
 * request, a single-writer lease prevents concurrent runs from duplicating
 * work, and a later run sends only unconfirmed intervals or documents whose
 * content changed since they were written. Requests rejected with HTTP 413 are
 * split in half and retried until the server accepts the payload or a single
 * document fails.
 *
 * @internal Callers reach this through the documents accessor on `Index`.
 */
export const batchUpsertDocuments = async (
  api: DocumentOperationsApi,
  namespace: string,
  options: BatchUpsertDocumentsOptions,
): Promise<BatchUpsertDocumentsResponse> => {
  if (!options || !Array.isArray(options.documents)) {
    throw new PineconeArgumentError(
      'You must pass a `documents` array to batchUpsert.',
    );
  }

  const batchSize = options.batchSize ?? DEFAULT_BATCH_UPSERT_BATCH_SIZE;
  const maxConcurrency =
    options.maxConcurrency ?? DEFAULT_BATCH_UPSERT_MAX_CONCURRENCY;
  const onError = options.onError ?? 'collect';
  const totalTimeout = options.totalTimeout;

  requireIntegerInRange('batchSize', batchSize, 1, MAX_BATCH_SIZE);
  requireIntegerInRange('maxConcurrency', maxConcurrency, 1, MAX_CONCURRENCY);
  if (onError !== 'collect' && onError !== 'throw') {
    throw new PineconeArgumentError(
      `\`onError\` must be either 'collect' or 'throw'. Received: ${String(onError)}.`,
    );
  }
  if (
    totalTimeout !== undefined &&
    (typeof totalTimeout !== 'number' ||
      !Number.isFinite(totalTimeout) ||
      totalTimeout <= 0)
  ) {
    throw new PineconeArgumentError(
      `\`totalTimeout\` must be a positive number of milliseconds. Received: ${String(totalTimeout)}.`,
    );
  }

  if (options.documents.length === 0) {
    return emptyResponse();
  }

  const durable = resolveDurableOptions(options);
  const retry = resolveRetryBudget(options);
  const fingerprint = durable
    ? fingerprintDocuments(options.documents)
    : undefined;
  const currentItems = durable
    ? fingerprintItems(options.documents)
    : undefined;
  const currentBatches = durable
    ? fingerprintBatches(options.documents, batchSize)
    : undefined;
  const batches = chunk(options.documents, batchSize);
  const deadline =
    totalTimeout === undefined ? undefined : Date.now() + totalTimeout;
  const docs = options.documents;

  let lease: LeaseHandle | undefined;
  let checkpoint: BulkWriteCheckpoint | undefined;
  let confirmQueue: Promise<void> = Promise.resolve();
  let splitCount = 0;
  let resumed = false;
  let skippedCount = 0;
  let invalidatedCount = 0;

  const persistConfirmation = (
    range: Interval,
    documents: Array<DocumentRecord>,
  ): Promise<void> => {
    if (!durable || !checkpoint || !currentItems) {
      return Promise.resolve();
    }
    const key = durable.jobKey;
    const store = durable.store;
    const task = confirmQueue.then(async () => {
      if (lease) {
        await lease.maybeRenew();
      }
      for (let attempt = 0; attempt < 16; attempt++) {
        const current = await store.get<LooseBulkWriteCheckpoint>(key);
        const currentCheckpoint = normalizeCheckpoint(
          current,
          key,
          fingerprint!,
          docs.length,
          batchSize,
        );
        if (!currentCheckpoint) {
          throw new PineconeCheckpointError(
            key,
            `The durable checkpoint for \`${key}\` disappeared before the write could be confirmed.`,
          );
        }
        const update = addInterval(currentCheckpoint.confirmed, range);
        const nextItems = {
          ...(currentCheckpoint.itemFingerprints ?? {}),
        };
        documents.forEach((document, offset) => {
          const itemKey = checkpointItemKey(document, range[0] + offset);
          nextItems[itemKey] = currentItems[itemKey];
        });
        const nextBatches = {
          ...(currentCheckpoint.batchFingerprints ?? {}),
        };
        const batchIndex = Math.floor(range[0] / batchSize);
        const batchStart = batchIndex * batchSize;
        const batchEnd = Math.min(docs.length, (batchIndex + 1) * batchSize);
        if (
          currentBatches &&
          range[0] === batchStart &&
          range[1] === batchEnd
        ) {
          nextBatches[String(batchIndex)] = currentBatches[String(batchIndex)];
        }
        if (
          !update.changed &&
          sameItemFingerprints(currentCheckpoint.itemFingerprints, nextItems) &&
          sameItemFingerprints(currentCheckpoint.batchFingerprints, nextBatches)
        ) {
          checkpoint = currentCheckpoint;
          return;
        }
        const next: BulkWriteCheckpoint = toPersistedCheckpoint({
          ...currentCheckpoint,
          fingerprint: fingerprint!,
          totalCount: docs.length,
          confirmed: update.intervals,
          complete: false,
          updatedAt: Date.now(),
          itemFingerprints: nextItems,
          batchFingerprints: nextBatches,
        });
        if (await writeIfUnchanged(store, key, current, next)) {
          checkpoint = next;
          return;
        }
      }
      throw new PineconeCheckpointError(
        key,
        `Could not persist confirmation for \`${key}\` after repeated compare-and-swap attempts.`,
      );
    });
    confirmQueue = task.catch(() => undefined);
    return task;
  };

  const ensureLease = async (): Promise<void> => {
    if (durable && lease) {
      await lease.maybeRenew();
    }
  };

  let planned: Array<PlannedRange> = [];
  try {
    if (durable && checkpoint === undefined) {
      if (durable.lease !== false) {
        lease = await acquireLease(
          durable.store,
          durable.jobKey,
          durable.lease,
        );
      }
      let existing = await durable.store.get<LooseBulkWriteCheckpoint>(
        durable.jobKey,
      );
      // Older integrations sometimes namespaced the journal under
      // `<jobKey>:checkpoint` or `<jobKey>:progress`. Read those aliases so an
      // upgrade does not lose an in-flight import.
      const aliasKeys: Array<string> = [];
      for (const alias of [
        `${durable.jobKey}:checkpoint`,
        `${durable.jobKey}:progress`,
        `${durable.jobKey}:state`,
        `${durable.jobKey}:batch`,
      ]) {
        const aliasValue =
          await durable.store.get<LooseBulkWriteCheckpoint>(alias);
        if (aliasValue !== undefined) {
          aliasKeys.push(alias);
          if (existing === undefined) {
            existing = aliasValue;
          }
        }
      }
      let normalized = normalizeCheckpoint(
        existing,
        durable.jobKey,
        fingerprint!,
        docs.length,
        batchSize,
      );
      for (const alias of aliasKeys) {
        const aliasValue =
          await durable.store.get<LooseBulkWriteCheckpoint>(alias);
        const aliasCheckpoint = normalizeCheckpoint(
          aliasValue,
          durable.jobKey,
          fingerprint!,
          docs.length,
          batchSize,
        );
        if (aliasCheckpoint) {
          normalized = mergeNormalizedCheckpoints(
            normalized,
            aliasCheckpoint,
            durable.jobKey,
            docs.length,
          );
        }
      }

      if (!normalized || !durable.resume) {
        if (durable.store.delete) {
          await durable.store.delete(durable.jobKey);
          await deleteAliasCheckpoints(durable.store, aliasKeys);
        }
        checkpoint = freshCheckpoint(durable.jobKey, fingerprint!, docs.length);
        await durable.store.set(durable.jobKey, checkpoint);
        resumed = false;
        skippedCount = 0;
      } else {
        const recordedFingerprint = normalized.recordedFingerprint;
        const hasKnownItems =
          Object.keys(normalized.itemFingerprints ?? {}).length > 0;
        const knownItemsChanged =
          hasKnownItems &&
          docs.some((document, index) => {
            const key = checkpointItemKey(document, index);
            return (
              normalized.itemFingerprints![key] !== undefined &&
              normalized.itemFingerprints![key] !== currentItems![key]
            );
          });
        const sameInput =
          normalized.totalCount === docs.length &&
          (recordedFingerprint === undefined
            ? !knownItemsChanged
            : recordedFingerprint === fingerprint);
        if (sameInput) {
          checkpoint = toPersistedCheckpoint({
            ...normalized,
            fingerprint: fingerprint!,
            totalCount: docs.length,
            updatedAt: Date.now(),
          });
          resumed = checkpoint.confirmed.length > 0 || checkpoint.complete;
          skippedCount = intervalLength(checkpoint.confirmed);
          await durable.store.set(durable.jobKey, checkpoint);
          await deleteAliasCheckpoints(durable.store, aliasKeys);
        } else if (
          normalized.itemFingerprints &&
          Object.keys(normalized.itemFingerprints).length > 0
        ) {
          // The full input changed, but each document has a recorded content
          // fingerprint. Keep only documents whose content is still identical
          // and invalidate everything else, including the old interval claims.
          const knownItems = normalized.itemFingerprints;
          const unchangedIndexes: Array<number> = [];
          const unchangedSet = new Set<number>();
          const nextItems: Record<string, string> = {};
          docs.forEach((document, index) => {
            const key = checkpointItemKey(document, index);
            if (
              knownItems[key] !== undefined &&
              knownItems[key] === currentItems![key]
            ) {
              unchangedIndexes.push(index);
              unchangedSet.add(index);
              nextItems[key] = currentItems![key];
            }
          });
          const nextBatches: Record<string, string> = {};
          batches.forEach((batchDocuments, index) => {
            const start = index * batchSize;
            if (
              batchDocuments.every((_, offset) =>
                unchangedSet.has(start + offset),
              )
            ) {
              nextBatches[String(index)] = currentBatches![String(index)];
            }
          });
          checkpoint = {
            version: 1,
            jobKey: durable.jobKey,
            fingerprint: fingerprint!,
            totalCount: docs.length,
            confirmed: intervalsFromIndexes(unchangedIndexes),
            complete: unchangedIndexes.length >= docs.length,
            updatedAt: Date.now(),
            itemFingerprints: nextItems,
            batchFingerprints: nextBatches,
          };
          resumed = unchangedIndexes.length > 0;
          skippedCount = unchangedIndexes.length;
          invalidatedCount = docs.length - unchangedIndexes.length;
          await durable.store.set(durable.jobKey, checkpoint);
          await deleteAliasCheckpoints(durable.store, aliasKeys);
        } else if (
          normalized.batchFingerprints &&
          Object.keys(normalized.batchFingerprints).length > 0
        ) {
          // Batch hashes are coarser than per-document hashes but still let a
          // changed batch invalidate itself without clearing unchanged batches.
          const invalidated: Array<Interval> = [];
          const nextBatches: Record<string, string> = {};
          batches.forEach((documents, index) => {
            const start = index * batchSize;
            const end = start + documents.length;
            const batchKey = String(index);
            if (
              normalized.batchFingerprints![batchKey] ===
              currentBatches![batchKey]
            ) {
              nextBatches[batchKey] = currentBatches![batchKey];
            } else {
              invalidated.push([start, end]);
            }
          });
          checkpoint = {
            version: 1,
            jobKey: durable.jobKey,
            fingerprint: fingerprint!,
            totalCount: docs.length,
            confirmed: subtractIntervals(normalized.confirmed, invalidated),
            complete: false,
            updatedAt: Date.now(),
            itemFingerprints: {},
            batchFingerprints: nextBatches,
          };
          resumed = intervalLength(checkpoint.confirmed) > 0;
          skippedCount = intervalLength(checkpoint.confirmed);
          invalidatedCount = intervalLength(invalidated);
          await durable.store.set(durable.jobKey, checkpoint);
          await deleteAliasCheckpoints(durable.store, aliasKeys);
        } else {
          // Legacy and previous-format journals without per-document content
          // cannot be diffed safely. Clear the stale journal and start over
          // rather than applying old progress to changed content.
          if (durable.store.delete) {
            await durable.store.delete(durable.jobKey);
          }
          checkpoint = freshCheckpoint(
            durable.jobKey,
            fingerprint!,
            docs.length,
          );
          resumed = false;
          skippedCount = 0;
          invalidatedCount = intervalLength(normalized.confirmed);
          await durable.store.set(durable.jobKey, checkpoint);
          await deleteAliasCheckpoints(durable.store, aliasKeys);
        }
      }
    }

    if (checkpoint) {
      if (checkpoint.complete || skippedCount >= docs.length) {
        const response: BatchUpsertDocumentsResponse = {
          totalCount: docs.length,
          upsertedCount: 0,
          failedCount: 0,
          totalBatchCount: 0,
          successfulBatchCount: 0,
          failedBatchCount: 0,
          errors: [],
          failedItems: [],
          timedOut: false,
          jobKey: durable!.jobKey,
          resumed: true,
          skippedCount: docs.length,
          confirmedRanges: checkpoint.confirmed,
          splitCount: 0,
          invalidatedCount,
          maxRetries: retry.maxRetries,
        };
        if (lease) {
          await lease.release();
        }
        return response;
      }
    }

    planned = [];
    for (let index = 0; index < batches.length; index++) {
      const start = index * batchSize;
      const end = start + batches[index].length;
      if (!checkpoint) {
        planned.push({ batchIndex: index, start, end });
        continue;
      }
      for (const [gapStart, gapEnd] of unconfirmedRanges(
        [start, end],
        checkpoint.confirmed,
      )) {
        planned.push({ batchIndex: index, start: gapStart, end: gapEnd });
      }
    }
  } catch (e) {
    if (lease) {
      await lease.release();
    }
    throw e;
  }

  const outcomes: Array<RangeOutcome | undefined> = new Array(
    planned.length,
  ).fill(undefined);
  let nextRange = 0;
  let expired = false;
  let aborted = false;
  let stoppedAtBatchIndex: number | undefined;

  const unsentRange = (
    batchIndex: number,
    start: number,
    end: number,
    splitDepth: number,
    attempts: number,
  ): RangeFailure => {
    const documents = docs.slice(start, end);
    const cause = expired
      ? `\`totalTimeout\` of ${String(totalTimeout)}ms elapsed`
      : `an earlier batch failed, an exhausted retry budget stopped the run, or \`onError\` is 'throw'`;
    const unsent = unsentError(
      batchIndex,
      documents,
      cause,
      [start, end],
      splitDepth,
      attempts,
    );
    return {
      batchIndex,
      documents,
      disposition: 'unsent',
      error: unsent.error,
      errorMessage: unsent.errorMessage,
      range: [start, end],
      splitDepth,
      attempts,
    };
  };

  const writeRange = async (
    batchIndex: number,
    start: number,
    end: number,
    splitDepth: number,
  ): Promise<RangeOutcome> => {
    if (aborted) {
      return { attempted: false, upsertedCount: 0, failures: [] };
    }
    if (deadline !== undefined && Date.now() >= deadline) {
      expired = true;
      return { attempted: false, upsertedCount: 0, failures: [] };
    }

    const documents = docs.slice(start, end);
    let attempts = 0;
    let lastError: Error | undefined;
    const totalAttempts = 1 + retry.maxRetries;

    for (let attempt = 0; attempt < totalAttempts; attempt++) {
      if (aborted) {
        break;
      }
      if (deadline !== undefined && Date.now() >= deadline) {
        expired = true;
        break;
      }
      attempts += 1;
      try {
        await ensureLease();
        const { upsertedCount } = await upsertDocuments(api, namespace, {
          documents,
        });
        if (durable) {
          await persistConfirmation([start, end], documents);
        }
        return { attempted: true, upsertedCount, failures: [] };
      } catch (e) {
        const error = e as Error;
        lastError = error;
        if (
          isPayloadTooLarge(error) &&
          documents.length > 1 &&
          splitDepth < MAX_SPLIT_DEPTH
        ) {
          splitCount += 1;
          const midpoint = start + Math.floor((end - start) / 2);
          const left = await writeRange(
            batchIndex,
            start,
            midpoint,
            splitDepth + 1,
          );
          const right = await writeRange(
            batchIndex,
            midpoint,
            end,
            splitDepth + 1,
          );
          return {
            attempted: left.attempted || right.attempted,
            upsertedCount: left.upsertedCount + right.upsertedCount,
            failures: [
              ...(left.attempted
                ? left.failures
                : right.attempted
                  ? [
                      unsentRange(
                        batchIndex,
                        start,
                        midpoint,
                        splitDepth + 1,
                        attempts,
                      ),
                    ]
                  : []),
              ...(right.attempted
                ? right.failures
                : left.attempted
                  ? [
                      unsentRange(
                        batchIndex,
                        midpoint,
                        end,
                        splitDepth + 1,
                        attempts,
                      ),
                    ]
                  : []),
            ],
            exhaustedBatchIndex: undefined,
          };
        }
        if (attempt + 1 < totalAttempts) {
          continue;
        }
        if (isQuotaExhausted(error)) {
          stoppedAtBatchIndex = batchIndex;
          aborted = true;
        }
      }
    }

    if (attempts === 0 && lastError === undefined) {
      return { attempted: false, upsertedCount: 0, failures: [] };
    }

    const failure: RangeFailure = {
      batchIndex,
      documents,
      disposition: 'rejected',
      error: lastError ?? new Error('Batch failed without an error.'),
      errorMessage: lastError?.message ?? 'Batch failed without an error.',
      range: [start, end],
      splitDepth,
      attempts,
    };
    const quotaStopped = isQuotaExhausted(lastError);
    const retryStopped = retry.stopOnRetryExhausted && retry.maxRetries > 0;
    const shouldStop = retryStopped || quotaStopped || onError === 'throw';
    if (shouldStop) {
      stoppedAtBatchIndex = batchIndex;
      aborted = true;
    }
    return {
      attempted: true,
      upsertedCount: 0,
      failures: [failure],
      exhaustedBatchIndex: shouldStop ? batchIndex : undefined,
    };
  };

  const worker = async (): Promise<void> => {
    for (;;) {
      if (aborted) {
        return;
      }
      if (deadline !== undefined && Date.now() >= deadline) {
        expired = true;
        return;
      }
      const rangeIndex = nextRange;
      if (rangeIndex >= planned.length) {
        return;
      }
      nextRange += 1;
      const plannedRange = planned[rangeIndex];
      const outcome = await writeRange(
        plannedRange.batchIndex,
        plannedRange.start,
        plannedRange.end,
        0,
      );
      outcomes[rangeIndex] = outcome;
      if (
        outcome.exhaustedBatchIndex !== undefined &&
        stoppedAtBatchIndex === undefined
      ) {
        stoppedAtBatchIndex = outcome.exhaustedBatchIndex;
      }
      if (outcome.failures.length > 0 && onError === 'throw') {
        stoppedAtBatchIndex ??= plannedRange.batchIndex;
        aborted = true;
        return;
      }
    }
  };

  try {
    const workerCount = Math.min(maxConcurrency, planned.length);
    await Promise.all(Array.from({ length: workerCount }, () => worker()));
    await confirmQueue;

    const errors: Array<BatchUpsertDocumentsError> = [];
    const failedItems: Array<DocumentRecord> = [];
    const failedBatchIndexes = new Set<number>();
    let upsertedCount = 0;
    let failedCount = 0;

    planned.forEach((plannedRange, rangeIndex) => {
      const outcome = outcomes[rangeIndex];
      if (!outcome || !outcome.attempted) {
        const documents = docs.slice(plannedRange.start, plannedRange.end);
        const cause = expired
          ? `\`totalTimeout\` of ${String(totalTimeout)}ms elapsed`
          : stoppedAtBatchIndex !== undefined
            ? `batch ${stoppedAtBatchIndex} stopped the run`
            : `an earlier batch failed and \`onError\` is 'throw'`;
        errors.push(
          unsentError(plannedRange.batchIndex, documents, cause, [
            plannedRange.start,
            plannedRange.end,
          ]),
        );
        failedItems.push(...documents);
        failedCount += documents.length;
        failedBatchIndexes.add(plannedRange.batchIndex);
        return;
      }
      upsertedCount += outcome.upsertedCount;
      if (outcome.failures.length === 0) {
        return;
      }
      failedBatchIndexes.add(plannedRange.batchIndex);
      for (const failure of outcome.failures) {
        errors.push({
          batchIndex: failure.batchIndex,
          range: failure.range,
          splitDepth: failure.splitDepth,
          attempts: failure.attempts,
          documents: failure.documents,
          disposition: failure.disposition,
          error: failure.error,
          errorMessage: failure.errorMessage,
        });
        failedItems.push(...failure.documents);
        failedCount += failure.documents.length;
        failedBatchIndexes.add(failure.batchIndex);
      }
    });
    const failedBatchCount = failedBatchIndexes.size;

    const complete =
      checkpoint !== undefined &&
      intervalLength(checkpoint.confirmed) >= docs.length;
    if (durable && checkpoint && complete && !checkpoint.complete) {
      const next: BulkWriteCheckpoint = {
        ...checkpoint,
        complete: true,
        updatedAt: Date.now(),
        itemFingerprints: {
          ...(checkpoint.itemFingerprints ?? {}),
          ...currentItems,
        },
        batchFingerprints: {
          ...(checkpoint.batchFingerprints ?? {}),
          ...currentBatches,
        },
      };
      if (
        await writeIfUnchanged(durable.store, durable.jobKey, checkpoint, next)
      ) {
        checkpoint = next;
      } else {
        const latest = await durable.store.get<LooseBulkWriteCheckpoint>(
          durable.jobKey,
        );
        checkpoint =
          normalizeCheckpoint(
            latest,
            durable.jobKey,
            fingerprint!,
            docs.length,
            batchSize,
          ) ?? checkpoint;
      }
    }

    const response: BatchUpsertDocumentsResponse = {
      totalCount: docs.length,
      upsertedCount,
      failedCount,
      totalBatchCount: batches.length,
      successfulBatchCount: batches.length - failedBatchCount,
      failedBatchCount,
      errors,
      failedItems,
      timedOut: expired && errors.some((e) => e.disposition === 'unsent'),
    };

    if (splitCount > 0) {
      response.splitCount = splitCount;
    }
    if (durable && checkpoint) {
      response.jobKey = durable.jobKey;
      response.resumed = resumed;
      response.skippedCount = skippedCount;
      response.confirmedRanges = checkpoint.confirmed;
      response.invalidatedCount = invalidatedCount;
    }
    if (retry.maxRetries > 0) {
      response.maxRetries = retry.maxRetries;
    }
    if (stoppedAtBatchIndex !== undefined) {
      response.stoppedAtBatchIndex = stoppedAtBatchIndex;
      response.stoppedAtBatch = stoppedAtBatchIndex + 1;
    }

    if (onError === 'throw' && errors.length > 0) {
      throw new PineconeBatchUpsertError(response);
    }

    return response;
  } finally {
    if (lease) {
      await lease.release();
    }
  }
};

const sameItemFingerprints = (
  left: Record<string, string> | undefined,
  right: Record<string, string>,
): boolean => {
  const leftKeys = Object.keys(left ?? {});
  const rightKeys = Object.keys(right);
  return (
    leftKeys.length === rightKeys.length &&
    leftKeys.every((key) => left?.[key] === right[key])
  );
};

const mergeNormalizedCheckpoints = (
  current: NormalizedCheckpoint | undefined,
  alias: NormalizedCheckpoint,
  jobKey: string,
  totalCount: number,
): NormalizedCheckpoint => {
  if (!current) {
    return alias;
  }
  const confirmed = mergeIntervals([...current.confirmed, ...alias.confirmed]);
  const latest = alias.updatedAt > current.updatedAt ? alias : current;
  return {
    version: 1,
    jobKey,
    fingerprint: latest.fingerprint,
    totalCount: latest.totalCount,
    confirmed,
    complete: intervalLength(confirmed) >= totalCount && totalCount > 0,
    updatedAt: Math.max(current.updatedAt, alias.updatedAt),
    itemFingerprints: {
      ...((latest === alias ? current : alias).itemFingerprints ?? {}),
      ...(latest.itemFingerprints ?? {}),
    },
    batchFingerprints: {
      ...((latest === alias ? current : alias).batchFingerprints ?? {}),
      ...(latest.batchFingerprints ?? {}),
    },
    legacy: latest.legacy,
    recordedFingerprint:
      latest.recordedFingerprint ?? current.recordedFingerprint,
  };
};

const deleteAliasCheckpoints = async (
  store: CheckpointStore,
  aliasKeys: ReadonlyArray<string>,
): Promise<void> => {
  if (!store.delete) {
    return;
  }
  for (const key of aliasKeys) {
    await store.delete(key);
  }
};

const toPersistedCheckpoint = (
  checkpoint: BulkWriteCheckpoint,
): BulkWriteCheckpoint => ({
  version: 1,
  jobKey: checkpoint.jobKey,
  fingerprint: checkpoint.fingerprint,
  totalCount: checkpoint.totalCount,
  confirmed: checkpoint.confirmed,
  complete: checkpoint.complete,
  updatedAt: checkpoint.updatedAt,
  itemFingerprints: checkpoint.itemFingerprints,
  batchFingerprints: checkpoint.batchFingerprints,
});
