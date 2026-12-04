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
  LooseBulkWriteCheckpoint,
  MAX_SPLIT_DEPTH,
  normalizeCheckpoint,
  PlannedRange,
  RangeFailure,
  RangeOutcome,
  resolveDurableOptions,
} from './batchUpsertDurable';
import {
  acquireLease,
  addInterval,
  BulkWriteCheckpoint,
  CheckpointStore,
  fingerprintDocuments,
  Interval,
  intervalLength,
  LeaseHandle,
  LeaseOptions,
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
 * - `unsent` — the batch was never sent, because `totalTimeout` elapsed or
 *   because an earlier batch failed under `onError: 'throw'`.
 *
 * More values may be added, so the union stays open: do not match on it
 * exhaustively.
 */
export type BatchUpsertDisposition = 'rejected' | 'unsent' | (string & {});

/**
 * What a batched upsert does when a batch fails.
 *
 * - `collect` (default) — keep going, and report every failure on the resolved
 *   {@link BatchUpsertDocumentsResponse}.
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
  /** How many batches succeeded. */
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
}

/**
 * Options for a batched document upsert.
 *
 * Controls request size, concurrency, and how failures are collected.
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
   * Stable identifier for a durable bulk write. Supplying a job key makes the
   * call resumable: confirmed document intervals are recorded in `store`, and a
   * later call with the same key and the same `documents` array sends only the
   * unconfirmed intervals.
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
  /**
   * Whether to resume already-confirmed intervals. Defaults to `true` when a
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
  expired: boolean,
  totalTimeout: number | undefined,
  range?: Interval,
  splitDepth?: number,
): BatchUpsertDocumentsError => {
  const cause = expired
    ? `\`totalTimeout\` of ${String(totalTimeout)}ms elapsed`
    : `an earlier batch failed and \`onError\` is 'throw'`;
  const message = `Batch ${batchIndex} was not sent because ${cause}, so its ${documents.length} document(s) were not upserted. Retry them with the documents in \`failedItems\`.`;
  return {
    batchIndex,
    range,
    splitDepth,
    documents,
    disposition: 'unsent',
    error: new PineconeBatchUpsertUnsentError(message),
    errorMessage: message,
  };
};

/**
 * Upserts documents in chunked, concurrent requests, collecting per-batch
 * failures instead of abandoning the rest on the first one.
 *
 * At most `maxConcurrency` requests are in flight; a worker picks up the next
 * batch as soon as its own request settles.
 *
 * Supplying a `jobKey` and a durable `store` turns the call into a resumable
 * job. Confirmed document intervals are journaled after each successful
 * request, a single-writer lease prevents concurrent runs from stepping on
 * each other, and a later run with the same key sends only intervals that are
 * still unconfirmed. Requests rejected with HTTP 413 are split in half and
 * retried until the server accepts the payload or a single document fails.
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
  const fingerprint = durable
    ? fingerprintDocuments(options.documents)
    : undefined;
  const batches = chunk(options.documents, batchSize);
  const deadline =
    totalTimeout === undefined ? undefined : Date.now() + totalTimeout;

  let lease: LeaseHandle | undefined;
  let checkpoint: BulkWriteCheckpoint | undefined;
  let confirmQueue: Promise<void> = Promise.resolve();
  let splitCount = 0;
  let resumed = false;
  let skippedCount = 0;
  const docs = options.documents;

  const persistConfirmation = (range: Interval): Promise<void> => {
    if (!durable || !checkpoint) {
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
        );
        if (!currentCheckpoint) {
          throw new PineconeCheckpointError(
            key,
            `The durable checkpoint for \`${key}\` disappeared before the write could be confirmed.`,
          );
        }
        const update = addInterval(currentCheckpoint.confirmed, range);
        if (!update.changed) {
          checkpoint = currentCheckpoint;
          return;
        }
        const next: BulkWriteCheckpoint = {
          ...currentCheckpoint,
          confirmed: update.intervals,
          complete: false,
          updatedAt: Date.now(),
        };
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

  const unsentRange = (
    batchIndex: number,
    start: number,
    end: number,
    splitDepth: number,
  ): RangeFailure => {
    const documents = docs.slice(start, end);
    const unsent = unsentError(
      batchIndex,
      documents,
      expired,
      totalTimeout,
      [start, end],
      splitDepth,
    );
    return {
      batchIndex,
      documents,
      disposition: 'unsent',
      error: unsent.error,
      errorMessage: unsent.errorMessage,
      range: [start, end],
      splitDepth,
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

    // A slot left `undefined` is how an unsent batch is detected: workers claim
    // batches in order, so a batch nobody claimed never had a request made for it.
    const documents = docs.slice(start, end);
    try {
      await ensureLease();
      const { upsertedCount } = await upsertDocuments(api, namespace, {
        documents,
      });
      if (durable) {
        await persistConfirmation([start, end]);
      }
      return { attempted: true, upsertedCount, failures: [] };
    } catch (e) {
      const error = e as Error;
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
                ? [unsentRange(batchIndex, start, midpoint, splitDepth + 1)]
                : []),
            ...(right.attempted
              ? right.failures
              : left.attempted
                ? [unsentRange(batchIndex, midpoint, end, splitDepth + 1)]
                : []),
          ],
        };
      }
      const failure: RangeFailure = {
        batchIndex,
        documents,
        disposition: 'rejected',
        error,
        errorMessage: error.message,
        range: [start, end],
        splitDepth,
      };
      return { attempted: true, upsertedCount: 0, failures: [failure] };
    }
  };

  let planned: Array<PlannedRange>;
  try {
    if (durable) {
      if (durable.lease !== false) {
        lease = await acquireLease(
          durable.store,
          durable.jobKey,
          durable.lease,
        );
      }
      const existing = await durable.store.get<LooseBulkWriteCheckpoint>(
        durable.jobKey,
      );
      let normalized = normalizeCheckpoint(
        existing,
        durable.jobKey,
        fingerprint!,
        docs.length,
      );
      if (!normalized || !durable.resume) {
        normalized = {
          version: 1,
          jobKey: durable.jobKey,
          fingerprint: fingerprint!,
          totalCount: docs.length,
          confirmed: [],
          complete: false,
          updatedAt: Date.now(),
        };
        await durable.store.set(durable.jobKey, normalized);
      }
      checkpoint = normalized;
      resumed = checkpoint.confirmed.length > 0 || checkpoint.complete;
      skippedCount = intervalLength(checkpoint.confirmed);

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
          jobKey: durable.jobKey,
          resumed: true,
          skippedCount: docs.length,
          confirmedRanges: checkpoint.confirmed,
          splitCount: 0,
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
      if (!durable || !checkpoint) {
        planned.push({ batchIndex: planned.length, start, end });
        continue;
      }
      for (const [gapStart, gapEnd] of unconfirmedRanges(
        [start, end],
        checkpoint.confirmed,
      )) {
        planned.push({
          batchIndex: planned.length,
          start: gapStart,
          end: gapEnd,
        });
      }
    }
  } catch (e) {
    if (lease) {
      await lease.release();
    }
    throw e;
  }

  // A slot left `undefined` is how an unsent range is detected: workers claim
  // ranges in order, so a range nobody claimed never had a request made for it.
  const outcomes: Array<RangeOutcome | undefined> = new Array(
    planned.length,
  ).fill(undefined);

  let nextRange = 0;
  let expired = false;
  let aborted = false;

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
      if (outcome.failures.length > 0 && onError === 'throw') {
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
    let upsertedCount = 0;
    let failedCount = 0;
    let failedBatchCount = 0;

    for (let rangeIndex = 0; rangeIndex < planned.length; rangeIndex++) {
      const plannedRange = planned[rangeIndex];
      const outcome = outcomes[rangeIndex];
      if (!outcome || !outcome.attempted) {
        const documents = docs.slice(plannedRange.start, plannedRange.end);
        const failure = unsentError(
          plannedRange.batchIndex,
          documents,
          expired,
          totalTimeout,
          [plannedRange.start, plannedRange.end],
        );
        errors.push(failure);
        failedItems.push(...documents);
        failedCount += documents.length;
        failedBatchCount += 1;
        continue;
      }
      upsertedCount += outcome.upsertedCount;
      if (outcome.failures.length === 0) {
        continue;
      }
      failedBatchCount += 1;
      for (const failure of outcome.failures) {
        errors.push({
          batchIndex: failure.batchIndex,
          range: failure.range,
          splitDepth: failure.splitDepth,
          documents: failure.documents,
          disposition: failure.disposition,
          error: failure.error,
          errorMessage: failure.errorMessage,
        });
        failedItems.push(...failure.documents);
        failedCount += failure.documents.length;
      }
    }

    const complete =
      durable &&
      checkpoint !== undefined &&
      intervalLength(checkpoint.confirmed) >= docs.length;
    if (durable && checkpoint && complete && !checkpoint.complete) {
      const next: BulkWriteCheckpoint = {
        ...checkpoint,
        complete: true,
        updatedAt: Date.now(),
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
          ) ?? checkpoint;
      }
    }

    const response: BatchUpsertDocumentsResponse = {
      totalCount: docs.length,
      upsertedCount,
      failedCount,
      totalBatchCount: planned.length,
      successfulBatchCount: planned.length - failedBatchCount,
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
