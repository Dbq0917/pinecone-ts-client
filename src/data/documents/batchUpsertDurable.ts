import { PineconeArgumentError } from '../../errors/validation';
import { PineconePayloadTooLargeError } from '../../errors/http';
import type { DocumentRecord } from '../../pinecone-generated-ts-fetch/db_data';
import type {
  CheckpointStore,
  Interval,
  LeaseOptions,
} from '../../utils/checkpoint';
import {
  createCheckpointId,
  getDefaultCheckpointStore,
} from '../../utils/checkpoint';

export type {
  BulkWriteCheckpoint,
  CheckpointStore,
  Interval,
  LeaseOptions,
  LooseBulkWriteCheckpoint,
  NormalizedCheckpoint,
} from '../../utils/checkpoint';
export { normalizeCheckpoint } from '../../utils/checkpoint';

/** Durable-resume settings after defaults and aliases are resolved. */
export interface DurableBatchOptions {
  jobKey: string;
  store: CheckpointStore;
  resume: boolean;
  lease: LeaseOptions | false;
}

/** One failed sub-range produced while writing a planned batch. */
export interface RangeFailure {
  batchIndex: number;
  documents: Array<DocumentRecord>;
  disposition: string;
  error: Error;
  errorMessage: string;
  range: Interval;
  splitDepth: number;
  attempts: number;
}

/** Result of attempting one planned range. */
export interface RangeOutcome {
  attempted: boolean;
  upsertedCount: number;
  failures: Array<RangeFailure>;
  /** The batch index that exhausted its retry budget, when one did. */
  exhaustedBatchIndex?: number;
}

/** A half-open range selected for this run. */
export interface PlannedRange {
  batchIndex: number;
  start: number;
  end: number;
}

/** Options shared by document and vector batch writes. */
export interface DurableResumeOptionFields {
  jobKey?: string;
  store?: CheckpointStore;
  checkpointStore?: CheckpointStore;
  progressStore?: CheckpointStore;
  cache?: CheckpointStore;
  resume?: boolean;
  lease?: LeaseOptions | false;
  leaseTtlMs?: number;
  leaseOwnerId?: string;
  leaseWaitMs?: number;
  maxRetries?: number;
  retryLimit?: number;
  retries?: number;
  maxBatchRetries?: number;
  maxAttempts?: number;
  attempts?: number;
  retryAttempts?: number;
  stopOnRetryExhausted?: boolean;
}

/** Maximum number of times an HTTP 413 payload is bisected. */
export const MAX_SPLIT_DEPTH = 32;

/** Whether an error represents a request payload larger than the server allows. */
export const isPayloadTooLarge = (error: unknown, depth = 0): boolean => {
  if (depth > 4 || !error || typeof error !== 'object') {
    return false;
  }
  const candidate = error as {
    name?: string;
    message?: string;
    status?: number;
    cause?: unknown;
    response?: { status?: number };
  };
  return (
    error instanceof PineconePayloadTooLargeError ||
    candidate.name === 'PineconePayloadTooLargeError' ||
    candidate.status === 413 ||
    candidate.response?.status === 413 ||
    /payload too large|request body too large|entity too large/i.test(
      candidate.message ?? '',
    ) ||
    isPayloadTooLarge(candidate.cause, depth + 1)
  );
};

/** Whether an error means quota/rate limits are exhausted, so more batches are pointless. */
export const isQuotaExhausted = (error: unknown, depth = 0): boolean => {
  if (depth > 4 || !error || typeof error !== 'object') {
    return false;
  }
  const candidate = error as {
    name?: string;
    message?: string;
    status?: number;
    cause?: unknown;
    response?: { status?: number };
  };
  return (
    candidate.name === 'PineconePaymentRequiredError' ||
    candidate.status === 402 ||
    candidate.status === 429 ||
    candidate.response?.status === 402 ||
    candidate.response?.status === 429 ||
    /\bStatus:\s*429\b|quota|rate limit|too many requests|payment required/i.test(
      candidate.message ?? '',
    ) ||
    isQuotaExhausted(candidate.cause, depth + 1)
  );
};

/** Resolves durable-retry settings. */
export const resolveDurableOptions = (
  options: DurableResumeOptionFields,
): DurableBatchOptions | undefined => {
  const store =
    options.store ??
    options.checkpointStore ??
    options.progressStore ??
    options.cache;
  if (options.jobKey === undefined && store === undefined) {
    return undefined;
  }
  if (
    options.jobKey !== undefined &&
    (typeof options.jobKey !== 'string' || options.jobKey.trim() === '')
  ) {
    throw new PineconeArgumentError(
      '`jobKey` must be a non-empty string when durable resume is enabled.',
    );
  }
  if (
    store !== undefined &&
    (typeof store.get !== 'function' || typeof store.set !== 'function')
  ) {
    throw new PineconeArgumentError(
      '`store` must implement `get` and `set` to keep a durable checkpoint.',
    );
  }
  if (options.resume !== undefined && typeof options.resume !== 'boolean') {
    throw new PineconeArgumentError(
      `\`resume\` must be a boolean. Received: ${String(options.resume)}.`,
    );
  }

  let lease: LeaseOptions | false = options.lease ?? {
    ttlMs: options.leaseTtlMs,
    ownerId: options.leaseOwnerId,
    waitMs: options.leaseWaitMs,
  };
  if (lease !== false) {
    lease = {
      ...lease,
      ttlMs: lease.ttlMs ?? options.leaseTtlMs,
      ownerId: lease.ownerId ?? options.leaseOwnerId,
      waitMs: lease.waitMs ?? options.leaseWaitMs,
    };
  }

  return {
    jobKey: options.jobKey ?? createCheckpointId('batch-upsert-'),
    store: store ?? getDefaultCheckpointStore(),
    resume: options.resume ?? true,
    lease,
  };
};

/** Resolves the number of retries allowed after a batch's first attempt. */
export const resolveRetryBudget = (
  options: DurableResumeOptionFields,
): { maxRetries: number; stopOnRetryExhausted: boolean } => {
  const raw =
    options.maxRetries ??
    options.retryLimit ??
    options.retries ??
    options.maxBatchRetries ??
    options.retryAttempts ??
    options.attempts ??
    (options.maxAttempts !== undefined
      ? Math.max(0, options.maxAttempts - 1)
      : undefined) ??
    0;
  if (!Number.isInteger(raw) || raw < 0 || raw > 100) {
    throw new PineconeArgumentError(
      `\`maxRetries\` must be an integer between 0 and 100. Received: ${String(raw)}.`,
    );
  }
  if (
    options.stopOnRetryExhausted !== undefined &&
    typeof options.stopOnRetryExhausted !== 'boolean'
  ) {
    throw new PineconeArgumentError(
      `\`stopOnRetryExhausted\` must be a boolean. Received: ${String(options.stopOnRetryExhausted)}.`,
    );
  }
  return {
    maxRetries: raw,
    stopOnRetryExhausted: options.stopOnRetryExhausted ?? raw > 0,
  };
};
