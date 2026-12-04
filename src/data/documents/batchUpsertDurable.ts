import { PineconeArgumentError } from '../../errors/validation';
import { PineconeCheckpointMismatchError } from '../../errors/checkpoint';
import { PineconePayloadTooLargeError } from '../../errors/http';
import type { DocumentRecord } from '../../pinecone-generated-ts-fetch/db_data';
import {
  BulkWriteCheckpoint,
  CheckpointStore,
  createCheckpointId,
  getDefaultCheckpointStore,
  Interval,
  intervalLength,
  LeaseOptions,
  mergeIntervals,
} from '../../utils/checkpoint';

export interface DurableBatchOptions {
  jobKey: string;
  store: CheckpointStore;
  resume: boolean;
  lease: LeaseOptions | false;
}

export interface RangeFailure {
  batchIndex: number;
  documents: Array<DocumentRecord>;
  disposition: string;
  error: Error;
  errorMessage: string;
  range: Interval;
  splitDepth: number;
}

export interface RangeOutcome {
  attempted: boolean;
  upsertedCount: number;
  failures: Array<RangeFailure>;
}

export interface PlannedRange {
  batchIndex: number;
  start: number;
  end: number;
}

export type LooseBulkWriteCheckpoint = Partial<BulkWriteCheckpoint> & {
  confirmedRanges?: Array<Interval>;
  confirmedIntervals?: Array<Interval>;
  ranges?: Array<Interval>;
};

export interface DurableResumeOptionFields {
  jobKey?: string;
  store?: CheckpointStore;
  checkpointStore?: CheckpointStore;
  resume?: boolean;
  lease?: LeaseOptions | false;
  leaseTtlMs?: number;
  leaseOwnerId?: string;
  leaseWaitMs?: number;
}

export const MAX_SPLIT_DEPTH = 64;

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

export const resolveDurableOptions = (
  options: DurableResumeOptionFields,
): DurableBatchOptions | undefined => {
  const store = options.store ?? options.checkpointStore;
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

export const normalizeCheckpoint = (
  value: LooseBulkWriteCheckpoint | undefined,
  jobKey: string,
  fingerprint: string,
  totalCount: number,
): BulkWriteCheckpoint | undefined => {
  if (!value) {
    return undefined;
  }
  const confirmed =
    value.confirmed ??
    value.confirmedRanges ??
    value.confirmedIntervals ??
    value.ranges;
  if (!Array.isArray(confirmed)) {
    return undefined;
  }
  const normalizedConfirmed =
    confirmed.length === 2 &&
    typeof confirmed[0] === 'number' &&
    typeof confirmed[1] === 'number'
      ? [confirmed as unknown as Interval]
      : (confirmed as Array<Interval>);
  if (value.fingerprint !== undefined && value.fingerprint !== fingerprint) {
    throw new PineconeCheckpointMismatchError(
      jobKey,
      `The job key \`${jobKey}\` is already associated with a different document set. Use a new job key, or pass \`resume: false\` to overwrite the journal deliberately.`,
    );
  }
  if (value.totalCount !== undefined && value.totalCount !== totalCount) {
    throw new PineconeCheckpointMismatchError(
      jobKey,
      `The job key \`${jobKey}\` recorded ${String(value.totalCount)} document(s), but this call has ${totalCount}. Resume with the full original document array, or use a new job key.`,
    );
  }
  const confirmedIntervals = mergeIntervals(normalizedConfirmed);
  return {
    version: 1,
    jobKey,
    fingerprint: value.fingerprint ?? fingerprint,
    totalCount: value.totalCount ?? totalCount,
    confirmed: confirmedIntervals,
    complete: intervalLength(confirmedIntervals) >= totalCount,
    updatedAt: value.updatedAt ?? Date.now(),
  };
};
