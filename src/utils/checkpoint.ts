import {
  PineconeCheckpointError,
  PineconeLeaseUnavailableError,
} from '../errors/checkpoint';
import { PineconeArgumentError } from '../errors/validation';

/** A value that may be returned synchronously or as a promise. */
export type Awaitable<T> = T | Promise<T>;

/**
 * A small key/value store used to keep resume progress outside the process.
 *
 * The SDK does not choose a persistence backend. Implement this interface
 * against Redis, a database, browser storage, or any other durable medium so
 * progress survives a page reload or a process restart. `get` and `set` are
 * sufficient for the common case; implement `compareAndSwap` to make lease
 * acquisition and interval confirmation safe across processes.
 *
 * @example
 * ```typescript
 * import type { CheckpointStore } from '@pinecone-database/pinecone';
 *
 * const store: CheckpointStore = {
 *   async get(key) {
 *     const value = await redis.get(key);
 *     return value ? JSON.parse(value) : undefined;
 *   },
 *   async set(key, value) {
 *     await redis.set(key, JSON.stringify(value));
 *   },
 * };
 * ```
 */
export interface CheckpointStore {
  /** Reads the current value for `key`, or `undefined` when no record exists. */
  get<T = unknown>(key: string): Awaitable<T | undefined>;
  /** Persists `value` for `key`. */
  set<T = unknown>(key: string, value: T): Awaitable<void>;
  /** Removes a record. Optional. */
  delete?(key: string): Awaitable<void>;
  /**
   * Atomically replaces `expected` with `next`, returning `false` when the
   * stored value no longer equals `expected`. Implementing this turns the
   * lease and interval journal into compare-and-swap operations, which is what
   * makes "one writer at a time" safe across processes.
   */
  compareAndSwap?<T = unknown>(
    key: string,
    expected: T | undefined,
    next: T,
  ): Awaitable<boolean>;
}

/**
 * A process-local {@link CheckpointStore}.
 *
 * Useful for tests and for a single-process retry. It does **not** survive a
 * process restart or a page reload; pass a persistent store when you need
 * cross-page or cross-restart resume.
 */
export class InMemoryCheckpointStore implements CheckpointStore {
  private readonly values = new Map<string, unknown>();

  get<T = unknown>(key: string): T | undefined {
    return this.values.get(key) as T | undefined;
  }

  set<T = unknown>(key: string, value: T): void {
    this.values.set(key, value);
  }

  delete(key: string): void {
    this.values.delete(key);
  }

  compareAndSwap<T = unknown>(
    key: string,
    expected: T | undefined,
    next: T,
  ): boolean {
    if (!valueEquals(this.values.get(key), expected)) {
      return false;
    }
    this.values.set(key, next);
    return true;
  }
}

let defaultCheckpointStore: CheckpointStore | undefined;

/**
 * Returns the process-local store used when a job key is supplied without an
 * explicit store. Replace it with a persistent store for cross-restart resume.
 */
export const getDefaultCheckpointStore = (): CheckpointStore => {
  if (!defaultCheckpointStore) {
    defaultCheckpointStore = new InMemoryCheckpointStore();
  }
  return defaultCheckpointStore;
};

/** Replaces the process-local default store. */
export const setDefaultCheckpointStore = (store: CheckpointStore): void => {
  defaultCheckpointStore = store;
};

/** Drops the process-local default store. Primarily useful in tests. */
export const resetDefaultCheckpointStore = (): void => {
  defaultCheckpointStore = new InMemoryCheckpointStore();
};

/** A half-open document interval: `[start, end)`. */
export type Interval = [start: number, end: number];

const normalizeInterval = (interval: Interval): Interval => {
  const start = Math.max(0, Math.floor(interval[0]));
  const end = Math.max(start, Math.floor(interval[1]));
  return [start, end];
};

/** Sorts and merges overlapping or adjacent intervals. */
export const mergeIntervals = (
  intervals: ReadonlyArray<Interval>,
): Array<Interval> => {
  const normalized = intervals
    .map(normalizeInterval)
    .filter(([start, end]) => end > start)
    .sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const merged: Array<Interval> = [];
  for (const interval of normalized) {
    const previous = merged[merged.length - 1];
    if (previous && interval[0] <= previous[1]) {
      previous[1] = Math.max(previous[1], interval[1]);
    } else {
      merged.push(interval);
    }
  }
  return merged;
};

/**
 * Adds one interval to a journal, returning the merged intervals and whether
 * anything changed. An unchanged interval is not written again.
 */
export const addInterval = (
  intervals: ReadonlyArray<Interval>,
  interval: Interval,
): { intervals: Array<Interval>; changed: boolean } => {
  const next = mergeIntervals([...intervals, interval]);
  const changed = !sameIntervals(intervals, next);
  return { intervals: next, changed };
};

/**
 * Subtracts invalidated intervals from confirmed progress.
 *
 * Used when a previously written document changes: its old confirmation must
 * stop counting before the new contents are sent.
 */
export const subtractIntervals = (
  confirmed: ReadonlyArray<Interval>,
  invalidated: ReadonlyArray<Interval>,
): Array<Interval> => {
  const removed = mergeIntervals(invalidated);
  const result: Array<Interval> = [];
  for (const [start, end] of mergeIntervals(confirmed)) {
    let cursor = start;
    for (const [removeStart, removeEnd] of removed) {
      if (removeEnd <= cursor) {
        continue;
      }
      if (removeStart >= end) {
        break;
      }
      if (removeStart > cursor) {
        result.push([cursor, Math.min(removeStart, end)]);
      }
      cursor = Math.max(cursor, removeEnd);
      if (cursor >= end) {
        break;
      }
    }
    if (cursor < end) {
      result.push([cursor, end]);
    }
  }
  return result;
};

/**
 * Subtracts confirmed intervals from one requested interval, returning the
 * pieces that still need to be written.
 */
export const unconfirmedRanges = (
  interval: Interval,
  confirmed: ReadonlyArray<Interval>,
): Array<Interval> => {
  const [start, end] = normalizeInterval(interval);
  if (end <= start) {
    return [];
  }
  const gaps: Array<Interval> = [];
  let cursor = start;
  for (const [blockStart, blockEnd] of mergeIntervals(confirmed)) {
    if (blockEnd <= cursor) {
      continue;
    }
    if (blockStart >= end) {
      break;
    }
    if (blockStart > cursor) {
      gaps.push([cursor, Math.min(blockStart, end)]);
    }
    cursor = Math.max(cursor, blockEnd);
    if (cursor >= end) {
      break;
    }
  }
  if (cursor < end) {
    gaps.push([cursor, end]);
  }
  return gaps;
};

/** Counts the documents covered by a set of intervals. */
export const intervalLength = (intervals: ReadonlyArray<Interval>): number =>
  mergeIntervals(intervals).reduce(
    (total, [start, end]) => total + (end - start),
    0,
  );

/** Whether every document in `interval` is already confirmed. */
export const isIntervalConfirmed = (
  interval: Interval,
  confirmed: ReadonlyArray<Interval>,
): boolean => {
  const [start, end] = normalizeInterval(interval);
  return end <= start || unconfirmedRanges(interval, confirmed).length === 0;
};

/** Turns a set of zero-based document indexes into merged intervals. */
export const intervalsFromIndexes = (
  indexes: ReadonlyArray<number>,
): Array<Interval> => {
  const sorted = [...new Set(indexes)].sort((a, b) => a - b);
  const intervals: Array<Interval> = [];
  for (const index of sorted) {
    const previous = intervals[intervals.length - 1];
    if (previous && previous[1] === index) {
      previous[1] = index + 1;
    } else if (previous && previous[1] === index + 1) {
      previous[0] = index;
    } else {
      intervals.push([index, index + 1]);
    }
  }
  return intervals;
};

/**
 * The durable journal for a client-side bulk write job.
 *
 * `confirmed` holds document-index intervals, not batch numbers. The same
 * journal therefore survives a change to `batchSize` or `maxConcurrency`.
 * `itemFingerprints` records the content that actually landed for each ID so a
 * later run can invalidate only changed documents instead of resending the
 * whole table.
 */
export interface BulkWriteCheckpoint {
  /** Journal schema version. */
  version: 1;
  /** Caller-supplied stable identifier for this job. */
  jobKey: string;
  /** Stable fingerprint of the full input; protects against key reuse. */
  fingerprint: string;
  /** Total number of documents in the job's canonical input. */
  totalCount: number;
  /** Confirmed half-open document intervals. */
  confirmed: Array<Interval>;
  /** Whether every document has been confirmed. */
  complete: boolean;
  /** Last journal update time, in epoch milliseconds. */
  updatedAt: number;
  /** Content fingerprints for documents already confirmed by the server. */
  itemFingerprints?: Record<string, string>;
  /** Content fingerprints for each confirmed request batch. */
  batchFingerprints?: Record<string, string>;
}

/** A checkpoint written by an older SDK or by an older application format. */
export type LooseBulkWriteCheckpoint = Partial<BulkWriteCheckpoint> & {
  confirmedRanges?: Array<Interval> | Interval;
  confirmedIntervals?: Array<Interval> | Interval;
  ranges?: Array<Interval> | Interval;
  completedRanges?: Array<Interval> | Interval;
  completedBatches?: Array<number>;
  completedBatch?: number;
  completedBatchNumber?: number;
  completedBatchNo?: number;
  lastCompletedBatch?: number;
  lastCompletedBatchNumber?: number;
  lastCompletedBatchNo?: number;
  lastCompletedBatchIndex?: number;
  lastBatchCompleted?: number;
  completedThroughBatch?: number;
  completedThroughBatchNumber?: number;
  completedThrough?: number;
  lastBatch?: number;
  lastBatchIndex?: number;
  batch?: number;
  batchIndex?: number;
  batchNumber?: number;
  nextBatch?: number;
  nextBatchIndex?: number;
  nextBatchNumber?: number;
  batchSize?: number;
  hash?: string;
  checksum?: string;
  digest?: string;
  total?: number;
  recordCount?: number;
  documentFingerprints?: Record<string, string>;
  recordFingerprints?: Record<string, string>;
  itemHashes?: Record<string, string>;
  checksums?: Record<string, string>;
  hashes?: Record<string, string>;
  batchFingerprints?: Record<string, string>;
  batchHashes?: Record<string, string>;
  batchChecksums?: Record<string, string>;
  progress?: LooseBulkWriteCheckpoint | number;
  checkpoint?: LooseBulkWriteCheckpoint | number;
};

/** Result of normalizing a current or legacy checkpoint. */
export interface NormalizedCheckpoint extends BulkWriteCheckpoint {
  /** Whether the source used a legacy scalar batch number. */
  legacy: boolean;
  /** The fingerprint recorded by the source, before defaults were applied. */
  recordedFingerprint?: string;
}

/**
 * Reads a checkpoint in either the current interval format or older formats
 * that recorded only `lastCompletedBatch` (or a bare batch number).
 */
export const normalizeCheckpoint = (
  value:
    LooseBulkWriteCheckpoint | number | string | Array<Interval> | undefined,
  jobKey: string,
  fingerprint: string,
  totalCount: number,
  batchSize = 1,
): NormalizedCheckpoint | undefined => {
  if (value === undefined || value === null) {
    return undefined;
  }

  if (
    typeof value === 'string' &&
    (value.trim().startsWith('{') || value.trim().startsWith('['))
  ) {
    try {
      return normalizeCheckpoint(
        JSON.parse(value) as LooseBulkWriteCheckpoint | Array<Interval>,
        jobKey,
        fingerprint,
        totalCount,
        batchSize,
      );
    } catch {
      return undefined;
    }
  }

  if (typeof value === 'number' || typeof value === 'string') {
    const completedBatch = parseBatchNumber(value);
    if (completedBatch === undefined) {
      return undefined;
    }
    return {
      version: 1,
      jobKey,
      fingerprint,
      totalCount,
      confirmed: batchToIntervals(completedBatch, batchSize, totalCount),
      complete:
        intervalLength(
          batchToIntervals(completedBatch, batchSize, totalCount),
        ) >= totalCount,
      updatedAt: Date.now(),
      itemFingerprints: {},
      batchFingerprints: {},
      legacy: true,
    };
  }

  if (Array.isArray(value)) {
    const confirmed = mergeIntervals(value);
    return {
      version: 1,
      jobKey,
      fingerprint,
      totalCount,
      confirmed,
      complete: intervalLength(confirmed) >= totalCount && totalCount > 0,
      updatedAt: Date.now(),
      itemFingerprints: {},
      batchFingerprints: {},
      legacy: true,
    };
  }

  const nested =
    typeof value.progress === 'object' && value.progress !== null
      ? value.progress
      : typeof value.checkpoint === 'object' && value.checkpoint !== null
        ? value.checkpoint
        : undefined;
  const raw = nested
    ? ({ ...value, ...nested } as LooseBulkWriteCheckpoint)
    : value;
  const recordedFingerprint =
    raw.fingerprint ?? raw.hash ?? raw.checksum ?? raw.digest;
  const rawTotal = raw.totalCount ?? raw.total ?? raw.recordCount;
  const effectiveBatchSize =
    typeof raw.batchSize === 'number' && raw.batchSize > 0
      ? Math.floor(raw.batchSize)
      : Math.max(1, Math.floor(batchSize));
  const confirmedValue =
    raw.confirmed ??
    raw.confirmedRanges ??
    raw.confirmedIntervals ??
    raw.ranges ??
    raw.completedRanges;
  const legacyCompleted = firstBatchNumber(raw);

  let confirmed: Array<Interval> = [];
  let legacy = false;
  if (Array.isArray(confirmedValue)) {
    const normalizedConfirmed =
      confirmedValue.length === 2 &&
      typeof confirmedValue[0] === 'number' &&
      typeof confirmedValue[1] === 'number'
        ? [confirmedValue as unknown as Interval]
        : (confirmedValue as Array<Interval>);
    confirmed = mergeIntervals(normalizedConfirmed);
  } else if (Array.isArray(raw.completedBatches)) {
    confirmed = mergeIntervals(
      raw.completedBatches.flatMap((batch) =>
        batchToIntervals(batch, effectiveBatchSize, rawTotal ?? totalCount),
      ),
    );
    legacy = true;
  } else if (legacyCompleted !== undefined) {
    confirmed = batchToIntervals(
      legacyCompleted.value,
      effectiveBatchSize,
      rawTotal ?? totalCount,
      legacyCompleted.exclusive,
    );
    legacy = true;
  }

  const itemFingerprints = normalizeItemFingerprints(raw);
  const batchFingerprints = normalizeBatchFingerprints(raw);
  return {
    version: 1,
    jobKey,
    fingerprint: recordedFingerprint ?? fingerprint,
    totalCount: rawTotal ?? totalCount,
    confirmed,
    complete:
      raw.complete ??
      (intervalLength(confirmed) >= (rawTotal ?? totalCount) &&
        (rawTotal ?? totalCount) > 0),
    updatedAt: raw.updatedAt ?? Date.now(),
    itemFingerprints,
    batchFingerprints,
    legacy,
    recordedFingerprint,
  };
};

const firstBatchNumber = (
  value: LooseBulkWriteCheckpoint,
): { value: number; exclusive: boolean } | undefined => {
  const inclusive = [
    value.lastCompletedBatch,
    value.lastCompletedBatchNumber,
    value.lastCompletedBatchNo,
    value.lastCompletedBatchIndex,
    value.lastBatchCompleted,
    value.completedBatch,
    value.completedBatchNumber,
    value.completedBatchNo,
    value.completedThroughBatch,
    value.completedThroughBatchNumber,
    value.completedThrough,
    value.lastBatch,
    value.lastBatchIndex,
    value.batch,
    value.batchIndex,
    value.batchNumber,
  ];
  for (const candidate of inclusive) {
    const parsed = parseBatchNumber(candidate);
    if (parsed !== undefined) {
      return { value: parsed, exclusive: false };
    }
  }
  const exclusive = [
    value.nextBatch,
    value.nextBatchIndex,
    value.nextBatchNumber,
  ];
  for (const candidate of exclusive) {
    const parsed = parseBatchNumber(candidate);
    if (parsed !== undefined) {
      return { value: parsed, exclusive: true };
    }
  }
  return undefined;
};

const parseBatchNumber = (value: unknown): number | undefined => {
  if (typeof value === 'number' && Number.isFinite(value)) {
    return Math.max(0, Math.floor(value));
  }
  if (typeof value === 'string' && value.trim() !== '') {
    const parsed = Number(value);
    if (Number.isFinite(parsed)) {
      return Math.max(0, Math.floor(parsed));
    }
  }
  return undefined;
};

const batchToIntervals = (
  batch: number,
  batchSize: number,
  totalCount: number,
  exclusive = false,
): Array<Interval> => {
  if (batchSize <= 0 || totalCount <= 0) {
    return [];
  }
  const completedBatches = exclusive ? batch : batch + 1;
  const end = Math.min(totalCount, completedBatches * batchSize);
  return end > 0 ? [[0, end]] : [];
};

const normalizeItemFingerprints = (
  value: LooseBulkWriteCheckpoint,
): Record<string, string> | undefined => {
  const source =
    value.itemFingerprints ??
    value.documentFingerprints ??
    value.recordFingerprints ??
    value.itemHashes ??
    value.checksums ??
    value.hashes;
  if (!source || typeof source !== 'object' || Array.isArray(source)) {
    return undefined;
  }
  const result: Record<string, string> = {};
  for (const [key, fingerprint] of Object.entries(source)) {
    if (typeof fingerprint === 'string') {
      result[key] = fingerprint;
    }
  }
  return result;
};

const normalizeBatchFingerprints = (
  value: LooseBulkWriteCheckpoint,
): Record<string, string> | undefined => {
  const source =
    value.batchFingerprints ?? value.batchHashes ?? value.batchChecksums;
  if (!source || typeof source !== 'object' || Array.isArray(source)) {
    return undefined;
  }
  const result: Record<string, string> = {};
  for (const [key, fingerprint] of Object.entries(source)) {
    if (typeof fingerprint === 'string') {
      result[key] = fingerprint;
    }
  }
  return result;
};

/** A persisted lease record. */
export interface LeaseRecord {
  ownerId: string;
  token: string;
  expiresAt: number;
  active: boolean;
  updatedAt: number;
}

/** Options for acquiring the single-writer lease of a resumable job. */
export interface LeaseOptions {
  /** Lease lifetime. Must be renewed before it expires. Defaults to 30 seconds. */
  ttlMs?: number;
  /** Identifies the writer in errors and journals. Defaults to a generated id. */
  ownerId?: string;
  /** How long to wait for an expired or released lease before failing. Defaults to 0. */
  waitMs?: number;
  /** Poll interval while waiting for a lease. Defaults to 100 ms. */
  pollIntervalMs?: number;
  /** Overrides the lease key. Defaults to `${jobKey}:lease`. */
  key?: string;
}

/** A handle to a held lease. */
export interface LeaseHandle {
  /** Checkpoint-store key for the lease record. */
  readonly key: string;
  /** Identifier that owns this lease. */
  readonly ownerId: string;
  /** Opaque token that guards renew and release operations. */
  readonly token: string;
  /** Lease lifetime in milliseconds. */
  readonly ttlMs: number;
  /** Epoch-millisecond time at which the lease expires. */
  readonly expiresAt: number;
  /** Renews the lease, or throws {@link PineconeLeaseUnavailableError} if it was lost. */
  renew(): Promise<void>;
  /** Renews only when the lease is at least halfway to expiry. */
  maybeRenew(): Promise<void>;
  /** Releases the lease, if this handle still owns it. */
  release(): Promise<void>;
}

class CheckpointLease implements LeaseHandle {
  readonly key: string;
  readonly ownerId: string;
  readonly token: string;
  readonly ttlMs: number;
  private readonly store: CheckpointStore;
  private expiresAtValue: number;

  constructor(
    store: CheckpointStore,
    key: string,
    ownerId: string,
    token: string,
    ttlMs: number,
    expiresAt: number,
  ) {
    this.store = store;
    this.key = key;
    this.ownerId = ownerId;
    this.token = token;
    this.ttlMs = ttlMs;
    this.expiresAtValue = expiresAt;
  }

  get expiresAt(): number {
    return this.expiresAtValue;
  }

  async renew(): Promise<void> {
    for (let attempt = 0; attempt < 16; attempt++) {
      const current = await this.store.get<LeaseRecord>(this.key);
      if (!current || current.token !== this.token || !current.active) {
        throw new PineconeLeaseUnavailableError(this.key, current?.ownerId);
      }
      const expiresAt = Date.now() + this.ttlMs;
      const next: LeaseRecord = {
        ...current,
        expiresAt,
        updatedAt: Date.now(),
      };
      if (await writeIfUnchanged(this.store, this.key, current, next)) {
        this.expiresAtValue = expiresAt;
        return;
      }
    }
    throw new PineconeCheckpointError(
      this.key,
      `Could not renew the lease for \`${this.key}\` after repeated compare-and-swap attempts.`,
    );
  }

  async maybeRenew(): Promise<void> {
    if (Date.now() >= this.expiresAtValue - this.ttlMs / 2) {
      await this.renew();
    }
  }

  async release(): Promise<void> {
    const current = await this.store.get<LeaseRecord>(this.key);
    if (!current || current.token !== this.token) {
      return;
    }
    const next: LeaseRecord = {
      ...current,
      active: false,
      expiresAt: Math.min(current.expiresAt, Date.now()),
      updatedAt: Date.now(),
    };
    await writeIfUnchanged(this.store, this.key, current, next);
  }
}

/**
 * Acquires the single-writer lease for a resumable job.
 *
 * When a store implements `compareAndSwap`, acquisition is atomic. A store
 * with only `get`/`set` still works in-process, but the caller is responsible
 * for ensuring no other process shares that store.
 *
 * @param store - The durable checkpoint store.
 * @param jobKey - The job whose lease should be acquired.
 * @param options - Lease lifetime, owner id, and wait behavior.
 * @returns A lease handle. Always release it when the write finishes.
 * @throws {@link Errors.PineconeLeaseUnavailableError} when another writer holds the lease past `waitMs`.
 * @throws {@link Errors.PineconeArgumentError} for invalid lease options.
 */
export const acquireLease = async (
  store: CheckpointStore,
  jobKey: string,
  options: LeaseOptions = {},
): Promise<LeaseHandle> => {
  const ttlMs = options.ttlMs ?? 30_000;
  const waitMs = options.waitMs ?? 0;
  const pollIntervalMs = options.pollIntervalMs ?? 100;
  requirePositiveInteger('lease.ttlMs', ttlMs);
  requireNonNegativeInteger('lease.waitMs', waitMs);
  requirePositiveInteger('lease.pollIntervalMs', pollIntervalMs);

  const key = options.key ?? `${jobKey}:lease`;
  const ownerId = options.ownerId ?? createCheckpointId('writer-');
  const token = createCheckpointId('lease-');
  const deadline = Date.now() + waitMs;

  for (;;) {
    const current = await store.get<LeaseRecord>(key);
    const now = Date.now();
    if (!current || !current.active || current.expiresAt <= now) {
      const next: LeaseRecord = {
        ownerId,
        token,
        expiresAt: now + ttlMs,
        active: true,
        updatedAt: now,
      };
      if (await writeIfUnchanged(store, key, current, next)) {
        return new CheckpointLease(
          store,
          key,
          ownerId,
          token,
          ttlMs,
          next.expiresAt,
        );
      }
      continue;
    }

    if (now >= deadline) {
      throw new PineconeLeaseUnavailableError(key, current.ownerId);
    }
    await delay(Math.min(pollIntervalMs, Math.max(1, deadline - now)));
  }
};

/**
 * A stable fingerprint of a document array.
 *
 * The fingerprint covers every field, so changing a document's values under an
 * existing `jobKey` is detected instead of silently resuming the wrong input.
 */
export const fingerprintDocuments = (
  documents: ReadonlyArray<unknown>,
): string => fingerprintValue({ documents });

/**
 * A stable, non-cryptographic fingerprint of an arbitrary JSON-compatible
 * value. Used to tell a replayed request from a new conversation turn.
 */
export const fingerprintValue = (value: unknown): string => {
  let hash = 2166136261;
  const addChar = (text: string) => {
    for (let i = 0; i < text.length; i++) {
      hash ^= text.charCodeAt(i);
      hash = Math.imul(hash, 16777619);
    }
  };
  const mixInt = (number: number) => {
    hash ^= number;
    hash = Math.imul(hash, 16777619);
  };
  const mixNumber = (number: number) => {
    mixInt(number | 0);
    mixInt(Math.round((number - (number | 0)) * 1_000_000_000) | 0);
  };
  const mixValue = (item: unknown): void => {
    if (item === null) {
      mixInt(0);
      return;
    }
    if (item === undefined) {
      mixInt(1);
      return;
    }
    switch (typeof item) {
      case 'number':
        mixInt(2);
        mixNumber(item);
        return;
      case 'string':
        mixInt(3);
        addChar(item);
        return;
      case 'boolean':
        mixInt(item ? 4 : 5);
        return;
      case 'object': {
        if (Array.isArray(item)) {
          mixInt(6);
          for (const entry of item) {
            mixValue(entry);
          }
          mixInt(7);
          return;
        }
        mixInt(8);
        const object = item as Record<string, unknown>;
        for (const key of Object.keys(object).sort()) {
          addChar(key);
          mixValue(object[key]);
        }
        mixInt(9);
        return;
      }
      default:
        mixInt(10);
    }
  };
  mixValue(value);
  return (hash >>> 0).toString(16);
};

/**
 * Returns the stable identity used to diff documents between runs.
 *
 * Document writes use `_id`; vector records use `id`. A positional fallback is
 * applied only for malformed input so the write still fails predictably at
 * request validation.
 */
export const checkpointItemKey = (item: unknown, index: number): string => {
  if (item && typeof item === 'object') {
    const record = item as { _id?: unknown; id?: unknown };
    if (typeof record._id === 'string' && record._id !== '') {
      return record._id;
    }
    if (typeof record.id === 'string' && record.id !== '') {
      return record.id;
    }
  }
  return `__index:${index}`;
};

/**
 * Builds content fingerprints keyed by stable document identity.
 */
export const fingerprintItems = (
  items: ReadonlyArray<unknown>,
): Record<string, string> => {
  const result: Record<string, string> = {};
  items.forEach((item, index) => {
    result[checkpointItemKey(item, index)] = fingerprintValue(item);
  });
  return result;
};

/**
 * Builds fingerprints for request-sized chunks, keyed by batch index.
 */
export const fingerprintBatches = (
  items: ReadonlyArray<unknown>,
  batchSize: number,
): Record<string, string> => {
  const result: Record<string, string> = {};
  const size = Math.max(1, Math.floor(batchSize));
  for (let start = 0, batch = 0; start < items.length; start += size, batch++) {
    result[String(batch)] = fingerprintValue({
      documents: items.slice(start, start + size),
    });
  }
  return result;
};

/** Creates a compact, non-cryptographic identifier. */
export const createCheckpointId = (prefix = ''): string =>
  `${prefix}${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;

const requirePositiveInteger = (name: string, value: number): void => {
  if (!Number.isInteger(value) || value <= 0) {
    throw new PineconeArgumentError(
      `\`${name}\` must be a positive integer. Received: ${String(value)}.`,
    );
  }
};

const requireNonNegativeInteger = (name: string, value: number): void => {
  if (!Number.isInteger(value) || value < 0) {
    throw new PineconeArgumentError(
      `\`${name}\` must be a non-negative integer. Received: ${String(value)}.`,
    );
  }
};

/** @internal */
export const writeIfUnchanged = async <T>(
  store: CheckpointStore,
  key: string,
  expected: T | undefined,
  next: T,
): Promise<boolean> => {
  if (store.compareAndSwap) {
    return Boolean(await store.compareAndSwap(key, expected, next));
  }
  const current = await store.get<T>(key);
  if (!valueEquals(current, expected)) {
    return false;
  }
  await store.set(key, next);
  return true;
};

const valueEquals = (left: unknown, right: unknown): boolean => {
  if (left === right) {
    return true;
  }
  if (left === undefined || right === undefined) {
    return false;
  }
  return stableStringify(left) === stableStringify(right);
};

const sameIntervals = (
  left: ReadonlyArray<Interval>,
  right: ReadonlyArray<Interval>,
): boolean =>
  left.length === right.length &&
  left.every(([start, end], index) => {
    const other = right[index];
    return other !== undefined && start === other[0] && end === other[1];
  });

const stableStringify = (value: unknown): string => {
  if (value === null || typeof value !== 'object') {
    return JSON.stringify(value) ?? 'undefined';
  }
  if (Array.isArray(value)) {
    return `[${value.map(stableStringify).join(',')}]`;
  }
  const object = value as Record<string, unknown>;
  return `{${Object.keys(object)
    .sort()
    .map((key) => `${JSON.stringify(key)}:${stableStringify(object[key])}`)
    .join(',')}}`;
};

const delay = (ms: number): Promise<void> =>
  new Promise((resolve) => setTimeout(resolve, ms));
