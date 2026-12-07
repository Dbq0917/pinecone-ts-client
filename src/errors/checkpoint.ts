import { BasePineconeError } from './base';

/**
 * Another writer currently holds the lease for a resumable job.
 *
 * Resumable writes allow a single writer at a time so two workers cannot
 * interleave confirmations and send the same interval twice. Retry after the
 * lease expires, or use `lease.waitMs` to wait for the current owner to finish.
 *
 * @example
 * ```typescript
 * import { Errors } from '@pinecone-database/pinecone';
 *
 * try {
 *   await run();
 * } catch (error) {
 *   if (error instanceof Errors.PineconeLeaseUnavailableError) {
 *     console.log(`Another writer owns ${error.key}`);
 *   }
 * }
 * ```
 */
export class PineconeLeaseUnavailableError extends BasePineconeError {
  /** The checkpoint-store key whose lease is held. */
  readonly key: string;
  /** The current holder, when the store exposes it. */
  readonly ownerId?: string;

  /**
   * @param key - The lease key.
   * @param ownerId - The writer that currently holds the lease, if known.
   * @param cause - The underlying store error, when the lease was lost.
   */
  constructor(key: string, ownerId?: string, cause?: Error) {
    super(
      ownerId
        ? `The resumable job \`${key}\` is already being written by \`${ownerId}\`. Wait for that writer to finish or release its lease before retrying.`
        : `The lease for resumable job \`${key}\` is unavailable. Another writer may be active. Retry after it finishes or raise \`lease.waitMs\`.`,
      cause,
    );
    this.name = 'PineconeLeaseUnavailableError';
    this.key = key;
    this.ownerId = ownerId;
  }
}

/**
 * A checkpoint could not be persisted or updated.
 *
 * Resume depends on a durable confirmation record, so a failed journal write
 * is surfaced instead of being treated as a successful write.
 */
export class PineconeCheckpointError extends BasePineconeError {
  /** The checkpoint-store key that could not be updated. */
  readonly key: string;

  /**
   * @param key - The checkpoint key.
   * @param message - What failed.
   * @param cause - The underlying store error.
   */
  constructor(key: string, message: string, cause?: Error) {
    super(message, cause);
    this.name = 'PineconeCheckpointError';
    this.key = key;
  }
}

/**
 * A checkpoint recorded a different document set for an existing job key.
 *
 * When per-document fingerprints are available the SDK can invalidate only
 * the changed documents and continue incrementally. This error is reserved
 * for legacy checkpoints that cannot be diffed safely.
 */
export class PineconeCheckpointMismatchError extends BasePineconeError {
  /** The checkpoint-store key that was reused. */
  readonly key: string;

  /**
   * @param key - The checkpoint key.
   * @param message - How the input differs from the recorded job.
   */
  constructor(key: string, message: string) {
    super(message);
    this.name = 'PineconeCheckpointMismatchError';
    this.key = key;
  }
}
