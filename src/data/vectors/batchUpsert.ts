import type {
  DocumentOperationsApi,
  DocumentRecord,
  Vector,
} from '../../pinecone-generated-ts-fetch/db_data';
import { X_PINECONE_API_VERSION } from '../../pinecone-generated-ts-fetch/db_data';
import type { CheckpointStore, LeaseOptions } from '../../utils/checkpoint';
import { PineconeArgumentError } from '../../errors/validation';
import type {
  BatchUpsertDocumentsError,
  BatchUpsertDocumentsResponse,
  BatchUpsertErrorMode,
} from '../documents/batchUpsertDocuments';
import { batchUpsertDocuments } from '../documents/batchUpsertDocuments';
import type { PineconeRecord, RecordMetadata } from './types';
import { VectorOperationsProvider } from './vectorOperationsProvider';

interface WrappedRecord extends DocumentRecord {
  __pineconeRecord: PineconeRecord;
}

const unwrap = <T extends RecordMetadata>(document: DocumentRecord) =>
  (document as WrappedRecord).__pineconeRecord as PineconeRecord<T>;

/**
 * One failed batch within a batched vector upsert.
 */
export interface BatchUpsertRecordsError<
  T extends RecordMetadata = RecordMetadata,
> extends Omit<BatchUpsertDocumentsError, 'documents'> {
  /** The records this batch carried, ready to be passed back in for a retry. */
  records: Array<PineconeRecord<T>>;
}

/**
 * The outcome of a batched vector upsert.
 */
export interface BatchUpsertRecordsResponse<
  T extends RecordMetadata = RecordMetadata,
> extends Omit<BatchUpsertDocumentsResponse, 'errors' | 'failedItems'> {
  /** One entry per failed batch, ordered by `batchIndex`. */
  errors: Array<BatchUpsertRecordsError<T>>;
  /** Every record from every failed batch, flattened. */
  failedItems: Array<PineconeRecord<T>>;
}

/**
 * Options for a batched vector upsert.
 *
 * The batching, timeout, failure, and durable-resume options mirror
 * {@link BatchUpsertDocumentsOptions}; only the input is different.
 */
export interface BatchUpsertRecordsOptions<
  T extends RecordMetadata = RecordMetadata,
> {
  /** The records to upsert. An empty array resolves with zero counts. */
  records: Array<PineconeRecord<T>>;
  /** Records per request, 1–1000. Defaults to 50. */
  batchSize?: number;
  /** Requests in flight at once, 1–64. Defaults to 8. */
  maxConcurrency?: number;
  /** Deadline in milliseconds for admitting new batches. */
  totalTimeout?: number;
  /** What to do when a batch fails. Defaults to `collect`. */
  onError?: BatchUpsertErrorMode;
  /**
   * Stable identifier for a durable upsert. Supplying a job key makes the call
   * resumable: confirmed record intervals are journaled in `store`.
   */
  jobKey?: string;
  /**
   * Durable checkpoint store. Defaults to a process-local in-memory store.
   * Pass a persistent implementation for cross-restart resume.
   */
  store?: CheckpointStore;
  /** Alias for `store`. */
  checkpointStore?: CheckpointStore;
  /** Whether to skip confirmed intervals. Defaults to `true`. */
  resume?: boolean;
  /** Single-writer lease options; set to `false` to disable the lease. */
  lease?: LeaseOptions | false;
  /** Convenience alias for `lease.ttlMs`. */
  leaseTtlMs?: number;
  /** Convenience alias for `lease.ownerId`. */
  leaseOwnerId?: string;
  /** Convenience alias for `lease.waitMs`. */
  leaseWaitMs?: number;
  /** Overrides the namespace configured on the Index. */
  namespace?: string;
}

/**
 * Runs a durable, resumable batched upsert for vector records.
 *
 * @internal Callers reach this through {@link Index.batchUpsert}.
 */
export class BatchUpsertRecordsCommand<
  T extends RecordMetadata = RecordMetadata,
> {
  private readonly apiProvider: VectorOperationsProvider;
  private readonly namespace: string;

  constructor(apiProvider: VectorOperationsProvider, namespace: string) {
    this.apiProvider = apiProvider;
    this.namespace = namespace;
  }

  async run(
    options: BatchUpsertRecordsOptions<T>,
  ): Promise<BatchUpsertRecordsResponse<T>> {
    if (!options || !Array.isArray(options.records)) {
      throw new PineconeArgumentError(
        'You must pass a `records` array to batchUpsert.',
      );
    }
    for (const record of options.records) {
      if (!record.id) {
        throw new PineconeArgumentError(
          'Every record must include an `id` property in order to upsert.',
        );
      }
      if (!record.values && !record.sparseValues) {
        throw new PineconeArgumentError(
          'Every record must include either `values` or `sparseValues` in order to upsert.',
        );
      }
    }

    const namespace = options.namespace ?? this.namespace;
    const api = await this.apiProvider.provide();
    // The durable batch engine confirms document-index intervals and splits
    // HTTP 413s. Wrap each vector as a document so it can be reused unchanged;
    // the adapter below writes the original records with `upsertVectors`.
    const wrapped = options.records.map(
      (record) =>
        ({
          _id: record.id,
          __pineconeRecord: record,
        }) as unknown as DocumentRecord,
    );
    const adapter = {
      upsertDocuments: async (req: {
        namespace: string;
        upsertDocumentsRequest: { documents: Array<DocumentRecord> };
      }) => {
        const records = req.upsertDocumentsRequest.documents.map((document) =>
          unwrap(document),
        );
        await api.upsertVectors({
          xPineconeApiVersion: X_PINECONE_API_VERSION,
          upsertRequest: {
            vectors: records as unknown as Array<Vector>,
            namespace: req.namespace,
          },
        });
        return { upsertedCount: records.length };
      },
    } as unknown as DocumentOperationsApi;

    const result = await batchUpsertDocuments(adapter, namespace, {
      documents: wrapped,
      batchSize: options.batchSize,
      maxConcurrency: options.maxConcurrency,
      totalTimeout: options.totalTimeout,
      onError: options.onError,
      jobKey: options.jobKey,
      store: options.store,
      checkpointStore: options.checkpointStore,
      resume: options.resume,
      lease: options.lease,
      leaseTtlMs: options.leaseTtlMs,
      leaseOwnerId: options.leaseOwnerId,
      leaseWaitMs: options.leaseWaitMs,
    });

    return {
      ...result,
      errors: result.errors.map(
        ({ documents, ...error }): BatchUpsertRecordsError<T> => ({
          ...error,
          records: documents.map((document) => unwrap<T>(document)),
        }),
      ),
      failedItems: result.failedItems.map((document) => unwrap<T>(document)),
    };
  }
}
