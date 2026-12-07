import type {
  DocumentOperationsApi,
  DocumentRecord,
} from '../../../pinecone-generated-ts-fetch/db_data';
import { PineconeLeaseUnavailableError } from '../../../errors';
import {
  InMemoryCheckpointStore,
  acquireLease,
} from '../../../utils/checkpoint';
import { batchUpsertDocuments } from '../batchUpsertDocuments';

const namespace = 'tenant-a';

const docs = (count: number, offset = 0): Array<DocumentRecord> =>
  Array.from({ length: count }, (_, i) => ({
    _id: `doc-${i + offset}`,
    title: `Document ${i + offset}`,
  }));

type UpsertCall = { namespace: string; documents: Array<DocumentRecord> };

const fakeApi = (
  handler: (call: UpsertCall) => Promise<{ upsertedCount: number }>,
): { api: DocumentOperationsApi; calls: Array<UpsertCall> } => {
  const calls: Array<UpsertCall> = [];
  const api = {
    upsertDocuments: (req: {
      namespace: string;
      upsertDocumentsRequest: { documents: Array<DocumentRecord> };
    }) => {
      const call = {
        namespace: req.namespace,
        documents: req.upsertDocumentsRequest.documents,
      };
      calls.push(call);
      return handler(call);
    },
  } as unknown as DocumentOperationsApi;
  return { api, calls };
};

const alwaysSucceeds = (call: UpsertCall) =>
  Promise.resolve({ upsertedCount: call.documents.length });

describe('batchUpsertDocuments durable resume', () => {
  test('a later run sends only intervals that were not confirmed', async () => {
    const store = new InMemoryCheckpointStore();
    const documents = docs(4);
    let failDoc2 = true;
    const { api, calls } = fakeApi((call) =>
      failDoc2 && call.documents.some((document) => document._id === 'doc-2')
        ? Promise.reject(new Error('interrupted'))
        : alwaysSucceeds(call),
    );

    const first = await batchUpsertDocuments(api, namespace, {
      documents,
      batchSize: 1,
      jobKey: 'catalog-import',
      store,
    });
    expect(first.failedItems.map((document) => document._id)).toEqual([
      'doc-2',
    ]);
    expect(first.skippedCount).toEqual(0);

    failDoc2 = false;
    calls.length = 0;
    const second = await batchUpsertDocuments(api, namespace, {
      documents,
      batchSize: 1,
      jobKey: 'catalog-import',
      store,
    });

    expect(second.resumed).toEqual(true);
    expect(second.skippedCount).toEqual(3);
    expect(calls.map((call) => call.documents.map((d) => d._id))).toEqual([
      ['doc-2'],
    ]);
    expect(second.failedCount).toEqual(0);
    expect(second.confirmedRanges).toEqual([[0, 4]]);

    const journal = await store.get<{ complete: boolean }>('catalog-import');
    expect(journal?.complete).toEqual(true);
  });

  test('changed content invalidates the old confirmation and sends only the changed document', async () => {
    const store = new InMemoryCheckpointStore();
    const original = docs(4);
    const { api, calls } = fakeApi(alwaysSucceeds);

    await batchUpsertDocuments(api, namespace, {
      documents: original,
      batchSize: 2,
      jobKey: 'incremental-catalog',
      store,
    });
    expect(calls).toHaveLength(2);

    calls.length = 0;
    const changed = [
      original[0],
      original[1],
      { ...original[2], title: 'Document 2 revised' },
      original[3],
    ];
    const result = await batchUpsertDocuments(api, namespace, {
      documents: changed,
      batchSize: 2,
      jobKey: 'incremental-catalog',
      store,
    });

    expect(calls.map((call) => call.documents.map((d) => d._id))).toEqual([
      ['doc-2'],
    ]);
    expect(result.skippedCount).toEqual(3);
    expect(result.invalidatedCount).toEqual(1);
    expect(result.confirmedRanges).toEqual([[0, 4]]);

    const journal = await store.get<{
      itemFingerprints?: Record<string, string>;
    }>('incremental-catalog');
    expect(Object.keys(journal?.itemFingerprints ?? {}).sort()).toEqual([
      'doc-0',
      'doc-1',
      'doc-2',
      'doc-3',
    ]);
  });

  test('stops after the configured retries and reports the batch that stopped it', async () => {
    const { api, calls } = fakeApi((call) =>
      call.documents[0]._id === 'doc-0'
        ? Promise.reject(new Error('quota exhausted'))
        : alwaysSucceeds(call),
    );

    const result = await batchUpsertDocuments(api, namespace, {
      documents: docs(5),
      batchSize: 1,
      maxConcurrency: 1,
      maxRetries: 2,
      jobKey: 'retry-budget',
      store: new InMemoryCheckpointStore(),
    });

    expect(calls).toHaveLength(3);
    expect(result.stoppedAtBatchIndex).toEqual(0);
    expect(result.stoppedAtBatch).toEqual(1);
    expect(result.errors[0].attempts).toEqual(3);
    expect(result.errors.slice(1).map((error) => error.batchIndex)).toEqual([
      1, 2, 3, 4,
    ]);
    expect(result.errors.slice(1).map((error) => error.disposition)).toEqual([
      'unsent',
      'unsent',
      'unsent',
      'unsent',
    ]);
  });

  test('stops immediately when quota is exhausted even without an explicit retry budget', async () => {
    const { api, calls } = fakeApi(() =>
      Promise.reject(
        new Error(
          'A call to https://example.test/vectors/upsert returned HTTP status 429. quota exhausted',
        ),
      ),
    );

    const result = await batchUpsertDocuments(api, namespace, {
      documents: docs(5),
      batchSize: 1,
      maxConcurrency: 1,
      jobKey: 'quota-job',
      store: new InMemoryCheckpointStore(),
    });

    expect(calls).toHaveLength(1);
    expect(result.stoppedAtBatch).toEqual(1);
    expect(result.errors.map((error) => error.disposition)).toEqual([
      'rejected',
      'unsent',
      'unsent',
      'unsent',
      'unsent',
    ]);
  });

  test('can keep collecting after retries when stopOnRetryExhausted is false', async () => {
    const { api, calls } = fakeApi((call) =>
      call.documents[0]._id === 'doc-0'
        ? Promise.reject(new Error('transient'))
        : alwaysSucceeds(call),
    );

    const result = await batchUpsertDocuments(api, namespace, {
      documents: docs(5),
      batchSize: 1,
      maxConcurrency: 1,
      maxRetries: 1,
      stopOnRetryExhausted: false,
      jobKey: 'collect-retry',
      store: new InMemoryCheckpointStore(),
    });

    expect(calls.map((call) => call.documents[0]._id)).toEqual([
      'doc-0',
      'doc-0',
      'doc-1',
      'doc-2',
      'doc-3',
      'doc-4',
    ]);
    expect(result.stoppedAtBatchIndex).toBeUndefined();
    expect(result.errors[0].attempts).toEqual(2);
    expect(result.upsertedCount).toEqual(4);
  });

  test('resumes a legacy checkpoint that only stored a completed batch number', async () => {
    const store = new InMemoryCheckpointStore();
    store.set('legacy-job', { lastCompletedBatch: 2, batchSize: 1 });
    const { api, calls } = fakeApi(alwaysSucceeds);

    const result = await batchUpsertDocuments(api, namespace, {
      documents: docs(5),
      batchSize: 1,
      jobKey: 'legacy-job',
      store,
    });

    expect(result.resumed).toEqual(true);
    expect(result.skippedCount).toEqual(3);
    expect(calls.map((call) => call.documents[0]._id)).toEqual([
      'doc-3',
      'doc-4',
    ]);
    expect(result.confirmedRanges).toEqual([[0, 5]]);
  });

  test('recognizes a checkpoint whose value is a bare completed batch number', async () => {
    const store = new InMemoryCheckpointStore();
    store.set('bare-batch-job', 1);
    const { api, calls } = fakeApi(alwaysSucceeds);

    const result = await batchUpsertDocuments(api, namespace, {
      documents: docs(4),
      batchSize: 2,
      jobKey: 'bare-batch-job',
      store,
    });

    expect(result.skippedCount).toEqual(4);
    expect(calls).toEqual([]);
  });

  test('merges progress stored under the primary and legacy alias keys', async () => {
    const store = new InMemoryCheckpointStore();
    store.set('split-progress', { lastCompletedBatch: 1 });
    store.set('split-progress:checkpoint', { lastCompletedBatch: 3 });
    const { api, calls } = fakeApi(alwaysSucceeds);

    const result = await batchUpsertDocuments(api, namespace, {
      documents: docs(5),
      batchSize: 1,
      jobKey: 'split-progress',
      store,
    });

    expect(result.skippedCount).toEqual(4);
    expect(calls.map((call) => call.documents[0]._id)).toEqual(['doc-4']);
    expect(store.get('split-progress:checkpoint')).toBeUndefined();
  });

  test('does not trust a legacy batch number when its recorded checksum changed', async () => {
    const store = new InMemoryCheckpointStore();
    store.set('legacy-mismatch', {
      lastCompletedBatch: 2,
      batchSize: 1,
      checksum: 'old-content',
    });
    const { api, calls } = fakeApi(alwaysSucceeds);

    const result = await batchUpsertDocuments(api, namespace, {
      documents: docs(5),
      batchSize: 1,
      jobKey: 'legacy-mismatch',
      store,
    });

    expect(result.resumed).toEqual(false);
    expect(result.invalidatedCount).toEqual(3);
    expect(calls.map((call) => call.documents[0]._id)).toEqual([
      'doc-0',
      'doc-1',
      'doc-2',
      'doc-3',
      'doc-4',
    ]);
  });

  test('a batch checksum mismatch invalidates only that batch', async () => {
    const store = new InMemoryCheckpointStore();
    const documents = docs(6);
    const { api, calls } = fakeApi(alwaysSucceeds);

    await batchUpsertDocuments(api, namespace, {
      documents,
      batchSize: 2,
      jobKey: 'batch-hash-job',
      store,
    });

    const journal = store.get<Record<string, unknown>>('batch-hash-job') ?? {};
    delete (journal as { itemFingerprints?: unknown }).itemFingerprints;
    store.set('batch-hash-job', journal);

    calls.length = 0;
    const changed = [
      documents[0],
      documents[1],
      { ...documents[2], title: 'Document 2 revised' },
      { ...documents[3], title: 'Document 3 revised' },
      documents[4],
      documents[5],
    ];
    const result = await batchUpsertDocuments(api, namespace, {
      documents: changed,
      batchSize: 2,
      jobKey: 'batch-hash-job',
      store,
    });

    expect(calls.map((call) => call.documents.map((d) => d._id))).toEqual([
      ['doc-2', 'doc-3'],
    ]);
    expect(result.skippedCount).toEqual(4);
    expect(result.invalidatedCount).toEqual(2);
  });

  test('per-document fingerprints still detect changes when the whole-input hash is absent', async () => {
    const store = new InMemoryCheckpointStore();
    const original = docs(4);
    const { api, calls } = fakeApi(alwaysSucceeds);
    await batchUpsertDocuments(api, namespace, {
      documents: original,
      batchSize: 2,
      jobKey: 'item-hash-job',
      store,
    });

    const journal = store.get<Record<string, unknown>>('item-hash-job') ?? {};
    delete journal.fingerprint;
    journal.complete = true;
    store.set('item-hash-job', journal);

    calls.length = 0;
    const changed = [
      original[0],
      original[1],
      original[2],
      { ...original[3], title: 'Document 3 revised' },
    ];
    const result = await batchUpsertDocuments(api, namespace, {
      documents: changed,
      batchSize: 2,
      jobKey: 'item-hash-job',
      store,
    });

    expect(calls.map((call) => call.documents.map((d) => d._id))).toEqual([
      ['doc-3'],
    ]);
    expect(result.skippedCount).toEqual(3);
  });

  test('rejects when another writer holds the job lease', async () => {
    const store = new InMemoryCheckpointStore();
    const lease = await acquireLease(store, 'leased-job', {
      ttlMs: 5_000,
      ownerId: 'other-writer',
    });
    const { api, calls } = fakeApi(alwaysSucceeds);

    await expect(
      batchUpsertDocuments(api, namespace, {
        documents: docs(2),
        jobKey: 'leased-job',
        store,
      }),
    ).rejects.toThrow(PineconeLeaseUnavailableError);
    expect(calls).toEqual([]);
    await lease.release();
  });
});
