import type {
  DocumentOperationsApi,
  DocumentRecord,
} from '../../../pinecone-generated-ts-fetch/db_data';
import {
  PineconeCheckpointMismatchError,
  PineconeLeaseUnavailableError,
  PineconePayloadTooLargeError,
} from '../../../errors';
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

  test('a payload-too-large rejection is split and retried until accepted', async () => {
    const { api, calls } = fakeApi((call) =>
      call.documents.length > 2
        ? Promise.reject(
            new PineconePayloadTooLargeError({
              status: 413,
              url: 'https://example.test/upsert',
            }),
          )
        : alwaysSucceeds(call),
    );

    const response = await batchUpsertDocuments(api, namespace, {
      documents: docs(6),
      batchSize: 6,
      jobKey: 'split-job',
      store: new InMemoryCheckpointStore(),
    });

    expect(response.errors).toEqual([]);
    expect(response.upsertedCount).toEqual(6);
    expect(response.splitCount).toBeGreaterThan(0);
    const accepted = calls.filter((call) => call.documents.length <= 2);
    expect(accepted.length).toBeGreaterThan(0);
    expect(
      accepted.flatMap((call) => call.documents.map((d) => d._id)),
    ).toEqual(['doc-0', 'doc-1', 'doc-2', 'doc-3', 'doc-4', 'doc-5']);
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

  test('rejects a reused job key with different input', async () => {
    const store = new InMemoryCheckpointStore();
    const { api } = fakeApi(alwaysSucceeds);
    await batchUpsertDocuments(api, namespace, {
      documents: docs(2),
      jobKey: 'reused-key',
      store,
    });

    await expect(
      batchUpsertDocuments(api, namespace, {
        documents: docs(3),
        jobKey: 'reused-key',
        store,
      }),
    ).rejects.toThrow(PineconeCheckpointMismatchError);
  });
});
