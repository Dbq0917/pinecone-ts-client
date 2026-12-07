import type { VectorOperationsApi } from '../../../pinecone-generated-ts-fetch/db_data';
import {
  PineconeArgumentError,
  PineconePayloadTooLargeError,
} from '../../../errors';
import {
  InMemoryCheckpointStore,
  type CheckpointStore,
} from '../../../utils/checkpoint';
import type { PineconeRecord } from '../types';
import { VectorOperationsProvider } from '../vectorOperationsProvider';
import { BatchUpsertRecordsCommand } from '../batchUpsert';

const records = (count: number): Array<PineconeRecord> =>
  Array.from({ length: count }, (_, i) => ({
    id: `record-${i}`,
    values: [i, i + 1],
  }));

type VectorCall = { namespace: string; records: Array<PineconeRecord> };

const fakeProvider = (
  handler: (call: VectorCall) => Promise<void>,
): { provider: VectorOperationsProvider; calls: Array<VectorCall> } => {
  const calls: Array<VectorCall> = [];
  const api = {
    upsertVectors: async (req: {
      upsertRequest: {
        namespace: string;
        vectors: Array<PineconeRecord>;
      };
    }) => {
      const call = {
        namespace: req.upsertRequest.namespace,
        records: req.upsertRequest.vectors,
      };
      calls.push(call);
      await handler(call);
    },
  } as unknown as VectorOperationsApi;
  return {
    provider: { provide: async () => api } as VectorOperationsProvider,
    calls,
  };
};

describe('BatchUpsertRecordsCommand', () => {
  test('writes vectors in bounded batches', async () => {
    const { provider, calls } = fakeProvider(async () => undefined);
    const command = new BatchUpsertRecordsCommand(provider, 'tenant-a');

    const result = await command.run({
      records: records(4),
      batchSize: 2,
    });

    expect(
      calls.map((call) => call.records.map((record) => record.id)),
    ).toEqual([
      ['record-0', 'record-1'],
      ['record-2', 'record-3'],
    ]);
    expect(result.upsertedCount).toEqual(4);
    expect(result.failedItems).toEqual([]);
  });

  test('bisects an oversized vector payload', async () => {
    const { provider, calls } = fakeProvider(async (call) => {
      if (call.records.length > 1) {
        throw new PineconePayloadTooLargeError({ status: 413 });
      }
    });
    const command = new BatchUpsertRecordsCommand(provider, 'tenant-a');

    const result = await command.run({
      records: records(4),
      batchSize: 4,
      jobKey: 'vector-split',
    });

    expect(result.errors).toEqual([]);
    expect(result.upsertedCount).toEqual(4);
    expect(result.splitCount).toBeGreaterThan(0);
    expect(
      calls
        .filter((call) => call.records.length === 1)
        .map((call) => call.records[0].id),
    ).toEqual(['record-0', 'record-1', 'record-2', 'record-3']);
  });

  test('validates records before sending', async () => {
    const { provider, calls } = fakeProvider(async () => undefined);
    const command = new BatchUpsertRecordsCommand(provider, 'tenant-a');

    await expect(
      command.run({
        records: [{ id: '', values: [1] }],
      }),
    ).rejects.toThrow(PineconeArgumentError);
    expect(calls).toEqual([]);
  });

  test('returns original records in failedItems and errors', async () => {
    const { provider } = fakeProvider(async (call) => {
      if (call.records.some((record) => record.id === 'record-1')) {
        throw new Error('backend rejected the batch');
      }
    });
    const command = new BatchUpsertRecordsCommand(provider, 'tenant-a');

    const result = await command.run({
      records: records(4),
      batchSize: 2,
      maxConcurrency: 1,
    });

    expect(result.failedItems.map((record) => record.id)).toEqual([
      'record-0',
      'record-1',
    ]);
    expect(result.errors[0].records.map((record) => record.id)).toEqual([
      'record-0',
      'record-1',
    ]);
    expect(result.upsertedCount).toEqual(2);
  });

  test('resumes vector progress and re-sends only a changed record', async () => {
    const { provider, calls } = fakeProvider(async () => undefined);
    const command = new BatchUpsertRecordsCommand(provider, 'tenant-a');
    const store: CheckpointStore = new InMemoryCheckpointStore();

    await command.run({
      records: records(4),
      batchSize: 2,
      jobKey: 'vector-resume',
      store,
    });
    calls.length = 0;

    const updated = records(4);
    updated[1] = { ...updated[1], metadata: { changed: true } };
    const result = await command.run({
      records: updated,
      batchSize: 2,
      jobKey: 'vector-resume',
      store,
    });

    expect(
      calls.flatMap((call) => call.records.map((record) => record.id)),
    ).toEqual(['record-1']);
    expect(result.skippedCount).toEqual(3);
    expect(result.invalidatedCount).toEqual(1);
  });

  test('stops vector writes after the retry budget is exhausted', async () => {
    const { provider, calls } = fakeProvider(async (call) => {
      if (call.records[0].id === 'record-0') {
        throw new Error('quota exhausted');
      }
    });
    const command = new BatchUpsertRecordsCommand(provider, 'tenant-a');

    const result = await command.run({
      records: records(4),
      batchSize: 1,
      maxConcurrency: 1,
      maxRetries: 1,
      jobKey: 'vector-retry',
      store: new InMemoryCheckpointStore(),
    });

    expect(calls).toHaveLength(2);
    expect(result.stoppedAtBatch).toEqual(1);
    expect(result.errors[0].attempts).toEqual(2);
    expect(
      result.errors.slice(1).every((error) => error.disposition === 'unsent'),
    ).toBe(true);
  });
});
