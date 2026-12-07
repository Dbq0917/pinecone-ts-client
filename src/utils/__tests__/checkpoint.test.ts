import {
  InMemoryCheckpointStore,
  addInterval,
  acquireLease,
  fingerprintBatches,
  fingerprintDocuments,
  fingerprintValue,
  normalizeCheckpoint,
  subtractIntervals,
  unconfirmedRanges,
} from '../checkpoint';
import { PineconeLeaseUnavailableError } from '../../errors';

describe('checkpoint intervals', () => {
  test('merges overlapping and adjacent intervals', () => {
    expect(addInterval([], [4, 8]).intervals).toEqual([[4, 8]]);
    expect(
      addInterval(
        [
          [0, 2],
          [2, 4],
        ],
        [6, 10],
      ).intervals,
    ).toEqual([
      [0, 4],
      [6, 10],
    ]);
  });

  test('unconfirmedRanges subtracts confirmed work', () => {
    expect(
      unconfirmedRanges(
        [0, 10],
        [
          [0, 3],
          [5, 7],
        ],
      ),
    ).toEqual([
      [3, 5],
      [7, 10],
    ]);
  });

  test('subtractIntervals invalidates exactly changed ranges', () => {
    expect(
      subtractIntervals(
        [[0, 10]],
        [
          [2, 3],
          [7, 8],
        ],
      ),
    ).toEqual([
      [0, 2],
      [3, 7],
      [8, 10],
    ]);
  });
});

describe('checkpoint fingerprints', () => {
  test('changes when document content changes', () => {
    const documents = [{ _id: 'a', title: 'A' }];
    expect(fingerprintDocuments(documents)).not.toEqual(
      fingerprintDocuments([{ _id: 'a', title: 'B' }]),
    );
  });

  test('is stable across key order', () => {
    expect(fingerprintValue({ a: 1, b: 2 })).toEqual(
      fingerprintValue({ b: 2, a: 1 }),
    );
  });

  test('batch fingerprints change only for the changed batch', () => {
    expect(fingerprintBatches([1, 2, 3, 4], 2)).toEqual({
      '0': fingerprintValue({ documents: [1, 2] }),
      '1': fingerprintValue({ documents: [3, 4] }),
    });
  });
});

describe('legacy checkpoint formats', () => {
  test.each([
    [{ lastCompletedBatch: 2 }, 3],
    [{ completedBatch: 2 }, 3],
    [{ nextBatch: 3 }, 3],
    [{ completedBatches: [0, 1, 2] }, 3],
    [2, 3],
    [JSON.stringify({ lastCompletedBatch: 2 }), 3],
  ])('reads %p as three confirmed records', (value, skipped) => {
    const checkpoint = normalizeCheckpoint(value, 'job', 'fingerprint', 5, 1);
    expect(checkpoint?.confirmed).toEqual([[0, skipped]]);
  });
});

describe('checkpoint lease', () => {
  test('allows exactly one writer at a time', async () => {
    const store = new InMemoryCheckpointStore();
    const first = await acquireLease(store, 'job-1', {
      ttlMs: 1_000,
      ownerId: 'writer-a',
    });

    await expect(
      acquireLease(store, 'job-1', { ttlMs: 1_000, ownerId: 'writer-b' }),
    ).rejects.toThrow(PineconeLeaseUnavailableError);

    await first.release();
    const second = await acquireLease(store, 'job-1', {
      ttlMs: 1_000,
      ownerId: 'writer-b',
    });
    expect(second.ownerId).toEqual('writer-b');
    await second.release();
  });

  test('takes over an expired lease', async () => {
    const store = new InMemoryCheckpointStore();
    store.set('job-2:lease', {
      ownerId: 'stale',
      token: 'stale-token',
      expiresAt: Date.now() - 1,
      active: true,
      updatedAt: Date.now() - 2,
    });

    const lease = await acquireLease(store, 'job-2', {
      ttlMs: 1_000,
      ownerId: 'new-writer',
    });
    expect(lease.ownerId).toEqual('new-writer');
    await lease.release();
  });
});
