import {
  InMemoryCheckpointStore,
  addInterval,
  acquireLease,
  fingerprintDocuments,
  fingerprintValue,
  mergeIntervals,
  unconfirmedRanges,
} from '../checkpoint';
import { PineconeLeaseUnavailableError } from '../../errors';

describe('checkpoint intervals', () => {
  test('merges overlapping and adjacent intervals', () => {
    expect(
      mergeIntervals([
        [4, 8],
        [0, 2],
        [2, 4],
        [6, 10],
      ]),
    ).toEqual([[0, 10]]);
  });

  test('addInterval reports when the journal did not change', () => {
    const first = addInterval([], [0, 4]);
    expect(first).toEqual({ intervals: [[0, 4]], changed: true });

    const second = addInterval(first.intervals, [1, 3]);
    expect(second).toEqual({ intervals: [[0, 4]], changed: false });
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
    await store.set('job-2:lease', {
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
