import { createHash } from 'crypto';
import {
  estimateUpsertBodySize,
  serializeUpsertRequest,
  upsertRequestByteStream,
} from '../../vectors/upsertSerializer';
import { UpsertRequestToJSON } from '../../../pinecone-generated-ts-fetch/db_data';
import type { PineconeRecord } from '../../vectors/types';

const generatedPipeline = (records: Array<PineconeRecord>, namespace?) =>
  JSON.stringify(
    UpsertRequestToJSON({ vectors: records as any, namespace } as any),
  );

const expectByteIdentical = (records: Array<PineconeRecord>, namespace?) => {
  const expected = generatedPipeline(records, namespace);
  const actual = serializeUpsertRequest(records, namespace);
  expect(actual).toBe(expected);
  expect(createHash('sha1').update(actual).digest('hex')).toBe(
    createHash('sha1').update(expected).digest('hex'),
  );
};

describe('serializeUpsertRequest', () => {
  test('matches the generated pipeline byte-for-byte on tricky scalars', () => {
    const records: Array<PineconeRecord> = [
      {
        id: 'neg-zero',
        values: [-0, 1e-7, 1e21, 0.30000000000000004, 9007199254740992],
      },
      {
        id: `long-${'id'.repeat(5000)}`,
        values: [0.1],
        metadata: { note: '中文元数据，带 emoji 🎉 和 "引号" \\ 反斜杠' },
      },
      {
        id: 'sparse',
        sparseValues: { indices: [3, 17, 1024], values: [0.5, -0, 1e-7] },
      },
      {
        id: 'dense-and-sparse',
        values: [1, 2, 3],
        sparseValues: { indices: [1], values: [2] },
        metadata: { tags: ['a', 'b', '中文'], active: true, score: 4.5 },
      },
    ];
    expectByteIdentical(records, 'test-namespace');
  });

  test('drops undefined fields exactly like the generated pipeline', () => {
    const records: Array<PineconeRecord> = [
      { id: '1', values: [1] },
      // @ts-ignore - deliberately pass undefined fields
      { id: '2', values: [1], metadata: { dropped: undefined, kept: 1 } },
      // @ts-ignore - undefined values with sparseValues present
      {
        id: '3',
        values: undefined,
        sparseValues: { indices: [1], values: [2] },
      },
    ];
    expectByteIdentical(records, 'ns');
    // namespace undefined drops the key entirely
    expectByteIdentical(records, undefined);
  });

  test('ignores extra record keys and normalizes key order', () => {
    const scrambled = {
      metadata: { b: 1, a: 'x' },
      values: [1, 2],
      id: 'scrambled',
      extraField: 'must not appear',
      another: { nested: true },
    };
    // @ts-ignore - extra fields are not part of the public type
    expectByteIdentical([scrambled], 'ns');
    const body = serializeUpsertRequest([scrambled as any], 'ns');
    expect(body).toBe(
      '{"vectors":[{"id":"scrambled","values":[1,2],"metadata":{"b":1,"a":"x"}}],"namespace":"ns"}',
    );
  });

  test('preserves integer-like metadata key ordering', () => {
    const records: Array<PineconeRecord> = [
      // @ts-ignore - integer-like keys are unusual but legal
      { id: '1', values: [1], metadata: { '10': 'a', '2': 'b', z: 'c' } },
    ];
    expectByteIdentical(records, 'ns');
  });

  test('matches on non-ASCII namespaces and empty-string ids', () => {
    const records: Array<PineconeRecord> = [{ id: '', values: [1] }];
    expectByteIdentical(records, '命名空间-🎉');
  });

  test('matches the generated pipeline on a large deterministic batch', () => {
    // Deterministic PRNG so the batch is reproducible.
    let state = 42;
    const random = () => {
      state = (state * 1103515245 + 12345) % 2147483648;
      return state / 2147483648;
    };
    const records: Array<PineconeRecord> = [];
    for (let i = 0; i < 20000; i++) {
      const values: Array<number> = [];
      for (let d = 0; d < 16; d++) {
        values.push(random() * 2 - 1);
      }
      records.push({
        id: `record-${i}-${'x'.repeat(i % 64)}`,
        values,
        sparseValues:
          i % 3 === 0
            ? { indices: [i, i + 1, i + 100], values: [random(), -0, 1e-7] }
            : undefined,
        metadata: {
          genre: `genre-${i % 8}`,
          title: i % 5 === 0 ? `标题 ${i}` : `title ${i}`,
          rating: random() * 5,
          year: 1950 + (i % 75),
          fresh: i % 2 === 0,
          tags: [`tag-${i % 4}`, '中文'],
        },
      });
    }
    expectByteIdentical(records, 'bulk-namespace');
  });
});

const collectStream = async (
  stream: ReadableStream<Uint8Array>,
): Promise<string> => {
  const reader = stream.getReader();
  const chunks: Array<Uint8Array> = [];
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
  }
  const total = chunks.reduce((sum, chunk) => sum + chunk.length, 0);
  const bytes = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.length;
  }
  return new TextDecoder().decode(bytes);
};

describe('upsertRequestByteStream', () => {
  const makeRecords = (count: number): Array<PineconeRecord> => {
    const records: Array<PineconeRecord> = [];
    for (let i = 0; i < count; i++) {
      records.push({
        id: `rec-${i}`,
        values: [0.1 * i, -0, 1e-7],
        sparseValues:
          i % 2 === 0
            ? { indices: [i, i + 1], values: [0.5, 0.25] }
            : undefined,
        metadata: { title: `标题 ${i}`, score: i * 1.5, tags: ['中文'] },
      });
    }
    return records;
  };

  test('produces bytes identical to serializeUpsertRequest across chunk boundaries', async () => {
    // 2500 records spans three 1024-record chunks.
    const records = makeRecords(2500);
    const expected = serializeUpsertRequest(records, 'ns');
    const actual = await collectStream(upsertRequestByteStream(records, 'ns'));
    expect(actual).toBe(expected);
  });

  test('matches the generated pipeline bytes when namespace is omitted', async () => {
    const records = makeRecords(1100);
    const expected = generatedPipeline(records, undefined);
    const actual = await collectStream(
      upsertRequestByteStream(records, undefined),
    );
    expect(actual).toBe(expected);
  });

  test('handles a batch smaller than one chunk', async () => {
    const records = makeRecords(3);
    const expected = serializeUpsertRequest(records, 'ns');
    const actual = await collectStream(upsertRequestByteStream(records, 'ns'));
    expect(actual).toBe(expected);
  });
});

describe('estimateUpsertBodySize', () => {
  test('returns 0 for an empty batch', () => {
    expect(estimateUpsertBodySize([])).toBe(0);
  });

  test('estimates uniform batches within a reasonable factor', () => {
    const records: Array<PineconeRecord> = [];
    for (let i = 0; i < 5000; i++) {
      records.push({
        id: `rec-${i}`,
        values: [0.1, 0.2, 0.3],
        metadata: { a: 'x'.repeat(100) },
      });
    }
    const actual = serializeUpsertRequest(records, 'ns').length;
    const estimate = estimateUpsertBodySize(records);
    expect(estimate).toBeGreaterThan(actual);
    expect(estimate).toBeLessThan(actual * 2);
  });
});
