import { assertValidUpsertRecords } from '../../vectors/upsertValidation';
import { PineconeArgumentError } from '../../../errors';
import type { PineconeRecord } from '../../vectors/types';

const expectInvalid = (records: Array<PineconeRecord>, message: string) => {
  expect(() => assertValidUpsertRecords(records)).toThrow(
    PineconeArgumentError,
  );
  expect(() => assertValidUpsertRecords(records)).toThrow(message);
};

describe('assertValidUpsertRecords', () => {
  test('accepts a well-formed batch', () => {
    expect(() =>
      assertValidUpsertRecords([
        { id: '1', values: [0.1, -0.2, 3] },
        {
          id: '2',
          values: [1],
          sparseValues: { indices: [0, 5], values: [0.1, -0.1] },
          metadata: {
            genre: 'drama',
            rating: 4.5,
            fresh: true,
            tags: ['a', 'b'],
            note: '中文',
          },
        },
        { id: '3', sparseValues: { indices: [], values: [] } },
      ]),
    ).not.toThrow();
  });

  test('accepts -0 and tiny-but-nonzero components', () => {
    expect(() =>
      assertValidUpsertRecords([{ id: '1', values: [-0, 1e-7, 0] }]),
    ).not.toThrow();
  });

  test('rejects a null record with its index', () => {
    expectInvalid(
      [{ id: '1', values: [1] }, null as unknown as PineconeRecord],
      'Invalid record at index 1: each record must be an object',
    );
  });

  describe('values', () => {
    test('rejects NaN with record index, id, and component index', () => {
      expectInvalid(
        [
          { id: '1', values: [0.1, 0.2] },
          { id: 'vec-17311', values: [0.5, NaN, 0.5] },
        ],
        'Invalid record at index 1 (id: "vec-17311"): `values[1]` must be a finite number, but received NaN.',
      );
    });

    test('rejects Infinity and null components', () => {
      expectInvalid(
        [{ id: '1', values: [Infinity] }],
        '`values[0]` must be a finite number, but received Infinity',
      );
      expectInvalid(
        [{ id: '1', values: [null, 1] as unknown as Array<number> }],
        '`values[0]` must be a finite number, but received null',
      );
    });

    test('rejects string components', () => {
      expectInvalid(
        [{ id: '1', values: ['0.5', 1] as unknown as Array<number> }],
        '`values[0]` must be a finite number, but received "0.5"',
      );
    });

    test('rejects an empty values array', () => {
      expectInvalid(
        [{ id: '1', values: [] }],
        '`values` must contain at least one component.',
      );
    });

    test('rejects all-zero vectors the server would reject', () => {
      expectInvalid(
        [{ id: '1', values: [0, 0, 0] }],
        'must contain at least one component with magnitude >= 1e-8',
      );
      expectInvalid(
        [{ id: '1', values: [1e-9, -1e-9] }],
        'must contain at least one component with magnitude >= 1e-8',
      );
    });

    test('rejects typed arrays with an actionable message', () => {
      expectInvalid(
        [
          {
            id: '1',
            // @ts-ignore
            values: new Float32Array([0.5, 0.5]),
          },
        ],
        '`values` must be a plain array of finite numbers',
      );
    });
  });

  describe('sparseValues', () => {
    test('rejects duplicate indices with both positions', () => {
      expectInvalid(
        [
          {
            id: '1',
            sparseValues: { indices: [7, 3, 7], values: [1, 2, 3] },
          },
        ],
        '`sparseValues.indices[2]` duplicates the sparse index 7 first seen at `sparseValues.indices[0]`',
      );
    });

    test('rejects mismatched indices/values lengths', () => {
      expectInvalid(
        [{ id: '1', sparseValues: { indices: [1, 2], values: [1] } }],
        '`sparseValues.indices` (length 2) and `sparseValues.values` (length 1) must have the same length.',
      );
    });

    test('rejects negative and non-integer indices', () => {
      expectInvalid(
        [{ id: '1', sparseValues: { indices: [-1], values: [1] } }],
        '`sparseValues.indices[0]` must be a non-negative integer, but received -1',
      );
      expectInvalid(
        [{ id: '1', sparseValues: { indices: [1.5], values: [1] } }],
        '`sparseValues.indices[0]` must be a non-negative integer, but received 1.5',
      );
    });

    test('rejects NaN sparse values', () => {
      expectInvalid(
        [{ id: '1', sparseValues: { indices: [1], values: [NaN] } }],
        '`sparseValues.values[0]` must be a finite number, but received NaN',
      );
    });
  });

  describe('metadata', () => {
    test('rejects nested objects with the field name', () => {
      expectInvalid(
        [
          {
            id: '1',
            values: [1],
            // @ts-ignore
            metadata: { ok: 1, nested: { deep: true } },
          },
        ],
        'Invalid record at index 0 (id: "1"): `metadata["nested"]` must be a string, number, boolean, or array of strings, but received a nested object',
      );
    });

    test('rejects null metadata values', () => {
      expectInvalid(
        [
          {
            id: '1',
            values: [1],
            // @ts-ignore
            metadata: { field: null },
          },
        ],
        '`metadata["field"]` must be a string, number, boolean, or array of strings, but received null',
      );
    });

    test('rejects NaN and Infinity metadata numbers', () => {
      expectInvalid(
        [{ id: '1', values: [1], metadata: { score: NaN } }],
        '`metadata["score"]` must be a finite number, but received NaN',
      );
      expectInvalid(
        [{ id: '1', values: [1], metadata: { score: Infinity } }],
        '`metadata["score"]` must be a finite number, but received Infinity',
      );
    });

    test('rejects non-string list elements with the element index', () => {
      expectInvalid(
        [
          {
            id: '1',
            values: [1],
            // @ts-ignore
            metadata: { tags: ['a', 2, 'b'] },
          },
        ],
        '`metadata["tags"][1]` must be a string (metadata lists may only contain strings), but received 2',
      );
    });

    test('rejects bigint metadata values instead of crashing in JSON.stringify', () => {
      expectInvalid(
        [
          {
            id: '1',
            values: [1],
            // @ts-ignore
            metadata: { big: 10n },
          },
        ],
        '`metadata["big"]` must be a string, number, boolean, or array of strings',
      );
    });

    test('rejects $-prefixed metadata field names', () => {
      expectInvalid(
        [{ id: '1', values: [1], metadata: { $gt: 5 } }],
        "metadata field names may not begin with '$'",
      );
    });

    test('allows undefined metadata values, which are dropped on the wire', () => {
      expect(() =>
        assertValidUpsertRecords([
          // @ts-ignore
          { id: '1', values: [1], metadata: { dropped: undefined } },
        ]),
      ).not.toThrow();
    });
  });
});
