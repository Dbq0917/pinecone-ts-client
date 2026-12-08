import { UpsertCommand } from '../../vectors/upsert';
import { VectorOperationsProvider } from '../../vectors/vectorOperationsProvider';
import { PineconeConfiguration } from '../../vectors/types';
import { X_PINECONE_API_VERSION } from '../../../pinecone-generated-ts-fetch/db_data/api_version';
import { UPSERT_STREAM_THRESHOLD_BYTES } from '../../vectors/upsertSerializer';

let mockFetch: jest.Mock;
const mockHostUrl = 'https://host-url.io';
const mockNamespace = 'mock-namespace';

const setupCmd = (
  response: object,
  additionalHeaders?: Record<string, string>,
) => {
  mockFetch = jest.fn().mockResolvedValue({
    ok: true,
    status: 200,
    json: async () => response,
    text: async () => JSON.stringify(response),
  });
  const VectorProvider = {
    provideHostUrl: async () => mockHostUrl,
  } as VectorOperationsProvider;

  const config = {
    apiKey: 'api-key-test',
    fetchApi: mockFetch,
    additionalHeaders,
  } as PineconeConfiguration;

  const cmd = new UpsertCommand(VectorProvider, mockNamespace, config);

  return { cmd, mockFetch };
};

describe('upsert', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  test('posts the serialized upsert request to the vectors endpoint', async () => {
    const { cmd, mockFetch } = setupCmd({ upsertedCount: 1 });

    const returned = await cmd.run({
      records: [{ id: '1', values: [1, 2, 3] }],
    });

    expect(returned).toBe(void 0);
    expect(mockFetch).toHaveBeenCalledWith(
      `${mockHostUrl}/vectors/upsert`,
      expect.objectContaining({
        method: 'POST',
        body: JSON.stringify({
          vectors: [{ id: '1', values: [1, 2, 3] }],
          namespace: mockNamespace,
        }),
      }),
    );
  });

  test('sends the pinned API version, api key, and JSON content type', async () => {
    const { cmd, mockFetch } = setupCmd({});

    await cmd.run({ records: [{ id: '1', values: [1, 2, 3] }] });

    expect(mockFetch).toHaveBeenCalledWith(
      `${mockHostUrl}/vectors/upsert`,
      expect.objectContaining({
        headers: expect.objectContaining({
          'Api-Key': 'api-key-test',
          'X-Pinecone-Api-Version': X_PINECONE_API_VERSION,
          'Content-Type': 'application/json',
        }),
      }),
    );
  });

  test('uses namespace from options when provided', async () => {
    const { cmd, mockFetch } = setupCmd({});

    await cmd.run({
      records: [{ id: '1', values: [1, 2, 3] }],
      namespace: 'custom-namespace',
    });

    expect(mockFetch).toHaveBeenCalledWith(
      `${mockHostUrl}/vectors/upsert`,
      expect.objectContaining({
        body: JSON.stringify({
          vectors: [{ id: '1', values: [1, 2, 3] }],
          namespace: 'custom-namespace',
        }),
      }),
    );
  });

  test('throw error if records array is empty', async () => {
    const { cmd } = setupCmd({});
    const toThrow = async () => {
      // @ts-ignore
      await cmd.run({ records: [] });
    };
    await expect(toThrow()).rejects.toThrow(
      'Must pass in at least 1 record to upsert.',
    );
  });

  test('throw located error for a null record entry', async () => {
    const { cmd, mockFetch } = setupCmd({});
    const toThrow = async () => {
      // @ts-ignore
      await cmd.run({ records: [{ id: '1', values: [1] }, null] });
    };
    await expect(toThrow()).rejects.toThrow(
      'Invalid record at index 1: each record must be an object',
    );
    expect(mockFetch).not.toHaveBeenCalled();
  });

  test('throw error if id is empty', async () => {
    const { cmd } = setupCmd({});

    // Missing `id` property
    const toThrow = async () => {
      // @ts-ignore
      await cmd.run({ records: [{ values: [1, 2, 3] }] });
    };
    await expect(toThrow()).rejects.toThrow(
      'Every record must include an `id` property in order to upsert.',
    );
  });

  test('throw error if values and sparseValues are empty', () => {
    const { cmd } = setupCmd({});
    const toThrow = async () => {
      // @ts-ignore
      await cmd.run({ records: [{ id: '1' }] });
    };
    expect(toThrow()).rejects.toThrow(
      'Every record must include either `values` or `sparseValues` in order to upsert.',
    );
  });

  test('rejects records with NaN values before sending', async () => {
    const { cmd, mockFetch } = setupCmd({});

    const toThrow = async () => {
      await cmd.run({
        records: [
          { id: '1', values: [1, 2, 3] },
          { id: 'bad', values: [0.5, NaN, 0.5] },
        ],
      });
    };
    await expect(toThrow()).rejects.toThrow(
      'Invalid record at index 1 (id: "bad"): `values[1]` must be a finite number, but received NaN.',
    );
    expect(mockFetch).not.toHaveBeenCalled();
  });

  test('rejects nested metadata objects before sending', async () => {
    const { cmd, mockFetch } = setupCmd({});

    const toThrow = async () => {
      await cmd.run({
        records: [
          {
            id: '1',
            values: [1, 2, 3],
            // @ts-ignore
            metadata: { nested: { deep: true } },
          },
        ],
      });
    };
    await expect(toThrow()).rejects.toThrow(
      'Invalid record at index 0 (id: "1"): `metadata["nested"]` must be a string, number, boolean, or array of strings, but received a nested object',
    );
    expect(mockFetch).not.toHaveBeenCalled();
  });

  test('rejects duplicate sparse indices before sending', async () => {
    const { cmd, mockFetch } = setupCmd({});

    const toThrow = async () => {
      await cmd.run({
        records: [
          {
            id: '1',
            sparseValues: { indices: [4, 9, 4], values: [0.1, 0.2, 0.3] },
          },
        ],
      });
    };
    await expect(toThrow()).rejects.toThrow(
      'Invalid record at index 0 (id: "1"): `sparseValues.indices[2]` duplicates the sparse index 4 first seen at `sparseValues.indices[0]`.',
    );
    expect(mockFetch).not.toHaveBeenCalled();
  });

  test('throws the mapped API error when the server responds with an error', async () => {
    mockFetch = jest.fn().mockResolvedValue({
      ok: false,
      status: 400,
      url: `${mockHostUrl}/vectors/upsert`,
      text: async () => 'bad request',
      json: async () => ({ message: 'bad request' }),
    });
    const VectorProvider = {
      provideHostUrl: async () => mockHostUrl,
    } as VectorOperationsProvider;
    const config = {
      apiKey: 'api-key-test',
      fetchApi: mockFetch,
    } as PineconeConfiguration;
    const cmd = new UpsertCommand(VectorProvider, mockNamespace, config);

    await expect(
      cmd.run({ records: [{ id: '1', values: [1, 2, 3] }] }),
    ).rejects.toThrow('bad request');
  });

  describe('streaming path for large batches', () => {
    const readStreamBody = async (
      body: ReadableStream<Uint8Array>,
    ): Promise<string> => {
      const reader = body.getReader();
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

    // Records of ~1.2KB each, so 15000 records clears the 16MB threshold.
    const largeBatch = () => {
      const records: Array<{
        id: string;
        values: Array<number>;
        metadata: { payload: string };
      }> = [];
      for (let i = 0; i < 15000; i++) {
        records.push({
          id: `rec-${i}`,
          values: [0.1, 0.2, 0.3],
          metadata: { payload: 'x'.repeat(1200) },
        });
      }
      return records;
    };

    test('streams bodies estimated above the threshold with identical bytes', async () => {
      expect(largeBatch().length * 1300).toBeGreaterThan(
        UPSERT_STREAM_THRESHOLD_BYTES,
      );

      const receivedBodies: Array<string> = [];
      mockFetch = jest.fn().mockImplementation(async (_url, init) => {
        receivedBodies.push(await readStreamBody(init.body));
        return { ok: true, status: 200, json: async () => ({}) };
      });
      const VectorProvider = {
        provideHostUrl: async () => mockHostUrl,
      } as VectorOperationsProvider;
      const config = {
        apiKey: 'api-key-test',
        fetchApi: mockFetch,
      } as PineconeConfiguration;
      const cmd = new UpsertCommand(VectorProvider, mockNamespace, config);

      const records = largeBatch();
      await cmd.run({ records });

      expect(mockFetch).toHaveBeenCalledTimes(1);
      expect(receivedBodies).toHaveLength(1);
      expect(receivedBodies[0]).toBe(
        JSON.stringify({ vectors: records, namespace: mockNamespace }),
      );
    });

    test('rebuilds the stream body when a 5xx response triggers a retry', async () => {
      const receivedBodies: Array<string> = [];
      mockFetch = jest
        .fn()
        .mockImplementationOnce(async (_url, init) => {
          receivedBodies.push(await readStreamBody(init.body));
          return { ok: false, status: 500, text: async () => 'oops' };
        })
        .mockImplementationOnce(async (_url, init) => {
          receivedBodies.push(await readStreamBody(init.body));
          return { ok: true, status: 200, json: async () => ({}) };
        });
      const VectorProvider = {
        provideHostUrl: async () => mockHostUrl,
      } as VectorOperationsProvider;
      const config = {
        apiKey: 'api-key-test',
        fetchApi: mockFetch,
        maxRetries: 1,
      } as PineconeConfiguration;
      const cmd = new UpsertCommand(VectorProvider, mockNamespace, config);

      const records = largeBatch();
      await cmd.run({ records });

      expect(mockFetch).toHaveBeenCalledTimes(2);
      // Both attempts carried the complete, identical payload.
      const expected = JSON.stringify({
        vectors: records,
        namespace: mockNamespace,
      });
      expect(receivedBodies).toEqual([expected, expected]);
    });
  });
});
