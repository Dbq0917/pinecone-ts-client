import type { PineconeRecord, RecordMetadata } from './types';

/**
 * Estimated serialized body size at or above which upsert switches from a
 * single string body to a streaming body. Below it, the in-memory string is
 * cheap and the request keeps an implicit `Content-Length`; above it,
 * materializing the whole body as one string would dominate heap growth
 * (a JSON string containing any non-Latin-1 character is stored two bytes
 * per char, doubling its footprint).
 *
 * @internal
 */
export const UPSERT_STREAM_THRESHOLD_BYTES = 16 * 1024 * 1024;

/**
 * Records serialized per stream chunk. 256 average-sized records produce
 * ~128KB chunks, which stay in V8's young generation and are reclaimed by
 * cheap scavenges instead of promoting to old space while streaming.
 */
const STREAM_CHUNK_RECORDS = 256;

/**
 * Number of records sampled to estimate the total serialized size.
 */
const SIZE_SAMPLE_LIMIT = 64;

/**
 * The wire shape of a single vector in an upsert request. Property order
 * matters: it matches the key order emitted by the generated
 * `VectorToJSON` (`id`, `values`, `sparseValues`, `metadata`), so
 * `JSON.stringify` produces byte-identical output.
 */
type WireVector = {
  id: unknown;
  values: unknown;
  sparseValues: unknown;
  metadata: unknown;
};

/**
 * Normalizes a record into the exact object the generated `VectorToJSON`
 * would build, but without copying `values`/`metadata` (the generated
 * mappers are identity functions for them) and without the quadratic
 * object-spread churn of `mapValues`. Only key selection and key order are
 * applied; every nested value is reused by reference, so the serialized
 * bytes are identical while the intermediate object graph stays small.
 */
const toWireVector = <T extends RecordMetadata>(
  record: PineconeRecord<T>,
): WireVector => {
  const sparseValues = record.sparseValues;
  return {
    id: record.id,
    values: record.values,
    sparseValues:
      sparseValues === undefined || sparseValues === null
        ? sparseValues
        : { indices: sparseValues.indices, values: sparseValues.values },
    metadata: record.metadata,
  };
};

/**
 * Serializes an upsert request to the exact bytes the generated client's
 * `JSON.stringify(UpsertRequestToJSON(request))` pipeline produces:
 * `{"vectors":[...],"namespace":"..."}`, with `undefined` fields dropped by
 * `JSON.stringify` as usual. Number formatting (`-0`, `1e-7`), non-ASCII
 * metadata, and long ids are therefore preserved byte-for-byte, while the
 * per-record intermediate copies of the generated mappers are skipped.
 *
 * @param records - The records to serialize; assumed to have passed
 *   {@link assertValidUpsertRecords}.
 * @param namespace - The namespace to upsert into, if any.
 * @returns The request body as a JSON string.
 *
 * @internal
 */
export const serializeUpsertRequest = <T extends RecordMetadata>(
  records: Array<PineconeRecord<T>>,
  namespace: string | undefined,
): string => {
  return JSON.stringify({
    vectors: records.map(toWireVector),
    namespace,
  });
};

/**
 * Estimates the serialized size of an upsert request in bytes (UTF-16 length
 * is used as a cheap proxy for UTF-8 length) by sampling records evenly
 * across the batch. Used only to choose between the string and streaming
 * serializers; both produce identical bytes, so a rough estimate is fine.
 *
 * @internal
 */
export const estimateUpsertBodySize = <T extends RecordMetadata>(
  records: Array<PineconeRecord<T>>,
): number => {
  if (records.length === 0) {
    return 0;
  }
  const sampleCount = Math.min(SIZE_SAMPLE_LIMIT, records.length);
  const stride = records.length / sampleCount;
  let sampledLength = 0;
  for (let i = 0; i < sampleCount; i++) {
    sampledLength += JSON.stringify(
      toWireVector(records[Math.floor(i * stride)]),
    ).length;
  }
  // 1.25 headroom for size variance across the batch, plus the
  // `{"vectors":[...],"namespace":"..."}` skeleton.
  return Math.ceil((sampledLength / sampleCount) * records.length * 1.25) + 64;
};

/**
 * Streams the exact same request bytes that {@link serializeUpsertRequest}
 * produces, serialized chunk by chunk so the full body is never held in
 * memory at once. `JSON.stringify` concatenates array elements with `,` and
 * no whitespace, so slicing the brackets off per-chunk serializations and
 * joining chunks with `,` reproduces the single-shot output byte-for-byte.
 *
 * The stream pulls records lazily as the consumer reads, so peak memory is
 * one chunk of serialized JSON plus its UTF-8 encoding.
 *
 * @internal
 */
export const upsertRequestByteStream = <T extends RecordMetadata>(
  records: Array<PineconeRecord<T>>,
  namespace: string | undefined,
): ReadableStream<Uint8Array> => {
  const encoder = new TextEncoder();
  const suffix =
    namespace === undefined
      ? ']}'
      : `],"namespace":${JSON.stringify(namespace)}}`;
  let offset = 0;
  let started = false;

  return new ReadableStream<Uint8Array>({
    pull(controller) {
      if (!started) {
        started = true;
        controller.enqueue(encoder.encode('{"vectors":['));
        return;
      }
      if (offset < records.length) {
        const end = Math.min(offset + STREAM_CHUNK_RECORDS, records.length);
        const chunk = records.slice(offset, end).map(toWireVector);
        let json = JSON.stringify(chunk).slice(1, -1);
        if (offset > 0) {
          json = `,${json}`;
        }
        offset = end;
        controller.enqueue(encoder.encode(json));
        return;
      }
      controller.enqueue(encoder.encode(suffix));
      controller.close();
    },
  });
};
