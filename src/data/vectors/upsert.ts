import { withoutContentType } from '../../utils/additionalHeaders';
import { VectorOperationsProvider } from './vectorOperationsProvider';
import {
  HTTPHeaders,
  ResponseError,
  X_PINECONE_API_VERSION,
} from '../../pinecone-generated-ts-fetch/db_data';
import { PineconeConfiguration, PineconeRecord, RecordMetadata } from './types';
import { handleApiError, PineconeArgumentError } from '../../errors';
import { buildUserAgent, getFetch } from '../../utils';
import { assertRequestPathIsAddressable } from '../../utils/requestPath';
import { assertValidUpsertRecords } from './upsertValidation';
import {
  estimateUpsertBodySize,
  serializeUpsertRequest,
  UPSERT_STREAM_THRESHOLD_BYTES,
  upsertRequestByteStream,
} from './upsertSerializer';

/**
 * Options for upserting records to the index.
 *
 * @see {@link Index.upsert}
 */
export type UpsertOptions<T extends RecordMetadata = RecordMetadata> = {
  /** The records to upsert */
  records: Array<PineconeRecord<T>>;

  /**
   * The namespace to upsert into. If not specified, uses the namespace configured on the Index.
   */
  namespace?: string;
};

export class UpsertCommand<T extends RecordMetadata = RecordMetadata> {
  apiProvider: VectorOperationsProvider;
  namespace: string;
  config: PineconeConfiguration;
  additionalHeaders?: HTTPHeaders;

  constructor(
    apiProvider: VectorOperationsProvider,
    namespace: string,
    config: PineconeConfiguration,
    additionalHeaders?: HTTPHeaders,
  ) {
    this.apiProvider = apiProvider;
    this.namespace = namespace;
    this.config = config;
    this.additionalHeaders = additionalHeaders ?? config.additionalHeaders;
  }

  validator = (options: UpsertOptions<T>) => {
    if (!options.records || options.records.length === 0) {
      throw new PineconeArgumentError(
        'Must pass in at least 1 record to upsert.',
      );
    }
    options.records.forEach((record) => {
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
    });
  };

  async run(options: UpsertOptions<T>): Promise<void> {
    const fetch = getFetch(this.config);
    // Deep validation runs first so malformed records (including null
    // entries) produce located PineconeArgumentErrors; the legacy validator
    // then preserves its historical messages for missing ids/values.
    assertValidUpsertRecords(options.records);
    this.validator(options);

    const namespace = options.namespace ?? this.namespace;
    const hostUrl = await this.apiProvider.provideHostUrl();
    const upsertUrl = `${hostUrl}/vectors/upsert`;
    assertRequestPathIsAddressable(upsertUrl);

    const requestHeaders = {
      'Api-Key': this.config.apiKey,
      'User-Agent': buildUserAgent(this.config),
      'X-Pinecone-Api-Version': X_PINECONE_API_VERSION,
      ...withoutContentType(this.additionalHeaders),
      'Content-Type': 'application/json',
    };

    // Note: This operation uses direct fetch() so large batches skip the
    // generated client's intermediate object graph. Bodies estimated at or
    // above UPSERT_STREAM_THRESHOLD_BYTES are serialized as a stream so the
    // full payload is never held in memory at once; the init factory lets
    // the retrying fetch rebuild the stream on each attempt. Smaller bodies
    // keep a plain string body with an implicit Content-Length.
    const response =
      estimateUpsertBodySize(options.records) >= UPSERT_STREAM_THRESHOLD_BYTES
        ? await fetch(upsertUrl, () => ({
            method: 'POST',
            headers: requestHeaders,
            body: upsertRequestByteStream(options.records, namespace),
            // undici (Node.js built-in fetch) requires duplex: 'half' for
            // streaming request bodies; the RequestInit type omits it.
            ...({ duplex: 'half' } as RequestInit),
          }))
        : await fetch(upsertUrl, {
            method: 'POST',
            headers: requestHeaders,
            body: serializeUpsertRequest(options.records, namespace),
          });

    if (response.ok) {
      return;
    } else {
      const err = await handleApiError(
        new ResponseError(response, 'Response returned an error'),
        undefined,
        upsertUrl,
      );
      throw err;
    }
  }
}
