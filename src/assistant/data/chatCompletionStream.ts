import { withoutContentType } from '../../utils/additionalHeaders';
import {
  ResponseError,
  X_PINECONE_API_VERSION,
} from '../../pinecone-generated-ts-fetch/assistant_data';
import type { PineconeConfiguration } from '../../data';
import { buildUserAgent, getFetch, ChatStream } from '../../utils';
import { assertRequestPathIsAddressable } from '../../utils/requestPath';
import { AsstDataOperationsProvider } from './asstDataOperationsProvider';
import type {
  ChatCompletionOptions,
  StreamedChatCompletionResponse,
} from './types';
import { handleApiError } from '../../errors';
import type { ReadableStream } from 'node:stream/web';
import {
  chatTurnFingerprint,
  validateChatCheckpointOptions,
  messagesValidation,
  modelValidation,
  validateChatOptions,
} from './chat';

export const chatCompletionStream = (
  assistantName: string,
  apiProvider: AsstDataOperationsProvider,
  config: PineconeConfiguration,
) => {
  return async (
    options: ChatCompletionOptions,
  ): Promise<ChatStream<StreamedChatCompletionResponse>> => {
    const fetch = getFetch(config);
    validateChatOptions(options);
    validateChatCheckpointOptions(options);

    const hostUrl = await apiProvider.provideHostUrl();
    const chatUrl = `${hostUrl}/chat/${encodeURIComponent(
      assistantName,
    )}/chat/completions`;
    assertRequestPathIsAddressable(chatUrl);

    const requestHeaders = {
      'Api-Key': config.apiKey,
      'User-Agent': buildUserAgent(config),
      'X-Pinecone-Api-Version': X_PINECONE_API_VERSION,
      ...withoutContentType(config.additionalHeaders),
      'Content-Type': 'application/json',
    };

    const messages = messagesValidation(options);
    const model = modelValidation(options);
    const requestBody = {
      messages,
      stream: true,
      model,
      temperature: options.temperature,
      filter: options.filter,
    };

    // Retries are handled by the wrapped fetch from getFetch()
    const response = await fetch(chatUrl, {
      method: 'POST',
      headers: requestHeaders,
      body: JSON.stringify(requestBody),
    });

    if (response.ok && response.body) {
      const { Readable } = await import('node:stream');
      const nodeReadable = Readable.fromWeb(response.body as ReadableStream);
      return new ChatStream<StreamedChatCompletionResponse>(
        nodeReadable,
        options.conversationId
          ? {
              conversationId: options.conversationId,
              requestFingerprint: chatTurnFingerprint({
                assistantName,
                endpoint: 'chat/completions',
                messages,
                model,
                temperature: options.temperature,
                filter: options.filter,
              }),
              store: options.checkpointStore,
              key: options.checkpointKey,
              resume: options.resume,
              maxDeliveredIds: options.checkpointMaxDeliveredIds,
            }
          : undefined,
      );
    } else {
      const err = await handleApiError(
        new ResponseError(response, 'Response returned an error'),
        undefined,
        chatUrl,
      );
      throw err;
    }
  };
};
