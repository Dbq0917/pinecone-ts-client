import {
  MessageModel,
  X_PINECONE_API_VERSION,
} from '../../pinecone-generated-ts-fetch/assistant_data';
import type { ChatModel } from '../../pinecone-generated-ts-fetch/assistant_data';
import { AsstDataOperationsProvider } from './asstDataOperationsProvider';
import type { ChatOptions } from './types';
import { PineconeArgumentError } from '../../errors';
import { fingerprintValue } from '../../utils/checkpoint';

export const chat = (
  assistantName: string,
  apiProvider: AsstDataOperationsProvider,
) => {
  return async (options: ChatOptions): Promise<ChatModel> => {
    validateChatOptions(options);

    const api = await apiProvider.provideData();
    const messages = messagesValidation(options) as MessageModel[];
    const model = modelValidation(options);

    return await api.chatAssistant({
      xPineconeApiVersion: X_PINECONE_API_VERSION,
      assistantName: assistantName,
      chatRequest: {
        messages: messages,
        stream: false,
        model: model,
        temperature: options.temperature,
        filter: options.filter,
        jsonResponse: options.jsonResponse,
        includeHighlights: options.includeHighlights,
        contextOptions: {
          topK: options.contextOptions?.topK,
          snippetSize: options.contextOptions?.snippetSize,
          multimodal: options.contextOptions?.multimodal,
          includeBinaryContent: options.contextOptions?.includeBinaryContent,
        },
      },
    });
  };
};

export const validateChatOptions = (options: ChatOptions) => {
  if (!options || !options.messages) {
    throw new PineconeArgumentError(
      'You must pass an object with required properties (`messages`) to chat with an assistant.',
    );
  }

  if (options.model && typeof options.model !== 'string') {
    throw new PineconeArgumentError(
      `Invalid model: "${options.model}". Must be a string.`,
    );
  }
};

/**
 * Validates the optional resume settings shared by both streaming chat
 * methods.
 *
 * @internal
 */
export const validateChatCheckpointOptions = (
  options:
    | ChatOptions
    | {
        conversationId?: string;
        checkpointStore?: unknown;
        resume?: boolean;
        checkpointMaxDeliveredIds?: number;
      },
) => {
  if (
    options.conversationId !== undefined &&
    (typeof options.conversationId !== 'string' ||
      options.conversationId.trim() === '')
  ) {
    throw new PineconeArgumentError(
      '`conversationId` must be a non-empty string when stream resume is enabled.',
    );
  }
  if (
    options.checkpointStore !== undefined &&
    options.conversationId === undefined
  ) {
    throw new PineconeArgumentError(
      '`checkpointStore` requires a `conversationId` so the cursor can be saved per conversation.',
    );
  }
  if (options.resume !== undefined && typeof options.resume !== 'boolean') {
    throw new PineconeArgumentError(
      `\`resume\` must be a boolean. Received: ${String(options.resume)}.`,
    );
  }
  if (
    options.checkpointMaxDeliveredIds !== undefined &&
    (!Number.isInteger(options.checkpointMaxDeliveredIds) ||
      options.checkpointMaxDeliveredIds <= 0)
  ) {
    throw new PineconeArgumentError(
      `\`checkpointMaxDeliveredIds\` must be a positive integer. Received: ${String(options.checkpointMaxDeliveredIds)}.`,
    );
  }
};

/**
 * Validates the messages passed to the Assistant.
 *
 * @param options - A {@link ChatRequest} object containing the messages to send to the Assistant.
 * @throws An Error `role` key is not one of `user` or `assistant`.
 * @throws An Error if the message object does not have exactly two keys: `role` and `content`.
 * @returns An array of {@link MessageModel} objects containing the messages to send to the Assistant.
 */
export const messagesValidation = (options: ChatOptions): MessageModel[] => {
  let messages: MessageModel[] = [];

  // If messages are passed as a list of strings:
  if (options.messages && typeof options.messages[0] == 'string') {
    // role defaults to user if not specified
    messages = options.messages.map((message) => {
      return { role: 'user', content: message };
    });
  }
  // If messages are passed as a list of objects:
  if (
    Array.isArray(options.messages) &&
    typeof options.messages[0] === 'object'
  ) {
    if (options.messages[0]['role']) {
      if (
        options.messages[0]['role'].toLowerCase() !== 'user' &&
        options.messages[0]['role'].toLowerCase() !== 'assistant'
      ) {
        throw new PineconeArgumentError(
          'No role specified in message object. Must be one of "user" or "assistant"',
        );
      }
    }

    // Extract unique keys from all messages
    const keys: string[] = Array.from(
      new Set(options.messages.flatMap((message) => Object.keys(message))),
    );

    if (keys.length !== 2) {
      throw new PineconeArgumentError(
        'Message object must have exactly two keys: "role" and "content"',
      );
    }

    // Cast messages after validating keys
    return options.messages as MessageModel[];
  }

  return messages;
};

/**
 * Validates the model passed to the Assistant.
 *
 * @param options - A {@link ChatOptions} object containing the model to use for the Assistant.
 * @returns The model string to use, defaulting to 'gpt-4o' if not specified.
 */
export const modelValidation = (options: ChatOptions): string => {
  // default to GPT-4o for backward compatibility
  const model: string = options.model || 'gpt-4o';
  return model;
};

/**
 * Fingerprints the user turn that produced a stream, ignoring assistant
 * content that may have been added after a partial response.
 *
 * A reconnect often re-sends the same prompt plus the part of the answer the
 * user already saw. Hashing the whole request body would treat that as a new
 * turn and replay the cursor. Hashing the user messages keeps the cursor tied
 * to the question while a genuinely new prompt still starts fresh.
 *
 * @internal
 */
export const chatTurnFingerprint = (params: {
  assistantName: string;
  endpoint: string;
  messages: Array<{ role?: string; content?: string }>;
  model: string;
  temperature?: number;
  filter?: object;
}): string =>
  fingerprintValue({
    assistantName: params.assistantName,
    endpoint: params.endpoint,
    model: params.model,
    temperature: params.temperature,
    filter: params.filter,
    userTurns: params.messages
      .filter((message) => (message.role ?? '').toLowerCase() === 'user')
      .map((message) => message.content ?? ''),
  });
