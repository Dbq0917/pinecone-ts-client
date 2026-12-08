import { PineconeArgumentError } from '../../errors';
import type { PineconeRecord, RecordMetadata } from './types';

/**
 * Vectors whose components all fall below this magnitude are rejected by the
 * server as containing only zeros, so they are rejected here first.
 */
const MIN_NONZERO_MAGNITUDE = 1e-8;

const preview = (value: unknown): string => {
  let text: string;
  if (typeof value === 'string') {
    text = JSON.stringify(value);
  } else if (typeof value === 'number' || typeof value === 'bigint') {
    text = String(value);
  } else if (value === null) {
    text = 'null';
  } else if (Array.isArray(value)) {
    text = `an array of length ${value.length}`;
  } else if (typeof value === 'object') {
    text = `a nested object (${Object.prototype.toString.call(value)})`;
  } else {
    text = `${typeof value} ${String(value)}`;
  }
  return text.length > 80 ? `${text.slice(0, 77)}...` : text;
};

const recordContext = (index: number, record: PineconeRecord): string => {
  const id = record.id;
  const idSuffix =
    id !== undefined && id !== null ? ` (id: ${preview(id)})` : '';
  return `Invalid record at index ${index}${idSuffix}`;
};

const validateValues = (
  index: number,
  record: PineconeRecord,
  values: Array<number>,
) => {
  const context = recordContext(index, record);
  if (values.length === 0) {
    throw new PineconeArgumentError(
      `${context}: \`values\` must contain at least one component.`,
    );
  }
  let hasNonzeroComponent = false;
  for (let component = 0; component < values.length; component++) {
    const value = values[component];
    if (typeof value !== 'number' || !Number.isFinite(value)) {
      throw new PineconeArgumentError(
        `${context}: \`values[${component}]\` must be a finite number, but received ${preview(
          value,
        )}. NaN, Infinity, and null components would be rejected by the server.`,
      );
    }
    if (
      !hasNonzeroComponent &&
      (value >= MIN_NONZERO_MAGNITUDE || value <= -MIN_NONZERO_MAGNITUDE)
    ) {
      hasNonzeroComponent = true;
    }
  }
  if (!hasNonzeroComponent) {
    throw new PineconeArgumentError(
      `${context}: \`values\` must contain at least one component with magnitude >= ${MIN_NONZERO_MAGNITUDE}; the server rejects all-zero vectors.`,
    );
  }
};

const validateSparseValues = (
  index: number,
  record: PineconeRecord,
  sparseValues: { indices?: unknown; values?: unknown },
) => {
  const context = recordContext(index, record);
  if (!Array.isArray(sparseValues.indices)) {
    throw new PineconeArgumentError(
      `${context}: \`sparseValues.indices\` must be an array of non-negative integers, but received ${preview(
        sparseValues.indices,
      )}.`,
    );
  }
  if (!Array.isArray(sparseValues.values)) {
    throw new PineconeArgumentError(
      `${context}: \`sparseValues.values\` must be an array of finite numbers, but received ${preview(
        sparseValues.values,
      )}.`,
    );
  }
  const { indices, values } = sparseValues as {
    indices: Array<number>;
    values: Array<number>;
  };
  if (indices.length !== values.length) {
    throw new PineconeArgumentError(
      `${context}: \`sparseValues.indices\` (length ${indices.length}) and \`sparseValues.values\` (length ${values.length}) must have the same length.`,
    );
  }
  // The server silently accepts duplicate sparse indices, but the stored
  // vector then scores differently than the same data computed offline, so
  // duplicates are rejected here instead of being sent.
  const firstSeenAt = new Map<number, number>();
  for (let component = 0; component < indices.length; component++) {
    const sparseIndex = indices[component];
    if (!Number.isSafeInteger(sparseIndex) || sparseIndex < 0) {
      throw new PineconeArgumentError(
        `${context}: \`sparseValues.indices[${component}]\` must be a non-negative integer, but received ${preview(
          sparseIndex,
        )}.`,
      );
    }
    const firstSeen = firstSeenAt.get(sparseIndex);
    if (firstSeen !== undefined) {
      throw new PineconeArgumentError(
        `${context}: \`sparseValues.indices[${component}]\` duplicates the sparse index ${sparseIndex} first seen at \`sparseValues.indices[${firstSeen}]\`. Duplicate indices are silently mishandled by the server and must be merged before upserting.`,
      );
    }
    firstSeenAt.set(sparseIndex, component);
    const value = values[component];
    if (typeof value !== 'number' || !Number.isFinite(value)) {
      throw new PineconeArgumentError(
        `${context}: \`sparseValues.values[${component}]\` must be a finite number, but received ${preview(
          value,
        )}. NaN, Infinity, and null components would be rejected by the server.`,
      );
    }
  }
};

const validateMetadata = (
  index: number,
  record: PineconeRecord,
  metadata: RecordMetadata,
) => {
  const context = recordContext(index, record);
  for (const key of Object.keys(metadata)) {
    const fieldPath = `metadata[${JSON.stringify(key)}]`;
    const field = `\`${fieldPath}\``;
    if (key.startsWith('$')) {
      throw new PineconeArgumentError(
        `${context}: metadata field names may not begin with '$' (reserved for filter operators), but received ${field}.`,
      );
    }
    const value = metadata[key];
    // Undefined fields are dropped by JSON.stringify and never reach the
    // server, so they remain allowed to preserve the historical wire bytes.
    if (value === undefined) {
      continue;
    }
    if (typeof value === 'string' || typeof value === 'boolean') {
      continue;
    }
    if (typeof value === 'number') {
      if (!Number.isFinite(value)) {
        throw new PineconeArgumentError(
          `${context}: ${field} must be a finite number, but received ${preview(
            value,
          )}.`,
        );
      }
      continue;
    }
    if (Array.isArray(value)) {
      for (let element = 0; element < value.length; element++) {
        if (typeof value[element] !== 'string') {
          throw new PineconeArgumentError(
            `${context}: \`${fieldPath}[${element}]\` must be a string (metadata lists may only contain strings), but received ${preview(
              value[element],
            )}.`,
          );
        }
      }
      continue;
    }
    throw new PineconeArgumentError(
      `${context}: ${field} must be a string, number, boolean, or array of strings, but received ${preview(
        value,
      )}. Nested objects are rejected by the server.`,
    );
  }
};

/**
 * Validates records before an upsert request is serialized and sent, so a
 * single malformed record fails fast with its exact location instead of
 * turning the whole batch into an opaque server-side 400.
 *
 * @param records - The records about to be upserted.
 * @throws {PineconeArgumentError} When a record violates the server's
 *   payload contract; the message names the record index, record id, field,
 *   and component index of the offending value.
 *
 * @internal
 */
export const assertValidUpsertRecords = <T extends RecordMetadata>(
  records: Array<PineconeRecord<T>>,
): void => {
  for (let index = 0; index < records.length; index++) {
    const record = records[index];
    if (!record || typeof record !== 'object') {
      throw new PineconeArgumentError(
        `Invalid record at index ${index}: each record must be an object with an \`id\` and \`values\` or \`sparseValues\`, but received ${preview(
          record,
        )}.`,
      );
    }
    const { values, sparseValues, metadata } = record;
    if (values !== undefined) {
      if (!Array.isArray(values)) {
        throw new PineconeArgumentError(
          `${recordContext(index, record)}: \`values\` must be a plain array of finite numbers, but received ${preview(
            values,
          )}. Convert typed arrays with \`Array.from(values)\` before upserting.`,
        );
      }
      validateValues(index, record, values);
    }
    if (sparseValues !== undefined) {
      if (sparseValues === null || typeof sparseValues !== 'object') {
        throw new PineconeArgumentError(
          `${recordContext(index, record)}: \`sparseValues\` must be an object with \`indices\` and \`values\` arrays, but received ${preview(
            sparseValues,
          )}.`,
        );
      }
      validateSparseValues(index, record, sparseValues);
    }
    if (metadata !== undefined) {
      if (metadata === null || typeof metadata !== 'object') {
        throw new PineconeArgumentError(
          `${recordContext(index, record)}: \`metadata\` must be an object mapping field names to strings, numbers, booleans, or string arrays, but received ${preview(
            metadata,
          )}.`,
        );
      }
      validateMetadata(index, record, metadata);
    }
  }
};
