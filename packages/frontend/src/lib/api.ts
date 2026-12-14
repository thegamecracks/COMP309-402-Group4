/**
 * The error unwrapping FastAPI's validation body needs.
 *
 * `src/api/` is generated from `packages/frontend/openapi.json` by Orval and owns every
 * documented route: `/api/health`, `/api/models`, `/api/nodes`, `/api/decisions`, and
 * `/api/decisions/all`. This module keeps only the reading of an error body, because a
 * failure's envelope is not part of the generated client's types.
 */

/** A JSON object, so unknown bodies can be narrowed before their fields are read. */
const isRecord = (value: unknown): value is Record<string, unknown> => typeof value === 'object' && value !== null;

/** Flatten the API's `{"errors": {"<feature>": "..."}}` envelope; anything else maps to {}. */
export const parseErrorBody = (body: unknown): Record<string, string> => {
  if (!isRecord(body)) return {};
  const { errors } = body;
  if (!isRecord(errors)) return {};
  return Object.fromEntries(Object.entries(errors).map(([field, message]) => [field, String(message)]));
};
