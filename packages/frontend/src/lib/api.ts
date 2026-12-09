/**
 * Speculative helpers for the API responses `docs/build/api.md` promises but the
 * server has not implemented yet.
 *
 * The generated client in `src/api/` is the current contract and owns the
 * `/api/decisions` and `/api/models` routes. This module only guesses at what
 * the pending `/nodes` and `/models` payloads will look like, so it can be
 * deleted route by route as Orval starts emitting them.
 */

import type { ApiErrorBody, ModelInfo, ModelsResponse, NodesResponse } from './contract';
import type { LatLng } from './features';

/** A failed request, carrying per-field validation messages when the API sent them. */
export class ApiError extends Error {
  readonly fields: Record<string, string>;

  constructor(message: string, fields: Record<string, string> = {}) {
    super(message);
    this.name = 'ApiError';
    this.fields = fields;
  }
}

/** Flatten the API's `{"errors": {"<feature>": "..."}}` envelope; anything else maps to {}. */
export const parseErrorBody = (body: unknown): Record<string, string> => {
  if (typeof body !== 'object' || body === null) return {};
  const errors = (body as ApiErrorBody).errors;
  if (typeof errors !== 'object' || errors === null) return {};
  return Object.fromEntries(Object.entries(errors).map(([field, message]) => [field, String(message)]));
};

/** The client-facing message from an error body, or a generic one. */
const messageOf = (body: unknown, status: number): string => {
  if (typeof body === 'object' && body !== null && typeof (body as ApiErrorBody).message === 'string') {
    return (body as { message: string }).message;
  }
  return `Request failed (${status})`;
};

const request = async <T>(url: string, init?: RequestInit): Promise<T> => {
  let res: Response;
  try {
    res = await fetch(url, init);
  } catch {
    throw new ApiError('API unreachable');
  }
  const text = await res.text();
  let body: unknown;
  try {
    body = JSON.parse(text);
  } catch {
    body = null;
  }
  if (!res.ok) {
    throw new ApiError(messageOf(body, res.status), parseErrorBody(body));
  }
  return body as T;
};

/**
 * Parse `GET /nodes`. Nodes are `{lat, lng}` objects, the shape every other
 * coordinate in the contract uses, under either a bare array or a `{nodes: [...]}`
 * wrapper. Unreadable entries are skipped rather than trusted.
 */
export const normalizeNodes = (body: unknown): LatLng[] => {
  const source: unknown[] = Array.isArray(body)
    ? body
    : typeof body === 'object' && body !== null && Array.isArray((body as { nodes?: unknown }).nodes)
      ? ((body as { nodes: unknown[] }).nodes as unknown[])
      : [];
  const points: LatLng[] = [];
  for (const item of source) {
    if (typeof item !== 'object' || item === null) continue;
    const { lat, lng } = item as { lat?: unknown; lng?: unknown };
    if (typeof lat === 'number' && typeof lng === 'number') points.push({ lat, lng });
  }
  return points;
};

/**
 * Parse the pending `GET /models` envelope. The scaffold answers `null`, so an
 * unrecognised body yields `null` and the caller keeps its own default rather
 * than inventing a candidate id.
 */
export const parseModels = (body: unknown): ModelsResponse | null => {
  if (typeof body !== 'object' || body === null) return null;
  const { default: fallback, models } = body as { default?: unknown; models?: unknown };
  if (typeof fallback !== 'string' || !Array.isArray(models)) return null;
  const entries = models.filter(
    (entry): entry is ModelInfo => typeof entry === 'object' && entry !== null && typeof entry.id === 'string',
  );
  return { default: fallback, models: entries };
};

/** `GET /nodes`, the pending snap-node route. */
export const getNodes = async (): Promise<LatLng[]> => normalizeNodes(await request<NodesResponse>('/nodes'));
