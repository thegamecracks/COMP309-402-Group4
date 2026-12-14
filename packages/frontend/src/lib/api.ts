/**
 * The one request the app still makes by hand.
 *
 * `src/api/` is generated from `packages/frontend/openapi.json` by Orval and owns
 * every documented route: `/api/health`, `/api/models`, `/api/nodes`,
 * `/api/decisions`, and `/api/decisions/all`. This module keeps the node fetch
 * the map calls until it moves to the generated `useListNodes` hook, plus the
 * error unwrapping FastAPI's validation body needs.
 */

import type { NodesResponse } from '../api/model';
import type { LatLng } from './features';

/** A JSON object, so unknown bodies can be narrowed before their fields are read. */
const isRecord = (value: unknown): value is Record<string, unknown> => typeof value === 'object' && value !== null;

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
  if (!isRecord(body)) return {};
  const { errors } = body;
  if (!isRecord(errors)) return {};
  return Object.fromEntries(Object.entries(errors).map(([field, message]) => [field, String(message)]));
};

/** The client-facing message from an error body, or a generic one. */
const messageOf = (body: unknown, status: number): string => {
  if (isRecord(body) && typeof body.message === 'string') return body.message;
  return `Request failed (${status})`;
};

/** Empty in a build, so requests stay relative to the API that serves the bundle. */
const API_BASE_URL = import.meta.env.PUBLIC_API_URL || '';

const request = async <T>(path: string, init?: RequestInit): Promise<T> => {
  let res: Response;
  try {
    res = await fetch(`${API_BASE_URL}${path}`, init);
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
 * Parse the `GET /api/nodes` body. Nodes are `{lat, lng}` objects, the shape every other
 * coordinate in the contract uses, under either a bare array or a `{nodes: [...]}`
 * wrapper. Unreadable entries are skipped rather than trusted.
 */
export const normalizeNodes = (body: unknown): LatLng[] => {
  const source: unknown[] = Array.isArray(body) ? body : isRecord(body) && Array.isArray(body.nodes) ? body.nodes : [];
  const points: LatLng[] = [];
  for (const item of source) {
    if (!isRecord(item)) continue;
    const { lat, lng } = item;
    if (typeof lat === 'number' && typeof lng === 'number') points.push({ lat, lng });
  }
  return points;
};

/** `GET /nodes`, until the map moves to the generated hook (`src/api/map/map.ts`). */
export const getNodes = async (): Promise<LatLng[]> => normalizeNodes(await request<NodesResponse>('/nodes'));
