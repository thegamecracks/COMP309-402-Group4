/**
 * Speculative helpers for the API responses `docs/build/api.md` promises but the
 * server has not implemented yet.
 *
 * The generated client in `src/api/` is the current contract and owns the
 * `/api/decisions` and `/api/models` routes. This module only guesses at what
 * the pending `/nodes` and `/models` payloads will look like, so it can be
 * deleted route by route as Orval starts emitting them.
 */

import type { CandidateDecision, ModelInfo, ModelsResponse, NodesResponse } from './contract';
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
 * Parse `GET /nodes`. Nodes are `{lat, lng}` objects, the shape every other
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

/**
 * Parse the pending `GET /models` envelope. The scaffold answers `null`, so an
 * unrecognised body yields `null` and the caller keeps its own default rather
 * than inventing a candidate id.
 */
export const parseModels = (body: unknown): ModelsResponse | null => {
  if (!isRecord(body)) return null;
  const { default: fallback, models } = body;
  if (typeof fallback !== 'string' || !Array.isArray(models)) return null;
  const entries = models.filter((entry): entry is ModelInfo => isRecord(entry) && typeof entry.id === 'string');
  return { default: fallback, models: entries };
};

/**
 * Parse `POST /decisions/all`. `api.md`'s envelope is
 * `{decisions: [{decision, probability, model}]}`; the scaffold answers a
 * `{model: {value}}` map, so both are read and the map's rows carry only the
 * raw value. A body that is neither yields `null`.
 */
export const parseAllDecisions = (body: unknown): CandidateDecision[] | null => {
  if (!isRecord(body)) return null;
  const { decisions } = body;
  if (Array.isArray(decisions)) {
    return decisions.flatMap((entry) => {
      if (!isRecord(entry)) return [];
      const { decision, probability, model } = entry;
      if (typeof model !== 'string' || typeof probability !== 'number') return [];
      return [{ model, decision: typeof decision === 'string' ? decision : null, probability, value: null }];
    });
  }
  const rows = Object.entries(body).flatMap(([model, entry]) =>
    isRecord(entry) && typeof entry.value === 'number'
      ? [{ model, decision: null, probability: null, value: entry.value }]
      : [],
  );
  return rows.length > 0 ? rows : null;
};

/** `GET /nodes`, the pending snap-node route. */
export const getNodes = async (): Promise<LatLng[]> => normalizeNodes(await request<NodesResponse>('/nodes'));
