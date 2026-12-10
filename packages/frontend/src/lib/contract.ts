/**
 * Speculative wire shapes for the responses `docs/build/api.md` promises but the
 * server has not implemented yet.
 *
 * The generated client in `src/api/` is the current contract: Orval builds it
 * from `GET /api/openapi.json`, so `/api/decisions` and `/api/models` already
 * have authoritative request and response types there. This file holds only the
 * pending shapes the hand-written helpers in `./api` guess at (`/nodes`, the
 * `/models` envelope, and the scaffold's `/decisions/all` map), and it shrinks
 * as Orval starts emitting those routes.
 */

import type { Day, LatLng, Month } from './features';

/** One entry in the pending `GET /models` registry. */
export interface ModelInfo {
  id: string;
  label: string;
  algorithm: string;
  balance: string;
  class_weight: string;
  metrics: {
    precision: number;
    recall: number;
    f1: number;
    average_precision: number;
    roc_auc: number;
  };
}

/** `GET /models`: the default candidate plus every served candidate. */
export interface ModelsResponse {
  default: string;
  models: ModelInfo[];
}

/** `GET /nodes`: snap nodes as `{lat, lng}` objects, bare or under a `nodes` key. */
export type NodesResponse = LatLng[] | { nodes?: unknown };

/**
 * One candidate's row in the compare-all table. `api.md`'s envelope carries a
 * decision and probability; the scaffold answers only a raw `value`.
 */
export interface CandidateDecision {
  model: string;
  decision: string | null;
  probability: number | null;
  value: number | null;
}

/** The pending `POST /decisions` request: one flat object of feature name to value. */
export interface PredictRequest {
  OCC_HOUR: number;
  OCC_DOW: Day;
  OCC_MONTH: Month;
  LAT_WGS84: number;
  LONG_WGS84: number;
}

/** A `4xx` body: per-field validation messages, or a plain message for other errors. */
export interface ApiErrorBody {
  errors?: Record<string, unknown>;
  message?: unknown;
}
