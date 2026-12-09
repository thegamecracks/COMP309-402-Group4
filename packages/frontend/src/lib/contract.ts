/**
 * The wire contract with the FastAPI app, mirroring docs/build/api.md §Endpoints.
 * Every JSON shape that crosses the network is declared here and nowhere else,
 * so a change to the API doc has exactly one TypeScript counterpart to update.
 */

import type { Day, LatLng, Month } from './features';

/** `GET /health`, the first thing the demo hits. */
export interface HealthResponse {
  status: string;
  model: string;
}

/** `GET /nodes`: snap nodes as `{lat, lng}` objects, bare or under a `nodes` key. */
export type NodesResponse = LatLng[] | { nodes?: unknown };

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

/** `POST /predict` request: one flat object of feature name to value. */
export interface PredictRequest {
  OCC_HOUR: number;
  OCC_DOW: Day;
  OCC_MONTH: Month;
  LAT_WGS84: number;
  LONG_WGS84: number;
}

/** `POST /predict` response: the chosen class and its confidence. */
export interface PredictResponse {
  prediction: string;
  probability: number;
  model: string;
}

/** A `4xx` body: per-field validation messages, or a plain message for other errors. */
export interface ApiErrorBody {
  errors?: Record<string, unknown>;
  message?: unknown;
}
