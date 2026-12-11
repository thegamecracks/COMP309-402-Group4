/**
 * The wire shapes the hand-written helpers still guess at.
 *
 * The generated client in `src/api/` is the current contract: Orval builds it
 * from `GET /api/openapi.json`, so `/api/models`, `/api/nodes`,
 * `/api/decisions`, and `/api/decisions/all` all have authoritative request and
 * response types there. What remains here is the scaffold's compare-all map and
 * error envelope, which the client's own components read; it shrinks as the
 * generated routes replace those helpers (#34).
 */

/**
 * One candidate's row in the compare-all table. `api.md`'s envelope carries a
 * decision, its probability, and the cutoff that produced it; the scaffold
 * answers only a raw `value`.
 */
export interface CandidateDecision {
  model: string;
  decision: string | null;
  probability: number | null;
  threshold: number | null;
  value: number | null;
}

/** A `4xx` body: per-field validation messages, or a plain message for other errors. */
export interface ApiErrorBody {
  errors?: Record<string, unknown>;
  message?: unknown;
}
