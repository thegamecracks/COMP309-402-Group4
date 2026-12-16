import type { MapBounds } from '../api/model';
import { inBounds, type LatLng } from './features';

/**
 * Nearest snap node to a point, by squared planar distance. Squared is fine:
 * the city spans half a degree of latitude, so distortion from ignoring curvature is
 * far below the distance between adjacent intersection nodes.
 */
export const nearestNode = (nodes: LatLng[], point: LatLng): LatLng | null => {
  let best: LatLng | null = null;
  let bestDist = Infinity;
  for (const node of nodes) {
    const dist = (node.lat - point.lat) ** 2 + (node.lng - point.lng) ** 2;
    if (dist < bestDist) {
      bestDist = dist;
      best = node;
    }
  }
  return best;
};

/**
 * The node a point snaps to, or null when snapping is off, the point is outside the
 * trained box, or no nodes are available. Out-of-bounds points are never snapped:
 * the UI flags them as outside the model's scope and refuses to predict on them.
 */
export const snapNode = (nodes: LatLng[], bounds: MapBounds, point: LatLng, enabled = true): LatLng | null => {
  if (!enabled || !inBounds(point, bounds) || nodes.length === 0) return null;
  return nearestNode(nodes, point);
};

/**
 * The point a click supplies to the API: its snap node when there is one, otherwise
 * the raw point itself.
 */
export const suppliedPoint = (nodes: LatLng[], bounds: MapBounds, point: LatLng, enabled = true): LatLng =>
  snapNode(nodes, bounds, point, enabled) ?? point;
