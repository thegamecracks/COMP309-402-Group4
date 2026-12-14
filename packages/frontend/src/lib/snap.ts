import type { MapBounds } from '../api/model';
import { inBounds, type LatLng } from './features';

/**
 * Nearest snap node to a clicked point, by squared planar distance. Squared is fine:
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
 * The point a click selects. In-bounds clicks snap to the nearest training node
 * (the raw click stands in when the node list is unavailable). Out-of-bounds
 * clicks are kept as-is, never snapped: the UI flags them as outside the
 * model's scope and refuses to predict on them.
 */
export const pickFromClick = (nodes: LatLng[], bounds: MapBounds, clicked: LatLng): LatLng => {
  if (!inBounds(clicked, bounds) || nodes.length === 0) return clicked;
  return nearestNode(nodes, clicked) ?? clicked;
};
