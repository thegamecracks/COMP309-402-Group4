import type { ComparisonRequest, MapBounds } from '../api/model';

export interface LatLng {
  lat: number;
  lng: number;
}

export const DAYS = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'] as const;
export const MONTHS = [
  'January',
  'February',
  'March',
  'April',
  'May',
  'June',
  'July',
  'August',
  'September',
  'October',
  'November',
  'December',
] as const;

export type Day = (typeof DAYS)[number];
export type Month = (typeof MONTHS)[number];

export const HOURS_PER_DAY = 24;

export interface HourFormatter {
  formatter: Intl.DateTimeFormat;
  formatHour: (hour: number) => string;
}

/**
 * Clock labels for one locale: "12 AM" through "11 PM" where the locale runs a
 * 12-hour clock, "00" through "23" where it doesn't. The hour cycle is the
 * locale's to choose; only the label is localized, and `buildRequest` still
 * sends the 24-hour number.
 *
 * `locale` defaults to the browser's and exists for tests, which pin it so they
 * never read the machine's locale. Callers that hold the result across renders
 * build it once — constructing an `Intl.DateTimeFormat` is the expensive part.
 */
export const createHourFormatter = (locale?: string): HourFormatter => {
  // A UTC date keeps the label off the machine's own zone and DST rules.
  const formatter = new Intl.DateTimeFormat(locale, { hour: 'numeric', timeZone: 'UTC' });
  return {
    formatter,
    formatHour: (hour) => formatter.format(new Date(Date.UTC(2000, 0, 1, hour))),
  };
};

/**
 * Whether a point sits inside the trained box the API accepts a point inside (ADR 0003).
 *
 * The box is the one `GET /api/nodes` serves rather than a copy kept here, so the region
 * the map draws and the rule `POST /api/decisions` applies are one definition: a retrain
 * moves both at once. Callers hold no box until that response arrives, which is why the
 * box is an argument and this module keeps no state.
 */
export const inBounds = (point: LatLng, bounds: MapBounds): boolean =>
  point.lat >= bounds.south && point.lat <= bounds.north && point.lng >= bounds.west && point.lng <= bounds.east;

/** The matching name from `values`, or the first one when the string isn't ours. */
export const parseFrom = <T extends string>(values: readonly T[], value: string): T =>
  values.find((v) => v === value) ?? values[0];

/**
 * Whether two rows carry the same five feature values.
 *
 * `buildRequest` returns a fresh object on every read, so the auto-run hook compares
 * fields rather than identity: re-picking the same intersection is not a new row.
 */
export const sameRequest = (a: ComparisonRequest, b: ComparisonRequest): boolean =>
  a.OCC_HOUR === b.OCC_HOUR &&
  a.OCC_DOW === b.OCC_DOW &&
  a.OCC_MONTH === b.OCC_MONTH &&
  a.LAT_WGS84 === b.LAT_WGS84 &&
  a.LONG_WGS84 === b.LONG_WGS84;

/** One flat object of feature name → value, in the bundle's feature order. */
export const buildRequest = (hour: number, dow: Day, month: Month, node: LatLng): ComparisonRequest => ({
  OCC_HOUR: hour,
  OCC_DOW: dow,
  OCC_MONTH: month,
  LAT_WGS84: node.lat,
  LONG_WGS84: node.lng,
});
