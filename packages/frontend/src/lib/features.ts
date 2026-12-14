import type { ComparisonRequest } from '../api/model';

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
 * Trained coordinate bounds, mirroring dataset.md §3.6: the API rejects posted
 * coordinates outside this box, so the map draws it. The bundle's own bounds are
 * authoritative: if we ever drift, a 400 names the accepted range.
 */
export const TRAINING_BOUNDS = {
  south: 43.58649,
  north: 43.85316,
  west: -79.63925,
  east: -79.12204,
} as const;

export const inBounds = (point: LatLng): boolean =>
  point.lat >= TRAINING_BOUNDS.south &&
  point.lat <= TRAINING_BOUNDS.north &&
  point.lng >= TRAINING_BOUNDS.west &&
  point.lng <= TRAINING_BOUNDS.east;

/** The matching name from `values`, or the first one when the string isn't ours. */
export const parseFrom = <T extends string>(values: readonly T[], value: string): T =>
  values.find((v) => v === value) ?? values[0];

/** One flat object of feature name → value, in the bundle's feature order. */
export const buildRequest = (hour: number, dow: Day, month: Month, node: LatLng): ComparisonRequest => ({
  OCC_HOUR: hour,
  OCC_DOW: dow,
  OCC_MONTH: month,
  LAT_WGS84: node.lat,
  LONG_WGS84: node.lng,
});
