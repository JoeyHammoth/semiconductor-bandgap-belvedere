import { writable } from 'svelte/store';

export type TourPath =
  '' | 'story/' | 'infer/' | 'evidence/' | 'ledger/' | 'thermal/' | 'colour/' | 'npe/';

export interface TourStop {
  path: TourPath;
  heading: string;
  caption: string;
  seconds: number;
}

/**
 * The guided tour walks the existing views in a fixed order. Every stop is a
 * real route, so the tour is navigation plus captions rather than a separate
 * rendering path. Durations sum to 90 seconds.
 */
export const TOUR_STOPS: TourStop[] = [
  {
    path: '',
    heading: 'The Gap',
    caption:
      'One diode, one temperature, one number: the gap. The instrument asks how much the measurement actually constrains that number.',
    seconds: 12,
  },
  {
    path: 'story/',
    heading: 'The story',
    caption:
      'The lab protocol fits a straight line and reads its intercept as the gap. Scroll through what that line assumes, and where those assumptions break.',
    seconds: 12,
  },
  {
    path: 'infer/',
    heading: 'Infer',
    caption:
      'A synthetic M0 posterior sampled in Rust/WASM. The diagnostics are fail-closed: a broken chain cannot wear a converged badge.',
    seconds: 12,
  },
  {
    path: 'evidence/',
    heading: 'Evidence',
    caption:
      'Nested sampling accumulates the evidence, the Fisher ellipsoid shows the sloppy direction, and the particle swarm cross-checks the posterior.',
    seconds: 12,
  },
  {
    path: 'ledger/',
    heading: 'Ledger',
    caption:
      'Every comparison is published with its Bayes factor, its LOO standard error and its Pareto-k flag, including the cases that are weak.',
    seconds: 11,
  },
  {
    path: 'thermal/',
    heading: 'Thermal twin',
    caption:
      'The sensor lags the junction. A UKF and RTS smoother recover the temperature the sensor never saw, and two estimators disagree about the fastest mode.',
    seconds: 11,
  },
  {
    path: 'colour/',
    heading: 'Crystal to colour',
    caption:
      'EPM bands and DOS for Si and Ge run in the worker, falling back to precomputed tables. Both gaps are infrared and invisible, so the lamp is false colour and the CIE reference is illustrative.',
    seconds: 10,
  },
  {
    path: 'npe/',
    heading: 'Instant posterior',
    caption:
      'A frozen neural posterior returns a posterior in milliseconds, with its calibration report and an out-of-distribution gate that must reject shifted input.',
    seconds: 10,
  },
];

export const TOUR_TOTAL_S = TOUR_STOPS.reduce((total, stop) => total + stop.seconds, 0);

/**
 * Retained start requests. A store rather than a window event, so a click that
 * lands just before the tour mounts is not lost.
 */
export const tourRequests = writable(0);

export function startTour(): void {
  tourRequests.update((request) => request + 1);
}
