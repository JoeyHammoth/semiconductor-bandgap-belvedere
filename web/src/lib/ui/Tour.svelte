<script lang="ts">
  import { onMount } from 'svelte';
  import { goto } from '$app/navigation';
  import { resolve } from '$app/paths';
  import { page } from '$app/state';
  import { TOUR_STOPS, TOUR_TOTAL_S, tourRequests } from './tour';

  let active = $state(false);
  let index = $state(0);
  let paused = $state(false);
  let elapsed = $state(0);
  let panel = $state<HTMLElement | null>(null);
  let statusHeight = $state(0);
  let timer: ReturnType<typeof setInterval> | null = null;

  const stop = $derived(TOUR_STOPS[index]);
  const before = $derived(
    TOUR_STOPS.slice(0, index).reduce((total, item) => total + item.seconds, 0),
  );
  const elapsedTotal = $derived(Math.min(TOUR_TOTAL_S, Math.round(before + elapsed)));
  const progress = $derived(
    TOUR_TOTAL_S === 0 ? 0 : Math.min(100, ((before + elapsed) / TOUR_TOTAL_S) * 100),
  );

  function normalise(path: string): string {
    return path.replace(/\/+$/, '') || '/';
  }

  function hrefFor(stopIndex: number): string {
    const path = TOUR_STOPS[stopIndex].path;
    return resolve(path === '' ? '/' : path);
  }

  function routeFor(stopIndex: number): string {
    return normalise(hrefFor(stopIndex));
  }

  function navigate(stopIndex: number) {
    index = stopIndex;
    elapsed = 0;
    const target = routeFor(stopIndex);
    if (normalise(page.url.pathname) !== target) {
      void goto(hrefFor(stopIndex));
    }
    panel?.focus();
  }

  function next() {
    if (index >= TOUR_STOPS.length - 1) {
      finish();
      return;
    }
    navigate(index + 1);
  }

  function previous() {
    if (index === 0) {
      elapsed = 0;
      return;
    }
    navigate(index - 1);
  }

  function togglePause() {
    paused = !paused;
  }

  function finish() {
    active = false;
    paused = false;
    elapsed = 0;
  }

  function start() {
    const current = normalise(page.url.pathname);
    const matching = TOUR_STOPS.findIndex((_, stopIndex) => routeFor(stopIndex) === current);
    active = true;
    paused = false;
    elapsed = 0;
    index = matching === -1 ? 0 : matching;
    if (matching === -1) {
      void goto(hrefFor(0));
    }
    panel?.focus();
  }

  function onKey(event: KeyboardEvent) {
    if (!active) return;
    const target = event.target as HTMLElement | null;
    if (target?.closest('input, textarea, select, [contenteditable="true"]')) return;
    if (event.key === 'ArrowRight') {
      event.preventDefault();
      event.stopPropagation();
      next();
    } else if (event.key === 'ArrowLeft') {
      event.preventDefault();
      event.stopPropagation();
      previous();
    } else if (event.key === ' ') {
      event.preventDefault();
      event.stopPropagation();
      togglePause();
    } else if (event.key === 'Escape') {
      event.preventDefault();
      event.stopPropagation();
      finish();
    }
  }

  onMount(() => {
    const status = document.querySelector('footer[aria-label="Compute status"]');
    const observer = new ResizeObserver(() => {
      statusHeight = status instanceof HTMLElement ? status.offsetHeight : 0;
    });
    if (status) observer.observe(status);
    statusHeight = status instanceof HTMLElement ? status.offsetHeight : 0;

    let handled = 0;
    const unsubscribe = tourRequests.subscribe((request) => {
      if (request > 0 && request !== handled) {
        handled = request;
        start();
      }
    });
    window.addEventListener('keydown', onKey, true);

    const timerId = setInterval(() => {
      if (!active || paused) return;
      elapsed += 0.25;
      if (elapsed >= stop.seconds) {
        if (index >= TOUR_STOPS.length - 1) {
          finish();
        } else {
          navigate(index + 1);
        }
      }
    }, 250);
    timer = timerId;

    if (new URLSearchParams(window.location.search).get('tour') === '1') start();

    return () => {
      unsubscribe();
      observer.disconnect();
      window.removeEventListener('keydown', onKey, true);
      if (timer !== null) clearInterval(timer);
    };
  });

  function clock(seconds: number): string {
    const minutes = Math.floor(seconds / 60);
    const rest = seconds % 60;
    return `${minutes}:${String(rest).padStart(2, '0')}`;
  }
</script>

{#if active}
  <aside
    class="tour panel"
    aria-label="Guided tour"
    data-testid="tour"
    tabindex="-1"
    bind:this={panel}
    style:bottom={statusHeight > 0 ? `${statusHeight + 12}px` : null}
  >
    <div class="head">
      <p class="eyebrow">
        Tour · {index + 1} of {TOUR_STOPS.length} · {clock(elapsedTotal)} / {clock(TOUR_TOTAL_S)}
      </p>
      <button type="button" class="ghost" onclick={finish} data-testid="tour-exit">Exit</button>
    </div>

    <h2 data-testid="tour-heading">{stop.heading}</h2>
    <p class="caption" aria-live="polite" data-testid="tour-caption">{stop.caption}</p>

    <div
      class="track"
      role="progressbar"
      aria-label="Tour progress"
      aria-valuemin="0"
      aria-valuemax={TOUR_TOTAL_S}
      aria-valuenow={elapsedTotal}
      data-testid="tour-progress"
    >
      <span style={`width: ${progress}%`}></span>
    </div>

    <div class="controls">
      <button type="button" onclick={previous} disabled={index === 0} data-testid="tour-previous">
        Previous
      </button>
      <button type="button" onclick={togglePause} aria-pressed={paused} data-testid="tour-pause">
        {paused ? 'Resume' : 'Pause'}
      </button>
      <button type="button" onclick={next} data-testid="tour-next">
        {index === TOUR_STOPS.length - 1 ? 'Finish' : 'Next'}
      </button>
    </div>
    <p class="hint">
      <kbd>←</kbd> <kbd>→</kbd> move · <kbd>Space</kbd> pause · <kbd>Esc</kbd> exit
    </p>
  </aside>
{/if}

<style>
  .tour {
    position: fixed;
    right: clamp(0.75rem, 3vw, 2rem);
    bottom: 3.4rem;
    z-index: 30;
    width: min(34rem, calc(100% - 1.5rem));
    padding: 1rem 1.1rem 0.9rem;
    border-top: 1px solid color-mix(in oklch, var(--accent), transparent 35%);
    box-shadow: 0 18px 50px oklch(0 0 0 / 0.45);
  }
  .tour:focus {
    outline: none;
  }
  .tour:focus-visible {
    outline: 2px solid var(--accent);
    outline-offset: 3px;
  }
  .head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 1rem;
  }
  .eyebrow {
    margin: 0;
  }
  h2 {
    font-size: var(--step-1);
    margin: 0.35rem 0 0.4rem;
  }
  .caption {
    margin: 0 0 0.8rem;
    color: var(--ink-dim);
    font-size: 0.92rem;
    max-width: 58ch;
  }
  .track {
    height: 4px;
    border-radius: 999px;
    background: var(--hair);
    overflow: hidden;
  }
  .track span {
    display: block;
    height: 100%;
    background: var(--accent);
    transition: width 0.24s linear;
  }
  .controls {
    display: flex;
    gap: 0.5rem;
    margin-top: 0.8rem;
  }
  .controls button {
    min-height: 40px;
    padding: 0.45rem 0.9rem;
    border-radius: 999px;
    border: var(--hairline);
    background: transparent;
    color: var(--ink);
    cursor: pointer;
  }
  .controls button[aria-pressed='true'] {
    border-color: var(--accent);
    color: var(--accent);
  }
  .controls button:disabled {
    opacity: 0.45;
    cursor: not-allowed;
  }
  .ghost {
    background: transparent;
    border: 0;
    color: var(--ink-dim);
    cursor: pointer;
    padding: 0.2rem 0.3rem;
  }
  .hint {
    margin: 0.6rem 0 0;
    font-family: var(--font-mono);
    font-size: 0.66rem;
    color: var(--ink-dim);
  }
  kbd {
    font-size: 0.9em;
    border: var(--hairline);
    border-radius: 4px;
    padding: 0.05rem 0.25rem;
  }
  @media (prefers-reduced-motion: reduce) {
    .track span {
      transition: none;
    }
  }
  @media (max-width: 560px) {
    .tour {
      left: 0.5rem;
      right: 0.5rem;
      width: auto;
    }
  }
</style>
