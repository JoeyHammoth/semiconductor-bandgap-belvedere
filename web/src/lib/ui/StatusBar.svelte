<script lang="ts">
  import { onMount } from 'svelte';
  import { asset } from '$app/paths';
  import { startTour } from './tour';

  interface Receipts {
    commit: string;
    data: { state: 'none' | 'hashed'; label: string };
    tests: string;
    bundle: { jsCssGzipBytes: number };
    sbc: { pValues: number[]; pass: boolean; simulations: number };
  }

  interface Props {
    backend: string;
    core: string;
    phase: string;
    commit: string;
  }

  let { backend, core, phase, commit }: Props = $props();

  let receipts = $state<Receipts | null>(null);

  const shownCommit = $derived(receipts?.commit ?? commit);
  const commitUrl = $derived(
    /^[0-9a-f]{7,40}$/i.test(shownCommit)
      ? `https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere/commit/${shownCommit}`
      : null,
  );
  const bundleLabel = $derived(
    receipts ? `${(receipts.bundle.jsCssGzipBytes / 1024).toFixed(1)} KB gzip` : '—',
  );
  const sbcLabel = $derived(
    receipts
      ? `${receipts.sbc.pValues.map((value) => value.toFixed(3)).join(', ')}${
          receipts.sbc.pass ? ' · pass' : ''
        }`
      : '—',
  );

  onMount(() => {
    const controller = new AbortController();
    void (async () => {
      try {
        // The receipt file is generated during the build, so it is not in the
        // generated asset type map; asset() still applies the configured base.
        const response = await fetch(asset('data/receipts.json' as never), {
          signal: controller.signal,
        });
        if (response.ok) receipts = (await response.json()) as Receipts;
      } catch {
        // The footer keeps the build-time commit and shows dashes for the rest.
      }
    })();
    return () => controller.abort();
  });
</script>

<footer class="status" aria-label="Compute status">
  <div class="line">
    <span class="dot" aria-hidden="true"></span>
    <span>{phase}</span>
    <span class="sep" aria-hidden="true">·</span>
    <span>backend <strong>{backend}</strong></span>
    <span class="sep" aria-hidden="true">·</span>
    <span>core <strong>{core}</strong></span>
    <button class="tour" type="button" onclick={startTour} data-testid="tour-start">
      Tour · 90 s
    </button>
    {#if commitUrl}
      <a class="hash" href={commitUrl} title="Commit on GitHub">{shownCommit.slice(0, 7)}</a>
    {:else}
      <span class="hash" title="Commit">{shownCommit.slice(0, 7)}</span>
    {/if}
  </div>
  <div class="receipts" data-testid="receipts" aria-label="Receipts">
    <span>data <strong data-testid="receipt-data">{receipts?.data.label ?? '—'}</strong></span>
    <span class="sep" aria-hidden="true">·</span>
    <span>tests <strong data-testid="receipt-tests">{receipts?.tests ?? '—'}</strong></span>
    <span class="sep" aria-hidden="true">·</span>
    <span>bundle <strong data-testid="receipt-bundle">{bundleLabel}</strong></span>
    <span class="sep" aria-hidden="true">·</span>
    <span>SBC <strong data-testid="receipt-sbc">{sbcLabel}</strong></span>
  </div>
</footer>

<style>
  .status {
    position: sticky;
    bottom: 0;
    z-index: 10;
    display: flex;
    flex-direction: column;
    gap: 0.25rem;
    padding: 0.5rem clamp(0.75rem, 3vw, 2rem) 0.55rem;
    font-family: var(--font-mono);
    font-size: 0.72rem;
    letter-spacing: 0.02em;
    color: var(--ink-dim);
    background: color-mix(in oklch, var(--bg), black 12%);
    border-top: var(--hairline);
    backdrop-filter: blur(8px);
  }

  .line,
  .receipts {
    display: flex;
    flex-wrap: wrap;
    gap: 0.35rem 0.6rem;
    align-items: center;
  }

  .receipts {
    font-size: 0.66rem;
    color: color-mix(in oklch, var(--ink-dim), transparent 15%);
  }

  strong {
    font-weight: 500;
    color: var(--ink);
  }

  .dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--accent);
    box-shadow: 0 0 10px var(--accent);
  }

  .sep {
    opacity: 0.4;
  }

  .hash {
    margin-left: auto;
    color: inherit;
  }

  a.hash:hover {
    color: var(--accent);
  }

  .tour {
    font-family: var(--font-mono);
    font-size: 0.68rem;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--ink-dim);
    background: transparent;
    border: var(--hairline);
    border-radius: 999px;
    padding: 0.2rem 0.6rem;
    cursor: pointer;
    min-height: 28px;
  }

  .tour:hover {
    color: var(--accent);
    border-color: var(--accent);
  }

  @media (max-width: 560px) {
    .hash {
      margin-left: 0;
    }

    /* A wrapped inline separator reads as a stray dot at the end of a line,
       so the phone layout uses a two-column grid instead. */
    .sep {
      display: none;
    }

    .receipts {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 0.15rem 0.8rem;
    }
  }
</style>
