<script lang="ts">
  import { downloadBlob, renderShareCard, shareFilename } from '../share/card';

  interface Props {
    temperature: number;
    gap: number | null;
    commit?: string;
  }

  let { temperature, gap, commit = 'dev' }: Props = $props();
  let busy = $state(false);
  let message = $state('');

  async function save() {
    if (gap === null || busy) return;
    busy = true;
    try {
      const blob = await renderShareCard({ temperature, gap, commit });
      const filename = shareFilename(temperature, gap, commit);
      downloadBlob(blob, filename);
      message = `Saved ${filename}`;
    } catch {
      message = 'Could not render the card in this browser.';
    } finally {
      busy = false;
    }
  }
</script>

<div class="share">
  <button type="button" data-testid="share-card" onclick={save} disabled={busy || gap === null}>
    {busy ? 'Rendering…' : 'Download share card'}
  </button>
  <p class="note" data-testid="share-status" role="status" aria-live="polite">
    {message || 'PNG, 1200 × 630, with a QR for this view.'}
  </p>
</div>

<style>
  .share {
    display: grid;
    gap: 0.45rem;
    margin-top: 1rem;
  }

  button {
    justify-self: start;
    font-family: var(--font-mono);
    font-size: 0.72rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--ink);
    background: color-mix(in oklch, var(--surface-2), transparent 20%);
    border: var(--hairline);
    border-radius: 999px;
    padding: 0.55rem 1rem;
    cursor: pointer;
  }

  button:hover:not(:disabled) {
    border-color: var(--accent);
  }

  button:disabled {
    opacity: 0.55;
    cursor: not-allowed;
  }

  .note {
    margin: 0;
    font-size: 0.74rem;
    color: var(--ink-dim);
  }
</style>
