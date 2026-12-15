<script lang="ts">
  import { onMount } from 'svelte';
  import '../lib/ui/fonts.css';
  import '../lib/ui/tokens.css';
  import CommandPalette from '../lib/ui/CommandPalette.svelte';
  import Tour from '../lib/ui/Tour.svelte';
  // Preload the one webfont the first screen paints with. Discovered only
  // through fonts.css, it arrived after first paint and the swap moved the
  // whole page: Lighthouse measured CLS ~0.31 with no layout change in the app.
  // Body text and monospace are system stacks, so they need no download.
  import displayFont from '../lib/ui/fonts/instrument-serif-latin-400-normal.woff2?url';

  const preloadedFonts = [displayFont];

  let { children } = $props();

  onMount(() => {
    if (!import.meta.env.PROD || !('serviceWorker' in navigator)) return;
    void navigator.serviceWorker.register(`${import.meta.env.BASE_URL}service-worker.js`);
  });
</script>

<svelte:head>
  {#each preloadedFonts as href (href)}
    <link rel="preload" {href} as="font" type="font/woff2" crossorigin="anonymous" />
  {/each}
</svelte:head>

{@render children()}
<Tour />
<CommandPalette />
