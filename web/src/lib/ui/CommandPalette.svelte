<script lang="ts">
  import { onMount } from 'svelte';
  import { filterCommands } from './command-filter';
  import { buildCommands, type Command } from './commands';

  let open = $state(false);
  let query = $state('');
  let active = $state(0);
  let input = $state<HTMLInputElement | null>(null);
  let returnFocus: HTMLElement | null = null;

  const commands = buildCommands();
  const filtered = $derived(filterCommands(commands, query));
  const activeIndex = $derived(
    filtered.length === 0 ? -1 : Math.min(Math.max(active, 0), filtered.length - 1),
  );

  function openPalette() {
    if (open) return;
    returnFocus = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    query = '';
    active = 0;
    open = true;
    queueMicrotask(() => input?.focus());
  }

  function closePalette(restoreFocus = true) {
    if (!open) return;
    open = false;
    if (restoreFocus && returnFocus?.isConnected) returnFocus.focus();
    returnFocus = null;
  }

  function move(delta: number) {
    if (filtered.length === 0) return;
    active = (Math.max(activeIndex, 0) + delta + filtered.length) % filtered.length;
  }

  async function execute(command: Command) {
    closePalette(false);
    await command.run();
  }

  function onKeydown(event: KeyboardEvent) {
    if (!open) return;
    if (event.key === 'Escape') {
      event.preventDefault();
      event.stopPropagation();
      closePalette();
    } else if (event.key === 'ArrowDown') {
      event.preventDefault();
      move(1);
    } else if (event.key === 'ArrowUp') {
      event.preventDefault();
      move(-1);
    } else if (event.key === 'Home') {
      event.preventDefault();
      active = 0;
    } else if (event.key === 'End') {
      event.preventDefault();
      active = Math.max(0, filtered.length - 1);
    } else if (event.key === 'Enter') {
      event.preventDefault();
      const command = filtered[activeIndex];
      if (command) void execute(command);
    } else if (event.key === 'Tab') {
      // Only the query input is tabbable; keep focus inside the dialog.
      event.preventDefault();
      input?.focus();
    }
  }

  function onWindowKey(event: KeyboardEvent) {
    if ((event.ctrlKey || event.metaKey) && !event.altKey && event.key.toLowerCase() === 'k') {
      event.preventDefault();
      if (open) {
        closePalette();
      } else {
        openPalette();
      }
    }
  }

  onMount(() => {
    window.addEventListener('keydown', onWindowKey, true);
    return () => window.removeEventListener('keydown', onWindowKey, true);
  });
</script>

{#if open}
  <div class="overlay">
    <button
      class="backdrop"
      type="button"
      tabindex="-1"
      aria-label="Close command palette"
      onclick={() => closePalette()}
      data-testid="command-backdrop"
    ></button>
    <div
      class="palette panel"
      role="dialog"
      aria-modal="true"
      tabindex="-1"
      aria-label="Command palette"
      data-testid="command-palette"
      onkeydown={onKeydown}
    >
      <input
        bind:this={input}
        class="query"
        type="text"
        role="combobox"
        aria-expanded="true"
        aria-controls="command-list"
        aria-autocomplete="list"
        aria-activedescendant={activeIndex >= 0 ? `command-option-${activeIndex}` : undefined}
        aria-label="Jump to a route or run an action"
        placeholder="Jump to a route or run an action…"
        autocomplete="off"
        spellcheck="false"
        bind:value={query}
        oninput={() => (active = 0)}
        data-testid="command-input"
      />
      <ul id="command-list" class="list" role="listbox" aria-label="Commands">
        {#each filtered as command, index (command.id)}
          <li
            id={`command-option-${index}`}
            class="option"
            class:active={index === activeIndex}
            role="option"
            aria-selected={index === activeIndex}
            data-testid={`command-option-${index}`}
            onclick={() => void execute(command)}
            onkeydown={(event) => {
              if (event.key === 'Enter' || event.key === ' ') {
                event.preventDefault();
                void execute(command);
              }
            }}
          >
            <span class="label">{command.label}</span>
            <span class="hint">
              {command.kind === 'action' ? `Action · ${command.hint}` : command.hint}
            </span>
          </li>
        {/each}
      </ul>
      {#if filtered.length === 0}
        <p class="empty" role="status">No matching command.</p>
      {/if}
      <p class="footer">
        <kbd>↑</kbd> <kbd>↓</kbd> move · <kbd>Enter</kbd> run · <kbd>Esc</kbd> close ·
        <kbd>Ctrl</kbd>/<kbd>⌘</kbd> <kbd>K</kbd> toggle
      </p>
    </div>
  </div>
{/if}

<style>
  .overlay {
    position: fixed;
    inset: 0;
    z-index: 50;
    display: flex;
    justify-content: center;
    align-items: flex-start;
    padding: min(12vh, 6rem) 1rem 1rem;
  }
  .backdrop {
    position: absolute;
    inset: 0;
    padding: 0;
    border: 0;
    min-height: 0;
    background: oklch(0 0 0 / 0.55);
    cursor: default;
  }
  .palette {
    position: relative;
    z-index: 1;
    width: min(38rem, 100%);
    padding: 0.8rem;
    border-top: 1px solid color-mix(in oklch, var(--accent), transparent 35%);
    box-shadow: 0 18px 50px oklch(0 0 0 / 0.45);
  }
  .query {
    width: 100%;
    min-height: 44px;
    padding: 0.6rem 0.8rem;
    border: var(--hairline);
    border-radius: var(--radius);
    background: var(--surface-2);
    color: var(--ink);
    font-family: var(--font-mono);
    font-size: 0.9rem;
  }
  .query:focus-visible {
    outline: 2px solid var(--accent);
    outline-offset: 2px;
    border-color: var(--accent);
  }
  .list {
    list-style: none;
    margin: 0.5rem 0 0;
    padding: 0;
    max-height: min(56vh, 22rem);
    overflow-y: auto;
  }
  .option {
    display: flex;
    flex-direction: column;
    gap: 0.15rem;
    padding: 0.55rem 0.7rem;
    border-radius: 8px;
    cursor: pointer;
  }
  .option.active {
    background: color-mix(in oklch, var(--accent), transparent 82%);
    outline: 1px solid color-mix(in oklch, var(--accent), transparent 45%);
  }
  .label {
    color: var(--ink);
    font-size: 0.9rem;
  }
  .hint {
    color: var(--ink-dim);
    font-family: var(--font-mono);
    font-size: 0.68rem;
  }
  .option.active .label {
    color: var(--accent);
  }
  .empty {
    margin: 0.7rem 0.7rem 0.4rem;
    color: var(--ink-dim);
    font-size: 0.82rem;
  }
  .footer {
    margin: 0.5rem 0 0;
    padding: 0.35rem 0.4rem 0;
    border-top: var(--hairline);
    color: var(--ink-dim);
    font-family: var(--font-mono);
    font-size: 0.66rem;
  }
  kbd {
    font-size: 0.9em;
    border: var(--hairline);
    border-radius: 4px;
    padding: 0.05rem 0.25rem;
  }
  @media (prefers-reduced-motion: no-preference) {
    .overlay {
      animation: fade-in 120ms ease-out;
    }
    .palette {
      animation: rise 140ms ease-out;
    }
    @keyframes fade-in {
      from {
        opacity: 0;
      }
      to {
        opacity: 1;
      }
    }
    @keyframes rise {
      from {
        opacity: 0;
        transform: translateY(-6px);
      }
      to {
        opacity: 1;
        transform: translateY(0);
      }
    }
  }
</style>
