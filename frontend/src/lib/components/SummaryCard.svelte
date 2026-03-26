<script lang="ts">
  /**
   * SummaryCard — reusable component for displaying a labelled summary section.
   *
   * Props:
   *   label       - Card title (e.g. "Extractive Summary")
   *   content     - The summary text to display
   *   description - Short explanation shown below the label
   *   accentColor - TailwindCSS color key: "emerald" | "indigo" | "amber"
   */

  export let label: string;
  export let content: string;
  export let description: string = "";
  export let accentColor: "emerald" | "indigo" | "amber" = "indigo";

  // Map accent color to Tailwind classes
  const colorMap: Record<string, { badge: string; border: string; dot: string }> = {
    emerald: {
      badge: "bg-emerald-600/20 text-emerald-300 border-emerald-500/30",
      border: "border-slate-700 hover:border-emerald-500/40",
      dot: "bg-emerald-400",
    },
    indigo: {
      badge: "bg-indigo-600/20 text-indigo-300 border-indigo-500/30",
      border: "border-slate-700 hover:border-indigo-500/40",
      dot: "bg-indigo-400",
    },
    amber: {
      badge: "bg-amber-600/20 text-amber-300 border-amber-500/30",
      border: "border-slate-700 hover:border-amber-500/40",
      dot: "bg-amber-400",
    },
  };

  $: colors = colorMap[accentColor] || colorMap.indigo;

  // Split content into lines for structured rendering
  $: lines = content
    .split("\n")
    .map((l) => l.trim())
    .filter((l) => l.length > 0);

  let copied = false;

  async function copyToClipboard(): Promise<void> {
    try {
      await navigator.clipboard.writeText(content);
      copied = true;
      setTimeout(() => (copied = false), 2000);
    } catch {
      // Fallback for browsers without clipboard API
    }
  }
</script>

<div
  class="bg-slate-800 rounded-xl border {colors.border} p-6 flex flex-col transition-colors duration-200"
>
  <!-- Card header -->
  <div class="flex items-start justify-between mb-4">
    <div class="flex-1">
      <div class="flex items-center gap-2 mb-1">
        <span class="w-2 h-2 rounded-full {colors.dot} flex-shrink-0" />
        <span
          class="text-xs font-semibold uppercase tracking-wider border rounded-full px-2 py-0.5 {colors.badge}"
        >
          {label}
        </span>
      </div>
      {#if description}
        <p class="text-xs text-slate-500 leading-relaxed mt-1 ml-4">
          {description}
        </p>
      {/if}
    </div>

    <!-- Copy button -->
    {#if content}
      <button
        on:click={copyToClipboard}
        title="Copy to clipboard"
        class="ml-3 p-1.5 rounded-lg text-slate-500 hover:text-slate-300 hover:bg-slate-700 transition-colors flex-shrink-0"
      >
        {#if copied}
          <svg class="h-4 w-4 text-emerald-400" fill="none" viewBox="0 0 24 24" stroke="currentColor">
            <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M5 13l4 4L19 7" />
          </svg>
        {:else}
          <svg class="h-4 w-4" fill="none" viewBox="0 0 24 24" stroke="currentColor">
            <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2"
              d="M8 5H6a2 2 0 00-2 2v12a2 2 0 002 2h10a2 2 0 002-2v-1M8 5a2 2 0 002 2h2a2 2 0 002-2M8 5a2 2 0 012-2h2a2 2 0 012 2m0 0h2a2 2 0 012 2v3m2 4H10m0 0l3-3m-3 3l3 3"
            />
          </svg>
        {/if}
      </button>
    {/if}
  </div>

  <!-- Content area -->
  <div class="flex-1 bg-slate-900/60 rounded-lg p-4 min-h-[8rem]">
    {#if lines.length === 0}
      <p class="text-slate-600 text-sm italic">No content to display.</p>
    {:else}
      <ul class="space-y-2">
        {#each lines as line, i}
          <li class="flex gap-2 text-sm">
            <!-- Line number indicator (optional, for multi-line content) -->
            {#if lines.length > 1}
              <span class="text-slate-600 font-mono text-xs select-none flex-shrink-0 mt-0.5 w-4">
                {i + 1}
              </span>
            {/if}
            <span class="text-slate-200 leading-relaxed font-mono text-xs">
              {line}
            </span>
          </li>
        {/each}
      </ul>
    {/if}
  </div>

  <!-- Footer: line count -->
  {#if lines.length > 0}
    <div class="mt-3 flex justify-end">
      <span class="text-xs text-slate-600">
        {lines.length} {lines.length === 1 ? "line" : "lines"}
      </span>
    </div>
  {/if}
</div>
