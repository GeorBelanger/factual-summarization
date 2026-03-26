<script lang="ts">
  import SummaryCard from "$lib/components/SummaryCard.svelte";

  const API_URL = import.meta.env.VITE_API_URL || "http://localhost:3000";

  let dialogue = "";
  let isLoading = false;
  let error = "";
  let extractiveSummary = "";
  let abstractiveSummary = "";
  let hasResult = false;

  const exampleDialogue = `Agent: Thank you for contacting support. How can I assist you today?
Customer: Hi, my internet connection has been dropping every few hours for the past three days. It's really affecting my work.
Agent: I'm sorry to hear that. I can see from your account that you're on our fiber plan. Let me run a line diagnostic.
Customer: Yes please, this is urgent. I've already restarted my router multiple times.
Agent: The diagnostic shows some signal instability on your line. I'm going to escalate this to our network team and schedule a technician visit for tomorrow morning between 9 and 12.
Customer: That works. Will I get a notification?
Agent: Absolutely, you'll receive an SMS confirmation within the hour. Is there anything else I can help with?
Customer: No, that's all. Thank you.
Agent: You're welcome. We appreciate your patience and will have this resolved for you quickly.`;

  async function handleSummarize(): Promise<void> {
    if (!dialogue.trim()) {
      error = "Please enter a customer support dialogue.";
      return;
    }

    isLoading = true;
    error = "";
    hasResult = false;
    extractiveSummary = "";
    abstractiveSummary = "";

    try {
      const response = await fetch(`${API_URL}/api/summarize`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ dialogue: dialogue.trim() }),
      });

      if (!response.ok) {
        const data = await response.json();
        throw new Error(data.error || data.detail || `Request failed (${response.status})`);
      }

      const data = await response.json();
      extractiveSummary = data.extractive_summary;
      abstractiveSummary = data.abstractive_summary;
      hasResult = true;
    } catch (err) {
      error = err instanceof Error ? err.message : "An unexpected error occurred.";
    } finally {
      isLoading = false;
    }
  }

  function loadExample(): void {
    dialogue = exampleDialogue;
    error = "";
  }

  function reset(): void {
    dialogue = "";
    extractiveSummary = "";
    abstractiveSummary = "";
    hasResult = false;
    error = "";
  }
</script>

<svelte:head>
  <title>Factual Summarization</title>
  <meta name="description" content="Citation-aware factual summarization of customer support dialogues using CiteXtral (Mixtral-8x7B + LoRA)." />
</svelte:head>

<div class="min-h-screen bg-slate-900 text-white">
  <!-- Header -->
  <header class="border-b border-slate-700 bg-slate-800/50 backdrop-blur-sm sticky top-0 z-10">
    <div class="max-w-5xl mx-auto px-6 py-4 flex items-center justify-between">
      <div>
        <h1 class="text-xl font-bold text-white tracking-tight">
          CiteXtral
        </h1>
        <p class="text-xs text-slate-400 mt-0.5">
          Factual Summarization &middot; Mixtral-8x7B + LoRA
        </p>
      </div>
      <span class="text-xs bg-indigo-600/30 text-indigo-300 border border-indigo-500/30 rounded-full px-3 py-1">
        v1.0.0
      </span>
    </div>
  </header>

  <main class="max-w-5xl mx-auto px-6 py-10">
    <!-- Hero -->
    <div class="text-center mb-10">
      <h2 class="text-3xl font-bold text-white mb-3">
        Customer Support Dialogue Summarizer
      </h2>
      <p class="text-slate-400 max-w-2xl mx-auto text-sm leading-relaxed">
        Generates citation-aware extractive and abstractive summaries of customer support
        conversations. Each abstractive sentence is grounded in extracted dialogue lines
        and labeled with a semantic tag (ISSUE, RESOLUTION, FEEDBACK, etc.).
      </p>
    </div>

    <!-- Input section -->
    <div class="bg-slate-800 rounded-xl border border-slate-700 p-6 mb-6">
      <div class="flex items-center justify-between mb-3">
        <label for="dialogue-input" class="text-sm font-medium text-slate-300">
          Customer Support Dialogue
        </label>
        <button
          on:click={loadExample}
          class="text-xs text-indigo-400 hover:text-indigo-300 transition-colors"
        >
          Load example
        </button>
      </div>

      <textarea
        id="dialogue-input"
        bind:value={dialogue}
        placeholder="Paste a customer support dialogue here, with speaker turns separated by newlines (e.g., Agent: ... Customer: ...)."
        rows={12}
        class="w-full bg-slate-900 border border-slate-600 rounded-lg px-4 py-3 text-sm text-slate-200 placeholder-slate-500 focus:outline-none focus:ring-2 focus:ring-indigo-500 focus:border-transparent resize-y font-mono leading-relaxed transition-colors"
      />

      <div class="flex items-center justify-between mt-3">
        <span class="text-xs text-slate-500">
          {dialogue.length.toLocaleString()} / 10,000 characters
        </span>
        <div class="flex gap-3">
          {#if dialogue || hasResult}
            <button
              on:click={reset}
              class="px-4 py-2 text-sm text-slate-400 hover:text-slate-200 transition-colors"
            >
              Reset
            </button>
          {/if}
          <button
            on:click={handleSummarize}
            disabled={isLoading || !dialogue.trim()}
            class="px-6 py-2 bg-indigo-600 hover:bg-indigo-500 disabled:bg-slate-600 disabled:cursor-not-allowed text-white text-sm font-medium rounded-lg transition-colors flex items-center gap-2"
          >
            {#if isLoading}
              <!-- Spinner -->
              <svg class="animate-spin h-4 w-4" fill="none" viewBox="0 0 24 24">
                <circle class="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" stroke-width="4" />
                <path class="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v8z" />
              </svg>
              Summarizing...
            {:else}
              Summarize
            {/if}
          </button>
        </div>
      </div>
    </div>

    <!-- Error message -->
    {#if error}
      <div class="bg-red-900/30 border border-red-500/40 rounded-xl p-4 mb-6 flex items-start gap-3">
        <svg class="h-5 w-5 text-red-400 flex-shrink-0 mt-0.5" fill="none" viewBox="0 0 24 24" stroke="currentColor">
          <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 9v2m0 4h.01M10.29 3.86L1.82 18a2 2 0 001.71 3h16.94a2 2 0 001.71-3L13.71 3.86a2 2 0 00-3.42 0z" />
        </svg>
        <p class="text-red-300 text-sm">{error}</p>
      </div>
    {/if}

    <!-- Loading skeleton -->
    {#if isLoading}
      <div class="grid grid-cols-1 md:grid-cols-2 gap-6 mb-6">
        {#each [0, 1] as _}
          <div class="bg-slate-800 rounded-xl border border-slate-700 p-6 animate-pulse">
            <div class="h-4 bg-slate-700 rounded w-1/3 mb-4" />
            <div class="space-y-2">
              <div class="h-3 bg-slate-700 rounded" />
              <div class="h-3 bg-slate-700 rounded w-5/6" />
              <div class="h-3 bg-slate-700 rounded w-4/6" />
              <div class="h-3 bg-slate-700 rounded" />
              <div class="h-3 bg-slate-700 rounded w-3/4" />
            </div>
          </div>
        {/each}
      </div>
    {/if}

    <!-- Results -->
    {#if hasResult && !isLoading}
      <div class="grid grid-cols-1 md:grid-cols-2 gap-6 mb-6">
        <SummaryCard
          label="Extractive Summary"
          content={extractiveSummary}
          description="Key sentences selected directly from the dialogue, numbered for citation."
          accentColor="emerald"
        />
        <SummaryCard
          label="Abstractive Summary"
          content={abstractiveSummary}
          description="Concise summary with inline citation references {n} and semantic tags {TAG}."
          accentColor="indigo"
        />
      </div>

      <div class="text-center">
        <p class="text-xs text-slate-500">
          Generated by CiteXtral &middot; Mixtral-8x7B-Instruct + LoRA (PEFT)
        </p>
      </div>
    {/if}

    <!-- Info section -->
    {#if !hasResult && !isLoading}
      <div class="grid grid-cols-1 md:grid-cols-3 gap-4 mt-8">
        {#each [
          { icon: "🔍", title: "Extractive", desc: "Selects verbatim sentences from the dialogue, numbered for citation." },
          { icon: "✍️", title: "Abstractive", desc: "Generates concise summaries grounded in extracted lines with semantic tags." },
          { icon: "📎", title: "Citation-aware", desc: "Every abstractive sentence references the extracted lines that support it." }
        ] as item}
          <div class="bg-slate-800/50 rounded-xl border border-slate-700/50 p-4 text-center">
            <div class="text-2xl mb-2">{item.icon}</div>
            <h3 class="text-sm font-semibold text-slate-200 mb-1">{item.title}</h3>
            <p class="text-xs text-slate-500 leading-relaxed">{item.desc}</p>
          </div>
        {/each}
      </div>
    {/if}
  </main>

  <!-- Footer -->
  <footer class="border-t border-slate-800 mt-16 py-6">
    <div class="max-w-5xl mx-auto px-6 text-center">
      <p class="text-xs text-slate-600">
        Factual Summarization &middot; Mixtral-8x7B-Instruct + LoRA &middot;
        <a href="https://github.com/GeorBelanger/factual-summarization" class="text-slate-500 hover:text-slate-400 transition-colors">
          GitHub
        </a>
      </p>
    </div>
  </footer>
</div>
