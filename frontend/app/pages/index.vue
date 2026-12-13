<script setup lang="ts">
const config = useRuntimeConfig()
const { data, status, refresh } = await useFetch<{ status: string }>(
  '/health',
  { baseURL: config.public.apiBase, server: false, retry: 0 }
)
</script>

<template>
  <main class="mx-auto max-w-4xl px-6 py-20">
    <p class="text-sm font-semibold text-primary">DOCUMENT INTELLIGENCE</p>
    <h1 class="mt-4 text-5xl font-bold tracking-tight">DocuFlow AI</h1>
    <p class="mt-6 text-lg text-muted">Intelligent document classification and archive management.</p>
    <UCard class="mt-10">
      <h2 class="font-semibold">Development scaffold</h2>
      <p class="mt-2 text-sm">AI inference is not configured yet.</p>
      <p class="mt-3 text-sm">API: {{ status === 'pending' ? 'Checking' : data?.status === 'ok' ? 'Connected' : 'Unavailable' }}</p>
      <UButton class="mt-4" @click="refresh()">Check API</UButton>
    </UCard>
  </main>
</template>
