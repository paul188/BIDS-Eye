<script setup lang="ts">
// Below the start page's search box: which archive is searched, how many of
// its datasets, and how current they are (backend/routers/catalogue.py). The
// sentence stands without the numbers until they arrive, or when they do not.
import { onMounted, ref } from 'vue'
import { api, type Catalogue } from '../api'
import { datasetCount, updatedOn } from '../catalogueNote'

const catalogue = ref<Catalogue | null>(null)

onMounted(async () => {
  try {
    catalogue.value = await api.catalogue()
  } catch {
    // Only the numbers are missing.
  }
})
</script>

<template>
  <p class="mt-3 text-sm text-muted leading-relaxed">
    Searches {{ datasetCount(catalogue) }}public brain-imaging datasets from
    <a href="https://openneuro.org" target="_blank" rel="noopener" class="text-link hover:underline">OpenNeuro</a>, a
    free archive for sharing research data.
    {{ updatedOn(catalogue) }}
  </p>
</template>
