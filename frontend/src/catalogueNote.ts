// The numbers in the note below the search box (components/CatalogueNote.vue);
// '' for one that is not known.
import type { Catalogue } from './api/index.ts'

/** "1,856 ", with the space before the next word. */
export function datasetCount(catalogue: Catalogue | null): string {
  return catalogue?.datasets ? `${catalogue.datasets.toLocaleString('en-US')} ` : ''
}

/** "Last updated 4 December 2026." The backend sends a UTC day, shown as that day everywhere. */
export function updatedOn(catalogue: Catalogue | null): string {
  if (!catalogue?.last_updated) return ''
  const day = new Date(`${catalogue.last_updated}T00:00:00Z`).toLocaleDateString('en-GB', {
    day: 'numeric',
    month: 'long',
    year: 'numeric',
    timeZone: 'UTC',
  })
  return `Last updated ${day}.`
}
