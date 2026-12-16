// The numbers in the note below the search box (src/catalogueNote.ts). Run: npm test.
import assert from 'node:assert/strict'
import { test } from 'node:test'
import { datasetCount, updatedOn } from '../src/catalogueNote.ts'

test('the count and the day are written out', () => {
  const catalogue = { datasets: 1856, last_updated: '2026-12-04' }
  assert.equal(datasetCount(catalogue), '1,856 ')
  assert.equal(updatedOn(catalogue), 'Last updated 4 December 2026.')
})

test('what is not known is left out', () => {
  for (const catalogue of [null, { datasets: 0, last_updated: null }]) {
    assert.equal(datasetCount(catalogue), '')
    assert.equal(updatedOn(catalogue), '')
  }
})
