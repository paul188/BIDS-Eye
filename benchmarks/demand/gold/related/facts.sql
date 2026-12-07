-- Every coded diagnosis per dataset, for build_truth.py. Read-only; run on the
-- production database:
--   docker exec -i -e PGOPTIONS="-c default_transaction_read_only=on" bids_postgres \
--     sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -At -f -' < facts.sql > facts.jsonl
SELECT json_build_object('acc', d.accession_id,
                         'diagnoses', COALESCE(array_agg(DISTINCT p.diagnosis ORDER BY p.diagnosis)
                                               FILTER (WHERE p.diagnosis IS NOT NULL), '{}'))
FROM bids_datasets AS d
LEFT JOIN bids_participants AS p ON p.dataset_id = d.id
WHERE d.accession_id IS NOT NULL
GROUP BY d.accession_id
ORDER BY d.accession_id;
