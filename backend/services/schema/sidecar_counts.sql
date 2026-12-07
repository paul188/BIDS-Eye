-- How many datasets record each sidecar key, per kind of recording: the
-- numbers in sidecar_fields.yaml ("datasets:"). Read-only; reads every file
-- row (2.7M on 2026-12-02, about ten minutes).
SELECT k AS key, o.datatype, count(DISTINCT o.dataset_id) AS datasets
FROM bids_objects o, json_object_keys(o.other_entities) k
WHERE json_typeof(o.other_entities) = 'object' AND o.datatype IS NOT NULL
GROUP BY 1, 2
ORDER BY 1, 3 DESC;
