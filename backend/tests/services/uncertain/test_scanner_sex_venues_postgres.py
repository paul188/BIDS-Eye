"""Sex and scanner text venues of the uncertain tier, on a real Postgres.

Skipped unless BIDSEYE_TEST_PG_DSN names a scratch database
(tests/postgres.py); works in a schema of its own.
"""

from __future__ import annotations

import asyncio
import json
import re
import uuid

import pytest

from config.settings import settings_obj
from services.uncertain import tier as ut
from services.uncertain.fields.scanner import patterns as tier_scanner

from tests.services.uncertain.test_scanner_sex_venues import (
    FEMALE, GE_OR_PHILIPS, ONLY_FEMALE, PRISMA, STRENGTH_7T, STRENGTH_7T_FMRI, _HEAD, _rewritten)
from tests.postgres import fresh_schema, needs_postgres, run_statements

pytestmark = needs_postgres

_SCHEMA_SQL = """
CREATE TABLE bids_datasets (
    id UUID PRIMARY KEY, name TEXT, description_text TEXT, readme_text TEXT, llm_profile TEXT,
    age_min DOUBLE PRECISION, age_max DOUBLE PRECISION,
    search_tsv TSVECTOR GENERATED ALWAYS AS (
        setweight(to_tsvector('bidseye_english_all', coalesce(name, '')), 'A') ||
        setweight(to_tsvector('bidseye_english_all', coalesce(description_text, '')), 'B') ||
        setweight(to_tsvector('bidseye_english_all', coalesce(llm_profile, '')), 'C') ||
        setweight(to_tsvector('bidseye_english_all', translate(coalesce(readme_text, '')::text, '/', ' ')), 'D')) STORED
);
CREATE TABLE bids_participants (dataset_id UUID, participant_id TEXT, age DOUBLE PRECISION,
                                diagnosis TEXT, sex TEXT);
CREATE TABLE bids_objects (dataset_id UUID, subject TEXT, datatype TEXT, suffix TEXT, task TEXT,
                           other_entities JSON);
CREATE TABLE bids_dataset_facets (dataset_id UUID, datatype TEXT, suffix TEXT, task TEXT)
"""

FUNC = ("functional_mri", "fmri_bold")
ANAT = ("anatomical_mri", "t1w")
# key: (readme, [(datatype, suffix, sidecar)], [sex per participant])
_DATASETS = {
    "sidecar_7t": ("Visual cortex study.", [FUNC + ({"MagneticFieldStrength": 7},)], []),
    "readme_7t_func": ("Data were acquired at 7 Tesla.", [FUNC + ({},)], []),
    "readme_7t_anat": ("Anatomy at 7T.", [ANAT + ({},)], []),
    "sidecar_3t": ("Unlike our earlier 7T study, this used 3T.",
                   [FUNC + ({"MagneticFieldStrength": 3},)], []),
    "readme_3t": ("Scanned on a 3T scanner.", [FUNC + ({},)], []),
    "sidecar_siemens": ("Resting state.", [FUNC + ({"Manufacturer": "Siemens"},)], []),
    "readme_prisma": ("Siemens Prisma fit, 64-channel coil.", [FUNC + ({},)], []),
    "bids_skyra_readme_prisma": ("Pilots on a Prisma fit.", [FUNC + ({"ManufacturersModelName": "Skyra"},)], []),
    "readme_ge": ("Acquired on a GE Healthcare Discovery MR750.", [FUNC + ({},)], []),
    "sidecar_philips_readme_ge": ("Earlier pilots used GE Healthcare scanners.",
                                  [FUNC + ({"Manufacturer": "Siemens"},)], []),
    "sex_recorded_f": ("Memory task.", [], ["F", "M"]),
    "sex_recorded_m": ("Memory task; women were excluded.", [], ["M", "M"]),
    "sex_text_women": ("22 women took part.", [], [None, None]),
    "sex_text_only": ("An all-female sample of 30 adults.", [], [None]),
    "sex_text_allfemale": ("An allfemale sample.", [], []),
    "sex_text_mixed": ("22 women and 20 men took part.", [], []),
    "sex_text_stimulus": ("Stories read in a woman's voice.", [], []),
    "age_readme": ("Sleep/infants study.", [], []),
    "age_profile": ("Sleep study.", [], []),
    "ge_profile": ("Resting state.", [FUNC + ({},)], []),
}
# What the LLM-written profile says; it is not the dataset's own text.
_PROFILES = {"age_profile": "Sleep of infants.", "ge_profile": "GE Healthcare scanner."}


async def _run(check):
    from sqlalchemy import text
    from sqlalchemy.ext.asyncio import AsyncSession

    ids = {key: uuid.uuid4() for key in _DATASETS}
    async with fresh_schema("venues") as engine:
        async with engine.begin() as conn:
            await run_statements(conn, _SCHEMA_SQL)
            for i, (key, (readme, files, sexes)) in enumerate(_DATASETS.items()):
                await conn.execute(text(
                    "INSERT INTO bids_datasets (id, name, description_text, readme_text, llm_profile) "
                    "VALUES (:id, :name, NULL, :readme, :profile)"),
                    {"id": ids[key], "name": f"Dataset {i}", "readme": readme,
                     "profile": _PROFILES.get(key)})
                for datatype, suffix, sidecar in files:
                    await conn.execute(text(
                        "INSERT INTO bids_objects VALUES (:id, 'sub-01', :dt, :sx, NULL, "
                        "CAST(:se AS JSON))"),
                        {"id": ids[key], "dt": datatype, "sx": suffix, "se": json.dumps(sidecar)})
                    await conn.execute(text(
                        "INSERT INTO bids_dataset_facets VALUES (:id, :dt, :sx, NULL)"),
                        {"id": ids[key], "dt": datatype, "sx": suffix})
                for n, sex in enumerate(sexes):
                    await conn.execute(text(
                        "INSERT INTO bids_participants VALUES (:id, :p, NULL, NULL, :sex)"),
                        {"id": ids[key], "p": f"sub-{n}", "sex": sex})
        async with AsyncSession(engine) as session:
            await check(session, ids)


async def _tiers(session, ids, condition, hoist=True) -> dict:
    """{dataset key: (level, reasons)} of the tier query for *condition*."""
    from sqlalchemy import text

    sql = ut.apply(_HEAD + condition, papers=False, hoist_terms=hoist)
    assert ut.LEVEL_COLUMN in sql, "the condition was not softened"
    rows = (await session.execute(text(sql))).mappings().all()
    by_id = {value: key for key, value in ids.items()}
    return {by_id[r["id"]]: (r[ut.LEVEL_COLUMN], r[ut.REASONS_COLUMN]) for r in rows}


def test_field_strength_from_sidecars_then_text():
    async def check(session, ids):
        for hoist in (True, False):
            found = await _tiers(session, ids, STRENGTH_7T, hoist)
            assert found == {
                "sidecar_7t": (0, None),
                "readme_7t_func": (1, "magnetic field strength not in the file metadata; "
                                      "the title, description or README names 7 T"),
                "readme_7t_anat": (1, "magnetic field strength not in the file metadata; "
                                      "the title, description or README names 7 T"),
            }   # a recorded 3T is not overruled by "our earlier 7T study"
        fmri = await _tiers(session, ids, STRENGTH_7T_FMRI)
        assert set(fmri) == {"sidecar_7t", "readme_7t_func"}   # the anatomy-only one has no fMRI
        # The same with the file part read from the facets summary.
        from services.database_stats.database_stats import PrecomputedTables, database_stats
        precomputed = database_stats.precomputed
        database_stats.precomputed = PrecomputedTables(facets=True)
        try:
            assert await _tiers(session, ids, STRENGTH_7T_FMRI) == fmri
        finally:
            database_stats.precomputed = precomputed
        # With a 'possible' level the full recorded check gives the same states.
        settings_obj.UNCERTAIN_POSSIBLE = True
        try:
            possible = await _tiers(session, ids, STRENGTH_7T)
        finally:
            settings_obj.UNCERTAIN_POSSIBLE = False
        assert {k: v for k, v in possible.items() if v[0] < 2} == found
    asyncio.run(_run(check))


def test_manufacturer_and_model_from_sidecars_then_text():
    async def check(session, ids):
        siemens = GE_OR_PHILIPS.replace("'%GE%'", "'%Siemens%'").replace("'%Philips%'", "'%Siemens%'")
        found = await _tiers(session, ids, siemens)
        assert found["sidecar_siemens"] == (0, None)
        assert found["readme_prisma"][0] == 1
        assert "sidecar_philips_readme_ge" in found and found["sidecar_philips_readme_ge"][0] == 0
        ge = await _tiers(session, ids, GE_OR_PHILIPS)
        # Text counts only where nothing is recorded: a recorded Siemens stays out.
        assert set(ge) == {"readme_ge"} and ge["readme_ge"][1].endswith("names GE or Philips")
        # The model recorded under the BIDS key (Skyra) excludes, whichever key the condition reads.
        for condition in (PRISMA, PRISMA.replace("ManufacturerModelName", "ManufacturersModelName"),
                          _rewritten(PRISMA)):
            model = await _tiers(session, ids, condition)
            assert set(model) == {"readme_prisma"}
    asyncio.run(_run(check))


def test_age_group_from_text_from_dataset_not_the_profile():
    infants = ("EXISTS(SELECT 1 FROM bids_participants AS p2 WHERE p2.dataset_id = d.id "
               "AND p2.age BETWEEN 0 AND 2)")

    async def check(session, ids):
        for hoist in (True, False):
            assert await _tiers(session, ids, infants, hoist) == {
                "age_readme": (1, "ages not recorded; the title, description or README "
                                  "names the age group")}
    asyncio.run(_run(check))


def test_participant_sex_from_records_then_text():
    async def check(session, ids):
        female = await _tiers(session, ids, FEMALE)
        assert female["sex_recorded_f"] == (0, None)
        assert "sex_recorded_m" not in female   # recorded, and no woman; its README text does not count
        for key in ("sex_text_women", "sex_text_only", "sex_text_allfemale", "sex_text_mixed"):
            assert female[key] == (1, "participant sex not recorded; the title, description or README names "
                                      "female participants"), key
        assert female.get("sex_text_stimulus", (None,))[0] != 1   # a voice, not a participant
        only = await _tiers(session, ids, ONLY_FEMALE)
        assert set(only) == {"sex_text_only", "sex_text_allfemale"}
        assert only["sex_text_only"][1].endswith("all participants are female")
    asyncio.run(_run(check))


def test_evidence_is_evaluated_once_per_dataset():
    from sqlalchemy import text

    async def check(session, ids):
        sql = ut.apply(_HEAD + FEMALE, papers=False, hoist_terms=True)
        plan = "\n".join((await session.execute(text("EXPLAIN " + sql))).scalars())
        # The record is looked up in one place, however many columns read the state.
        assert len(re.findall(r" on bids_participants uk(?:_\d+)?\b", plan)) == 1, plan
    asyncio.run(_run(check))


@pytest.mark.parametrize("strengths", [[7.0], [1.5], [3.0, 7.0], [9.4, 10.5, 11.7, 14.0]])
def test_field_strength_pattern_is_the_same_in_python_and_postgres(strengths):
    from sqlalchemy import text

    texts = [
        "7T", "7 T", "7-Tesla", "7.0T", "7 tesla", "at 7 T.", "(7T)", "7T/3T", "17T", "0.7T",
        "ses-7T", "7 T1w", "200 T/m/s", "1.5T", "1,5 T", "1.5 Tesla", "11.5T", "3T", "3.0 T",
        "a 3T scanner", "9.4T", "10.5 T", "14T", "4.7T", "TESLA", "7TESLA", "x7T", "7Tx", "_7T",
    ]
    python = re.compile(tier_scanner.field_strength_regex(strengths))
    postgres = tier_scanner.field_strength_regex(strengths, postgres=True)
    prefilter = tier_scanner.strength_tsquery(strengths)

    async def compare():
        async with fresh_schema("venues") as engine:
            async with engine.connect() as conn:
                for sample in texts:
                    hit = (await conn.execute(text("SELECT CAST(:t AS TEXT) ~ CAST(:p AS TEXT)"),
                                              {"t": sample, "p": postgres})).scalar()
                    assert hit is bool(python.search(sample)), (sample, strengths)
                    if hit:   # the indexed prefilter never loses a match
                        assert (await conn.execute(text(
                            "SELECT to_tsvector('bidseye_english_all', CAST(:t AS TEXT)) @@ "
                            "to_tsquery('bidseye_english', CAST(:q AS TEXT))"),
                            {"t": f"Data at {sample} here", "q": prefilter})).scalar(), (sample, prefilter)
    asyncio.run(compare())


@pytest.mark.parametrize("only", [False, True])
def test_sex_words_in_the_index_never_lose_a_match(only):
    from sqlalchemy import text

    from services.uncertain.fields.sex import evidence as tier_sex, patterns as sex_patterns

    samples = [
        "22 women", "22-women", "12 healthy young women", "a 34-year-old woman", "females: 12",
        "females:12", "women (n = 14)", "women(n=14)", "female=12", "12 females/13 males",
        "female participants", "subjects were female", "FEMALE PARTICIPANTS", "8 girls, 7 boys",
        "all-female", "all female", "allfemale", "female-only", "only women", "exclusively female",
        "all participants were female",
    ]
    condition = tier_sex.ProbableSexNamedEvidence(sex="female", only=only, alias="d").sql()
    regex = condition.split(" AND ", 1)[1][:-1]
    assert condition == f"(d.search_tsv @@ to_tsquery('bidseye_english', '{sex_patterns.sex_tsquery('female')}') AND {regex})"
    row = ("(SELECT CAST(:t AS TEXT) AS name, NULL AS description_text, NULL AS readme_text, "
           "to_tsvector('bidseye_english_all', translate(CAST(:t AS TEXT), '/', ' ')) AS search_tsv) AS d")

    async def compare():
        async with fresh_schema("venues") as engine:
            async with engine.connect() as conn:
                hits = 0
                for sample in samples:
                    with_index, alone = (await conn.execute(
                        text(f"SELECT {condition}, {regex} FROM {row}"),
                        {"t": f"Data of {sample} here"})).one()
                    assert with_index == alone, sample
                    hits += alone
                assert hits == (7 if only else len(samples))
    asyncio.run(compare())
