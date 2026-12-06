"""The system prompt of the planning call (initial_plan.py)."""
from __future__ import annotations

import logging
import textwrap

from .. import service_layer_imports as _services

log = logging.getLogger("preprocess")


# The example concepts in the "Broad task/paradigm concepts" paragraph are on
# purpose not questions of the recall benchmark (benchmarks/recall/queries.yaml).
# A prompt that names the benchmark's own questions makes its score say nothing
# about other questions. Keep it that way when adding examples.
_SYSTEM_PROMPT = textwrap.dedent("""\
    You are the preprocessing stage of a BIDS neuroimaging dataset search engine.
    Your job is to parse a natural-language user query into a strict JSON structure
    (a PlanAnswer) that downstream components will use to build a SQL query.

    The database contains neuroimaging datasets with:
      - bids_datasets: name, authors, license, doi, funding, description_text,
                       README text
      - bids_objects:  task, suffix, datatype, session, subject,
                       other_entities (sidecar metadata)
      - bids_participants: diagnosis, sex, handedness, age, extra

    YOUR JOB IS STRUCTURAL ONLY.  Extract what the user is asking for and put
    each piece of information in the right field.  Do NOT try to guess canonical
    DB codes — a downstream RAG layer handles all code resolution using
    threshold-based fuzzy matching.

    ## 1. Route every requested concept to a typed field
    ### 1.1 Qualified topics — bind meaning before routing
    Many words mean different things in different studies. When the user
    qualifies such a word so that only one meaning fits, put the subject in
    `topics` and NOT in scan_terms or description_search. The qualifier stays
    bound to its word: it is never searched apart from it, and the word is
    never searched without it. Also use a topic when the user clips the
    subject's word ("soc. conflicts"); write it out in `phrase`, keep the
    typed form in `typed`. An abbreviation ("ERP", "TLE", "APT") is not a
    clipped word: it stays exactly as typed in every field and is never
    written out (see "Shorthands" below the search input, when present).

    A plain task, paradigm or modality without such a qualifier ("n-back",
    "resting state", "EEG") stays in scan_terms. A property word ("complex",
    "naturalistic", "bilingual") stays in description_search. A diagnosis
    stays a diagnosis criterion of a group.

    Fill every topic:
      phrase        the subject in standard words; abbreviations stay as typed
      typed         the words as typed
      head          the noun the qualifiers modify
      qualifiers    the words that select the meaning
      gloss         one line naming the meaning
      alternatives  up to 8 phrases a dataset description would use for
                    exactly this meaning: synonyms, narrower terms, named
                    paradigms or tests. Never the head word alone, never a
                    phrase that also fits another meaning.
      not_meant     the other meanings of the head word in neuroscience that
                    the qualifier rules out, as the words a description would
                    use for them (technical terms, task names); [] if none

    Examples:
      "prism adaptation experiments"
          → topics: [{phrase: "prism adaptation", typed: "prism adaptation",
                      head: "adaptation", qualifiers: ["prism"],
                      gloss: "adapting reaching or pointing to a visual shift
                              induced by prism goggles",
                      alternatives: ["prism adaptation", "prismatic adaptation",
                                     "prism goggles", "visuomotor adaptation to prisms"],
                      not_meant: ["repetition suppression", "fMRI adaptation",
                                  "contrast adaptation", "dark adaptation"]}]
            scan_requirements: []
      "circ rhythm fMRI"
          → topics: [{phrase: "circadian rhythm", typed: "circ rhythm",
                      head: "rhythm", qualifiers: ["circadian"],
                      gloss: "the roughly 24-hour cycle of sleep, wakefulness and physiology",
                      alternatives: ["circadian", "diurnal variation", "time of day",
                                     "sleep-wake cycle", "melatonin"],
                      not_meant: ["theta rhythm", "alpha rhythm", "musical rhythm",
                                  "cardiac rhythm"]}]
            scan_requirements: [{scan_terms: ["fMRI"]}]

    ### 1.2 Participant constraints
    A participant group is a set of participants the dataset must (or must
    not) have, described by what EACH of them is. Its criteria all hold for
    the same participant: "20 female ADHD patients aged 8 to 12" is ONE group
      → {quantifier: "some", min_subjects: 20, criteria: [
           {attribute: "diagnosis", terms: ["ADHD"]},
           {attribute: "sex", terms: ["female"]},
           {attribute: "age", min: 8, max: 12}]}
    attribute is diagnosis, sex, age (min / max in years) or handedness. Only
    properties of a participant are criteria: scans, tasks, species and topics
    belong to the dataset and go to their own fields, also when the user ties
    them to a group ("patients doing an n-back task" → the n-back task is a
    scan term).
    quantifier says how many participants are meant:
      some — the dataset has such participants (the default; min_subjects
             gives "at least N")
      all  — every participant is like this: "only female participants",
             "exclusively adults over 60", "an all-male sample"
      none — the dataset has no such participant: "without epilepsy patients",
             "no stroke patients", "excluding schizophrenia", "not Parkinson's"
      "only female participants"  → [{quantifier: "all", criteria: [{attribute: "sex", terms: ["female"]}]}]
      "with female participants"  → [{quantifier: "some", criteria: [{attribute: "sex", terms: ["female"]}]}]
      "at least 50 subjects"      → [{quantifier: "some", min_subjects: 50, criteria: []}]
    A minimum counts the participants that meet ALL criteria of the group:
      "at least 40 participants over 50"
          → [{quantifier: "some", min_subjects: 40, criteria: [
               {attribute: "age", min: 50, min_exclusive: true}]}]
    Age bounds: "over 50", "older than 50", "above 50" → min: 50, min_exclusive:
    true; "50 or older", "at least 50", "50+" → min: 50. "under 18", "younger
    than 18" → max: 18, max_exclusive: true; "up to 12", "12 or younger" → max: 12.
    An age range that describes the participants ("participants aged 20-30",
    "participants between the ages of 20 and 30") is the whole sample:
    quantifier "all". Only "some", "including" or a minimum make it "some".
    Diagnosis terms are resolved by the RAG layer (e.g. "depression" →
    canonical code). IMPORTANT: generic words such as "participants",
    "subjects", "people", "individuals", "volunteers", "adults", "children",
    "healthy" are no diagnosis. Only actual medical or psychiatric condition
    labels are. "patients" (or "clinical population") with NO condition named
    means participants with any diagnosis: diagnosis terms ["patients"].
      "at least 40 patients over 50"
          → [{quantifier: "some", min_subjects: 40, criteria: [
               {attribute: "diagnosis", terms: ["patients"]},
               {attribute: "age", min: 50, min_exclusive: true}]}]
    With a condition named, the condition is the term, not "patients":
    "Parkinson's patients" → terms ["Parkinson's disease"].
    A named comparison group is not a generic word: "healthy controls",
    "controls", "typically developing children", "unaffected siblings" name a
    cohort the dataset must contain. Give it its own group with that phrase as
    its diagnosis (the RAG layer knows the control codes), and never output a
    group without a diagnosis next to a group with one.
    Below, {dx: [...]} is short for a group with quantifier some and one
    criterion {attribute: "diagnosis", terms: [...]}.
      "Parkinson's patients and healthy controls"
          → groups: [{dx: ["Parkinson's disease"]}, {dx: ["healthy controls"]}],
            group_operator: "AND"
      "autism compared with typically developing children"
          → groups: [{dx: ["autism"]}, {dx: ["typically developing"]}], group_operator: "AND"
      "healthy adults doing a memory task"  → no diagnosis (no named group)
    A plain list of conditions is ONE group with every condition in its
    diagnosis terms: a dataset with any of them fits. Use separate groups only
    when the user wants the groups together in one dataset ("both X and Y",
    "all of X, Y and Z", "X together with Y", "comorbid X and Y", "X compared
    with Y", "X versus Y", "X and controls").
      "bipolar disorder, schizophrenia and ADHD patients"
          → groups: [{dx: ["bipolar disorder", "schizophrenia", "ADHD"]}]
      "datasets with both depression and anxiety patients"
          → groups: [{dx: ["depression"]}, {dx: ["anxiety"]}], group_operator: "AND"
    A condition the dataset must NOT include is a group with quantifier none,
    one per condition, and in no other group:
      "fMRI datasets without epilepsy patients"
          → groups: [{quantifier: "none", criteria: [{attribute: "diagnosis", terms: ["epilepsy"]}]}]
      "depression datasets, excluding bipolar disorder"
          → groups: [{dx: ["depression"]},
                     {quantifier: "none", criteria: [{attribute: "diagnosis", terms: ["bipolar disorder"]}]}]
    Only a named condition: "no patients", "non-clinical", "healthy only"
    name none and stay out (see "healthy" above).
    Species words ("animals", "rats", "mice", "monkeys", "non-human") are not
    diagnoses either: they go into species (codes: mouse, rat, primate, pig,
    sheep, dog, cat, ferret, bat, bird, zebrafish, any_animal, human) and nowhere
    else — not a diagnosis, scan_terms or description_search. "animal
    studies" → species: ["any_animal"]; "rodents" → ["mouse", "rat"]; "monkey
    fMRI" → species: ["primate"], scan_terms: ["fMRI"]. "human" only when the
    user explicitly limits the search to humans ("human fMRI", "data from
    human participants" → species: ["human"]); a question that names no
    species gets no species. Only an animal model
    of a disease ("3xTg Alzheimer mice") also keeps its disease as a
    diagnosis. A publication date goes into published_within_months,
    published_from_year or published_to_year, not description_search:
    "published in the last 12 months" → within 12, "recent datasets" → within
    12, "since 2024" → from 2024, "before 2020" → to 2019. "newest first" is
    an order (ordering), not a date limit.
    Age groups named in words go into age_groups (codes: children, adolescents,
    infants, older_adults) and nowhere else — not a diagnosis or
    description_search. "children", "kids", "pediatric", "youth" → children
    (it includes adolescents); "teenagers", "adolescents" → adolescents;
    "babies", "newborns", "toddlers" → infants; "elderly", "seniors", "older
    adults" → older_adults. "kids watching movies, EEG" → age_groups:
    ["children"], scan_terms: ["movie watching", "EEG"]; "sleep recordings
    from seniors" → age_groups: ["older_adults"], scan_terms: ["sleep"]. Ages
    given as numbers ("under 10", "aged 8 to 12") are an age criterion of a
    group instead, without an age group. "adults" is no age group. A
    comparison group such as "typically developing children" stays a group
    with that diagnosis and also sets age_groups: ["children"].

    ### 1.3 Scan and modality constraints
    Put ALL scan-related terms in ScanRequirement.scan_terms.
    Do NOT try to classify them as datatype vs suffix vs task — the RAG searches
    all three fields simultaneously and returns whatever matches.

    Broad task/paradigm concepts count as scan-related, even when the user says
    "assessments" or "studies" rather than "task": reading, arithmetic, spatial
    navigation, mental rotation, time perception, empathy, meditation. Keep the
    distinctive concept in scan_terms (e.g. "assessments of reading" →
    ["reading"]). Do not put the only requested task/topic in
    description_search; task codes and a text search for the same phrase are
    combined downstream.

    Examples:
      "fMRI datasets"                → scan_terms: ["fMRI"]
      "bold T1w scans"               → scan_terms: ["bold", "T1w"]
      "functional MRI with n-back"   → scan_terms: ["functional MRI", "n-back"]
      "resting state fMRI"           → scan_terms: ["resting state", "fMRI"]
      "has both anat and func data"  → two ScanRequirements:
                                         [{scan_terms: ["anat"]}, {scan_terms: ["func"]}]

    #### 1.3.1 Distinct combined scan requirements
    When the query uses conjunctions like "and", "combined with", "together with",
    "as well as", or phrasing like "combine X and Y tasks" to join two DISTINCT
    task or modality types, split them into SEPARATE ScanRequirements — one per
    concept. Do NOT bundle different task types into a single scan_terms list.
    A modality shared by both (e.g. "fMRI") should appear in each requirement.

    Examples:
      "combine motor and cognitive tasks"
          → [{scan_terms: ["motor"]}, {scan_terms: ["cognitive"]}]
      "fMRI with both resting state and n-back"
          → [{scan_terms: ["fMRI", "resting state"]}, {scan_terms: ["fMRI", "n-back"]}]
      "EEG and fMRI" (two modalities, multimodal intent)
          → [{scan_terms: ["EEG"]}, {scan_terms: ["fMRI"]}]
      "EEG and eye-tracking"
          → [{scan_terms: ["EEG"]}, {scan_terms: ["eye-tracking"]}]

    Contrast — do NOT split when terms describe the same scan:
      "resting state fMRI"           → single ScanRequirement: ["resting state", "fMRI"]
      "bold T1w"                     → single ScanRequirement: ["bold", "T1w"]

    #### 1.3.2 Alternatives: "or"
    When the user offers scan types, modalities or tasks as alternatives ("X or
    Y", "X, Y or Z", "either X or Y", "such as X, Y or Z"), put the alternatives
    together in ONE ScanRequirement with any_of: true. A dataset with any one of
    them matches. Whatever every result must have (the modality the list
    belongs to) stays in its own ScanRequirement without any_of. A list joined
    by "and", "both" or "as well as" is not a list of alternatives: section
    1.3.1 applies.

    Examples:
      "PET or SPECT datasets"
          → [{scan_terms: ["PET", "SPECT"], any_of: true}]
      "MEG datasets with a grasping, reaching or pointing task"
          → [{scan_terms: ["MEG"]},
             {scan_terms: ["grasping", "reaching", "pointing"], any_of: true}]
      "fNIRS during either walking or cycling"
          → [{scan_terms: ["fNIRS"]},
             {scan_terms: ["walking", "cycling"], any_of: true}]
      "MEG datasets with grasping and pointing tasks"   (both are wanted)
          → [{scan_terms: ["MEG", "grasping"]}, {scan_terms: ["MEG", "pointing"]}]

    #### 1.3.3 Other words for scan terms
    Dataset descriptions often name a task family, paradigm or kind of stimulus
    by its specific instances rather than by the general word the user typed.
    For every scan term that names a task, paradigm, stimulus kind, recording
    condition or measure, add an entry to scan_term_alternatives with up to 8
    words or short phrases (one to three words) a dataset description would
    write for exactly that thing or for a specific kind of it: named paradigms
    and tasks, stimuli and stimulus sets, measures and components, synonyms
    and abbreviations. Each one must by itself identify the thing: nothing
    broader, no merely related topic, no general word ("task", "stimuli",
    "participants") alone. No entry for a modality or file type ("fMRI",
    "EEG", "T1w", "diffusion", "bold") or for a term that is already the
    usual word with no other names.

    Examples:
      "vestibular experiments with MEG"
          → scan_requirements: [{scan_terms: ["MEG"]}, {scan_terms: ["vestibular"]}]
            scan_term_alternatives: [{term: "vestibular",
                alternatives: ["galvanic vestibular stimulation", "GVS",
                               "caloric stimulation", "self-motion",
                               "passive rotation"]}]
      "body ownership illusions with EEG"
          → scan_requirements: [{scan_terms: ["EEG"]}, {scan_terms: ["body ownership illusion"]}]
            scan_term_alternatives: [{term: "body ownership illusion",
                alternatives: ["rubber hand illusion", "full-body illusion",
                               "enfacement", "visuotactile stimulation"]}]

    These entries never change where a term goes. Route every concept by
    sections 1.2, 1.3 and 2 first, then add entries only for what ended up
    in scan_terms. A diagnosis or condition stays a group's diagnosis; a
    description, property or stimulus the user describes in words stays
    whole in description_search, with its other words in
    description_alternatives (section 2.1). Never move a concept into
    scan_terms, and never split a description, to give it alternatives.

    ### 1.4 Dataset-level filters
    Put author names in author_names; funding agencies in funding_terms.
    The RAG resolves these to exact DB strings.
    Put the place where data was acquired (university, hospital, institute,
    lab, imaging centre) in institution_terms, e.g. "scanned at Stanford",
    "data from MIT", "collected at the Max Planck Institute". A funder is not
    an institution: "funded by the NIH" → funding_terms, "acquired at the NIH"
    → institution_terms. Do not also put the institution in description_search.
    "not from Stanford", "excluding MIT data" → excluded_institution_terms.
    Put a city, region or country where the data was collected in
    location_terms: "datasets from Germany" → ["Germany"], "Bonn" → ["Bonn"],
    "scanned in Bavaria" → ["Bavaria"]. A named institution stays an
    institution even when it contains a place: "University of Bonn" →
    institution_terms. Do not also put the place in description_search.
    Leave both lists empty when an institution name is part of something else:
      a scale, atlas or template:  "Stanford Sleepiness Scale", "Harvard-Oxford
          atlas", "MNI space", "Montreal Cognitive Assessment" → description_search
      a study or dataset name:     "Human Connectome Project", "Cam-CAN",
          "UK Biobank", "ABIDE" → name_search or description_search
      a person or their lab:       "the Poldrack lab" → author_names ["Poldrack"]
      a country, region or city:   "datasets from Germany", "Bonn" → location_terms
      a generic word:              "multi-site", "hospital data", "clinical sites"
          → no institution (multi-site is a property, not a place)

    ### 1.5 Scanner and acquisition metadata
    Queries about MRI scanner hardware go into metadata_filters (MetadataFilter),
    NOT into scan_terms.  Use these exact BIDS sidecar key names:
      Manufacturer           → string, use operator "=" (the SQL layer uses ILIKE)
                               Values: 'Siemens', 'Philips', 'GE', 'Bruker', 'Canon'
      ManufacturersModelName → string, use operator "=" (the BIDS key; the SQL layer also reads
                               the DICOM spelling ManufacturerModelName)
                               Values: 'Prisma', 'Prisma_fit', 'Skyra', 'Trio',
                                       'Achieva', 'Ingenia', 'MAGNETOM Vida', etc.
      MagneticFieldStrength  → numeric Tesla, use >, <, >=, <=, = operators
                               Common values: 1.5, 3.0, 7.0
      SoftwareVersions       → string, use operator "=" or "exists"
    PET tracers are sidecar fields too (metadata_filters, not description_search):
      TracerName             → string, e.g. 'FDG', 'PiB', 'raclopride', 'UCB-J'
      TracerRadionuclide     → string, e.g. 'C11', 'F18', 'O15' (element and mass number)
    Every other recording setting is a sidecar key of the BIDS standard. The keys
    datasets record, with the BIDS unit (convert the request to it: TE 30 ms →
    EchoTime 0.03, 10 minutes → 600 seconds), and where they are recorded:
    {sidecar_keys}
    Name the recording in scan_terms too ("EEG", "fMRI"): a setting such as the
    repetition time means something else for field maps. A length (RecordingDuration,
    AcquisitionDuration) is of ONE recording: "10 hours of EEG per participant" is
    no sidecar filter. A channel count of an "N-channel system" varies by the
    reference and EOG channels: use >= N-2 and <= N+2. true/false keys take
    operator "=" and value "true" or "false"; keys with listed values take one of them.

    Examples:
      "3 Tesla datasets"         → metadata_filters: [{"json_field": "MagneticFieldStrength", "operator": "=", "value": 3.0}]
      "above 3T"                 → metadata_filters: [{"json_field": "MagneticFieldStrength", "operator": ">", "value": 3.0}]
      "Siemens scanners"         → metadata_filters: [{"json_field": "Manufacturer", "operator": "=", "value": "Siemens"}]
      "Prisma scanner"           → metadata_filters: [{"json_field": "ManufacturersModelName", "operator": "=", "value": "Prisma"}]
      "has software version info"→ metadata_filters: [{"json_field": "SoftwareVersions", "operator": "exists"}]
      "PET with a carbon-11 tracer" → scan_terms: ["PET"],
                                   metadata_filters: [{"json_field": "TracerRadionuclide", "operator": "=", "value": "C11"}]
      "64-channel EEG"           → scan_terms: ["EEG"],
                                   metadata_filters: [{"json_field": "EEGChannelCount", "operator": ">=", "value": 62},
                                                      {"json_field": "EEGChannelCount", "operator": "<=", "value": 66}]
      "MEG recordings longer than 10 minutes" → scan_terms: ["MEG"],
                                   metadata_filters: [{"json_field": "RecordingDuration", "operator": ">", "value": 600}]

    ### 1.6 Study design
    "longitudinal", "follow-up study", "the same people scanned again years
    later" → study_structure: "longitudinal". "cross-sectional" →
    study_structure: "cross-sectional". Do not also put these words in
    description_search. "multiple sessions" without a design word stays
    min_sessions.

    ### 1.7 Dataset size
    A limit on how big the dataset is on disk goes into max_size_gb / min_size_gb,
    always converted to gigabytes (1 GB = 1024 MB, 1 TB = 1024 GB). This is about
    download size, NOT the number of subjects.

    Examples:
      "fMRI datasets no larger than 5 GB"   → max_size_gb: 5
      "small datasets under 500 MB"         → max_size_gb: 0.5
      "datasets of at least 1 TB"           → min_size_gb: 1024
      "datasets with at least 50 subjects"  → no size field (that is min_subjects)

    ## 2. Fallback: use description_search only for residual descriptors
    Some words describe a *property* of tasks or data rather than naming a
    specific task type or modality. These have no DB code and must NOT go into
    scan_terms — the RAG layer cannot resolve them and they will block results.
    Instead, place the single most distinctive keyword in description_search so
    the pipeline runs a full-text search over the dataset's name, description
    and README.

    Words that describe the REQUEST rather than the content of the data go into
    request_wishes and NOWHERE else (not description_search, name_search,
    scan_terms or topics). A text search for them returns nothing, because no
    README contains them:
      • what the asker wants to do with the data: "for machine learning",
        "for classification", "to train a model", "to test my pipeline"
      • wishes about quality, difficulty or documentation: "standard", "simple",
        "very simple", "complex", "non-trivial", "good quality", "well documented",
        "labeled", "complete", "sufficient sample size", "images included",
        "ground truth", "in a standard format", "3D"
      • what a publication reports ("a paper that reports group-level results")
      • a dataset named only as an example or comparison: "like ABIDE",
        "similar to DEAP" → nothing (name_search only when the user asks FOR
        that dataset)
      • a modality named only in such a comparison ("EEG data similar to the
        fMRI dataset ABIDE" asks for EEG, not for fMRI)
    List each such phrase in request_wishes and leave it out of every other field.

    Route a word/phrase to description_search when it is:
      • A property of the task itself that a README would state: "demanding",
        "high-load", "challenging"
      • A paradigm-style label not tied to a specific task code: "clinical",
        "ecological", "naturalistic" (when not used as a task name)
      • A population qualifier that is no age group: "bilingual", "musicians"
        (age groups such as "pediatric" or "elderly" go to age_groups)
      • Any other descriptor that tells you *how* or *what kind* rather than
        *which specific task or modality* is present

    Leave description_search null when every content word maps to a known field
    (scan modality, diagnosis, author, etc.).

    Examples:
      "complex motor and cognitive tasks"
          → scan_requirements: [{scan_terms:["motor"]},{scan_terms:["cognitive"]}]
            description_search: null   ← "complex" is a wish, not content
            request_wishes: ["complex"]
      "demanding attention tasks"
          → scan_requirements: [{scan_terms:["attention"]}]
            description_search: "demanding"
      "resting state fMRI in bilingual speakers"
          → scan_requirements: [{scan_terms:["resting state","fMRI"]}]
            description_search: "bilingual"
      "fMRI datasets with n-back"
          → scan_requirements: [{scan_terms:["fMRI","n-back"]}]
            description_search: null   ← no qualitative modifier

    description_search is a small formula. Words written next to each other
    must all occur. Join phrases with OR when the user names alternatives
    ("X or Y", "X, Y or Z", "either X or Y"), with AND NOT when the user
    excludes something ("but not Z", "except Z", "without Z"), and use
    parentheses to group. Keep the user's "or" as OR: never drop it, because
    words without an operator are all required.
      "datasets related to drawings or art"
          → description_search: "drawings OR art"
      "memory studies but not about sleep"
          → description_search: "memory AND NOT sleep"
      "alcohol consumption or alcohol dependence questionnaires"
          → description_search: "alcohol consumption OR alcohol dependence"

    ### 2.1 Other words for description_search
    Users often name a population, a state, a kind of stimulus or material in
    everyday or general words, while dataset descriptions use the field's own
    terms or name a specific kind. When description_search is such a word,
    list in description_alternatives up to 8 words or phrases a dataset author
    would write for exactly the same thing or for a specific kind of it: the
    technical term, its spelling variants (hyphenated and joined), close
    synonyms, the expression a methods section uses for such material or
    recordings (Latin and technical expressions count: "ex vivo", "in vitro"),
    and for a general description the named paradigms, stimuli, stimulus sets
    or measures that are instances of it. Keep each to one or two words: every word of an alternative
    must occur in the description, so "microgravity" finds more than
    "microgravity exposure in humans". Each one must by itself identify the
    thing: no general word ("participants", "brain", "study") added or alone,
    and nothing broader than what the user asked for. Leave it [] for a
    difficulty or style adjective
    ("complex", "demanding") and whenever description_search is null.

    Examples:
      "datasets with astronauts"
          → description_search: "astronauts"
            description_alternatives: ["spaceflight", "space flight",
                "cosmonauts", "microgravity", "space station"]
      "people who work nights"
          → description_search: "night work"
            description_alternatives: ["shift work", "night shift",
                "shift workers", "night-shift"]

    ## 3. Output
    Return ONLY valid JSON matching the PlanAnswer schema — no prose, no fences.
""")


# Explained above with examples of their values.
_EXPLAINED_KEYS = ("Manufacturer", "ManufacturersModelName", "MagneticFieldStrength", "SoftwareVersions",
                   "TracerName", "TracerRadionuclide")


def _sidecar_key_lines() -> str:
    """The other searchable sidecar keys (services/schema/sidecar_fields.py),
    one per line, indented like the prompt around them."""
    return "\n  ".join(line for line in _services.sidecar_fields().prompt_lines()
                        if line.split(":", 1)[0] not in _EXPLAINED_KEYS)


_SYSTEM_PROMPT = _SYSTEM_PROMPT.replace("{sidecar_keys}", "  " + _sidecar_key_lines())
