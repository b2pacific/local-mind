-- Personal agent memory. All nine layers; {EMBED_DIM} is substituted by agent/db.py.
-- Safe to re-run: every statement is IF NOT EXISTS / OR REPLACE.

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- ---------------------------------------------------------------- 1. event log
-- Append-only source of truth. Never edited; everything below is rebuildable.
CREATE TABLE IF NOT EXISTS events (
    id           BIGSERIAL PRIMARY KEY,
    source       TEXT        NOT NULL,              -- gmail | whatsapp | ...
    external_id  TEXT        NOT NULL,              -- stable id at the source
    ts           TIMESTAMPTZ NOT NULL,
    thread_id    TEXT,
    sender       TEXT,                              -- raw address or chat name
    recipients   TEXT[]      NOT NULL DEFAULT '{}',
    subject      TEXT,
    text         TEXT        NOT NULL DEFAULT '',
    kind         TEXT        NOT NULL DEFAULT 'unknown',  -- human | transactional | bulk
    from_me      BOOLEAN     NOT NULL DEFAULT FALSE,
    raw          JSONB,
    status       TEXT        NOT NULL DEFAULT 'new',      -- new | indexed
    identity_done BOOLEAN    NOT NULL DEFAULT FALSE,
    extract_done BOOLEAN     NOT NULL DEFAULT FALSE,
    ingested_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (source, external_id)
);
CREATE INDEX IF NOT EXISTS events_ts_idx        ON events (ts DESC);
CREATE INDEX IF NOT EXISTS events_thread_idx    ON events (source, thread_id);
CREATE INDEX IF NOT EXISTS events_status_idx    ON events (status) WHERE status = 'new';
CREATE INDEX IF NOT EXISTS events_identity_idx  ON events (identity_done) WHERE identity_done = FALSE;
CREATE INDEX IF NOT EXISTS events_kind_idx      ON events (kind);
-- For databases created before the extract pass existed.
ALTER TABLE events ADD COLUMN IF NOT EXISTS extract_done BOOLEAN NOT NULL DEFAULT FALSE;
CREATE INDEX IF NOT EXISTS events_extract_idx   ON events (extract_done) WHERE extract_done = FALSE;

-- -------------------------------------------------- 2. entities and identity
CREATE TABLE IF NOT EXISTS entities (
    id           BIGSERIAL PRIMARY KEY,
    kind         TEXT NOT NULL DEFAULT 'person',    -- person | org | project | place
    display_name TEXT NOT NULL,
    is_me        BOOLEAN NOT NULL DEFAULT FALSE,
    notes        TEXT,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS entities_name_trgm ON entities USING gin (display_name gin_trgm_ops);
-- Who this person is to me: family | close_friend | friend | work_colleague |
-- startup_professional | group | skip. Set by hand; the persona is written per audience.
ALTER TABLE entities ADD COLUMN IF NOT EXISTS audience TEXT;

-- One row per handle. The UNIQUE key is what makes resolution deterministic.
CREATE TABLE IF NOT EXISTS identifiers (
    id         BIGSERIAL PRIMARY KEY,
    entity_id  BIGINT NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    kind       TEXT   NOT NULL,                     -- email | phone | whatsapp | alias
    value      TEXT   NOT NULL,                     -- normalized (lowercased)
    confidence REAL   NOT NULL DEFAULT 1.0,
    source_event_id BIGINT REFERENCES events(id) ON DELETE SET NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (kind, value)
);
CREATE INDEX IF NOT EXISTS identifiers_entity_idx ON identifiers (entity_id);

-- Ambiguous matches queue here instead of being guessed at.
CREATE TABLE IF NOT EXISTS identity_review (
    id          BIGSERIAL PRIMARY KEY,
    kind        TEXT NOT NULL,
    value       TEXT NOT NULL,
    display_name TEXT,
    entity_id   BIGINT REFERENCES entities(id) ON DELETE CASCADE,
    candidate_entity_id BIGINT REFERENCES entities(id) ON DELETE CASCADE,
    reason      TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'open',       -- open | merged | rejected
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (kind, value, candidate_entity_id)
);

CREATE TABLE IF NOT EXISTS event_entities (
    event_id  BIGINT NOT NULL REFERENCES events(id) ON DELETE CASCADE,
    entity_id BIGINT NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    role      TEXT   NOT NULL,                      -- sender | recipient
    PRIMARY KEY (event_id, entity_id, role)
);
CREATE INDEX IF NOT EXISTS event_entities_entity_idx ON event_entities (entity_id);

-- ------------------------------------------------ 3. facts and relationships
-- Temporal: a new value closes the old row's valid_to, it never overwrites it.
CREATE TABLE IF NOT EXISTS facts (
    id              BIGSERIAL PRIMARY KEY,
    subject_entity_id BIGINT NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    predicate       TEXT NOT NULL,
    value           TEXT,
    value_entity_id BIGINT REFERENCES entities(id) ON DELETE SET NULL,
    valid_from      TIMESTAMPTZ,
    valid_to        TIMESTAMPTZ,
    confidence      REAL NOT NULL DEFAULT 0.5,
    source_event_id BIGINT REFERENCES events(id) ON DELETE SET NULL,
    status          TEXT NOT NULL DEFAULT 'active', -- active | review | retracted
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS facts_subject_idx ON facts (subject_entity_id, predicate);
CREATE INDEX IF NOT EXISTS facts_current_idx ON facts (subject_entity_id) WHERE valid_to IS NULL;
-- Re-reading an event must not duplicate what it already taught us.
CREATE UNIQUE INDEX IF NOT EXISTS facts_source_key ON facts
    (source_event_id, subject_entity_id, predicate, md5(coalesce(value, '')));

-- Facts used to be closed in the order they were read, which was newest first, so an old
-- value could end a newer one. Wherever that happened, redo the windows from the dates.
UPDATE facts f SET valid_to = t.ends FROM (
    SELECT id, lead(valid_from) OVER (
        PARTITION BY subject_entity_id, predicate ORDER BY valid_from, id) AS ends
    FROM facts a WHERE status = 'active' AND valid_from IS NOT NULL AND EXISTS (
        SELECT 1 FROM facts b WHERE b.subject_entity_id = a.subject_entity_id
          AND b.predicate = a.predicate AND b.valid_to < b.valid_from)) t
WHERE t.id = f.id AND f.valid_to IS DISTINCT FROM t.ends;

-- ------------------------------------------------------ 4. commitments / tasks
-- Exact by design, which is why it is SQL and not a vector index.
CREATE TABLE IF NOT EXISTS commitments (
    id                   BIGSERIAL PRIMARY KEY,
    owner_entity_id      BIGINT REFERENCES entities(id) ON DELETE SET NULL,
    counterparty_entity_id BIGINT REFERENCES entities(id) ON DELETE SET NULL,
    direction            TEXT NOT NULL DEFAULT 'i_owe',  -- i_owe | owed_to_me
    description          TEXT NOT NULL,
    due_at               TIMESTAMPTZ,
    status               TEXT NOT NULL DEFAULT 'open',   -- open | done | dropped
    source_event_id      BIGINT REFERENCES events(id) ON DELETE SET NULL,
    last_activity_at     TIMESTAMPTZ,
    created_at           TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS commitments_open_idx ON commitments (status, due_at) WHERE status = 'open';
CREATE UNIQUE INDEX IF NOT EXISTS commitments_source_key ON commitments
    (source_event_id, md5(description));
-- A later message that reads as if this was done, quoted. It is only ever a question:
-- `status` changes when I answer it, because a wrong guess would hide a real debt.
ALTER TABLE commitments ADD COLUMN IF NOT EXISTS suggested_quote TEXT;
ALTER TABLE commitments ADD COLUMN IF NOT EXISTS suggested_event_id BIGINT
    REFERENCES events(id) ON DELETE SET NULL;
-- Messages up to here were already read for that, so each is paid for once.
ALTER TABLE commitments ADD COLUMN IF NOT EXISTS checked_event_id BIGINT NOT NULL DEFAULT 0;
ALTER TABLE commitments ADD COLUMN IF NOT EXISTS closed_at TIMESTAMPTZ;
-- Said once, on the day it fell due.
ALTER TABLE commitments ADD COLUMN IF NOT EXISTS reminded_at TIMESTAMPTZ;

-- What I asked to be reminded of. waiting -> due -> done, or cancelled.
CREATE TABLE IF NOT EXISTS reminders (
    id         BIGSERIAL PRIMARY KEY,
    text       TEXT NOT NULL,
    due_at     TIMESTAMPTZ NOT NULL,
    status     TEXT NOT NULL DEFAULT 'waiting',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS reminders_open_idx ON reminders (due_at)
    WHERE status IN ('waiting', 'due');

-- --------------------------------------------------------- 5. search index
CREATE TABLE IF NOT EXISTS chunks (
    id        BIGSERIAL PRIMARY KEY,
    event_id  BIGINT NOT NULL REFERENCES events(id) ON DELETE CASCADE,
    ord       INT    NOT NULL,
    text      TEXT   NOT NULL,
    ts        TIMESTAMPTZ NOT NULL,
    source    TEXT   NOT NULL,
    kind      TEXT   NOT NULL,
    embedding VECTOR({EMBED_DIM}),
    fts       TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
    UNIQUE (event_id, ord)
);
CREATE INDEX IF NOT EXISTS chunks_fts_idx   ON chunks USING gin (fts);
CREATE INDEX IF NOT EXISTS chunks_ts_idx    ON chunks (ts DESC);
CREATE INDEX IF NOT EXISTS chunks_vec_idx   ON chunks USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS chunk_entities (
    chunk_id  BIGINT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
    entity_id BIGINT NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    PRIMARY KEY (chunk_id, entity_id)
);
CREATE INDEX IF NOT EXISTS chunk_entities_entity_idx ON chunk_entities (entity_id);

-- ------------------------------------------------------------- 6. episodes
CREATE TABLE IF NOT EXISTS episodes (
    id           BIGSERIAL PRIMARY KEY,
    kind         TEXT NOT NULL,                    -- thread | day
    period_start TIMESTAMPTZ NOT NULL,
    period_end   TIMESTAMPTZ NOT NULL,
    thread_id    TEXT,
    summary      TEXT NOT NULL,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);
-- One episode per thread, one per day: a re-summary updates it in place.
CREATE UNIQUE INDEX IF NOT EXISTS episodes_thread_key ON episodes (kind, thread_id)
    WHERE thread_id IS NOT NULL;
CREATE UNIQUE INDEX IF NOT EXISTS episodes_day_key ON episodes (kind, period_start)
    WHERE thread_id IS NULL;

-- Summaries are searched beside the messages. NULL means written or rewritten since it
-- was last embedded. No vector index: there are hundreds of these, not millions.
ALTER TABLE episodes ADD COLUMN IF NOT EXISTS embedding VECTOR({EMBED_DIM});
ALTER TABLE episodes ADD COLUMN IF NOT EXISTS fts TSVECTOR
    GENERATED ALWAYS AS (to_tsvector('english', summary)) STORED;

CREATE TABLE IF NOT EXISTS episode_events (
    episode_id BIGINT NOT NULL REFERENCES episodes(id) ON DELETE CASCADE,
    event_id   BIGINT NOT NULL REFERENCES events(id) ON DELETE CASCADE,
    PRIMARY KEY (episode_id, event_id)
);

-- ------------------------------------------------------- 8. agent action log
CREATE TABLE IF NOT EXISTS agent_actions (
    id               BIGSERIAL PRIMARY KEY,
    ts               TIMESTAMPTZ NOT NULL DEFAULT now(),
    kind             TEXT NOT NULL,                -- answer | draft | proposal
    trigger_event_id BIGINT REFERENCES events(id) ON DELETE SET NULL,
    question         TEXT,
    payload          JSONB,
    status           TEXT NOT NULL DEFAULT 'done', -- proposed | approved | rejected | done
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS agent_actions_ts_idx ON agent_actions (ts DESC);

-- ------------------------------------------------------------- 9. persona
-- A segment is one stretch of one conversation: the unit the persona is learned from.
-- Mail threads and chat exports both reduce to this shape, so the persona pipeline
-- never has to know which source a conversation came from.
CREATE TABLE IF NOT EXISTS segments (
    id           BIGSERIAL PRIMARY KEY,
    key          TEXT        NOT NULL UNIQUE,      -- stable: source|thread|first|last event
    source       TEXT        NOT NULL,
    thread_id    TEXT        NOT NULL,
    audience     TEXT        NOT NULL DEFAULT 'unlabeled',
    period_start TIMESTAMPTZ NOT NULL,
    period_end   TIMESTAMPTZ NOT NULL,
    messages     INT         NOT NULL,
    me_messages  INT         NOT NULL,
    text         TEXT        NOT NULL,             -- rendered, anonymized transcript
    mapped       BOOLEAN     NOT NULL DEFAULT FALSE,
    dropped      INT         NOT NULL DEFAULT 0,   -- observations that failed validation
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS segments_unmapped_idx ON segments (mapped) WHERE mapped = FALSE;
CREATE INDEX IF NOT EXISTS segments_audience_idx ON segments (audience);
CREATE INDEX IF NOT EXISTS segments_thread_idx   ON segments (source, thread_id);

CREATE TABLE IF NOT EXISTS segment_events (
    segment_id BIGINT NOT NULL REFERENCES segments(id) ON DELETE CASCADE,
    event_id   BIGINT NOT NULL REFERENCES events(id) ON DELETE CASCADE,
    PRIMARY KEY (segment_id, event_id)
);

-- One observation about how I behave, tied to the segment that evidences it. Every
-- quote in `evidence` was checked to appear verbatim in my own messages.
CREATE TABLE IF NOT EXISTS persona_observations (
    id         BIGSERIAL PRIMARY KEY,
    segment_id BIGINT NOT NULL REFERENCES segments(id) ON DELETE CASCADE,
    category   TEXT   NOT NULL,
    pattern    TEXT   NOT NULL,
    evidence   JSONB  NOT NULL DEFAULT '[]',
    audience   TEXT   NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS persona_obs_cat_idx ON persona_observations (category);
CREATE UNIQUE INDEX IF NOT EXISTS persona_obs_key ON persona_observations
    (segment_id, category, md5(pattern));

-- Observations merged across conversations. `count` is how many segments showed it,
-- which is what decides whether a pattern is strong enough to state plainly.
CREATE TABLE IF NOT EXISTS persona_patterns (
    id         BIGSERIAL PRIMARY KEY,
    category   TEXT   NOT NULL,
    pattern    TEXT   NOT NULL,
    count      INT    NOT NULL DEFAULT 1,
    audiences  TEXT[] NOT NULL DEFAULT '{}',
    evidence   JSONB  NOT NULL DEFAULT '[]',
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS persona_patterns_cat_idx ON persona_patterns (category, count DESC);
CREATE UNIQUE INDEX IF NOT EXISTS persona_patterns_key ON persona_patterns
    (category, md5(pattern));

CREATE TABLE IF NOT EXISTS persona_modules (
    id         BIGSERIAL PRIMARY KEY,
    audience   TEXT NOT NULL UNIQUE,               -- core | preferences | a derived group
    content    TEXT NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ------------------------------------- 10. what I like, from the whole mailbox
-- One row per brand, not per message: a mailbox is templated, so four hundred
-- messages from one shop are one signal. `tier` records WHY a cluster counts as
-- evidence about me (see prefs.py); it is decided in code, never by the model.
CREATE TABLE IF NOT EXISTS preference_clusters (
    id           BIGSERIAL PRIMARY KEY,
    key          TEXT   NOT NULL UNIQUE,     -- domain:zomato.co.in | stated:<event id>
    label        TEXT   NOT NULL,
    domains      TEXT[] NOT NULL DEFAULT '{}',
    sources      TEXT[] NOT NULL DEFAULT '{}',
    weight       REAL,                       -- fitted: attention.event_labels(), meaned
    judged_messages INT NOT NULL DEFAULT 0,  -- how many of its messages had a label
    messages     INT    NOT NULL DEFAULT 0,
    replied      INT    NOT NULL DEFAULT 0,  -- conversations of theirs I answered
    first_seen   TIMESTAMPTZ,
    last_seen    TIMESTAMPTZ,
    mapped       BOOLEAN NOT NULL DEFAULT FALSE,
    mapped_count INT    NOT NULL DEFAULT 0,  -- messages at map time, to spot growth
    updated_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);
-- Re-runnable: CREATE TABLE IF NOT EXISTS cannot add a column to a table that
-- already exists, so a change to a shipped table is applied here as well.
ALTER TABLE preference_clusters ADD COLUMN IF NOT EXISTS sources TEXT[] NOT NULL DEFAULT '{}';
ALTER TABLE preference_clusters ADD COLUMN IF NOT EXISTS weight REAL;
ALTER TABLE preference_clusters ADD COLUMN IF NOT EXISTS judged_messages INT NOT NULL DEFAULT 0;
DO $$ BEGIN
  IF EXISTS (SELECT 1 FROM information_schema.columns
             WHERE table_name = 'preference_clusters' AND column_name = 'tier') THEN
    ALTER TABLE preference_clusters ALTER COLUMN tier DROP NOT NULL;
  END IF;
END $$;
CREATE INDEX IF NOT EXISTS pref_clusters_unmapped_idx ON preference_clusters (mapped)
    WHERE mapped = FALSE;
CREATE INDEX IF NOT EXISTS pref_clusters_weight_idx ON preference_clusters (weight DESC);

CREATE TABLE IF NOT EXISTS preference_observations (
    id         BIGSERIAL PRIMARY KEY,
    cluster_id BIGINT NOT NULL REFERENCES preference_clusters(id) ON DELETE CASCADE,
    facet      TEXT   NOT NULL,   -- likes | dislikes | interests | brands_services | ...
    topic      TEXT   NOT NULL,
    detail     TEXT   NOT NULL DEFAULT '',
    weight     REAL,                         -- the cluster's fitted weight at map time
    evidence   JSONB  NOT NULL DEFAULT '[]',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
ALTER TABLE preference_observations ADD COLUMN IF NOT EXISTS weight REAL;
DO $$ BEGIN
  IF EXISTS (SELECT 1 FROM information_schema.columns
             WHERE table_name = 'preference_observations' AND column_name = 'tier') THEN
    ALTER TABLE preference_observations ALTER COLUMN tier DROP NOT NULL;
  END IF;
END $$;
CREATE INDEX IF NOT EXISTS pref_obs_facet_idx ON preference_observations (facet);
CREATE UNIQUE INDEX IF NOT EXISTS pref_obs_key ON preference_observations
    (cluster_id, facet, md5(topic));

-- The vocabulary of kinds this archive actually uses, derived in prefs.run_vocabulary
-- from what the model called things. This table is what the hard-coded facet list was.
CREATE TABLE IF NOT EXISTS preference_kinds (
    id         BIGSERIAL PRIMARY KEY,
    kind       TEXT   NOT NULL UNIQUE,       -- the canonical name
    raw        TEXT[] NOT NULL DEFAULT '{}', -- the wordings folded into it
    count      INT    NOT NULL DEFAULT 0,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- The merged view: one row per thing, with the counts computed from the groups.
CREATE TABLE IF NOT EXISTS preference_items (
    id         BIGSERIAL PRIMARY KEY,
    facet      TEXT   NOT NULL,
    topic      TEXT   NOT NULL,
    detail     TEXT   NOT NULL DEFAULT '',
    weight     REAL,                       -- fitted, weighted by messages behind it
    count      INT    NOT NULL DEFAULT 1,  -- distinct clusters
    messages   INT    NOT NULL DEFAULT 0,  -- messages behind those clusters
    evidence   JSONB  NOT NULL DEFAULT '[]',
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
ALTER TABLE preference_items ADD COLUMN IF NOT EXISTS weight REAL;
DO $$ BEGIN
  IF EXISTS (SELECT 1 FROM information_schema.columns
             WHERE table_name = 'preference_items' AND column_name = 'tier') THEN
    ALTER TABLE preference_items ALTER COLUMN tier DROP NOT NULL;
  END IF;
END $$;
DO $$ BEGIN
  IF EXISTS (SELECT 1 FROM information_schema.columns
             WHERE table_name = 'preference_items' AND column_name = 'tiers') THEN
    ALTER TABLE preference_items ALTER COLUMN tiers DROP NOT NULL;
  END IF;
END $$;
CREATE INDEX IF NOT EXISTS pref_items_facet_idx ON preference_items (facet, weight DESC);
CREATE UNIQUE INDEX IF NOT EXISTS pref_items_key ON preference_items (facet, md5(topic));

-- ------------------------ 11. attention: learned, never declared, any source
-- Sensors live in attention_features; the judgment lives in attention_weights and
-- attention_profile, both of which are fitted or written from the archive. Nothing
-- in schema.sql or in attention.py states what makes a message important.
CREATE TABLE IF NOT EXISTS attention_features (
    event_id   BIGINT PRIMARY KEY REFERENCES events(id) ON DELETE CASCADE,
    source     TEXT,
    features   JSONB   NOT NULL DEFAULT '{}',  -- sensor -> number, measured only
    replied    BOOLEAN,                        -- outcomes, observed after arrival
    starred    BOOLEAN,
    opened     BOOLEAN,                        -- NULL where the source cannot say
    engaged    BOOLEAN,                        -- the label: attention I actually paid
    judgment   REAL,                           -- the model against the derived profile
    because    TEXT,
    judge_evidence JSONB NOT NULL DEFAULT '[]',
    judged_at  TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS attn_feat_engaged_idx ON attention_features (engaged);
CREATE INDEX IF NOT EXISTS attn_feat_unjudged_idx ON attention_features (judged_at)
    WHERE judged_at IS NULL;
CREATE INDEX IF NOT EXISTS attn_feat_source_idx ON attention_features (source);

-- The standard itself, written by the model from both sides of my own behaviour.
CREATE TABLE IF NOT EXISTS attention_profile (
    id         BIGSERIAL PRIMARY KEY,
    kind       TEXT NOT NULL UNIQUE,
    content    TEXT NOT NULL,
    examples   JSONB NOT NULL DEFAULT '{}',    -- which events it was derived from
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Every number here is fitted. `cutoff` is chosen by F1 on held-out labels.
CREATE TABLE IF NOT EXISTS attention_weights (
    id         BIGSERIAL PRIMARY KEY,
    name       TEXT   NOT NULL UNIQUE,
    weights    JSONB  NOT NULL DEFAULT '{}',
    bias       REAL   NOT NULL DEFAULT 0,
    center     JSONB  NOT NULL DEFAULT '{}',   -- standardization, from the data
    scale      JSONB  NOT NULL DEFAULT '{}',
    cutoff     REAL,
    trained_on INT    NOT NULL DEFAULT 0,
    metrics    JSONB  NOT NULL DEFAULT '{}',
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- The queue, and the feedback loop: a verdict is a label that outranks behaviour.
CREATE TABLE IF NOT EXISTS escalations (
    id         BIGSERIAL PRIMARY KEY,
    event_id   BIGINT NOT NULL UNIQUE REFERENCES events(id) ON DELETE CASCADE,
    score      REAL   NOT NULL,
    prior      REAL,
    judgment   REAL,
    cutoff     REAL,
    reason     TEXT   NOT NULL DEFAULT '',
    evidence   JSONB  NOT NULL DEFAULT '[]',
    status     TEXT   NOT NULL DEFAULT 'open',  -- open | right | wrong
    verdict_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS escalations_open_idx ON escalations (status, score DESC)
    WHERE status = 'open';

-- ------------------- 12. what I did to a message, as the source reports it
-- Narrow on purpose: a source names the signals it can see ('trashed', 'archived',
-- 'starred', 'opened', ...) and new ones never need a migration. Nothing here says
-- what a signal MEANS; attention.py learns each one's direction from the archive.
CREATE TABLE IF NOT EXISTS event_signals (
    event_id BIGINT NOT NULL REFERENCES events(id) ON DELETE CASCADE,
    signal   TEXT   NOT NULL,
    value    REAL   NOT NULL DEFAULT 1,
    at       TIMESTAMPTZ,
    seen_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (event_id, signal)
);
CREATE INDEX IF NOT EXISTS event_signals_signal_idx ON event_signals (signal);

-- ------------ 13. who someone is to me, clustered from how I write to them
-- The seven hard-coded audience labels are gone. These two tables hold what replaced
-- them: sensors over my own outgoing messages, and groups fitted from those sensors
-- whose number is chosen by silhouette. A name is a label on a group that already
-- existed; it never decides membership.
CREATE TABLE IF NOT EXISTS audience_clusters (
    id         BIGSERIAL PRIMARY KEY,
    key        TEXT   NOT NULL UNIQUE,       -- stable across runs by centroid match
    name       TEXT,                         -- derived, or NULL until named
    centroid   JSONB  NOT NULL DEFAULT '{}',
    features   TEXT[] NOT NULL DEFAULT '{}', -- the sensor order of the centroid
    members    INT    NOT NULL DEFAULT 0,
    silhouette REAL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS entity_style (
    entity_id   BIGINT PRIMARY KEY REFERENCES entities(id) ON DELETE CASCADE,
    features    JSONB  NOT NULL DEFAULT '{}',
    my_messages INT    NOT NULL DEFAULT 0,
    cluster_id  BIGINT REFERENCES audience_clusters(id) ON DELETE SET NULL,
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS entity_style_cluster_idx ON entity_style (cluster_id);

-- My own say-so on who someone is, which the clustering must not overwrite.
ALTER TABLE entities ADD COLUMN IF NOT EXISTS audience_locked BOOLEAN NOT NULL DEFAULT FALSE;

-- ------------------------------------------- 14. the chat, so turns survive
CREATE TABLE IF NOT EXISTS chat_sessions (
    id         BIGSERIAL PRIMARY KEY,
    title      TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chat_turns (
    id         BIGSERIAL PRIMARY KEY,
    session_id BIGINT NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE,
    role       TEXT   NOT NULL,              -- user | agent
    text       TEXT   NOT NULL,
    steps      JSONB  NOT NULL DEFAULT '[]', -- which tools ran, for this turn
    sources    JSONB  NOT NULL DEFAULT '[]', -- the excerpts the answer cited
    -- The outcome gate.py learns from: did this turn search, and did the search bear
    -- anything. A turn that did not search stays NULL, because nobody knows what a
    -- search would have found.
    searched   BOOLEAN,
    cited      INT,
    -- Your own verdict on whether that turn needed the archive. It outranks `cited`,
    -- which is only a guess: a search returns something for any query at all.
    needed     BOOLEAN,
    best_match REAL,          -- how close the nearest chunk was; kept as diagnostic
    embedding  VECTOR({EMBED_DIM}),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS chat_turns_session_idx ON chat_turns (session_id, id);
-- Re-runnable: these three arrived after chat_turns shipped.
ALTER TABLE chat_turns ADD COLUMN IF NOT EXISTS searched BOOLEAN;
ALTER TABLE chat_turns ADD COLUMN IF NOT EXISTS cited INT;
ALTER TABLE chat_turns ADD COLUMN IF NOT EXISTS embedding VECTOR({EMBED_DIM});
ALTER TABLE chat_turns ADD COLUMN IF NOT EXISTS needed BOOLEAN;
ALTER TABLE chat_turns ADD COLUMN IF NOT EXISTS best_match REAL;
CREATE INDEX IF NOT EXISTS chat_turns_labelled_idx ON chat_turns (id DESC)
    WHERE searched AND embedding IS NOT NULL;

-- ------------------------------------------------------------ sync bookkeeping
CREATE TABLE IF NOT EXISTS sync_state (
    key        TEXT PRIMARY KEY,
    value      JSONB NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ------------------------------------------- 7. working memory (SQL views only)
CREATE OR REPLACE VIEW v_threads_awaiting_reply AS
SELECT source, thread_id,
       max(ts)                                      AS last_ts,
       (array_agg(sender  ORDER BY ts DESC))[1]     AS last_sender,
       (array_agg(subject ORDER BY ts DESC))[1]     AS subject,
       count(*)                                     AS messages
FROM events
WHERE thread_id IS NOT NULL AND kind = 'human'
GROUP BY source, thread_id
HAVING NOT (array_agg(from_me ORDER BY ts DESC))[1];

CREATE OR REPLACE VIEW v_open_commitments AS
SELECT c.id, c.direction, c.description, c.due_at, c.last_activity_at,
       o.display_name AS owner, p.display_name AS counterparty
FROM commitments c
LEFT JOIN entities o ON o.id = c.owner_entity_id
LEFT JOIN entities p ON p.id = c.counterparty_entity_id
WHERE c.status = 'open'
ORDER BY c.due_at NULLS LAST;

CREATE OR REPLACE VIEW v_top_correspondents AS
SELECT e.id, e.display_name, count(*) AS events, max(ev.ts) AS last_seen
FROM event_entities ee
JOIN entities e  ON e.id = ee.entity_id
JOIN events  ev  ON ev.id = ee.event_id
WHERE NOT e.is_me AND ev.kind = 'human'
GROUP BY e.id, e.display_name
ORDER BY events DESC;

-- Column list changed, and CREATE OR REPLACE cannot rename a view column.
DROP VIEW IF EXISTS v_preferences;
CREATE VIEW v_preferences AS
SELECT facet, weight, topic, detail, count AS clusters, messages, updated_at
FROM preference_items
ORDER BY weight DESC NULLS LAST, messages DESC;

CREATE OR REPLACE VIEW v_escalation_queue AS
SELECT e.id, e.score, e.cutoff, ev.source, ev.ts, ev.sender, ev.subject,
       e.reason, e.status
FROM escalations e JOIN events ev ON ev.id = e.event_id
WHERE e.status = 'open'
ORDER BY e.score DESC, ev.ts DESC;

CREATE OR REPLACE VIEW v_signal_rates AS
SELECT s.signal, count(*) AS messages,
       count(*) FILTER (WHERE af.replied) AS also_replied
FROM event_signals s
LEFT JOIN attention_features af ON af.event_id = s.event_id
GROUP BY s.signal
ORDER BY messages DESC;

-- ------------------------------- 16. acting: what it did, and what it asked first
-- Every other layer in this file records something that was observed. This one records
-- something the agent *did*, which is why it is the only table with a consent column.
--
-- A task is one instruction carried out by one driver. It is a row and not a log line
-- because it outlives the request that started it: the loop stops mid-task to ask
-- whether it may commit an action, and the page has to be able to find that question
-- after a reload.
CREATE TABLE IF NOT EXISTS act_tasks (
    id           BIGSERIAL PRIMARY KEY,
    ts           TIMESTAMPTZ NOT NULL DEFAULT now(),
    driver       TEXT NOT NULL,                     -- web | gui | shell
    task         TEXT NOT NULL,                     -- the instruction, verbatim
    session_id   BIGINT REFERENCES chat_sessions(id) ON DELETE SET NULL,
    status       TEXT NOT NULL DEFAULT 'running',
                 -- running | waiting | done | failed | refused | cancelled
    result       TEXT,
    steps        JSONB NOT NULL DEFAULT '[]'::jsonb,
    started_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    ended_at     TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS act_tasks_status_idx ON act_tasks (status, ts DESC);

-- A proposal is an agent_actions row with kind='proposal': the table was built with
-- `proposed | approved | rejected` in its status from the start, so consent needs no
-- new table, only the link back to the task that is blocked on it.
ALTER TABLE agent_actions ADD COLUMN IF NOT EXISTS task_id BIGINT
    REFERENCES act_tasks(id) ON DELETE CASCADE;
CREATE INDEX IF NOT EXISTS agent_actions_proposed_idx
    ON agent_actions (status, ts DESC) WHERE kind = 'proposal';

-- What the page polls: the questions waiting on an answer, newest last so the oldest
-- block is dealt with first.
CREATE OR REPLACE VIEW v_pending_proposals AS
SELECT a.id, a.ts, a.task_id, t.task, t.driver, a.question, a.payload
FROM agent_actions a JOIN act_tasks t ON t.id = a.task_id
WHERE a.kind = 'proposal' AND a.status = 'proposed'
ORDER BY a.ts;
