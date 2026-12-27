PRAGMA foreign_keys=ON;
CREATE TABLE paper(id TEXT PRIMARY KEY, title TEXT NOT NULL, level TEXT NOT NULL CHECK(level IN('certified','draft')), state TEXT NOT NULL, folder TEXT NOT NULL, file TEXT NOT NULL, sha256 TEXT NOT NULL, note TEXT);
CREATE TABLE edition(sha256 TEXT NOT NULL, paper TEXT NOT NULL REFERENCES paper(id), name TEXT NOT NULL, file TEXT, current INTEGER NOT NULL CHECK(current IN(0,1)), PRIMARY KEY(sha256,paper));
CREATE TABLE paper_doi(doi TEXT PRIMARY KEY, paper TEXT REFERENCES paper(id), concept_doi TEXT, state TEXT NOT NULL CHECK(state IN('published','reserved')), date TEXT, version TEXT, file TEXT, md5 TEXT, note TEXT);
CREATE TABLE certificate(id TEXT PRIMARY KEY, kind TEXT NOT NULL CHECK(kind IN('signed','review')), subject TEXT NOT NULL, declarations INTEGER, names INTEGER, checks TEXT NOT NULL, signature TEXT NOT NULL, sha256 TEXT, date TEXT, scope TEXT NOT NULL);
CREATE TABLE claim(id TEXT PRIMARY KEY, paper TEXT NOT NULL REFERENCES paper(id), edition TEXT NOT NULL, place TEXT, title TEXT, statement TEXT NOT NULL, state TEXT NOT NULL CHECK(state IN('verified','verified with condition','refuted','cited','not formalized','out of scope','axiom')), condition TEXT, method TEXT NOT NULL CHECK(method IN('signed Lean','review Lean','numeric','certificate','proof read','none')), evidence TEXT, lean TEXT, only_in_text TEXT,
 CHECK(state NOT LIKE 'verified%' OR method<>'none'), CHECK(state<>'verified with condition' OR length(condition)>0));
CREATE TABLE claim_certificate(claim TEXT NOT NULL REFERENCES claim(id), certificate TEXT NOT NULL REFERENCES certificate(id), PRIMARY KEY(claim,certificate));
CREATE TABLE corpse(id TEXT PRIMARY KEY, idea TEXT NOT NULL, cause TEXT NOT NULL, scope TEXT, standing TEXT NOT NULL, source TEXT NOT NULL, claim TEXT REFERENCES claim(id));
CREATE TABLE source(id TEXT PRIMARY KEY, doi TEXT, reference TEXT NOT NULL, topic TEXT NOT NULL, establishes TEXT, limits TEXT, we_infer TEXT, status TEXT NOT NULL CHECK(status IN('certified','identity only','needs review','no DOI','rejected')), support_checked TEXT, read TEXT, registry TEXT, registry_title TEXT, registry_year TEXT, used_in TEXT);
CREATE UNIQUE INDEX source_doi ON source(doi) WHERE doi IS NOT NULL AND status<>'rejected';
CREATE TABLE event(n INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT NOT NULL, registry TEXT NOT NULL, item TEXT NOT NULL, what TEXT NOT NULL);
CREATE TRIGGER event_keep1 BEFORE UPDATE ON event BEGIN SELECT RAISE(ABORT,'the history is append-only'); END;
CREATE TRIGGER event_keep2 BEFORE DELETE ON event BEGIN SELECT RAISE(ABORT,'the history is append-only'); END;
-- Derivations: a directed hypergraph. One row per derivation; all its premises are needed (AND). Several rows with one conclusion are alternatives (OR).
-- conclusion NULL: the premises jointly lead to a contradiction.
CREATE TABLE derivation(id TEXT PRIMARY KEY, conclusion TEXT REFERENCES claim(id), kind TEXT NOT NULL CHECK(kind IN('kernel proof','assembly','own check','printed proof','author tag','refutation')), complete INTEGER NOT NULL CHECK(complete IN(0,1)), certificate TEXT REFERENCES certificate(id), steps INTEGER, note TEXT);
CREATE TABLE premise(derivation TEXT NOT NULL REFERENCES derivation(id), claim TEXT NOT NULL REFERENCES claim(id), PRIMARY KEY(derivation,claim));
-- What killed a dead idea. Claims with one refutation number are needed together; other numbers are independent refutations.
-- The idea stays dead while one refutation stands. When the last one falls the case is reopened; that does not make the idea true.
CREATE TABLE corpse_cause(corpse TEXT NOT NULL REFERENCES corpse(id), refutation INTEGER NOT NULL DEFAULT 1, claim TEXT NOT NULL REFERENCES claim(id), PRIMARY KEY(corpse,refutation,claim));
-- Reopening a case: what changed, and later who verified the idea independently.
CREATE TABLE exhumation(corpse TEXT PRIMARY KEY REFERENCES corpse(id), at TEXT NOT NULL, changed TEXT NOT NULL CHECK(length(trim(changed))>0), verified_by TEXT);
CREATE TRIGGER death_needs_evidence BEFORE INSERT ON corpse WHEN length(trim(coalesce(NEW.cause,'')))=0 OR length(trim(coalesce(NEW.source,'')))=0 BEGIN SELECT RAISE(ABORT,'a dead idea needs a cause and a source'); END;
CREATE TRIGGER no_zombies BEFORE UPDATE OF state ON claim WHEN OLD.state='refuted' AND NEW.state LIKE 'verified%' AND NOT EXISTS(SELECT 1 FROM exhumation e JOIN corpse k ON k.id=e.corpse WHERE k.claim=OLD.id AND length(trim(coalesce(e.verified_by,'')))>0) BEGIN SELECT RAISE(ABORT,'a refuted claim returns only after its case was reopened and it was verified independently'); END;
CREATE INDEX premise_claim ON premise(claim);
CREATE VIEW descendant AS WITH RECURSIVE d(root,claim) AS (SELECT p.claim,v.conclusion FROM premise p JOIN derivation v ON v.id=p.derivation WHERE v.conclusion IS NOT NULL UNION SELECT d.root,v.conclusion FROM d JOIN premise p ON p.claim=d.claim JOIN derivation v ON v.id=p.derivation WHERE v.conclusion IS NOT NULL) SELECT root,claim FROM d;
-- Claims of different papers that cite exactly the same Lean statements: candidates for one common claim, not yet declared the same.
CREATE VIEW shared AS SELECT a.id AS claim, b.id AS other, a.lean FROM claim a JOIN claim b ON a.lean=b.lean AND a.paper<b.paper WHERE a.lean IS NOT NULL AND a.lean<>'' AND a.state<>'axiom';
