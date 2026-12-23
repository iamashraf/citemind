"""Retained editions (contract v0.4): what a PUT does to the ids in its supersedes list.

Pure functions over the manifest, no files and no locks. The store calls plan() before it embeds
and again under the writer lock, and apply() builds the one manifest that is committed.
"""

from dataclasses import dataclass

from citemind.provider.ingest_record import Rejected, invalid, named
from citemind.provider.store_disk import ENTRY_KEYS, tombstone


@dataclass(frozen=True)
class Plan:
    erase: tuple[str, ...] = ()  # v0.3: tombstoned by this PUT, their slots freed
    retire: tuple[str, ...] = ()  # current editions that this PUT supersedes and keeps (E3)
    link: tuple[str, str] | None = None  # E17: (naming record, valid_until) of a restored edition
    withdrawn: int = 0  # retain targets that were already withdrawn: no history to keep

    def retiring(self, by: str, until: str) -> dict[str, tuple[str, str]]:
        return {each: (by, until) for each in self.retire}


def new_entry(rec: dict, sha: str) -> dict:
    entry = {k: rec[k] for k in ENTRY_KEYS} | {"record_sha256": sha}
    return entry | {"keep_superseded": True} if rec["keep_superseded"] else entry


def verdict(entry: dict | None, rec: dict, sha: str) -> bool:
    """E6 steps 2 to 4: True for an exact repeat, False to go on, or Rejected (409)."""
    if entry is None:
        return False
    if entry["state"] == "withdrawn":
        raise Rejected(409, "withdrawn")  # a tombstone is final, whatever the revision
    exact = rec["revision"] == entry["revision"] and entry["record_sha256"] == sha
    if entry.get("superseded_by"):
        if exact:
            return True
        raise Rejected(409, "superseded")  # a superseded edition is immutable (D5)
    if rec["revision"] < entry["revision"]:
        raise Rejected(409, "stale_revision")
    if rec["revision"] == entry["revision"]:
        if not exact:
            raise Rejected(409, "revision_conflict")
        return True
    return False


def _later(entry: dict | None, rec: dict) -> None:
    """E7: a later revision of a live retain record keeps what made it one."""
    if not (entry and entry["state"] == "indexed" and entry.get("keep_superseded")):
        return
    if not rec["keep_superseded"]:
        raise invalid("keep_superseded")
    if not set(entry["supersedes"]) <= set(rec["supersedes"]):
        raise invalid("supersedes")
    if rec["effective_date"] != entry["effective_date"]:
        raise invalid("effective_date")


def _naming(manifest: dict[str, dict], doc_id: str) -> str | None:
    """E17: the record that names doc_id in a retain supersedes, live or withdrawn.

    A chain (C names A and B, B names A) has two: the lower one is the immediate successor.
    """
    held = [
        i for i, e in manifest.items() if e.get("keep_superseded") and doc_id in e["supersedes"]
    ]
    lowest = [i for i in held if not set(manifest[i]["supersedes"]) & set(held)]
    return min(lowest, default=None)


def plan(manifest: dict[str, dict], doc_id: str, rec: dict) -> Plan:
    """E6 steps 5 to 7: the targets, or Rejected (422, 409)."""
    entry = manifest.get(doc_id)
    _later(entry, rec)
    targets = rec["supersedes"]
    link = None
    if entry is None and (name := _naming(manifest, doc_id)):
        naming = manifest[name]
        if targets:
            raise invalid("supersedes")  # a restored edition names nothing: no cycle, no erasure
        if naming["state"] == "indexed" and not set(naming["labels"]) <= set(rec["labels"]):
            raise invalid("labels")  # E18 on restore
        link = (name, naming["effective_date"])
    names = named(manifest, doc_id, targets)  # absent ids a stored record already names
    retire, direct, withdrawn = [], [], 0  # direct: live editions this id already supersedes
    for each in targets:
        held = manifest.get(each)
        by = held.get("superseded_by") if held else None
        if held is None:
            if rec["keep_superseded"] and each not in names:
                raise invalid("supersedes")  # an absent id that is already named is a no-op
            if not rec["keep_superseded"] and _naming(manifest, each):
                raise Rejected(409, "superseded", "supersedes")  # E5: it would kill the E17 restore
        elif held["state"] == "withdrawn":
            withdrawn += 1
        elif not rec["keep_superseded"]:
            if by:
                raise Rejected(409, "superseded", "supersedes")  # E5: DELETE is the only erasure
        elif not by:
            retire.append(each)
        elif by == doc_id:
            direct.append(each)
        elif by not in targets:
            raise Rejected(409, "superseded", "supersedes")
    if any(not set(rec["labels"]) <= set(manifest[each]["labels"]) for each in (*retire, *direct)):
        raise invalid("labels")  # E18: whoever can read the old edition can read this one
    if not rec["keep_superseded"]:
        return Plan(erase=tuple(targets), link=link)
    return Plan(retire=tuple(retire), link=link, withdrawn=withdrawn)


def apply(
    m: dict, doc_id: str, entry: dict, plan: Plan, until: str, now: str, version: str
) -> None:
    """Edit the manifest copy m: the commit of the PUT, one swap, one index_version."""
    for each in plan.erase:
        m[each] = tombstone(m.get(each), now, version)
    for each in plan.retire:
        m[each] = m[each] | {
            "superseded_by": doc_id, "valid_until": until,
            "superseded_index_version": version, "updated_at": now,
        }  # fmt: skip
    restored = {}
    if plan.link:
        restored = {
            "superseded_by": plan.link[0], "valid_until": plan.link[1],
            "superseded_index_version": version,
        }  # fmt: skip
    m[doc_id] = (
        entry | {"state": "indexed", "updated_at": now, "applied_index_version": version} | restored
    )
