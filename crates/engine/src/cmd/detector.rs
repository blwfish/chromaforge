//! User-trained detectors (`detector.*`): train a named linear head on the cached CLIP embeddings from labelled
//! examples, apply it to a scope, look at the ranked result, and save it as a collection when asked. No menu, no
//! dialog: these are for MCP, the CLI and the control channel (phase 1). The work is in `crate::ml::detect`; on the
//! web build every command says it is not available there.

use super::{CommandSpec, cmd};

pub fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(
            query "detector.fit",
            "Detector: Train",
            [],
            None,
            "{name, positives, negatives, overwrite?: false (replaces the saved labels with exactly these sources), seed?: 1, prevalence?: 0..1 exclusive, restricted?: bool, wait?: false} → {job} (with `wait`, the status): trains a detector on indexed photos (run `ml.index` first; a photo not indexed is counted `notIndexed`). `positives` / `negatives` are objects of sources, any mix, unioned: {ids?: [id], album?: name | id, keyword?, flag?: pick | reject, rating?: {min?, max?}, within?: {ids | album | path, recursive?} (limits keyword, flag, rating), random?: {count, from: {ids | album | path, recursive?}} (negatives only)}. At least 20 photos and 5 bursts per class, no burst holding over 40% of the positives. Reports a nested grouped 5-fold cross-validation (average precision, precision at R/4, R/2, R, recall at precision and at false-positive rate) and keeps the labels in this library's `detector-labels/`; `restricted: true` marks a detector fitted with material that must not leave this machine (it is kept by `refit` and by `fit overwrite` when omitted). Refusals come back as {refused: true, fault, message, details?} with no change",
            super::always,
            |s, p| s.detector_fit(p)
        ),
        cmd!(
            query "detector.refit",
            "Detector: Retrain",
            [],
            None,
            "{name, add?: {positives?, negatives?}, remove?: {positives?, negatives?}, seed?, prevalence?, adoptLabels?: false, acknowledgeRebuilt?: false, wait?: false} → {job}: trains again from this library's saved labels (plus `add`, minus `remove`, source objects as `detector.fit`; a saved label is only ever removed by `remove`: one whose photo is deleted, browsed only, unknown or changed is kept and left out, counted `skippedDeleted`, `skippedLocal`, `unknownIds` or `changedFingerprint`; `add` of its id labels the photo as it is now) onto the active model, which also rebuilds a detector fitted for another model; `adoptLabels` refits from the label file of an earlier fit of this name; a detector fitted with other preview settings needs the index cleared and rebuilt first and `acknowledgeRebuilt: true`. A restricted detector stays restricted",
            super::always,
            |s, p| s.detector_refit(p)
        ),
        cmd!(
            query "detector.apply",
            "Detector: Apply",
            [],
            None,
            "{name, ids? | album? | path?, recursive?: false, excludeRejected?: false, excludeTrained?: false, wait?: false} → {job}: scores the scope's indexed photos and holds the ranking in memory (best first, ties by photo id); writes nothing. `ids` with `album` or `path` is the intersection. Photos not indexed are counted `notIndexed`. Read the ranking with `detector.status {include: \"ranked\"}`, look at it with `detector.show`, keep it with `detector.commit`. Scores are not calibrated probabilities",
            super::always,
            |s, p| s.detector_apply(p)
        ),
        cmd!(
            query "detector.show",
            "Detector: Show Results",
            [],
            None,
            "{job?, minScore?: 0..1 exclusive, top?: 1..20000 (5000)} → {job, detector, matched, returned, truncated, dropped, visibleCount, otherFiltersActive, sourceRestricts, rankHonoured, scoresUncalibrated}: shows the held ranking in the grid, best first under any sort (a transient view: no collection, nothing written; Edit > Undo goes back, Clear Filter ends it). It is ANDed with the source and the other filters (`visibleCount` says how many ranked photos are visible)",
            super::always,
            |s, p| s.detector_show(p)
        ),
        cmd!(
            "detector.commit",
            "Detector: Save as Collection",
            [],
            None,
            "{job?, minScore?, top?: 1.., into?: {album?: name, uniqueName?: false}, keywords?: {root?: \"AI Keywords\", tiers: [{minScore, keyword}]}} → {job, detector, album: {id, name} | null, added, skipped, matched, returned, truncated, changedDuringCommit, keywordsWritten, keywordsExportByDefault, scoresUncalibrated, orderShownWhenSort}: saves the held ranking as a new collection in score order (shown in that order under Custom Order) and/or as tiered keywords `<root>|<detector>|<keyword>` on the photos (a photo gets the highest tier it reaches; keywords export and publish with the photo by default). At least one of `into` and `keywords`. One undo step. Refusals are command errors carrying the fault",
            super::always,
            |s, p| s.detector_commit(p)
        ),
        cmd!(
            query "detector.list",
            "Detector: List",
            [],
            None,
            "{} → {detectors: [{name, fitId, created, restricted, stale, staleReason?, tag, dim, classCounts, meanAp, labels}], skipped: [{file, fault, message}]}: the saved detectors in the models folder (`labels`: this library has the label file)",
            super::always,
            |s, p| s.detector_list(p)
        ),
        cmd!(
            query "detector.info",
            "Detector: Info",
            [],
            None,
            "{name} → {detector, restricted, report, labels}: the full cross-validation report of a detector and the state of this library's label file",
            super::always,
            |s, p| s.detector_info(p)
        ),
        cmd!(
            query "detector.remove",
            "Detector: Remove",
            [],
            None,
            "{name} → {removed: [{file, trashedTo}]}: moves the detector file, this library's label file and its backup to `trash/` folders beside them (nothing is deleted; restore by renaming a file back without its suffix, before any `detector.emptyTrash`)",
            super::always,
            |s, p| s.detector_remove(p)
        ),
        cmd!(
            query "detector.rename",
            "Detector: Rename",
            [],
            None,
            "{name, to} → {renamed: {from, to}}: renames a detector and this library's labels (the old files go to the trash); refuses a name another detector has. Tiered keywords already written keep the old name",
            super::always,
            |s, p| s.detector_rename(p)
        ),
        cmd!(
            query "detector.emptyTrash",
            "Detector: Empty Trash",
            [],
            None,
            "{confirm: true} → {deleted, failed: [{file, message}], kept, truncated, note}: permanently deletes the detector files and labels that `detector.remove` and `detector.rename` moved to `trash/`, in the models folder and in this library's `detector-labels/`. The models folder is shared by every library, so its trash can hold detectors removed from other libraries; other libraries' label trash is not touched. Only files named as trashed detector files are deleted (others are counted `kept`); no link is followed",
            super::always,
            |s, p| s.detector_empty_trash(p)
        ),
        cmd!(
            query "detector.status",
            "Detector: Status",
            [],
            None,
            "{job?: latest, include?: \"ranked\", offset?: 0, limit?: 1..1000 (1000)} → {job, taskId, kind, state: queued | running | done | failed | cancelled, progress: {checked, total}, counts, warnings?, error?: {fault, message, details?}, result?}: a job's state and result (a fit's report, or an apply's summary and, with `include`, a page of the ranking {id, score, logit, trained, nearTrained}). Read-only; stop a job with `activity.cancel {id: taskId}`",
            super::always,
            |s, p| s.detector_status(p)
        ),
        cmd!(
            query "detector.discard",
            "Detector: Discard",
            [],
            None,
            "{job?, kind?: apply | fit} → {discarded: [job]}: drops the held results from memory (neither given: both); the grid view of an earlier `show` stays; writes nothing",
            super::always,
            |s, p| s.detector_discard(p)
        ),
    ]
}
