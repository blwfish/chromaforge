//! User-trained detectors in the session (spec: `detectors-spec.md`): `detector.*` commands over named linear heads on
//! the shared CLIP index. This step carries the files only (`files`: names, formats, the write protocol, the trash);
//! the jobs and the commands follow.

#[path = "ml_detect_files.rs"]
pub(crate) mod files;

pub(crate) use files::LABELS_DIR;

/// The detectors' per-session state.
#[derive(Default)]
pub(crate) struct State {}
