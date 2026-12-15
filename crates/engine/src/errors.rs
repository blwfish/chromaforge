//! What kind of error a command returned, for code that decides on it (#1046).
//!
//! A frontend that reacts to an error (offers a model download, says "cancelled" in its own words
//! instead of showing a failure) matches [`EngineError::kind`], never the message: messages are
//! for people, get reworded, and will be translated.

use crate::EngineError;

/// A model a feature needs and the app downloads only when the person agrees.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AiModel {
    /// The open MediaPipe face model, which finds faces and their landmarks (`faces.detect`, the face scan,
    /// Retouch; `ai.models.download {"id": "face"}`).
    FaceDetector,
    /// The open MediaPipe people model, which finds face and body skin (Retouch;
    /// `ai.models.download {"id": "people"}`).
    People,
    /// SAM 3, behind Object and Describe masks (`segment.model.download`).
    Sam3,
    /// SAM 2.1, behind Object masks when the user chose it (`ai.models.download {"id": "sam2"}`).
    Sam2,
    /// The open models behind Describe masks without SAM 3: the OWLv2 object finder and SAM 2.1
    /// (`ai.models.download {"id": "describe"}`, then `"sam2"`).
    Describe,
    /// The EoMT scene model, behind Landscape masks beyond sky, water and vegetation (mountains, architecture, ground)
    /// (`ai.models.download {"id": "scene"}`, then `ai.models.setSceneModel {"model": "eomt"}`).
    Scene,
    /// Depth Anything V2 Small, behind Depth Range masks (`ai.models.download {"id": "depth"}`).
    Depth,
    /// The CLIP image-text embedding model (`ml.models.download`, used by semantic search and AI Auto Orient).
    Clip,
    /// The 4-way orientation classifier head fitted on top of CLIP (`ml.orientation.fit`, used by AI Auto Orient).
    OrientationClassifier,
    /// Florence-2, which writes AI captions (`ml.captions.download`, used by `photo.aiCaption`).
    Captioner,
}

/// What a user-trained detector command refused or failed with: the closed vocabulary the tests and the UI branch on
/// (never the text). Synchronous refusals of every command but `detector.commit` are results (`{refused: true, fault}`);
/// `commit`'s are command errors of [`ErrorKind::Detector`]; a job that fails reports its fault in `status`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DetectorFault {
    BadParams,
    NoSuchDetector,
    NoSuchJob,
    NameTaken,
    AlbumNameTaken,
    JobRunning,
    StaleDetector,
    ModelChanged,
    LibraryChanged,
    Lost,
    JobCrashed,
    NoWorker,
    OverlappingClasses,
    TooFewExamples,
    TooFewGroups,
    /// An internal-invariant fault: the fold assignment failed under the minimums.
    FoldsInfeasible,
    /// A scope, a fit or a keyword write over its cap.
    ScopeTooLarge,
    NoLabelFile,
    StaleLabelFile,
    /// A hostile, truncated, oversized or wrong-version detector or label file.
    BadFile,
    WriteFailed,
    ModelsFolderUnset,
    NothingToCommit,
    NothingToShow,
    NoResult,
    CommitFailed,
    /// The shared embedding index cannot be used for a fit or an apply: no store is loaded, or a stored vector has
    /// the wrong size or is not a finite number (clear the index and index again).
    BadIndex,
}

impl DetectorFault {
    /// The name clients see (`fault` in a refused result, `error.fault` in a job's status).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::BadParams => "BadParams",
            Self::NoSuchDetector => "NoSuchDetector",
            Self::NoSuchJob => "NoSuchJob",
            Self::NameTaken => "NameTaken",
            Self::AlbumNameTaken => "AlbumNameTaken",
            Self::JobRunning => "JobRunning",
            Self::StaleDetector => "StaleDetector",
            Self::ModelChanged => "ModelChanged",
            Self::LibraryChanged => "LibraryChanged",
            Self::Lost => "Lost",
            Self::JobCrashed => "JobCrashed",
            Self::NoWorker => "NoWorker",
            Self::OverlappingClasses => "OverlappingClasses",
            Self::TooFewExamples => "TooFewExamples",
            Self::TooFewGroups => "TooFewGroups",
            Self::FoldsInfeasible => "FoldsInfeasible",
            Self::ScopeTooLarge => "ScopeTooLarge",
            Self::NoLabelFile => "NoLabelFile",
            Self::StaleLabelFile => "StaleLabelFile",
            Self::BadFile => "BadFile",
            Self::WriteFailed => "WriteFailed",
            Self::ModelsFolderUnset => "ModelsFolderUnset",
            Self::NothingToCommit => "NothingToCommit",
            Self::NothingToShow => "NothingToShow",
            Self::NoResult => "NoResult",
            Self::CommitFailed => "CommitFailed",
            Self::BadIndex => "BadIndex",
        }
    }
}

/// A non-fatal thing a finished detector job says: the closed vocabulary of `warnings` in its status.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DetectorWarning {
    /// The library was switched while a fit ran: its label file is in the library the job started in.
    LibraryChangedDuringJob,
    /// Another CLIP model was selected while a fit ran: the detector is stale at once.
    ModelChangedDuringJob,
    /// One burst holds over half of an inner training side's positives: the `lambda` choice rests on it.
    LambdaDominated,
    /// The positives sit on at most two shoot days: the folds are bursts, so the figures can read near 1.
    FewShootDays,
}

impl DetectorWarning {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::LibraryChangedDuringJob => "LibraryChangedDuringJob",
            Self::ModelChangedDuringJob => "ModelChangedDuringJob",
            Self::LambdaDominated => "LambdaDominated",
            Self::FewShootDays => "FewShootDays",
        }
    }
}

/// The kind of an [`EngineError`] (or of an error a frontend raised itself: [`ErrorKind::Other`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ErrorKind {
    UnknownCommand,
    Disabled,
    BadParams,
    Catalog,
    NotSaved,
    LibraryInUse,
    LightroomCatalog,
    /// The work was cancelled: not a failure.
    Cancelled,
    /// The feature needs this model, which is not installed (or still downloading).
    ModelMissing(AiModel),
    /// A detector command (`detector.commit`) refused or failed with this fault.
    Detector(DetectorFault),
    Other,
}

impl EngineError {
    /// What kind of error this is: decide on this, not on the message.
    pub fn kind(&self) -> ErrorKind {
        match self {
            Self::UnknownCommand(_) => ErrorKind::UnknownCommand,
            Self::Disabled(..) => ErrorKind::Disabled,
            Self::BadParams { .. } => ErrorKind::BadParams,
            Self::Catalog(_) => ErrorKind::Catalog,
            Self::NotSaved(_) => ErrorKind::NotSaved,
            Self::LibraryInUse(_) => ErrorKind::LibraryInUse,
            Self::LightroomCatalog { .. } => ErrorKind::LightroomCatalog,
            Self::Cancelled(_) => ErrorKind::Cancelled,
            Self::ModelMissing { model, .. } => ErrorKind::ModelMissing(*model),
            Self::Detector { fault, .. } => ErrorKind::Detector(*fault),
            Self::Other(_) => ErrorKind::Other,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_kind_does_not_depend_on_the_message() {
        let cancelled = EngineError::Cancelled("Lightroom-Import abgebrochen".into());
        assert_eq!(cancelled.kind(), ErrorKind::Cancelled);
        assert_eq!(cancelled.to_string(), "Lightroom-Import abgebrochen", "the message is shown as is");
        let missing = EngineError::ModelMissing { model: AiModel::Sam3, msg: "any wording".into() };
        assert_eq!(missing.kind(), ErrorKind::ModelMissing(AiModel::Sam3));
        assert_eq!(missing.to_string(), "any wording");
        // an `Other` whose text reads like a cancellation or a missing model is still `Other`
        assert_eq!(EngineError::Other("The SAM 3 model is not installed; cancelled".into()).kind(), ErrorKind::Other);
    }
}
