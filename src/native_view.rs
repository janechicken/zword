use std::fs::{File, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::image::input::{PagedSnapshot, pages_per_worker};
use crate::{
    dyld_sparse::{SourceRole, SparseSource},
    dyld_view, fileset_view,
    image::Image,
    macho_slice_view, store,
};

/// A verified input held whole in memory is at most this large.
const MAX_BUFFERED_SWEEP_BYTES: u64 = 8 * 1024 * 1024;

/// A verified input paged from its file is at most this large. The capture
/// keeps 64 bytes for every 4 KiB page (its digest and its slot), 1.6% of
/// the file, whatever the page budget: 64 MiB at this bound. Larger images
/// and descriptor-backed sources use their normal file readers.
const MAX_PAGED_SWEEP_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// The verified input of one sweep run. The snapshot is hashed once and then
/// paged from its file: a bounded number of its pages stay in memory, each
/// checked against the digest the verification recorded for it (see
/// [`PagedSnapshot`]).
pub(crate) struct SweepImageInput {
    captured: Mutex<Option<(PathBuf, Arc<PagedSnapshot>)>>,
    workers: usize,
}

impl Default for SweepImageInput {
    fn default() -> Self {
        Self::for_workers(1)
    }
}

impl SweepImageInput {
    /// The input of a run with `workers` analysis threads. The resident part
    /// of the snapshot is bounded per worker (see [`pages_per_worker`]), and
    /// is never more than the file.
    pub(crate) fn for_workers(workers: usize) -> Self {
        Self {
            captured: Mutex::new(None),
            workers: workers.max(1),
        }
    }

    /// The capture the run's handles read, once one was opened.
    #[cfg(test)]
    pub(crate) fn capture(&self) -> Option<Arc<PagedSnapshot>> {
        let captured = self.captured.lock().ok()?;
        captured.as_ref().map(|(_, pages)| Arc::clone(pages))
    }

    /// A prepared sweep opens its native metadata and code on the same
    /// checked capture. Only successful captures are shared across workers.
    pub(crate) fn open(
        &self,
        root: &Path,
        binary_id: &str,
        verified_path: impl FnOnce() -> Result<PathBuf>,
    ) -> Result<Image> {
        self.open_with(binary_id, verified_path, |snapshot| {
            ImageSource::resolve_in_store(root, snapshot)
        })
    }

    /// As [`SweepImageInput::open`], for a caller that resolves the image
    /// source of the snapshot itself.
    pub(crate) fn open_with(
        &self,
        binary_id: &str,
        verified_path: impl FnOnce() -> Result<PathBuf>,
        resolve: impl FnOnce(&Path) -> Result<ImageSource>,
    ) -> Result<Image> {
        let mut captured = self
            .captured
            .lock()
            .map_err(|_| anyhow::anyhow!("sweep input lock poisoned"))?;
        if let Some((path, pages)) = captured.clone() {
            drop(captured);
            return Image::open_paged_snapshot(&path, pages)
                .map(|image| with_provenance(image, &path));
        }
        let snapshot = verified_path()?;
        let source = resolve(&snapshot)?;
        // A relocatable object can resolve to a different, synthetic file.
        if let ImageSource::Native(path) = &source
            && *path == snapshot
            && let Some(pages) = capture_paged_sweep_input(path, binary_id, self.workers)?
        {
            *captured = Some((snapshot, Arc::clone(&pages)));
            drop(captured);
            return Image::open_paged_snapshot(path, pages)
                .map(|image| with_provenance(image, path));
        }
        drop(captured);
        source.open()
    }
}

pub enum ImageSource {
    Native(PathBuf),
    /// V1 fileset view. The member subtype alone selects the decoder.
    Fileset {
        parent: PathBuf,
        ordinal: usize,
    },
    /// V2 fileset view. The arm64e member must belong to an x1 fileset.
    FilesetX1 {
        parent: PathBuf,
        ordinal: usize,
    },
    MachoSlice {
        parent: PathBuf,
        index: usize,
    },
    Dyld {
        parent: PathBuf,
        image_index: u64,
        companions: Vec<PathBuf>,
        /// Cache-aware analysis and the `.symbols` file (v2 descriptors).
        options: dyld_view::DyldOpenOptions,
    },
    /// A V3 view whose original source coordinates are served only by
    /// verified range packs. `descriptor` is a logical identity, not input.
    DyldSparse {
        descriptor: PathBuf,
        image_index: u64,
        sources: Vec<Arc<SparseSource>>,
    },
    /// A raw firmware image (iBoot, SEP child, ...) mapped from its parent.
    RawFirmware {
        parent: PathBuf,
        view: crate::raw_firmware::RawFirmwareView,
    },
}

#[derive(Serialize)]
pub struct MappedBytePage<'a> {
    pub binary_id: &'a str,
    pub address: String,
    pub source_index: u32,
    pub file_offset: u64,
    pub data_base64: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct SourceIdentity {
    pub source_index: u32,
    pub sha256: String,
    pub size: u64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ViewSelection {
    MachoFileset { ordinal: usize },
    MachoSlice { index: usize },
    DyldImage { image_index: u64 },
    RawFirmware,
}

impl ImageSource {
    pub fn resolve_in_store(root: &Path, path: &Path) -> Result<Self> {
        // A dyld view pins multi-gigabyte cache files; verifying them is a
        // full hash. One process verifies a view's files once and reuses
        // the result while the descriptor is unchanged (see dyld_view).
        if let Some(source) = dyld_view::resolved(root, path) {
            return Ok(source);
        }
        let source = Self::resolve_with_limits(
            path,
            |id, limit| store::open_snapshot_with_max_bytes(root, id, limit),
            true,
        )?;
        dyld_view::remember_resolved(root, path, &source);
        Ok(source)
    }

    /// Resolve all dependencies from the verified store used by the descriptor.
    /// A stored relocatable object resolves to its laid-out image.
    pub fn resolve(path: &Path, mut resolve: impl FnMut(&str) -> Result<PathBuf>) -> Result<Self> {
        Self::resolve_with_limits(path, |id, _| resolve(id), true)
    }

    /// As [`Self::resolve`], but a relocatable object stays the object as it
    /// is stored: readers of observed tables (symbol and string listings)
    /// report its section offsets, not the synthetic layout.
    pub fn resolve_observed(
        path: &Path,
        mut resolve: impl FnMut(&str) -> Result<PathBuf>,
    ) -> Result<Self> {
        Self::resolve_with_limits(path, |id, _| resolve(id), false)
    }

    /// Resolve the dependencies of the parsed descriptor. The resolver must
    /// apply the given per-object limit before hashing any snapshot candidate.
    /// Set `layout` for analysis, or clear it for [`Self::resolve_observed`].
    pub fn resolve_with_limits(
        path: &Path,
        mut resolve_dependency: impl FnMut(&str, Option<u64>) -> Result<PathBuf>,
        layout: bool,
    ) -> Result<Self> {
        let mut resolve = |id: &str| resolve_dependency(id, None);
        let mut file = File::open(path)?;
        if let Some(prefix) = read_prefix(&mut file)? {
            if fileset_view::has_magic(&prefix) {
                let view = fileset_view::read_body(&mut file)?;
                let parent = resolve(&view.parent_binary_id)?;
                let ordinal = view.ordinal;
                return Ok(if fileset_view::is_x1_view(&prefix) {
                    Self::FilesetX1 { parent, ordinal }
                } else {
                    Self::Fileset { parent, ordinal }
                });
            }
            if macho_slice_view::has_magic(&prefix) {
                let view = macho_slice_view::read_body(&mut file)?;
                let parent = resolve(&view.parent_binary_id)?;
                if layout {
                    let mut source = File::open(&parent)?;
                    let slice = crate::artifact::read_macho_slice(&mut source, view.index)?;
                    unsupported_macho_object(&mut source, slice.offset)?;
                }
                return Ok(Self::MachoSlice {
                    parent,
                    index: view.index,
                });
            }
            if crate::raw_firmware::has_view_magic(&prefix) {
                let view = crate::raw_firmware::read_view_body(&mut file)?;
                return Ok(Self::RawFirmware {
                    parent: resolve(&view.parent_binary_id)?,
                    view,
                });
            }
            if dyld_view::has_magic(&prefix) {
                let view = dyld_view::read_body(&mut file)?;
                if !view.sparse_sources.is_empty() {
                    let sources = dyld_view::resolve_sparse_sources(&view, |id| {
                        resolve_dependency(id, Some(crate::dyld_sparse::MAX_PACK_BYTES))
                    })?;
                    return Ok(Self::DyldSparse {
                        descriptor: path.to_owned(),
                        image_index: view.image_index,
                        sources,
                    });
                }
                // A member the store does not hold may be an original cache
                // file an in-place selection pinned; it is verified again.
                let mut resolve = |id: &str| match resolve(id) {
                    Ok(found) => Ok(found),
                    Err(error) => crate::dyld_inplace::resolve_member(path, id)?.ok_or(error),
                };
                let parent = resolve(&view.parent_binary_id)?;
                let companions = view
                    .subcache_ids
                    .iter()
                    .map(|id| resolve(id))
                    .collect::<Result<_>>()?;
                // Resolved after the companions so their input order holds.
                let symbols = view.symbols_id.as_deref().map(&mut resolve).transpose()?;
                return Ok(Self::Dyld {
                    parent,
                    image_index: view.image_index,
                    companions,
                    options: dyld_view::DyldOpenOptions {
                        cache_aware: view.cache_aware,
                        symbols,
                    },
                });
            }
            // A Wii U RPX/RPL is analyzed through its laid-out ELF32 image
            // for both analyses and observed listings: the raw compressed
            // sections cannot be scanned for strings, symbols, or code.
            if (prefix.starts_with(b"\x7fELF") || prefix.starts_with(b"\x7eELF"))
                && let Some(layout) = crate::image::rpx_layout_snapshot(path, &mut resolve)?
            {
                return Ok(Self::Native(layout));
            }
            // A stored relocatable object is analyzed through its laid-out
            // image (elf_rel, coff_obj), made on first use.
            if layout
                && (prefix.starts_with(b"\x7fELF")
                    || prefix[..2] == [0x64, 0x86]
                    || prefix[..2] == [0x64, 0xaa]
                    || prefix[..4] == [0, 0, 0xff, 0xff])
                && let Some(layout) = crate::image::object_layout_snapshot(path, &mut resolve)?
            {
                return Ok(Self::Native(layout));
            }
            if layout {
                unsupported_macho_object(&mut file, 0)?;
            }
        }
        Ok(Self::Native(path.to_owned()))
    }

    pub fn open(&self) -> Result<Image> {
        match self {
            Self::Native(path) => Image::open(path).map(|image| with_provenance(image, path)),
            Self::Fileset { parent, ordinal } => Image::open_fileset_image(parent, *ordinal),
            Self::FilesetX1 { parent, ordinal } => {
                let image = Image::open_fileset(parent, *ordinal, true)?;
                ensure!(
                    image.is_fileset_x1_view(),
                    "expected an arm64e member of an arm64e.x1 fileset"
                );
                Ok(image)
            }
            Self::MachoSlice { parent, index } => Ok(Image::open_macho_slice(parent, *index)?.0),
            Self::Dyld {
                parent,
                image_index,
                companions,
                options,
            } => {
                Ok(
                    Image::open_dyld_image_with_options(parent, *image_index, companions, options)?
                        .0,
                )
            }
            Self::DyldSparse {
                descriptor,
                image_index,
                sources,
            } => {
                let primary = sources
                    .iter()
                    .find(|source| source.manifest().source_role == SourceRole::Main)
                    .context("sparse dyld view has no main source")?
                    .clone();
                let companions = sources
                    .iter()
                    .filter(|source| source.manifest().source_role == SourceRole::Subcache)
                    .cloned()
                    .collect();
                let mut image = Image::open_dyld_image_with_sparse_sources(
                    descriptor,
                    *image_index,
                    primary,
                    companions,
                )?
                .0;
                let cache = crate::dyld_analysis::CacheAware::open_sparse(
                    descriptor,
                    *image_index,
                    sources.clone(),
                )?;
                image.attach_dyld_cache_view(cache)?;
                Ok(image)
            }
            Self::RawFirmware { parent, view } => {
                Image::open_raw_firmware(parent, view).map(|image| with_provenance(image, parent))
            }
        }
    }

    /// Open an already verified snapshot with content identities for its backing files.
    /// The resolver must return verified snapshots for the descriptor's dependencies.
    pub fn open_verified(
        path: &Path,
        artifact_sha256: &str,
        mut resolve: impl FnMut(&str) -> Result<PathBuf>,
    ) -> Result<(Image, Vec<SourceIdentity>, Option<ViewSelection>)> {
        Self::open_verified_with_limits(path, artifact_sha256, |id, _| resolve(id))
    }

    pub(crate) fn open_verified_with_limits(
        path: &Path,
        artifact_sha256: &str,
        mut resolve: impl FnMut(&str, Option<u64>) -> Result<PathBuf>,
    ) -> Result<(Image, Vec<SourceIdentity>, Option<ViewSelection>)> {
        let mut resolved_ids = Vec::new();
        let source = Self::resolve_with_limits(
            path,
            |id, limit| {
                // Sparse sources carry their own identities. Only stored packs
                // and manifests are admissible, never an in-place cache file.
                if limit.is_some() {
                    return resolve(id, limit);
                }
                let found = match resolve(id, None) {
                    Ok(found) => found,
                    Err(error) => crate::dyld_inplace::resolve_member(path, id)?.ok_or(error)?,
                };
                resolved_ids.push(id.to_owned());
                Ok(found)
            },
            true,
        )?;
        if let Self::DyldSparse {
            image_index,
            sources,
            ..
        } = &source
        {
            let image = source.open()?;
            let identities = sources
                .iter()
                .filter(|source| source.manifest().source_role != SourceRole::Symbols)
                .map(|source| SourceIdentity {
                    source_index: source.manifest().source_index,
                    sha256: source.manifest().source_sha256.clone(),
                    size: source.manifest().source_size,
                })
                .collect();
            return Ok((
                image,
                identities,
                Some(ViewSelection::DyldImage {
                    image_index: *image_index,
                }),
            ));
        }
        // Each descriptor resolves its parent first, followed by any companions.
        let mut resolved_ids = resolved_ids.into_iter();
        let primary_id = resolved_ids
            .next()
            .unwrap_or_else(|| artifact_sha256.to_ascii_lowercase());
        let (image, selection, companions) = match &source {
            Self::Dyld {
                parent,
                image_index,
                companions,
                options,
            } => {
                let (image, sources) =
                    Image::open_dyld_image_with_options(parent, *image_index, companions, options)?;
                (
                    image,
                    Some(ViewSelection::DyldImage {
                        image_index: *image_index,
                    }),
                    sources,
                )
            }
            Self::Fileset { ordinal, .. } | Self::FilesetX1 { ordinal, .. } => (
                source.open()?,
                Some(ViewSelection::MachoFileset { ordinal: *ordinal }),
                Vec::new(),
            ),
            Self::MachoSlice { index, .. } => (
                source.open()?,
                Some(ViewSelection::MachoSlice { index: *index }),
                Vec::new(),
            ),
            Self::RawFirmware { .. } => {
                (source.open()?, Some(ViewSelection::RawFirmware), Vec::new())
            }
            Self::DyldSparse { .. } => unreachable!("sparse view handled above"),
            Self::Native(_) => (source.open()?, None, Vec::new()),
        };
        let mut sources = Vec::with_capacity(1 + companions.len());
        sources.push(SourceIdentity {
            source_index: 0,
            sha256: primary_id,
            size: image.source_size(0)?,
        });
        let companion_ids: Vec<_> = resolved_ids.collect();
        for companion in companions {
            let sha256 = companion_ids
                .get(companion.input_index)
                .context("dyld companion snapshot identity is unavailable")?;
            sources.push(SourceIdentity {
                source_index: companion.source_index,
                sha256: sha256.clone(),
                size: companion.file_size,
            });
        }
        Ok((image, sources, selection))
    }

    pub fn mapped_bytes<'a>(
        &self,
        binary_id: &'a str,
        address: u64,
        length: usize,
        allow_short: bool,
    ) -> Result<MappedBytePage<'a>> {
        let image = self.open()?;
        let bytes = if allow_short {
            image.read_mapped_prefix(address, length)?
        } else {
            image.read_mapped_bytes(address, length)?
        };
        Ok(MappedBytePage {
            binary_id,
            address: format!("0x{:x}", bytes.address),
            source_index: bytes.source_index,
            file_offset: bytes.file_offset,
            data_base64: STANDARD.encode(bytes.bytes),
        })
    }
}

/// Verify the bounded snapshot at `path` against `binary_id` and keep it for
/// the paged reads of `workers` sweep workers. `None` for a snapshot beyond
/// the bound, which is read as a plain file.
fn capture_paged_sweep_input(
    path: &Path,
    binary_id: &str,
    workers: usize,
) -> Result<Option<Arc<PagedSnapshot>>> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let metadata = file.metadata()?;
    ensure!(metadata.is_file(), "sweep input is not a regular file");
    let length = metadata.len();
    if length > MAX_PAGED_SWEEP_BYTES {
        return Ok(None);
    }
    let page_budget = workers.saturating_mul(pages_per_worker(length));
    match PagedSnapshot::capture(file, length, binary_id, page_budget) {
        Ok(pages) => Ok(Some(pages)),
        Err(error) if error.kind() == ErrorKind::InvalidData => {
            anyhow::bail!("sweep input snapshot failed SHA-256 verification for {binary_id}")
        }
        Err(error) => Err(error.into()),
    }
}

pub(crate) fn capture_sweep_input(path: &Path, binary_id: &str) -> Result<Option<Arc<[u8]>>> {
    let mut file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let metadata = file.metadata()?;
    ensure!(metadata.is_file(), "sweep input is not a regular file");
    let length = metadata.len();
    if length > MAX_BUFFERED_SWEEP_BYTES {
        return Ok(None);
    }
    let mut bytes = vec![0; length as usize];
    file.read_exact(&mut bytes)?;
    // Detect changes in size without reading or allocating unbounded input.
    let at_end = match file.read_exact(&mut [0]) {
        Ok(()) => false,
        Err(error) if error.kind() == ErrorKind::UnexpectedEof => true,
        Err(error) => return Err(error.into()),
    };
    ensure!(
        at_end && format!("{:x}", Sha256::digest(&bytes)) == binary_id,
        "sweep input snapshot failed SHA-256 verification for {binary_id}"
    );
    Ok(Some(bytes.into()))
}

/// A Mach-O relocatable object is not analyzed as code: an explicit
/// unsupported error ([`crate::image::UnsupportedObject`]) for analysis, while
/// observed listings (`resolve_observed`) still read it.
fn unsupported_macho_object(file: &mut File, offset: u64) -> Result<()> {
    match crate::image::macho_object_reason(file, offset)? {
        Some(reason) => Err(crate::image::UnsupportedObject(reason).into()),
        None => Ok(()),
    }
}

pub(crate) fn read_prefix(file: &mut File) -> Result<Option<[u8; 8]>> {
    let mut prefix = [0; 8];
    match file.read_exact(&mut prefix) {
        Ok(()) => Ok(Some(prefix)),
        Err(error) if error.kind() == ErrorKind::UnexpectedEof => Ok(None),
        Err(error) => Err(error.into()),
    }
}

/// How a published payload was derived from its container: decrypted,
/// expanded or both. It is never observed input, and it is recorded next to
/// the snapshot so every later reader (in any session) sees the label, not
/// only the reply that made it. The key itself is never part of it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DerivedProvenance {
    pub version: u32,
    /// Always `derived`: these bytes are a transform, not observed bytes.
    pub observation: String,
    /// The snapshot the payload was derived from, when it is in the store.
    pub parent_binary_id: Option<String>,
    /// Container kind of the source (`im4p`, `img4`, ...).
    pub container: String,
    /// `decrypted`, `decompressed` or `decrypted_decompressed`.
    pub transform: String,
    /// Where a key came from (`user_supplied_iv_key`, or `none`), never the key.
    pub key_source: String,
    /// Cipher and codec applied, such as `aes-256-cbc+lzfse`.
    pub algorithm: String,
    /// Whether the derived bytes were checked by a following structure or
    /// integrity check. False marks them unverified.
    pub validated: bool,
    /// What the check was, or why there was none.
    pub validation: String,
    pub warnings: Vec<String>,
}

impl DerivedProvenance {
    /// The open warning a reader of these bytes gets.
    fn warning(&self) -> String {
        format!(
            "derived payload: {} from {} {} ({}; key source {}); {}: {}",
            self.transform,
            self.container,
            self.parent_binary_id.as_deref().unwrap_or("input"),
            self.algorithm,
            self.key_source,
            if self.validated {
                "validated"
            } else {
                "UNVERIFIED"
            },
            self.validation
        )
    }
}

const DERIVED_PREFIX: &str = "derived-";
const MAX_DERIVED_RECORDS: usize = 8;
const MAX_DERIVED_RECORD_BYTES: u64 = 16 * 1024;

/// Publish derived bytes and record their provenance beside the snapshot.
pub(crate) fn publish_derived(
    root: &Path,
    bytes: &[u8],
    provenance: &DerivedProvenance,
) -> Result<store::Snapshot> {
    ensure!(
        provenance.observation == "derived",
        "a derived payload must be labelled derived"
    );
    let snapshot = publish(root, bytes)?;
    let body = serde_json::to_vec(provenance)?;
    ensure!(
        body.len() as u64 <= MAX_DERIVED_RECORD_BYTES,
        "derived provenance record is too large"
    );
    let directory = snapshot
        .path
        .parent()
        .context("published snapshot has no object directory")?;
    let digest = format!("{:x}", Sha256::digest(&body));
    let target = directory.join(format!("{DERIVED_PREFIX}{}.json", &digest[..16]));
    if !target.is_file() {
        // Content-addressed and complete before it becomes visible.
        let staged = directory.join(format!(
            ".{DERIVED_PREFIX}{}.{}.tmp",
            &digest[..16],
            std::process::id()
        ));
        let mut file = File::create(&staged)?;
        file.write_all(&body)?;
        file.sync_all()?;
        drop(file);
        if let Err(error) = std::fs::rename(&staged, &target) {
            let _ = std::fs::remove_file(&staged);
            if !target.is_file() {
                return Err(error).context("recording derived payload provenance");
            }
        }
    }
    Ok(snapshot)
}

/// Provenance records of the store snapshot at `path` (its `input*.bin`
/// file). Empty for observed inputs and for paths outside a store object.
pub fn derived_records(path: &Path) -> Vec<DerivedProvenance> {
    let is_snapshot_file = path
        .file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| {
            name == "input.bin" || (name.starts_with("input-") && name.ends_with(".bin"))
        });
    let Some(directory) = path.parent().filter(|_| is_snapshot_file) else {
        return Vec::new();
    };
    let is_object = directory
        .file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.len() == 64 && name.bytes().all(|b| b.is_ascii_hexdigit()));
    if !is_object {
        return Vec::new();
    }
    let Ok(entries) = std::fs::read_dir(directory) else {
        return Vec::new();
    };
    let mut records = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        if !(name.starts_with(DERIVED_PREFIX) && name.ends_with(".json")) {
            continue;
        }
        let Ok(file) = File::open(entry.path()) else {
            continue;
        };
        let mut body = Vec::new();
        if file
            .take(MAX_DERIVED_RECORD_BYTES + 1)
            .read_to_end(&mut body)
            .is_err()
            || body.len() as u64 > MAX_DERIVED_RECORD_BYTES
        {
            continue;
        }
        match serde_json::from_slice::<DerivedProvenance>(&body) {
            Ok(record) => records.push(record),
            // A damaged record still marks the bytes as not observed.
            Err(_) => records.push(DerivedProvenance {
                version: 1,
                observation: "derived".to_owned(),
                parent_binary_id: None,
                container: "unknown".to_owned(),
                transform: "unknown".to_owned(),
                key_source: "unknown".to_owned(),
                algorithm: "unknown".to_owned(),
                validated: false,
                validation: "provenance record unreadable".to_owned(),
                warnings: Vec::new(),
            }),
        }
        if records.len() == MAX_DERIVED_RECORDS {
            break;
        }
    }
    records.sort_by(|left, right| {
        (left.validated, &left.transform).cmp(&(right.validated, &right.transform))
    });
    records
}

/// Label an image opened from `path` with the provenance of its bytes.
fn with_provenance(mut image: Image, path: &Path) -> Image {
    for record in derived_records(path) {
        image.add_provenance_warning(record.warning());
    }
    image
}

pub(crate) fn publish(root: &Path, bytes: &[u8]) -> Result<store::Snapshot> {
    let binary_id = format!("{:x}", Sha256::digest(bytes));
    let size = u64::try_from(bytes.len()).context("invalid view descriptor size")?;
    store::trust::prepare_store_root(root)?;
    let root = root.canonicalize()?;
    crate::capsule::ensure_native_write_root(&root)?;
    // A view ID already identifies its encoded bytes. Reuse a verified
    // snapshot before creating a staging directory and syncing a new file.
    if let Ok(path) = store::open_snapshot_with_max_bytes(&root, &binary_id, Some(size)) {
        return Ok(store::Snapshot {
            source: format!("materialized:{binary_id}"),
            path,
            binary_id,
            size,
        });
    }
    let staged = store::Materialization::new(&root)?;
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(staged.directory().join(&binary_id))?;
    #[cfg(target_os = "macos")]
    {
        use std::os::fd::AsRawFd;
        crate::macos_path_trust::admit_fd(
            file.as_raw_fd(),
            crate::macos_path_trust::ObjectKind::ConfidentialFile,
        )
        .context("native view staging file failed the macOS path trust check")?;
    }
    file.write_all(bytes)?;
    file.sync_all()?;
    drop(file);
    store::adopt_materialized(staged, &binary_id, size)
}

#[cfg(all(test, unix))]
mod tests {
    use super::publish;
    use crate::strings::fixtures::Scratch;
    use std::fs;
    use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn published_view_is_private_and_matches_its_bytes() -> anyhow::Result<()> {
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let root = std::env::temp_dir()
            .canonicalize()?
            .join(format!("zword-native-view-{}-{nonce}", std::process::id()));
        let mut builder = fs::DirBuilder::new();
        builder.mode(0o700).create(&root)?;
        let bytes = b"derived native view bytes";
        let snapshot = publish(&root, bytes)?;
        assert_eq!(fs::read(&snapshot.path)?, bytes);
        let mode = fs::metadata(&snapshot.path)?.permissions().mode() & 0o777;
        assert_eq!(mode & 0o077, 0);
        assert_ne!(mode & 0o400, 0);
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn published_view_is_reused_without_staging_and_repaired_if_damaged() -> anyhow::Result<()> {
        let scratch = Scratch::new("native-view-reuse");
        let root = scratch.0.join("store");
        let bytes = b"derived native view bytes";
        let snapshot = publish(&root, bytes)?;

        let staging = root.join("staging");
        fs::remove_dir(&staging)?;
        fs::write(&staging, b"staging unavailable")?;
        let reused = publish(&root, bytes)?;
        assert_eq!(reused.path, snapshot.path);
        assert_eq!(reused.binary_id, snapshot.binary_id);
        fs::remove_file(staging)?;

        fs::set_permissions(&snapshot.path, fs::Permissions::from_mode(0o600))?;
        fs::write(&snapshot.path, vec![0; bytes.len()])?;
        let repaired = publish(&root, bytes)?;
        assert_eq!(repaired.binary_id, snapshot.binary_id);
        assert_ne!(repaired.path, snapshot.path);
        assert_eq!(fs::read(repaired.path)?, bytes);
        Ok(())
    }
}
