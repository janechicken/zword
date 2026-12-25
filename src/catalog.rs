//! Read-only listing of what a store already holds, so a new session can
//! rediscover binaries, views, sweeps, and indexes without prior IDs.
//!
//! The catalog reports what is present on disk. It does not hash inputs.
//! Every tool that opens a binary verifies its content digest at that point.

use std::{
    fs::{self, File},
    io::ErrorKind,
    path::Path,
};

use anyhow::{Result, ensure};
use serde::Serialize;
use serde_json::Value;

use crate::{
    artifact::{self, ArtifactKind},
    cil_sweep, dex_sweep, dyld_view, fileset_view, jvm_sweep, macho_slice_view, native_view,
    references,
    store::{object_directory, validate_binary_id},
    strings, sweep, wasm_sweep,
};

pub const MAX_CATALOG_PAGE: usize = 64;
/// Sweeps and indexes listed per binary in a multi-binary page.
pub const LISTED_PER_BINARY: usize = 8;
/// Sweeps and indexes listed when one binary is requested by ID.
pub const LISTED_FOR_ONE_BINARY: usize = 64;
const MAX_BINARIES: usize = 100_000;
const MAX_COUNTED_FUNCTIONS: usize = 100_000;
const MAX_SOURCE_SNAPSHOTS: usize = 32;

#[derive(Debug, Serialize)]
pub struct InputState {
    /// False when the object directory has no input snapshot file.
    pub present: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kind: Option<ArtifactKind>,
}

/// The parent of a view descriptor. Analysis of a view needs its parent.
#[derive(Debug, Serialize)]
pub struct ViewParent {
    pub parent_binary_id: String,
    pub selection: native_view::ViewSelection,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub companion_binary_ids: Vec<String>,
}

#[derive(Debug, Serialize)]
pub struct Counted {
    pub count: usize,
    /// True when counting stopped at its bound.
    pub truncated: bool,
}

#[derive(Debug, Serialize)]
pub struct SweepListing {
    /// `native`, `cil`, `dex`, `jvm`, or `wasm`.
    pub kind: &'static str,
    pub sweep_id: String,
    /// Durable progress counts, or absent when the plan is unreadable.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub progress: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct IndexListing {
    /// `references`, `strings`, `functions`, or `quick_references`. The last
    /// two are the indexes the one-call tools build.
    pub kind: &'static str,
    pub index_id: String,
    pub summary: Value,
}

#[derive(Debug, Serialize)]
pub struct BinaryEntry {
    pub binary_id: String,
    pub input: InputState,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub view: Option<ViewParent>,
    /// Addresses with at least one saved function graph directory.
    pub saved_functions: Counted,
    pub sweeps_total: usize,
    pub sweeps: Vec<SweepListing>,
    pub indexes_total: usize,
    pub indexes: Vec<IndexListing>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

#[derive(Debug, Serialize)]
pub struct Catalog {
    /// `complete`, or `partial` when a listing bound was reached.
    pub status: &'static str,
    pub offset: usize,
    pub total: usize,
    pub next_offset: Option<usize>,
    pub binaries: Vec<BinaryEntry>,
    /// Source snapshot IDs for the source tools, at most 32.
    pub source_snapshots: Vec<String>,
    pub source_snapshots_total: usize,
    pub note: &'static str,
}

fn is_id(name: &str) -> bool {
    name.len() == 64
        && name
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

/// Sorted names of the plain subdirectories of `path`. A missing directory
/// is empty. Links and junctions are skipped.
fn directories(path: &Path, max: usize) -> Result<(Vec<String>, bool)> {
    let entries = match fs::read_dir(path) {
        Ok(entries) => entries,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok((Vec::new(), false)),
        Err(error) => return Err(error.into()),
    };
    let mut names = Vec::new();
    let mut truncated = false;
    for entry in entries {
        let entry = entry?;
        if !entry.file_type()?.is_dir() {
            continue;
        }
        if names.len() == max {
            truncated = true;
            break;
        }
        if let Some(name) = entry.file_name().to_str() {
            names.push(name.to_owned());
        }
    }
    names.sort_unstable();
    Ok((names, truncated))
}

fn binary_ids(root: &Path) -> Result<(Vec<String>, bool)> {
    let objects = root.join("objects");
    let (shards, _) = directories(&objects, 256 + 16)?;
    let mut ids = Vec::new();
    let mut truncated = false;
    for shard in shards {
        if shard.len() != 2 {
            continue;
        }
        let (names, more) = directories(&objects.join(&shard), MAX_BINARIES - ids.len())?;
        truncated |= more;
        ids.extend(
            names
                .into_iter()
                .filter(|name| is_id(name) && name.starts_with(&shard)),
        );
        if ids.len() >= MAX_BINARIES {
            truncated = true;
            break;
        }
    }
    ids.sort_unstable();
    Ok((ids, truncated))
}

fn view_parent(path: &Path, kind: ArtifactKind) -> Result<Option<ViewParent>> {
    let mut file = File::open(path)?;
    if native_view::read_prefix(&mut file)?.is_none() {
        return Ok(None);
    }
    Ok(match kind {
        ArtifactKind::MachOSliceView => {
            let view = macho_slice_view::read_body(&mut file)?;
            Some(ViewParent {
                parent_binary_id: view.parent_binary_id,
                selection: native_view::ViewSelection::MachoSlice { index: view.index },
                companion_binary_ids: Vec::new(),
            })
        }
        ArtifactKind::MachOFilesetView => {
            let view = fileset_view::read_body(&mut file)?;
            Some(ViewParent {
                parent_binary_id: view.parent_binary_id,
                selection: native_view::ViewSelection::MachoFileset {
                    ordinal: view.ordinal,
                },
                companion_binary_ids: Vec::new(),
            })
        }
        ArtifactKind::DyldCacheView => {
            let view = dyld_view::read_body(&mut file)?;
            Some(ViewParent {
                parent_binary_id: view.parent_binary_id,
                selection: native_view::ViewSelection::DyldImage {
                    image_index: view.image_index,
                },
                companion_binary_ids: view.subcache_ids,
            })
        }
        _ => None,
    })
}

fn listing<T: Serialize>(
    kind: &'static str,
    sweep_id: String,
    progress: Result<T>,
) -> SweepListing {
    let (progress, error) = match progress.and_then(|p| Ok(serde_json::to_value(p)?)) {
        Ok(mut value) => {
            // Keep the counts. IDs are on the enclosing rows and the full
            // record is one sweep_progress call away.
            if let Some(fields) = value.as_object_mut() {
                for key in [
                    "binary_id",
                    "sweep_id",
                    "discovery_warnings",
                    "discovery_limits",
                    "discovery_scope",
                    "function_limits",
                    "decoded_bytes",
                    "decoded_instructions",
                    "scanned_bytes",
                    "unexplored_range_count",
                ] {
                    fields.remove(key);
                }
            }
            (Some(value), None)
        }
        Err(error) => (None, Some(format!("{error:#}").chars().take(256).collect())),
    };
    SweepListing {
        kind,
        sweep_id,
        progress,
        error,
    }
}

fn native_sweep_ids(root: &Path, binary_id: &str) -> Result<Vec<String>> {
    let (names, _) = directories(&root.join("sweeps").join(binary_id), 4096)?;
    Ok(names.into_iter().filter(|name| is_id(name)).collect())
}

/// The native sweep of a binary with the most published results, for callers
/// that did not keep a sweep ID. Ties resolve to the smallest ID.
///
/// One kind of plan is not a sweep of its binary: a plan of a little-endian
/// ELF32 ARM relocatable object that was sealed unsupported, without
/// candidates, under a profile other than the ARM32 ELF one. It was made
/// before such objects were laid out (`elf_rel`); a plan made now is under
/// the ARM32 ELF profile. With no other plan the binary has no sweep, and
/// the caller says to prepare one. Every other plan ranks as it always did.
pub fn best_native_sweep(root: &Path, binary_id: &str) -> Result<Option<String>> {
    validate_binary_id(binary_id)?;
    // A sweep planned with the binary's current function definitions is
    // preferred to one planned without them, however far either got.
    let current = crate::function_definitions::load(root, binary_id)?
        .digest
        .clone();
    let mut best: Option<(bool, usize, String)> = None;
    let mut arm32_object = None;
    for sweep_id in native_sweep_ids(root, binary_id)? {
        let Ok(progress) = sweep::sweep_status_progress(root, binary_id, &sweep_id) else {
            continue;
        };
        if progress.candidate_count == 0
            && progress.discovery_status == crate::discovery::DiscoveryStatus::Unsupported
            && *arm32_object.get_or_insert_with(|| is_arm32_relocatable_object(root, binary_id))
            && !sweep::plan_has_arm32_elf_profile(root, binary_id, &sweep_id)
        {
            continue;
        }
        let matches = progress.user_definitions == current;
        let done = progress.candidate_count - progress.pending;
        if best
            .as_ref()
            .is_none_or(|(matched, most, _)| (matches, done) > (*matched, *most))
        {
            best = Some((matches, done, sweep_id));
        }
    }
    Ok(best.map(|(_, _, sweep_id)| sweep_id))
}

/// Whether the stored input is a little-endian ELF32 ARM relocatable object.
fn is_arm32_relocatable_object(root: &Path, binary_id: &str) -> bool {
    crate::store::open_snapshot(root, binary_id).is_ok_and(|snapshot| {
        let mut head = [0; 20];
        File::open(snapshot)
            .and_then(|mut file| std::io::Read::read_exact(&mut file, &mut head))
            .is_ok()
            && crate::elf_rel::relocatable_architecture(&head) == Some("arm")
    })
}

fn entry(root: &Path, binary_id: &str, listed: usize) -> Result<BinaryEntry> {
    let mut warnings = Vec::new();
    let directory = object_directory(root, binary_id, false).ok();
    let mut input = InputState {
        present: false,
        size: None,
        kind: None,
    };
    let mut view = None;
    let mut saved_functions = Counted {
        count: 0,
        truncated: false,
    };
    let mut sweeps = Vec::new();
    let mut indexes = Vec::new();
    for sweep_id in native_sweep_ids(root, binary_id)? {
        if sweeps.len() < listed {
            let progress = sweep::sweep_progress(root, binary_id, &sweep_id);
            sweeps.push(listing("native", sweep_id, progress));
        } else {
            sweeps.push(SweepListing {
                kind: "native",
                sweep_id,
                progress: None,
                error: None,
            });
        }
    }
    if let Some(directory) = &directory {
        let canonical = directory.join("input.bin");
        let snapshot = if canonical.is_file() {
            Some(canonical)
        } else {
            fs::read_dir(directory)?
                .filter_map(|entry| entry.ok())
                .map(|entry| entry.path())
                .find(|path| {
                    path.file_name()
                        .and_then(|name| name.to_str())
                        .is_some_and(|name| name.starts_with("input-") && name.ends_with(".bin"))
                })
        };
        if let Some(path) = snapshot {
            input.present = true;
            input.size = fs::metadata(&path).ok().map(|metadata| metadata.len());
            match artifact::kind(&path) {
                Ok(kind) => {
                    input.kind = Some(kind);
                    match view_parent(&path, kind) {
                        Ok(parent) => view = parent,
                        Err(error) => warnings.push(format!("view descriptor: {error:#}")),
                    }
                }
                Err(error) => warnings.push(format!("input kind: {error:#}")),
            }
        }
        // Sweep output keeps its graphs in batch containers, not directories.
        let (count, truncated) =
            crate::store::saved_function_count(root, binary_id, MAX_COUNTED_FUNCTIONS)?;
        saved_functions = Counted { count, truncated };
        for (kind, name) in [
            ("cil", "cil-sweeps"),
            ("dex", "dex-sweeps"),
            ("jvm", "jvm-sweeps"),
            ("wasm", "wasm-sweeps"),
        ] {
            let (names, _) = directories(&directory.join(name), 4096)?;
            for sweep_id in names.into_iter().filter(|name| is_id(name)) {
                if sweeps.len() >= listed {
                    sweeps.push(SweepListing {
                        kind,
                        sweep_id,
                        progress: None,
                        error: None,
                    });
                    continue;
                }
                let row = match kind {
                    "cil" => listing(
                        kind,
                        sweep_id.clone(),
                        cil_sweep::Runner::open(root, binary_id, &sweep_id)
                            .and_then(|runner| runner.progress()),
                    ),
                    "dex" => listing(
                        kind,
                        sweep_id.clone(),
                        dex_sweep::Runner::open(root, binary_id, &sweep_id)
                            .and_then(|runner| runner.progress()),
                    ),
                    "jvm" => listing(
                        kind,
                        sweep_id.clone(),
                        jvm_sweep::Runner::open(root, binary_id, &sweep_id)
                            .and_then(|runner| runner.progress()),
                    ),
                    _ => listing(
                        kind,
                        sweep_id.clone(),
                        wasm_sweep::Runner::open(root, binary_id, &sweep_id)
                            .and_then(|runner| runner.progress()),
                    ),
                };
                sweeps.push(row);
            }
        }
        for index_id in references::index_ids(directory)? {
            match references::describe(root, binary_id, &index_id) {
                Ok(index) => {
                    let metadata = &index.metadata;
                    indexes.push(IndexListing {
                        kind: "references",
                        index_id,
                        summary: serde_json::json!({
                            "schema_version": metadata.schema_version,
                            "includes_data_references": metadata.schema_version == 4,
                            "sweep_id": metadata.sweep_id,
                            "status": metadata.status,
                            "graphs_indexed": metadata.coverage.graphs_indexed,
                            "references": metadata.coverage.references,
                            "data_references": metadata.coverage.data_references,
                            "pending_candidates": metadata.coverage.pending_candidates,
                        }),
                    });
                }
                Err(error) => warnings.push(format!("reference index {index_id}: {error:#}")),
            }
        }
        for index in strings::list_indexes(root, binary_id)? {
            indexes.push(IndexListing {
                kind: "strings",
                index_id: index.index_id,
                summary: serde_json::json!({
                    "profile": index.metadata.profile,
                    "current_profile": index.metadata.profile == strings::expected_profile(root, binary_id),
                    "status": index.metadata.status,
                    "format": index.metadata.format,
                    "strings": index.metadata.coverage.strings,
                }),
            });
        }
        // The indexes behind the one-call tools. Both verify on load.
        match crate::function_index::load(root, binary_id) {
            Ok(crate::function_index::Stored::Ready(index)) => {
                let function_index_id = index.index_id().to_owned();
                indexes.push(IndexListing {
                    kind: "functions",
                    index_id: function_index_id.clone(),
                    summary: serde_json::json!({
                        "profile": index.header.profile,
                        "status": index.header.status,
                        "functions": index.len(),
                        "named_functions": index.header.named_function_count,
                        "names": index.name_count(),
                        "discovery_status": index.header.discovery_status,
                        "candidates_truncated": index.header.candidates_truncated,
                    }),
                });
                match crate::quick_refs::load(root, binary_id, &function_index_id) {
                    Ok(crate::quick_refs::Stored::Ready(refs)) => indexes.push(IndexListing {
                        kind: "quick_references",
                        index_id: refs.index_id().to_owned(),
                        summary: serde_json::json!({
                            "profile": refs.header.profile,
                            "status": refs.header.status,
                            "function_index_id": refs.header.function_index_id,
                            "references": refs.len(),
                            "functions_scanned": refs.header.coverage.functions_scanned,
                        }),
                    }),
                    Ok(crate::quick_refs::Stored::Absent) => {}
                    Ok(crate::quick_refs::Stored::Damaged(reason)) => {
                        warnings.push(format!("quick reference index: {reason}"))
                    }
                    Err(error) => warnings.push(format!("quick reference index: {error:#}")),
                }
            }
            Ok(crate::function_index::Stored::Absent) => {}
            Ok(crate::function_index::Stored::Damaged(reason)) => {
                warnings.push(format!("function index: {reason}"))
            }
            Err(error) => warnings.push(format!("function index: {error:#}")),
        }
    }
    let sweeps_total = sweeps.len();
    let indexes_total = indexes.len();
    sweeps.truncate(listed);
    indexes.truncate(listed);
    warnings.truncate(8);
    Ok(BinaryEntry {
        binary_id: binary_id.to_owned(),
        input,
        view,
        saved_functions,
        sweeps_total,
        sweeps,
        indexes_total,
        indexes,
        warnings,
    })
}

/// List a page of the store's binaries in ID order, or one binary by ID.
pub fn list(root: &Path, binary_id: Option<&str>, offset: usize, limit: usize) -> Result<Catalog> {
    ensure!(
        (1..=MAX_CATALOG_PAGE).contains(&limit),
        "catalog limit must be 1..={MAX_CATALOG_PAGE}"
    );
    let (ids, truncated, listed) = match binary_id {
        Some(binary_id) => {
            validate_binary_id(binary_id)?;
            let id = binary_id.to_ascii_lowercase();
            let known = object_directory(root, &id, false).is_ok()
                || !native_sweep_ids(root, &id)?.is_empty();
            (
                if known { vec![id] } else { Vec::new() },
                false,
                LISTED_FOR_ONE_BINARY,
            )
        }
        None => {
            let (ids, truncated) = binary_ids(root)?;
            (ids, truncated, LISTED_PER_BINARY)
        }
    };
    let total = ids.len();
    ensure!(offset <= total, "catalog offset exceeds total {total}");
    let end = offset.saturating_add(limit).min(total);
    let binaries = ids[offset..end]
        .iter()
        .map(|id| entry(root, id, listed))
        .collect::<Result<Vec<_>>>()?;
    let (mut sources, more_sources) = directories(&root.join("source-v1"), 4096)?;
    sources.retain(|name| is_id(name));
    let source_snapshots_total = sources.len();
    sources.truncate(MAX_SOURCE_SNAPSHOTS);
    Ok(Catalog {
        status: if truncated || more_sources {
            "partial"
        } else {
            "complete"
        },
        offset,
        total,
        next_offset: (end < total).then_some(end),
        binaries,
        source_snapshots: sources,
        source_snapshots_total,
        note: "Presence only: inputs are not hashed here and are verified when a tool opens \
               them. A view needs its parent binary. When sweeps_total or indexes_total exceeds \
               the listed rows, pass binary_id to list up to 64 of each for that binary.",
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        discovery::DiscoveryLimits,
        strings::{StringBuild, fixtures, import_fixture},
    };

    #[test]
    fn empty_and_missing_stores_list_nothing() {
        let scratch = fixtures::Scratch::new("catalog-empty");
        let empty = list(&scratch.0, None, 0, 8).unwrap();
        assert_eq!((empty.total, empty.next_offset), (0, None));
        assert_eq!(empty.status, "complete");
        let missing = list(&scratch.0.join("absent"), None, 0, 8).unwrap();
        assert_eq!(missing.total, 0);
        assert!(list(&scratch.0, None, 1, 8).is_err());
        assert!(list(&scratch.0, None, 0, 0).is_err());
        assert!(list(&scratch.0, None, 0, MAX_CATALOG_PAGE + 1).is_err());
        assert!(list(&scratch.0, Some("not-an-id"), 0, 1).is_err());
        let unknown = list(&scratch.0, Some(&"a".repeat(64)), 0, 1).unwrap();
        assert_eq!(unknown.total, 0);
        assert!(
            best_native_sweep(&scratch.0, &"a".repeat(64))
                .unwrap()
                .is_none()
        );
    }

    /// A plan without candidates is the binary's sweep like any other, for
    /// every input but an ELF32 ARM relocatable object whose plan predates
    /// its layout (tests/arm32_relocatable.rs has that one).
    #[test]
    fn a_plan_without_candidates_is_still_the_best_sweep_of_its_binary() {
        let scratch = fixtures::Scratch::new("catalog-empty-plan");
        let root = &scratch.0;
        // A relocatable object zword does not lay out (ELF64, RISC-V): its
        // plan is unsupported and has no candidates.
        let mut riscv = vec![0u8; 64];
        riscv[..6].copy_from_slice(b"\x7fELF\x02\x01");
        riscv[6] = 1;
        riscv[16] = 1;
        riscv[18] = 243;
        // An ARM32 object with nothing to lay out: its plan is made under
        // the ARM32 ELF profile.
        let mut arm = vec![0u8; 52 + 40];
        arm[..7].copy_from_slice(b"\x7fELF\x01\x01\x01");
        arm[16] = 1;
        arm[18] = 40;
        arm[20] = 1;
        arm[32] = 52;
        arm[40] = 52;
        arm[46] = 40;
        arm[48] = 1;
        for bytes in [riscv, arm] {
            let id = import_fixture(root, &bytes);
            let plan = sweep::prepare_sweep(root, &id, DiscoveryLimits::default()).unwrap();
            assert_eq!(plan.candidate_count, 0);
            assert_eq!(
                best_native_sweep(root, &id).unwrap().as_deref(),
                Some(plan.sweep_id.as_str()),
                "{:?}",
                plan.discovery_warnings
            );
        }
    }

    #[test]
    fn lists_binaries_views_sweeps_and_indexes_with_progress() {
        let scratch = fixtures::Scratch::new("catalog-full");
        let root = &scratch.0;
        let elf = import_fixture(root, &fixtures::elf64());
        let pe = import_fixture(root, &fixtures::pe64());
        let fat = import_fixture(root, &fixtures::fat_macho());
        let parent = crate::store::open_snapshot(root, &fat).unwrap();
        let (view, _) = macho_slice_view::select(root, &parent, &fat, 0).unwrap();

        let limits = DiscoveryLimits {
            max_scan_bytes: 0,
            ..DiscoveryLimits::default()
        };
        let prepared = sweep::prepare_sweep(root, &elf, limits).unwrap();
        assert_eq!(
            best_native_sweep(root, &elf).unwrap().as_deref(),
            Some(prepared.sweep_id.as_str())
        );
        let ran = sweep::run_sweep_slice(root, &elf, &prepared.sweep_id, 1).unwrap();
        let references =
            references::build_with_options(root, &elf, &prepared.sweep_id, true).unwrap();
        let StringBuild::Built(strings) = strings::build(root, &elf).unwrap() else {
            panic!("ELF strings should build");
        };

        let catalog = list(root, None, 0, 64).unwrap();
        assert_eq!(catalog.total, 4);
        let mut expected = vec![elf.clone(), pe.clone(), fat.clone(), view.binary_id.clone()];
        expected.sort();
        let listed: Vec<_> = catalog
            .binaries
            .iter()
            .map(|b| b.binary_id.clone())
            .collect();
        assert_eq!(listed, expected);
        let find = |id: &str| catalog.binaries.iter().find(|b| b.binary_id == id).unwrap();

        let entry = find(&elf);
        assert!(entry.input.present);
        assert_eq!(entry.input.size, Some(fixtures::elf64().len() as u64));
        assert_eq!(entry.input.kind, Some(ArtifactKind::Elf));
        assert!(entry.view.is_none());
        assert_eq!(entry.sweeps_total, 1);
        let listed_sweep = &entry.sweeps[0];
        assert_eq!(listed_sweep.kind, "native");
        assert_eq!(listed_sweep.sweep_id, prepared.sweep_id);
        let progress = listed_sweep.progress.as_ref().unwrap();
        assert_eq!(progress["candidate_count"], ran.candidate_count);
        assert_eq!(progress["pending"], ran.pending);
        assert_eq!(progress["pending"], ran.candidate_count - 1);
        assert!(progress.get("binary_id").is_none());
        // One candidate ran, so one function address has a saved graph.
        assert_eq!(entry.saved_functions.count, 1);
        assert_eq!(entry.indexes_total, 2);
        let reference_row = entry
            .indexes
            .iter()
            .find(|i| i.kind == "references")
            .unwrap();
        assert_eq!(reference_row.index_id, references.index_id);
        assert_eq!(reference_row.summary["includes_data_references"], true);
        assert_eq!(reference_row.summary["sweep_id"], prepared.sweep_id);
        let string_row = entry.indexes.iter().find(|i| i.kind == "strings").unwrap();
        assert_eq!(string_row.index_id, strings.index_id);
        assert_eq!(
            string_row.summary["strings"],
            strings.metadata.coverage.strings
        );
        assert_eq!(string_row.summary["current_profile"], true);

        assert_eq!(find(&pe).input.kind, Some(ArtifactKind::Pe));
        assert_eq!(find(&pe).sweeps_total, 0);
        assert_eq!(find(&fat).input.kind, Some(ArtifactKind::MachO));
        let slice = find(&view.binary_id);
        assert_eq!(slice.input.kind, Some(ArtifactKind::MachOSliceView));
        let parent = slice.view.as_ref().unwrap();
        assert_eq!(parent.parent_binary_id, fat);
        assert!(matches!(
            parent.selection,
            native_view::ViewSelection::MachoSlice { index: 0 }
        ));

        // Pages partition the ID-ordered list.
        let mut paged = Vec::new();
        let mut offset = Some(0);
        while let Some(at) = offset {
            let page = list(root, None, at, 3).unwrap();
            assert_eq!(page.total, 4);
            paged.extend(page.binaries.into_iter().map(|b| b.binary_id));
            offset = page.next_offset;
        }
        assert_eq!(paged, expected);
        let one = list(root, Some(&elf), 0, 1).unwrap();
        assert_eq!(one.total, 1);
        assert_eq!(one.binaries[0].binary_id, elf);
    }
}
