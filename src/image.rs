use std::{
    cell::Cell,
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io::{Read, Seek, SeekFrom},
    ops::Range,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock},
};

use anyhow::{Context, Result, anyhow, bail, ensure};
use object::{
    Object, ObjectSection, ObjectSegment, ObjectSymbol, SectionFlags, SegmentFlags,
    SubArchitecture, SymbolKind, elf, macho, pe,
    read::{
        ReadRef,
        macho::{
            LoadCommandIterator, LoadCommandVariant, MachHeader, MachOFile, Section as MachSection,
            Segment as MachSegment,
        },
    },
};
use serde::Serialize;

use crate::{
    arm32::{ArmLocation, ArmMode},
    artifact::{self, FatSlice},
    cell_decode::CellIsa,
    dyld_cache::{self, DyldCacheBacking, DyldCacheStatus},
    dyld_sparse::SparseSource,
    go_pclntab,
    macho_fileset::{self, MachFilesetStatus},
    pe_metadata::{self, PeImportIndex},
    psx, xbe,
};

pub(crate) mod fileset_starts;
pub(crate) mod input;
mod pe_eh;
pub(crate) mod pe_hybrid;
mod ps3_ppu;
pub(crate) mod r5900_unwind;
use input::ImageInput;
pub(crate) use pe_eh::{
    GsRoutine, LEGACY_DIRECTORY_ROWS as PE_X64_LEGACY_EXCEPTION_ROWS,
    OwnerEvidence as PeOwnerEvidence, ScopeEvidence as PeScopeByteEvidence,
    ScopeTable as PeScopeTable, UnwindRule as PeUnwindRule,
    exception_directory_reads_alike as pe_x64_exception_directory_reads_alike,
    exception_directory_rows as pe_x64_exception_directory_rows,
};
pub use ps3_ppu::{PpuDescriptor, PpuElfPage};

pub const MAX_MAPPED_BYTE_READ: usize = 4096;
/// Largest static dispatch table read: 512 rows of 8 bytes.
pub(crate) const MAX_STATIC_TABLE_BYTES: usize = 4096;
/// The most functions a bounded Go pclntab can describe. The parser's own
/// row and record checks already bound the count to about
/// [`go_pclntab::MAX_TABLE_BYTES`] / 48 rows (eight bytes per row plus at
/// least forty per record), so this limit binds nothing that the table
/// checks accept. The former fixed 20,000 cap hid real functions from
/// discovery and naming (H5).
pub(crate) const MAX_GO_FUNCTIONS: usize = go_pclntab::MAX_TABLE_BYTES / 8;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MappedBytes {
    pub address: u64,
    pub source_index: u32,
    pub file_offset: u64,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Segment {
    pub name: Option<String>,
    pub address: u64,
    pub memory_size: u64,
    pub file_offset: u64,
    pub file_size: u64,
    pub readable: bool,
    pub writable: bool,
    pub executable: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct ImageInfo {
    pub format: String,
    pub architecture: String,
    pub entry: Option<u64>,
    pub segments: Vec<Segment>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cli_directory: Option<PeCliDirectory>,
    /// Present when a load command declares that part of the file is
    /// ciphertext. Those bytes are observed, but they are not decodable code.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub encryption: Option<ImageEncryption>,
    /// arm64e (and its pointer authentication ABI version), read from the
    /// Mach-O CPU subtype. `architecture` stays `aarch64` for every arm64
    /// image, so consumers of that field are unchanged.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub architecture_variant: Option<crate::macho_fixups::ArchitectureVariant>,
    /// The verified Thumb entry and its bounded analysis window, when available.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub armv7_macho_entry: Option<Armv7MachoEntry>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Armv7MachoEntry {
    /// The entry as encoded by LC_MAIN and LC_FUNCTION_STARTS, including the Thumb bit.
    pub observed_entry: u64,
    pub start: u64,
    /// Exclusive bound supplied by the next start in LC_FUNCTION_STARTS.
    pub end: u64,
    pub mode: ArmMode,
    /// Absolute offset in the opened file, including any FAT slice offset.
    pub file_offset: u64,
    pub file_size: u64,
}

/// An encrypted file range declared by `LC_ENCRYPTION_INFO[_64]` with a
/// nonzero `cryptid` (FairPlay). Analysis of the range is unsupported: the
/// stored bytes are ciphertext until the loader decrypts them on a device.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ImageEncryption {
    /// Always `unsupported`.
    pub status: &'static str,
    pub scheme: &'static str,
    pub cryptid: u32,
    /// Absolute offset in the opened file of the first encrypted byte.
    pub file_offset: u64,
    pub size: u64,
    pub reason: String,
}

impl ImageEncryption {
    pub fn target_message(&self, address: u64) -> String {
        format!(
            "Address 0x{address:x} is in an encrypted Mach-O range. {}",
            self.reason
        )
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct PeCliDirectory {
    pub rva: u32,
    pub size: u32,
}

/// Tables read from the image the first time an analysis asks for them, each
/// a function of the image's bytes alone. Every handle opened on one paged
/// verified capture shares one set (see [`input::PagedSnapshot`]): a sweep
/// reads them once, not once per worker and once more for the handle that
/// answers callee questions. A handle on a plain file has its own.
///
/// Threads that ask for one table at once wait for the first to fill it. A
/// table's initializer may read other tables, never one that reads it back.
#[derive(Default)]
struct ImageTables {
    /// Every function start a table of the image declares, with the
    /// exclusive end when the table declares one.
    extents: OnceLock<BTreeMap<u64, Option<u64>>>,
    /// Exact x86-64 PE owner starts eligible for a larger sweep budget.
    pe_x64_unwind_owners: OnceLock<BTreeMap<u64, u64>>,
    /// The same owners of an exception directory of any size
    /// (`Image::pe_x64_unwind_owner_extent_under`).
    pe_x64_unwind_owners_any_size: OnceLock<BTreeMap<u64, u64>>,
    pe_x64_scope_targets: OnceLock<pe_eh::ScopeIndex>,
    pe_x64_verified_scope_targets: OnceLock<pe_eh::ScopeIndex>,
    pe_x64_fh4_scope_targets: OnceLock<pe_eh::ScopeIndex>,
    /// One row per exception owner and one identification per handler.
    pe_x64_handler_kinds: OnceLock<Result<pe_eh::KindIndex, &'static str>>,
    /// The same index with unwind records also read from read-only code
    /// (`AnalysisProfile::Current`; sweep v124 and later PE x64 plans).
    pe_x64_handler_kinds_unwind_in_code: OnceLock<Result<pe_eh::KindIndex, &'static str>>,
    /// The index of an exception directory of any size
    /// (`PeUnwindRule::any_size`; sweep v129), which the two above leave
    /// unindexed past 65,536 rows as their saved plans expect.
    pe_x64_handler_kinds_any_size: OnceLock<Result<pe_eh::KindIndex, &'static str>>,
    /// The any-size index with unwind records read only from read-only data.
    /// No profile asks for it; it keeps the two rules independent.
    pe_x64_handler_kinds_any_size_data_only: OnceLock<Result<pe_eh::KindIndex, &'static str>>,
    /// All original PE x64 .pdata extents, including chained and unclassified rows.
    pe_x64_declared_unwind_ranges: OnceLock<BTreeMap<u64, u64>>,
    /// The same extents as the any-size index read them.
    pe_x64_declared_unwind_ranges_any_size: OnceLock<BTreeMap<u64, u64>>,
    /// Rows the headers declare for the exception directory of a PE32+ x64
    /// file (`pe_eh::exception_directory_rows`).
    pe_x64_exception_rows: OnceLock<Option<u64>>,
    noreturn: OnceLock<NoreturnNames>,
    /// ELF function symbols as `(address, size, well-known noreturn name)`,
    /// read once for both tables above.
    symbols: OnceLock<Vec<(u64, Option<u64>, Option<String>)>>,
    /// See [`Image::arm32_profiling_entries`].
    arm32_profiling: OnceLock<Vec<(u64, String)>>,
    /// The RVA ranges a PE32+ image's loader metadata writes, read once for
    /// every static dispatch table check (see [`pe_loader_writes`]).
    pe_loader_writes: OnceLock<Result<Vec<Range<u64>>, String>>,
    import_slots: OnceLock<BTreeMap<u64, ImportSlot>>,
    /// Mach-O symbol stubs, read with the import slots.
    macho_stubs: OnceLock<Vec<(u64, u64)>>,
    /// See [`Image::unwind_facts`].
    unwind_fragments: OnceLock<crate::unwind_fragments::UnwindFacts>,
    /// See [`Image::unwind_cover`].
    unwind_cover: OnceLock<Option<crate::unwind_fragments::UnwindCover>>,
    /// See [`Image::pe_x64_handler_cover`].
    pe_x64_handler_cover: OnceLock<Option<crate::unwind_fragments::PeHandlerCover>>,
    /// See [`Image::noreturn_closure_proof`]. Each image has at most two
    /// settings for proof traversals.
    noreturn_closure: Mutex<[NoReturnClosure; 2]>,
    /// See [`Image::elf_slot_definitions`].
    elf_slot_definitions: OnceLock<BTreeMap<u64, ElfSlotDefinition>>,
    checked_plt_slots: OnceLock<Range<u64>>,
    /// The Go function table and the PE import index, parsed by the first
    /// handle that asks; each handle keeps its own reference to them.
    go_calls: GoCallIndex,
    pe_imports: PeImportCache,
    /// The import slots and guard check slot of a PE32 (i386) image.
    pe32: Arc<Pe32Evidence>,
    /// Full loader fixups for the standalone Mach-O at offset zero of this
    /// capture. The first handle that asks decodes them for all its readers.
    macho_fixups: OnceLock<Option<Arc<crate::macho_fixups::FixupTable>>>,
    /// Callee summaries computed from this image's bytes, shared by every
    /// handle that reads the same capture.
    callee_summaries: std::sync::Mutex<crate::callee_effects::Cache>,
    /// Set once a read of the capture failed: the tables above may then hold
    /// "nothing there" for what could not be read. See
    /// [`Image::capture_failure`]. Never set for a handle on a plain file.
    capture_failure: OnceLock<String>,
}

/// Evidence about function ends and calls that do not return, read from the
/// image's own tables the first time an analysis asks for it.
#[derive(Default)]
struct FunctionEvidence {
    /// The tables every handle on the same verified capture shares.
    tables: Arc<ImageTables>,
    /// Direct call targets already examined for a return path, keyed by the
    /// target and by how many calls deep the examination could still look.
    /// `None` is "not proven". The depth is part of the key because a
    /// shallower examination can fail where a deeper one succeeds: an answer
    /// remembered without it would make a function's graph depend on which
    /// other functions were analyzed first.
    proofs: Mutex<std::collections::HashMap<(u64, u32), Option<crate::analysis::NoReturnProof>>>,
    strict_preview_stack_failure: bool,
    /// Applicability of the little-endian ARM argument summaries.
    arm_call_layout: OnceLock<bool>,
    /// The image's key in the callee summary cache
    /// (`callee_effects::image_key`), worked out once per handle.
    callee_summary_key: OnceLock<u64>,
    /// The PE32 evidence this handle reads and fills
    /// ([`Image::pe32_evidence`]): the one of its tables unless it was
    /// given another's before it first asked.
    pe32: OnceLock<Arc<Pe32Evidence>>,
    macho_preview_chained_executable: OnceLock<bool>,
    macho_preview_linkage: OnceLock<Option<MachoPreviewLinkage>>,
    macho_preview_fixups: OnceLock<Option<crate::macho_fixups::FixupTable>>,
    macho_early_stack_failure_slots: OnceLock<BTreeMap<u64, u64>>,
    pe_guard_dispatch: OnceLock<Option<(u64, u64, u64)>>,
    /// ARM64X, ARM64EC or x86 CHPE metadata, read once (`pe_hybrid`).
    pe_hybrid: OnceLock<Result<Option<pe_hybrid::PeHybrid>, String>>,
    /// A selected slice has its own bounds and cannot use the full-image cache.
    macho_slice_fixups: OnceLock<Option<Arc<crate::macho_fixups::FixupTable>>>,
    /// Untyped and current compact-unwind indexes preserve historical row
    /// budgets; each is read under both row orders
    /// (`macho_unwind::RowOrder`), at `typed + 2 * libunwind`.
    macho_cleanup: [OnceLock<Result<Option<MachoCleanupIndex>, String>>; 4],
}

impl std::ops::Deref for FunctionEvidence {
    type Target = ImageTables;

    fn deref(&self) -> &ImageTables {
        &self.tables
    }
}

impl FunctionEvidence {
    /// The evidence of a handle that reads `source`: with the tables of its
    /// capture when it reads a paged verified one.
    fn for_source(source: &ImageInput) -> Self {
        Self {
            tables: source.capture_tables().unwrap_or_default(),
            ..Self::default()
        }
    }
}

pub(crate) struct MachoCleanup<'a> {
    pub owner: &'a crate::macho_unwind::Owner,
    pub code_end: u64,
    pub data_in_code: &'a [Range<u64>],
}

struct MachoCleanupIndex {
    owners: BTreeMap<
        u64,
        (
            crate::macho_unwind::Owner,
            std::result::Result<u64, &'static str>,
        ),
    >,
    data_in_code: Vec<Range<u64>>,
}

/// One loader-bound import slot of an ELF or Mach-O image (see
/// [`Image::import_slots`]). File offsets locate the table rows read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ImportSlot {
    /// The bound symbol's name and the file offset of its string. Absent
    /// only for the ELF x86-64 lazy-binding slot GOT[2].
    pub name: Option<(String, u64)>,
    pub slot_file_offset: u64,
    /// The ELF relocation row, the Mach-O indirect symbol table row, or for
    /// GOT[2] the `DT_PLTGOT` row of the dynamic table.
    pub binding_file_offset: u64,
    /// The symbol table row of the bound symbol.
    pub symbol_file_offset: Option<u64>,
    /// The Mach-O dylib the two-level namespace binds the symbol to, with
    /// the file offset of the install name. Every slot bound to one dylib
    /// shares the one copy of its name.
    pub library: Option<(Arc<str>, u64)>,
}

/// The definition, in the image itself, of the symbol an ELF import slot is
/// bound to (see [`Image::elf_slot_definitions`]): the dynamic symbol table
/// row has a section, is a function or an indirect function, and its value
/// is an executable address.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ElfSlotDefinition {
    /// The symbol's name (observed).
    pub name: String,
    /// The symbol's value: where this image defines it (observed).
    pub address: u64,
    /// The symbol has default visibility, so the dynamic linker binds the
    /// slot to the first definition in its search order, which need not be
    /// this one.
    pub interposable: bool,
}

/// What the no-return closure has settled for an image
/// (`analysis::noreturn_closure`): for each function, whether every path of
/// it ends in a call that does not return. An answer is a function of the
/// image, the address and the format's proof setting alone,
/// whatever was asked first, so every handle on the image shares them;
/// the image keeps one closure for each setting.
#[derive(Default)]
struct NoReturnClosure {
    proofs: std::collections::HashMap<u64, Option<crate::analysis::NoReturnProof>>,
    /// A bound was reached: no further answer is settled or remembered.
    closed: bool,
}

/// Addresses whose well-known name says control does not come back.
#[derive(Default)]
pub(crate) struct NoreturnNames {
    /// Import slots: ELF GOT entries with a dynamic relocation.
    pub slots: BTreeMap<u64, String>,
    /// Function entries named by a symbol or runtime table.
    pub entries: BTreeMap<u64, String>,
}

pub struct Image {
    pub info: ImageInfo,
    path: PathBuf,
    file: Mutex<ImageInput>,
    elf_metadata: ElfMetadata,
    function_evidence: FunctionEvidence,
    /// What opening the image left unread, and why.
    open_warnings: Vec<String>,
    go_call_index: GoCallIndex,
    pe_import_index: PeImportCache,
    ne_relocations: NeRelocationCache,
    xbe_kernel_imports: Vec<xbe::XbeKernelImport>,
    /// Entry points of a raw 68000-family image besides its entry: exception
    /// vectors that name code, and addresses the user gave.
    vector_entries: Vec<u64>,
    macho_slice: Option<Range<u64>>,
    high_vm_segments: BTreeSet<usize>,
    fileset_header: Option<Box<FilesetHeader>>,
    dyld: Option<DyldImage>,
}

/// The already verified bytes of a single native snapshot: held whole, or
/// paged from the file under the digests of its verification.
pub(crate) struct OwnedSnapshot {
    path: PathBuf,
    capture: ImageInput,
    /// The PE32 evidence of the handle the snapshot was taken from: a
    /// handle opened on the same bytes shares it.
    pe32: Arc<Pe32Evidence>,
}

impl OwnedSnapshot {
    pub(crate) fn thin_arm64_macho_bytes(&self, path: &Path) -> Option<&Arc<[u8]>> {
        let bytes = self.capture.owned_bytes()?;
        (self.path.as_path() == path && is_thin_arm64_macho(bytes)).then_some(bytes)
    }

    /// The paged capture behind this snapshot, to read it or to mark it as
    /// failed. `None` for bytes held whole.
    pub(crate) fn paged_capture(&self) -> Option<input::CaptureReader> {
        self.capture.capture_reader()
    }

    /// A reader of the capture's bytes, when it pages the file at `path`.
    pub(crate) fn capture_reader(&self, path: &Path) -> Option<input::CaptureReader> {
        (self.path.as_path() == path)
            .then(|| self.capture.capture_reader())
            .flatten()
    }

    pub(crate) fn open(&self) -> Result<Image> {
        let capture = self
            .capture
            .verified_capture()
            .context("snapshot capture is not verified")?;
        let image = Image::open_input(&self.path, capture)?;
        let _ = image.function_evidence.pe32.set(Arc::clone(&self.pe32));
        Ok(image)
    }
}

struct FilesetHeader {
    file_offset: u64,
    vm_range: Range<u64>,
    ordinal: u32,
    /// Only an ordinary arm64e member using its x1 container's decoder.
    /// V1 views keep this off even with the same parent and ordinal.
    x1_parent_decoder: bool,
    /// Size and handle identity before either Mach-O header was parsed.
    parent_size: u64,
    stamp: crate::snapshot_verify::Stamp,
}

struct DyldImage {
    header_range: Range<u64>,
    header_source: u32,
    function_starts_command: Option<(u64, u32)>,
    segments: Vec<DyldSegmentSource>,
    companions: BTreeMap<u32, Mutex<ImageInput>>,
    warnings: Vec<String>,
    /// Cache-aware analysis of a v2 view: names, code sections, slide fixups.
    cache: Option<Arc<crate::dyld_analysis::CacheAware>>,
}

struct DyldSegmentSource {
    source_index: Option<u32>,
    declared_file_offset: u64,
}

#[derive(Default)]
struct ElfMetadata {
    unwind_headers: Vec<ElfMetadataRegion>,
    dynamic_regions: Vec<ElfMetadataRegion>,
    linked_sections: bool,
    lifecycle_file_type: Option<elf::FileType>,
    little_endian_elf64: bool,
    has_interpreter: bool,
    arm32: bool,
    /// A fixed executable with neither a dynamic section nor an interpreter.
    arm32_static_executable: bool,
    arm32_entry_mode: Option<ArmMode>,
    /// The view declares a Thumb-only core (a raw Cortex-M flash view), so
    /// every executable address runs in Thumb mode.
    arm32_thumb_only: bool,
    arm32_modes: ArmModeCache,
    /// The image is a layout zword made of a relocatable ELF object: its
    /// trailer holds a layout report of the current layout version.
    laid_out_object: bool,
    /// A linked ARM ELF whose own metadata says its core runs Thumb only
    /// (see `Image::arm32_elf_core_mode`), read on first use.
    arm32_elf_thumb_only: OnceLock<bool>,
    r5900_elf_flags: Option<u32>,
    /// The ELF header's `EI_OSABI` byte.
    os_abi: u8,
    /// A program header of OpenBSD's own range (`PT_OPENBSD_*`), whose
    /// images keep `EI_OSABI` 0.
    openbsd_program_header: bool,
    r5900_code_ranges: Option<Vec<Range<u64>>>,
    cell_isa: Option<CellIsa>,
    cell_code_ranges: Option<Vec<Range<u64>>>,
    ppu_entry: Option<ps3_ppu::PpuDescriptor>,
    /// A 64-bit big-endian PowerPC image that uses ELFv1 function
    /// descriptors (`e_flags` ABI field other than 2).
    power_elfv1: bool,
    /// 64-bit PowerPC: the TOC pointer, read on first use.
    power_toc: OnceLock<Option<u64>>,
    /// MIPS32/MIPS64: the `$gp` value and the `.got` range, read on first
    /// use.
    mips_gp: OnceLock<(Option<u64>, Option<(u64, u64)>)>,
    static_load_data: OnceLock<Result<(), String>>,
    sectionless_prospero: bool,
    prospero_fixups: OnceLock<Option<crate::prospero_fixups::ProsperoFixups>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ElfLifecycleKind {
    Init,
    Fini,
    PreinitArray,
    InitArray,
    FiniArray,
}

pub(crate) struct ElfLifecycleStart {
    pub address: u64,
    pub kind: ElfLifecycleKind,
    pub slot: Option<u64>,
    pub relative_relocation: bool,
}

#[derive(Default)]
pub(crate) struct ElfLifecycleStarts {
    pub entries: Vec<ElfLifecycleStart>,
    pub warnings: Vec<String>,
}

struct ElfLifecycleSlot {
    kind: ElfLifecycleKind,
    raw_value: u64,
    relocation: Option<Option<u64>>,
}

pub(crate) struct FunctionSymbol {
    pub address: u64,
    pub size: Option<u64>,
    pub name: Option<String>,
    pub dynamic: bool,
}

#[derive(Default)]
pub(crate) struct FunctionSymbols {
    pub entries: BTreeMap<u64, FunctionSymbol>,
    pub truncated: bool,
    pub invalid_extent: bool,
    pub go_functions: Option<GoImageFunctions>,
    pub go_warning: Option<String>,
}

pub(crate) struct GoImageFunctions {
    pub table_file_offset: u64,
    pub table: go_pclntab::GoTable,
    pub build_id_range: Option<Range<u64>>,
    pub stack_abi_version: Option<String>,
    /// Mach-O file evidence excluding inline data from detached Go recovery.
    pub recovery_non_code: Result<Vec<Range<u64>>, String>,
}

pub(crate) type GoCallIndex = OnceLock<Result<Option<Arc<GoImageFunctions>>, String>>;
pub(crate) type PeImportCache = OnceLock<Result<Option<Arc<PeImportIndex>>, String>>;
/// The resolved far-pointer relocations of a 16-bit NE module, by the
/// linearized address each one patches.
pub(crate) type NeRelocationCache =
    OnceLock<Result<Option<Arc<BTreeMap<u64, crate::ne::NeRelocation>>>, String>>;
/// What is read once of a linked ARM ELF and shared by the views of one
/// image: its ARM/Thumb modes, and, for the layout of a relocatable object,
/// the relocation sites the layout left unapplied. The two are read apart,
/// so that an image whose modes cannot be read (more sections or symbols
/// than the mode reader takes) still names its unapplied sites.
#[derive(Default)]
pub(crate) struct ArmModeCache {
    modes: OnceLock<Result<Arc<ArmModeIndex>, String>>,
    unapplied: OnceLock<Arc<ArmUnapplied>>,
}

/// The relocation sites that the layout of a relocatable ARM object left
/// unapplied (`elf_rel::ARM_UNAPPLIED_SECTION`). Empty for a linked image.
#[derive(Default)]
pub(crate) struct ArmUnapplied {
    /// (address, relocation type), by address.
    sites: Vec<(u32, u32)>,
    /// The layout had unapplied sites that the section does not list, or
    /// the section is not as the layout writes it.
    unlisted: bool,
}

/// What the metadata of a PE32 (i386) image says about its calls: the
/// import slots and the Control Flow Guard check slot (observed), each read
/// the first time an analysis asks.
///
/// It belongs to the image it was read from. Handles on one paged verified
/// capture share one (in their [`ImageTables`]), a handle opened from
/// another's snapshot shares that one's ([`OwnedSnapshot::open`]), the
/// handles of one sweep share one ([`Image::reuse_pe32_evidence`]), and any
/// other handle has its own: nothing here is found by a key two binaries
/// could share.
pub(crate) struct Pe32Evidence {
    /// Unique in the process. A cache of results computed from this image
    /// (the callee summaries one thread keeps, see `crate::x86_32_abi`) is
    /// keyed by it, so that it never answers for another binary.
    id: u64,
    imports: OnceLock<Option<Arc<PeImportIndex>>>,
    guard_check_slot: OnceLock<Option<u64>>,
}

impl Default for Pe32Evidence {
    fn default() -> Self {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        Self {
            id: NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            imports: OnceLock::new(),
            guard_check_slot: OnceLock::new(),
        }
    }
}

#[derive(Default)]
pub(crate) struct ArmModeIndex {
    ranges: Vec<ArmModeRange>,
    symbols: BTreeMap<u64, Option<ArmMode>>,
    /// The file-scope `aeabi` build attributes of `.ARM.attributes`, when
    /// the section is present and well formed. Read for the mode evidence
    /// of `AnalysisProfile::Current` only; earlier profiles never look.
    attributes: Option<Arm32BuildAttributes>,
    /// Starts named by an `R_ARM_RELATIVE` word with bit 0 set (an
    /// interworking T32 function pointer) that lie in an executable section.
    /// Read for one-function commands and v134 discovery only
    /// (`Image::arm32_relocated_pointer_mode`).
    /// The lowest slot naming each.
    thumb_pointers: BTreeMap<u64, u64>,
    /// Starts named by an `R_ARM_RELATIVE` word with bit 0 clear, stored
    /// outside every executable section, that lie in an executable section
    /// (`Image::arm32_relocated_pointer_mode`), with the lowest slot naming
    /// each. Read under the current profile and by v134 discovery only.
    arm_pointers: BTreeMap<u64, u64>,
    /// The image declares the hard-float AAPCS32: `EF_ARM_ABI_FLOAT_HARD`
    /// (0x400) in `e_flags`, or `Tag_ABI_VFP_args` 1 (VFP registers).
    /// Read by the current ARM32 decompilation only
    /// (`Image::arm32_vfp_arguments`).
    vfp_arguments: bool,
    /// The executable sections, sorted and disjoint. Read by v134 discovery
    /// only (`Image::arm32_code_section`).
    code_sections: Vec<Range<u64>>,
}

/// The `aeabi` file-scope build attributes of a linked ARM ELF that bear on
/// which instruction sets its code may use (ARM IHI 0045, section 3.3).
/// An absent tag has the value 0.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Arm32BuildAttributes {
    /// `Tag_CPU_arch_profile` (7): `b'A'`, `b'R'`, `b'M'`, `b'S'` or 0.
    pub cpu_arch_profile: u64,
    /// `Tag_ARM_ISA_use` (8): 0 means the A32 instruction set is not used.
    pub arm_isa_use: u64,
    /// `Tag_THUMB_ISA_use` (9): 0 means the T32 instruction set is not used.
    pub thumb_isa_use: u64,
    /// `Tag_ABI_VFP_args` (28): 1 means floating-point arguments and
    /// results are passed in VFP registers (the hard-float AAPCS32).
    pub abi_vfp_args: u64,
}

const MAX_ARM_ATTRIBUTE_BYTES: u64 = 64 * 1024;

/// Read the file-scope (`Tag_File`) attributes of the `aeabi` subsection of
/// an `.ARM.attributes` section. `None` when the bytes are not a well-formed
/// version-A attributes section, or when a file-scope tag cannot be parsed.
pub(crate) fn parse_arm32_build_attributes(bytes: &[u8]) -> Option<Arm32BuildAttributes> {
    parse_arm32_attributes(bytes, false)
}

fn parse_arm32_attributes(bytes: &[u8], unique_isa: bool) -> Option<Arm32BuildAttributes> {
    let uleb = |bytes: &[u8], at: &mut usize| -> Option<u64> {
        let mut value = 0_u64;
        for shift in (0..64).step_by(7) {
            let byte = *bytes.get(*at)?;
            if unique_isa && shift == 63 && byte > 1 {
                return None;
            }
            *at += 1;
            value |= u64::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                return Some(value);
            }
        }
        None
    };
    fn ntbs(bytes: &[u8], at: &mut usize) -> Option<()> {
        let length = bytes.get(*at..)?.iter().position(|&byte| byte == 0)?;
        *at += length + 1;
        Some(())
    }
    fn word(bytes: &[u8], at: usize) -> Option<usize> {
        let raw = bytes.get(at..at.checked_add(4)?)?;
        usize::try_from(u32::from_le_bytes(raw.try_into().ok()?)).ok()
    }
    let (&b'A', mut rest) = bytes.split_first()? else {
        return None;
    };
    let mut found = None;
    while !rest.is_empty() {
        let length = word(rest, 0)?;
        if length < 4 || length > rest.len() {
            return None;
        }
        let (section, tail) = rest.split_at(length);
        rest = tail;
        let vendor_end = 4 + section.get(4..)?.iter().position(|&byte| byte == 0)?;
        if &section[4..vendor_end] != b"aeabi" {
            continue;
        }
        let mut sub = &section[vendor_end + 1..];
        while !sub.is_empty() {
            let tag = sub[0];
            let length = word(sub, 1)?;
            if length < 5 || length > sub.len() {
                return None;
            }
            let (body, tail) = sub.split_at(length);
            sub = tail;
            // 1 is Tag_File; section- and symbol-scoped attributes do not
            // describe the whole file.
            if tag != 1 || found.is_some() {
                // v197 abstains on a second file scope or local overrides.
                // Keep the original file-scope reader for older profiles.
                if unique_isa {
                    return None;
                }
                continue;
            }
            let mut attributes = Arm32BuildAttributes::default();
            let mut seen_isa = [false; 3];
            let mut at = 5;
            while at < body.len() {
                let tag = uleb(body, &mut at)?;
                if unique_isa
                    && (7..=9).contains(&tag)
                    && std::mem::replace(&mut seen_isa[(tag - 7) as usize], true)
                {
                    return None;
                }
                match tag {
                    // Tag_CPU_raw_name and Tag_CPU_name are strings.
                    4 | 5 => ntbs(body, &mut at)?,
                    // Tag_compatibility: a flag, then a vendor name.
                    32 => {
                        uleb(body, &mut at)?;
                        ntbs(body, &mut at)?;
                    }
                    // Above 32, odd tags are strings and even tags numbers.
                    tag if tag > 32 && tag % 2 == 1 => ntbs(body, &mut at)?,
                    tag => {
                        let value = uleb(body, &mut at)?;
                        match tag {
                            7 => attributes.cpu_arch_profile = value,
                            8 => attributes.arm_isa_use = value,
                            9 => attributes.thumb_isa_use = value,
                            28 => attributes.abi_vfp_args = value,
                            _ => {}
                        }
                    }
                }
            }
            found = Some(attributes);
        }
    }
    found
}

struct ArmModeRange {
    start: u64,
    end: u64,
    location: ArmLocation,
}

pub(crate) struct MachoDiscovery {
    pub code_ranges: Option<Vec<Range<u64>>>,
    pub section_ranges: Vec<Range<u64>>,
    pub header_range: Option<Range<u64>>,
    pub objc_tail_sections: Option<MachoObjcTailSections>,
    pub symbols: FunctionSymbols,
    pub warnings: Vec<String>,
}

pub(crate) struct MachoObjcTailSections {
    pub text: Range<u64>,
    pub objc_stubs: Range<u64>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum RuntimeStartSource {
    MachOFunctionStarts,
    PeExceptionDirectory,
}

pub(crate) struct RuntimeStarts {
    pub source: RuntimeStartSource,
    pub entries: Vec<RuntimeStart>,
    pub truncated: bool,
    /// Rows left out because their end is not after their start: the
    /// system's lookup never returns such a row (`FragmentsAnySize` only).
    pub skipped_empty: usize,
    /// Rows left out because they start where such a row does, so which of
    /// the two the system's lookup finds is not determined
    /// (`FragmentsAnySize` only).
    pub skipped_shared_start: usize,
}

pub(crate) struct RuntimeStart {
    pub address: u64,
    pub size: Option<u64>,
    pub fragment: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RuntimeUnwindRead {
    Ranges,
    Fragments,
    VerifiedPeOwners,
    /// `VerifiedPeOwners` for an exception directory of any size: the rows
    /// and their unwind records are read through file windows
    /// (`pe_eh::Windows`) and not against the per-image count of metadata
    /// reads, which two reads per row exhaust past about 32,000 rows.
    VerifiedPeOwnersAnySize,
    /// `Fragments` for an exception directory of any size (discovery under
    /// sweep v129): the directory and unwind records are read through file
    /// windows, not one 8 MiB metadata read, and a row whose end is not
    /// after its start, or that starts where such a row does, is left out
    /// and counted instead of refusing the whole table.
    FragmentsAnySize,
}

/// A PE file read through [`pe_eh::Windows`].
struct WindowedRead<'a> {
    cache: &'a object::read::ReadCache<ImageInput>,
    windows: pe_eh::Windows,
}

impl<'a> ReadRef<'a> for &'a WindowedRead<'a> {
    fn len(self) -> Result<u64, ()> {
        self.cache.len()
    }

    fn read_bytes_at(self, offset: u64, size: u64) -> Result<&'a [u8], ()> {
        self.windows.read(self.cache, offset, size).ok_or(())
    }

    fn read_bytes_at_until(self, range: Range<u64>, delimiter: u8) -> Result<&'a [u8], ()> {
        self.cache.read_bytes_at_until(range, delimiter)
    }
}

pub(crate) fn xbe_image_info(header: &xbe::XbeInfo) -> ImageInfo {
    let header_segment = Segment {
        name: Some("XBE headers".to_owned()),
        address: header.base_address,
        memory_size: header.header_size,
        file_offset: 0,
        file_size: header.header_size,
        readable: true,
        writable: false,
        executable: false,
    };
    ImageInfo {
        format: xbe::FORMAT.to_owned(),
        architecture: xbe::ARCHITECTURE.to_owned(),
        entry: Some(header.entry),
        segments: std::iter::once(header_segment)
            .chain(header.sections.iter().map(|section| Segment {
                name: Some(section.name.clone()),
                address: section.address,
                memory_size: section.memory_size,
                file_offset: section.file_offset,
                file_size: section.file_size.min(section.memory_size),
                readable: true,
                writable: section.writable,
                executable: section.executable,
            }))
            .collect(),
        cli_directory: None,
        encryption: None,
        architecture_variant: None,
        armv7_macho_entry: None,
    }
}

/// The image layout of a parsed 16-bit NE module. Each segment keeps its
/// own number in the high word of its address; code segments are the
/// executable ones and data segments the readable, writable ones.
fn ne_image_info(module: &crate::ne::NeModule) -> ImageInfo {
    let shift = if module.header.alignment_shift == 0 {
        9
    } else {
        module.header.alignment_shift
    };
    ImageInfo {
        format: crate::ne::FORMAT.to_owned(),
        architecture: crate::ne::ARCHITECTURE.to_owned(),
        entry: module.entry_address(),
        segments: module
            .segments
            .iter()
            .map(|segment| Segment {
                name: Some(format!("segment {}", segment.number)),
                address: segment.address(),
                memory_size: segment.memory_extent(),
                file_offset: segment.file_offset(shift),
                file_size: segment.file_size(),
                readable: true,
                writable: !segment.is_code(),
                executable: segment.is_code(),
            })
            .collect(),
        cli_directory: None,
        encryption: None,
        architecture_variant: None,
        armv7_macho_entry: None,
    }
}

struct ElfMetadataRegion {
    address: u64,
    offset: u64,
    size: u64,
    memory_size: u64,
    endian: u8,
}

impl Image {
    /// Whether a sweep of this ELF AArch64 or ARM32 image plans a key that
    /// carries the explicit-returns layer (`sweep::takes_explicit_returns`):
    /// a little-endian ELF64 AArch64 image, or a little-endian ELF32 ARM one
    /// (linked, or the layout of an object). A big-endian image of either
    /// CPU and an ELF32 AArch64 one plan another key. Observed from the ELF
    /// header.
    pub(crate) fn elf_sweep_states_returns(&self) -> bool {
        self.info.format == "elf"
            && match self.info.architecture.as_str() {
                "aarch64" => self.elf_metadata.little_endian_elf64,
                "arm" => self.elf_metadata.arm32,
                _ => false,
            }
    }

    /// Whether the system call numbers of this ELF AArch64 image are read as
    /// Linux's (the generic table, `include/uapi/asm-generic/unistd.h`):
    /// its `EI_OSABI` byte is `ELFOSABI_NONE` (System V, which Linux and
    /// Android images carry) or `ELFOSABI_GNU`, and no program header is of
    /// OpenBSD's range. A FreeBSD image (`ELFOSABI_FREEBSD`) numbers its
    /// calls otherwise. Observed metadata; the kernel itself is inferred.
    pub(crate) fn elf_linux_syscall_numbers(&self) -> bool {
        self.info.format == "elf"
            && self.info.architecture == "aarch64"
            && matches!(self.elf_metadata.os_abi, 0 | 3)
            && !self.elf_metadata.openbsd_program_header
    }

    /// Whether this x86-64 ELF image shows that its C library is the GNU
    /// one, whose structures `library_types::objects` lays out: musl,
    /// bionic and the BSDs have the same names with other members. The
    /// dynamic section of a linked image asks for a library file only glibc
    /// has; a static image says `ELFOSABI_GNU`, as the linker marks one
    /// with glibc's indirect functions.
    pub(crate) fn elf_gnu_c_library(&self) -> bool {
        if self.info.format != "elf"
            || self.info.architecture != "x86_64"
            || !self.elf_metadata.little_endian_elf64
            || !matches!(self.elf_metadata.os_abi, 0 | 3)
            || self.elf_metadata.openbsd_program_header
        {
            return false;
        }
        if self.elf_metadata.dynamic_regions.is_empty() {
            return self.elf_metadata.os_abi == 3;
        }
        self.elf_needs_library(&[b"libc.so.6", b"libm.so.6", b"ld-linux-x86-64.so.2"])
            .unwrap_or(false)
    }

    /// Whether a `DT_NEEDED` row of an ELF64 image names one of `libraries`.
    fn elf_needs_library(&self, libraries: &[&[u8]]) -> Result<bool> {
        let Some((dynamic, endian)) = self.elf_dynamic_bytes()? else {
            return Ok(false);
        };
        let mut needed = Vec::new();
        let (mut strings, mut size) = (None, None);
        for row in dynamic.chunks_exact(16) {
            let value = u64_at(row, 8, endian)?;
            match u64_at(row, 0, endian)? {
                0 => break,
                1 => needed.push(value),
                5 => strings = strings.or(Some(value)),
                10 => size = size.or(Some(value)),
                _ => {}
            }
        }
        let (Some(strings), Some(size)) = (strings, size) else {
            return Ok(false);
        };
        for offset in needed {
            for library in libraries {
                let length = library.len() as u64 + 1;
                if offset.checked_add(length).is_none_or(|end| end > size) {
                    continue;
                }
                let address = strings
                    .checked_add(offset)
                    .context("ELF string table address overflow")?;
                if self
                    .read_elf_metadata(address, length)?
                    .strip_suffix(&[0])
                    .is_some_and(|name| name == *library)
                {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    /// A PE image with no executable section, entry point or CLI header but
    /// with resources (such as a `.mui` file): there is no code to analyse.
    pub fn resource_only(&self) -> bool {
        self.info.format == "pe"
            && self.info.entry.is_none()
            && self.info.cli_directory.is_none()
            && !self.info.segments.iter().any(|segment| segment.executable)
            && crate::pe_resources::code_presence(&self.path)
                == Some(crate::pe_resources::CodePresence::ResourceOnly)
    }

    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        Self::open_input(path, file.into())
    }

    /// The caller has already checked these exact captured bytes against
    /// the store's binary ID. Metadata and code use the same capture.
    pub(crate) fn open_snapshot_bytes(path: &Path, bytes: Arc<[u8]>) -> Result<Self> {
        Self::open_input(path, ImageInput::from_bytes(bytes))
    }

    /// As [`Image::open_snapshot_bytes`], for a capture that pages its
    /// verified bytes from the snapshot file.
    pub(crate) fn open_paged_snapshot(
        path: &Path,
        snapshot: Arc<input::PagedSnapshot>,
    ) -> Result<Self> {
        Self::open_input(path, ImageInput::from_paged(snapshot))
    }

    pub(crate) fn has_owned_snapshot(&self) -> bool {
        self.file
            .lock()
            .is_ok_and(|source| source.is_verified_capture())
    }

    pub(crate) fn owned_snapshot(&self) -> Option<OwnedSnapshot> {
        let source = self.file.lock().ok()?;
        Some(OwnedSnapshot {
            path: self.path.clone(),
            capture: source.verified_capture()?,
            pe32: Arc::clone(self.pe32_evidence()),
        })
    }

    /// The identity of the paged verified capture this handle reads, if it
    /// reads one: handles with one identity read identical bytes for as long
    /// as the process lives.
    pub(crate) fn verified_capture_id(&self) -> Option<u64> {
        self.file.lock().ok()?.capture_id()
    }

    /// Why the paged verified capture behind this handle can no longer be
    /// trusted, once a read of it failed or its file was found changed.
    ///
    /// Readers of an image treat a failed read as an absent table or name in
    /// many places, and tables read that way are shared by every handle on
    /// the capture. Whoever records a result computed from this handle asks
    /// here after the work and before recording: the mark is set before a
    /// failed read returns, so a result finished while it is unset was
    /// computed from verified bytes alone. It is never cleared.
    /// A reader of the paged verified capture this image's own bytes
    /// (source 0) are read from; `None` for any other input. File offsets
    /// of [`Self::read_code_evidence`] from source 0 are offsets in it.
    pub(crate) fn code_capture(&self) -> Option<input::CaptureReader> {
        if self.macho_slice.is_some() {
            return None;
        }
        self.file
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .capture_reader()
    }

    pub(crate) fn capture_failure(&self) -> Option<String> {
        // Kept with the capture's tables, not behind the input lock: a panic
        // that poisons the lock must not hide the mark.
        self.function_evidence.capture_failure.get().cloned()
    }

    /// The callee summaries computed from this image's bytes. Handles that
    /// read one verified capture share them.
    /// The image's key in the callee summary cache, worked out by `compute`
    /// the first time this handle is asked.
    pub(crate) fn callee_summary_key(&self, compute: impl FnOnce() -> u64) -> u64 {
        *self
            .function_evidence
            .callee_summary_key
            .get_or_init(compute)
    }

    pub(crate) fn callee_summaries(&self) -> &std::sync::Mutex<crate::callee_effects::Cache> {
        &self.function_evidence.tables.callee_summaries
    }

    fn open_input(path: &Path, mut source: ImageInput) -> Result<Self> {
        let mut magic = [0_u8; 4];
        source.read_exact(&mut magic)?;
        let psx_exe = if &magic == &psx::MAGIC[..4] && source.len()? >= 8 {
            let mut suffix = [0_u8; 4];
            source.read_exact(&mut suffix)?;
            suffix == psx::MAGIC[4..]
        } else {
            false
        };
        let mut wiiu_rpx = false;
        if &magic == b"\x7fELF" || &magic == b"\x7eELF" {
            source.seek(SeekFrom::Start(0))?;
            let mut head = [0_u8; 20];
            let mut read = 0;
            while read < head.len() {
                let count = source.read(&mut head[read..])?;
                if count == 0 {
                    break;
                }
                read += count;
            }
            source.seek(SeekFrom::Start(0))?;
            wiiu_rpx = crate::wiiu_rpx::is_wiiu_rpx(&head[..read]);
        }
        let mut open_warnings = Vec::new();
        if wiiu_rpx {
            let length = source.len()?;
            if length > crate::wiiu_rpx::MAX_RPX_BYTES {
                bail!(
                    "Wii U RPX/RPL is {length} bytes; zword lays out inputs of at most {} MiB",
                    crate::wiiu_rpx::MAX_RPX_BYTES >> 20
                );
            }
            source.seek(SeekFrom::Start(0))?;
            let mut raw = Vec::new();
            (&mut source)
                .take(crate::wiiu_rpx::MAX_RPX_BYTES + 1)
                .read_to_end(&mut raw)?;
            if raw.len() as u64 > crate::wiiu_rpx::MAX_RPX_BYTES {
                bail!(
                    "Wii U RPX/RPL is larger than {} MiB",
                    crate::wiiu_rpx::MAX_RPX_BYTES >> 20
                );
            }
            let laid_out = crate::wiiu_rpx::layout(&raw)?;
            open_warnings.extend(
                laid_out
                    .warnings
                    .into_iter()
                    .take(MAX_LAYOUT_WARNINGS)
                    .map(|warning| bounded_warning(warning, MAX_LAYOUT_WARNING_BYTES)),
            );
            source = ImageInput::from_bytes(Arc::from(laid_out.bytes));
        }
        let elf_magic = &magic == b"\x7fELF" || wiiu_rpx;
        let mut xbe_kernel_imports = Vec::new();
        let coff_object = if elf_magic || psx_exe || &magic == xbe::MAGIC {
            None
        } else {
            coff_object_kind(&mut source)?
        };
        let (info, mut elf_metadata, high_vm_segments) = if elf_magic {
            let (info, elf_metadata) = parse_elf(&mut source)?;
            if info.architecture == crate::mips::R5900_ARCHITECTURE
                && elf_metadata.r5900_code_ranges.is_none()
            {
                open_warnings.push(
                    "R5900 instruction sections were unavailable; code scope uses executable LOAD mappings"
                        .to_owned(),
                );
            }
            if let Some(warning) = raw_relocatable_warning(&mut source)? {
                open_warnings.push(warning);
            }
            (info, elf_metadata, BTreeSet::new())
        } else if psx_exe {
            let length = source.len()?;
            if length < psx::HEADER_SIZE as u64 {
                return Err(psx::ParseError::Malformed("truncated 2048-byte header").into());
            }
            let mut header = [0; psx::HEADER_SIZE];
            source.seek(SeekFrom::Start(0))?;
            source.read_exact(&mut header)?;
            let header = psx::parse(&header, length)?;
            open_warnings.push(
                "the PS-X EXE header declares a single mixed code and data load without \
                 code ranges or function symbols"
                    .to_owned(),
            );
            let info = ImageInfo {
                format: psx::FORMAT.to_owned(),
                architecture: psx::ARCHITECTURE.to_owned(),
                entry: Some(header.entry),
                segments: vec![Segment {
                    name: Some("PS-X EXE load".to_owned()),
                    address: header.load_address,
                    memory_size: header.payload_size,
                    file_offset: psx::HEADER_SIZE as u64,
                    file_size: header.payload_size,
                    readable: true,
                    writable: true,
                    executable: true,
                }],
                cli_directory: None,
                encryption: None,
                architecture_variant: None,
                armv7_macho_entry: None,
            };
            (info, ElfMetadata::default(), BTreeSet::new())
        } else if &magic == xbe::MAGIC {
            let length = source.len()?;
            let header = xbe::parse(&mut source, length)?;
            open_warnings.push(
                "XBE discovery uses the original section map and decoded entry. Function starts from traversal are inferred"
                    .to_owned(),
            );
            let info = xbe_image_info(&header);
            if header.kernel_thunks.status == xbe::KernelThunkStatus::Complete {
                xbe_kernel_imports = header.kernel_thunks.entries;
            }
            (info, ElfMetadata::default(), BTreeSet::new())
        } else if let Some(kind) = coff_object {
            // A COFF object has no image layout of its own (see coff_obj).
            open_warnings.push(
                crate::coff_obj::unsupported_reason(kind)
                    .unwrap_or_else(|| RAW_OBJECT_WARNING.replace("{format}", "COFF object")),
            );
            let machine = match kind {
                crate::coff_obj::CoffKind::Object { machine, .. }
                | crate::coff_obj::CoffKind::Import { machine } => machine,
            };
            let info = ImageInfo {
                format: "coff".to_owned(),
                architecture: crate::coff_obj::machine_name(machine),
                entry: None,
                segments: Vec::new(),
                cli_directory: None,
                encryption: None,
                architecture_variant: None,
                armv7_macho_entry: None,
            };
            (info, ElfMetadata::default(), BTreeSet::new())
        } else if let Some(offset) = crate::ne::probe(&mut source)? {
            // A 16-bit NE module: its segments are linearized one segment
            // per 64 KiB window, so a segment's offset o in segment n is
            // the address (n << 16) | o.
            let module = crate::ne::parse_ne(&mut source, offset)?;
            open_warnings.push(
                "NE code is addressed one segment per 64 KiB window: a segment's offset o in \
                 segment n is the address (n << 16) | o, and the module's entry is its CS:IP \
                 linearized the same way"
                    .to_owned(),
            );
            (
                ne_image_info(&module),
                ElfMetadata::default(),
                BTreeSet::new(),
            )
        } else {
            let (info, high_vm_segments, symbols_hidden) =
                parse_object(&source, &mut open_warnings)?;
            if symbols_hidden {
                // An encrypted image can never be reported as fully analyzed.
                open_warnings.extend(info.encryption.as_ref().map(|state| state.reason.clone()));
                open_warnings.push(
                    "the symbol or string table of this image exceeds the metadata read budget \
                     (8 MiB per table) and was not read: symbol names and symbol-table function \
                     starts are unavailable. This is a limit of the reader, not a defect of the \
                     image"
                        .to_owned(),
                );
            }
            (info, ElfMetadata::default(), high_vm_segments)
        };
        // An image zword laid out from a relocatable object carries the
        // layout report: what is synthetic is reported with every analysis.
        // The trailer is bytes of the file: it is honored only when it is
        // consistent with the image and its layout rules, and its warnings
        // are bounded like other open warnings.
        if matches!(info.format.as_str(), "elf" | "pe")
            && let Ok(length) = source.len()
            && let Ok(Some(report)) = crate::elf_rel::read_trailer_at(&mut source, length)
            && report.layout_version == crate::elf_rel::LAYOUT_VERSION
            && matches!(
                (info.format.as_str(), report.format.as_str()),
                ("elf", "elf_relocatable") | ("pe", "coff_object")
            )
        {
            elf_metadata.laid_out_object = info.format == "elf";
            open_warnings.extend(
                report
                    .warnings
                    .into_iter()
                    .take(MAX_LAYOUT_WARNINGS)
                    .map(|warning| bounded_warning(warning, MAX_LAYOUT_WARNING_BYTES)),
            );
        }
        let function_evidence = FunctionEvidence::for_source(&source);
        Ok(Self {
            info,
            path: path.to_path_buf(),
            file: Mutex::new(source),
            elf_metadata,
            function_evidence,
            open_warnings,
            go_call_index: OnceLock::new(),
            pe_import_index: OnceLock::new(),
            ne_relocations: OnceLock::new(),
            xbe_kernel_imports,
            vector_entries: Vec::new(),
            macho_slice: None,
            high_vm_segments,
            fileset_header: None,
            dyld: None,
        })
    }

    pub(crate) fn xbe_kernel_import(&self, address: u64) -> Option<&xbe::XbeKernelImport> {
        let index = self
            .xbe_kernel_imports
            .binary_search_by_key(&address, |slot| slot.address)
            .ok()?;
        self.xbe_kernel_imports.get(index)
    }

    /// Read export metadata only for discovery and metadata callers.
    pub(crate) fn xbe_exports(&self) -> Result<Option<xbe::XbeExportTable>> {
        if self.info.format != xbe::FORMAT {
            return Ok(None);
        }
        let mut file = self
            .file
            .lock()
            .map_err(|_| anyhow!("image file lock poisoned"))?;
        let file_len = file.len()?;
        let header = xbe::parse(&mut *file, file_len)?;
        xbe::parse_exports(&mut *file, &header).map(Some)
    }

    /// Whether this image's own Mach-O header declares arm64e.x1.
    pub fn is_arm64e_x1(&self) -> bool {
        self.info
            .architecture_variant
            .is_some_and(|variant| variant.is_arm64e_x1())
    }

    /// Instruction decoding policy, separate from the observed CPU subtype.
    /// A V2 fileset view also recognizes x1 encodings in an arm64e member.
    pub(crate) fn uses_arm64e_x1_decoder(&self) -> bool {
        self.is_arm64e_x1() || self.is_fileset_x1_view()
    }

    pub(crate) fn is_fileset_view(&self) -> bool {
        self.fileset_header.is_some()
    }

    pub(crate) fn is_fileset_x1_view(&self) -> bool {
        self.fileset_header
            .as_ref()
            .is_some_and(|header| header.x1_parent_decoder)
    }

    pub(crate) fn verify_fileset_x1_view(&self, binary_id: &str) -> Result<()> {
        ensure!(
            self.is_fileset_x1_view(),
            "expected an arm64e member of an arm64e.x1 fileset"
        );
        self.verify_fileset_view(binary_id)
    }

    /// A resolver can supply a path outside the descriptor's own store.
    /// Bind the decoder policy, opened parent and entry to the requested ID.
    pub(crate) fn verify_fileset_view(&self, binary_id: &str) -> Result<()> {
        let header = self
            .fileset_header
            .as_ref()
            .context("expected fileset member")?;
        self.verified_fileset_read(binary_id, header.x1_parent_decoder, None, |_| {
            Ok((header.ordinal as usize, ()))
        })
    }

    /// A table reader may independently recover the entry ordinal. Check
    /// that ordinal and the actual parent handle before returning any rows.
    fn verified_fileset_read<T>(
        &self,
        binary_id: &str,
        x1: bool,
        hash_limit: Option<u64>,
        read: impl FnOnce(&mut ImageInput) -> Result<(usize, T)>,
    ) -> Result<T> {
        use crate::{fileset_view, snapshot_verify, store};

        let mut input = self
            .file
            .lock()
            .map_err(|_| anyhow!("file lock poisoned"))?;
        let ImageInput::File(parent, _) = &mut *input else {
            bail!("expected fileset source file");
        };
        let header = self
            .fileset_header
            .as_ref()
            .context("expected fileset member")?;
        ensure!(
            header.stamp == snapshot_verify::stamp(parent)?,
            "fileset parent changed"
        );
        let size = header.parent_size;
        // A store directory gives a digest hint only. Verify the record on
        // the handle that supplied both headers, otherwise hash that handle.
        let hint = self
            .path
            .parent()
            .and_then(Path::file_name)
            .and_then(|name| name.to_str());
        let digest = match hint {
            Some(id)
                if store::validate_binary_id(id).is_ok()
                    && snapshot_verify::vouched_open_file(&self.path, parent, id, size) =>
            {
                id.to_owned()
            }
            _ => {
                // A verified resolver may admit more than the default import
                // limit. Bound the hash by the original size. The ordered
                // start reader also retains its own stricter v196 limit.
                let cap = size.min(hash_limit.unwrap_or(size));
                let mut hashed = 0;
                let id = store::hash_open_file_bounded_with(parent, cap, |offset, bytes| {
                    hashed = offset + bytes.len() as u64;
                    Ok(())
                })?;
                ensure!(hashed == size, "fileset parent changed");
                id
            }
        };
        let (ordinal, result) = read(&mut input)?;
        ensure!(
            fileset_view::view_id(&digest, ordinal, x1)? == binary_id,
            "resolved fileset does not match its binary ID"
        );
        let ImageInput::File(parent, _) = &*input else {
            unreachable!()
        };
        ensure!(
            header.stamp == snapshot_verify::stamp(parent)?,
            "fileset parent changed"
        );
        Ok(result)
    }

    /// Open one thin Mach-O slice using the parent file as backing storage.
    pub fn open_macho_slice(path: &Path, index: usize) -> Result<(Self, FatSlice)> {
        let mut source = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let slice = artifact::read_macho_slice(&mut source, index)?;
        if let Some(reason) = unsupported_macho_subtype(slice.cpu_type, slice.cpu_subtype) {
            return Err(
                UnsupportedMachoArchitecture(format!("universal slice {index}: {reason}")).into(),
            );
        }
        let end = slice
            .offset
            .checked_add(slice.size)
            .context("Mach-O slice range overflow")?;
        let range = slice.offset..end;
        let cache = object::read::ReadCache::new(ImageInput::from(source.try_clone()?));
        let bounded = BoundedObjectRead::new(&cache, Some(&range));
        let object = object::File::parse(&bounded)
            .map_err(|error| bounded.parse_error(error, "parsing selected Mach-O slice"))?;
        let (cpu, subtype) = match &object {
            object::File::MachO64(thin) => {
                let endian = thin.endian();
                let header = thin.macho_header();
                let cpu = header.cputype(endian);
                ensure!(
                    thin.is_little_endian()
                        && matches!(cpu, macho::CPU_TYPE_ARM64 | macho::CPU_TYPE_X86_64),
                    "unsupported selected Mach-O slice architecture or byte order"
                );
                validate_macho_layout(thin, slice.size)?;
                (cpu, header.cpusubtype(endian))
            }
            object::File::MachO32(thin) if is_macho_armv7(thin) => {
                let endian = thin.endian();
                let header = thin.macho_header();
                (header.cputype(endian), header.cpusubtype(endian))
            }
            object::File::MachO32(_) => {
                bail!("unsupported selected Mach-O slice architecture or byte order")
            }
            _ => bail!("selected slice is not a thin Mach-O image"),
        };
        // The high byte holds capability flags, separate from the subtype ID.
        if cpu.0 != slice.cpu_type || subtype.id() != macho::CpuSubtype(slice.cpu_subtype).id() {
            bail!("fat Mach-O CPU type or subtype disagrees with the selected thin header");
        }
        let mut open_warnings = Vec::new();
        let (mut info, high_vm_segments) =
            parse_object_info(&object, slice.size, &mut open_warnings)?;
        for segment in &mut info.segments {
            segment
                .address
                .checked_add(segment.memory_size)
                .context("Mach-O slice segment address overflow")?;
            if segment.file_size != 0 {
                segment.file_offset = segment
                    .file_offset
                    .checked_add(slice.offset)
                    .context("Mach-O slice segment file offset overflow")?;
            }
        }
        if let Some(encryption) = &mut info.encryption {
            encryption.file_offset = encryption
                .file_offset
                .checked_add(slice.offset)
                .context("Mach-O slice encryption range overflow")?;
        }
        if let Some(entry) = &mut info.armv7_macho_entry {
            entry.file_offset = entry
                .file_offset
                .checked_add(slice.offset)
                .context("Mach-O ARMv7 entry file offset overflow")?;
        }
        Ok((
            Self {
                info,
                path: path.to_path_buf(),
                file: Mutex::new(source.into()),
                elf_metadata: ElfMetadata::default(),
                function_evidence: FunctionEvidence::default(),
                open_warnings,
                go_call_index: OnceLock::new(),
                pe_import_index: OnceLock::new(),
                ne_relocations: OnceLock::new(),
                xbe_kernel_imports: Vec::new(),
                vector_entries: Vec::new(),
                macho_slice: Some(range),
                high_vm_segments,
                fileset_header: None,
                dyld: None,
            },
            slice,
        ))
    }

    /// Load a member by its own subtype, as in a V1 fileset view.
    /// For stored descriptors, use [`crate::native_view::ImageSource::resolve_in_store`]
    /// and open that source to retain the descriptor's decoder policy.
    pub fn open_fileset_image(path: &Path, ordinal: usize) -> Result<Self> {
        Self::open_fileset(path, ordinal, false)
    }

    /// New selections and local previews can opt into the parent decoder.
    pub(crate) fn open_fileset(path: &Path, ordinal: usize, allow_x1_parent: bool) -> Result<Self> {
        let macho_fileset::OpenedImage {
            file: source,
            inspection: selected,
            container,
            size: parent_size,
            stamp,
        } = macho_fileset::open_image_with_context(path, ordinal)
            .with_context(|| format!("opening {}", path.display()))?;
        if selected.status != MachFilesetStatus::Complete {
            bail!(
                "fileset image {ordinal} is {}: {}",
                selected.status.as_str(),
                selected.warnings.join(", ")
            );
        }
        let header = selected.header.context("missing selected Mach-O header")?;
        let entry = selected.entry.context("missing fileset entry")?;
        // Complete inspection checked both LE64 headers and equal CPU types.
        // The high subtype bits describe the member's own PAC ABI.
        let x1_parent_decoder = allow_x1_parent
            && macho::CpuSubtype(header.cpu_subtype).id() == macho::CPU_SUBTYPE_ARM64E
            && container.is_some_and(|h| is_arm64e_x1_subtype(h.cpu_type, h.cpu_subtype));
        let ordinal = u32::try_from(entry.ordinal)?;
        let vm_start = entry.vmaddr;
        let vm_end = vm_start
            .checked_add(header.header_and_commands_size)
            .context("fileset header VM range overflow")?;
        let vm_range = vm_start..vm_end;
        let architecture = match macho::CpuType(header.cpu_type) {
            macho::CPU_TYPE_ARM64 => "aarch64",
            macho::CPU_TYPE_X86_64 => "x86_64",
            _ => bail!("unsupported fileset image CPU type"),
        };
        let segments: Vec<_> = selected
            .segments
            .into_iter()
            .map(|segment| Segment {
                name: Some(segment.name).filter(|name| !name.is_empty()),
                address: segment.vmaddr,
                memory_size: segment.vmsize,
                file_offset: segment.file_offset,
                file_size: segment.file_size,
                readable: segment.initial_protection & macho::VM_PROT_READ.0 != 0,
                writable: segment.initial_protection & macho::VM_PROT_WRITE.0 != 0,
                executable: segment.initial_protection & macho::VM_PROT_EXECUTE.0 != 0,
            })
            .collect();
        let cache = object::read::ReadCache::new(ImageInput::from(source.try_clone()?));
        let bounded = BoundedObjectRead::new(&cache, None);
        let commands = fileset_load_commands(&bounded, header.file_offset)?;
        let mut mapping_commands = fileset_load_commands(&bounded, header.file_offset)?;
        let mut high_vm_segments = BTreeSet::new();
        let mut segment_index = 0;
        while let Some(command) = mapping_commands.next()? {
            if let Some((segment, _)) = command.segment_64()? {
                if segment
                    .flags(object::LittleEndian)
                    .contains(macho::SG_HIGHVM)
                {
                    high_vm_segments.insert(segment_index);
                }
                segment_index += 1;
            }
        }
        let entry = fileset_entry(
            commands,
            &segments,
            header.file_offset,
            macho::CpuType(header.cpu_type),
        )?;
        if entry.is_some_and(|address| vm_range.contains(&address)) {
            bail!("fileset entry point overlaps the embedded Mach-O header or load commands");
        }
        ensure!(
            stamp == crate::snapshot_verify::stamp(&source)?,
            "fileset parent changed"
        );
        Ok(Self {
            info: ImageInfo {
                format: "macho".to_owned(),
                architecture: architecture.to_owned(),
                entry,
                segments,
                cli_directory: None,
                encryption: None,
                armv7_macho_entry: None,
                architecture_variant: crate::macho_fixups::architecture_variant(
                    header.cpu_type,
                    header.cpu_subtype,
                ),
            },
            path: path.to_path_buf(),
            file: Mutex::new(source.into()),
            elf_metadata: ElfMetadata::default(),
            function_evidence: FunctionEvidence::default(),
            open_warnings: Vec::new(),
            go_call_index: OnceLock::new(),
            pe_import_index: OnceLock::new(),
            ne_relocations: OnceLock::new(),
            xbe_kernel_imports: Vec::new(),
            vector_entries: Vec::new(),
            macho_slice: None,
            high_vm_segments,
            fileset_header: Some(Box::new(FilesetHeader {
                file_offset: header.file_offset,
                vm_range,
                ordinal,
                x1_parent_decoder,
                parent_size,
                stamp,
            })),
            dyld: None,
        })
    }

    /// Open a raw firmware view (see `raw_firmware`): its segments map
    /// ranges of the parent file at an inferred, user-supplied or declared
    /// load address. What was inferred is carried as open warnings.
    pub fn open_raw_firmware(
        path: &Path,
        view: &crate::raw_firmware::RawFirmwareView,
    ) -> Result<Self> {
        let source = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let length = source.metadata()?.len();
        let mut segments = Vec::with_capacity(view.segments.len());
        for segment in &view.segments {
            if segment
                .file_offset
                .checked_add(segment.file_size)
                .is_none_or(|end| end > length)
            {
                bail!(
                    "raw firmware segment {} extends beyond its parent",
                    segment.name
                );
            }
            segments.push(Segment {
                name: Some(segment.name.clone()),
                address: segment.address,
                memory_size: segment.memory_size,
                file_offset: segment.file_offset,
                file_size: segment.file_size,
                readable: true,
                writable: segment.writable,
                executable: segment.executable,
            });
        }
        let arm32 = view.architecture == "arm";
        Ok(Self {
            info: ImageInfo {
                format: "raw_firmware".to_owned(),
                architecture: view.architecture.clone(),
                architecture_variant: None,
                armv7_macho_entry: None,
                entry: view.entry,
                segments,
                cli_directory: None,
                encryption: None,
            },
            path: path.to_path_buf(),
            file: Mutex::new(source.into()),
            elf_metadata: ElfMetadata {
                arm32,
                arm32_entry_mode: arm32.then_some(view.entry_mode.unwrap_or(ArmMode::Arm)),
                arm32_thumb_only: arm32
                    && view.entry_mode == Some(ArmMode::Thumb)
                    && view.layout_state == "flat_flash",
                ..ElfMetadata::default()
            },
            function_evidence: FunctionEvidence::default(),
            open_warnings: crate::raw_firmware::view_warnings(view),
            go_call_index: OnceLock::new(),
            pe_import_index: OnceLock::new(),
            ne_relocations: OnceLock::new(),
            xbe_kernel_imports: Vec::new(),
            vector_entries: view.entries.iter().map(|entry| entry.address).collect(),
            macho_slice: None,
            high_vm_segments: BTreeSet::new(),
            fileset_header: None,
            dyld: None,
        })
    }

    /// Load one embedded image without rebasing VM addresses or copying code.
    pub fn open_dyld_image(path: &Path, image_index: u64, companions: &[PathBuf]) -> Result<Self> {
        Ok(Self::open_dyld_image_with_sources(path, image_index, companions)?.0)
    }

    pub(crate) fn open_dyld_image_with_sources(
        path: &Path,
        image_index: u64,
        companions: &[PathBuf],
    ) -> Result<(Self, Vec<dyld_cache::DyldCacheCompanion>)> {
        let opened = dyld_cache::open_image(path, image_index, companions)?;
        Self::from_opened_dyld_image(path, image_index, opened)
    }

    /// Open an embedded image from verified sparse cache ranges. The logical
    /// path names the view only; every byte read comes from the retained packs.
    pub(crate) fn open_dyld_image_with_sparse_sources(
        path: &Path,
        image_index: u64,
        primary: Arc<SparseSource>,
        companions: Vec<Arc<SparseSource>>,
    ) -> Result<(Self, Vec<dyld_cache::DyldCacheCompanion>)> {
        let opened = dyld_cache::open_image_inputs(
            ImageInput::from_sparse(primary),
            image_index,
            companions
                .into_iter()
                .map(ImageInput::from_sparse)
                .collect(),
        )?;
        Self::from_opened_dyld_image(path, image_index, opened)
    }

    fn from_opened_dyld_image(
        path: &Path,
        image_index: u64,
        opened: dyld_cache::OpenDyldImage,
    ) -> Result<(Self, Vec<dyld_cache::DyldCacheCompanion>)> {
        let selected = opened.inspection;
        let problem = selected.issues.join(", ");
        if matches!(
            selected.status,
            DyldCacheStatus::Unsupported | DyldCacheStatus::Failed
        ) {
            bail!(
                "dyld image {image_index} is {:?}: {problem}",
                selected.status
            );
        }
        let header = selected
            .header
            .context("dyld image Mach-O header is unavailable")?;
        let architecture = match macho::CpuType(header.cpu_type) {
            macho::CPU_TYPE_ARM64 => "aarch64",
            macho::CPU_TYPE_X86_64 => "x86_64",
            _ => bail!("unsupported dyld image CPU type 0x{:x}", header.cpu_type),
        };
        if selected.load_commands.len() != header.command_count as usize {
            bail!("dyld image load commands are incomplete: {problem}");
        }
        let header_start = selected
            .image
            .context("dyld image inventory record is unavailable")?
            .address;
        let header_end = header_start
            .checked_add(32 + u64::from(header.command_bytes))
            .context("dyld image header VM range overflow")?;
        let header_source = selected
            .header_source_index
            .context("dyld header source is unavailable")?;
        let header_range = header_start..header_end;
        let mut warnings = selected.issues;
        warnings.push("dyld analysis reads raw cache bytes. Cache slide fixups, local symbols, exports, and Mach-O entry metadata are unsupported".to_owned());

        let mut sources = Vec::with_capacity(selected.segments.len());
        let mut segments = Vec::with_capacity(selected.segments.len());
        for observed in selected.segments {
            let executable = observed.initial_protection & macho::VM_PROT_EXECUTE.0 != 0;
            let high_vm = observed.flags & macho::SG_HIGHVM.0 != 0;
            let backing = match observed.backing {
                DyldCacheBacking::Local { file_offset } => Some((0, file_offset)),
                DyldCacheBacking::Companion {
                    source_index,
                    file_offset,
                } => Some((source_index, file_offset)),
                DyldCacheBacking::OffsetMismatch {
                    derived_file_offset,
                } => Some((0, derived_file_offset)),
                DyldCacheBacking::CompanionOffsetMismatch {
                    source_index,
                    derived_file_offset,
                } => Some((source_index, derived_file_offset)),
                _ => None,
            };
            // SG_HIGHVM puts the bytes at the high end of a segment. The
            // ordinary segment API represents file bytes starting at vmaddr.
            let backing = backing.filter(|_| !high_vm);
            if executable && observed.file_size != 0 && high_vm {
                bail!(
                    "dyld executable segment {} at 0x{:x} uses unsupported SG_HIGHVM backing",
                    observed.name,
                    observed.address,
                );
            }
            if executable && observed.file_size != 0 && backing.is_none() {
                bail!(
                    "dyld executable segment {} at 0x{:x} has no supported unambiguous file backing ({:?})",
                    observed.name,
                    observed.address,
                    observed.backing,
                );
            }
            if executable && observed.file_size != 0 && !observed.executable_cache_backing {
                bail!(
                    "dyld executable segment {} at 0x{:x} intersects a non-executable cache mapping",
                    observed.name,
                    observed.address,
                );
            }
            if !executable && observed.file_size != 0 && backing.is_none() {
                warnings.push(format!(
                    "dyld segment {} at 0x{:x} has unavailable or unsupported file backing",
                    observed.name, observed.address,
                ));
            }
            sources.push(DyldSegmentSource {
                source_index: backing.map(|(source_index, _)| source_index),
                declared_file_offset: observed.declared_file_offset,
            });
            segments.push(Segment {
                name: Some(observed.name).filter(|name| !name.is_empty()),
                address: observed.address,
                memory_size: observed.vm_size,
                file_offset: backing.map_or(0, |(_, offset)| offset),
                file_size: backing.map_or(0, |_| observed.file_size),
                readable: observed.initial_protection & macho::VM_PROT_READ.0 != 0,
                writable: observed.initial_protection & macho::VM_PROT_WRITE.0 != 0,
                executable,
            });
        }
        let mut has_code = false;
        for (index, segment) in segments
            .iter()
            .enumerate()
            .filter(|(_, segment)| segment.executable && segment.file_size != 0)
        {
            let end = segment.address + segment.file_size;
            if segments.iter().enumerate().any(|(other_index, other)| {
                other_index != index
                    && other.memory_size != 0
                    && segment.address < other.address + other.memory_size
                    && other.address < end
            }) {
                bail!(
                    "dyld executable range at 0x{:x} overlaps another image segment",
                    segment.address
                );
            }
            has_code |= segment.address < header_start || end > header_end;
        }
        if !has_code {
            bail!("dyld image {image_index} has no executable cache bytes outside its header");
        }

        let mut starts = selected
            .load_commands
            .iter()
            .filter(|command| command.command == macho::LC_FUNCTION_STARTS.0);
        let function_starts_command = starts
            .next()
            .map(|command| (command.cache_file_offset, command.size));
        let function_starts_command = if starts.next().is_some() {
            warnings.push("dyld image has ambiguous LC_FUNCTION_STARTS commands".to_owned());
            None
        } else {
            function_starts_command
        };
        let companions = opened
            .companions
            .into_iter()
            .enumerate()
            .filter_map(|(input_index, file)| {
                selected
                    .companions
                    .iter()
                    .find(|identity| identity.input_index == input_index)
                    .map(|identity| (identity.source_index, Mutex::new(file)))
            })
            .collect();
        let image = Self {
            info: ImageInfo {
                format: "macho".to_owned(),
                architecture: architecture.to_owned(),
                entry: None,
                segments,
                cli_directory: None,
                encryption: None,
                armv7_macho_entry: None,
                architecture_variant: crate::macho_fixups::architecture_variant(
                    header.cpu_type,
                    header.cpu_subtype,
                ),
            },
            path: path.to_path_buf(),
            file: Mutex::new(opened.primary),
            elf_metadata: ElfMetadata::default(),
            function_evidence: FunctionEvidence::default(),
            open_warnings: Vec::new(),
            go_call_index: OnceLock::new(),
            pe_import_index: OnceLock::new(),
            ne_relocations: OnceLock::new(),
            xbe_kernel_imports: Vec::new(),
            vector_entries: Vec::new(),
            macho_slice: None,
            high_vm_segments: BTreeSet::new(),
            fileset_header: None,
            dyld: Some(DyldImage {
                header_range,
                header_source,
                function_starts_command,
                segments: sources,
                companions,
                warnings,
                cache: None,
            }),
        };
        Ok((image, selected.companions))
    }

    /// Open a dyld image as a view descriptor asks: raw cache bytes (v1) or
    /// cache-aware analysis with the cache's names and slide info (v2).
    pub fn open_dyld_image_with_options(
        path: &Path,
        image_index: u64,
        companions: &[PathBuf],
        options: &crate::dyld_view::DyldOpenOptions,
    ) -> Result<(Self, Vec<dyld_cache::DyldCacheCompanion>)> {
        let (mut image, sources) =
            Self::open_dyld_image_with_sources(path, image_index, companions)?;
        if options.cache_aware {
            let cache = crate::dyld_analysis::CacheAware::open(
                path,
                companions,
                options.symbols.as_deref(),
                image_index,
            )?;
            image.attach_dyld_cache_view(cache)?;
        }
        Ok((image, sources))
    }

    pub(crate) fn attach_dyld_cache_view(
        &mut self,
        cache: Arc<crate::dyld_analysis::CacheAware>,
    ) -> Result<()> {
        let dyld = self
            .dyld
            .as_mut()
            .context("image is not a dyld cache image")?;
        dyld.warnings
            .retain(|warning| !warning.starts_with("dyld analysis reads raw cache bytes"));
        dyld.warnings.extend(cache.warnings());
        dyld.cache = Some(cache);
        Ok(())
    }

    /// True for one image of a dyld shared cache, whose direct calls often
    /// go to code of other images in the cache.
    pub(crate) fn is_dyld_cache_image(&self) -> bool {
        self.dyld.is_some()
    }

    /// The cache-aware analysis of a `ZWDYV002` dyld view, when this is one.
    pub(crate) fn dyld_cache_view(&self) -> Option<&Arc<crate::dyld_analysis::CacheAware>> {
        self.dyld.as_ref()?.cache.as_ref()
    }

    /// Add a warning about where the analysed bytes came from (a decrypted
    /// or expanded payload, see `native_view::derived_records`). The
    /// warnings reported before are kept.
    pub(crate) fn add_provenance_warning(&mut self, warning: String) {
        if self.open_warnings.is_empty() {
            self.open_warnings = self.dyld_warnings().to_vec();
        }
        self.open_warnings.push(warning);
    }

    /// Report raw-cache metadata limitations and incomplete validated coverage.
    pub fn dyld_warnings(&self) -> &[String] {
        if !self.open_warnings.is_empty() {
            return &self.open_warnings;
        }
        match (&self.dyld, &self.info.encryption) {
            (Some(dyld), _) => &dyld.warnings,
            // An encrypted image can never be reported as fully analyzed.
            (None, Some(encryption)) => std::slice::from_ref(&encryption.reason),
            (None, None) => &[],
        }
    }

    /// The encryption declaration for the file bytes mapped at an address.
    pub fn encryption_at(&self, address: u64) -> Option<&ImageEncryption> {
        let encryption = self.info.encryption.as_ref()?;
        let end = encryption.file_offset.saturating_add(encryption.size);
        self.info
            .segments
            .iter()
            .any(|segment| {
                address
                    .checked_sub(segment.address)
                    .filter(|&delta| delta < segment.file_size.min(segment.memory_size))
                    .and_then(|delta| segment.file_offset.checked_add(delta))
                    .is_some_and(|offset| (encryption.file_offset..end).contains(&offset))
            })
            .then_some(encryption)
    }

    pub fn is_encrypted_address(&self, address: u64) -> bool {
        self.encryption_at(address).is_some()
    }

    /// The lowest address above `address` that any segment maps to declared
    /// ciphertext. Agrees with `is_encrypted_address` for overlapping
    /// segments, so a code read can stop exactly where that turns true.
    fn next_encrypted_address(&self, address: u64) -> Option<u64> {
        let encryption = self.info.encryption.as_ref()?;
        let end = encryption.file_offset.saturating_add(encryption.size);
        self.info
            .segments
            .iter()
            .filter_map(|segment| {
                let backed = segment.file_size.min(segment.memory_size);
                let first = encryption.file_offset.max(segment.file_offset);
                let delta = first - segment.file_offset;
                (first < end && delta < backed)
                    .then(|| segment.address.checked_add(delta))
                    .flatten()
            })
            .filter(|&start| start > address)
            .min()
    }

    /// Function starts declared by the image's tables (PE exception
    /// directory, ELF symbols, Go runtime table, Mach-O function starts),
    /// each with its declared exclusive end when the table gives one.
    fn evidence_symbols(&self) -> &[(u64, Option<u64>, Option<String>)] {
        const MAX_ROWS: usize = crate::discovery::MAX_DISCOVERY_CANDIDATES;
        self.function_evidence.symbols.get_or_init(|| {
            self.function_symbols(MAX_ROWS)
                .map(|symbols| {
                    symbols
                        .entries
                        .into_values()
                        .map(|symbol| {
                            let noreturn = symbol
                                .name
                                .filter(|name| crate::analysis::is_noreturn_name(name, true));
                            (symbol.address, symbol.size, noreturn)
                        })
                        .collect()
                })
                .unwrap_or_default()
        })
    }

    /// The function symbols of an ARM32 ELF image that carry the name of a
    /// compiler profiling entry (`analysis::ProfilingEntry::of_name`:
    /// `__gnu_mcount_nc`, `__gnu_mcount`, `mcount`), by address. Read once.
    /// Empty for every other image.
    pub(crate) fn arm32_profiling_entries(&self) -> &[(u64, String)] {
        const MAX_ROWS: usize = crate::discovery::MAX_DISCOVERY_CANDIDATES;
        self.function_evidence.arm32_profiling.get_or_init(|| {
            if self.info.format != "elf" || self.info.architecture != "arm" {
                return Vec::new();
            }
            self.function_symbols(MAX_ROWS)
                .map(|symbols| {
                    symbols
                        .entries
                        .into_values()
                        .filter_map(|symbol| {
                            let name = symbol.name?;
                            // A Thumb symbol's value has bit 0 set; a
                            // call's destination does not.
                            crate::analysis::ProfilingEntry::of_name(&name)
                                .map(|_| (symbol.address & !1, name))
                        })
                        .collect()
                })
                .unwrap_or_default()
        })
    }

    /// An exact start from a linked ELF function symbol. Unlike
    /// `function_extents`, this excludes unwind and Go runtime declarations.
    pub(crate) fn has_elf_function_symbol(&self, address: u64) -> bool {
        self.info.format == "elf"
            && self
                .evidence_symbols()
                .binary_search_by_key(&address, |&(start, _, _)| start)
                .is_ok()
    }

    pub(crate) fn function_extents(&self) -> &BTreeMap<u64, Option<u64>> {
        const MAX_ROWS: usize = crate::discovery::MAX_DISCOVERY_CANDIDATES;
        self.function_evidence.extents.get_or_init(|| {
            // Every declaration in turn. The map is made from them at once,
            // with full nodes: inserting them one by one leaves many nodes
            // about half full.
            let mut extents = Vec::new();
            let mut declare = |address: u64, size: Option<u64>| {
                let end = size
                    .filter(|size| *size != 0)
                    .and_then(|size| address.checked_add(size));
                extents.push((address, end));
            };
            // Ranges only: whether a row is a fragment is not needed here,
            // and finding out reads one unwind record per row.
            if let Ok(Some(starts)) =
                self.runtime_function_rows(MAX_ROWS, RuntimeUnwindRead::Ranges)
            {
                for start in starts.entries {
                    declare(start.address, start.size);
                }
            }
            for &(address, size, _) in self.evidence_symbols() {
                declare(address, size);
            }
            if let Ok(starts) = self.unwind_function_starts() {
                for address in starts {
                    declare(address, None);
                }
            }
            if let Some(go) = self.go_call_index() {
                for function in &go.table.entries {
                    declare(function.address, function.end.checked_sub(function.address));
                }
            }
            // An address keeps the first end declared for it, or none.
            extents.sort_by_key(|&(address, _)| address);
            extents.dedup_by(|later, first| {
                if later.0 != first.0 {
                    return false;
                }
                if first.1.is_none() {
                    first.1 = later.1;
                }
                true
            });
            extents.into_iter().collect()
        })
    }

    /// Function entries and import slots whose well-known name says they do
    /// not return. PE import slots are answered by the import index instead.
    pub(crate) fn noreturn_names(&self) -> &NoreturnNames {
        self.function_evidence.noreturn.get_or_init(|| {
            let mut names = NoreturnNames::default();
            if self.info.format == "elf" {
                for (address, _, name) in self.evidence_symbols() {
                    if let Some(name) = name {
                        names.entries.insert(*address, name.clone());
                    }
                }
                names.slots = self.elf_noreturn_slots().unwrap_or_default();
            }
            if let Some(go) = self.go_call_index() {
                for function in &go.table.entries {
                    if let Some(name) = function
                        .name
                        .as_ref()
                        .filter(|name| crate::analysis::is_noreturn_name(name, true))
                    {
                        names.entries.insert(function.address, name.clone());
                    }
                }
            }
            names
        })
    }

    /// The well-known noreturn name bound to an import slot, if any.
    pub(crate) fn noreturn_slot_name(&self, slot: u64) -> Option<String> {
        if self.info.format == "pe" {
            return self
                .pe_import_index()
                .ok()
                .flatten()
                .and_then(|imports| imports.get(&slot))
                .and_then(|target| target.name.as_ref())
                .map(|name| name.text.clone())
                .filter(|name| crate::analysis::is_noreturn_name(name, false));
        }
        if self.info.format == "macho" {
            // Mach-O C symbols carry a leading underscore.
            return self
                .import_slots()
                .get(&slot)
                .and_then(|import| import.name.as_ref())
                .map(|(name, _)| name.strip_prefix('_').unwrap_or(name).to_owned())
                .filter(|name| crate::analysis::is_noreturn_name(name, false));
        }
        self.noreturn_names().slots.get(&slot).cloned()
    }

    /// Limit import-specific stack-failure proofs on a fresh local preview.
    pub(crate) fn require_preview_stack_failure_proof(&mut self) {
        self.function_evidence.strict_preview_stack_failure =
            self.info.format == "macho" && self.info.architecture == "x86_64";
    }

    /// The noreturn name for a direct call to an import stub.
    pub(crate) fn noreturn_stub_name(&self, target: u64, slot: u64) -> Option<String> {
        let name = self.noreturn_slot_name(slot)?;
        if self.function_evidence.strict_preview_stack_failure
            && name == "__stack_chk_fail"
            && self.macho_stack_failure_stubs(&[target]).is_empty()
            && *self
                .function_evidence
                .macho_preview_chained_executable
                .get_or_init(|| self.macho_preview_chained_executable().unwrap_or(true))
        {
            // Indirect rows alone cannot prove a chained executable's binding.
            return None;
        }
        Some(name)
    }

    /// Select the preview policy using loader presence, independently of the
    /// metadata whose consistency the strict import proof checks.
    fn macho_preview_chained_executable(&self) -> Option<bool> {
        use macho::*;
        let endian = object::LittleEndian;
        const HEADER_BYTES: usize = size_of::<MachHeader64<object::LittleEndian>>();
        let mut header = [0; HEADER_BYTES];
        self.read_source(0, 0, &mut header).ok()?;
        let parsed = MachHeader64::parse(header.as_slice(), 0).ok()?;
        if parsed.filetype(endian) != MH_EXECUTE {
            return Some(false);
        }

        let end = HEADER_BYTES.checked_add(usize::try_from(parsed.sizeofcmds(endian)).ok()?)?;
        if end > 64 * 1024 || parsed.ncmds(endian) > 256 {
            return None;
        }
        let mut bytes = Vec::from(header);
        bytes.resize(end, 0);
        self.read_source(0, HEADER_BYTES as u64, &mut bytes[HEADER_BYTES..])
            .ok()?;
        let mut commands = parsed.load_commands(endian, bytes.as_slice(), 0).ok()?;
        let mut command_end = HEADER_BYTES;
        while let Some(command) = commands.next().ok()? {
            if command.cmd() == LC_DYLD_CHAINED_FIXUPS {
                return Some(true);
            }
            command_end += command.cmdsize() as usize;
        }
        // An incomplete command walk cannot establish absence.
        (command_end == end).then_some(false)
    }

    /// A remembered answer to "does the function at `target` have a return
    /// path, looking `depth` calls deep": `Some(Some(proof))` when a
    /// traversal found none. `depth` is the key of `analysis::proof_key`:
    /// the depth, with bits above it for every scope of the analysing
    /// thread that changes the proof graph.
    pub(crate) fn noreturn_proof(
        &self,
        target: u64,
        depth: u32,
    ) -> Option<Option<crate::analysis::NoReturnProof>> {
        self.function_evidence
            .proofs
            .lock()
            .ok()
            .and_then(|proofs| proofs.get(&(target, depth)).copied())
    }

    /// Remember an answer. It must be a function of the image, the target
    /// and the key alone, so that forgetting it changes nothing.
    pub(crate) fn record_noreturn_proof(
        &self,
        target: u64,
        depth: u32,
        proof: Option<crate::analysis::NoReturnProof>,
    ) {
        const MAX_PROOFS: usize = 1 << 20;
        if let Ok(mut proofs) = self.function_evidence.proofs.lock()
            && (proofs.len() < MAX_PROOFS || proofs.contains_key(&(target, depth)))
        {
            proofs.insert((target, depth), proof);
        }
    }

    /// A settled answer of the no-return closure for the function at
    /// `target`: `Some(Some(proof))` when it was proved not to return.
    /// Each slot has its own answers. For Mach-O arm64 the setting is
    /// whether to examine truncated traversals. For ELF AArch64 it is
    /// whether system calls can continue.
    pub(crate) fn noreturn_closure_proof(
        &self,
        target: u64,
        slot: bool,
    ) -> Option<Option<crate::analysis::NoReturnProof>> {
        self.function_evidence
            .noreturn_closure
            .lock()
            .ok()
            .and_then(|closure| closure[usize::from(slot)].proofs.get(&target).copied())
    }

    /// Remember the settled answers of one component of the no-return
    /// closure, and say whether they were taken. Each must be a function of
    /// the image, its target and `slot` alone. They are taken together, so
    /// that another handle sees all the answers of a component or none. A
    /// closure that would hold more than its bound of answers closes, and a
    /// closed one takes no more: an answer settled after a search stopped
    /// looking is not such a function.
    pub(crate) fn record_noreturn_closure_proofs(
        &self,
        proofs: &[(u64, Option<crate::analysis::NoReturnProof>)],
        slot: bool,
    ) -> bool {
        const MAX_PROOFS: usize = 1 << 20;
        let Ok(mut closures) = self.function_evidence.noreturn_closure.lock() else {
            return false;
        };
        let closure = &mut closures[usize::from(slot)];
        if closure.closed {
            return false;
        }
        let new = proofs
            .iter()
            .filter(|(target, _)| !closure.proofs.contains_key(target))
            .count();
        if closure.proofs.len() + new > MAX_PROOFS {
            closure.closed = true;
            return false;
        }
        closure.proofs.extend(proofs.iter().copied());
        true
    }

    /// A search reached its bound. Stop settling answers in its slot.
    pub(crate) fn close_noreturn_closure(&self, slot: bool) {
        if let Ok(mut closures) = self.function_evidence.noreturn_closure.lock() {
            closures[usize::from(slot)].closed = true;
        }
    }

    /// Whether this slot settles no more answers. A lock that cannot be
    /// taken counts as closed.
    pub(crate) fn noreturn_closure_closed(&self, slot: bool) -> bool {
        self.function_evidence
            .noreturn_closure
            .lock()
            .map_or(true, |closures| closures[usize::from(slot)].closed)
    }

    /// Address ranges that hold the image's own linking tables rather than
    /// program data: ELF dynamic relocation and symbol tables, and the
    /// Mach-O `__LINKEDIT` segment. An address stored there describes a
    /// symbol or a relocation; it is not a pointer the program uses.
    pub(crate) fn linking_table_ranges(&self) -> Vec<Range<u64>> {
        let mut ranges = Vec::new();
        if self.info.format == "macho" {
            ranges.extend(
                self.info
                    .segments
                    .iter()
                    .filter(|segment| segment.name.as_deref() == Some("__LINKEDIT"))
                    .filter_map(|segment| {
                        Some(segment.address..segment.address.checked_add(segment.memory_size)?)
                    }),
            );
        }
        if self.info.format != "elf" {
            return ranges;
        }
        let Ok(Some((dynamic, endian))) = self.elf_dynamic_bytes() else {
            return ranges;
        };
        let mut tags = BTreeMap::new();
        for row in dynamic.chunks_exact(16) {
            if let (Ok(tag), Ok(value)) = (u64_at(row, 0, endian), u64_at(row, 8, endian)) {
                tags.entry(tag).or_insert(value);
            }
        }
        // DT_RELA/DT_RELASZ, DT_JMPREL/DT_PLTRELSZ, DT_REL/DT_RELSZ.
        for (address, size) in [(7, 8), (23, 2), (17, 18)] {
            if let (Some(&address), Some(&size)) = (tags.get(&address), tags.get(&size))
                && let Some(end) = address.checked_add(size)
            {
                ranges.push(address..end);
            }
        }
        // The dynamic symbol table has no size tag. It ends where the
        // dynamic string table starts when the linker placed that after it.
        if let (Some(&symbols), Some(&strings)) = (tags.get(&6), tags.get(&5))
            && symbols < strings
        {
            ranges.push(symbols..strings);
        }
        ranges
    }

    /// `(slot, addend)` of up to `limit` relative relocations of a
    /// little-endian ELF64 image, and whether more were left unread. A
    /// loader stores `load base + addend` in the slot, and the addresses of
    /// this image assume a load base of zero.
    pub(crate) fn elf_relative_relocations(&self, limit: usize) -> Result<(Vec<(u64, u64)>, bool)> {
        const RELA_BYTES: u64 = 24;
        let mut found = Vec::new();
        if self.info.format != "elf" || !self.elf_metadata.little_endian_elf64 {
            return Ok((found, false));
        }
        let Some((dynamic, endian)) = self.elf_dynamic_bytes()? else {
            return Ok((found, false));
        };
        // R_X86_64_RELATIVE and R_AARCH64_RELATIVE.
        let relative = match self.info.architecture.as_str() {
            "x86_64" => 8,
            "aarch64" => 1027,
            _ => return Ok((found, false)),
        };
        let (mut address, mut size) = (None, None);
        for row in dynamic.chunks_exact(16) {
            match u64_at(row, 0, endian)? {
                7 => address = address.or(Some(u64_at(row, 8, endian)?)),
                8 => size = size.or(Some(u64_at(row, 8, endian)?)),
                _ => {}
            }
        }
        let (Some(address), Some(size)) = (address, size) else {
            return Ok((found, false));
        };
        let rows = size / RELA_BYTES;
        let mut row = 0;
        while row < rows {
            let batch = (rows - row).min(2048);
            let start = address
                .checked_add(row * RELA_BYTES)
                .context("ELF relocation table address overflow")?;
            let bytes = self.read_elf_metadata(start, batch * RELA_BYTES)?;
            for entry in bytes.chunks_exact(RELA_BYTES as usize) {
                if u64_at(entry, 8, endian)? != relative {
                    continue;
                }
                if found.len() == limit {
                    return Ok((found, true));
                }
                found.push((u64_at(entry, 0, endian)?, u64_at(entry, 16, endian)?));
            }
            row += batch;
        }
        Ok((found, false))
    }

    /// GOT slots of an ELF64 image whose dynamic relocation binds a symbol
    /// with a well-known noreturn name. Reads are bounded: at most 65,536
    /// relocations, one symbol row and at most 64 name bytes for each.
    fn elf_noreturn_slots(&self) -> Result<BTreeMap<u64, String>> {
        const RELA_BYTES: u64 = 24;
        const SYMBOL_BYTES: u64 = 24;
        const MAX_RELOCATIONS: u64 = 65_536;
        const MAX_NAME_BYTES: u64 = 64;
        let mut slots = BTreeMap::new();
        if !self.elf_metadata.little_endian_elf64 {
            return Ok(slots);
        }
        let Some((dynamic, endian)) = self.elf_dynamic_bytes()? else {
            return Ok(slots);
        };
        let mut tags = BTreeMap::new();
        for row in dynamic.chunks_exact(16) {
            tags.entry(u64_at(row, 0, endian)?)
                .or_insert(u64_at(row, 8, endian)?);
        }
        let (Some(&symbols), Some(&strings), Some(&strings_size)) =
            (tags.get(&6), tags.get(&5), tags.get(&10))
        else {
            return Ok(slots);
        };
        if tags.get(&11).is_some_and(|size| *size != SYMBOL_BYTES) {
            return Ok(slots);
        }
        // x86-64 GLOB_DAT and JUMP_SLOT; AArch64 GLOB_DAT and JUMP_SLOT.
        let wanted: &[u64] = match self.info.architecture.as_str() {
            "x86_64" => &[6, 7],
            "aarch64" => &[1025, 1026],
            // RISC-V R_RISCV_64 (GOT data) and R_RISCV_JUMP_SLOT.
            crate::riscv::RV64_ARCHITECTURE => &[2, 5],
            _ => return Ok(slots),
        };
        let mut names: BTreeMap<u64, Option<String>> = BTreeMap::new();
        let mut remaining = MAX_RELOCATIONS;
        // DT_JMPREL with DT_PLTRELSZ (when DT_PLTREL says RELA), then DT_RELA.
        let tables = [
            (tags.get(&23), tags.get(&2), tags.get(&20) == Some(&7)),
            (tags.get(&7), tags.get(&8), true),
        ];
        for (address, size, rela) in tables {
            let (Some(&address), Some(&size), true) = (address, size, rela) else {
                continue;
            };
            let rows = (size / RELA_BYTES).min(remaining);
            remaining -= rows;
            let mut row = 0;
            while row < rows {
                let batch = (rows - row).min(2048);
                let Some(start) = address.checked_add(row * RELA_BYTES) else {
                    break;
                };
                let bytes = self.read_elf_metadata(start, batch * RELA_BYTES)?;
                for entry in bytes.chunks_exact(RELA_BYTES as usize) {
                    let slot = u64_at(entry, 0, endian)?;
                    let info = u64_at(entry, 8, endian)?;
                    let symbol = info >> 32;
                    if symbol == 0 || !wanted.contains(&(info & 0xffff_ffff)) {
                        continue;
                    }
                    let name = names.entry(symbol).or_insert_with(|| {
                        let row = symbols.checked_add(symbol.checked_mul(SYMBOL_BYTES)?)?;
                        let offset = u64::from(
                            u32_at(&self.read_elf_metadata(row, 4).ok()?, 0, endian).ok()?,
                        );
                        let length = strings_size.checked_sub(offset)?.min(MAX_NAME_BYTES);
                        let bytes = self
                            .read_elf_metadata(strings.checked_add(offset)?, length)
                            .ok()?;
                        let end = bytes.iter().position(|&byte| byte == 0)?;
                        let name = std::str::from_utf8(&bytes[..end]).ok()?;
                        // A versioned name such as `exit@GLIBC_2.2.5` is not
                        // stored here; the string table holds the bare name.
                        crate::analysis::is_noreturn_name(name, false).then(|| name.to_owned())
                    });
                    if let Some(name) = name {
                        slots.insert(slot, name.clone());
                    }
                }
                row += batch;
            }
        }
        Ok(slots)
    }

    /// Loader-bound import slots of an ELF64 or 64-bit Mach-O image, keyed by
    /// slot address and read once. ELF slots carry a GLOB_DAT or JUMP_SLOT
    /// dynamic relocation that binds a named symbol; Mach-O slots lie in a
    /// symbol pointer section whose indirect symbol table row names the
    /// symbol. An image whose tables cannot be read has no slots here, so
    /// transfers through them stay unresolved.
    pub(crate) fn import_slots(&self) -> &BTreeMap<u64, ImportSlot> {
        self.function_evidence.import_slots.get_or_init(|| {
            match (self.info.format.as_str(), self.info.architecture.as_str()) {
                ("elf", "x86_64" | "aarch64" | crate::riscv::RV64_ARCHITECTURE) => {
                    self.elf_import_slots().unwrap_or_default()
                }
                ("macho", "x86_64" | "aarch64") => {
                    let (slots, stubs) = self.macho_import_slots().unwrap_or_default();
                    let _ = self.function_evidence.macho_stubs.set(stubs);
                    slots
                }
                _ => BTreeMap::new(),
            }
        })
    }

    /// Entries of the Mach-O symbol stub sections (`S_SYMBOL_STUBS`, such
    /// as `__stubs` and `__auth_stubs`) whose indirect symbol table row
    /// names an undefined symbol: `(stub address, file offset of the row)`.
    /// Each entry is linker-generated code that jumps to that import.
    pub(crate) fn macho_symbol_stubs(&self) -> &[(u64, u64)] {
        let _ = self.import_slots();
        self.function_evidence
            .macho_stubs
            .get()
            .map_or(&[], Vec::as_slice)
    }

    /// A checked stack-protector failure import reached by a direct call in a
    /// transient thin Intel Mach-O preview.
    pub(crate) fn macho_stack_failure_stubs(&self, targets: &[u64]) -> Vec<(u64, &'static str)> {
        self.checked_macho_stack_failure_stubs(targets)
            .into_iter()
            .map(|(address, _)| (address, "___stack_chk_fail"))
            .collect()
    }

    /// Stub targets and their corroborated slots from one verified capture.
    pub(crate) fn macho_early_stack_failure_slots(&self) -> &BTreeMap<u64, u64> {
        self.function_evidence
            .macho_early_stack_failure_slots
            .get_or_init(|| {
                if !self.has_owned_snapshot()
                    || self.info.format != "macho"
                    || self.info.architecture != "x86_64"
                    || self.macho_preview_chained_executable() != Some(true)
                {
                    return BTreeMap::new();
                }
                let Some(linkage) = self.checked_macho_preview_linkage() else {
                    return BTreeMap::new();
                };
                let Some(text) = linkage.early_text.as_ref() else {
                    return BTreeMap::new();
                };
                let stubs = &linkage.stub;
                let count = (stubs.mapping.vm.end - stubs.mapping.vm.start) / stubs.stride;
                if count > MAX_MACHO_EARLY_STACK_FAILURE_STUBS {
                    return BTreeMap::new();
                }
                let Some(table) = self.checked_macho_preview_fixups() else {
                    return BTreeMap::new();
                };
                if table.status != crate::macho_fixups::FixupStatus::Complete
                    || table.overlapping(text.clone()).next().is_some()
                {
                    return BTreeMap::new();
                }
                let targets: Vec<_> = (stubs.mapping.vm.start..stubs.mapping.vm.end)
                    .step_by(stubs.stride as usize)
                    .collect();
                self.checked_macho_stack_failure_stubs(&targets)
                    .into_iter()
                    .collect()
            })
    }

    fn checked_macho_stack_failure_stubs(&self, targets: &[u64]) -> Vec<(u64, u64)> {
        use crate::macho_fixups::{FixupSource, FixupStatus, FixupTarget, format};
        const NAME: &str = "___stack_chk_fail";
        const LIBRARY: &str = "/usr/lib/libSystem.B.dylib";
        if targets.is_empty()
            || self.info.format != "macho"
            || self.info.architecture != "x86_64"
            || self.info.encryption.is_some()
            || self.macho_slice.is_some()
            || self.fileset_header.is_some()
            || self.dyld.is_some()
        {
            return Vec::new();
        }
        let Some(linkage) = self.checked_macho_preview_linkage() else {
            return Vec::new();
        };
        targets
            .iter()
            .filter_map(|&target| {
                let (stub_offset, stub_row) = linkage.stub.entry(target)?;
                let code = self.read_code_evidence(target, 6).ok()?;
                if code.source_index != 0 || code.file_offset != stub_offset {
                    return None;
                }
                let [0xff, 0x25, displacement @ ..] = code.bytes.as_slice() else {
                    return None;
                };
                let displacement = i32::from_le_bytes(displacement.try_into().ok()?);
                let stub_end = target.checked_add(6)?;
                let slot = stub_end.checked_add_signed(i64::from(displacement))?;
                let (slot_offset, slot_row) = linkage.got.entry(slot)?;
                let indirect = self.import_slots().get(&slot)?;
                if indirect.name.as_ref()?.0 != NAME
                    || *indirect.library.as_ref()?.0 != *LIBRARY
                    || indirect.slot_file_offset != slot_offset
                    || indirect.binding_file_offset != slot_row
                {
                    return None;
                }
                let mut stub_index = [0; 4];
                let mut slot_index = [0; 4];
                self.read_source(0, stub_row, &mut stub_index).ok()?;
                self.read_source(0, slot_row, &mut slot_index).ok()?;
                if stub_index != slot_index {
                    return None;
                }

                // Indirect rows corroborate the stub declaration. The
                // actual loader binding decides what the GOT slot contains.
                let table = self.checked_macho_preview_fixups()?;
                let fixup = table.at(slot)?;
                let FixupTarget::Bind { import, addend: 0 } = fixup.target else {
                    return None;
                };
                let binding = table.import(import)?;
                if table.status != FixupStatus::Complete
                    || table.source != Some(FixupSource::ChainedFixups)
                    || fixup.width != 8
                    || fixup.format != format::PTR_64_OFFSET
                    || fixup.auth.is_some()
                    || table.overlapping(slot..slot.checked_add(8)?).count() != 1
                    || table.overlapping(target..stub_end).next().is_some()
                    || binding.name.as_deref() != Some(NAME)
                    || binding.library.as_deref() != Some(LIBRARY)
                    || binding.weak
                    || binding.addend != 0
                    || !table.is_regular_library_load(binding.library_ordinal)
                {
                    return None;
                }
                let mut pointer = [0; 8];
                self.read_source(0, slot_offset, &mut pointer).ok()?;
                let pointer = u64::from_le_bytes(pointer);
                // The original word independently corroborates the slot's
                // bind, zero addend and reserved bits (bits 24 through 50).
                (pointer & ((1 << 63) | ((1 << 51) - 1)) == ((1 << 63) | u64::from(import)))
                    .then_some((target, slot))
            })
            .collect()
    }

    fn elf_file_offset(&self, address: u64, size: u64) -> Option<u64> {
        let mut offsets = self
            .info
            .segments
            .iter()
            .filter_map(|segment| segment_file_offset(segment, address, size));
        let first = offsets.next()?;
        offsets.all(|offset| offset == first).then_some(first)
    }

    fn checked_macho_preview_linkage(&self) -> Option<&MachoPreviewLinkage> {
        self.function_evidence
            .macho_preview_linkage
            .get_or_init(|| {
                let file = self.file.lock().ok()?;
                let cache = object::read::ReadCache::new(file.try_clone().ok()?);
                let data = BoundedObjectRead::new(&cache, None);
                macho_preview_linkage(&data, &self.info.segments).ok()?
            })
            .as_ref()
    }

    fn checked_macho_preview_fixups(&self) -> Option<&crate::macho_fixups::FixupTable> {
        self.function_evidence
            .macho_preview_fixups
            .get_or_init(|| {
                let len = self.source_size(0).ok()?;
                let read = |offset, bytes: &mut [u8]| self.read_source(0, offset, bytes);
                Some(crate::macho_fixups::decode_with_read_budget(
                    &read,
                    len,
                    MAX_MACHO_PREVIEW_LINKAGE_BYTES,
                ))
            })
            .as_ref()
    }

    /// A contiguous run of unambiguous ELF64 x86-64 JUMP_SLOT bindings.
    /// The ordinary import lookup keeps the first row as before. The
    /// forwarding proof additionally requires a complete relocation scan.
    pub(crate) fn checked_plt_slots(&self) -> Option<Range<u64>> {
        let _ = self.import_slots();
        self.function_evidence.checked_plt_slots.get().cloned()
    }

    fn elf_import_slots(&self) -> Result<BTreeMap<u64, ImportSlot>> {
        const RELA_BYTES: u64 = 24;
        const SYMBOL_BYTES: u64 = 24;
        const MAX_RELOCATIONS: u64 = 262_144;
        const MAX_NAME_BYTES: u64 = 256;
        let mut slots = BTreeMap::new();
        if !self.elf_metadata.little_endian_elf64 {
            return Ok(slots);
        }
        let Some((dynamic, endian)) = self.elf_dynamic_bytes()? else {
            return Ok(slots);
        };
        let mut verified = self.info.architecture == "x86_64";
        let mut terminated = false;
        let mut tags = BTreeMap::new();
        let mut rows = BTreeMap::new();
        for (index, row) in dynamic.chunks_exact(16).enumerate() {
            let tag = u64_at(row, 0, endian)?;
            if tag == 0 {
                terminated = true;
                break;
            }
            if matches!(tag, 2 | 3 | 5..=11 | 20 | 23) && tags.contains_key(&tag) {
                verified = false;
            }
            tags.entry(tag).or_insert(u64_at(row, 8, endian)?);
            rows.entry(tag).or_insert(index as u64 * 16);
        }
        let (Some(&symbols), Some(&strings), Some(&strings_size)) =
            (tags.get(&6), tags.get(&5), tags.get(&10))
        else {
            return Ok(slots);
        };
        if tags.get(&11).is_some_and(|size| *size != SYMBOL_BYTES) {
            return Ok(slots);
        }
        // x86-64 GLOB_DAT and JUMP_SLOT; AArch64 GLOB_DAT and JUMP_SLOT.
        let wanted: &[u64] = match self.info.architecture.as_str() {
            "x86_64" => &[6, 7],
            "aarch64" => &[1025, 1026],
            // RISC-V R_RISCV_64 (GOT data) and R_RISCV_JUMP_SLOT.
            crate::riscv::RV64_ARCHITECTURE => &[2, 5],
            _ => return Ok(slots),
        };
        type Named = Option<(String, u64, u64)>;
        let mut names: BTreeMap<u64, Named> = BTreeMap::new();
        let mut remaining = MAX_RELOCATIONS;
        // DT_REL, packed relocations and slots rewritten by another
        // relocation cannot corroborate a unique binding.
        verified &= terminated
            && tags.get(&11) == Some(&SYMBOL_BYTES)
            && tags.get(&20) == Some(&7)
            && tags.contains_key(&7) == tags.contains_key(&8)
            && (!tags.contains_key(&7) || tags.get(&9) == Some(&RELA_BYTES))
            && !tags.keys().any(|t| {
                matches!(
                    *t,
                    17..=19 | 35..=37 | 0x6000_000f..=0x6000_0012 | 0x6fff_e000..=0x6fff_e003
                )
            });
        let mut jump_slots: Option<Range<u64>> = None;
        // DT_JMPREL with DT_PLTRELSZ (when DT_PLTREL says RELA), then DT_RELA.
        let tables = [
            (tags.get(&23), tags.get(&2), tags.get(&20) == Some(&7)),
            (tags.get(&7), tags.get(&8), true),
        ];
        for (table, (address, size, rela)) in tables.into_iter().enumerate() {
            let (Some(&address), Some(&size), true) = (address, size, rela) else {
                continue;
            };
            let rows = (size / RELA_BYTES).min(remaining);
            verified &= rows * RELA_BYTES == size && address.checked_add(size).is_some();
            remaining -= rows;
            let mut row = 0;
            while row < rows {
                let batch = (rows - row).min(2048);
                let Some(start) = address.checked_add(row * RELA_BYTES) else {
                    break;
                };
                let bytes = self.read_elf_metadata(start, batch * RELA_BYTES)?;
                for (index, entry) in bytes.chunks_exact(RELA_BYTES as usize).enumerate() {
                    let slot = u64_at(entry, 0, endian)?;
                    let info = u64_at(entry, 8, endian)?;
                    let symbol = info >> 32;
                    if verified {
                        let end = slot.checked_add(8);
                        verified = slot.is_multiple_of(8) && end.is_some();
                        if table == 0 {
                            verified &= info as u32 == 7
                                && symbol != 0
                                && entry[16..] == [0; 8]
                                && jump_slots.as_ref().is_none_or(|range| range.end == slot);
                            if verified {
                                jump_slots.get_or_insert(slot..slot).end = slot + 8;
                            }
                        } else {
                            // R_X86_64_64, GLOB_DAT and RELATIVE write one word.
                            verified &= matches!(info as u32, 1 | 6 | 8)
                                && jump_slots
                                    .as_ref()
                                    .is_some_and(|range| !range.contains(&slot));
                        }
                    }
                    if symbol == 0 || !wanted.contains(&(info & 0xffff_ffff)) {
                        continue;
                    }
                    let named = names.entry(symbol).or_insert_with(|| {
                        let row = symbols.checked_add(symbol.checked_mul(SYMBOL_BYTES)?)?;
                        let symbol_file_offset = self.elf_file_offset(row, SYMBOL_BYTES)?;
                        let offset = u64::from(
                            u32_at(&self.read_elf_metadata(row, 4).ok()?, 0, endian).ok()?,
                        );
                        let length = strings_size.checked_sub(offset)?.min(MAX_NAME_BYTES);
                        let name_address = strings.checked_add(offset)?;
                        let bytes = self.read_elf_metadata(name_address, length).ok()?;
                        let end = bytes.iter().position(|&byte| byte == 0)?;
                        let name = std::str::from_utf8(&bytes[..end]).ok()?;
                        if name.is_empty() || name.chars().any(char::is_control) {
                            return None;
                        }
                        let name_file_offset = self.elf_file_offset(name_address, end as u64)?;
                        Some((name.to_owned(), name_file_offset, symbol_file_offset))
                    });
                    let Some((name, name_file_offset, symbol_file_offset)) = named.clone() else {
                        continue;
                    };
                    let relocation = start + index as u64 * RELA_BYTES;
                    let (Some(slot_file_offset), Some(binding_file_offset)) = (
                        self.elf_file_offset(slot, 8),
                        self.elf_file_offset(relocation, RELA_BYTES),
                    ) else {
                        continue;
                    };
                    slots.entry(slot).or_insert(ImportSlot {
                        name: Some((name, name_file_offset)),
                        slot_file_offset,
                        binding_file_offset,
                        symbol_file_offset: Some(symbol_file_offset),
                        library: None,
                    });
                }
                row += batch;
            }
        }
        // The x86-64 psABI reserves GOT[2] (DT_PLTGOT + 16) for the address
        // of the dynamic linker's lazy-binding entry, which the PLT header
        // jumps through. No relocation names it; the slot is recorded
        // without a name when lazy PLT relocations exist.
        if self.info.architecture == "x86_64"
            && tags.contains_key(&23)
            && let (Some(&got), Some(&row)) = (tags.get(&3), rows.get(&3))
            && let Some(slot) = got.checked_add(16)
            && let Some(slot_file_offset) = self.elf_file_offset(slot, 8)
            && let Some(region) = self.elf_metadata.dynamic_regions.first()
        {
            slots.entry(slot).or_insert(ImportSlot {
                name: None,
                slot_file_offset,
                binding_file_offset: region.offset + row,
                symbol_file_offset: None,
                library: None,
            });
        }
        if verified && let Some(range) = jump_slots
            // The first three GOT words belong to the loader.
            && tags.get(&3).is_none_or(|&got| got.checked_add(24).is_some_and(|end| {
                range.end <= got || end <= range.start
            }))
        {
            let _ = self.function_evidence.checked_plt_slots.set(range);
        }
        Ok(slots)
    }

    /// The import slots of an ELF image whose relocation names a dynamic
    /// symbol that the same object defines: see [`ElfSlotDefinition`]. Such
    /// a slot belongs to a call the object makes to its own export through
    /// the PLT. Read once from the slots of [`Image::import_slots`] and the
    /// symbol row each names.
    pub(crate) fn elf_slot_definitions(&self) -> &BTreeMap<u64, ElfSlotDefinition> {
        const SYMBOL_BYTES: usize = 24;
        const STT_FUNC: u8 = 2;
        const STT_GNU_IFUNC: u8 = 10;
        self.function_evidence.elf_slot_definitions.get_or_init(|| {
            let mut found = BTreeMap::new();
            if self.info.format != "elf" || !self.elf_metadata.little_endian_elf64 {
                return found;
            }
            for (&slot, bound) in self.import_slots() {
                let (Some((name, _)), Some(symbol)) =
                    (bound.name.as_ref(), bound.symbol_file_offset)
                else {
                    continue;
                };
                let mut row = [0_u8; SYMBOL_BYTES];
                if self.read_source(0, symbol, &mut row).is_err() {
                    continue;
                }
                let kind = row[4] & 0xf;
                let section = u16::from_le_bytes([row[6], row[7]]);
                let address = u64::from_le_bytes(row[8..16].try_into().expect("eight bytes"));
                if section == 0
                    || !matches!(kind, STT_FUNC | STT_GNU_IFUNC)
                    || address == 0
                    || !self.is_executable_address(address)
                {
                    continue;
                }
                found.insert(
                    slot,
                    ElfSlotDefinition {
                        name: name.clone(),
                        address,
                        // STV_DEFAULT: another object's definition of the
                        // symbol may come first at run time.
                        interposable: row[5] & 3 == 0,
                    },
                );
            }
            found
        })
    }

    fn macho_import_slots(&self) -> Result<(BTreeMap<u64, ImportSlot>, Vec<(u64, u64)>)> {
        if self.fileset_header.is_some() || self.dyld.is_some() {
            return Ok((BTreeMap::new(), Vec::new()));
        }
        let file = self
            .file
            .lock()
            .map_err(|_| anyhow!("file lock poisoned"))?;
        let cache = object::read::ReadCache::new(file.try_clone()?);
        let bounded = BoundedObjectRead::new(&cache, self.macho_slice.as_ref());
        macho_import_slots(
            &bounded,
            &self.info.segments,
            self.info.encryption.is_none(),
        )
    }

    /// Read linked ELF function symbols lazily. Names and sizes are declarations
    /// from the image. The section and LOAD mapping must agree before a symbol
    /// can seed traversal.
    pub(crate) fn function_symbols(&self, limit: usize) -> Result<FunctionSymbols> {
        self.elf_function_symbols(limit, None)
    }

    /// The executable addresses a table the loader reads exports to other
    /// modules, sorted: an ELF image's defined dynamic symbols of global or
    /// weak binding and default or protected visibility, and a PE image's
    /// export directory rows that are not forwarders. Other modules may call
    /// a function at such an address, so the image's own call sites are not
    /// all of its callers. At most `limit` are read; `None` when the tables
    /// cannot be read whole within it (no answer is better than one that
    /// missed an export). Any other format has none.
    pub(crate) fn exported_entries(&self, limit: usize) -> Option<Vec<u64>> {
        let mut found = match self.info.format.as_str() {
            "elf" => self.elf_exported_entries(limit)?,
            "pe" => {
                let (image_base, page) = self.pe_discovery_exports(limit).ok()?;
                if page.status != "complete" || page.next_offset.is_some() {
                    return None;
                }
                page.records
                    .iter()
                    .filter_map(|export| image_base.checked_add(u64::from(export.target_rva)))
                    .collect()
            }
            _ => Vec::new(),
        };
        found.retain(|&address| self.is_executable_address(address));
        found.sort_unstable();
        found.dedup();
        Some(found)
    }

    fn elf_exported_entries(&self, limit: usize) -> Option<Vec<u64>> {
        let file = self.file.lock().ok()?;
        let cache = object::read::ReadCache::new(file.try_clone().ok()?);
        let bounded = BoundedObjectRead::new(&cache, None);
        let object = object::File::parse(&bounded).ok()?;
        let mut found = Vec::new();
        for symbol in object.dynamic_symbols() {
            if !symbol.is_definition()
                || symbol.is_local()
                || symbol.scope() != object::SymbolScope::Dynamic
                || symbol.address() == 0
            {
                continue;
            }
            if found.len() == limit {
                return None;
            }
            let address = if self.elf_metadata.arm32 {
                symbol.address() & !1
            } else {
                symbol.address()
            };
            found.push(address);
        }
        (!bounded.budget_refused()).then_some(found)
    }

    pub(crate) fn elf_entry_symbol(&self, entry: u64) -> Result<Option<FunctionSymbol>> {
        Ok(self
            .elf_function_symbols(1, Some(entry))?
            .entries
            .remove(&entry))
    }

    fn elf_function_symbols(&self, limit: usize, target: Option<u64>) -> Result<FunctionSymbols> {
        const MAX_SECTIONS: usize = 16_384;
        const MAX_SYMBOL_ROWS: usize = 250_000;
        const MAX_NAME_BYTES: usize = 256;
        let mut result = FunctionSymbols::default();
        if !self.elf_metadata.linked_sections || limit == 0 {
            return Ok(result);
        }
        let file = self
            .file
            .lock()
            .map_err(|_| anyhow!("file lock poisoned"))?;
        let cache = object::read::ReadCache::new(file.try_clone()?);
        let bounded = BoundedObjectRead::new(&cache, None);
        let object = object::File::parse(&bounded).map_err(|error| {
            if bounded.budget_refused() {
                // The parser reads each section, symbol and string table
                // whole. A refused read is a limit of this reader, not a
                // defect of the image, and it withholds every symbol name.
                anyhow!(
                    "ELF section, symbol or string table exceeds the metadata read budget \
                     (8 MiB per table, 64 MiB and 65,536 reads per image), so no symbol \
                     names or symbol addresses were read: {error}"
                )
            } else {
                anyhow!(error).context("reading linked ELF sections and symbol tables")
            }
        })?;
        let mut go = GoSections::default();
        let executable_sections = elf_executable_sections(
            &object,
            &self.info.segments,
            MAX_SECTIONS,
            target.is_none().then_some(&mut go),
        )?;
        let mut unread_names = 0_usize;

        let rows = object
            .symbols()
            .map(|symbol| (false, symbol))
            .chain(object.dynamic_symbols().map(|symbol| (true, symbol)));
        for (row, (dynamic, symbol)) in rows.enumerate() {
            if row == MAX_SYMBOL_ROWS {
                result.truncated = true;
                break;
            }
            if symbol.kind() != SymbolKind::Text {
                continue;
            }
            // ELFv1: a function symbol names its descriptor in `.opd`; the
            // descriptor's first doubleword is the code address. (Only
            // big-endian 64-bit PowerPC images have an `.opd`.)
            let descriptor_code = if self.info.architecture == crate::power::PPC64_ARCHITECTURE {
                symbol.section_index().and_then(|index| {
                    if executable_sections.contains_key(&index.0) {
                        return None;
                    }
                    let section = object.section_by_index(index).ok()?;
                    if section.name_bytes().ok()? != b".opd" {
                        return None;
                    }
                    let bytes = section.data_range(symbol.address(), 8).ok()??;
                    let code = u64::from_be_bytes(bytes.try_into().ok()?);
                    executable_sections
                        .iter()
                        .find(|(_, (start, end))| (*start..*end).contains(&code))
                        .map(|(&section, _)| (section, code))
                })
            } else {
                None
            };
            let Some((section_start, section_end)) = descriptor_code
                .map(|(section, _)| section)
                .or_else(|| symbol.section_index().map(|index| index.0))
                .and_then(|index| executable_sections.get(&index))
            else {
                continue;
            };
            let address = if let Some((_, code)) = descriptor_code {
                code
            } else if self.elf_metadata.arm32 {
                symbol.address() & !1
            } else {
                symbol.address()
            };
            if target.is_some_and(|target| address != target) {
                continue;
            }
            // A descriptor's size is the descriptor's, not the code's.
            let size = if descriptor_code.is_some() {
                0
            } else {
                symbol.size()
            };
            if address < *section_start
                || address
                    .checked_add(size.max(1))
                    .is_none_or(|end| end > *section_end)
            {
                result.invalid_extent = true;
                continue;
            }
            if result.entries.contains_key(&address) {
                continue;
            }
            if result.entries.len() == limit {
                result.truncated = true;
                break;
            }
            let name = symbol.name_bytes().ok();
            if name.is_none() {
                unread_names += 1;
            }
            if self.elf_metadata.arm32
                && name.is_some_and(|name| arm32_mapping_symbol(name).is_some())
            {
                continue;
            }
            let name = name
                .and_then(|name| std::str::from_utf8(name).ok())
                .filter(|name| {
                    !name.is_empty()
                        && name.len() <= MAX_NAME_BYTES
                        && !name.chars().any(char::is_control)
                });
            result.entries.insert(
                address,
                FunctionSymbol {
                    address,
                    size: (size != 0).then_some(size),
                    name: name.map(str::to_owned),
                    dynamic,
                },
            );
            if target.is_some() {
                break;
            }
        }
        if target.is_none() {
            let go_pointer_bytes = if object.is_64() { 8 } else { 4 };
            go.attach(&mut result, &bounded, limit, go_pointer_bytes, |text| {
                elf_go_runtime_text(&object, &executable_sections, text)
            });
        }
        if unread_names != 0 && target.is_none() {
            // The symbols keep their observed addresses, but their names were
            // never read. Report that instead of presenting them as unnamed.
            let cause = if bounded.budget_refused() {
                "the metadata read budget was exhausted"
            } else {
                "their string table offsets are invalid"
            };
            let diagnostic = format!(
                "ELF symbol names are partial: {unread_names} function symbol name(s) were not read because {cause}"
            );
            result.go_warning = Some(match result.go_warning.take() {
                Some(existing) => format!("{diagnostic}; {existing}"),
                None => diagnostic,
            });
        }
        Ok(result)
    }

    /// The string cursor proof reads eight-byte pointers. EM_X86_64 alone
    /// also covers x32, which uses four-byte pointers in an ELF32 image.
    pub(crate) fn x86_64_string_slot_layout(&self) -> bool {
        self.info.format == "elf"
            && self.info.architecture == "x86_64"
            && self.elf_metadata.little_endian_elf64
    }

    /// The single file-backed code section for the ELF i386 incoming-word
    /// layer. The image reader checks EM_386, ELF32 little endian and LOAD
    /// extents. A linked header and OSABI narrow the scope, without inferring
    /// the operating system or a calling convention. Check the relevant
    /// headers and relocation tables once when building the callee table.
    pub(crate) fn elf_i386_stack_text(&self) -> Option<Range<u64>> {
        use object::read::elf::{FileHeader, ProgramHeader, SectionHeader};

        if self.info.format != "elf"
            || self.info.architecture != "i386"
            || !self.elf_metadata.linked_sections
            || !matches!(self.elf_metadata.os_abi, 0 | 3)
            || !self.open_warnings.is_empty()
            // The caller checks the sorted unwind starts as well. Bound
            // both the rows read and their per-row LOAD mapping checks.
            || self.elf_metadata.unwind_headers.iter().any(|header| {
                header.size > 512 * 1024 || self.info.segments.len() > 64
            })
            || !matches!(
                self.go_call_index.get_or_init(|| self.open_go_call_index()),
                Ok(None)
            )
        {
            return None;
        }
        let file = self.file.lock().ok()?;
        let cache = object::read::ReadCache::new(file.try_clone().ok()?);
        let data = BoundedObjectRead::new(&cache, None);
        let header = elf::FileHeader32::<object::LittleEndian>::parse(&data).ok()?;
        let endian = header.endian().ok()?;
        let sections = header.sections(endian, &data).ok()?;
        if sections.len() > 16_384
            || header.e_version(endian) != 1
            || header.e_ehsize(endian) != 52
            || header.e_phentsize(endian) != 32
        {
            return None;
        }
        let mut remaining = 1usize << 20;
        let mut text = None;
        for (index, section) in sections.enumerate().skip(1) {
            let name = sections.section_name(endian, section).ok()?;
            remaining = remaining.checked_sub(name.len())?;
            if name == b".text" {
                if text.is_some()
                    || section.sh_type(endian) != elf::SHT_PROGBITS
                    || section.sh_flags(endian) != (elf::SHF_ALLOC | elf::SHF_EXECINSTR)
                {
                    return None;
                }
                let (offset, size) = section.file_range(endian)?;
                let start = u64::from(section.sh_addr(endian));
                text = Some((index, offset, start..start.checked_add(size)?));
            } else if name.is_empty()
                || GoSectionKind::elf(Some(name)).is_some()
                || matches!(name, b".note.go.buildid" | b".gosymtab" | b".noptrbss")
            {
                return None;
            }
        }
        let (index, offset, text) = text?;
        let overlaps = |start: u64, size: u64| {
            size != 0 && start < text.end && start.saturating_add(size) > text.start
        };
        if text.is_empty()
            || sections.enumerate().any(|(other, section)| {
                other != index
                    && section.sh_flags(endian).contains(elf::SHF_ALLOC)
                    && overlaps(
                        section.sh_addr(endian).into(),
                        section.sh_size(endian).into(),
                    )
            })
        {
            return None;
        }
        // Import slots alone miss local and relative relocations. Inspect
        // the allocated tables and explicit text-relocation declarations,
        // without following loader pointers or simulating the loader.
        let mut budget = 1u64 << 20;
        let mut check = |kind, (offset, size): (u64, u64), stride: u32| {
            budget = budget.checked_sub(size)?;
            if stride == 0 || !size.is_multiple_of(u64::from(stride)) {
                return None;
            }
            let bytes = (&data).read_bytes_at(offset, size).ok()?;
            let mut next = None;
            for row in bytes.chunks_exact(stride as usize) {
                let word = u64::from(u32_at(row, 0, 1).ok()?);
                if kind == elf::SHT_DYNAMIC {
                    match elf::DynamicTag(word as i64) {
                        elf::DT_NULL => return Some(()),
                        elf::DT_TEXTREL
                        | elf::DT_ANDROID_REL
                        | elf::DT_ANDROID_RELA
                        | elf::DT_ANDROID_RELR => return None,
                        elf::DT_FLAGS
                            if u64::from(u32_at(row, 4, 1).ok()?) & elf::DF_TEXTREL.0 != 0 =>
                        {
                            return None;
                        }
                        _ => continue,
                    }
                }
                // A RELR bitmap covers the following 31 words. Veto a
                // whole intersecting span even when some bits are clear.
                let (start, extent) = match kind {
                    elf::SHT_RELR if word & 1 != 0 => (next?, 31 * 4),
                    elf::SHT_RELR => (word, 4),
                    // A copy relocation has the symbol's size. Other
                    // writes include two-word TLS descriptors.
                    _ if row[4] == elf::R_386_COPY.0 as u8 && word < text.end => return None,
                    _ => (word, 8),
                };
                if overlaps(start, extent) || start + extent > 1 << 32 {
                    return None;
                }
                next = Some(start + extent);
            }
            (kind != elf::SHT_DYNAMIC).then_some(())
        };
        for program in header.program_headers(endian, &data).ok()? {
            if program.p_type(endian) == elf::PT_DYNAMIC {
                check(elf::SHT_DYNAMIC, program.file_range(endian), 8)?;
            }
        }
        for section in sections.iter() {
            if !section.sh_flags(endian).contains(elf::SHF_ALLOC) {
                continue;
            }
            let kind = section.sh_type(endian);
            let stride = match kind {
                elf::SHT_REL | elf::SHT_DYNAMIC => 8,
                elf::SHT_RELA => 12,
                elf::SHT_RELR => 4,
                elf::SHT_ANDROID_REL
                | elf::SHT_ANDROID_RELA
                | elf::SHT_ANDROID_RELR
                | elf::SHT_CREL => return None,
                _ => continue,
            };
            if section.sh_entsize(endian) != stride {
                return None;
            }
            check(kind, section.file_range(endian)?, stride)?;
        }
        let mut loads = self
            .info
            .segments
            .iter()
            .filter(|s| overlaps(s.address, s.memory_size));
        let load = loads.next()?;
        let delta = text.start.checked_sub(load.address)?;
        (loads.next().is_none()
            && load.readable
            && load.executable
            && !load.writable
            && text.end - load.address <= load.file_size
            && load.file_offset.checked_add(delta)? == offset)
            .then_some(text)
    }

    /// Only the ARM argument layers use this test. Old profiles keep
    /// their symbol discovery and byte-order decisions.
    pub(crate) fn arm_call_layout(&self) -> bool {
        *self.function_evidence.arm_call_layout.get_or_init(|| {
            match (self.info.architecture.as_str(), self.info.format.as_str()) {
                ("arm", "elf") => {
                    self.is_arm32_elf() && matches!(self.arm32_go_sections(), Ok(false))
                }
                (arch, "elf") if crate::aarch64::is_aarch64(arch) => {
                    self.elf_metadata.little_endian_elf64
                }
                (arch, "macho") if crate::aarch64::is_aarch64(arch) => {
                    // Selected slices, fileset and dyld views check their
                    // headers when opened. Check a thin file as well.
                    let mut magic = [0; 4];
                    self.macho_slice.is_some()
                        || self.fileset_header.is_some()
                        || self.dyld.is_some()
                        || self.read_source(0, 0, &mut magic).is_ok()
                            && magic == macho::MH_MAGIC_64.to_le_bytes()
                }
                _ => false,
            }
        })
    }

    /// The ordinary Go index does not parse ARM32. A named section is
    /// enough to decline AAPCS inference without trusting its contents.
    fn arm32_go_sections(&self) -> Result<bool> {
        if !self.elf_metadata.linked_sections {
            return Ok(false);
        }
        // File clones can share the position used for seek + read.
        // Serialize the entire parse with other readers of this handle.
        let file = self
            .file
            .lock()
            .map_err(|_| anyhow!("file lock poisoned"))?;
        let cache = object::read::ReadCache::new(file.try_clone()?);
        let bounded = BoundedObjectRead::new(&cache, None);
        let object = object::read::elf::ElfFile32::<object::LittleEndian, _>::parse(&bounded)?;
        ensure!(
            object.elf_section_table().len() <= 16_384,
            "too many ELF sections"
        );
        // Different sections can point into the same long string. Bound
        // name comparisons independently of the reader's byte budget.
        let mut remaining = 1usize << 20;
        for section in object.sections() {
            let name = section.name_bytes()?;
            remaining = remaining
                .checked_sub(name.len())
                .context("ARM ELF section names exceed the scan limit")?;
            if matches!(
                GoSectionKind::elf(Some(name)),
                Some(GoSectionKind::Table | GoSectionKind::BuildInfo | GoSectionKind::Module)
            ) || name == b".note.go.buildid"
            {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Read an inline ARM32 dispatch table under a fixed ELF load map.
    /// The ELF64 dynamic relocation rules do not establish this for ELF32.
    pub(crate) fn read_static_arm32_dispatch(&self, address: u64, buffer: &mut [u8]) -> Option<()> {
        if !self.elf_metadata.arm32_static_executable
            || !(1..=MAX_STATIC_TABLE_BYTES).contains(&buffer.len())
        {
            return None;
        }
        let size = buffer.len() as u64;
        let end = address.checked_add(size)?;
        let mut overlaps = self.info.segments.iter().filter(|segment| {
            address.max(segment.address)
                < end.min(segment.address.saturating_add(segment.memory_size))
        });
        let segment = overlaps.next()?;
        if !segment.readable || !segment.executable || segment.writable || overlaps.next().is_some()
        {
            return None;
        }
        let offset = segment_file_offset(segment, address, size)?;
        self.read_source(0, offset, buffer).ok()
    }

    /// A linked ARM32 ELF executable (`ET_EXEC`): one whose addresses are
    /// fixed and that no other image calls into.
    pub(crate) fn is_arm32_static_executable(&self) -> bool {
        self.elf_metadata.arm32_static_executable
    }

    pub(crate) fn is_arm32_elf(&self) -> bool {
        self.elf_metadata.arm32
    }

    /// v197 sweep discovery only. The mode index verifies the section's
    /// extent and file backing. Additionally require a stripped, fixed
    /// image, a unique immutable .text and no metadata overlay there.
    pub(crate) fn arm32_thumb_call_text(&self) -> Option<(u64, Range<usize>, Arc<[u8]>)> {
        use object::read::elf::{FileHeader, ProgramHeader, SectionHeader};

        if !self.elf_metadata.arm32_static_executable
            || !self.elf_metadata.linked_sections
            || !self.elf_metadata.unwind_headers.is_empty()
            || !self.open_warnings.is_empty()
            || self.arm32_entry_mode() != Some(ArmMode::Thumb)
            || self.arm32_elf_core_mode(self.info.entry?) != Some(ArmMode::Thumb)
        {
            return None;
        }
        let file = self.file.lock().ok()?;
        let cache = object::read::ReadCache::new(file.try_clone().ok()?);
        let data = BoundedObjectRead::new(&cache, None);
        let header = elf::FileHeader32::<object::LittleEndian>::parse(&data).ok()?;
        let endian = header.endian().ok()?;
        if header.e_version(endian) != 1
            || header.e_ehsize(endian) != 52
            || header.e_phentsize(endian) != 32
            || header.e_shentsize(endian) != 40
            || !(1..=16_384).contains(&header.e_shnum(endian))
        {
            return None;
        }
        let sections = header.sections(endian, &data).ok()?;
        let mut remaining = 1usize << 20;
        let mut found = None;
        for (index, section) in sections.enumerate().skip(1) {
            if section.sh_type(endian) == elf::SHT_ARM_ATTRIBUTES {
                let (offset, size) = section.file_range(endian)?;
                let attributes = (&data).read_bytes_at(offset, size).ok()?;
                // The new pass recognizes Thumb-2 frames. Thumb-1 and
                // values requiring further architecture inference abstain.
                if parse_arm32_attributes(attributes, true)?.thumb_isa_use != 2 {
                    return None;
                }
            }
            if matches!(
                section.sh_type(endian),
                elf::SHT_SYMTAB
                    | elf::SHT_DYNSYM
                    | elf::SHT_DYNAMIC
                    | elf::SHT_REL
                    | elf::SHT_RELA
                    | elf::SHT_RELR
                    | elf::SHT_ANDROID_REL
                    | elf::SHT_ANDROID_RELA
                    | elf::SHT_ANDROID_RELR
                    | elf::SHT_CREL
            ) {
                return None;
            }
            let name = sections.section_name(endian, section).ok()?;
            remaining = remaining.checked_sub(name.len())?;
            if name == b".text" {
                if found.is_some()
                    || section.sh_type(endian) != elf::SHT_PROGBITS
                    || section.sh_flags(endian) != (elf::SHF_ALLOC | elf::SHF_EXECINSTR)
                {
                    return None;
                }
                let (offset, size) = section.file_range(endian)?;
                let start = u64::from(section.sh_addr(endian));
                found = Some((index, offset, start..start.checked_add(size)?));
            } else if GoSectionKind::elf(Some(name)).is_some() {
                return None;
            }
        }
        let (index, offset, text) = found?;
        let size = text.end - text.start;
        let bytes = offset..offset.checked_add(size)?;
        if size < 2
            || text.start % 2 != 0
            || self.arm32_code_section(text.start)? != text
            || offset < 52
            || ranges_overlap(
                bytes.clone(),
                header.e_phoff(endian).into(),
                u64::from(header.e_phnum(endian)) * 32,
            )
            || ranges_overlap(
                bytes.clone(),
                header.e_shoff(endian).into(),
                u64::from(header.e_shnum(endian)) * 40,
            )
            || sections.enumerate().any(|(other, section)| {
                other != index
                    && ((section.sh_flags(endian).contains(elf::SHF_ALLOC)
                        && ranges_overlap(
                            text.clone(),
                            section.sh_addr(endian).into(),
                            section.sh_size(endian).into(),
                        ))
                        || section
                            .file_range(endian)
                            .is_some_and(|(start, len)| ranges_overlap(bytes.clone(), start, len)))
            })
        {
            return None;
        }
        for program in header.program_headers(endian, &data).ok()? {
            let (file_start, file_len) = program.file_range(endian);
            if !matches!(program.p_type(endian), elf::PT_LOAD | elf::PT_NULL)
                && (ranges_overlap(bytes.clone(), file_start, file_len)
                    || ranges_overlap(
                        text.clone(),
                        program.p_vaddr(endian).into(),
                        program.p_memsz(endian).into(),
                    ))
            {
                return None;
            }
        }
        let mut loads = self.info.segments.iter().filter(|s| {
            ranges_overlap(text.clone(), s.address, s.memory_size)
                || ranges_overlap(bytes.clone(), s.file_offset, s.file_size)
        });
        let load = loads.next()?;
        let file_range = usize::try_from(bytes.start).ok()?..usize::try_from(bytes.end).ok()?;
        let captured = file.owned_bytes()?;
        (file_range.end <= captured.len()
            && loads.next().is_none()
            && load.readable
            && load.executable
            && !load.writable
            && segment_file_offset(load, text.start, size)? == offset)
            .then(|| (text.start, file_range, Arc::clone(captured)))
    }

    /// A 64-bit big-endian PowerPC image with ELFv1 function descriptors.
    pub(crate) fn is_power_elfv1(&self) -> bool {
        self.elf_metadata.power_elfv1
    }

    /// 64-bit big-endian PowerPC: the code a function symbol at `address`
    /// names when `address` is a function descriptor (ELFv1): a
    /// non-executable address whose first doubleword is an executable one.
    pub(crate) fn power_descriptor_code(&self, address: u64) -> Option<u64> {
        if self.info.architecture != crate::power::PPC64_ARCHITECTURE
            || self.is_executable_address(address)
        {
            return None;
        }
        let bytes = self.read_mapped_bytes(address, 8).ok()?;
        let code = u64::from_be_bytes(bytes.bytes.as_slice().try_into().ok()?);
        (code.is_multiple_of(4) && self.is_executable_address(code)).then_some(code)
    }

    /// The 64-bit PowerPC TOC pointer (r2) the linkers define as `.got`
    /// plus 0x8000 (`.toc` when the image has no `.got`). Inferred from the
    /// section table; `None` without one.
    pub(crate) fn power_toc(&self) -> Option<u64> {
        if !matches!(
            crate::power::Variant::for_architecture(&self.info.architecture),
            Some(crate::power::Variant::Ppc64 | crate::power::Variant::Ppc64Le)
        ) || !self.elf_metadata.linked_sections
        {
            return None;
        }
        *self.elf_metadata.power_toc.get_or_init(|| {
            let file = self.file.lock().ok()?;
            let cache = object::read::ReadCache::new(file.try_clone().ok()?);
            let bounded = BoundedObjectRead::new(&cache, None);
            let object = object::File::parse(&bounded).ok()?;
            let section = |name: &[u8]| {
                object
                    .sections()
                    .find(|section| section.name_bytes().ok() == Some(name))
                    .map(|section| section.address())
            };
            section(b".got")
                .or_else(|| section(b".toc"))
                .map(|base| base.wrapping_add(0x8000))
        })
    }

    /// MIPS32/MIPS64: the value non-PIC code finds in `$gp` (and PIC code
    /// computes): the `_gp` symbol, else the `.got` address plus 0x7ff0 (the
    /// SYSV MIPS ABI's convention). Inferred from the tables; `None` without
    /// them.
    pub(crate) fn mips_gp(&self) -> Option<u64> {
        self.mips_gp_and_got().0
    }

    /// MIPS32/MIPS64: the `.got` section's address range.
    pub(crate) fn mips_got(&self) -> Option<(u64, u64)> {
        self.mips_gp_and_got().1
    }

    fn mips_gp_and_got(&self) -> (Option<u64>, Option<(u64, u64)>) {
        let Some(variant) = crate::mips64::Variant::for_architecture(&self.info.architecture)
        else {
            return (None, None);
        };
        if !self.elf_metadata.linked_sections {
            return (None, None);
        }
        *self.elf_metadata.mips_gp.get_or_init(|| {
            use object::ObjectSymbol;
            let read = || -> Option<(Option<u64>, Option<(u64, u64)>)> {
                let file = self.file.lock().ok()?;
                let cache = object::read::ReadCache::new(file.try_clone().ok()?);
                let bounded = BoundedObjectRead::new(&cache, None);
                let object = object::File::parse(&bounded).ok()?;
                let got = object
                    .sections()
                    .find(|section| section.name_bytes().ok() == Some(b".got"))
                    .and_then(|section| {
                        let start = section.address();
                        Some((start, start.checked_add(section.size())?))
                    });
                let gp = object
                    .symbols()
                    .take(1 << 20)
                    .find(|symbol| symbol.name_bytes().ok() == Some(b"_gp"))
                    .map(|symbol| symbol.address())
                    .or_else(|| got.map(|(start, _)| start.wrapping_add(0x7ff0)))
                    .map(|gp| variant.wrap(gp));
                Some((gp, got))
            };
            read().unwrap_or((None, None))
        })
    }

    pub(crate) fn r5900_code_ranges(&self) -> Option<&[Range<u64>]> {
        self.elf_metadata.r5900_code_ranges.as_deref()
    }

    pub(crate) fn r5900_elf_flags(&self) -> Option<u32> {
        self.elf_metadata.r5900_elf_flags
    }

    pub(crate) fn cell_code_ranges(&self) -> Option<&[Range<u64>]> {
        self.elf_metadata.cell_code_ranges.as_deref()
    }

    pub(crate) fn ppu_entry_descriptor(&self) -> Option<&ps3_ppu::PpuDescriptor> {
        self.elf_metadata.ppu_entry.as_ref()
    }

    /// Entry points of a raw 68000-family image besides its entry.
    pub(crate) fn vector_entries(&self) -> &[u64] {
        &self.vector_entries
    }

    pub(crate) fn native_entry(&self) -> Option<u64> {
        if let Some((start, _)) = self.armv7_macho_entry_window() {
            return Some(start);
        }
        if self.elf_metadata.cell_isa == Some(CellIsa::Ppu) {
            self.ppu_entry_descriptor()
                .map(|descriptor| u64::from(descriptor.code_address))
        } else {
            self.info.entry
        }
    }

    pub(crate) fn armv7_macho_entry_window(&self) -> Option<(u64, u64)> {
        self.info
            .armv7_macho_entry
            .map(|entry| (entry.start, entry.end))
    }

    pub(crate) fn ps3_ppu_page(&self, offset: usize, limit: usize) -> Result<Option<PpuElfPage>> {
        if self.elf_metadata.cell_isa != Some(CellIsa::Ppu) {
            return Ok(None);
        }
        let mut file = self
            .file
            .lock()
            .map_err(|_| anyhow!("file lock poisoned"))?;
        Ok(Some(ps3_ppu::inspect(
            &mut file,
            &self.info,
            self.cell_code_ranges().is_some(),
            offset,
            limit,
        )?))
    }

    pub(crate) fn arm32_entry_mode(&self) -> Option<ArmMode> {
        self.elf_metadata.arm32_entry_mode
    }

    /// Thumb at any halfword-aligned executable address of a view that
    /// declares a Thumb-only core (raw Cortex-M flash); `None` otherwise.
    pub(crate) fn arm32_core_mode(&self, address: u64) -> Option<ArmMode> {
        (self.elf_metadata.arm32_thumb_only
            && address.is_multiple_of(2)
            && self.is_executable_address(address))
        .then_some(ArmMode::Thumb)
    }

    /// Thumb at any halfword-aligned executable address of a linked ARM ELF
    /// whose own metadata says its core executes Thumb only; `None`
    /// otherwise. The evidence, all observed in the file:
    ///
    /// - `.ARM.attributes` declares the microcontroller profile
    ///   (`Tag_CPU_arch_profile` 'M'), no A32 code (`Tag_ARM_ISA_use` 0) and
    ///   T32 code (`Tag_THUMB_ISA_use` not 0);
    /// - no symbol or `$a` mapping symbol places A32 code in an executable
    ///   section;
    /// - the entry point has bit 0 set, or the Cortex-M vector table at the
    ///   start of the first executable segment has an odd reset handler
    ///   that is an executable address.
    ///
    /// Any conflict or missing piece leaves the mode unverified. Only
    /// `AnalysisProfile::Current` analyses and v134 discovery ask.
    /// Whether a linked ARM ELF declares the hard-float AAPCS32, which
    /// passes floating-point arguments in S0-S15 (D0-D7) and returns a
    /// floating-point result in S0 or D0: `EF_ARM_ABI_FLOAT_HARD` in
    /// `e_flags`, or `Tag_ABI_VFP_args` 1 in `.ARM.attributes`. Both are
    /// observed in the file. Only the current ARM32 decompilation asks.
    pub(crate) fn arm32_vfp_arguments(&self) -> bool {
        self.info.format == "elf"
            && self.elf_metadata.arm32
            && self
                .arm32_mode_index()
                .is_ok_and(|index| index.vfp_arguments)
    }

    pub(crate) fn arm32_elf_core_mode(&self, address: u64) -> Option<ArmMode> {
        (address.is_multiple_of(2)
            && self.is_executable_address(address)
            && *self
                .elf_metadata
                .arm32_elf_thumb_only
                .get_or_init(|| self.read_arm32_elf_thumb_only()))
        .then_some(ArmMode::Thumb)
    }

    fn read_arm32_elf_thumb_only(&self) -> bool {
        if self.info.format != "elf" || !self.elf_metadata.arm32 {
            return false;
        }
        let Ok(index) = self.arm32_mode_index() else {
            return false;
        };
        let Some(attributes) = index.attributes else {
            return false;
        };
        if attributes.cpu_arch_profile != u64::from(b'M')
            || attributes.arm_isa_use != 0
            || attributes.thumb_isa_use == 0
            || index
                .symbols
                .values()
                .any(|mode| *mode == Some(ArmMode::Arm))
            || index
                .ranges
                .iter()
                .any(|range| range.location == ArmLocation::Code(ArmMode::Arm))
        {
            return false;
        }
        self.arm32_entry_mode() == Some(ArmMode::Thumb) || self.arm32_thumb_reset_vector()
    }

    /// The second word of the first executable segment, read as the reset
    /// handler of a Cortex-M vector table, is odd and names an executable
    /// address.
    fn arm32_thumb_reset_vector(&self) -> bool {
        let Some(segment) = self
            .info
            .segments
            .iter()
            .filter(|segment| segment.executable && segment.file_size >= 8)
            .min_by_key(|segment| segment.address)
        else {
            return false;
        };
        let Ok(bytes) = self.read_mapped_bytes(segment.address, 8) else {
            return false;
        };
        let reset = u64::from(u32::from_le_bytes(
            bytes.bytes[4..8].try_into().expect("four bytes"),
        ));
        reset & 1 == 1 && self.is_executable_address(reset & !1)
    }

    /// The mode an interworking code pointer to `address` selects, where
    /// the image holds one in a relocated word (`R_ARM_RELATIVE`) of a
    /// linked ARM ELF: Thumb for a word with bit 0 set that names an
    /// executable section (an interworking T32 function pointer); A32 for a
    /// word with bit 0
    /// clear that is stored outside every executable section, when
    /// `.ARM.attributes` declares a core that runs A32 (`Tag_ARM_ISA_use`
    /// not 0, `Tag_CPU_arch_profile` not 'M'). The word and its relocation
    /// are observed; that the start is a function entered through it is
    /// inferred. A word stored in code (a literal pool or a switch table)
    /// may name a label inside a function, so it is no evidence of A32, and
    /// pointers of both kinds to one start are a conflict (`None`).
    pub(crate) fn arm32_relocated_pointer_mode(&self, address: u64) -> Option<ArmMode> {
        if self.info.format != "elf" || !self.elf_metadata.arm32 {
            return None;
        }
        let index = self.arm32_mode_index().ok()?;
        let thumb = index.thumb_pointers.contains_key(&address);
        let arm = index.arm_pointers.contains_key(&address)
            && index.attributes.is_some_and(|attributes| {
                attributes.arm_isa_use != 0 && attributes.cpu_arch_profile != u64::from(b'M')
            });
        match (thumb, arm) {
            (true, false) => Some(ArmMode::Thumb),
            (false, true) => Some(ArmMode::Arm),
            _ => None,
        }
    }

    /// Whether a linked ARM ELF's own metadata admits `mode` for a start at
    /// `address` that has no mode evidence of its own, and names no code of
    /// the other mode anywhere. All observed in the file:
    ///
    /// - `.ARM.attributes` is present and declares the mode's instruction
    ///   set (`Tag_ARM_ISA_use` not 0 on a core other than 'M' for A32,
    ///   `Tag_THUMB_ISA_use` not 0 for T32);
    /// - `address` is aligned for the mode and lies in an executable
    ///   section;
    /// - no symbol, mapping symbol or interworking pointer names code of
    ///   the other mode, and the entry point is not in it.
    ///
    /// This is no evidence of the mode by itself. A one-function command
    /// with an assumed entry pairs it with a function index that found
    /// starts of this mode only (`onecall::uniform_index_arm_mode`), and
    /// reports the mode as inferred.
    pub(crate) fn arm32_admits_uniform_mode(&self, mode: ArmMode, address: u64) -> bool {
        if self.info.format != "elf" || !self.elf_metadata.arm32 {
            return false;
        }
        let Ok(index) = self.arm32_mode_index() else {
            return false;
        };
        let Some(attributes) = index.attributes else {
            return false;
        };
        let (declared, aligned, other, other_pointers) = match mode {
            ArmMode::Arm => (
                attributes.arm_isa_use != 0 && attributes.cpu_arch_profile != u64::from(b'M'),
                address.is_multiple_of(4),
                ArmMode::Thumb,
                &index.thumb_pointers,
            ),
            ArmMode::Thumb => (
                attributes.thumb_isa_use != 0,
                address.is_multiple_of(2),
                ArmMode::Arm,
                &index.arm_pointers,
            ),
        };
        declared
            && aligned
            && self.arm32_code_section(address).is_some()
            && other_pointers.is_empty()
            && !index.symbols.values().any(|named| *named == Some(other))
            && !index
                .ranges
                .iter()
                .any(|range| range.location == ArmLocation::Code(other))
            && self.arm32_entry_mode() != Some(other)
    }

    /// The starts [`Image::arm32_relocated_pointer_mode`] gives a mode, in
    /// address order, with the lowest slot naming each: function seeds of
    /// v134 discovery.
    pub(crate) fn arm32_relocated_pointer_starts(&self) -> Vec<(u64, ArmMode, u64)> {
        let Ok(index) = self.arm32_mode_index() else {
            return Vec::new();
        };
        let mut starts = index.thumb_pointers.clone();
        starts.extend(&index.arm_pointers);
        starts
            .into_iter()
            .filter_map(|(address, _)| {
                let mode = self.arm32_relocated_pointer_mode(address)?;
                let slots = match mode {
                    ArmMode::Thumb => &index.thumb_pointers,
                    ArmMode::Arm => &index.arm_pointers,
                };
                Some((address, mode, *slots.get(&address)?))
            })
            .collect()
    }

    /// The executable section of a linked ARM ELF that holds `address`
    /// (`SHF_ALLOC` and `SHF_EXECINSTR`, file-backed), as the mode index
    /// read it. v134 discovery bounds the extent of a function by it.
    pub(crate) fn arm32_code_section(&self, address: u64) -> Option<Range<u64>> {
        let index = self.arm32_mode_index().ok()?;
        let split = index
            .code_sections
            .partition_point(|section| section.start <= address);
        let section = index.code_sections.get(split.checked_sub(1)?)?;
        section.contains(&address).then(|| section.clone())
    }

    pub(crate) fn arm32_location(&self, address: u64) -> Option<ArmLocation> {
        let index = self.arm32_mode_index().ok()?;
        let split = index.ranges.partition_point(|range| range.start <= address);
        let range = index.ranges.get(split.checked_sub(1)?)?;
        (address < range.end).then_some(range.location)
    }

    /// The next transition in verified section mapping metadata, including when leaving a range.
    pub(crate) fn arm32_mode_boundary(&self, address: u64) -> Option<u64> {
        let index = self.arm32_mode_index().ok()?;
        let split = index.ranges.partition_point(|range| range.start <= address);
        if let Some(range) = split.checked_sub(1).and_then(|i| index.ranges.get(i))
            && address < range.end
        {
            return Some(range.end);
        }
        index.ranges.get(split).map(|range| range.start)
    }

    pub(crate) fn arm32_symbol_mode(&self, address: u64) -> Option<ArmMode> {
        self.arm32_mode_index()
            .ok()?
            .symbols
            .get(&address)
            .copied()
            .flatten()
    }

    pub(crate) fn arm32_modes_status(&self) -> Result<(), &str> {
        self.arm32_mode_index().map(|_| ())
    }

    pub(crate) fn reuse_arm32_modes(&self, cache: &ArmModeCache) {
        if self.elf_metadata.arm32 {
            self.elf_metadata
                .arm32_modes
                .modes
                .get_or_init(|| cache.modes.get_or_init(|| self.open_arm32_modes()).clone());
            self.elf_metadata.arm32_modes.unapplied.get_or_init(|| {
                cache
                    .unapplied
                    .get_or_init(|| Arc::new(self.read_arm32_unapplied()))
                    .clone()
            });
        }
    }

    fn arm32_mode_index(&self) -> Result<&ArmModeIndex, &str> {
        self.elf_metadata
            .arm32_modes
            .modes
            .get_or_init(|| self.open_arm32_modes())
            .as_deref()
            .map_err(String::as_str)
    }

    fn open_arm32_modes(&self) -> Result<Arc<ArmModeIndex>, String> {
        self.read_arm32_modes()
            .map(Arc::new)
            .map_err(|error| format!("{error:#}"))
    }

    fn read_arm32_modes(&self) -> Result<ArmModeIndex> {
        if !self.elf_metadata.arm32 || !self.elf_metadata.linked_sections {
            return Ok(ArmModeIndex::default());
        }
        let file = self
            .file
            .lock()
            .map_err(|_| anyhow!("file lock poisoned"))?
            .try_clone()?;
        let file_len = file.len()?;
        let cache = object::read::ReadCache::new(file);
        let bounded = BoundedObjectRead::new(&cache, None);
        let object = object::read::elf::ElfFile32::<object::LittleEndian, _>::parse(&bounded)
            .context("reading linked ARM ELF sections and symbol tables")?;
        arm32_mode_index(&object, &self.info.segments, file_len)
    }

    fn arm32_unapplied(&self) -> &ArmUnapplied {
        self.elf_metadata
            .arm32_modes
            .unapplied
            .get_or_init(|| Arc::new(self.read_arm32_unapplied()))
    }

    /// The unapplied relocation sites of the layout of a relocatable ARM
    /// object, from the section the layout lists them in. The section is
    /// the one of its name, and the layout gives that name to nothing of
    /// the object (`elf_rel`, reserved names); a file that has it twice, or
    /// in another shape than the layout writes, or that cannot be read, is
    /// not a list to go by: its sites count as not listed, which makes
    /// every function partial.
    fn read_arm32_unapplied(&self) -> ArmUnapplied {
        let mut unapplied = ArmUnapplied::default();
        if !self.elf_metadata.arm32 || !self.elf_metadata.laid_out_object {
            return unapplied;
        }
        match self.arm32_unapplied_rows() {
            Ok(Some(rows)) => {
                for row in rows.chunks_exact(8) {
                    let address = u32::from_le_bytes([row[0], row[1], row[2], row[3]]);
                    let kind = u32::from_le_bytes([row[4], row[5], row[6], row[7]]);
                    if address == u32::MAX {
                        unapplied.unlisted = true;
                    } else {
                        unapplied.sites.push((address, kind));
                    }
                }
                if !unapplied.sites.is_sorted() {
                    unapplied.unlisted = true;
                    unapplied.sites.sort_unstable();
                }
            }
            Ok(None) => {}
            Err(_) => unapplied.unlisted = true,
        }
        unapplied
    }

    /// The rows of the one section that lists unapplied sites; `None` when
    /// the image has no such section, an error when it has more than one or
    /// one that the layout did not write.
    fn arm32_unapplied_rows(&self) -> Result<Option<Vec<u8>>> {
        use object::read::elf::SectionHeader as _;
        let file = self
            .file
            .lock()
            .map_err(|_| anyhow!("file lock poisoned"))?
            .try_clone()?;
        let cache = object::read::ReadCache::new(file);
        let bounded = BoundedObjectRead::new(&cache, None);
        let object = object::read::elf::ElfFile32::<object::LittleEndian, _>::parse(&bounded)
            .context("reading the sections of a laid-out ARM object")?;
        let name = crate::elf_rel::ARM_UNAPPLIED_SECTION;
        let mut found = None;
        for section in object.sections() {
            if section.name_bytes().ok() != Some(name.as_bytes()) {
                continue;
            }
            ensure!(found.is_none(), "two sections named {name}");
            found = Some(section);
        }
        let Some(section) = found else {
            return Ok(None);
        };
        let endian = object::LittleEndian;
        let header = section.elf_section_header();
        // Rows of two little-endian words in address order; a last row of
        // all ones says there were more sites than rows.
        let limit = 8 * (crate::elf_rel::ARM_MAX_UNAPPLIED_SITES as u64 + 1);
        ensure!(
            header.sh_type(endian) == elf::SHT_PROGBITS
                && header.sh_flags(endian) == elf::SectionFlags(0)
                && header.sh_addr(endian) == 0
                && header.sh_entsize(endian) == 8
                && section.size() != 0
                && section.size() <= limit
                && section.size() % 8 == 0,
            "{name} is not as a layout writes it"
        );
        let rows = section.data().context("reading unapplied sites")?;
        ensure!(rows.len() as u64 == section.size(), "{name} is cut short");
        Ok(Some(rows.to_vec()))
    }

    /// The first relocation site in `start..end` that the layout of this
    /// relocatable ARM object left unapplied: (address, relocation type).
    /// `None` for a linked image and for a layout that applied everything
    /// there.
    pub(crate) fn arm32_unapplied_relocation(&self, start: u64, end: u64) -> Option<(u64, u32)> {
        let sites = &self.arm32_unapplied().sites;
        let start = u32::try_from(start).ok()?;
        let first = sites.partition_point(|&(address, _)| address < start);
        sites
            .get(first)
            .filter(|&&(address, _)| u64::from(address) < end)
            .map(|&(address, kind)| (u64::from(address), kind))
    }

    /// Whether the layout of this relocatable ARM object left relocation
    /// sites unapplied: (any, some that it does not list).
    pub(crate) fn arm32_unapplied_relocations(&self) -> (bool, bool) {
        let unapplied = self.arm32_unapplied();
        (
            !unapplied.sites.is_empty() || unapplied.unlisted,
            unapplied.unlisted,
        )
    }

    /// Whether this image is the layout zword made of a relocatable ELF
    /// object.
    pub(crate) fn is_laid_out_object(&self) -> bool {
        self.elf_metadata.laid_out_object
    }

    /// Verified runtime function boundaries and call-target metadata.
    pub(crate) fn go_call_index(&self) -> Option<&GoImageFunctions> {
        self.go_call_index
            .get_or_init(|| self.open_go_call_index())
            .as_ref()
            .ok()?
            .as_deref()
    }

    pub(crate) fn pe_import_index(&self) -> Result<Option<&PeImportIndex>, &str> {
        self.pe_import_index
            .get_or_init(|| self.open_pe_import_index())
            .as_ref()
            .map(|index| index.as_deref())
            .map_err(String::as_str)
    }

    /// The resolved far-pointer relocations of a 16-bit NE module, by the
    /// linearized address each one patches. `None` for any other format.
    pub(crate) fn ne_relocation_index(
        &self,
    ) -> Result<Option<&BTreeMap<u64, crate::ne::NeRelocation>>, &str> {
        self.ne_relocations
            .get_or_init(|| self.open_ne_relocations())
            .as_ref()
            .map(|index| index.as_deref())
            .map_err(String::as_str)
    }

    fn open_ne_relocations(
        &self,
    ) -> Result<Option<Arc<BTreeMap<u64, crate::ne::NeRelocation>>>, String> {
        if self.info.format != "ne" {
            return Ok(None);
        }
        let file = self
            .file
            .lock()
            .map_err(|_| "image file lock poisoned".to_owned())?;
        let mut source = file.try_clone().map_err(|error| format!("{error:#}"))?;
        let offset = crate::ne::probe(&mut source)
            .map_err(|error| format!("{error:#}"))?
            .ok_or_else(|| "the NE image has no NE header".to_owned())?;
        let module =
            crate::ne::parse_ne(&mut source, offset).map_err(|error| format!("{error:#}"))?;
        let map = crate::ne::read_ne_relocations(&mut source, &module)
            .map_err(|error| format!("{error:#}"))?;
        Ok(Some(Arc::new(map)))
    }

    /// The import slots of a PE32 image, read again on every call
    /// ([`Self::pe32_import_index`] keeps them). `pe_import_index` stays
    /// PE32+ only.
    pub(crate) fn read_pe32_import_index(&self) -> Result<Option<PeImportIndex>> {
        let file = self
            .file
            .lock()
            .map_err(|_| anyhow!("image file lock poisoned"))?;
        pe_metadata::read_pe32_import_index(file.try_clone()?)
    }

    /// The Control Flow Guard check slot a PE32 image's load configuration
    /// declares (see `crate::x86_32_abi`).
    pub(crate) fn read_pe32_guard_check_slot(&self) -> Result<Option<u64>> {
        let file = self
            .file
            .lock()
            .map_err(|_| anyhow!("image file lock poisoned"))?;
        pe_metadata::read_pe32_guard_check_slot(file.try_clone()?)
    }

    /// The PE32 evidence this handle reads and fills: the one it was given
    /// (by the snapshot it was opened from, or by its sweep), or the one of
    /// its tables.
    fn pe32_evidence(&self) -> &Arc<Pe32Evidence> {
        self.function_evidence
            .pe32
            .get_or_init(|| Arc::clone(&self.function_evidence.tables.pe32))
    }

    /// What identifies this image's bytes to a cache of results computed
    /// from its PE32 evidence: equal for two handles only when they share
    /// that evidence (one verified capture, one snapshot, or one sweep of
    /// one binary), and never reused in the process.
    pub(crate) fn pe32_evidence_id(&self) -> u64 {
        self.pe32_evidence().id
    }

    /// The import slots of a PE32 image, read once for every handle that
    /// shares this image's evidence. `None` when there is none or it could
    /// not be read.
    pub(crate) fn pe32_import_index(&self) -> Option<&Arc<PeImportIndex>> {
        self.pe32_evidence()
            .imports
            .get_or_init(|| self.read_pe32_import_index().ok().flatten().map(Arc::new))
            .as_ref()
    }

    /// The Control Flow Guard check slot of a PE32 image's load
    /// configuration, read once as [`Self::pe32_import_index`] is.
    pub(crate) fn pe32_guard_check_slot(&self) -> Option<u64> {
        *self
            .pe32_evidence()
            .guard_check_slot
            .get_or_init(|| self.read_pe32_guard_check_slot().ok().flatten())
    }

    /// Share a sweep's PE32 evidence with this handle on the sweep's
    /// binary, so that the import table is read once for the sweep and not
    /// once per worker. A handle on a paged verified capture already shares
    /// its capture's tables with every other handle on it and keeps those,
    /// and a handle that has its evidence already keeps it.
    pub(crate) fn reuse_pe32_evidence(&self, shared: &Arc<Pe32Evidence>) {
        if self.verified_capture_id().is_none() {
            let _ = self.function_evidence.pe32.set(Arc::clone(shared));
        }
    }

    /// The relocated 32-bit address words of a PE32 image (see
    /// `pe_metadata::read_pe32_base_relocations`).
    pub(crate) fn read_pe32_base_relocations(
        &self,
        limit: usize,
    ) -> Result<Option<pe_metadata::Pe32Relocations>> {
        let file = self
            .file
            .lock()
            .map_err(|_| anyhow!("image file lock poisoned"))?;
        pe_metadata::read_pe32_base_relocations(file.try_clone()?, limit)
    }

    pub(crate) fn reuse_pe_import_index(&self, cache: &PeImportCache) {
        let local = self
            .pe_import_index
            .get_or_init(|| cache.get_or_init(|| self.open_pe_import_index()).clone());
        cache.get_or_init(|| local.clone());
    }

    fn open_pe_import_index(&self) -> Result<Option<Arc<PeImportIndex>>, String> {
        let bytes = || -> Result<_> {
            let file = self
                .file
                .lock()
                .map_err(|_| anyhow!("image file lock poisoned"))?;
            pe_metadata::read_import_index(file.try_clone()?)
        };
        // One parse for every handle on the same verified capture.
        self.function_evidence
            .pe_imports
            .get_or_init(|| {
                bytes()
                    .map(|index| index.map(Arc::new))
                    .map_err(|error| format!("{error:#}"))
            })
            .clone()
    }

    pub(crate) fn pe_go_discovery(&self) -> Result<Option<&GoImageFunctions>> {
        if self.info.format != "pe" {
            return Ok(None);
        }
        self.go_call_index
            .get_or_init(|| self.open_go_call_index())
            .as_ref()
            .map(|index| index.as_deref())
            .map_err(|error| anyhow!("{error}"))
    }

    /// Share parsed Go evidence between handles for the same verified image.
    pub(crate) fn reuse_go_call_index(&self, cache: &GoCallIndex) {
        let local = self
            .go_call_index
            .get_or_init(|| cache.get_or_init(|| self.open_go_call_index()).clone());
        cache.get_or_init(|| local.clone());
    }

    fn open_go_call_index(&self) -> Result<Option<Arc<GoImageFunctions>>, String> {
        // One parse for every handle on the same verified capture.
        self.function_evidence
            .go_calls
            .get_or_init(|| {
                self.read_go_call_index()
                    .map(|index| index.map(Arc::new))
                    .map_err(|error| format!("{error:#}"))
            })
            .clone()
    }

    fn read_go_call_index(&self) -> Result<Option<GoImageFunctions>> {
        let architecture = self.info.architecture.as_str();
        let is_i386 = architecture == "i386" && matches!(self.info.format.as_str(), "elf" | "pe");
        if !(is_i386 || matches!(architecture, "x86_64" | "aarch64"))
            || self.fileset_header.is_some()
            || self.dyld.is_some()
            || !(self.elf_metadata.linked_sections
                || matches!(self.info.format.as_str(), "macho" | "pe"))
        {
            return Ok(None);
        }
        let file = self
            .file
            .lock()
            .map_err(|_| anyhow!("file lock poisoned"))?;
        if self.info.format == "pe" {
            // As every release read it: see `pe_metadata::Layout`.
            return crate::go_pe::parse(
                file.try_clone()?,
                &self.info.segments,
                MAX_GO_FUNCTIONS,
                pe_metadata::Layout::Declared,
            );
        }
        let cache = object::read::ReadCache::new(file.try_clone()?);
        let data = BoundedObjectRead::new(&cache, self.macho_slice.as_ref());
        if self.info.format == "macho" {
            let check_recovery = architecture == "aarch64";
            let segments = &self.info.segments;
            let Some(metadata) = macho_section_metadata(&data, segments, true, check_recovery)?
            else {
                return Ok(None);
            };
            let mut parsed = metadata.go.parse(&data, MAX_GO_FUNCTIONS, 8, |text| {
                macho_go_runtime_text(&data, segments, &metadata.sections, metadata.symtab?, text)
            })?;
            if check_recovery && let Some(index) = &mut parsed {
                let excluded = || -> Result<_> {
                    anyhow::ensure!(
                        !metadata.unwind.invalid_dice,
                        "invalid Mach-O LC_DATA_IN_CODE command"
                    );
                    let Some(table) = metadata.dice else {
                        return Ok(Vec::new());
                    };
                    anyhow::ensure!(
                        table.datasize.get(object::LittleEndian) == 0
                            || !metadata.sections.is_empty(),
                        "Mach-O LC_DATA_IN_CODE has no verified instruction sections"
                    );
                    let (ranges, invalid) =
                        macho_data_in_code(&data, segments, &metadata.sections, table)?;
                    anyhow::ensure!(!invalid, "invalid Mach-O LC_DATA_IN_CODE entries");
                    Ok(ranges)
                };
                index.recovery_non_code = excluded().map_err(|error| format!("{error:#}"));
            }
            return Ok(parsed);
        }
        if is_i386 {
            elf_go_call_index::<elf::FileHeader32<object::LittleEndian>>(
                &data,
                &self.info.segments,
                MAX_GO_FUNCTIONS,
            )
        } else {
            elf_go_call_index::<elf::FileHeader64<object::LittleEndian>>(
                &data,
                &self.info.segments,
                MAX_GO_FUNCTIONS,
            )
        }
    }

    /// Read verified compact-unwind cleanup metadata for a function. Pointer
    /// authentication, runtime exception state and personality execution are
    /// outside this on-disk mapping check.
    pub(crate) fn macho_cleanup(
        &self,
        entry: u64,
        typed: bool,
        order: crate::macho_unwind::RowOrder,
    ) -> std::result::Result<Option<MachoCleanup<'_>>, &str> {
        if self.info.format != "macho"
            || self.info.architecture != "aarch64"
            || self.fileset_header.is_some()
            || self.dyld.is_some()
            || self.info.encryption.is_some()
        {
            return Ok(None);
        }
        let slot =
            usize::from(typed) + 2 * usize::from(order == crate::macho_unwind::RowOrder::Libunwind);
        let Some(index) = self.function_evidence.macho_cleanup[slot]
            .get_or_init(|| {
                self.read_macho_cleanup(typed, order)
                    .map_err(|error| format!("{error:#}"))
            })
            .as_ref()
            .map_err(String::as_str)?
        else {
            return Ok(None);
        };
        let Some((owner, code_end)) = index.owners.get(&entry) else {
            return Ok(None);
        };
        Ok(Some(MachoCleanup {
            owner,
            code_end: (*code_end)?,
            data_in_code: &index.data_in_code,
        }))
    }

    fn read_macho_cleanup(
        &self,
        typed: bool,
        order: crate::macho_unwind::RowOrder,
    ) -> Result<Option<MachoCleanupIndex>> {
        use crate::macho_unwind::{Section, parse};
        let file = self
            .file
            .lock()
            .map_err(|_| anyhow!("file lock poisoned"))?;
        let cache = object::read::ReadCache::new(file.try_clone()?);
        let segments = &self.info.segments;
        let data = BoundedObjectRead::new(&cache, self.macho_slice.as_ref());
        let Some(metadata) = macho_section_metadata(&data, segments, false, true)? else {
            return Ok(None);
        };
        let Some(compact) = metadata.unwind.compact else {
            return Ok(None);
        };
        let base = macho_unwind_text_base(&data, segments)?;
        let read = |section| read_macho_unwind_section(&data, &metadata.sections, section);
        let compact = read(compact.map_err(|reason| anyhow!(reason))?)?;
        let lsda = metadata
            .unwind
            .lsda
            .map(|section| section.map_err(|reason| anyhow!(reason)).and_then(read))
            .transpose()?
            .unwrap_or(Section {
                address: 0,
                file_offset: 0,
                bytes: &[],
            });
        let owners = parse(base, compact, lsda, typed, order).map_err(|reason| anyhow!(reason))?;
        if owners.is_empty() {
            return Ok(None);
        }
        let data_in_code = match metadata.dice {
            _ if metadata.unwind.invalid_dice => {
                bail!("invalid LC_DATA_IN_CODE command prevents Mach-O cleanup recovery");
            }
            Some(table) => {
                let (excluded, invalid) =
                    macho_data_in_code(&data, segments, &metadata.sections, table)?;
                if invalid {
                    bail!("invalid LC_DATA_IN_CODE entries prevent Mach-O cleanup recovery");
                }
                excluded
            }
            None => Vec::new(),
        };
        // Section extent and any independent following LC_FUNCTION_STARTS
        // entry can only tighten the compact index's next-row bound.
        let starts = macho_function_starts(
            fileset_load_commands(&data, 0)?,
            object::LittleEndian,
            &data,
            segments,
            crate::discovery::MAX_DISCOVERY_CANDIDATES,
        )?;
        if starts.as_ref().is_some_and(|starts| starts.truncated) {
            bail!("LC_FUNCTION_STARTS exceeds the Mach-O cleanup metadata budget");
        }
        let mut starts: Vec<_> = starts
            .into_iter()
            .flat_map(|starts| starts.entries.into_iter().map(|row| row.address))
            .collect();
        starts.sort_unstable();
        let mut code: Vec<_> = metadata.sections.into_values().collect();
        code.sort_unstable_by_key(|section| section.vm.start);
        if code
            .windows(2)
            .any(|pair| pair[0].vm.end > pair[1].vm.start)
        {
            bail!("overlapping Mach-O executable sections prevent cleanup recovery");
        }
        let owners = owners
            .into_iter()
            .map(|(address, owner)| {
                let code_end = macho_cleanup_code_end(&owner, &code, &starts, &data_in_code);
                (address, (owner, code_end))
            })
            .collect();
        Ok(Some(MachoCleanupIndex {
            owners,
            data_in_code,
        }))
    }

    /// Original compact-unwind entries that conflict with reclassifying a
    /// discovered ARM64 Mach-O address as inline data.
    pub(crate) fn macho_unwind_starts_for_inline_data(
        &self,
        order: crate::macho_unwind::RowOrder,
    ) -> Result<BTreeSet<u64>> {
        self.macho_compact_unwind_starts(|base, compact| {
            crate::macho_unwind::function_starts(base, compact, order)
        })
    }

    /// Function-entry rows of the compact-unwind index of an ARM64 Mach-O
    /// image, for discovery. The rows are read without the LSDA descriptor
    /// checks that [`Self::macho_unwind_starts_for_inline_data`] keeps: a
    /// row starts a function whether or not its descriptor can be matched.
    pub(crate) fn macho_unwind_function_starts(
        &self,
        order: crate::macho_unwind::RowOrder,
    ) -> Result<BTreeSet<u64>> {
        self.macho_compact_unwind_starts(|base, compact| {
            crate::macho_unwind::function_row_starts(base, compact, order)
        })
    }

    fn macho_compact_unwind_starts(
        &self,
        read: impl FnOnce(u64, crate::macho_unwind::Section<'_>) -> Result<BTreeSet<u64>, &'static str>,
    ) -> Result<BTreeSet<u64>> {
        if self.info.format != "macho"
            || self.info.architecture != "aarch64"
            || self.fileset_header.is_some()
            || self.dyld.is_some()
            || self.info.encryption.is_some()
        {
            return Ok(BTreeSet::new());
        }
        let file = self
            .file
            .lock()
            .map_err(|_| anyhow!("file lock poisoned"))?
            .try_clone()?;
        let cache = object::read::ReadCache::new(file);
        let segments = &self.info.segments;
        let data = BoundedObjectRead::new(&cache, self.macho_slice.as_ref());
        let Some(metadata) = macho_section_metadata(&data, segments, false, true)? else {
            return Ok(BTreeSet::new());
        };
        let Some(compact) = metadata.unwind.compact else {
            return Ok(BTreeSet::new());
        };
        let base = macho_unwind_text_base(&data, segments)?;
        let compact = read_macho_unwind_section(
            &data,
            &metadata.sections,
            compact.map_err(|reason| anyhow!(reason))?,
        )?;
        let mut starts = read(base, compact).map_err(|reason| anyhow!(reason))?;
        let mut code: Vec<_> = metadata
            .sections
            .into_values()
            .map(|section| section.vm)
            .collect();
        code.sort_unstable_by_key(|range| range.start);
        if code.windows(2).any(|pair| pair[0].end > pair[1].start) {
            bail!("overlapping Mach-O instruction sections");
        }
        starts.retain(|&address| {
            address.is_multiple_of(4)
                && code
                    .get(code.partition_point(|range| range.end <= address))
                    .is_some_and(|range| {
                        range.start <= address
                            && address.checked_add(4).is_some_and(|end| end <= range.end)
                    })
        });
        Ok(starts)
    }

    /// Read standalone Mach-O section and symbol evidence for discovery only.
    pub(crate) fn macho_discovery_metadata(&self, limit: usize) -> Result<Option<MachoDiscovery>> {
        self.macho_metadata(limit, None)
    }

    pub(crate) fn macho_entry_metadata(&self, entry: u64) -> Result<Option<MachoDiscovery>> {
        self.macho_metadata(1, Some(entry))
    }

    fn macho_metadata(&self, limit: usize, target: Option<u64>) -> Result<Option<MachoDiscovery>> {
        // A cache-aware dyld view takes code sections and names from the cache.
        if let Some(dyld) = &self.dyld
            && let Some(cache) = &dyld.cache
        {
            return cache
                .discovery(dyld.header_range.clone(), limit, target)
                .map(Some);
        }
        if self.info.format != "macho"
            || self.fileset_header.is_some()
            || self.dyld.is_some()
            || !matches!(self.info.architecture.as_str(), "x86_64" | "aarch64")
        {
            return Ok(None);
        }
        let file = self
            .file
            .lock()
            .map_err(|_| anyhow!("file lock poisoned"))?;
        let cache = object::read::ReadCache::new(file.try_clone()?);
        let bounded = BoundedObjectRead::new(&cache, self.macho_slice.as_ref());
        macho_discovery_metadata(&bounded, &self.info.segments, limit, target)
    }

    /// Read directly mapped executable PE exports as discovery candidates.
    pub(crate) fn pe_discovery_exports(
        &self,
        limit: usize,
    ) -> Result<(u64, crate::pe_metadata::PeExportPage)> {
        let file = self
            .file
            .lock()
            .map_err(|_| anyhow!("image file lock poisoned"))?;
        let (image_base, mut page) =
            crate::pe_metadata::read_exports_for_discovery(file.try_clone()?, limit)?;
        page.records.retain(|export| {
            if export.forwarder.is_some() {
                return false;
            }
            let Some(address) = image_base.checked_add(u64::from(export.target_rva)) else {
                return false;
            };
            export.target_file_offset.is_some_and(|offset| {
                mapped_file_offset(&self.info.segments, address, 1, true) == Some(offset)
            })
        });
        Ok((image_base, page))
    }

    /// Function entries of a PE32+ image's control-flow guard function table,
    /// with the file offset of each row, and whether `limit` cut the table.
    /// The table and its row size come from the load configuration
    /// (`GuardCFFunctionTable`, `GuardCFFunctionCount` and bits 31:28 of
    /// `GuardFlags`, which count the metadata bytes after each 4-byte RVA).
    /// Only rows whose address maps executable file bytes are returned. An
    /// image without the table returns no rows.
    pub(crate) fn pe_guard_cf_functions(&self, limit: usize) -> Result<(Vec<(u64, u64)>, bool)> {
        self.read_pe_guard_cf_functions(limit, false)
    }

    /// [`Self::pe_guard_cf_functions`] reading only the fields of the load
    /// configuration it needs (sweep v139, PR #54): the first 0x94 bytes of
    /// the structure, up to the end of `GuardFlags`, and none past the
    /// structure's own `Size` field (the field reads below check that, as
    /// they do for the reader above). The reader above takes the section
    /// data from the structure to the end of its section in one metadata
    /// read, which a large `.rdata` exceeds (chrome.dll: the table is
    /// skipped). The data directory's `Size` does not bound the read: the
    /// loader reads the structure by its own `Size`, and the reader above
    /// does too. The table itself is read in at most one metadata read of
    /// rows, the rest counted as truncated, and must lie inside its
    /// section's file data.
    pub(crate) fn pe_guard_cf_functions_bounded(
        &self,
        limit: usize,
    ) -> Result<(Vec<(u64, u64)>, bool)> {
        self.read_pe_guard_cf_functions(limit, true)
    }

    fn read_pe_guard_cf_functions(
        &self,
        limit: usize,
        bounded_fields: bool,
    ) -> Result<(Vec<(u64, u64)>, bool)> {
        /// The end of `GuardFlags` in IMAGE_LOAD_CONFIG_DIRECTORY64.
        const GUARD_FIELDS_END: u32 = 0x94;
        const IMAGE_GUARD_CF_INSTRUMENTED: u32 = 0x100;
        const IMAGE_GUARD_CF_FUNCTION_TABLE_PRESENT: u32 = 0x400;
        if self.info.format != "pe" {
            return Ok((Vec::new(), false));
        }
        let file = self
            .file
            .lock()
            .map_err(|_| anyhow!("image file lock poisoned"))?;
        let cache = object::read::ReadCache::new(file.try_clone()?);
        let bounded = BoundedObjectRead::new(&cache, None);
        let object::File::Pe64(image) = object::File::parse(&bounded)? else {
            return Ok((Vec::new(), false));
        };
        let endian = object::LittleEndian;
        let image_base = image.nt_headers().optional_header.image_base.get(endian);
        let sections = image.section_table();
        let Some(config) = image
            .data_directories()
            .get(pe::IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG)
            .filter(|config| config.virtual_address.get(endian) != 0)
        else {
            return Ok((Vec::new(), false));
        };
        let config_rva = config.virtual_address.get(endian);
        let bytes = if bounded_fields {
            let (offset, available) = sections
                .pe_file_range_at(config_rva)
                .context("PE load configuration outside section data")?;
            bounded
                .read_bytes_at(
                    u64::from(offset),
                    u64::from(available.min(GUARD_FIELDS_END)),
                )
                .map_err(|_| anyhow!("PE load configuration outside the file"))?
        } else {
            sections
                .pe_data_at(&bounded, config_rva)
                .context("PE load configuration outside section data")?
        };
        let field = |offset: usize, width: usize| -> Option<u64> {
            let declared = u32::from_le_bytes(bytes.get(..4)?.try_into().ok()?) as usize;
            if offset + width > declared.min(bytes.len()) {
                return None;
            }
            let mut value = [0u8; 8];
            value[..width].copy_from_slice(bytes.get(offset..offset + width)?);
            Some(u64::from_le_bytes(value))
        };
        // IMAGE_LOAD_CONFIG_DIRECTORY64: GuardCFFunctionTable at 0x80,
        // GuardCFFunctionCount at 0x88, GuardFlags at 0x90.
        let (Some(table), Some(count), Some(flags)) =
            (field(0x80, 8), field(0x88, 8), field(0x90, 4))
        else {
            return Ok((Vec::new(), false));
        };
        let flags = flags as u32;
        if table == 0
            || count == 0
            || flags & (IMAGE_GUARD_CF_INSTRUMENTED | IMAGE_GUARD_CF_FUNCTION_TABLE_PRESENT)
                != (IMAGE_GUARD_CF_INSTRUMENTED | IMAGE_GUARD_CF_FUNCTION_TABLE_PRESENT)
        {
            return Ok((Vec::new(), false));
        }
        let stride = 4 + u64::from(flags >> 28);
        let rows = count.min(limit as u64);
        let rows = if bounded_fields {
            rows.min(BoundedObjectRead::MAX_SINGLE_READ / stride)
        } else {
            rows
        };
        let rva = u32::try_from(
            table
                .checked_sub(image_base)
                .context("PE guard table precedes the image base")?,
        )?;
        let (offset, available) = sections
            .pe_file_range_at(rva)
            .context("PE guard table outside section data")?;
        let length = rows
            .checked_mul(stride)
            .filter(|length| *length <= 64 << 20)
            .context("PE guard table exceeds discovery limits")?;
        if bounded_fields && length > u64::from(available) {
            bail!("PE guard table crosses its section's data");
        }
        let data = bounded
            .read_bytes_at(u64::from(offset), length)
            .map_err(|_| anyhow!("PE guard table outside the file"))?;
        let mut entries = Vec::with_capacity(rows as usize);
        for (index, row) in data.chunks_exact(stride as usize).enumerate() {
            let target = u32::from_le_bytes(row[..4].try_into().expect("four bytes"));
            let Some(address) = image_base.checked_add(u64::from(target)) else {
                continue;
            };
            if mapped_file_offset(&self.info.segments, address, 1, true).is_some() {
                entries.push((address, u64::from(offset) + index as u64 * stride));
            }
        }
        Ok((entries, count > rows))
    }

    /// The ARM64X, ARM64EC or x86 CHPE metadata of a PE image, read once.
    /// `Ok(None)` for an ordinary image; `Err` when the image declares the
    /// metadata but it cannot be read.
    pub(crate) fn pe_hybrid_status(&self) -> Result<Option<&pe_hybrid::PeHybrid>, &str> {
        if self.info.format != "pe" {
            return Ok(None);
        }
        self.function_evidence
            .pe_hybrid
            .get_or_init(|| {
                struct Bytes<'a>(&'a BoundedObjectRead<'a>);
                impl pe_hybrid::FileBytes for Bytes<'_> {
                    fn read(&self, offset: u64, len: usize) -> Option<Vec<u8>> {
                        self.0
                            .read_bytes_at(offset, len as u64)
                            .ok()
                            .map(<[u8]>::to_vec)
                    }
                }
                let file = self
                    .file
                    .lock()
                    .map_err(|_| "image file lock poisoned".to_owned())?;
                let cache = object::read::ReadCache::new(
                    file.try_clone()
                        .map_err(|error| format!("image file: {error}"))?,
                );
                let bounded = BoundedObjectRead::new(&cache, None);
                let bytes = Bytes(&bounded);
                match pe_hybrid::layout(&bytes) {
                    Some(layout) => pe_hybrid::parse(&layout, &bytes),
                    None => Ok(None),
                }
            })
            .as_ref()
            .map(Option::as_ref)
            .map_err(String::as_str)
    }

    /// The hybrid metadata when it was read.
    pub(crate) fn pe_hybrid(&self) -> Option<&pe_hybrid::PeHybrid> {
        self.pe_hybrid_status().ok().flatten()
    }

    /// The file offset of the byte at `address` when every segment that
    /// maps it agrees.
    pub(crate) fn pe_file_offset(&self, address: u64) -> Option<u64> {
        mapped_file_offset(&self.info.segments, address, 1, false)
    }

    /// The `Subsystem` field of a PE image's optional header (offset 68 in
    /// both the PE32 and the PE32+ layout), when the header holds it.
    pub(crate) fn pe_subsystem(&self) -> Option<u16> {
        if self.info.format != "pe" {
            return None;
        }
        let mut file = self.file.lock().ok()?.try_clone().ok()?;
        let mut dos = [0_u8; 64];
        file.read_exact_at(0, &mut dos).ok()?;
        if dos[..2] != *b"MZ" {
            return None;
        }
        let header = u64::from(u32::from_le_bytes(dos[60..64].try_into().ok()?));
        let mut file_header = [0_u8; 24];
        file.read_exact_at(header, &mut file_header).ok()?;
        let optional_size = u16::from_le_bytes([file_header[20], file_header[21]]);
        if file_header[..4] != *b"PE\0\0" || optional_size < 70 {
            return None;
        }
        let mut subsystem = [0_u8; 2];
        file.read_exact_at(header + 24 + 68, &mut subsystem).ok()?;
        Some(u16::from_le_bytes(subsystem))
    }

    /// The image base of a PE32+ image and the address range of its
    /// exception directory (`.pdata`), read from the optional header: what
    /// the return-types layer's caller index needs to read relative virtual
    /// addresses (`decompile::return_uses`). `None` for any other image or
    /// an unreadable header.
    pub(crate) fn pe64_layout(&self) -> Option<crate::decompile::return_uses::PeLayout> {
        if self.info.format != "pe" {
            return None;
        }
        let mut file = self.file.lock().ok()?.try_clone().ok()?;
        let mut dos = [0_u8; 64];
        file.read_exact_at(0, &mut dos).ok()?;
        if dos[..2] != *b"MZ" {
            return None;
        }
        let header = u64::from(u32::from_le_bytes(dos[60..64].try_into().ok()?));
        let mut file_header = [0_u8; 24];
        file.read_exact_at(header, &mut file_header).ok()?;
        let optional_size = usize::from(u16::from_le_bytes([file_header[20], file_header[21]]));
        if file_header[..4] != *b"PE\0\0" || optional_size < 112 {
            return None;
        }
        let mut optional = vec![0_u8; optional_size.min(240)];
        file.read_exact_at(header + 24, &mut optional).ok()?;
        // PE32+ only: magic 0x20b.
        if optional[..2] != [0x0b, 0x02] {
            return None;
        }
        let image_base = u64::from_le_bytes(optional[24..32].try_into().ok()?);
        let directories = u32::from_le_bytes(optional[108..112].try_into().ok()?);
        // Data directory 3, IMAGE_DIRECTORY_ENTRY_EXCEPTION.
        let exception_directory = if directories > 3 && optional.len() >= 144 {
            let rva = u32::from_le_bytes(optional[136..140].try_into().ok()?);
            let size = u32::from_le_bytes(optional[140..144].try_into().ok()?);
            (rva != 0 && size != 0).then(|| {
                let start = image_base.wrapping_add(u64::from(rva));
                start..start.wrapping_add(u64::from(size))
            })
        } else {
            None
        };
        Some(crate::decompile::return_uses::PeLayout {
            image_base,
            exception_directory,
        })
    }

    /// The control-flow guard dispatch slot of a PE32+ image: the address
    /// `GuardCFDispatchFunctionPointer` (offset 120 of
    /// `IMAGE_LOAD_CONFIG_DIRECTORY64`) declares, the file offset of that
    /// field, and the file offset of the slot. The loader stores its
    /// dispatch routine in the slot; guarded code reaches an indirect
    /// target by loading it into RAX and calling or jumping through the
    /// slot. Read once.
    pub(crate) fn pe_guard_dispatch_slot(&self) -> Option<(u64, u64, u64)> {
        *self
            .function_evidence
            .pe_guard_dispatch
            .get_or_init(|| self.read_pe_guard_dispatch_slot().ok().flatten())
    }

    fn read_pe_guard_dispatch_slot(&self) -> Result<Option<(u64, u64, u64)>> {
        if self.info.format != "pe" {
            return Ok(None);
        }
        let file = self
            .file
            .lock()
            .map_err(|_| anyhow!("image file lock poisoned"))?;
        let cache = object::read::ReadCache::new(file.try_clone()?);
        let bounded = BoundedObjectRead::new(&cache, None);
        let object::File::Pe64(image) = object::File::parse(&bounded)? else {
            return Ok(None);
        };
        let endian = object::LittleEndian;
        let sections = image.section_table();
        let Some(config) = image
            .data_directories()
            .get(pe::IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG)
            .filter(|config| config.virtual_address.get(endian) != 0)
        else {
            return Ok(None);
        };
        let rva = config.virtual_address.get(endian);
        let Some((directory_offset, _)) = sections.pe_file_range_at(rva) else {
            return Ok(None);
        };
        let bytes = sections
            .pe_data_at(&bounded, rva)
            .context("PE load configuration outside section data")?;
        const FIELD: usize = 120;
        let declared = u32::from_le_bytes(
            bytes
                .get(..4)
                .context("short PE load configuration")?
                .try_into()?,
        ) as usize;
        if FIELD + 8 > declared.min(bytes.len()) {
            return Ok(None);
        }
        let slot = u64::from_le_bytes(bytes[FIELD..FIELD + 8].try_into()?);
        let Some(slot_file_offset) = mapped_file_offset(&self.info.segments, slot, 8, false) else {
            return Ok(None);
        };
        Ok(Some((
            slot,
            u64::from(directory_offset) + FIELD as u64,
            slot_file_offset,
        )))
    }

    /// Read platform metadata only during discovery. Individual graph queries
    /// can use the executable mapping without paying to read these tables.
    pub(crate) fn runtime_function_starts(&self, limit: usize) -> Result<Option<RuntimeStarts>> {
        self.runtime_function_rows(limit, RuntimeUnwindRead::Fragments)
    }

    /// [`Self::runtime_function_starts`] under `PeUnwindRule::any_size`, for
    /// discovery of a PE32+ x64 image whose exception directory is larger
    /// than the readers of sweep v124 read in full
    /// ([`Self::pe_x64_large_exception_directory`]). Every other image reads
    /// its rows as `runtime_function_starts` does.
    pub(crate) fn runtime_function_starts_any_size(
        &self,
        limit: usize,
    ) -> Result<Option<RuntimeStarts>> {
        if !self.pe_x64_large_exception_directory() {
            return self.runtime_function_starts(limit);
        }
        self.runtime_function_rows(limit, RuntimeUnwindRead::FragmentsAnySize)
    }

    /// [`Self::runtime_function_starts_any_size`] for every PE32+ x64 image,
    /// whatever its row count (sweep v139, PR #54): a row whose end is not
    /// after its start, or that starts where such a row does, is left out
    /// and counted instead of the whole table. Any other image reads its
    /// rows as `runtime_function_starts` does.
    pub(crate) fn runtime_function_starts_tolerant(
        &self,
        limit: usize,
    ) -> Result<Option<RuntimeStarts>> {
        if self.info.format != "pe" || self.info.architecture != "x86_64" {
            return self.runtime_function_starts(limit);
        }
        self.runtime_function_rows(limit, RuntimeUnwindRead::FragmentsAnySize)
    }

    /// The original file-backed range of a unique, unchained AMD64 PE
    /// runtime-function row, queried at its exact entry. Ambiguous or
    /// truncated tables and malformed unwind rows cannot authorize larger
    /// per-function analysis limits.
    pub(crate) fn pe_x64_unwind_owner_extent(&self, address: u64) -> Option<Range<u64>> {
        const MAX_OWNER_ROWS: usize = 64 * 1024;
        if self.info.format != "pe" || self.info.architecture != "x86_64" {
            return None;
        }
        self.function_evidence
            .pe_x64_unwind_owners
            .get_or_init(|| {
                let Ok(Some(rows)) =
                    self.runtime_function_rows(MAX_OWNER_ROWS, RuntimeUnwindRead::VerifiedPeOwners)
                else {
                    return BTreeMap::new();
                };
                if rows.truncated {
                    return BTreeMap::new();
                }
                rows.entries
                    .into_iter()
                    .filter_map(|row| Some((row.address, row.address.checked_add(row.size?)?)))
                    .collect()
            })
            .get(&address)
            .map(|&end| address..end)
    }

    /// Whether the headers of this PE32+ x64 image declare more exception
    /// rows than the readers of sweep v124 and earlier read in full
    /// (`pe_eh::LEGACY_DIRECTORY_ROWS`). Such an image is analyzed under
    /// `PeUnwindRule::any_size` by `AnalysisProfile::Current`, and its graphs
    /// are saved under an analyzer of their own.
    pub(crate) fn pe_x64_large_exception_directory(&self) -> bool {
        if self.info.format != "pe" || self.info.architecture != "x86_64" {
            return false;
        }
        self.function_evidence
            .pe_x64_exception_rows
            .get_or_init(|| {
                let guard = self.file.lock().ok()?;
                let mut file = guard.try_clone().ok()?;
                pe_x64_exception_directory_rows(&mut file)
            })
            .is_some_and(|rows| rows > PE_X64_LEGACY_EXCEPTION_ROWS)
    }

    fn pe_x64_declared_unwind_ranges(&self, rule: PeUnwindRule) -> Option<&BTreeMap<u64, u64>> {
        if rule.any_size {
            self.function_evidence
                .pe_x64_declared_unwind_ranges_any_size
                .get()
        } else {
            self.function_evidence.pe_x64_declared_unwind_ranges.get()
        }
    }

    /// [`Self::pe_x64_unwind_owner_extent`] under a reader's rule. Under
    /// `PeUnwindRule::any_size` the owners of a directory of any size are
    /// read, with the same checks of each row and its unwind record; the
    /// earlier rule gives no function of an image with more than about
    /// 32,000 rows an extent, as its saved plans expect.
    pub(crate) fn pe_x64_unwind_owner_extent_under(
        &self,
        address: u64,
        rule: PeUnwindRule,
    ) -> Option<Range<u64>> {
        if !rule.any_size {
            return self.pe_x64_unwind_owner_extent(address);
        }
        if self.info.format != "pe" || self.info.architecture != "x86_64" {
            return None;
        }
        self.function_evidence
            .pe_x64_unwind_owners_any_size
            .get_or_init(|| {
                let Ok(Some(rows)) = self.runtime_function_rows(
                    pe_eh::MAX_DIRECTORY_ROWS,
                    RuntimeUnwindRead::VerifiedPeOwnersAnySize,
                ) else {
                    return BTreeMap::new();
                };
                if rows.truncated {
                    return BTreeMap::new();
                }
                rows.entries
                    .into_iter()
                    .filter_map(|row| Some((row.address, row.address.checked_add(row.size?)?)))
                    .collect()
            })
            .get(&address)
            .map(|&end| address..end)
    }

    pub(crate) fn pe_x64_overlaps_unwind_owner(
        &self,
        range: Range<u64>,
        rule: impl Into<PeUnwindRule>,
    ) -> bool {
        self.pe_x64_declared_unwind_ranges(rule.into())
            .is_none_or(|owners| {
                owners.is_empty()
                    || owners
                        .range(..range.end)
                        .next_back()
                        .is_some_and(|(_, end)| range.start < *end)
            })
    }

    pub(crate) fn pe_x64_exception_scopes(
        &self,
        address: u64,
        verified_local_handlers: bool,
        allow_fh4: bool,
    ) -> Result<Option<&PeScopeTable>, &'static str> {
        pe_eh::scope_targets(self, address, verified_local_handlers, allow_fh4)
    }

    /// The exception evidence for the PE x64 code at `address`, with its
    /// handler identified by name or by the checks of `pe_eh::handler_kind`.
    /// The error names what was expected of an unidentified handler, of
    /// data that does not decode, or of unwind information that is not read.
    ///
    /// With `unwind_in_code` (`AnalysisProfile::Current` only), unwind
    /// records are also read from read-only executable sections where no
    /// loader write reaches them; every earlier profile refuses them there.
    pub(crate) fn pe_x64_exception_scopes_by_kind(
        &self,
        address: u64,
        prove_rethrows: bool,
        rule: impl Into<PeUnwindRule>,
    ) -> Result<PeOwnerEvidence, String> {
        pe_eh::scope_table_by_kind_with_rethrows(self, address, prove_rethrows, rule.into())
    }

    /// The entry of the PE x64 owner whose language handler covers `address`:
    /// the owner the address lies in, or the one its chained fragment
    /// belongs to. `unwind_in_code` as for
    /// [`Self::pe_x64_exception_scopes_by_kind`].
    pub(crate) fn pe_x64_handler_owner(
        &self,
        address: u64,
        rule: impl Into<PeUnwindRule>,
    ) -> Option<u64> {
        pe_eh::handler_owner(self, address, rule.into())
    }

    /// The routines of the stack-cookie language handlers a PE x64 image's
    /// exception directory declares, identified by their code: each
    /// handler, the helper it hands its cookie record to, and the cookie
    /// comparison, by address.
    pub(crate) fn pe_x64_gs_routines(&self) -> Vec<(u64, GsRoutine)> {
        pe_eh::gs_routines(self)
    }

    /// The end of the `.pdata` row that starts exactly at `address`, chained
    /// rows included: the address has unwind information of its own.
    pub(crate) fn pe_x64_unwind_row_end(
        &self,
        address: u64,
        rule: impl Into<PeUnwindRule>,
    ) -> Option<u64> {
        self.pe_x64_declared_unwind_ranges(rule.into())?
            .get(&address)
            .copied()
    }

    /// `Ranges` skips reading the unwind headers to tell fragments from
    /// functions. Strict PE owners validate both the table and its metadata.
    fn runtime_function_rows(
        &self,
        limit: usize,
        read: RuntimeUnwindRead,
    ) -> Result<Option<RuntimeStarts>> {
        if let Some(dyld) = &self.dyld {
            return self.dyld_function_starts(dyld, limit);
        }
        if !matches!(self.info.format.as_str(), "macho" | "pe") {
            return Ok(None);
        }
        let file = self
            .file
            .lock()
            .map_err(|_| anyhow!("file lock poisoned"))?;
        let cache = object::read::ReadCache::new(file.try_clone()?);
        let bounded = BoundedObjectRead::new(&cache, self.macho_slice.as_ref());
        if let Some(header) = &self.fileset_header {
            return macho_function_starts(
                fileset_load_commands(&bounded, header.file_offset)?,
                object::LittleEndian,
                &bounded,
                &self.info.segments,
                limit,
            );
        }
        let object = object::File::parse(&bounded)
            .map_err(|error| bounded.parse_error(error, "reading platform function metadata"))?;
        match &object {
            object::File::MachO64(file) => macho_function_starts(
                file.macho_load_commands()?,
                file.endian(),
                file.data(),
                &self.info.segments,
                limit,
            ),
            object::File::Pe64(file) => {
                if matches!(
                    read,
                    RuntimeUnwindRead::VerifiedPeOwners
                        | RuntimeUnwindRead::VerifiedPeOwnersAnySize
                ) {
                    let length = bounded.len().ok().context("reading the PE file length")?;
                    verify_pe_x64_owner_layout(file, length)?;
                }
                let Some(directory) = file.data_directory(pe::IMAGE_DIRECTORY_ENTRY_EXCEPTION)
                else {
                    return Ok(None);
                };
                if matches!(
                    read,
                    RuntimeUnwindRead::VerifiedPeOwnersAnySize
                        | RuntimeUnwindRead::FragmentsAnySize
                ) {
                    let windowed = WindowedRead {
                        cache: &cache,
                        windows: pe_eh::Windows::new(
                            cache.len().ok().context("reading the PE file length")?,
                        ),
                    };
                    let starts = pe_function_starts(
                        &windowed,
                        &self.info.segments,
                        file.relative_address_base(),
                        u64::from(directory.virtual_address.get(object::LittleEndian)),
                        u64::from(directory.size.get(object::LittleEndian)),
                        self.info.architecture.as_str(),
                        limit,
                        read,
                    )?;
                    // A refused read made its row look like no owner.
                    if windowed.windows.refused() {
                        bail!("{}", pe_eh::WINDOW_BUDGET_REFUSAL);
                    }
                    return Ok(starts);
                }
                // Attribute only refusals made by the owner reads below.
                if read == RuntimeUnwindRead::VerifiedPeOwners {
                    bounded.clear_budget_refused();
                }
                let starts = pe_function_starts(
                    &bounded,
                    &self.info.segments,
                    file.relative_address_base(),
                    u64::from(directory.virtual_address.get(object::LittleEndian)),
                    u64::from(directory.size.get(object::LittleEndian)),
                    self.info.architecture.as_str(),
                    limit,
                    read,
                )?;
                // The strict owner check spends up to two metadata reads per
                // row and ignores a refused read as "not an owner". A table
                // large enough to exhaust the read budget must not be cached
                // as a complete owner map with later rows silently absent.
                if read == RuntimeUnwindRead::VerifiedPeOwners && bounded.budget_refused() {
                    bail!("PE exception owner evidence exceeds the metadata read budget");
                }
                Ok(starts)
            }
            _ => Ok(None),
        }
    }

    fn dyld_function_starts(
        &self,
        dyld: &DyldImage,
        limit: usize,
    ) -> Result<Option<RuntimeStarts>> {
        const MAX_STARTS_BYTES: usize = 4 * 1024 * 1024;
        let Some((command_offset, command_size)) = dyld.function_starts_command else {
            return Ok(None);
        };
        if command_size != 16 {
            bail!("invalid dyld LC_FUNCTION_STARTS command size");
        }
        let mut command_bytes = [0; 16];
        self.read_source(dyld.header_source, command_offset, &mut command_bytes)?;
        let endian = object::LittleEndian;
        let (command, _) = object::pod::from_bytes::<macho::LinkeditDataCommand<_>>(&command_bytes)
            .map_err(|_| anyhow!("invalid dyld LC_FUNCTION_STARTS command"))?;
        if command.cmd.get(endian) != macho::LC_FUNCTION_STARTS
            || command.cmdsize.get(endian) != command_size
        {
            bail!("dyld LC_FUNCTION_STARTS command disagrees with the inspected header");
        }
        let declared = u64::from(command.dataoff.get(endian));
        let size = command.datasize.get(endian) as usize;
        if size == 0 {
            return Ok(None);
        }
        if size > MAX_STARTS_BYTES {
            bail!("dyld LC_FUNCTION_STARTS exceeds the {MAX_STARTS_BYTES} byte inspection limit");
        }
        let mut linkedit = self
            .info
            .segments
            .iter()
            .zip(&dyld.segments)
            .filter(|(segment, _)| segment.name.as_deref() == Some("__LINKEDIT"));
        let (segment, source) = linkedit
            .next()
            .context("dyld LC_FUNCTION_STARTS has no __LINKEDIT segment")?;
        if linkedit.next().is_some() {
            bail!("dyld LC_FUNCTION_STARTS has ambiguous __LINKEDIT backing");
        }
        let source_index = source
            .source_index
            .context("dyld LC_FUNCTION_STARTS needs unavailable __LINKEDIT backing")?;
        // The linkedit command uses declared Mach-O offsets. Translate
        // within the segment, then read the VM-verified source file range.
        let delta = declared
            .checked_sub(source.declared_file_offset)
            .filter(|delta| {
                delta
                    .checked_add(size as u64)
                    .is_some_and(|end| end <= segment.file_size)
            })
            .context("dyld LC_FUNCTION_STARTS is outside the verified __LINKEDIT range")?;
        let offset = segment
            .file_offset
            .checked_add(delta)
            .context("dyld LC_FUNCTION_STARTS file offset overflow")?;
        let mut bytes = vec![0; size];
        self.read_source(source_index, offset, &mut bytes)?;
        let mut relative = *command;
        relative.dataoff.set(endian, 0);
        let starts = relative.function_starts(endian, &bytes[..], dyld.header_range.start)?;
        Ok(Some(collect_macho_starts(starts, limit, |address| {
            self.is_executable_address(address)
        })?))
    }

    /// Reads distinct addresses declared by an ELF unwind index. The index
    /// does not independently verify function boundaries or instruction bytes.
    pub(crate) fn unwind_function_starts(&self) -> Result<Vec<u64>> {
        let mut addresses: Vec<u64> = self
            .unwind_index_rows()?
            .into_iter()
            .map(|(address, _)| address)
            .collect();
        addresses.dedup();
        Ok(addresses)
    }

    /// Frame starts declared by a mapped R5900 ABI2 .eh_frame section.
    pub(crate) fn r5900_frame_starts(&self) -> Result<Vec<r5900_unwind::FrameStart>> {
        if self
            .r5900_elf_flags()
            .is_none_or(|flags| flags & crate::mips::R5900_ABI2 == 0)
        {
            return Ok(Vec::new());
        }
        let ranges = self
            .r5900_code_ranges()
            .context("R5900 ABI2 image lacks verified text sections")?;
        let file = self
            .file
            .lock()
            .map_err(|_| anyhow!("file lock poisoned"))?;
        let cache = object::read::ReadCache::new(file.try_clone()?);
        let bounded = BoundedObjectRead::new(&cache, None);
        let object = object::File::parse(&bounded)?;
        let mut frames = object
            .sections()
            .filter(|section| section.name_bytes().ok() == Some(b".eh_frame"));
        let Some(section) = frames.next() else {
            return Ok(Vec::new());
        };
        ensure!(frames.next().is_none(), "multiple R5900 .eh_frame sections");
        let SectionFlags::Elf { sh_flags, .. } = section.flags() else {
            bail!("R5900 .eh_frame does not have ELF section flags");
        };
        let (offset, size) = section
            .file_range()
            .context("R5900 .eh_frame has no original file extent")?;
        let address = section.address();
        ensure!(
            sh_flags.contains(elf::SHF_ALLOC)
                && !sh_flags.contains(elf::SHF_COMPRESSED)
                && size == section.size()
                && (1..=r5900_unwind::MAX_SECTION_BYTES as u64).contains(&size)
                && self.has_file_mapping(address, size, Some(offset)),
            "R5900 .eh_frame lacks a bounded, uncompressed file-backed mapping"
        );
        r5900_unwind::read(section.data()?, address, offset, |start, end| {
            ranges
                .get(ranges.partition_point(|range| range.end <= start))
                .is_some_and(|range| start >= range.start && end <= range.end)
        })
    }

    /// The rows of an ELF unwind index in nondecreasing start order.
    /// Identical code folding can give distinct FDEs the same start.
    /// Keep every row for the handler and overlap checks in unwind_cover.
    pub(crate) fn unwind_index_rows(&self) -> Result<Vec<(u64, u64)>> {
        let header = match self.elf_metadata.unwind_headers.as_slice() {
            [] => return Ok(Vec::new()),
            [header] => header,
            _ => bail!("multiple ELF unwind index program headers"),
        };
        // One row per function with unwind data. The bound is the most
        // candidates a discovery accepts, so the index of a large image is
        // read rather than skipped whole.
        const MAX_UNWIND_ROWS: usize = crate::discovery::MAX_DISCOVERY_CANDIDATES;
        const PREFIX_BYTES: usize = 12;
        const ROW_BYTES: usize = 8;
        if header.size < PREFIX_BYTES as u64
            || !self.has_file_mapping(header.address, header.size, Some(header.offset))
        {
            bail!("ELF unwind index lacks a complete file-backed mapping");
        }
        let mut file = self
            .file
            .lock()
            .map_err(|_| anyhow!("file lock poisoned"))?;
        file.seek(SeekFrom::Start(header.offset))?;
        let mut prefix = [0; PREFIX_BYTES];
        file.read_exact(&mut prefix)?;
        // DW_EH_PE values for version 1: pcrel/sdata4, udata4, datarel/sdata4.
        if prefix[..4] != [1, 0x1b, 0x03, 0x3b] {
            bail!("unsupported ELF unwind index encodings");
        }
        let frame_base = header
            .address
            .checked_add(4)
            .context("unwind pointer overflow")?;
        let frame = add_encoded_offset(frame_base, &prefix, 4, header.endian)?;
        if !self.has_file_mapping(frame, 4, None) {
            bail!("ELF unwind frame pointer lacks a file-backed mapping");
        }
        let count = u32_at(&prefix, 8, header.endian)? as usize;
        if count > MAX_UNWIND_ROWS || (PREFIX_BYTES + count * ROW_BYTES) as u64 > header.size {
            bail!("invalid or excessive ELF unwind index row count");
        }
        // The buffer grows with the bytes the file really holds, not with
        // the declared row count.
        let mut table = Vec::new();
        (&mut *file)
            .take((count * ROW_BYTES) as u64)
            .read_to_end(&mut table)?;
        drop(file);
        if table.len() != count * ROW_BYTES {
            bail!("ELF unwind index is shorter than its declared row count");
        }

        let mut addresses = Vec::with_capacity(count);
        for row in table.chunks_exact(ROW_BYTES) {
            let address = add_encoded_offset(header.address, row, 0, header.endian)?;
            let fde = add_encoded_offset(header.address, row, 4, header.endian)?;
            if addresses
                .last()
                .is_some_and(|(previous, _): &(u64, u64)| *previous > address)
                || !self.is_executable_address(address)
                || fde < frame
                || !self.has_file_mapping(fde, 4, None)
            {
                bail!("invalid ELF unwind index row");
            }
            addresses.push((address, fde));
        }
        Ok(addresses)
    }

    /// What the ELF unwind index's frame descriptions say about the code at
    /// each row's start: the rows that run in a frame entered elsewhere (a
    /// compiler-split cold part), with the end of the range each covers, and
    /// the rows no exception handler covers. x86-64 ELF only; read once. See
    /// [`crate::unwind_fragments`].
    pub(crate) fn unwind_facts(&self) -> &crate::unwind_fragments::UnwindFacts {
        self.function_evidence.unwind_fragments.get_or_init(|| {
            if self.info.format != "elf" || self.info.architecture != "x86_64" {
                return Default::default();
            }
            match self.unwind_index_rows() {
                Ok(rows) => crate::unwind_fragments::facts(&rows, |address, limit| {
                    self.read_mapped_prefix(address, limit)
                        .ok()
                        .map(|mapped| mapped.bytes)
                }),
                Err(_) => Default::default(),
            }
        })
    }

    /// The address ranges the frame description entries of the ELF unwind
    /// index cover, and which of them may hold a handler: see
    /// [`crate::unwind_fragments::UnwindCover`]. None when the image has no
    /// unwind index program header (frame descriptions may exist that this
    /// reader does not see), when the index was not read, or for an image
    /// that is not a little-endian x86-64 or AArch64 ELF. Read once.
    pub(crate) fn unwind_cover(&self) -> Option<&crate::unwind_fragments::UnwindCover> {
        self.function_evidence
            .unwind_cover
            .get_or_init(|| {
                if self.info.format != "elf"
                    || !matches!(self.info.architecture.as_str(), "x86_64" | "aarch64")
                    || !self.elf_metadata.little_endian_elf64
                    || self.elf_metadata.unwind_headers.is_empty()
                {
                    return None;
                }
                let rows = self.unwind_index_rows().ok()?;
                Some(crate::unwind_fragments::cover(&rows, |address, limit| {
                    self.read_mapped_prefix(address, limit)
                        .ok()
                        .map(|mapped| mapped.bytes)
                }))
            })
            .as_ref()
    }

    /// What the exception directory of a PE32+ x64 image says about the
    /// handlers that cover its code: each row's range, and whether its
    /// `UNWIND_INFO` declares a handler or a chain (see
    /// [`crate::unwind_fragments::pe_cover`]). Code no row covers is a leaf
    /// function's, which no handler covers either. `None` for any other
    /// image, and for a directory that is absent or could not be read in
    /// full (at most `pe_eh::MAX_DIRECTORY_ROWS` rows). A row whose end is
    /// not after its start is left out. Read once; only the no-return
    /// closure of `analysis::settles_pe_noreturn_closure` asks.
    pub(crate) fn pe_x64_handler_cover(&self) -> Option<&crate::unwind_fragments::PeHandlerCover> {
        self.function_evidence
            .pe_x64_handler_cover
            .get_or_init(|| self.read_pe_x64_handler_cover())
            .as_ref()
    }

    fn read_pe_x64_handler_cover(&self) -> Option<crate::unwind_fragments::PeHandlerCover> {
        const ROW: u64 = 12;
        if self.info.format != "pe" || self.info.architecture != "x86_64" {
            return None;
        }
        let layout = self.pe64_layout()?;
        let directory = layout.exception_directory?;
        let count = directory.end.checked_sub(directory.start)? / ROW;
        if count == 0 || count > pe_eh::MAX_DIRECTORY_ROWS as u64 {
            return None;
        }
        let length = count * ROW;
        // The bytes grow with what is read, never with what the headers
        // claim: a directory that runs past its mapping fails at its end.
        let mut bytes = Vec::new();
        while (bytes.len() as u64) < length {
            let at = directory.start.checked_add(bytes.len() as u64)?;
            let want = usize::try_from(length - bytes.len() as u64)
                .ok()?
                .min(MAX_MAPPED_BYTE_READ);
            let read = self.read_mapped_prefix(at, want).ok()?;
            if read.bytes.is_empty() {
                return None;
            }
            bytes.extend_from_slice(&read.bytes);
        }
        let base = layout.image_base;
        let mut rows = Vec::new();
        // Rows may share their unwind information (an alias or a leaf
        // template): each header is read once.
        let mut headers = std::collections::HashMap::new();
        for row in bytes.chunks_exact(ROW as usize) {
            let field =
                |at: usize| u32::from_le_bytes([row[at], row[at + 1], row[at + 2], row[at + 3]]);
            let (begin, end, unwind) = (field(0), field(4), field(8));
            if end <= begin {
                continue;
            }
            let header = (unwind != 0 && unwind % 2 == 0)
                .then(|| {
                    *headers.entry(unwind).or_insert_with(|| {
                        let address = base.checked_add(u64::from(unwind))?;
                        self.read_mapped_prefix(address, 1)
                            .ok()
                            .and_then(|read| read.bytes.first().copied())
                    })
                })
                .flatten();
            rows.push((
                base.checked_add(u64::from(begin))?,
                base.checked_add(u64::from(end))?,
                header,
            ));
        }
        Some(crate::unwind_fragments::pe_cover(&rows))
    }

    /// Returns DT_PLTGOT when an ELF64 dynamic table also describes a valid
    /// nonempty PLT relocation table.
    pub(crate) fn plt_got(&self) -> Result<Option<u64>> {
        let Some((bytes, endian)) = self.elf_dynamic_bytes()? else {
            return Ok(None);
        };
        let (mut got, mut relocations, mut relocation_size) = (None, None, None);
        for row in bytes.chunks_exact(16) {
            let tag = u64_at(row, 0, endian)?;
            let field = match tag {
                0 => {
                    return match (got, relocations, relocation_size) {
                        (Some(got), Some(relocations), Some(size))
                            if size > 0
                                && self.has_file_mapping(got, 24, None)
                                && self.has_file_mapping(relocations, size, None) =>
                        {
                            Ok(Some(got))
                        }
                        _ => Ok(None),
                    };
                }
                2 => &mut relocation_size, // DT_PLTRELSZ
                3 => &mut got,             // DT_PLTGOT
                23 => &mut relocations,    // DT_JMPREL
                _ => continue,
            };
            let value = u64_at(row, 8, endian)?;
            if field
                .replace(value)
                .is_some_and(|previous| previous != value)
            {
                bail!("conflicting ELF PLT metadata");
            }
        }
        bail!("ELF dynamic region lacks a terminator")
    }

    pub(crate) fn orbis_plt_sections(&self) -> Result<Option<crate::discovery::elf_plt::Sections>> {
        if self.info.format != "elf" || self.info.architecture != "x86_64" {
            return Ok(None);
        }
        let mut file = self
            .file
            .lock()
            .map_err(|_| anyhow!("file lock poisoned"))?;
        crate::discovery::elf_plt::read_sections(&mut *file)
    }

    /// The `.plt`, `.plt.sec` and `.plt.got` section headers of an x86-64
    /// ELF64 image (empty for any other image).
    pub(crate) fn elf_stub_sections(&self) -> Result<Vec<crate::discovery::elf_plt::StubSection>> {
        if self.info.format != "elf" || self.info.architecture != "x86_64" {
            return Ok(Vec::new());
        }
        let mut file = self
            .file
            .lock()
            .map_err(|_| anyhow!("file lock poisoned"))?;
        crate::discovery::elf_plt::read_stub_sections(&mut *file)
    }

    pub(crate) fn elf_dynamic_bytes(&self) -> Result<Option<(Vec<u8>, u8)>> {
        let region = match self.elf_metadata.dynamic_regions.as_slice() {
            [] => return Ok(None),
            [region] => region,
            _ => bail!("multiple ELF dynamic regions"),
        };
        const ROW_BYTES: usize = 16;
        const MAX_DYNAMIC_BYTES: u64 = 64 * 1024;
        if region.size > MAX_DYNAMIC_BYTES
            || region.size == 0
            || region.size > region.memory_size
            || !region.size.is_multiple_of(ROW_BYTES as u64)
            || !self.has_file_mapping(region.address, region.size, Some(region.offset))
        {
            bail!("invalid or excessive ELF dynamic region");
        }
        Ok(Some((
            self.read_elf_metadata(region.address, region.size)?,
            region.endian,
        )))
    }

    /// The dynamic tags describe loader entry points even in a sectionless
    /// image. PIE array entries need a supported relocation at the slot.
    pub(crate) fn elf_lifecycle_starts(&self) -> Result<ElfLifecycleStarts> {
        use elf::*;
        let mut result = ElfLifecycleStarts::default();
        let Some(file_type) = self.elf_metadata.lifecycle_file_type else {
            return Ok(result);
        };
        let Some((bytes, endian)) = self.elf_dynamic_bytes()? else {
            return Ok(result);
        };
        let alignment = if self.info.architecture == "aarch64" {
            4
        } else {
            1
        };
        let executable_entry = |address| {
            address != 0
                && u64::is_multiple_of(address, alignment)
                && self.info.segments.iter().any(|segment| {
                    segment.executable && segment_file_offset(segment, address, alignment).is_some()
                })
        };
        let mut tags = BTreeMap::new();
        let mut terminated = false;
        for row in bytes.chunks_exact(16) {
            let tag = DynamicTag(u64_at(row, 0, endian)? as i64);
            if tag == DT_NULL {
                terminated = true;
                break;
            }
            if !matches!(
                tag,
                DT_INIT
                    | DT_FINI
                    | DT_PREINIT_ARRAY
                    | DT_PREINIT_ARRAYSZ
                    | DT_INIT_ARRAY
                    | DT_INIT_ARRAYSZ
                    | DT_FINI_ARRAY
                    | DT_FINI_ARRAYSZ
                    | DT_RELA
                    | DT_RELASZ
                    | DT_RELAENT
                    | DT_PLTREL
                    | DT_PLTRELSZ
                    | DT_JMPREL
                    | DT_REL
                    | DT_RELSZ
                    | DT_RELENT
                    | DT_RELR
                    | DT_RELRSZ
                    | DT_RELRENT
                    | DT_ANDROID_REL
                    | DT_ANDROID_RELSZ
                    | DT_ANDROID_RELA
                    | DT_ANDROID_RELASZ
                    | DT_ANDROID_RELR
                    | DT_ANDROID_RELRSZ
                    | DT_ANDROID_RELRENT
            ) {
                continue;
            }
            let value = u64_at(row, 8, endian)?;
            if tags
                .insert(tag.0, value)
                .is_some_and(|prior| prior != value)
            {
                bail!("conflicting ELF lifecycle or relocation metadata");
            }
        }
        if !terminated {
            bail!("ELF dynamic region lacks a terminator");
        }
        let tag = |tag: DynamicTag| tags.get(&tag.0).copied();
        for (field, kind) in [
            (DT_INIT, ElfLifecycleKind::Init),
            (DT_FINI, ElfLifecycleKind::Fini),
        ] {
            if let Some(address) = tag(field).filter(|&address| address != 0) {
                if executable_entry(address) {
                    result.entries.push(ElfLifecycleStart {
                        address,
                        kind,
                        slot: None,
                        relative_relocation: false,
                    });
                } else {
                    result
                        .warnings
                        .push(format!("{field:?} is not a file-backed executable entry"));
                }
            }
        }
        let mut slots = BTreeMap::new();
        const MAX_ARRAY_BYTES: u64 = 8 * 4096;
        let mut array_bytes = 0;
        for (pointer, size, kind) in [
            (
                DT_PREINIT_ARRAY,
                DT_PREINIT_ARRAYSZ,
                ElfLifecycleKind::PreinitArray,
            ),
            (DT_INIT_ARRAY, DT_INIT_ARRAYSZ, ElfLifecycleKind::InitArray),
            (DT_FINI_ARRAY, DT_FINI_ARRAYSZ, ElfLifecycleKind::FiniArray),
        ] {
            let (address, size) = match (tag(pointer), tag(size)) {
                (None, None) | (Some(_), Some(0)) => continue,
                (Some(address), Some(size))
                    if address != 0
                        && address.is_multiple_of(8)
                        && size.is_multiple_of(8)
                        && size <= MAX_ARRAY_BYTES - array_bytes =>
                {
                    (address, size)
                }
                _ => {
                    result
                        .warnings
                        .push(format!("{pointer:?} has invalid or excessive dimensions"));
                    continue;
                }
            };
            let bytes = match self.read_elf_metadata(address, size) {
                Ok(bytes) => bytes,
                Err(error) => {
                    result
                        .warnings
                        .push(format!("{pointer:?} skipped: {error:#}"));
                    continue;
                }
            };
            array_bytes += size;
            for (i, row) in bytes.chunks_exact(8).enumerate() {
                let slot = address + i as u64 * 8;
                slots
                    .entry(slot)
                    .and_modify(|slot: &mut ElfLifecycleSlot| {
                        slot.relocation = Some(None);
                    })
                    .or_insert(ElfLifecycleSlot {
                        kind,
                        raw_value: u64_at(row, 0, endian)?,
                        relocation: None,
                    });
            }
        }
        if slots.is_empty() {
            return Ok(result);
        }
        if let Err(error) = self.apply_elf_lifecycle_relocations(&tag, endian, &mut slots) {
            result
                .warnings
                .push(format!("ELF lifecycle arrays skipped: {error:#}"));
            return Ok(result);
        }
        let mut unresolved = false;
        for (slot, entry) in slots {
            let address = match entry.relocation {
                Some(address) => address,
                None if file_type == ET_EXEC => Some(entry.raw_value),
                None => None,
            };
            if let Some(address) = address.filter(|&address| executable_entry(address)) {
                result.entries.push(ElfLifecycleStart {
                    address,
                    kind: entry.kind,
                    slot: Some(slot),
                    relative_relocation: entry.relocation.is_some(),
                });
            } else {
                unresolved = true;
            }
        }
        if unresolved {
            result
                .warnings
                .push("ELF lifecycle arrays have unresolved or non-executable entries".into());
        }
        Ok(result)
    }

    fn apply_elf_lifecycle_relocations(
        &self,
        tag: &impl Fn(elf::DynamicTag) -> Option<u64>,
        endian: u8,
        slots: &mut BTreeMap<u64, ElfLifecycleSlot>,
    ) -> Result<()> {
        use elf::*;
        const ROW_BYTES: u64 = 24;
        const MAX_RELOCATION_BYTES: u64 = ROW_BYTES * 65_536;
        let unsupported = [
            DT_REL,
            DT_RELSZ,
            DT_RELENT,
            DT_RELR,
            DT_RELRSZ,
            DT_RELRENT,
            DT_ANDROID_REL,
            DT_ANDROID_RELSZ,
            DT_ANDROID_RELA,
            DT_ANDROID_RELASZ,
            DT_ANDROID_RELR,
            DT_ANDROID_RELRSZ,
            DT_ANDROID_RELRENT,
        ];
        if unsupported.into_iter().any(|field| tag(field).is_some()) {
            bail!("unsupported ELF lifecycle relocation encoding");
        }
        let (relative, copy) = match self.info.architecture.as_str() {
            "x86_64" => (R_X86_64_RELATIVE.0, R_X86_64_COPY.0),
            "aarch64" => (R_AARCH64_RELATIVE.0, R_AARCH64_COPY.0),
            _ => bail!("unsupported ELF lifecycle relocation architecture"),
        };
        let mut bytes_read = 0;
        let mut first_copy = None;
        for (pointer, size, valid_format) in [
            (DT_RELA, DT_RELASZ, tag(DT_RELAENT) == Some(ROW_BYTES)),
            (
                DT_JMPREL,
                DT_PLTRELSZ,
                tag(DT_PLTREL) == Some(DT_RELA.0 as u64),
            ),
        ] {
            let bytes = match (tag(pointer), tag(size)) {
                (None, None) | (Some(_), Some(0)) => continue,
                (Some(address), Some(size))
                    if valid_format
                        && address.is_multiple_of(8)
                        && size.is_multiple_of(ROW_BYTES)
                        && size <= MAX_RELOCATION_BYTES - bytes_read =>
                {
                    bytes_read += size;
                    self.read_elf_metadata(address, size)?
                }
                _ => bail!("invalid, unsupported or excessive ELF lifecycle relocation table"),
            };
            for row in bytes.chunks_exact(ROW_BYTES as usize) {
                let offset = u64_at(row, 0, endian)?;
                let info = u64_at(row, 8, endian)?;
                if info as u32 == 0 {
                    continue; // R_*_NONE
                }
                if info as u32 == copy {
                    first_copy = Some(first_copy.map_or(offset, |first: u64| first.min(offset)));
                    continue;
                }
                // Some relocations (such as TLSDESC) write a pair of words.
                let last_address = match info as u32 {
                    kind if kind == relative => offset.saturating_add(7),
                    _ => offset.saturating_add(15),
                };
                for (&slot_address, slot) in
                    slots.range_mut(offset.saturating_sub(7)..=last_address)
                {
                    let resolved = (slot_address == offset
                        && info == u64::from(relative)
                        && slot.relocation.is_none())
                    .then(|| u64_at(row, 16, endian))
                    .transpose()?;
                    slot.relocation = Some(resolved);
                }
            }
        }
        // COPY can write any symbol size. With no proven symbol extent it may
        // overlap any subsequent slot.
        if let Some(offset) = first_copy {
            for (_, slot) in slots.range_mut(offset.saturating_sub(7)..) {
                slot.relocation = Some(None);
            }
        }
        Ok(())
    }

    pub(crate) fn is_sectionless_prospero_elf(&self) -> bool {
        self.elf_metadata.sectionless_prospero
    }

    /// Read original signed relative table rows after checking the bounded
    /// Prospero fixup map. This models only the validated on-disk loader
    /// metadata and makes no claim about writes during module execution.
    pub(crate) fn read_prospero_dispatch_table(
        &self,
        address: u64,
        len: usize,
    ) -> Result<(u64, Vec<u8>)> {
        if !self.is_sectionless_prospero_elf()
            || !address.is_multiple_of(4)
            || !len.is_multiple_of(4)
            || !(4..=MAX_STATIC_TABLE_BYTES).contains(&len)
        {
            bail!("invalid Prospero relative dispatch table dimensions or ELF profile");
        }
        let mut file = self
            .file
            .lock()
            .map_err(|_| anyhow!("image file lock poisoned"))?;
        let read = |file: &mut ImageInput, offset: u64, size: usize| {
            let mut bytes = vec![0; size];
            file.seek(SeekFrom::Start(offset)).ok()?;
            file.read_exact(&mut bytes).ok()?;
            Some(bytes)
        };
        let writes = self
            .elf_metadata
            .prospero_fixups
            .get_or_init(|| {
                let length = file.len().ok()?;
                crate::prospero_fixups::ProsperoFixups::parse_with(length, |offset, size| {
                    read(&mut file, offset, size)
                })
            })
            .as_ref()
            .context("unsupported or incomplete Prospero loader fixup metadata")?;
        let offset = writes
            .table_file_offset(address, len)
            .context("Prospero table lacks a unique file-backed read-only mapping")?;
        Ok((
            offset,
            read(&mut file, offset, len).context("reading original Prospero table bytes")?,
        ))
    }

    /// As [`Self::read_static_jump_table`], for the dispatch recovery of
    /// sweep profiles after v45. A PE table may also lie in a read-only
    /// code section (MSVC places its tables after the function), and an
    /// image may carry base relocations, imports, TLS and load
    /// configuration, provided none of the locations the loader writes
    /// overlaps the table.
    pub(crate) fn read_static_dispatch_table(
        &self,
        address: u64,
        len: usize,
    ) -> Result<(u64, Vec<u8>)> {
        if self.info.format != "pe" {
            // Unreleased profiles only: a Mach-O table is readable when the
            // decoded loader fixups prove which of its bytes dyld writes.
            return self.read_static_table(address, len, true);
        }
        if !(1..=MAX_STATIC_TABLE_BYTES).contains(&len) {
            bail!("invalid static PE table size");
        }
        let file = self
            .file
            .lock()
            .map_err(|_| anyhow!("image file lock poisoned"))?;
        let cache = object::read::ReadCache::new(file.try_clone()?);
        let bounded = BoundedObjectRead::new(&cache, None);
        let object::File::Pe64(image) = object::File::parse(&bounded)? else {
            bail!("static PE table reads require a PE32+ image");
        };
        let size = len as u64;
        // The loader metadata is the same for every table of the image:
        // read it once, not once per candidate table.
        let writes = self
            .function_evidence
            .pe_loader_writes
            .get_or_init(|| {
                let writes = pe_loader_writes(&image, &bounded)
                    .map(merge_loader_writes)
                    .map_err(|error| format!("{error:#}"));
                // A refused read may have hidden a loader write from the check.
                if bounded.budget_refused.get() {
                    Err("PE loader metadata exceeds the static table read budget".to_owned())
                } else {
                    writes
                }
            })
            .as_ref()
            .map_err(|error| anyhow!("{error}"))?;
        let offset = verify_pe_dispatch_table(&image, writes, address, size, file.len()?)?;
        let bytes = bounded
            .read_bytes_at(offset, size)
            .map_err(|_| anyhow!("reading PE table bytes"))?;
        Ok((offset, bytes.to_vec()))
    }

    pub(crate) fn read_static_jump_table(
        &self,
        address: u64,
        len: usize,
    ) -> Result<(u64, Vec<u8>)> {
        self.read_static_table(address, len, false)
    }

    /// Read original absolute pointer rows whose preferred values also hold
    /// after the loader's transformations, evaluated at the preferred base.
    pub(crate) fn read_verified_bounded_dispatch_table(
        &self,
        address: u64,
        len: usize,
    ) -> Result<(u64, Vec<u8>)> {
        if self.info.architecture != "aarch64"
            || !address.is_multiple_of(8)
            || !len.is_multiple_of(8)
            || !(8..=MAX_STATIC_TABLE_BYTES).contains(&len)
        {
            bail!("invalid ARM64 absolute dispatch table dimensions");
        }
        let (offset, bytes) = match self.info.format.as_str() {
            "elf"
                if self.elf_metadata.lifecycle_file_type == Some(elf::ET_EXEC)
                    && self.elf_metadata.dynamic_regions.is_empty()
                    && !self.elf_metadata.has_interpreter =>
            {
                self.read_static_elf_data(address, len)?
            }
            "macho" => self.read_macho_bounded_dispatch_table(address, len)?,
            _ => bail!("ARM64 absolute dispatch tables require a static ELF or standalone Mach-O"),
        };
        for row in bytes.chunks_exact(8) {
            let target = u64::from_le_bytes(row.try_into().expect("eight bytes"));
            if !target.is_multiple_of(4)
                || mapped_file_offset(&self.info.segments, target, 4, true).is_none()
            {
                bail!("absolute dispatch row does not point into file-backed executable memory");
            }
        }
        Ok((offset, bytes))
    }

    fn read_macho_bounded_dispatch_table(
        &self,
        address: u64,
        len: usize,
    ) -> Result<(u64, Vec<u8>)> {
        use crate::macho_fixups::{FixupSource, FixupTarget};

        let fixups = self
            .macho_fixups()
            .filter(|table| {
                table.is_exhaustive() && table.source == Some(FixupSource::DyldInfoOpcodes)
            })
            .context("absolute dispatch table needs exhaustive Mach-O opcode rebases")?;
        let size = len as u64;
        let end = address
            .checked_add(size)
            .context("Mach-O table address overflow")?;
        let mut mappings =
            self.info.segments.iter().filter(|segment| {
                ranges_overlap(address..end, segment.address, segment.memory_size)
            });
        let segment = mappings
            .next()
            .context("Mach-O table lacks a segment mapping")?;
        if segment.name.as_deref() != Some("__DATA_CONST") || mappings.next().is_some() {
            bail!("absolute dispatch table lacks a unique __DATA_CONST segment");
        }
        let offset = segment_file_offset(segment, address, size)
            .context("Mach-O table lacks a complete file-backed segment mapping")?;
        let file = self
            .file
            .lock()
            .map_err(|_| anyhow!("image file lock poisoned"))?;
        let cache = object::read::ReadCache::new(file.try_clone()?);
        let bounded = BoundedObjectRead::new(&cache, self.macho_slice.as_ref());
        let start = offset
            .checked_sub(bounded.file_base())
            .context("Mach-O table precedes slice")?;
        let stop = start
            .checked_add(size)
            .context("Mach-O table file offset overflow")?;
        verify_macho_static_table(
            &bounded,
            segment,
            address..end,
            start..stop,
            Some(&fixups),
            true,
            false,
        )?;
        let bytes = bounded
            .read_bytes_at(start, size)
            .map_err(|_| anyhow!("reading original Mach-O table bytes"))?;
        let mut rebases = fixups.overlapping(address..end);
        for (index, row) in bytes.chunks_exact(8).enumerate() {
            let target = u64::from_le_bytes(row.try_into().expect("eight bytes"));
            let fixup = rebases
                .next()
                .context("dispatch row has no opcode rebase")?;
            if fixup.location != address + index as u64 * 8
                || fixup.width != 8
                || fixup.format != 0
                || fixup.auth.is_some()
                || fixup.target != (FixupTarget::Rebase { target, high8: 0 })
                || !fixups.is_instruction_address(target)
            {
                bail!("dispatch row is not a plain opcode rebase of its stored executable value");
            }
        }
        if rebases.next().is_some() {
            bail!("Mach-O dispatch table has additional overlapping fixups");
        }
        Ok((offset, bytes.to_vec()))
    }

    /// `use_fixups`: decode the Mach-O loader fixups instead of refusing
    /// every image that declares them (see
    /// [`crate::macho_fixups::static_table_bytes`]).
    fn read_static_table(
        &self,
        address: u64,
        len: usize,
        use_fixups: bool,
    ) -> Result<(u64, Vec<u8>)> {
        if self.info.format == "elf" {
            return self.read_static_elf_data(address, len);
        }
        if self.info.format == "pe" {
            return self.read_static_pe_data(address, len);
        }
        if self.info.format != "macho" || self.fileset_header.is_some() || self.dyld.is_some() {
            bail!("static Mach-O table reads require a standalone image");
        }
        if !(1..=MAX_STATIC_TABLE_BYTES).contains(&len) {
            bail!("invalid static Mach-O table size");
        }
        let size = len as u64;
        let end = address
            .checked_add(size)
            .context("Mach-O table address overflow")?;
        let mut mappings =
            self.info.segments.iter().filter(|segment| {
                ranges_overlap(address..end, segment.address, segment.memory_size)
            });
        let segment = mappings
            .next()
            .context("Mach-O table lacks a segment mapping")?;
        if !segment.readable || segment.writable || mappings.next().is_some() {
            bail!("Mach-O table lacks a unique read-only segment mapping");
        }
        let offset = segment_file_offset(segment, address, size)
            .context("Mach-O table lacks a complete file-backed segment mapping")?;
        let file_end = offset
            .checked_add(size)
            .context("Mach-O table file offset overflow")?;
        // Decoded before the lock below: decoding reads the file too.
        let fixups = use_fixups.then(|| self.macho_fixups()).flatten();
        let file = self
            .file
            .lock()
            .map_err(|_| anyhow!("image file lock poisoned"))?;
        let cache = object::read::ReadCache::new(file.try_clone()?);
        let bounded = BoundedObjectRead::new(&cache, self.macho_slice.as_ref());
        let file_base = bounded.file_base();
        let logical_offset = offset
            .checked_sub(file_base)
            .context("Mach-O table precedes slice")?;
        // Only the dispatch reads of a Mach-O arm64 analysis under
        // `AnalysisProfile::Current` itself (sweeps from v178,
        // one-function commands) accept dyld's own image.
        let dylinker = use_fixups
            && crate::analysis::callee_keeps::setting()
                .is_some_and(|setting| setting.dylinker_tables);
        verify_macho_static_table(
            &bounded,
            segment,
            address..end,
            logical_offset..file_end - file_base,
            fixups.as_deref(),
            false,
            dylinker,
        )?;
        let bytes = bounded
            .read_bytes_at(logical_offset, size)
            .map_err(|_| anyhow!("reading Mach-O table bytes"))?;
        match fixups {
            Some(fixups) => Ok((
                offset,
                crate::macho_fixups::static_table_bytes(&fixups, address, bytes.to_vec())?,
            )),
            None => Ok((offset, bytes.to_vec())),
        }
    }

    /// The loader fixups of a standalone Mach-O image, decoded once from
    /// its bytes. `None` for other formats and for images inside a fileset
    /// or a dyld shared cache, whose fixups this reader does not decode.
    pub fn macho_fixups(&self) -> Option<Arc<crate::macho_fixups::FixupTable>> {
        if self.info.format != "macho" || self.fileset_header.is_some() || self.dyld.is_some() {
            return None;
        }
        let cache = if self.macho_slice.is_some() {
            &self.function_evidence.macho_slice_fixups
        } else {
            &self.function_evidence.macho_fixups
        };
        cache
            .get_or_init(|| {
                if let Some(capture) = self.code_capture() {
                    let read = |offset, bytes: &mut [u8]| -> Result<()> {
                        capture.read_exact_at(offset, bytes)?;
                        Ok(())
                    };
                    return Some(Arc::new(crate::macho_fixups::decode(&read, capture.len())));
                }
                let (base, len) = match &self.macho_slice {
                    Some(slice) => (slice.start, slice.end - slice.start),
                    None => (0, self.source_size(0).ok()?),
                };
                let read = |offset: u64, bytes: &mut [u8]| {
                    let offset = base.checked_add(offset).context("fixup read offset")?;
                    self.read_source(0, offset, bytes)
                };
                Some(Arc::new(crate::macho_fixups::decode(&read, len)))
            })
            .clone()
    }

    fn read_static_pe_data(&self, address: u64, len: usize) -> Result<(u64, Vec<u8>)> {
        if !(1..=MAX_STATIC_TABLE_BYTES).contains(&len) {
            bail!("invalid static PE table size");
        }
        let file = self
            .file
            .lock()
            .map_err(|_| anyhow!("image file lock poisoned"))?;
        let cache = object::read::ReadCache::new(file.try_clone()?);
        let bounded = BoundedObjectRead::new(&cache, None);
        let object::File::Pe64(image) = object::File::parse(&bounded)? else {
            bail!("static PE table reads require a PE32+ image");
        };
        let size = len as u64;
        let offset = verify_pe_static_table(&image, address, size, file.len()?)?;
        let bytes = bounded
            .read_bytes_at(offset, size)
            .map_err(|_| anyhow!("reading PE table bytes"))?;
        Ok((offset, bytes.to_vec()))
    }

    /// Reads the on-disk bytes and their file offset under the ELF loader model
    /// where relocations into nonwritable LOAD segments require a text relocation
    /// declaration. This does not model subsequent runtime writes.
    pub(crate) fn read_static_elf_data(&self, address: u64, len: usize) -> Result<(u64, Vec<u8>)> {
        if !matches!(
            self.info.architecture.as_str(),
            "x86_64" | "aarch64" | crate::riscv::RV64_ARCHITECTURE
        ) || !self.elf_metadata.little_endian_elf64
            || self.elf_metadata.lifecycle_file_type.is_none()
        {
            bail!(
                "static table reads require a linked little-endian x86-64, AArch64 or RV64 ELF image"
            );
        }
        if !(1..=MAX_STATIC_TABLE_BYTES).contains(&len) {
            bail!("invalid static ELF data size");
        }
        let size = len as u64;
        let end = address
            .checked_add(size)
            .context("ELF data address overflow")?;
        let mut overlapping = self.info.segments.iter().filter(|segment| {
            // Saturating: a segment may declare a size that passes the top
            // of the address space, and a wrapped end would hide the overlap.
            address.max(segment.address)
                < end.min(segment.address.saturating_add(segment.memory_size))
        });
        let segment = overlapping
            .next()
            .context("ELF data lacks a LOAD mapping")?;
        if !segment.readable || segment.writable || overlapping.next().is_some() {
            bail!("ELF data lacks a unique read-only LOAD mapping");
        }
        let offset = segment_file_offset(segment, address, size)
            .context("ELF data lacks a complete file-backed LOAD mapping")?;
        self.elf_metadata
            .static_load_data
            .get_or_init(|| {
                self.verify_elf_read_only_load_data()
                    .map_err(|error| format!("{error:#}"))
            })
            .as_ref()
            .map_err(|reason| {
                anyhow!("ELF dynamic metadata does not establish read-only LOAD data: {reason}")
            })?;
        Ok((offset, self.read_elf_metadata(address, size)?))
    }

    fn verify_elf_read_only_load_data(&self) -> Result<()> {
        use elf::*;
        let Some((bytes, endian)) = self.elf_dynamic_bytes()? else {
            return Ok(());
        };
        let mut flags = None;
        for row in bytes.chunks_exact(16) {
            match DynamicTag(u64_at(row, 0, endian)? as i64) {
                DT_NULL => return Ok(()),
                DT_TEXTREL => bail!("ELF declares text relocations"),
                DT_FLAGS => {
                    let value = u64_at(row, 8, endian)?;
                    if value & DF_TEXTREL.0 != 0
                        || flags.replace(value).is_some_and(|prior| prior != value)
                    {
                        bail!("ELF declares text relocations or conflicting dynamic flags");
                    }
                }
                _ => {}
            }
        }
        bail!("ELF dynamic region lacks a terminator")
    }

    fn read_elf_metadata(&self, address: u64, size: u64) -> Result<Vec<u8>> {
        let offset = self
            .info
            .segments
            .iter()
            .find_map(|segment| segment_file_offset(segment, address, size))
            .context("ELF metadata lacks a complete file-backed LOAD mapping")?;
        let end = address
            .checked_add(size)
            .context("ELF metadata address overflow")?;
        for segment in &self.info.segments {
            let overlap_start = address.max(segment.address);
            let overlap_end = end.min(segment.address.saturating_add(segment.memory_size));
            if overlap_start < overlap_end
                && segment_file_offset(segment, overlap_start, overlap_end - overlap_start)
                    != Some(offset + (overlap_start - address))
            {
                bail!("ELF metadata has an ambiguous LOAD mapping");
            }
        }
        let mut bytes = vec![0; size as usize];
        let mut file = self
            .file
            .lock()
            .map_err(|_| anyhow!("file lock poisoned"))?;
        file.seek(SeekFrom::Start(offset))?;
        file.read_exact(&mut bytes)?;
        Ok(bytes)
    }

    fn has_file_mapping(&self, address: u64, size: u64, offset: Option<u64>) -> bool {
        self.info.segments.iter().any(|segment| {
            address.checked_sub(segment.address).is_some_and(|delta| {
                delta.checked_add(size).is_some_and(|end| {
                    end <= segment.file_size.min(segment.memory_size)
                        && offset.is_none_or(|expected| {
                            segment.file_offset.checked_add(delta) == Some(expected)
                        })
                })
            })
        })
    }

    /// Extent totals require an unambiguous projection from executable
    /// virtual ranges to files. This check does not change code lookup.
    pub(crate) fn extent_coverage_backing_issue(&self) -> Option<&'static str> {
        if self.high_vm_segments.iter().any(|&index| {
            self.info.segments.get(index).is_some_and(|segment| {
                segment.executable
                    && segment.file_size != 0
                    && segment.file_size < segment.memory_size
            })
        }) {
            return Some("An executable Mach-O segment has shifted file backing (SG_HIGHVM).");
        }
        let mut executable = self
            .info
            .segments
            .iter()
            .enumerate()
            .filter(|(_, segment)| {
                segment.executable && segment.file_size.min(segment.memory_size) != 0
            });
        let Some(first) = executable.next() else {
            return None;
        };
        let end = |segment: &Segment| {
            segment
                .address
                .checked_add(segment.file_size.min(segment.memory_size))
        };
        let Some(second) = executable.next() else {
            return end(first.1)
                .is_none()
                .then_some("An executable backing range overflows.");
        };
        let mut sorted = vec![first, second];
        sorted.extend(executable);
        sorted.sort_unstable_by_key(|(_, segment)| segment.address);
        let mut previous: Option<(&Segment, u64, u32)> = None;
        for (index, segment) in sorted {
            let Some(end) = end(segment) else {
                return Some("An executable backing range overflows.");
            };
            let Some(source) = self.dyld.as_ref().map_or(Some(0), |dyld| {
                dyld.segments.get(index).and_then(|row| row.source_index)
            }) else {
                return Some("An executable dyld segment has no known backing file.");
            };
            if let Some((prior, limit, prior_source)) = previous
                && segment.address < limit
                && (source != prior_source
                    || prior
                        .file_offset
                        .checked_add(segment.address - prior.address)
                        != Some(segment.file_offset))
            {
                return Some("Executable segments overlap with conflicting file backing.");
            }
            if previous.is_none_or(|(_, limit, _)| end > limit) {
                previous = Some((segment, end, source));
            }
        }
        None
    }

    pub fn is_executable_address(&self, address: u64) -> bool {
        if self
            .fileset_header_range()
            .is_some_and(|range| range.contains(&address))
            || self.is_encrypted_address(address)
            || self
                .cell_code_ranges()
                .or_else(|| self.r5900_code_ranges())
                .is_some_and(|ranges| {
                    !ranges
                        .get(ranges.partition_point(|range| range.end <= address))
                        .is_some_and(|range| range.contains(&address))
                })
        {
            return false;
        }
        self.info.segments.iter().any(|segment| {
            segment.executable
                && address >= segment.address
                && address
                    < segment
                        .address
                        .saturating_add(segment.file_size.min(segment.memory_size))
        })
    }

    pub fn read_code(&self, address: u64, max_len: usize) -> Result<Vec<u8>> {
        Ok(self.read_code_evidence(address, max_len)?.bytes)
    }

    pub(crate) fn read_code_evidence(&self, address: u64, max_len: usize) -> Result<MappedBytes> {
        let (source_index, offset, available) = self.code_read_range(address, max_len)?;
        let mut bytes = vec![0; available];
        self.read_source(source_index, offset, &mut bytes)
            .with_context(|| format!("reading {} at 0x{address:x}", self.path.display()))?;
        Ok(MappedBytes {
            address,
            source_index,
            file_offset: offset,
            bytes,
        })
    }

    /// [`Self::read_code`] into the caller's buffer, without an allocation:
    /// at most `buffer.len()` bytes, the ones it returns.
    pub(crate) fn read_code_into<'a>(
        &self,
        address: u64,
        buffer: &'a mut [u8],
    ) -> Result<&'a [u8]> {
        let (source_index, offset, available) = self.code_read_range(address, buffer.len())?;
        let bytes = &mut buffer[..available];
        self.read_source(source_index, offset, bytes)
            .with_context(|| format!("reading {} at 0x{address:x}", self.path.display()))?;
        Ok(bytes)
    }

    /// [`Self::read_code`] into `bytes`, reusing its allocation.
    pub(crate) fn read_code_reusing(
        &self,
        address: u64,
        max_len: usize,
        mut bytes: Vec<u8>,
    ) -> Result<Vec<u8>> {
        let (source_index, offset, available) = self.code_read_range(address, max_len)?;
        bytes.clear();
        bytes.resize(available, 0);
        self.read_source(source_index, offset, &mut bytes)
            .with_context(|| format!("reading {} at 0x{address:x}", self.path.display()))?;
        Ok(bytes)
    }

    /// The source file, file offset and length of a code read of at most
    /// `max_len` bytes at `address`, or why there is none.
    fn code_read_range(&self, address: u64, max_len: usize) -> Result<(u32, u64, usize)> {
        if max_len == 0 || max_len > 64 * 1024 {
            bail!("code read size must be between 1 and 65536 bytes");
        }
        if self
            .fileset_header_range()
            .is_some_and(|range| range.contains(&address))
        {
            bail!("0x{address:x} belongs to the embedded Mach-O header or load commands");
        }
        if let Some(encryption) = self.encryption_at(address) {
            bail!(
                "unsupported: 0x{address:x} is in an encrypted Mach-O range; {}",
                encryption.reason
            );
        }
        let scope_available =
            if let Some(ranges) = self.cell_code_ranges().or_else(|| self.r5900_code_ranges()) {
                let range = ranges
                    .get(ranges.partition_point(|range| range.end <= address))
                    .filter(|range| range.contains(&address))
                    .context("address is outside the verified executable sections")?;
                (range.end - address).min(max_len as u64)
            } else {
                max_len as u64
            };
        let (index, segment) = self
            .info
            .segments
            .iter()
            .enumerate()
            .filter(|(_, segment)| {
                segment.executable
                    && address >= segment.address
                    && address
                        < segment
                            .address
                            .saturating_add(segment.file_size.min(segment.memory_size))
            })
            .max_by_key(|(_, segment)| {
                segment
                    .address
                    .saturating_add(segment.file_size.min(segment.memory_size))
            })
            .ok_or_else(|| anyhow!("0x{address:x} is not in file-backed executable memory"))?;
        let delta = address - segment.address;
        let available =
            (segment.file_size.min(segment.memory_size) - delta).min(scope_available) as usize;
        let offset = segment
            .file_offset
            .checked_add(delta)
            .context("file offset overflow")?;
        // A read that starts in clear bytes stops at the first ciphertext
        // byte. The start itself was refused above when it is encrypted.
        let available = self
            .next_encrypted_address(address)
            .and_then(|next| usize::try_from(next - address).ok())
            .map_or(available, |clear| available.min(clear));
        let source_index = match &self.dyld {
            Some(dyld) => dyld
                .segments
                .get(index)
                .and_then(|source| source.source_index)
                .context("dyld executable segment has no source file")?,
            None => 0,
        };
        Ok((source_index, offset, available))
    }

    /// Read file-backed bytes of one readable, non-executable segment for a
    /// data scan: at most `max_len` bytes from `delta` bytes into it.
    pub(crate) fn read_data_chunk(
        &self,
        index: usize,
        delta: u64,
        max_len: usize,
    ) -> Result<Vec<u8>> {
        let segment = self
            .info
            .segments
            .get(index)
            .context("data scan segment does not exist")?;
        let backed = segment.file_size.min(segment.memory_size);
        if !segment.readable
            || segment.executable
            || delta >= backed
            || max_len == 0
            || max_len > 64 * 1024
            || self.high_vm_segments.contains(&index)
            || self.is_encrypted_address(segment.address.saturating_add(delta))
        {
            bail!("data scan read is outside a readable file-backed data segment");
        }
        let source_index = match &self.dyld {
            Some(dyld) => dyld
                .segments
                .get(index)
                .and_then(|source| source.source_index)
                .context("data scan segment has no source file")?,
            None => 0,
        };
        let offset = segment
            .file_offset
            .checked_add(delta)
            .context("file offset overflow")?;
        let mut bytes = vec![0; (backed - delta).min(max_len as u64) as usize];
        self.read_source(source_index, offset, &mut bytes)
            .with_context(|| format!("reading {} for a data scan", self.path.display()))?;
        // Cache-aware dyld views scan decoded slide-info pointer targets.
        if let Some(cache) = self.dyld.as_ref().and_then(|dyld| dyld.cache.as_ref()) {
            cache.fix_data(segment.address + delta, &mut bytes)?;
        }
        Ok(bytes)
    }

    /// Read verbatim file bytes within one readable image segment at its preferred VM address.
    pub fn read_mapped_bytes(&self, address: u64, length: usize) -> Result<MappedBytes> {
        self.read_mapped_range(address, length, false)
    }

    /// Read up to `limit` bytes, stopping at the end of a file-backed segment.
    pub fn read_mapped_prefix(&self, address: u64, limit: usize) -> Result<MappedBytes> {
        self.read_mapped_range(address, limit, true)
    }

    fn read_mapped_range(
        &self,
        address: u64,
        length: usize,
        allow_short: bool,
    ) -> Result<MappedBytes> {
        if !(1..=MAX_MAPPED_BYTE_READ).contains(&length) {
            bail!("mapped byte read size must be between 1 and {MAX_MAPPED_BYTE_READ} bytes");
        }
        let end = address
            .checked_add(length as u64)
            .context("mapped byte read address range overflows")?;
        let end = if allow_short {
            let bound = self
                .info
                .segments
                .iter()
                .filter_map(|segment| {
                    let backed = segment.file_size.min(segment.memory_size);
                    let backed_end = segment.address.checked_add(backed)?;
                    (segment.readable && (segment.address..backed_end).contains(&address))
                        .then_some(backed_end)
                })
                .max()
                .with_context(|| format!("0x{address:x} is outside readable file-backed memory"))?;
            end.min(bound)
        } else {
            end
        };
        let mut mapping = None;
        let mut fully_mapped = false;
        for (index, segment) in self.info.segments.iter().enumerate() {
            if segment.memory_size == 0 || segment.address >= end {
                continue;
            }
            let segment_end = segment
                .address
                .checked_add(segment.memory_size)
                .context("image segment address range overflows")?;
            if segment_end <= address {
                continue;
            }
            if !segment.readable {
                bail!("mapped byte read intersects an unreadable image segment");
            }
            if self.high_vm_segments.contains(&index) {
                bail!("mapped byte read intersects unsupported Mach-O SG_HIGHVM backing");
            }
            let source_index = match &self.dyld {
                Some(dyld) => dyld
                    .segments
                    .get(index)
                    .and_then(|source| source.source_index)
                    .context("mapped byte read intersects unavailable dyld segment backing")?,
                None => 0,
            };
            let overlap_start = address.max(segment.address);
            let overlap_end = end.min(segment_end);
            let overlap_offset =
                segment_file_offset(segment, overlap_start, overlap_end - overlap_start).context(
                    "mapped byte read intersects an image segment without complete file backing",
                )?;
            // Matching source offsets at the request start prove equivalent mappings across overlaps.
            let offset = overlap_offset
                .checked_sub(overlap_start - address)
                .context("mapped byte read spans incompatible file offsets")?;
            if mapping.is_some_and(|current| current != (source_index, offset)) {
                bail!("mapped byte read intersects conflicting image segment mappings");
            }
            mapping = Some((source_index, offset));
            fully_mapped |= segment.address <= address && end <= segment_end;
        }
        let (source_index, file_offset) = mapping.filter(|_| fully_mapped).with_context(|| {
            format!(
                "0x{address:x}..0x{end:x} is outside a single readable file-backed image segment"
            )
        })?;
        let length = end - address;
        file_offset
            .checked_add(length)
            .context("mapped byte read file range overflows")?;
        let mut bytes = vec![0; length as usize];
        self.read_source(source_index, file_offset, &mut bytes)
            .with_context(|| format!("reading {} at 0x{address:x}", self.path.display()))?;
        Ok(MappedBytes {
            address,
            source_index,
            file_offset,
            bytes,
        })
    }

    /// Buffer positional reads while analyzing a stored Mach-O.
    /// Fixups and names scan many adjacent slots in the same backing file.
    pub(crate) fn buffer_stored_macho_reads(&mut self) {
        if self.info.format == "macho"
            && self.dyld.is_none()
            && self.fileset_header.is_none()
            && let Ok(file) = self.file.get_mut()
        {
            file.buffer_positional_reads(self.macho_slice.as_ref());
        }
    }

    pub(crate) fn read_source(
        &self,
        source_index: u32,
        offset: u64,
        bytes: &mut [u8],
    ) -> Result<()> {
        if let Some(slice) = &self.macho_slice
            && (offset < slice.start
                || offset
                    .checked_add(bytes.len() as u64)
                    .is_none_or(|end| end > slice.end))
        {
            bail!("read extends beyond the selected Mach-O slice");
        }
        let source = self.source_file(source_index)?;
        let mut file = source.lock().map_err(|_| anyhow!("file lock poisoned"))?;
        file.read_exact_at(offset, bytes)?;
        Ok(())
    }

    fn source_file(&self, source_index: u32) -> Result<&Mutex<ImageInput>> {
        if source_index == 0 {
            return Ok(&self.file);
        }
        self.dyld
            .as_ref()
            .and_then(|dyld| dyld.companions.get(&source_index))
            .context("dyld segment source file is unavailable")
    }

    pub(crate) fn source_size(&self, source_index: u32) -> Result<u64> {
        let file = self
            .source_file(source_index)?
            .lock()
            .map_err(|_| anyhow!("file lock poisoned"))?;
        Ok(file.len()?)
    }

    pub(crate) fn fileset_header_range(&self) -> Option<&Range<u64>> {
        self.fileset_header
            .as_ref()
            .map(|header| &header.vm_range)
            .or_else(|| self.dyld.as_ref().map(|dyld| &dyld.header_range))
    }

    /// Kernelcache naming (kernel_symbols): the file holding a thin Mach-O
    /// or a fileset member's whole collection, when that file may be a
    /// kernelcache. Slices and dyld cache images never are.
    pub(crate) fn kernelcache_backing(&self) -> Option<&Path> {
        (self.info.format == "macho" && self.macho_slice.is_none() && self.dyld.is_none())
            .then_some(self.path.as_path())
    }
}

fn segment_file_offset(segment: &Segment, address: u64, size: u64) -> Option<u64> {
    let delta = address.checked_sub(segment.address)?;
    if delta.checked_add(size)? > segment.file_size.min(segment.memory_size) {
        return None;
    }
    segment.file_offset.checked_add(delta)
}

fn ranges_overlap(range: Range<u64>, start: u64, size: u64) -> bool {
    range.start.max(start) < range.end.min(start.saturating_add(size))
}

/// Verify normal PE image section mappings and exclude loader fixup metadata.
fn verify_pe_static_table<'data, R: ReadRef<'data>>(
    image: &object::read::pe::PeFile64<'data, R>,
    address: u64,
    size: u64,
    file_len: u64,
) -> Result<u64> {
    let endian = object::LittleEndian;
    let headers = image.nt_headers();
    let coff = &headers.file_header;
    let optional = &headers.optional_header;
    if !matches!(
        coff.machine.get(endian),
        pe::IMAGE_FILE_MACHINE_AMD64 | pe::IMAGE_FILE_MACHINE_ARM64
    ) || !coff
        .characteristics
        .get(endian)
        .contains(pe::IMAGE_FILE_EXECUTABLE_IMAGE)
    {
        bail!("static PE tables require a linked x86-64 or ARM64 image");
    }
    let section_alignment = u64::from(optional.section_alignment.get(endian));
    let file_alignment = u64::from(optional.file_alignment.get(endian));
    let image_base = optional.image_base.get(endian);
    let image_size = u64::from(optional.size_of_image.get(endian));
    let header_size = u64::from(optional.size_of_headers.get(endian));
    let sections = image.section_table();
    let section_table_end = u64::from(image.dos_header().nt_headers_offset())
        + 4
        + size_of::<pe::ImageFileHeader>() as u64
        + u64::from(coff.size_of_optional_header.get(endian))
        + sections.len() as u64 * size_of::<pe::ImageSectionHeader>() as u64;
    if section_alignment < 4096
        || !section_alignment.is_power_of_two()
        || !(512..=65536).contains(&file_alignment)
        || !file_alignment.is_power_of_two()
        || file_alignment > section_alignment
        || !image_base.is_multiple_of(65536)
        || image_base.checked_add(image_size).is_none()
        || !image_size.is_multiple_of(section_alignment)
        || !(section_table_end..=file_len.min(image_size)).contains(&header_size)
        || !header_size.is_multiple_of(file_alignment)
    {
        bail!("unsupported PE image alignment or header geometry");
    }
    let start = address
        .checked_sub(image_base)
        .context("table precedes PE image base")?;
    let end = start.checked_add(size).context("PE table RVA overflow")?;
    if start < header_size || end > image_size {
        bail!("table is outside PE section data");
    }
    // These directories describe metadata without loader writes into the image.
    // Base relocations, imports, TLS, and load configuration can target other
    // sections. Require their absence until their destinations are verified.
    for (index, directory) in image.data_directories().enumerate() {
        if (directory.virtual_address.get(endian) != 0 || directory.size.get(endian) != 0)
            && !matches!(
                index,
                pe::IMAGE_DIRECTORY_ENTRY_EXPORT
                    | pe::IMAGE_DIRECTORY_ENTRY_RESOURCE
                    | pe::IMAGE_DIRECTORY_ENTRY_EXCEPTION
                    | pe::IMAGE_DIRECTORY_ENTRY_SECURITY
                    | pe::IMAGE_DIRECTORY_ENTRY_DEBUG
            )
        {
            bail!("unsupported PE loader data directory {index}");
        }
    }
    let mut mapping = None;
    let mut previous_vm_end = header_size;
    let mut previous_raw_end = header_size;
    for section in sections.iter() {
        let vm = u64::from(section.virtual_address.get(endian));
        let vm_size = u64::from(section.virtual_size.get(endian));
        let raw = u64::from(section.pointer_to_raw_data.get(endian));
        let raw_size = u64::from(section.size_of_raw_data.get(endian));
        let mapped_size = vm_size.max(raw_size).next_multiple_of(section_alignment);
        if vm < previous_vm_end
            || !vm.is_multiple_of(section_alignment)
            || vm + mapped_size > image_size
            || section.number_of_relocations.get(endian) != 0
            || section.pointer_to_relocations.get(endian) != 0
        {
            bail!("unsupported PE section geometry");
        }
        previous_vm_end = vm + mapped_size;
        if raw_size != 0 {
            if raw < previous_raw_end
                || !raw.is_multiple_of(file_alignment)
                || !raw_size.is_multiple_of(file_alignment)
                || raw + raw_size > file_len
            {
                bail!("unsupported or ambiguous PE raw section geometry");
            }
            previous_raw_end = raw + raw_size;
        }
        if !ranges_overlap(start..end, vm, mapped_size) {
            continue;
        }
        let flags = section.characteristics.get(endian);
        let required = pe::IMAGE_SCN_MEM_READ | pe::IMAGE_SCN_CNT_INITIALIZED_DATA;
        let excluded = pe::IMAGE_SCN_MEM_WRITE
            | pe::IMAGE_SCN_MEM_EXECUTE
            | pe::IMAGE_SCN_MEM_DISCARDABLE
            | pe::IMAGE_SCN_MEM_SHARED
            | pe::IMAGE_SCN_CNT_UNINITIALIZED_DATA;
        if !flags.contains(required)
            || (flags & excluded).0 != 0
            || start < vm
            || end > vm + vm_size.min(raw_size)
        {
            bail!("table lacks a unique complete read-only PE data mapping");
        }
        mapping = Some(raw + (start - vm));
    }
    mapping.context("table lacks a PE data mapping")
}

/// Locations of a PE32+ image the Windows loader or the delay-load helper
/// writes, as RVA ranges: every data directory's own bytes, every base
/// relocation's target, the import and delay-import address tables and
/// module handle slots, the TLS index slot, and every in-image pointer slot
/// of the load configuration (the security cookie and the control-flow
/// guard function pointers among them). Bounded by `MAX_PE_LOADER_WRITES`.
fn pe_loader_writes<'data, R: ReadRef<'data>>(
    image: &object::read::pe::PeFile64<'data, R>,
    data: R,
) -> Result<Vec<Range<u64>>> {
    pe_loader_write_ranges(image, data, true, MAX_PE_LOADER_WRITES)
}

/// `writes` as the overlap test of [`verify_pe_dispatch_table`] reads them:
/// sorted, with each run of nonempty ranges that overlap or touch made one.
/// A table overlaps the union of a run exactly when it overlaps one of its
/// ranges. An empty range is kept as it is. A large image's relocations
/// come to tens of thousands of ranges, most of them adjacent slots.
fn merge_loader_writes(mut writes: Vec<Range<u64>>) -> Vec<Range<u64>> {
    writes.sort_unstable_by_key(|range| (range.start, range.end));
    writes.dedup_by(|later, kept| {
        let joined = !later.is_empty() && !kept.is_empty() && later.start <= kept.end;
        if joined {
            kept.end = kept.end.max(later.end);
        }
        joined
    });
    writes.shrink_to_fit();
    writes
}

/// Loader writes every reader up to sweep v124 collects before it gives up
/// on the image's loader metadata.
const MAX_PE_LOADER_WRITES: usize = 1 << 20;

fn pe_loader_write_ranges<'data, R: ReadRef<'data>>(
    image: &object::read::pe::PeFile64<'data, R>,
    data: R,
    reserve_exception_directory: bool,
    max_writes: usize,
) -> Result<Vec<Range<u64>>> {
    const MAX_THUNKS: usize = 1 << 16;
    let endian = object::LittleEndian;
    let optional = &image.nt_headers().optional_header;
    let image_base = optional.image_base.get(endian);
    let image_size = u64::from(optional.size_of_image.get(endian));
    let sections = image.section_table();
    let directories = image.data_directories();
    // Exactly `len` bytes at an RVA. `pe_data_at` would read the rest of
    // the section, which the bounded reader's budget does not allow for
    // every slot of a large image.
    let read = |rva: u32, len: u32| -> Option<&'data [u8]> {
        let (offset, available) = sections.pe_file_range_at(rva)?;
        (available >= len)
            .then(|| data.read_bytes_at(u64::from(offset), u64::from(len)).ok())
            .flatten()
    };
    let mut writes = Vec::new();
    let push = |writes: &mut Vec<Range<u64>>, start: u64, len: u64| -> Result<()> {
        if writes.len() >= max_writes {
            bail!("PE loader metadata exceeds static table limits");
        }
        writes.push(start..start.saturating_add(len));
        Ok(())
    };
    for (index, directory) in directories.iter().enumerate() {
        let rva = u64::from(directory.virtual_address.get(endian));
        let size = u64::from(directory.size.get(endian));
        if index != pe::IMAGE_DIRECTORY_ENTRY_SECURITY
            && (reserve_exception_directory || index != pe::IMAGE_DIRECTORY_ENTRY_EXCEPTION)
            && (rva != 0 || size != 0)
        {
            push(&mut writes, rva, size.max(1))?;
        }
    }
    if let Some(mut blocks) = directories.relocation_blocks(data, &sections)? {
        while let Some(block) = blocks.next()? {
            for relocation in block {
                let width = match relocation.typ {
                    pe::IMAGE_REL_BASED_ABSOLUTE => continue,
                    pe::IMAGE_REL_BASED_HIGH | pe::IMAGE_REL_BASED_LOW => 2,
                    pe::IMAGE_REL_BASED_HIGHLOW => 4,
                    // DIR64 and every type this check does not size.
                    _ => 8,
                };
                push(&mut writes, u64::from(relocation.virtual_address), width)?;
            }
        }
    }
    // A thunk array whose start has no section data lies in memory no
    // table bytes come from; its first slot still counts as written.
    let pointer_slots = |rva: u64| -> Result<Vec<u64>> {
        let Ok(start) = u32::try_from(rva) else {
            return Ok(vec![rva]);
        };
        if read(start, 8).is_none() {
            return Ok(vec![rva]);
        }
        let mut slots = Vec::new();
        let mut at = rva;
        for _ in 0..MAX_THUNKS {
            let Some(value) = u32::try_from(at).ok().and_then(|at| read(at, 8)) else {
                break;
            };
            slots.push(at);
            if u64::from_le_bytes(value.try_into().expect("eight bytes")) == 0 {
                break;
            }
            at += 8;
        }
        Ok(slots)
    };
    if max_writes > MAX_PE_LOADER_WRITES {
        // The reader of an image of any size. `import_table` reads the whole
        // section that holds the import directory, which in a large image is
        // an `.rdata` of more than one metadata read (8 MiB), and so refuses
        // every such image. Read each 20-byte descriptor on its own, with
        // the same end (a descriptor of zeros) and the same refusal of a
        // table that has none.
        const MAX_DESCRIPTORS: u32 = 4096;
        let imports = directories
            .get(pe::IMAGE_DIRECTORY_ENTRY_IMPORT)
            .map(|imports| imports.virtual_address.get(endian))
            .filter(|rva| *rva != 0);
        if let Some(start) = imports {
            let mut ended = false;
            for index in 0..MAX_DESCRIPTORS {
                let fields = start
                    .checked_add(index * 20)
                    .and_then(|descriptor| read(descriptor, 20))
                    .context("PE import descriptor outside section data")?;
                if fields.iter().all(|byte| *byte == 0) {
                    ended = true;
                    break;
                }
                let first = u64::from(u32::from_le_bytes(
                    fields[16..20].try_into().expect("four bytes"),
                ));
                if first != 0 {
                    for slot in pointer_slots(first)? {
                        push(&mut writes, slot, 8)?;
                    }
                }
            }
            if !ended {
                bail!("PE import directory has no end within {MAX_DESCRIPTORS} descriptors");
            }
        }
    } else if let Some(imports) = image.import_table()? {
        let mut descriptors = imports.descriptors()?;
        while let Some(descriptor) = descriptors.next()? {
            let first = u64::from(descriptor.first_thunk.get(endian));
            if first != 0 {
                for slot in pointer_slots(first)? {
                    push(&mut writes, slot, 8)?;
                }
            }
        }
    }
    let delay = directories.get(pe::IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT);
    if let Some(delay) = delay.filter(|delay| delay.virtual_address.get(endian) != 0) {
        let start = delay.virtual_address.get(endian);
        let count = (delay.size.get(endian) / 32).min(4096);
        for index in 0..count {
            // The directory RVA is the file's: a descriptor whose RVA
            // would pass 2^32 ends the table instead of wrapping to another.
            let Some(fields) = start
                .checked_add(index * 32)
                .and_then(|descriptor| read(descriptor, 32))
            else {
                break;
            };
            let field = |offset: usize| {
                u64::from(u32::from_le_bytes(
                    fields[offset..offset + 4].try_into().expect("four bytes"),
                ))
            };
            if field(4) == 0 {
                break;
            }
            // Without the RVA attribute (bit 0) the descriptor holds
            // virtual addresses, as Visual C++ 6 wrote them.
            let rva = |value: u64| {
                if field(0) & 1 == 0 {
                    value.wrapping_sub(image_base)
                } else {
                    value
                }
            };
            push(&mut writes, rva(field(8)), 8)?;
            if field(12) != 0 {
                for slot in pointer_slots(rva(field(12)))? {
                    push(&mut writes, slot, 8)?;
                }
            }
        }
    }
    let in_image = |va: u64| va.checked_sub(image_base).filter(|rva| *rva < image_size);
    let tls = directories.get(pe::IMAGE_DIRECTORY_ENTRY_TLS);
    // The TLS index slot is writable data, which a table never is; an
    // unreadable TLS directory only loses that slot, not a table's bytes.
    if let Some(fields) = tls
        .filter(|tls| tls.virtual_address.get(endian) != 0)
        .and_then(|tls| read(tls.virtual_address.get(endian), 24))
    {
        let index = u64::from_le_bytes(fields[16..24].try_into().expect("eight bytes"));
        if let Some(rva) = in_image(index) {
            push(&mut writes, rva, 4)?;
        }
    }
    let config = directories.get(pe::IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG);
    if let Some(config) = config.filter(|config| config.virtual_address.get(endian) != 0) {
        let start = config.virtual_address.get(endian);
        let declared = read(start, 4)
            .map(|size| u32::from_le_bytes(size.try_into().expect("four bytes")))
            .context("PE load configuration outside section data")?;
        let length = declared.min(0x400);
        let bytes = (1..=length)
            .rev()
            .find_map(|length| read(start, length))
            .context("truncated PE load configuration")?;
        let length = bytes.len();
        for offset in (8..length.saturating_sub(7)).step_by(8) {
            let value = u64::from_le_bytes(bytes[offset..offset + 8].try_into().expect("eight"));
            if let Some(rva) = in_image(value) {
                push(&mut writes, rva, 8)?;
            }
        }
    }
    Ok(writes)
}

/// The file offset of a static dispatch table in a PE32+ image whose loader
/// metadata does not write it. See [`Image::read_static_dispatch_table`].
fn verify_pe_dispatch_table<'data, R: ReadRef<'data>>(
    image: &object::read::pe::PeFile64<'data, R>,
    loader_writes: &[Range<u64>],
    address: u64,
    size: u64,
    file_len: u64,
) -> Result<u64> {
    let endian = object::LittleEndian;
    let optional = &image.nt_headers().optional_header;
    let coff = &image.nt_headers().file_header;
    if !matches!(
        coff.machine.get(endian),
        pe::IMAGE_FILE_MACHINE_AMD64 | pe::IMAGE_FILE_MACHINE_ARM64
    ) || !coff
        .characteristics
        .get(endian)
        .contains(pe::IMAGE_FILE_EXECUTABLE_IMAGE)
    {
        bail!("static PE tables require a linked x86-64 or ARM64 image");
    }
    let image_base = optional.image_base.get(endian);
    let image_size = u64::from(optional.size_of_image.get(endian));
    let header_size = u64::from(optional.size_of_headers.get(endian));
    let start = address
        .checked_sub(image_base)
        .context("table precedes PE image base")?;
    let end = start.checked_add(size).context("PE table RVA overflow")?;
    if start < header_size || end > image_size {
        bail!("table is outside PE section data");
    }
    if loader_writes
        .iter()
        .any(|write| write.start < end && start < write.end)
    {
        bail!("the PE loader writes bytes of the table");
    }
    let mut mapping = None;
    for section in image.section_table().iter() {
        let vm = u64::from(section.virtual_address.get(endian));
        let vm_size = u64::from(section.virtual_size.get(endian));
        let raw = u64::from(section.pointer_to_raw_data.get(endian));
        let raw_size = u64::from(section.size_of_raw_data.get(endian));
        if !ranges_overlap(start..end, vm, vm_size.max(raw_size)) {
            continue;
        }
        let flags = section.characteristics.get(endian);
        let excluded = pe::IMAGE_SCN_MEM_WRITE
            | pe::IMAGE_SCN_MEM_DISCARDABLE
            | pe::IMAGE_SCN_MEM_SHARED
            | pe::IMAGE_SCN_CNT_UNINITIALIZED_DATA;
        if mapping.is_some()
            || !flags.contains(pe::IMAGE_SCN_MEM_READ)
            || (flags & excluded).0 != 0
            || section.number_of_relocations.get(endian) != 0
            || start < vm
            || end > vm + vm_size.min(raw_size)
            || raw
                .checked_add(raw_size)
                .is_none_or(|raw_end| raw_end > file_len)
        {
            bail!("table lacks a unique complete read-only PE section mapping");
        }
        mapping = Some(raw + (start - vm));
    }
    mapping.context("table lacks a PE section mapping")
}

fn verify_macho_static_table(
    data: &BoundedObjectRead<'_>,
    mapping: &Segment,
    table: Range<u64>,
    file_table: Range<u64>,
    fixups: Option<&crate::macho_fixups::FixupTable>,
    read_only_after_fixups: bool,
    dylinker: bool,
) -> Result<()> {
    use macho::*;
    let endian = object::LittleEndian;
    // With decoded fixups, dyld's writes are known: the table is readable
    // when the decoding is exhaustive (the bytes it writes are then
    // substituted, or refused, by `macho_fixups::static_table_bytes`).
    let fixups_decoded = fixups.is_some_and(|fixups| fixups.is_exhaustive());
    let header = MachHeader64::parse(data, 0)?;
    if header.endian()? != endian
        || header.cputype(endian) != CPU_TYPE_ARM64
        || !(matches!(header.filetype(endian), MH_EXECUTE | MH_DYLIB)
            // A dynamic linker's dispatch read (`dylinker`): its table
            // lies in a segment without write protection whose bytes the
            // decoded fixups prove dyld does not write, as for any image.
            || (dylinker
                && header.filetype(endian) == MH_DYLINKER
                && fixups.is_some()
                && !read_only_after_fixups))
        || header.flags(endian).contains(MH_DYLIB_IN_CACHE)
    {
        bail!("static table reads require a linked little-endian AArch64 Mach-O image");
    }
    if read_only_after_fixups
        && (header.filetype(endian) != MH_EXECUTE || !header.flags(endian).contains(MH_DYLDLINK))
    {
        bail!("post-fixup read-only protection requires a dyld-linked Mach-O executable");
    }
    let command_size = u64::from(header.sizeofcmds(endian));
    if file_table.start < size_of::<MachHeader64<object::LittleEndian>>() as u64 + command_size {
        bail!("Mach-O table overlaps the image header or load commands");
    }
    let mut commands = header.load_commands(endian, data, 0)?;
    let mut command_bytes = 0_u64;
    let mut found_segment = false;
    let mut found_section = false;
    let mut found_dylinker = false;
    let mapping_offset = mapping
        .file_offset
        .checked_sub(data.file_base())
        .context("Mach-O segment precedes slice")?;
    while let Some(command) = commands.next()? {
        command_bytes += u64::from(command.cmdsize());
        if command.cmdsize() % 8 != 0 {
            bail!("unaligned Mach-O load command");
        }
        if let Some((segment, section_data)) = command.segment_64()? {
            let vm = segment.vmaddr.get(endian);
            let vm_size = segment.vmsize.get(endian);
            let file = segment.fileoff.get(endian);
            let file_size = segment.filesize.get(endian);
            let vm_end = vm
                .checked_add(vm_size)
                .context("Mach-O segment address overflow")?;
            let file_end = file
                .checked_add(file_size)
                .context("Mach-O segment file offset overflow")?;
            if file_size > vm_size {
                // The internal Go linker emits a file-only __DWARF segment.
                // It contributes no runtime mapping or bytes to this table.
                if read_only_after_fixups
                    && segment.name() == b"__DWARF"
                    && vm_size == 0
                    && segment.maxprot.get(endian).0 == 0
                    && segment.initprot.get(endian).0 == 0
                    && segment.flags.get(endian).0 == 0
                    && data.len().is_ok_and(|len| file_end <= len)
                    && !ranges_overlap(file_table.clone(), file, file_size)
                {
                    continue;
                }
                bail!("Mach-O segment file size exceeds its memory size");
            }
            let overlaps_mapping = ranges_overlap(table.clone(), vm, vm_size)
                || ranges_overlap(file_table.clone(), file, file_size);
            if overlaps_mapping {
                let prot = segment.initprot.get(endian);
                let flags = segment.flags.get(endian);
                let acceptable_protections = if read_only_after_fixups {
                    segment.name() == b"__DATA_CONST"
                        && flags.contains(SG_READ_ONLY)
                        && !prot.contains(VM_PROT_EXECUTE)
                } else {
                    !prot.contains(VM_PROT_WRITE)
                };
                if found_segment
                    || (vm, vm_size, file, file_size)
                        != (
                            mapping.address,
                            mapping.memory_size,
                            mapping_offset,
                            mapping.file_size,
                        )
                    || !prot.contains(VM_PROT_READ)
                    || !acceptable_protections
                    || flags.0 & (SG_HIGHVM.0 | SG_FVMLIB.0 | SG_PROTECTED_VERSION_1.0) != 0
                {
                    bail!("Mach-O table has conflicting or unsupported segment mappings");
                }
                found_segment = true;
            }
            let sections = segment.sections(endian, section_data)?;
            for item in segment.section_offsets(endian, sections) {
                let (section, section_offset) = item?;
                let section_vm = section.addr.get(endian);
                let section_size = section.size.get(endian);
                let section_end = section_vm
                    .checked_add(section_size)
                    .context("Mach-O section address overflow")?;
                let section_file_size = section.file_size(endian).unwrap_or(0);
                let section_file_end = section_offset
                    .checked_add(section_file_size)
                    .context("Mach-O section file offset overflow")?;
                let flags = section.flags.get(endian);
                if section.nreloc.get(endian) != 0
                    || flags.0 & (S_ATTR_EXT_RELOC.0 | S_ATTR_LOC_RELOC.0) != 0
                {
                    bail!("Mach-O section relocation metadata prevents a static table read");
                }
                if !ranges_overlap(table.clone(), section_vm, section_size)
                    && !ranges_overlap(file_table.clone(), section_offset, section_file_size)
                {
                    continue;
                }
                if found_section
                    || !overlaps_mapping
                    || section.segname != segment.segname
                    || flags.typ() != S_REGULAR
                    // Dispatch reads (fixups given) also accept a table in a
                    // read-only code section, where clang places arm64e's
                    // hardened jump tables, as the PE dispatch read does.
                    || (flags.0 & (S_ATTR_PURE_INSTRUCTIONS.0 | S_ATTR_SOME_INSTRUCTIONS.0) != 0
                        && (fixups.is_none() || read_only_after_fixups))
                    || section_vm < vm
                    || section_end > vm_end
                    || section_offset < file
                    || section_file_end > file_end
                    || section_vm - vm != section_offset - file
                    || table.start < section_vm
                    || table.end > section_end
                    || file_table.end > section_file_end
                {
                    bail!("Mach-O table lacks a unique regular file-backed section");
                }
                found_section = true;
            }
        }
        match command.cmd() {
            LC_SEGMENT => bail!("32-bit segment command in a 64-bit Mach-O image"),
            LC_LOAD_DYLINKER if read_only_after_fixups => {
                let link = command.data::<DylinkerCommand<_>>()?;
                if found_dylinker || command.string(endian, link.name)? != b"/usr/lib/dyld" {
                    bail!("post-fixup read-only protection requires a unique system dyld command");
                }
                found_dylinker = true;
            }
            LC_DYLD_INFO | LC_DYLD_INFO_ONLY => {
                let info = command.data::<DyldInfoCommand<_>>()?;
                if [
                    info.rebase_size,
                    info.bind_size,
                    info.weak_bind_size,
                    info.lazy_bind_size,
                ]
                .iter()
                .any(|size| size.get(endian) != 0)
                    && !fixups_decoded
                {
                    bail!(
                        "Mach-O dyld relocation or binding metadata prevents a static table read"
                    );
                }
            }
            LC_DYLD_CHAINED_FIXUPS => {
                if command
                    .data::<LinkeditDataCommand<_>>()?
                    .datasize
                    .get(endian)
                    != 0
                    && !fixups_decoded
                {
                    bail!("Mach-O chained fixups prevent a static table read");
                }
            }
            LC_DYSYMTAB => {
                let symbols = command.data::<DysymtabCommand<_>>()?;
                if symbols.nextrel.get(endian) != 0 || symbols.nlocrel.get(endian) != 0 {
                    bail!("Mach-O dynamic relocations prevent a static table read");
                }
            }
            LC_ENCRYPTION_INFO => {
                if command
                    .data::<EncryptionInfoCommand32<_>>()?
                    .cryptid
                    .get(endian)
                    != 0
                {
                    bail!("Mach-O encryption prevents a static table read");
                }
            }
            LC_ENCRYPTION_INFO_64 => {
                if command
                    .data::<EncryptionInfoCommand64<_>>()?
                    .cryptid
                    .get(endian)
                    != 0
                {
                    bail!("Mach-O encryption prevents a static table read");
                }
            }
            _ => {}
        }
    }
    if read_only_after_fixups && !found_dylinker {
        bail!("post-fixup read-only protection requires a system dyld command");
    }
    if command_bytes != command_size || !found_segment || !found_section {
        bail!("Mach-O load commands do not establish a static table mapping");
    }
    Ok(())
}

fn arm32_mode_index<'data, R: ReadRef<'data>>(
    object: &object::read::elf::ElfFile32<'data, object::LittleEndian, R>,
    segments: &[Segment],
    file_len: u64,
) -> Result<ArmModeIndex> {
    use object::read::elf::{SectionHeader, Sym};

    const MAX_SECTIONS: usize = 16_384;
    const MAX_SYMBOLS: usize = 250_000;
    let endian = object.endian();
    let symtab = object.elf_symbol_table();
    let dynsym = object.elf_dynamic_symbol_table();
    let raw_sections = object.elf_section_table();
    if raw_sections.len() > MAX_SECTIONS {
        bail!("ARM ELF section table exceeds mode metadata limits");
    }
    for (index, section) in raw_sections.enumerate() {
        let table = match section.sh_type(endian) {
            elf::SHT_SYMTAB => symtab,
            elf::SHT_DYNSYM => dynsym,
            _ => continue,
        };
        let row_size = std::mem::size_of::<elf::Sym32<object::LittleEndian>>() as u32;
        if index != table.section()
            || section.sh_entsize(endian) != row_size
            || !section.sh_size(endian).is_multiple_of(row_size)
        {
            bail!("invalid ARM ELF symbol table dimensions");
        }
    }
    let mut sections = BTreeMap::new();
    let required = elf::SHF_ALLOC | elf::SHF_EXECINSTR;
    for section in object.sections() {
        let SectionFlags::Elf { sh_flags, .. } = section.flags() else {
            continue;
        };
        if section.size() == 0 || sh_flags & required != required {
            continue;
        }
        let Some((offset, size)) = section.file_range() else {
            bail!("ARM ELF executable section has no file backing");
        };
        let start = section.address();
        let end = start + size;
        if sh_flags.contains(elf::SHF_COMPRESSED)
            || size != section.size()
            || end > (1u64 << 32)
            || offset + size > file_len
            || mapped_file_offset(segments, start, size, true) != Some(offset)
        {
            bail!("invalid file mapping for ARM ELF executable section at 0x{start:x}");
        }
        sections.insert(section.index().0, start..end);
    }
    let mut extents: Vec<_> = sections.values().collect();
    extents.sort_unstable_by_key(|extent| extent.start);
    if extents.windows(2).any(|pair| pair[0].end > pair[1].start) {
        bail!("overlapping ARM ELF executable sections");
    }

    let attributes = arm32_elf_attributes(object);
    const EF_ARM_ABI_FLOAT_HARD: u32 = 0x400;
    // `e_flags`, at offset 36 of the ELF32 header (little-endian here).
    let e_flags = object
        .data()
        .read_bytes_at(36, 4)
        .ok()
        .and_then(|bytes| <[u8; 4]>::try_from(bytes).ok())
        .map_or(0, u32::from_le_bytes);
    let vfp_arguments = e_flags & EF_ARM_ABI_FLOAT_HARD != 0
        || attributes.is_some_and(|attributes| attributes.abi_vfp_args == 1);
    let mut index = ArmModeIndex {
        attributes,
        vfp_arguments,
        code_sections: extents.iter().map(|extent| (*extent).clone()).collect(),
        ..ArmModeIndex::default()
    };
    (index.thumb_pointers, index.arm_pointers) =
        arm32_relocated_pointers(object, segments, &extents);
    let mut markers = BTreeMap::new();
    if symtab.len().saturating_add(dynsym.len()) > MAX_SYMBOLS {
        bail!("ARM ELF symbol tables exceed mode metadata limits");
    }
    for table in [symtab, dynsym] {
        if table.is_empty() {
            continue;
        }
        let strings = object.section_by_index(table.string_section())?.data()?;
        if strings.last() != Some(&0) {
            bail!("unterminated ARM ELF string table");
        }
        for (row, symbol) in table.enumerate().skip(1) {
            let Some(section) = table.symbol_section(endian, symbol, row)? else {
                continue;
            };
            let Some(extent) = sections.get(&section.0) else {
                continue;
            };
            let value = u64::from(symbol.st_value(endian));
            let size = u64::from(symbol.st_size(endian));
            let kind = symbol.st_type();
            if matches!(kind, elf::STT_FUNC | elf::STT_GNU_IFUNC) {
                let address = value & !1;
                let mode = arm32_pointer_mode(value);
                if address >= extent.start
                    && address + size.max(arm32_min_width(mode)) <= extent.end
                    && address.is_multiple_of(arm32_min_width(mode))
                {
                    index
                        .symbols
                        .entry(address)
                        .and_modify(|existing| {
                            if *existing != Some(mode) {
                                *existing = None;
                            }
                        })
                        .or_insert(Some(mode));
                }
            }
            let name = strings
                .get(symbol.st_name(endian) as usize..)
                .context("invalid ARM ELF symbol name offset")?;
            let Some(location) = arm32_mapping_symbol(name) else {
                continue;
            };
            if kind != elf::STT_NOTYPE
                || symbol.st_bind() != elf::STB_LOCAL
                || size != 0
                || !extent.contains(&value)
                || matches!(location, ArmLocation::Code(mode) if !value.is_multiple_of(arm32_min_width(mode)))
            {
                bail!("invalid ARM ELF mapping symbol at 0x{value:x}");
            }
            if markers
                .insert(value, (location, extent.end))
                .is_some_and(|old| old != (location, extent.end))
            {
                bail!("conflicting ARM ELF mapping symbols at 0x{value:x}");
            }
        }
    }

    let mut markers = markers.into_iter().peekable();
    while let Some((start, (location, section_end))) = markers.next() {
        let end = markers
            .peek()
            .map_or(section_end, |(next, _)| (*next).min(section_end));
        index.ranges.push(ArmModeRange {
            start,
            end,
            location,
        });
    }
    Ok(index)
}

/// The starts that `R_ARM_RELATIVE` relocations of a linked ARM ELF name,
/// as (T32, A32): each relocated word is a link-time address, and one with
/// bit 0 set that lands in an executable section is an interworking T32
/// function pointer. One with bit 0 clear is kept apart, and only when the
/// word is stored outside every executable section: in code it may be a
/// switch table row or a literal naming a label inside a function. Whether
/// an even word is evidence of A32 is for the reader to decide
/// (`Image::arm32_relocated_pointer_mode`). Bounded; anything unreadable is
/// skipped, never an error, since earlier profiles read the rest of the
/// mode index.
fn arm32_relocated_pointers<'data, R: ReadRef<'data>>(
    object: &object::read::elf::ElfFile32<'data, object::LittleEndian, R>,
    segments: &[Segment],
    extents: &[&Range<u64>],
) -> (BTreeMap<u64, u64>, BTreeMap<u64, u64>) {
    use object::read::elf::{Rel, SectionHeader};
    const MAX_RELOCATIONS: usize = 1 << 20;
    let endian = object.endian();
    let data = object.data();
    let mut pointers = BTreeMap::new();
    let mut arm = BTreeMap::new();
    let mut seen = 0_usize;
    let in_code = |address: u64| extents.iter().any(|extent| extent.contains(&address));
    for (_, section) in object.elf_section_table().enumerate() {
        if section.sh_type(endian) != elf::SHT_REL {
            continue;
        }
        let Ok(Some((rows, _))) = section.rel(endian, data) else {
            continue;
        };
        seen = seen.saturating_add(rows.len());
        if seen > MAX_RELOCATIONS {
            return (BTreeMap::new(), BTreeMap::new());
        }
        for row in rows {
            if row.r_type(endian) != elf::R_ARM_RELATIVE {
                continue;
            }
            let slot = u64::from(row.r_offset(endian));
            let Some(offset) = mapped_file_offset(segments, slot, 4, false) else {
                continue;
            };
            let Ok(word) = data.read_bytes_at(offset, 4) else {
                continue;
            };
            let value = u64::from(u32::from_le_bytes(word.try_into().expect("four bytes")));
            let start = value & !1;
            let table = if value & 1 == 1 && in_code(start) {
                &mut pointers
            } else if value & 3 == 0 && in_code(start) && !in_code(slot) {
                &mut arm
            } else {
                continue;
            };
            let lowest = table.entry(start).or_insert(slot);
            *lowest = (*lowest).min(slot);
        }
    }
    (pointers, arm)
}

/// The build attributes of the one well-formed `.ARM.attributes` section of
/// a linked ARM ELF. A missing, repeated, oversized or malformed section is
/// no evidence (`None`); it never fails the mode index, whose other rows
/// earlier profiles read.
fn arm32_elf_attributes<'data, R: ReadRef<'data>>(
    object: &object::read::elf::ElfFile32<'data, object::LittleEndian, R>,
) -> Option<Arm32BuildAttributes> {
    use object::read::elf::SectionHeader;
    let endian = object.endian();
    let mut sections = object
        .elf_section_table()
        .enumerate()
        .filter(|(_, section)| section.sh_type(endian) == elf::SHT_ARM_ATTRIBUTES);
    let (index, section) = sections.next()?;
    if sections.next().is_some() || u64::from(section.sh_size(endian)) > MAX_ARM_ATTRIBUTE_BYTES {
        return None;
    }
    let bytes = object.section_by_index(index).ok()?.data().ok()?;
    parse_arm32_build_attributes(bytes)
}

fn arm32_pointer_mode(value: u64) -> ArmMode {
    if value & 1 == 0 {
        ArmMode::Arm
    } else {
        ArmMode::Thumb
    }
}

fn arm32_mapping_symbol(name: &[u8]) -> Option<ArmLocation> {
    let &[b'$', mode, ..] = name else {
        return None;
    };
    if !matches!(&name[2..], [] | [0, ..] | [b'.', 1..=255, ..]) {
        return None;
    }
    match mode {
        b'a' => Some(ArmLocation::Code(ArmMode::Arm)),
        b't' => Some(ArmLocation::Code(ArmMode::Thumb)),
        b'd' => Some(ArmLocation::Data),
        _ => None,
    }
}

fn arm32_min_width(mode: ArmMode) -> u64 {
    match mode {
        ArmMode::Arm => 4,
        ArmMode::Thumb => 2,
    }
}

fn elf_executable_sections<'data>(
    object: &impl Object<'data>,
    segments: &[Segment],
    max_sections: usize,
    mut go: Option<&mut GoSections>,
) -> Result<BTreeMap<usize, (u64, u64)>> {
    let mut sections = BTreeMap::new();
    let required = elf::SHF_ALLOC | elf::SHF_EXECINSTR;
    let go_supported = object.is_little_endian()
        && matches!(
            (object.architecture(), object.is_64()),
            (
                object::Architecture::X86_64 | object::Architecture::Aarch64,
                true
            ) | (object::Architecture::I386, false)
        );
    for (count, section) in object.sections().enumerate() {
        if count == max_sections {
            bail!("ELF section table exceeds symbol discovery limits");
        }
        let SectionFlags::Elf { sh_flags, .. } = section.flags() else {
            continue;
        };
        if go_supported && let Some(go) = go.as_deref_mut() {
            let name = section.name_bytes().ok();
            if let Some(kind) = GoSectionKind::elf(name) {
                let mapped = checked_elf_go_section(
                    kind,
                    sh_flags,
                    segments,
                    section.address(),
                    section.size(),
                    section.file_range(),
                );
                go.record(kind, mapped);
            }
        }
        if sh_flags & required != required {
            continue;
        }
        let Some((file_offset, file_size)) = section.file_range() else {
            continue;
        };
        let start = section.address();
        let size = file_size.min(section.size());
        let Some(end) = start.checked_add(size).filter(|_| size != 0) else {
            continue;
        };
        if segments.iter().any(|segment| {
            segment.executable
                && start.checked_sub(segment.address).is_some_and(|delta| {
                    end - segment.address <= segment.file_size.min(segment.memory_size)
                        && segment.file_offset.checked_add(delta) == Some(file_offset)
                })
        }) {
            sections.insert(section.index().0, (start, end));
        }
    }
    Ok(sections)
}

fn checked_elf_go_section(
    kind: GoSectionKind,
    flags: elf::SectionFlags,
    segments: &[Segment],
    address: u64,
    size: u64,
    file_range: Option<(u64, u64)>,
) -> Option<GoNamedSection> {
    let text = kind == GoSectionKind::Text;
    if !flags.contains(elf::SHF_ALLOC)
        || flags.contains(elf::SHF_COMPRESSED)
        || (text && !flags.contains(elf::SHF_EXECINSTR))
    {
        return None;
    }
    checked_go_section(segments, address, size, file_range, 0, text)
}

fn elf_go_call_index<Header: object::read::elf::FileHeader<Endian = object::LittleEndian>>(
    data: &BoundedObjectRead<'_>,
    segments: &[Segment],
    limit: usize,
) -> Result<Option<GoImageFunctions>> {
    use object::read::elf::SectionHeader;
    let header = Header::parse(data)?;
    let endian = header.endian()?;
    let sections = header.sections(endian, data)?;
    if sections.len() > 16_384 {
        bail!("ELF section table exceeds Go discovery limits");
    }
    let mut go = GoSections::default();
    let mut text_index = None;
    for (index, section) in sections.enumerate() {
        let Some(kind) = GoSectionKind::elf(sections.section_name(endian, section).ok()) else {
            continue;
        };
        let mapped = checked_elf_go_section(
            kind,
            section.sh_flags(endian),
            segments,
            section.sh_addr(endian).into(),
            section.sh_size(endian).into(),
            section.file_range(endian),
        );
        if kind == GoSectionKind::Text
            && let Some(mapped) = &mapped
        {
            text_index = Some((index.0, (mapped.vm.start, mapped.vm.end)));
        }
        go.record(kind, mapped);
    }
    let pointer_bytes = if header.is_type_64() { 8 } else { 4 };
    go.parse(data, limit, pointer_bytes, |text| {
        let object = object::File::parse(data).ok()?;
        elf_go_runtime_text(&object, &BTreeMap::from([text_index?]), text)
    })
}

fn elf_go_runtime_text<'data>(
    object: &impl Object<'data>,
    sections: &BTreeMap<usize, (u64, u64)>,
    text: &Range<u64>,
) -> Option<u64> {
    let mut start = None;
    for (row, symbol) in object.symbols().enumerate() {
        if row == 250_000 {
            return None;
        }
        let address = symbol.address();
        if symbol.kind() == SymbolKind::Text
            && text.contains(&address)
            && symbol
                .section_index()
                .is_some_and(|index| sections.get(&index.0) == Some(&(text.start, text.end)))
            && symbol.name_bytes().ok() == Some(b"runtime.text")
            && start
                .replace(address)
                .is_some_and(|previous| previous != address)
        {
            return None;
        }
    }
    start
}

fn mapped_file_offset(
    segments: &[Segment],
    address: u64,
    extent: u64,
    executable: bool,
) -> Option<u64> {
    let mut matches = segments.iter().filter_map(|segment| {
        if executable && !segment.executable {
            return None;
        }
        let delta = address.checked_sub(segment.address)?;
        if delta.checked_add(extent)? > segment.file_size.min(segment.memory_size) {
            return None;
        }
        segment.file_offset.checked_add(delta)
    });
    let start = matches.next()?;
    matches.all(|offset| offset == start).then_some(start)
}

/// `mapped_file_offset(segments, address, 1, true).is_some()` for many
/// addresses: an interval index over the executable segments, built in
/// O(n log n), answering in O(log n). Mach-O does not cap its segment count
/// (about 116,000 fit in the load commands), so a scan per function start
/// was quadratic (P2-M13); refusing many segments would refuse real core
/// files, so the lookup is indexed instead.
struct MappedCodeIndex {
    /// Sorted starts of the elementary ranges between segment ends, each
    /// with whether every executable segment there maps it to one offset.
    points: Vec<(u128, bool)>,
}

impl MappedCodeIndex {
    fn new(segments: &[Segment]) -> Self {
        // An executable segment maps `x` when `start <= x < end`, where the
        // end is the backed size, cut where the file offset would overflow;
        // two segments agree on `x` when their offset minus start is equal.
        let mut events: Vec<(u128, bool, i128)> = Vec::new();
        for segment in segments.iter().filter(|segment| segment.executable) {
            let start = u128::from(segment.address);
            let backed = u128::from(segment.file_size.min(segment.memory_size));
            let room = u128::from(u64::MAX - segment.file_offset) + 1;
            let end = (start + backed.min(room)).min(u128::from(u64::MAX) + 1);
            if end <= start {
                continue;
            }
            let shift = i128::from(segment.file_offset) - start as i128;
            events.push((start, true, shift));
            events.push((end, false, shift));
        }
        events.sort_unstable_by_key(|&(at, _, _)| at);
        let mut active: BTreeMap<i128, usize> = BTreeMap::new();
        let mut points = Vec::with_capacity(events.len());
        let mut index = 0;
        while index < events.len() {
            let at = events[index].0;
            while index < events.len() && events[index].0 == at {
                let (_, opens, shift) = events[index];
                if opens {
                    *active.entry(shift).or_default() += 1;
                } else if let Some(count) = active.get_mut(&shift) {
                    *count -= 1;
                    if *count == 0 {
                        active.remove(&shift);
                    }
                }
                index += 1;
            }
            points.push((at, active.len() == 1));
        }
        Self { points }
    }

    fn maps(&self, address: u64) -> bool {
        let address = u128::from(address);
        let after = self.points.partition_point(|&(at, _)| at <= address);
        after
            .checked_sub(1)
            .is_some_and(|index| self.points[index].1)
    }
}

struct MachoCodeSection {
    vm: Range<u64>,
    file: Range<u64>,
}

struct GoNamedSection {
    vm: Range<u64>,
    file: Range<u64>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GoSectionKind {
    Text,
    Table,
    BuildInfo,
    Module,
    LegacyModule,
}

impl GoSectionKind {
    fn elf(name: Option<&[u8]>) -> Option<Self> {
        Some(match name? {
            b".text" => Self::Text,
            b".gopclntab" | b".data.rel.ro.gopclntab" => Self::Table,
            b".go.buildinfo" => Self::BuildInfo,
            b".go.module" => Self::Module,
            b".noptrdata" => Self::LegacyModule,
            _ => return None,
        })
    }

    fn macho(name: &[u8], segment: &[u8]) -> Option<Self> {
        Some(match name {
            b"__text" if segment == b"__TEXT" => Self::Text,
            b"__gopclntab" => Self::Table,
            b"__go_module" => Self::Module,
            b"__noptrdata" => Self::LegacyModule,
            _ => return None,
        })
    }
}

#[derive(Default)]
struct GoSections {
    text: Option<Option<GoNamedSection>>,
    table: Option<Option<GoNamedSection>>,
    build_info: Option<Option<GoNamedSection>>,
    module: Option<Option<GoNamedSection>>,
    legacy_module: Option<Option<GoNamedSection>>,
}

impl GoSections {
    fn record(&mut self, kind: GoSectionKind, section: Option<GoNamedSection>) {
        let slot = match kind {
            GoSectionKind::Text => &mut self.text,
            GoSectionKind::Table => &mut self.table,
            GoSectionKind::BuildInfo => &mut self.build_info,
            GoSectionKind::Module => &mut self.module,
            GoSectionKind::LegacyModule => &mut self.legacy_module,
        };
        // Remember invalid and duplicate named sections, even when a later
        // record has a valid mapping.
        *slot = Some(if slot.is_none() { section } else { None });
    }

    fn attach(
        self,
        symbols: &mut FunctionSymbols,
        data: &BoundedObjectRead<'_>,
        limit: usize,
        pointer_bytes: usize,
        runtime_text: impl FnOnce(&Range<u64>) -> Option<u64>,
    ) {
        match self.parse(data, limit, pointer_bytes, runtime_text) {
            Ok(functions) => symbols.go_functions = functions,
            Err(error) => symbols.go_warning = Some(format!("Go PCLN metadata skipped: {error:#}")),
        }
    }

    fn parse(
        self,
        data: &BoundedObjectRead<'_>,
        limit: usize,
        pointer_bytes: usize,
        runtime_text: impl FnOnce(&Range<u64>) -> Option<u64>,
    ) -> Result<Option<GoImageFunctions>> {
        let Some(table) = self.table else {
            return Ok(None);
        };
        let parsed = (|| -> Result<_> {
            let table = table.context("Go PCLN section has no unique file-backed mapping")?;
            let text = self
                .text
                .flatten()
                .context("Go PCLN table has no unique file-backed text section")?;
            let size = table.file.end - table.file.start;
            let length = data.len().map_err(|_| anyhow!("reading Go image length"))?;
            if table.file.end > length
                || text.file.end > length
                || size > go_pclntab::MAX_TABLE_BYTES as u64
                || (table.file.start < text.file.end && text.file.start < table.file.end)
                || (table.vm.start < text.vm.end && text.vm.start < table.vm.end)
            {
                bail!("Go PCLN or text section has an invalid, overlapping or oversized extent");
            }
            let bytes = data
                .read_go_table(table.file.start, size)
                .map_err(|_| anyhow!("reading Go PCLN section"))?;
            if bytes.get(7).copied().map(usize::from) != Some(pointer_bytes) {
                bail!("Go PCLN pointer size does not match the image");
            }
            let mut code = text.vm.clone();
            let text_base = 8 + 2 * pointer_bytes..8 + 3 * pointer_bytes;
            if matches!(
                bytes.get(..4),
                Some(b"\xf0\xff\xff\xff" | b"\xf1\xff\xff\xff")
            ) && bytes
                .get(text_base)
                .is_some_and(|base| base.iter().all(|&byte| byte == 0))
            {
                const MAX_MODULE_SEARCH_BYTES: u64 = 4 * 1024 * 1024;
                let module = self.module.or(self.legacy_module).flatten();
                let module = module.filter(|section| section.file.end <= length);
                let module_text = module
                    .map(|module| {
                        let size =
                            (module.file.end - module.file.start).min(MAX_MODULE_SEARCH_BYTES);
                        let contents = data
                            .read_bytes_at(module.file.start, size)
                            .map_err(|_| anyhow!("reading Go moduledata section"))?;
                        crate::go_moduledata::find_text(
                            contents,
                            table.vm.start,
                            bytes,
                            code.clone(),
                        )
                    })
                    .transpose()
                    .map(Option::flatten);
                code = match module_text {
                    Ok(Some(text)) => text,
                    failure => {
                        let start = runtime_text(&code).with_context(|| match failure {
                            Err(error) => format!("Go PCLN zero text base is unverified: {error:#}"),
                            Ok(_) => "Go PCLN zero text base has no verified moduledata or runtime.text symbol".to_owned(),
                        })?;
                        start..code.end
                    }
                };
            }
            let parsed = go_pclntab::parse(bytes, code, limit)?;
            let build_id_range = go_build_id_range(data, &text, &parsed);
            let stack_abi_version = self
                .build_info
                .flatten()
                .filter(|section| {
                    pointer_bytes == 4
                        && section.vm.start.is_multiple_of(16)
                        && section.file.end <= length
                        && [&text, &table].into_iter().all(|other| {
                            (section.file.end <= other.file.start
                                || section.file.start >= other.file.end)
                                && (section.vm.end <= other.vm.start
                                    || section.vm.start >= other.vm.end)
                        })
                })
                .and_then(|section| {
                    const MAX_BUILD_INFO_BYTES: u64 = 64 * 1024;
                    let size = (section.file.end - section.file.start).min(MAX_BUILD_INFO_BYTES);
                    let bytes = data.read_bytes_at(section.file.start, size).ok()?;
                    go_pclntab::i386_stack_abi_version(bytes).map(str::to_owned)
                });
            Ok(GoImageFunctions {
                table_file_offset: data
                    .file_base()
                    .checked_add(table.file.start)
                    .context("Go PCLN file offset overflows")?,
                table: parsed,
                build_id_range,
                stack_abi_version,
                recovery_non_code: Ok(Vec::new()),
            })
        })();
        parsed.map(Some)
    }
}

fn go_build_id_range(
    data: &BoundedObjectRead<'_>,
    text: &GoNamedSection,
    table: &go_pclntab::GoTable,
) -> Option<Range<u64>> {
    let first = table.entries.first()?;
    if first.name.as_deref() != Some("go:buildid")
        || first.address != text.vm.start
        || first.end > text.vm.end
        || first.end - first.address > 4096
    {
        return None;
    }
    let bytes = data
        .read_bytes_at(text.file.start, first.end - first.address)
        .ok()?;
    go_build_id_bytes(bytes).then_some(first.address..first.end)
}

pub(crate) fn go_build_id_bytes(bytes: &[u8]) -> bool {
    let Some(marker) = bytes.strip_prefix(b"\xff Go build ID: \"") else {
        return false;
    };
    let suffix = b"\"\n \xff";
    let Some(end) = marker
        .windows(suffix.len())
        .position(|window| window == suffix)
    else {
        return false;
    };
    !marker[..end].is_empty()
        && marker[..end].iter().all(u8::is_ascii_graphic)
        && marker[end + suffix.len()..]
            .iter()
            .all(|&byte| matches!(byte, 0 | 0xcc))
}

fn checked_go_section(
    segments: &[Segment],
    address: u64,
    size: u64,
    file_range: Option<(u64, u64)>,
    base: u64,
    executable: bool,
) -> Option<GoNamedSection> {
    let (offset, file_size) = file_range?;
    let end = address.checked_add(size)?;
    let parent_offset = base.checked_add(offset)?;
    if size == 0
        || file_size != size
        || mapped_file_offset(segments, address, size, executable)? != parent_offset
        || !backed_mapping_consistent(&(address..end), parent_offset, segments)
    {
        return None;
    }
    Some(GoNamedSection {
        vm: address..end,
        file: offset..offset.checked_add(size)?,
    })
}

fn macho_unwind_text_base(data: &BoundedObjectRead<'_>, segments: &[Segment]) -> Result<u64> {
    let mut text = segments
        .iter()
        .filter(|segment| segment.name.as_deref() == Some("__TEXT"));
    let base = text.next().context("compact unwind has no __TEXT base")?;
    if text.next().is_some()
        || base.file_offset != data.file_base()
        || !base.readable
        || base.writable
        || !base.executable
    {
        bail!("compact unwind needs a unique read-only __TEXT header mapping");
    }
    Ok(base.address)
}

fn read_macho_unwind_section<'data>(
    data: &'data BoundedObjectRead<'data>,
    code: &BTreeMap<usize, MachoCodeSection>,
    section: MachoCodeSection,
) -> Result<crate::macho_unwind::Section<'data>> {
    let size = section.file.end - section.file.start;
    if code.values().any(|code| {
        ranges_overlap(
            section.vm.clone(),
            code.vm.start,
            code.vm.end - code.vm.start,
        ) || ranges_overlap(
            section.file.clone(),
            code.file.start,
            code.file.end - code.file.start,
        )
    }) {
        bail!("Mach-O cleanup metadata overlaps declared instruction bytes");
    }
    if size > crate::macho_unwind::MAX_SECTION_BYTES as u64 {
        bail!("compact unwind or LSDA section exceeds its metadata budget");
    }
    let bytes = data
        .read_bytes_at(section.file.start, size)
        .map_err(|_| anyhow!("reading Mach-O cleanup metadata section"))?;
    Ok(crate::macho_unwind::Section {
        address: section.vm.start,
        file_offset: data
            .file_base()
            .checked_add(section.file.start)
            .context("Mach-O cleanup section parent offset overflows")?,
        bytes,
    })
}

fn macho_cleanup_code_end(
    owner: &crate::macho_unwind::Owner,
    code: &[MachoCodeSection],
    starts: &[u64],
    data_in_code: &[Range<u64>],
) -> std::result::Result<u64, &'static str> {
    let at = code.partition_point(|section| section.vm.start <= owner.start);
    let section = at
        .checked_sub(1)
        .and_then(|index| code.get(index))
        .filter(|section| section.vm.contains(&owner.start))
        .ok_or("Mach-O cleanup owner lacks a file-backed executable section")?;
    let next = starts.partition_point(|&address| address <= owner.start);
    let code_end = owner
        .end
        .min(section.vm.end)
        .min(starts.get(next).copied().unwrap_or(u64::MAX));
    if code_end <= owner.start || !owner.start.is_multiple_of(4) || !code_end.is_multiple_of(4) {
        return Err("Mach-O cleanup owner has invalid executable bounds");
    }
    if let Ok(table) = &owner.status
        && table.rows.iter().any(|row| {
            row.protected_start < owner.start
                || row.protected_end > code_end
                || row.landing_pad.is_some_and(|pad| {
                    if !pad.is_multiple_of(4)
                        || pad < owner.start
                        || pad.checked_add(4).is_none_or(|end| end > code_end)
                    {
                        return true;
                    }
                    let at = data_in_code.partition_point(|range| range.end <= pad);
                    data_in_code
                        .get(at)
                        .is_some_and(|range| range.start < pad + 4)
                })
        })
    {
        return Err(
            "Mach-O cleanup protected range or landing pad conflicts with executable bounds",
        );
    }
    Ok(code_end)
}

#[derive(Default)]
struct MachoUnwindSections {
    compact: Option<std::result::Result<MachoCodeSection, &'static str>>,
    lsda: Option<std::result::Result<MachoCodeSection, &'static str>>,
    invalid_dice: bool,
}

struct MachoSections<'data> {
    header_end: u64,
    sections: BTreeMap<usize, MachoCodeSection>,
    dice: Option<&'data macho::LinkeditDataCommand<object::LittleEndian>>,
    symtab: Option<&'data macho::SymtabCommand<object::LittleEndian>>,
    go: GoSections,
    unwind: MachoUnwindSections,
    objc_tail_sections: Option<MachoObjcTailSections>,
    warnings: BTreeSet<&'static str>,
}

/// Only a profile probe. The image parser still validates every mapping.
pub(crate) fn is_thin_arm64_macho(prefix: &[u8]) -> bool {
    prefix.starts_with(&macho::MH_MAGIC_64.to_le_bytes())
        && prefix.get(4..8) == Some(&macho::CPU_TYPE_ARM64.0.to_le_bytes())
}

fn macho_section_metadata<'data>(
    data: &'data BoundedObjectRead<'data>,
    segments: &[Segment],
    collect_discovery: bool,
    collect_unwind: bool,
) -> Result<Option<MachoSections<'data>>> {
    use macho::*;
    let endian = object::LittleEndian;
    if data.read_bytes_at(0, 4).ok() != Some(&MH_MAGIC_64.to_le_bytes()) {
        return Ok(None);
    }
    let header = MachHeader64::parse(data, 0)?;
    if !matches!(header.cputype(endian), CPU_TYPE_X86_64 | CPU_TYPE_ARM64)
        || !matches!(
            header.filetype(endian),
            MH_EXECUTE | MH_DYLIB | MH_BUNDLE | MH_DYLINKER | MH_PRELOAD | MH_KEXT_BUNDLE
        )
        || header.flags(endian).contains(MH_DYLIB_IN_CACHE)
    {
        return Ok(None);
    }
    if header.ncmds(endian) > 16_384 || segments.len() > 4_096 {
        bail!("Mach-O load commands exceed discovery limits");
    }
    let length = data
        .len()
        .map_err(|_| anyhow!("reading Mach-O slice length"))?;
    let header_size = size_of::<MachHeader64<object::LittleEndian>>() as u64;
    let command_size = u64::from(header.sizeofcmds(endian));
    let header_end = header_size + command_size;
    let base = data.file_base();
    let mut commands = header.load_commands(endian, data, 0)?;
    let mut warnings = BTreeSet::new();
    let mut sections = BTreeMap::new();
    let mut ordinal = 0_usize;
    let mut command_bytes = 0;
    let mut dice = None;
    let mut symtab = None;
    let mut go = GoSections::default();
    let mut unwind = MachoUnwindSections::default();
    let check_objc_tails = collect_discovery
        && header.cputype(endian) == CPU_TYPE_ARM64
        && matches!(header.filetype(endian), MH_EXECUTE | MH_DYLIB | MH_BUNDLE);
    let mut objc_slots = [(0usize, 0usize); 2];
    while let Some(command) = commands.next()? {
        command_bytes += u64::from(command.cmdsize());
        if command.cmdsize() % 8 != 0 || command.cmd() == LC_SEGMENT {
            bail!("invalid load command in Mach-O discovery metadata");
        }
        if let Some((segment, section_data)) = command.segment_64()? {
            let count = segment.nsects.get(endian) as usize;
            let first = ordinal + 1;
            ordinal = ordinal.saturating_add(count);
            if ordinal > 4_096 {
                warnings.insert("Mach-O section discovery limit reached");
                continue;
            }
            let Ok(entries) = segment.sections(endian, section_data) else {
                warnings.insert("invalid Mach-O section table skipped");
                continue;
            };
            let executable = segment.initprot.get(endian).contains(VM_PROT_EXECUTE);
            for (index, (section, item)) in entries
                .iter()
                .zip(segment.section_offsets(endian, entries))
                .enumerate()
            {
                // Count named sections even when their mapping is invalid.
                // A conflicting declaration must not authenticate an entry.
                let objc_slot = if check_objc_tails && section.segment_name() == b"__TEXT" {
                    match section.name() {
                        b"__text" => Some(&mut objc_slots[0]),
                        b"__objc_stubs" => Some(&mut objc_slots[1]),
                        _ => None,
                    }
                } else {
                    None
                };
                let objc_slot = objc_slot.map(|slot| {
                    slot.0 += 1;
                    slot.1 = 0;
                    slot
                });
                if collect_discovery
                    && let Some(kind) = GoSectionKind::macho(section.name(), section.segment_name())
                {
                    let text = kind == GoSectionKind::Text;
                    let mapped = item.as_ref().ok().and_then(|(_, offset)| {
                        if text && !executable {
                            return None;
                        }
                        checked_macho_go_section(
                            segment, section, *offset, base, header_end, segments, text,
                        )
                    });
                    go.record(kind, mapped);
                }
                if collect_unwind && section.segment_name() == b"__TEXT" {
                    let slot = match section.name() {
                        b"__unwind_info" => Some(&mut unwind.compact),
                        b"__gcc_except_tab" => Some(&mut unwind.lsda),
                        _ => None,
                    };
                    if let Some(slot) = slot {
                        let range = item
                            .as_ref()
                            .ok()
                            .and_then(|(_, offset)| {
                                let flags = section.flags.get(endian);
                                if !executable
                                    || segment.initprot.get(endian).contains(VM_PROT_WRITE)
                                    || !segment.initprot.get(endian).contains(VM_PROT_READ)
                                    || flags.typ() != S_REGULAR
                                    || flags.0
                                        & (S_ATTR_EXT_RELOC.0
                                            | S_ATTR_LOC_RELOC.0
                                            | S_ATTR_SOME_INSTRUCTIONS.0
                                            | S_ATTR_PURE_INSTRUCTIONS.0)
                                        != 0
                                    || section.nreloc.get(endian) != 0
                                    || *offset < header_end
                                {
                                    return None;
                                }
                                let range = checked_macho_code_section(
                                    segment, section, *offset, base, length, header_end, segments,
                                )?;
                                (segments
                                    .iter()
                                    .filter(|other| {
                                        ranges_overlap(
                                            range.vm.clone(),
                                            other.address,
                                            other.memory_size,
                                        )
                                    })
                                    .count()
                                    == 1)
                                    .then_some(range)
                            })
                            .ok_or(
                                "Mach-O cleanup metadata needs a unique read-only regular section",
                            );
                        *slot = Some(if slot.is_some() {
                            Err("duplicate Mach-O cleanup metadata section")
                        } else {
                            range
                        });
                    }
                }
                if !executable {
                    continue;
                }
                let Ok((section, offset)) = item else {
                    warnings.insert("invalid Mach-O section file offset skipped");
                    continue;
                };
                let flags = section.flags.get(endian);
                if flags.0 & (S_ATTR_SOME_INSTRUCTIONS.0 | S_ATTR_PURE_INSTRUCTIONS.0) == 0
                    && flags.typ() != S_SYMBOL_STUBS
                {
                    continue;
                }
                if let Some(code) = checked_macho_code_section(
                    segment, section, offset, base, length, header_end, segments,
                ) {
                    if let Some(slot) = objc_slot
                        && offset >= header_end
                        && matches!(flags.typ(), S_REGULAR | S_SYMBOL_STUBS)
                        && flags.0 & (S_ATTR_EXT_RELOC.0 | S_ATTR_LOC_RELOC.0) == 0
                        && section.nreloc.get(endian) == 0
                        && segment.initprot.get(endian).contains(VM_PROT_READ)
                        && !segment.initprot.get(endian).contains(VM_PROT_WRITE)
                    {
                        slot.1 = first + index;
                    }
                    sections.insert(first + index, code);
                } else {
                    warnings.insert("invalid Mach-O instruction section mapping skipped");
                }
            }
        } else if command.cmd() == LC_DATA_IN_CODE {
            if dice.is_some() {
                dice = Some(None);
                unwind.invalid_dice = true;
                warnings.insert("multiple LC_DATA_IN_CODE commands ignored");
            } else {
                let table = command.data::<LinkeditDataCommand<_>>().ok();
                if table.is_none()
                    || ((collect_unwind || check_objc_tails) && command.cmdsize() != 16)
                {
                    unwind.invalid_dice = true;
                    warnings.insert("invalid LC_DATA_IN_CODE command ignored");
                }
                dice = Some(table);
            }
        } else if command.cmd() == LC_SYMTAB {
            if symtab.is_some() {
                symtab = Some(None);
                warnings.insert("multiple Mach-O symbol tables ignored");
            } else {
                let table = command.data::<SymtabCommand<_>>().ok();
                if table.is_none() {
                    warnings.insert("invalid Mach-O symbol table command ignored");
                }
                symtab = Some(table);
            }
        }
    }
    if command_bytes != command_size {
        bail!("Mach-O discovery load command sizes disagree with the header");
    }
    let objc_tail_sections = (|| {
        if unwind.invalid_dice
            || ordinal > 4_096
            || warnings.contains("invalid Mach-O section table skipped")
        {
            return None;
        }
        let [(1, text), (1, objc_stubs)] = objc_slots else {
            return None;
        };
        let text = sections.get(&text)?.vm.clone();
        let objc_stubs = sections.get(&objc_stubs)?.vm.clone();
        (text.end <= objc_stubs.start || objc_stubs.end <= text.start)
            .then_some(MachoObjcTailSections { text, objc_stubs })
    })();
    Ok(Some(MachoSections {
        header_end,
        sections,
        dice: dice.flatten(),
        symtab: symtab.flatten(),
        go,
        unwind,
        objc_tail_sections,
        warnings,
    }))
}

fn macho_discovery_metadata(
    data: &BoundedObjectRead<'_>,
    segments: &[Segment],
    limit: usize,
    target: Option<u64>,
) -> Result<Option<MachoDiscovery>> {
    let Some(MachoSections {
        header_end,
        sections,
        dice,
        symtab,
        go,
        mut objc_tail_sections,
        mut warnings,
        ..
    }) = macho_section_metadata(data, segments, target.is_none(), false)?
    else {
        return Ok(None);
    };
    let base = data.file_base();

    let mut header_mappings = segments.iter().filter(|segment| {
        segment.file_offset == base && header_end <= segment.file_size.min(segment.memory_size)
    });
    let header_range = header_mappings.next().and_then(|segment| {
        let end = segment.address.checked_add(header_end)?;
        let range = segment.address..end;
        (header_mappings.next().is_none() && backed_mapping_consistent(&range, base, segments))
            .then_some(range)
    });
    if header_range.is_none() {
        warnings.insert("Mach-O header has no unique file-backed mapping");
    }

    let exclusions = match dice {
        Some(table) => match macho_data_in_code(data, segments, &sections, table) {
            Ok((ranges, invalid)) => {
                if invalid {
                    warnings.insert("invalid LC_DATA_IN_CODE entries skipped");
                    objc_tail_sections = None;
                }
                ranges
            }
            Err(_) => {
                warnings.insert("unusable or oversized LC_DATA_IN_CODE table ignored");
                objc_tail_sections = None;
                Vec::new()
            }
        },
        None => Vec::new(),
    };
    let mut section_ranges: Vec<_> = sections
        .values()
        .map(|section| section.vm.clone())
        .collect();
    section_ranges.sort_unstable_by_key(|range| (range.start, range.end));
    let code_ranges = (!section_ranges.is_empty())
        .then(|| subtract_macho_ranges(merge_macho_ranges(section_ranges.clone()), &exclusions));
    let mut symbols = match symtab.filter(|_| limit != 0 && !sections.is_empty()) {
        Some(table) => {
            match macho_discovery_symbols(
                data,
                segments,
                &sections,
                &exclusions,
                header_range.as_ref(),
                table,
                limit,
                target,
            ) {
                Ok((symbols, invalid_names)) => {
                    if invalid_names {
                        warnings.insert("invalid Mach-O symbol names skipped");
                    }
                    symbols
                }
                Err(_) => {
                    warnings.insert("unusable Mach-O symbol table ignored");
                    FunctionSymbols::default()
                }
            }
        }
        None => FunctionSymbols::default(),
    };
    if target.is_none() {
        go.attach(&mut symbols, data, limit, 8, |text| {
            macho_go_runtime_text(data, segments, &sections, symtab?, text)
        });
    }
    Ok(Some(MachoDiscovery {
        code_ranges,
        section_ranges,
        header_range,
        objc_tail_sections,
        symbols,
        warnings: warnings.into_iter().map(str::to_owned).collect(),
    }))
}

fn macho_go_runtime_text(
    data: &BoundedObjectRead<'_>,
    segments: &[Segment],
    sections: &BTreeMap<usize, MachoCodeSection>,
    table: &macho::SymtabCommand<object::LittleEndian>,
    text: &Range<u64>,
) -> Option<u64> {
    use macho::*;
    let endian = object::LittleEndian;
    let count = table.nsyms.get(endian) as usize;
    let symbol_offset = u64::from(table.symoff.get(endian));
    let string_offset = u64::from(table.stroff.get(endian));
    let string_size = u64::from(table.strsize.get(endian));
    let size =
        u64::try_from(count.checked_mul(size_of::<Nlist64<object::LittleEndian>>())?).ok()?;
    if count > 250_000
        || !macho_linkedit_contains(data, segments, symbol_offset, size)
        || !macho_linkedit_contains(data, segments, string_offset, string_size)
    {
        return None;
    }
    let rows = data
        .read_slice_at::<Nlist64<_>>(symbol_offset, count)
        .ok()?;
    let strings = data.read_bytes_at(string_offset, string_size).ok()?;
    let mut anchors = rows
        .iter()
        .filter(|row| !row.n_type.is_stab() && row.n_type.typ() == N_SECT)
        .filter(|row| {
            sections
                .get(&usize::from(row.n_sect))
                .is_some_and(|section| &section.vm == text)
        })
        .filter(|row| {
            strings
                .get(row.n_strx.get(endian) as usize..)
                .is_some_and(|name| name.starts_with(b"_runtime.text\0"))
        })
        .map(|row| row.n_value.get(endian))
        .filter(|address| text.contains(address));
    let start = anchors.next()?;
    anchors.all(|address| address == start).then_some(start)
}

fn checked_macho_go_section(
    segment: &macho::SegmentCommand64<object::LittleEndian>,
    section: &macho::Section64<object::LittleEndian>,
    offset: u64,
    base: u64,
    header_end: u64,
    segments: &[Segment],
    text: bool,
) -> Option<GoNamedSection> {
    use macho::*;
    let endian = object::LittleEndian;
    let flags = segment.flags.get(endian);
    let address = section.addr.get(endian);
    let size = section.size.get(endian);
    let file_delta = offset.checked_sub(segment.fileoff.get(endian))?;
    if flags.0 & (SG_HIGHVM.0 | SG_FVMLIB.0 | SG_PROTECTED_VERSION_1.0) != 0
        || section.segname != segment.segname
        || offset < header_end
        || address.checked_sub(segment.vmaddr.get(endian))? != file_delta
        || file_delta.checked_add(size)?
            > segment.vmsize.get(endian).min(segment.filesize.get(endian))
    {
        return None;
    }
    checked_go_section(
        segments,
        address,
        size,
        section.file_range(endian, offset),
        base,
        text,
    )
}

fn checked_macho_code_section(
    segment: &macho::SegmentCommand64<object::LittleEndian>,
    section: &macho::Section64<object::LittleEndian>,
    offset: u64,
    base: u64,
    length: u64,
    header_end: u64,
    segments: &[Segment],
) -> Option<MachoCodeSection> {
    use macho::*;
    let endian = object::LittleEndian;
    let flags = segment.flags.get(endian);
    if flags.0 & (SG_HIGHVM.0 | SG_FVMLIB.0 | SG_PROTECTED_VERSION_1.0) != 0
        || section.segname != segment.segname
    {
        return None;
    }
    let (_, size) = section.file_range(endian, offset)?;
    let address = section.addr.get(endian);
    let vm_end = address.checked_add(size)?;
    let file_end = offset.checked_add(size)?;
    let vm_displacement = address.checked_sub(segment.vmaddr.get(endian))?;
    let file_displacement = offset.checked_sub(segment.fileoff.get(endian))?;
    if size == 0
        || file_end > length
        || vm_displacement != file_displacement
        || file_displacement.checked_add(size)?
            > segment.vmsize.get(endian).min(segment.filesize.get(endian))
    {
        return None;
    }
    let start = offset.max(header_end);
    let vm_start = address.checked_add(start - offset)?;
    let parent_offset = base.checked_add(start)?;
    let vm = vm_start..vm_end;
    if start >= file_end
        || !backed_mapping_consistent(
            &vm,
            parent_offset,
            segments.iter().filter(|segment| segment.executable),
        )
        || mapped_file_offset(segments, vm_start, file_end - start, true) != Some(parent_offset)
    {
        return None;
    }
    Some(MachoCodeSection {
        vm,
        file: start..file_end,
    })
}

fn backed_mapping_consistent<'a>(
    vm: &Range<u64>,
    parent_offset: u64,
    segments: impl IntoIterator<Item = &'a Segment>,
) -> bool {
    segments.into_iter().all(|segment| {
        let overlap = vm.start.max(segment.address);
        let backed_end = segment
            .address
            .saturating_add(segment.file_size.min(segment.memory_size));
        overlap >= vm.end.min(backed_end)
            || segment_file_offset(segment, overlap, 1)
                == parent_offset.checked_add(overlap - vm.start)
    })
}

fn macho_linkedit_contains(
    data: &BoundedObjectRead<'_>,
    segments: &[Segment],
    offset: u64,
    size: u64,
) -> bool {
    let Some(parent_offset) = data.file_base().checked_add(offset) else {
        return false;
    };
    macho_linkedit_contains_range(segments, parent_offset, size)
}

fn macho_linkedit_contains_range(segments: &[Segment], file_offset: u64, size: u64) -> bool {
    let mut matches = segments.iter().filter(|segment| {
        segment.name.as_deref() == Some("__LINKEDIT")
            && file_offset
                .checked_sub(segment.file_offset)
                .and_then(|delta| delta.checked_add(size))
                .is_some_and(|end| end <= segment.file_size)
    });
    matches.next().is_some() && matches.next().is_none()
}

fn macho_data_in_code(
    data: &BoundedObjectRead<'_>,
    segments: &[Segment],
    sections: &BTreeMap<usize, MachoCodeSection>,
    table: &macho::LinkeditDataCommand<object::LittleEndian>,
) -> Result<(Vec<Range<u64>>, bool)> {
    use macho::*;
    let endian = object::LittleEndian;
    let size = table.datasize.get(endian) as usize;
    if size == 0 || sections.is_empty() {
        return Ok((Vec::new(), false));
    }
    let stride = size_of::<DataInCodeEntry<object::LittleEndian>>();
    let offset = u64::from(table.dataoff.get(endian));
    if !size.is_multiple_of(stride)
        || size / stride > 65_536
        || !macho_linkedit_contains(data, segments, offset, size as u64)
    {
        bail!("invalid LC_DATA_IN_CODE table range");
    }
    let rows = data
        .read_slice_at::<DataInCodeEntry<_>>(offset, size / stride)
        .map_err(|_| anyhow!("reading LC_DATA_IN_CODE entries"))?;
    let mut by_file: Vec<_> = sections.values().collect();
    by_file.sort_unstable_by_key(|section| section.file.start);
    if by_file
        .windows(2)
        .any(|pair| pair[0].file.end > pair[1].file.start)
    {
        bail!("overlapping Mach-O instruction section file ranges");
    }
    let mut excludes = Vec::new();
    let mut invalid = false;
    for row in rows {
        let offset = u64::from(row.offset.get(endian));
        let size = u64::from(row.length.get(endian));
        let kind = row.kind.get(endian);
        let before = by_file.partition_point(|section| section.file.start <= offset);
        if let Some(section) = before.checked_sub(1).map(|index| by_file[index])
            && size != 0
            && offset + size <= section.file.end
            && matches!(
                kind,
                DICE_KIND_DATA
                    | DICE_KIND_JUMP_TABLE8
                    | DICE_KIND_JUMP_TABLE16
                    | DICE_KIND_JUMP_TABLE32
                    | DICE_KIND_ABS_JUMP_TABLE32
            )
        {
            let start = section.vm.start + (offset - section.file.start);
            excludes.push(start..start + size);
        } else {
            invalid = true;
        }
    }
    Ok((merge_macho_ranges(excludes), invalid))
}

fn merge_macho_ranges(mut ranges: Vec<Range<u64>>) -> Vec<Range<u64>> {
    ranges.sort_unstable_by_key(|range| range.start);
    let mut merged: Vec<Range<u64>> = Vec::new();
    for range in ranges {
        if let Some(last) = merged.last_mut()
            && range.start <= last.end
        {
            last.end = last.end.max(range.end);
        } else {
            merged.push(range);
        }
    }
    merged
}

fn subtract_macho_ranges(ranges: Vec<Range<u64>>, exclusions: &[Range<u64>]) -> Vec<Range<u64>> {
    let mut result = Vec::new();
    for range in ranges {
        let mut cursor = range.start;
        let first = exclusions.partition_point(|exclusion| exclusion.end <= cursor);
        for exclusion in &exclusions[first..] {
            if exclusion.start >= range.end {
                break;
            }
            if cursor < exclusion.start {
                result.push(cursor..exclusion.start);
            }
            cursor = exclusion.end;
        }
        if cursor < range.end {
            result.push(cursor..range.end);
        }
    }
    result
}

fn macho_discovery_symbols(
    data: &BoundedObjectRead<'_>,
    segments: &[Segment],
    sections: &BTreeMap<usize, MachoCodeSection>,
    exclusions: &[Range<u64>],
    header_range: Option<&Range<u64>>,
    table: &macho::SymtabCommand<object::LittleEndian>,
    limit: usize,
    target: Option<u64>,
) -> Result<(FunctionSymbols, bool)> {
    use macho::*;
    const MAX_ROWS: usize = 250_000;
    const MAX_STRINGS: usize = 8 * 1024 * 1024;
    const MAX_NAME_BYTES: usize = 256;
    let endian = object::LittleEndian;
    let count = table.nsyms.get(endian) as usize;
    if count == 0 {
        return Ok((FunctionSymbols::default(), false));
    }
    let symbol_offset = u64::from(table.symoff.get(endian));
    let symbol_size = count as u64 * size_of::<Nlist64<object::LittleEndian>>() as u64;
    let string_offset = u64::from(table.stroff.get(endian));
    let string_size = table.strsize.get(endian) as usize;
    if !macho_linkedit_contains(data, segments, symbol_offset, symbol_size)
        || !macho_linkedit_contains(data, segments, string_offset, string_size as u64)
    {
        bail!("Mach-O symbol table is outside a unique __LINKEDIT mapping");
    }
    let rows = data
        .read_slice_at::<Nlist64<_>>(symbol_offset, count.min(MAX_ROWS))
        .map_err(|_| anyhow!("reading Mach-O symbol rows"))?;
    let strings = data
        .read_bytes_at(string_offset, string_size.min(MAX_STRINGS) as u64)
        .map_err(|_| anyhow!("reading Mach-O symbol strings"))?;
    let mut symbols = FunctionSymbols {
        truncated: count > MAX_ROWS || string_size > MAX_STRINGS,
        ..FunctionSymbols::default()
    };
    let mut invalid_names = false;
    for row in rows {
        let flags = row.n_type;
        if flags.is_stab() || flags.typ() != N_SECT {
            continue;
        }
        let Some(section) = sections.get(&usize::from(row.n_sect)) else {
            continue;
        };
        let address = row.n_value.get(endian);
        if target.is_some_and(|target| address != target) {
            continue;
        }
        if !section.vm.contains(&address) {
            if address != section.vm.end
                && !header_range.is_some_and(|range| range.contains(&address))
            {
                symbols.invalid_extent = true;
            }
            continue;
        }
        let exclusion = exclusions.partition_point(|excluded| excluded.end <= address);
        if exclusions
            .get(exclusion)
            .is_some_and(|excluded| excluded.contains(&address))
        {
            continue;
        }
        let offset = row.n_strx.get(endian) as usize;
        if offset == 0 || (offset >= strings.len() && offset < string_size) {
            continue;
        }
        let name = strings
            .get(offset..)
            .and_then(|tail| {
                let bytes = &tail[..tail.len().min(MAX_NAME_BYTES + 1)];
                let last = bytes.iter().position(|&byte| byte == 0)?;
                std::str::from_utf8(&bytes[..last]).ok()
            })
            .filter(|name| !name.is_empty() && !name.chars().any(char::is_control));
        let Some(name) = name else {
            invalid_names = true;
            continue;
        };
        let external = flags.contains(N_EXT);
        if let Some(existing) = symbols.entries.get_mut(&address) {
            if external && !existing.dynamic {
                existing.name = Some(name.to_owned());
                existing.dynamic = true;
            }
            continue;
        }
        if symbols.entries.len() == limit {
            symbols.truncated = true;
            break;
        }
        symbols.entries.insert(
            address,
            FunctionSymbol {
                address,
                size: None,
                name: Some(name.to_owned()),
                dynamic: external,
            },
        );
        if target.is_some() && external {
            break;
        }
    }
    Ok((symbols, invalid_names))
}

const MAX_MACHO_PREVIEW_LINKAGE_BYTES: u64 = 1 << 20;
const MAX_MACHO_EARLY_STACK_FAILURE_STUBS: u64 = 4_096;

struct MachoPreviewLinkage {
    stub: MachoPreviewLinkageSection,
    got: MachoPreviewLinkageSection,
    /// The single unaliased, permanently RX file mapping for early call proof.
    early_text: Option<Range<u64>>,
}

struct MachoPreviewLinkageSection {
    mapping: GoNamedSection,
    indirect_file_offset: u64,
    stride: u64,
}

impl MachoPreviewLinkageSection {
    fn entry(&self, address: u64) -> Option<(u64, u64)> {
        let delta = address.checked_sub(self.mapping.vm.start)?;
        if !delta.is_multiple_of(self.stride)
            || address.checked_add(self.stride)? > self.mapping.vm.end
        {
            return None;
        }
        Some((
            self.mapping.file.start + delta,
            self.indirect_file_offset + (delta / self.stride) * 4,
        ))
    }
}

/// Check the two section declarations independently of the generic import
/// cache. Only the observed thin executable layout is supported here.
fn macho_preview_linkage(
    data: &BoundedObjectRead<'_>,
    segments: &[Segment],
) -> Result<Option<MachoPreviewLinkage>> {
    use macho::*;
    let plain = || Ok(None);
    let endian = object::LittleEndian;
    if data.symbols_hidden() || data.read_bytes_at(0, 4).ok() != Some(&MH_MAGIC_64.to_le_bytes()) {
        return plain();
    }
    let header = MachHeader64::parse(data, 0)?;
    let header_end = size_of::<MachHeader64<object::LittleEndian>>() as u64
        + u64::from(header.sizeofcmds(endian));
    if header.cputype(endian) != CPU_TYPE_X86_64
        || header.filetype(endian) != MH_EXECUTE
        || !header.flags(endian).contains(MH_TWOLEVEL)
        || header.flags(endian).contains(MH_FORCE_FLAT)
        || header.ncmds(endian) > 256
        || header_end > 64 * 1024
    {
        return plain();
    }
    let Some(length) = data.len().ok() else {
        return plain();
    };
    let mut commands = header.load_commands(endian, data, 0)?;
    let mut symtab = None;
    let mut indirect = None;
    let mut chained = None;
    let mut stub = None;
    let mut got = None;
    let mut declarations = Vec::new();
    let mut early_layout = true;
    let mut text_mapping = None;
    let mut other_mappings = Vec::new();
    let mut command_end = size_of::<MachHeader64<object::LittleEndian>>() as u64;
    while let Some(command) = commands.next()? {
        command_end += u64::from(command.cmdsize());
        if command.cmd() == LC_DYLD_ENVIRONMENT {
            early_layout = false;
        }
        if command.cmd() == LC_SEGMENT {
            return plain();
        }
        if command.cmd() == LC_DYLD_CHAINED_FIXUPS {
            let table = command.data::<LinkeditDataCommand<_>>()?;
            if chained
                .replace((
                    u64::from(table.dataoff.get(endian)),
                    u64::from(table.datasize.get(endian)),
                ))
                .is_some()
            {
                return plain();
            }
        } else if let Some((segment, section_data)) = command.segment_64()? {
            let file = segment.fileoff.get(endian);
            let size = segment.filesize.get(endian);
            let vm = segment.vmaddr.get(endian);
            let vm_size = segment.vmsize.get(endian);
            let initprot = segment.initprot.get(endian);
            let maxprot = segment.maxprot.get(endian);
            let file_end = file.checked_add(size);
            let vm_end = vm.checked_add(vm_size);
            if file_end.is_none_or(|end| end > length) || vm_end.is_none() {
                early_layout = false;
            }
            if segment.name() == b"__TEXT"
                || initprot.contains(VM_PROT_EXECUTE)
                || maxprot.contains(VM_PROT_EXECUTE)
            {
                let readonly = VM_PROT_READ.0 | VM_PROT_EXECUTE.0;
                early_layout &= segment.name() == b"__TEXT"
                    && text_mapping.is_none()
                    && initprot.0 == readonly
                    && maxprot.0 == readonly
                    && segment.flags.get(endian).0 == 0
                    && file == 0
                    && size != 0
                    && vm_size == size;
                text_mapping = file_end
                    .zip(vm_end)
                    .map(|(file_end, vm_end)| (file..file_end, vm..vm_end));
            } else {
                other_mappings.push((file, size, vm, vm_size));
            }
            for section in segment.sections(endian, section_data)? {
                if section.flags.get(endian).0 & 0xff == u32::from(S_INTERPOSING.0) {
                    early_layout = false;
                }
                let address = section.addr.get(endian);
                let size = section.size.get(endian);
                let offset = u64::from(section.offset.get(endian));
                let (Some(end), Some(file_end)) =
                    (address.checked_add(size), offset.checked_add(size))
                else {
                    return plain();
                };
                let file = section.file_range(endian, offset).map(|_| offset..file_end);
                declarations.push((address..end, file));
                let (output, stride, executable, kind) =
                    match (section.segment_name(), section.name()) {
                        (b"__TEXT", b"__stubs") => (&mut stub, 6_u64, true, 0x8),
                        (b"__DATA_CONST", b"__got") => (&mut got, 8_u64, false, 0x6),
                        _ => continue,
                    };
                let flags = section.flags.get(endian).0;
                if output.is_some()
                    || flags & 0xff != kind
                    || (executable
                        && (section.reserved2.get(endian) != 6
                            || flags & 0x8000_0400 != 0x8000_0400))
                    || (!executable && !address.is_multiple_of(8))
                    || size == 0
                    || !size.is_multiple_of(stride)
                    || file_end > length
                {
                    return plain();
                }
                let Some(mapping) = checked_macho_go_section(
                    segment, section, offset, 0, header_end, segments, executable,
                ) else {
                    return plain();
                };
                let mut mapped = segments.iter().filter(|segment| {
                    ranges_overlap(mapping.vm.clone(), segment.address, segment.memory_size)
                        || ranges_overlap(
                            mapping.file.clone(),
                            segment.file_offset,
                            segment.file_size,
                        )
                });
                let Some(backing) = mapped.next() else {
                    return plain();
                };
                if mapped.next().is_some()
                    || !backing.readable
                    || backing.executable != executable
                    || (executable && backing.writable)
                {
                    return plain();
                }
                *output = Some((mapping, u64::from(section.reserved1.get(endian)), stride));
            }
        } else if let Some(table) = command.symtab()? {
            if symtab.replace(table).is_some() {
                return plain();
            }
        } else if let Some(table) = command.dysymtab()? {
            if indirect.replace(table).is_some() {
                return plain();
            }
        }
    }
    let (Some(symtab), Some(indirect), Some(stub), Some(got), Some(chained)) =
        (symtab, indirect, stub, got, chained)
    else {
        return plain();
    };
    let entries = u64::from(indirect.nindirectsyms.get(endian));
    let table_offset = u64::from(indirect.indirectsymoff.get(endian));
    let tables = [
        (table_offset, entries * 4),
        chained,
        (
            u64::from(symtab.symoff.get(endian)),
            u64::from(symtab.nsyms.get(endian)) * size_of::<Nlist64<object::LittleEndian>>() as u64,
        ),
        (
            u64::from(symtab.stroff.get(endian)),
            u64::from(symtab.strsize.get(endian)),
        ),
    ];
    if command_end != header_end
        || indirect.nextrel.get(endian) != 0
        || indirect.nlocrel.get(endian) != 0
        || header_end + tables.iter().map(|(_, size)| size).sum::<u64>()
            > MAX_MACHO_PREVIEW_LINKAGE_BYTES
        || tables.iter().enumerate().any(|(index, &(start, size))| {
            size == 0
                || start < header_end
                || start + size > length
                || !macho_linkedit_contains(data, segments, start, size)
                || tables[..index].iter().any(|&(other_start, other_size)| {
                    ranges_overlap(start..start + size, other_start, other_size)
                })
        })
    {
        return plain();
    }
    let section = |(mapping, first, stride): (GoNamedSection, u64, u64)| {
        let count = (mapping.vm.end - mapping.vm.start) / stride;
        (first + count <= entries
            && declarations
                .iter()
                .filter(|(vm, file)| {
                    ranges_overlap(mapping.vm.clone(), vm.start, vm.end - vm.start)
                        || file.as_ref().is_some_and(|file| {
                            ranges_overlap(mapping.file.clone(), file.start, file.end - file.start)
                        })
                })
                .count()
                == 1)
            .then_some(MachoPreviewLinkageSection {
                mapping,
                indirect_file_offset: table_offset + first * 4,
                stride,
            })
    };
    let (Some(stub), Some(got)) = (section(stub), section(got)) else {
        return plain();
    };
    let row_bytes = |section: &MachoPreviewLinkageSection| {
        (section.mapping.vm.end - section.mapping.vm.start) / section.stride * 4
    };
    if ranges_overlap(
        stub.indirect_file_offset..stub.indirect_file_offset + row_bytes(&stub),
        got.indirect_file_offset,
        row_bytes(&got),
    ) {
        return plain();
    }
    let early_text = text_mapping.and_then(|(file, vm)| {
        (early_layout
            && other_mappings
                .iter()
                .all(|&(other_file, file_size, other_vm, vm_size)| {
                    !ranges_overlap(file.clone(), other_file, file_size)
                        && !ranges_overlap(vm.clone(), other_vm, vm_size)
                }))
        .then_some(vm)
    });
    Ok(Some(MachoPreviewLinkage {
        stub,
        got,
        early_text,
    }))
}

/// Import slots of a 64-bit Mach-O image: every pointer of a non-lazy, lazy
/// or lazy-dylib symbol pointer section whose indirect symbol table row
/// names an undefined symbol; and every symbol stub whose row does, with
/// the row's file offset. Reads are bounded by the table sizes.
fn macho_import_slots(
    data: &BoundedObjectRead<'_>,
    segments: &[Segment],
    code_is_plaintext: bool,
) -> Result<(BTreeMap<u64, ImportSlot>, Vec<(u64, u64)>)> {
    use macho::*;
    const MAX_INDIRECT: usize = 1 << 20;
    const MAX_SYMBOLS: usize = 1 << 20;
    const MAX_STRINGS: u64 = 64 * 1024 * 1024;
    const MAX_NAME_BYTES: usize = 1024;
    const MAX_GO_STUB_WITNESS_BYTES: u64 = 1024 * 1024;
    const INDIRECT_LOCAL_OR_ABSOLUTE: u32 = 0xc000_0000;
    let endian = object::LittleEndian;
    let mut slots = BTreeMap::new();
    let mut stubs = Vec::new();
    if data.read_bytes_at(0, 4).ok() != Some(&MH_MAGIC_64.to_le_bytes()) {
        return Ok((slots, stubs));
    }
    let header = MachHeader64::parse(data, 0)?;
    if header.ncmds(endian) > 16_384 {
        bail!("Mach-O load commands exceed import slot limits");
    }
    let two_level = header.flags(endian).contains(MH_TWOLEVEL);
    let arm64 = header.cputype(endian) == CPU_TYPE_ARM64;
    let base = data.file_base();
    let mut commands = header.load_commands(endian, data, 0)?;
    let mut command_offset = size_of::<MachHeader64<object::LittleEndian>>() as u64;
    // (first slot address, slot count, first indirect row, entry size) per
    // pointer or stub section.
    let mut pointers: Vec<(u64, u64, u64, u64)> = Vec::new();
    let mut stub_sections: Vec<(u64, u64, u64, u64)> = Vec::new();
    let mut go_stubs = Vec::new();
    let mut go_got = Vec::new();
    // One shared copy of each install name: a slot clones the pointer, not
    // the text. With the per-name cap below and at most 16,384 load
    // commands, all names of an image hold at most 16 MiB.
    let mut dylibs: Vec<Option<(Arc<str>, u64)>> = Vec::new();
    let mut indirect = None;
    let mut symtab = None;
    let mut duplicate_table_commands = false;
    while let Some(command) = commands.next()? {
        let this = command_offset;
        command_offset += u64::from(command.cmdsize());
        if let Some((segment, section_data)) = command.segment_64()? {
            for section in segment.sections(endian, section_data)? {
                let kind = section.flags.get(endian).0 & 0xff;
                if matches!(kind, 0x6 | 0x7 | 0x10) {
                    let pointer_table = (
                        section.addr.get(endian),
                        section.size.get(endian) / 8,
                        u64::from(section.reserved1.get(endian)),
                        8,
                    );
                    if arm64
                        && code_is_plaintext
                        && kind == 0x6
                        && section.name() == b"__got"
                        && section.size.get(endian) % 8 == 0
                    {
                        go_got.push((pointer_table, u64::from(section.offset.get(endian))));
                    }
                    pointers.push(pointer_table);
                } else if kind == 0x8 && section.reserved2.get(endian) != 0 {
                    let stride = u64::from(section.reserved2.get(endian));
                    let address = section.addr.get(endian);
                    let size = section.size.get(endian);
                    let first = u64::from(section.reserved1.get(endian));
                    if arm64 && stride == 6 && section.name() == b"__symbol_stub1" {
                        // Six-byte ARM64 declarations need an independent
                        // witness before they can name an executable entry.
                        if code_is_plaintext {
                            go_stubs.push((
                                address,
                                size,
                                first,
                                u64::from(section.offset.get(endian)),
                            ));
                        }
                    } else {
                        stub_sections.push((address, size / stride, first, stride));
                    }
                }
            }
        } else if let Some(table) = command.dysymtab()? {
            duplicate_table_commands |= indirect
                .replace((
                    u64::from(table.indirectsymoff.get(endian)),
                    table.nindirectsyms.get(endian) as usize,
                ))
                .is_some();
        } else if let Some(table) = command.symtab()? {
            duplicate_table_commands |= symtab.replace(*table).is_some();
        } else if let Some(dylib) = command.dylib()? {
            let name = command
                .string(endian, dylib.dylib.name)
                .ok()
                .and_then(|bytes| std::str::from_utf8(bytes).ok())
                // An install name is a path, and Darwin's PATH_MAX is 1,024.
                // A longer one (the load command area allows megabytes) is
                // no usable name, like one with control characters: the
                // ordinal keeps its place, and slots bound to it keep their
                // symbol and name no library.
                .filter(|name| {
                    !name.is_empty()
                        && name.len() <= MAX_NAME_BYTES
                        && !name.chars().any(char::is_control)
                })
                .map(|name| {
                    (
                        Arc::from(name),
                        base + this + u64::from(dylib.dylib.name.offset.get(endian)),
                    )
                });
            dylibs.push(name);
        }
    }
    let (Some((table_offset, entries)), Some(symtab)) = (indirect, symtab) else {
        return Ok((slots, stubs));
    };
    let symbol_count = symtab.nsyms.get(endian) as usize;
    let symbol_offset = u64::from(symtab.symoff.get(endian));
    let string_offset = u64::from(symtab.stroff.get(endian));
    let string_size = u64::from(symtab.strsize.get(endian));
    if entries == 0
        || entries > MAX_INDIRECT
        || symbol_count > MAX_SYMBOLS
        || string_size > MAX_STRINGS
    {
        return Ok((slots, stubs));
    }
    let table = data
        .read_bytes_at(table_offset, entries as u64 * 4)
        .map_err(|_| anyhow!("reading the Mach-O indirect symbol table"))?;
    let rows = data
        .read_slice_at::<Nlist64<object::LittleEndian>>(symbol_offset, symbol_count)
        .map_err(|_| anyhow!("reading Mach-O symbol rows"))?;
    let strings = data
        .read_bytes_at(string_offset, string_size)
        .map_err(|_| anyhow!("reading Mach-O symbol strings"))?;
    // Ordinary import pointers are read before the optional stub code witness
    // so a refused witness read cannot exhaust their metadata budget.
    if !duplicate_table_commands
        && let ([stub], [(got, got_offset)]) = (go_stubs.as_slice(), go_got.as_slice())
    {
        let (address, size, first, offset) = *stub;
        let (got_address, got_count, first_got_row, _) = *got;
        let header_end = size_of::<MachHeader64<object::LittleEndian>>() as u64
            + u64::from(header.sizeofcmds(endian));
        let section_is_mapped = |address, size, offset, executable| {
            offset >= header_end
                && checked_go_section(
                    segments,
                    address,
                    size,
                    Some((offset, size)),
                    base,
                    executable,
                )
                .is_some()
        };
        if (12..=MAX_GO_STUB_WITNESS_BYTES).contains(&size)
            && size % 12 == 0
            && first.checked_add(size / 12) == Some(first_got_row)
            && first_got_row
                .checked_add(got_count)
                .is_some_and(|end| end <= entries as u64)
            && macho_linkedit_contains(data, segments, table_offset, entries as u64 * 4)
            && macho_linkedit_contains(
                data,
                segments,
                symbol_offset,
                symbol_count as u64 * size_of::<Nlist64<object::LittleEndian>>() as u64,
            )
            && macho_linkedit_contains(data, segments, string_offset, string_size)
            && section_is_mapped(got_address, got_count * 8, *got_offset, false)
            && section_is_mapped(address, size, offset, true)
            && let Ok(code) = data.read_bytes_at(offset, size)
            && let Some(count) = verified_go_arm64_stub_count(address, code, first, *got, table)
        {
            stub_sections.push((address, count, first, 12));
        }
    }
    let row_bytes = size_of::<Nlist64<object::LittleEndian>>() as u64;
    // Sections may overlap in the table; visit at most twice its rows.
    let mut visits = entries.saturating_mul(2);
    let sections = pointers
        .into_iter()
        .map(|section| (section, false))
        .chain(stub_sections.into_iter().map(|section| (section, true)));
    for ((address, count, first, stride), stub) in sections {
        for index in 0..count {
            if visits == 0 {
                return Ok((slots, stubs));
            }
            visits -= 1;
            let Some(entry) = first
                .checked_add(index)
                .filter(|&entry| entry < entries as u64)
            else {
                break;
            };
            let at = entry as usize * 4;
            let symbol = u32::from_le_bytes(table[at..at + 4].try_into()?);
            if symbol & INDIRECT_LOCAL_OR_ABSOLUTE != 0 {
                continue;
            }
            let Some(row) = rows.get(symbol as usize) else {
                continue;
            };
            if row.n_type.is_stab() || row.n_type.typ() != N_UNDF {
                continue;
            }
            let name_offset = row.n_strx.get(endian) as usize;
            let Some(name) = strings.get(name_offset..).and_then(|tail| {
                let bytes = &tail[..tail.len().min(MAX_NAME_BYTES + 1)];
                let end = bytes.iter().position(|&byte| byte == 0)?;
                std::str::from_utf8(&bytes[..end]).ok()
            }) else {
                continue;
            };
            if name_offset == 0 || name.is_empty() || name.chars().any(char::is_control) {
                continue;
            }
            let Some(slot) = address.checked_add(index * stride) else {
                break;
            };
            if stub {
                stubs.push((slot, base + table_offset + at as u64));
                continue;
            }
            let Some(slot_file_offset) = mapped_file_offset(segments, slot, 8, false) else {
                continue;
            };
            let ordinal = usize::from(row.n_desc.get(endian).0 >> 8);
            let library = (two_level && (1..=dylibs.len()).contains(&ordinal))
                .then(|| dylibs[ordinal - 1].clone())
                .flatten();
            slots.entry(slot).or_insert(ImportSlot {
                name: Some((name.to_owned(), base + string_offset + name_offset as u64)),
                slot_file_offset,
                binding_file_offset: base + table_offset + at as u64,
                symbol_file_offset: Some(base + symbol_offset + u64::from(symbol) * row_bytes),
                library,
            });
        }
    }
    Ok((slots, stubs))
}

/// The internal Go linker uses the x86 stub width in this ARM64 section's
/// header. Recover the actual sequence only when every entry matches
/// ADRP x16; LDR x17, [x16, #offset]; BR x17, with the same indirect symbol
/// on the corresponding GOT pointer. The GOT table begins after the stub
/// rows, supplying an independent bound on their count.
fn verified_go_arm64_stub_count(
    address: u64,
    code: &[u8],
    first_stub_row: u64,
    (got_address, got_count, first_got_row, _): (u64, u64, u64, u64),
    indirect: &[u8],
) -> Option<u64> {
    let count = u64::try_from(code.len() / 12).ok()?;
    if count == 0
        || address % 4 != 0
        || got_address % 8 != 0
        || code.len() % 12 != 0
        || first_stub_row.checked_add(count)? != first_got_row
    {
        return None;
    }
    let row = |index: u64| {
        let index = usize::try_from(index).ok()?.checked_mul(4)?;
        indirect.get(index..index.checked_add(4)?)
    };
    for (index, stub) in code.chunks_exact(12).enumerate() {
        let words = |offset| u32::from_le_bytes(stub[offset..offset + 4].try_into().unwrap());
        let adrp = words(0);
        let load = words(4);
        if adrp & 0x9f00_001f != 0x9000_0010
            || load & 0xffc0_03ff != 0xf940_0211
            || words(8) != 0xd61f_0220
        {
            return None;
        }
        let immediate = ((adrp >> 5) & 0x7ffff) << 2 | (adrp >> 29) & 3;
        let page_offset = ((i64::from(immediate) << 43) >> 43) << 12;
        let page = (address.checked_add(u64::try_from(index).ok()?.checked_mul(12)?)? & !0xfff)
            .checked_add_signed(page_offset)?;
        let got_offset = page
            .checked_add(u64::from((load >> 10) & 0xfff) * 8)?
            .checked_sub(got_address)?;
        let got_index = got_offset / 8;
        if got_offset % 8 != 0
            || got_index >= got_count
            || row(first_stub_row + u64::try_from(index).ok()?)?
                != row(first_got_row.checked_add(got_index)?)?
        {
            return None;
        }
    }
    Some(count)
}

fn fileset_load_commands<'data>(
    data: impl ReadRef<'data>,
    offset: u64,
) -> Result<LoadCommandIterator<'data, object::LittleEndian>> {
    let header = macho::MachHeader64::<object::LittleEndian>::parse(data, offset)?;
    let endian = header.endian()?;
    Ok(header.load_commands(endian, data, offset)?)
}

fn macho_function_starts<'data, E: object::Endian>(
    mut commands: LoadCommandIterator<'data, E>,
    endian: E,
    data: &'data BoundedObjectRead<'data>,
    segments: &[Segment],
    limit: usize,
) -> Result<Option<RuntimeStarts>> {
    let mut command = None;
    while let Some(next) = commands.next()? {
        if next.cmd() == macho::LC_FUNCTION_STARTS {
            let LoadCommandVariant::LinkeditData(data) = next.variant()? else {
                bail!("invalid LC_FUNCTION_STARTS data command");
            };
            if command.replace(data).is_some() {
                bail!("multiple LC_FUNCTION_STARTS commands");
            }
        }
    }
    let Some(command) = command else {
        return Ok(None);
    };
    let offset = data
        .file_base()
        .checked_add(u64::from(command.dataoff.get(endian)))
        .context("LC_FUNCTION_STARTS offset overflow")?;
    let size = u64::from(command.datasize.get(endian));
    if size == 0 {
        return Ok(None);
    }
    if !segments.iter().any(|segment| {
        segment.name.as_deref() == Some("__LINKEDIT")
            && offset
                .checked_sub(segment.file_offset)
                .is_some_and(|delta| {
                    delta
                        .checked_add(size)
                        .is_some_and(|end| end <= segment.file_size)
                })
    }) {
        bail!("LC_FUNCTION_STARTS is outside the file-backed __LINKEDIT segment");
    }
    let mut text = segments
        .iter()
        .filter(|segment| segment.name.as_deref() == Some("__TEXT"));
    let text_address = text
        .next()
        .context("LC_FUNCTION_STARTS has no __TEXT base")?
        .address;
    if text.next().is_some() {
        bail!("LC_FUNCTION_STARTS has ambiguous __TEXT base");
    }
    let starts = command.function_starts(endian, data, text_address)?;
    // One index for every start: scanning the segments per start was
    // quadratic for an image with many segments (P2-M13).
    let mapped = MappedCodeIndex::new(segments);
    Ok(Some(collect_macho_starts(starts, limit, |address| {
        mapped.maps(address)
    })?))
}

fn collect_macho_starts(
    mut starts: object::read::macho::FunctionStartsIterator<'_>,
    limit: usize,
    is_executable: impl Fn(u64) -> bool,
) -> Result<RuntimeStarts> {
    let mut result = RuntimeStarts {
        source: RuntimeStartSource::MachOFunctionStarts,
        entries: Vec::new(),
        truncated: false,
        skipped_empty: 0,
        skipped_shared_start: 0,
    };
    while let Some(address) = starts.next()? {
        if result.entries.len() == limit {
            result.truncated = true;
            break;
        }
        if !is_executable(address) {
            bail!("LC_FUNCTION_STARTS entry is outside executable file-backed memory");
        }
        result.entries.push(RuntimeStart {
            address,
            size: None,
            fragment: false,
        });
    }
    Ok(result)
}

fn pe_function_starts<'data>(
    data: impl ReadRef<'data>,
    segments: &[Segment],
    image_base: u64,
    directory_rva: u64,
    size: u64,
    architecture: &str,
    limit: usize,
    read: RuntimeUnwindRead,
) -> Result<Option<RuntimeStarts>> {
    let stride = match architecture {
        "x86_64" => 12,
        "aarch64" => 8,
        _ => return Ok(None),
    };
    if size == 0 {
        return Ok(None);
    }
    if directory_rva == 0 || !size.is_multiple_of(stride) {
        bail!("invalid PE exception directory dimensions");
    }
    let any_size = matches!(
        read,
        RuntimeUnwindRead::VerifiedPeOwnersAnySize | RuntimeUnwindRead::FragmentsAnySize
    );
    let strict = matches!(
        read,
        RuntimeUnwindRead::VerifiedPeOwners | RuntimeUnwindRead::VerifiedPeOwnersAnySize
    );
    if strict && (stride != 12 || !directory_rva.is_multiple_of(4)) {
        bail!("invalid AMD64 PE exception directory alignment");
    }
    let address = |rva: u64| {
        image_base
            .checked_add(rva)
            .context("PE exception address overflow")
    };
    let offset = mapped_file_offset(segments, address(directory_rva)?, size, false)
        .context("PE exception directory is outside file-backed memory")?;
    let row_count = size / stride;
    if strict && row_count > limit as u64 {
        bail!("AMD64 PE exception directory exceeds owner evidence limits");
    }
    let read_size = row_count
        .min(limit as u64)
        .checked_mul(stride)
        .context("PE exception directory size overflow")?;
    let rows = data
        .read_bytes_at(offset, read_size)
        .map_err(|_| anyhow!("reading PE exception directory within metadata budget"))?;
    let mut result = RuntimeStarts {
        source: RuntimeStartSource::PeExceptionDirectory,
        entries: Vec::with_capacity((read_size / stride) as usize),
        truncated: row_count > limit as u64,
        skipped_empty: 0,
        skipped_shared_start: 0,
    };
    // The Windows loader sorts the exception directory by BeginAddress when
    // it maps an image, so a table Go's linker wrote out of order is still
    // what the process runs. Row order in the file carries no per-row
    // meaning: restore the sorted order instead of refusing the table (H5).
    let mut rows: Vec<&[u8]> = rows.chunks_exact(stride as usize).collect();
    rows.sort_unstable_by_key(|row| u32::from_le_bytes(row[..4].try_into().unwrap()));
    // A record is four bytes, but one metadata read per row exhausted the
    // 65,536-operation budget on a table with more rows (H5). Read the
    // containing file page once and answer every record in it from that
    // page, so the budget counts bytes rather than rows.
    let mut unwind_pages: BTreeMap<u64, &'data [u8]> = BTreeMap::new();
    let mut read_unwind = |rva: u64| -> Result<&'data [u8]> {
        let address = address(rva)?;
        let offset = mapped_file_offset(segments, address, 4, false)
            .context("PE unwind record has no file-backed mapping")?;
        const PAGE_BYTES: u64 = 4096;
        let page = offset & !(PAGE_BYTES - 1);
        let bytes = match unwind_pages.get(&page) {
            Some(bytes) => *bytes,
            None => {
                let length = data.len().map_err(|_| anyhow!("reading PE file length"))?;
                let size = page
                    .saturating_add(PAGE_BYTES)
                    .min(length)
                    .saturating_sub(page);
                let bytes = data
                    .read_bytes_at(page, size)
                    .map_err(|_| anyhow!("reading PE unwind record within metadata budget"))?;
                unwind_pages.insert(page, bytes);
                bytes
            }
        };
        let at = usize::try_from(offset - page).context("PE unwind record page offset overflow")?;
        bytes
            .get(at..at + 4)
            .context("PE unwind record is truncated")
    };
    // The owners of a directory of any size leave out a row whose end is not
    // after its start, which the system's lookup never takes, and a row that
    // starts where such a row does, which it may not find
    // (`pe_eh::kinds::build`). Neither is an owner.
    let empty_starts: std::collections::HashSet<u32> = if any_size && stride == 12 {
        rows.iter()
            .filter_map(|row| {
                let begin = u32::from_le_bytes(row[..4].try_into().ok()?);
                let end = u32::from_le_bytes(row[4..8].try_into().ok()?);
                (begin >= end).then_some(begin)
            })
            .collect()
    } else {
        std::collections::HashSet::new()
    };
    let mut previous = None;
    let mut previous_end = 0;
    for row in rows {
        let begin_rva = u64::from(u32_at(row, 0, 1)?);
        if any_size && empty_starts.contains(&(begin_rva as u32)) {
            if u64::from(u32_at(row, 4, 1)?) <= begin_rva {
                result.skipped_empty += 1;
            } else {
                result.skipped_shared_start += 1;
            }
            continue;
        }
        if begin_rva == 0 {
            bail!("invalid PE exception function address");
        }
        if previous.is_some_and(|old| begin_rva <= old) {
            bail!("duplicate PE exception function address");
        }
        previous = Some(begin_rva);
        let (size, fragment) = if stride == 12 {
            let end_rva = u64::from(u32_at(row, 4, 1)?);
            let unwind_rva = u64::from(u32_at(row, 8, 1)?);
            let length = end_rva
                .checked_sub(begin_rva)
                .context("PE exception function range is reversed")?;
            let fragment = match read {
                RuntimeUnwindRead::Ranges
                | RuntimeUnwindRead::VerifiedPeOwners
                | RuntimeUnwindRead::VerifiedPeOwnersAnySize => false,
                RuntimeUnwindRead::Fragments | RuntimeUnwindRead::FragmentsAnySize
                    if unwind_rva & 1 != 0 =>
                {
                    true
                }
                RuntimeUnwindRead::Fragments | RuntimeUnwindRead::FragmentsAnySize => {
                    // CHAININFO describes a secondary portion of an unwind range.
                    if unwind_rva == 0 {
                        bail!("invalid PE unwind record RVA");
                    }
                    read_unwind(unwind_rva)?[0] & (4 << 3) != 0
                }
            };
            if strict {
                if begin_rva < previous_end || length == 0 {
                    bail!("overlapping or empty AMD64 PE exception function range");
                }
                previous_end = end_rva;
                let read = |rva: u64, length: u64| {
                    if ranges_overlap(rva..rva.checked_add(length)?, directory_rva, size) {
                        return None;
                    }
                    let offset = mapped_file_offset(segments, address(rva).ok()?, length, false)?;
                    data.read_bytes_at(offset, length).ok()
                };
                let executable_handler = |rva| {
                    address(rva)
                        .ok()
                        .is_some_and(|va| mapped_file_offset(segments, va, 1, true).is_some())
                };
                if !pe_x64_unwind_info_is_owner(unwind_rva, length, read, executable_handler) {
                    continue;
                }
            }
            (Some(length), fragment)
        } else {
            let unwind = u32_at(row, 4, 1)?;
            match unwind & 3 {
                0 => {
                    if unwind == 0 {
                        bail!("invalid ARM64 unwind record RVA");
                    }
                    let header = u32_at(read_unwind(u64::from(unwind))?, 0, 1)?;
                    (Some(u64::from(header & 0x3ffff) * 4), false)
                }
                flag @ (1 | 2) => (Some(u64::from((unwind >> 2) & 0x7ff) * 4), flag == 2),
                _ => (None, true), // Jump-island link to another .pdata row.
            }
        };
        let address = address(begin_rva)?;
        if size == Some(0)
            || mapped_file_offset(segments, address, size.unwrap_or(1), true).is_none()
        {
            bail!("PE exception function range is outside executable file-backed memory");
        }
        result.entries.push(RuntimeStart {
            address,
            size,
            fragment,
        });
    }
    Ok(Some(result))
}

/// The stricter budget policy deliberately ignores synthetic or aliased raw
/// mappings. Accept section overlays only when they lie wholly outside these
/// original mapped ranges, as an Authenticode certificate normally does.
fn verify_pe_x64_owner_layout<'data, R: ReadRef<'data>>(
    image: &object::read::pe::PeFile64<'data, R>,
    file_len: u64,
) -> Result<()> {
    let endian = object::LittleEndian;
    let headers = image.nt_headers();
    let coff = &headers.file_header;
    let optional = &headers.optional_header;
    let image_size = u64::from(optional.size_of_image.get(endian));
    let header_size = u64::from(optional.size_of_headers.get(endian));
    let sections = image.section_table();
    let section_table_end = u64::from(image.dos_header().nt_headers_offset())
        + 4
        + size_of::<pe::ImageFileHeader>() as u64
        + u64::from(coff.size_of_optional_header.get(endian))
        + sections.len() as u64 * size_of::<pe::ImageSectionHeader>() as u64;
    // Windows bounds its image loader to at most 96 sections.
    if coff.machine.get(endian) != pe::IMAGE_FILE_MACHINE_AMD64
        || !(1..=96).contains(&sections.len())
        || !coff
            .characteristics
            .get(endian)
            .contains(pe::IMAGE_FILE_EXECUTABLE_IMAGE)
        || optional
            .image_base
            .get(endian)
            .checked_add(image_size)
            .is_none()
        || !(section_table_end..=file_len.min(image_size)).contains(&header_size)
    {
        bail!("sweep budget extension requires a linked AMD64 PE image");
    }
    let mut virtual_ranges = Vec::new();
    let mut file_ranges = Vec::new();
    for section in sections.iter() {
        let vm = u64::from(section.virtual_address.get(endian));
        let vm_size = u64::from(section.virtual_size.get(endian));
        let raw = u64::from(section.pointer_to_raw_data.get(endian));
        let raw_size = u64::from(section.size_of_raw_data.get(endian));
        let mapped_size = vm_size.max(raw_size);
        if mapped_size != 0 {
            if vm < header_size || vm + mapped_size > image_size {
                bail!("AMD64 PE section is outside the declared image");
            }
            virtual_ranges.push((vm, vm + mapped_size));
        }
        if raw_size != 0 {
            if raw < header_size || raw + raw_size > file_len {
                bail!("AMD64 PE section is outside the original file data");
            }
            file_ranges.push((raw, raw + raw_size));
        }
    }
    for ranges in [&mut virtual_ranges, &mut file_ranges] {
        ranges.sort_unstable();
        if ranges.windows(2).any(|pair| pair[0].1 > pair[1].0) {
            bail!("overlapping AMD64 PE sections");
        }
    }
    Ok(())
}

fn pe_x64_unwind_info_is_owner<'data>(
    rva: u64,
    function_size: u64,
    read: impl Fn(u64, u64) -> Option<&'data [u8]>,
    executable_handler: impl Fn(u64) -> bool,
) -> bool {
    const HANDLER_FLAGS: u8 = 3;
    if rva == 0 || !rva.is_multiple_of(4) {
        // An indirect RUNTIME_FUNCTION row is not an independent owner.
        return false;
    }
    let Some(header) = read(rva, 4) else {
        return false;
    };
    let (version, flags, prologue) = (header[0] & 7, header[0] >> 3, header[1]);
    // This eligibility check understands only V1 and refuses CHAININFO,
    // reserved flags and newer formats. Other readers remain unchanged.
    if version != 1 || flags & !HANDLER_FLAGS != 0 || u64::from(prologue) > function_size {
        return false;
    }
    let count = usize::from(header[2]);
    let frame_register = header[3] & 15;
    if frame_register == 0 && header[3] >> 4 != 0 {
        return false;
    }
    let code_end = 4 + 2 * count;
    let handler_offset = code_end.next_multiple_of(4);
    let record_len = if flags == 0 {
        handler_offset
    } else {
        handler_offset + 4
    };
    let Some(record) = read(rva, record_len as u64) else {
        return false;
    };
    let mut at = 4;
    let mut previous_offset = prologue;
    while at < code_end {
        let code_offset = record[at];
        let (operation, extra) = (record[at + 1] & 15, record[at + 1] >> 4);
        if code_offset > previous_offset {
            return false;
        }
        previous_offset = code_offset;
        let slots = match (operation, extra) {
            (0 | 2, _) | (10, 0 | 1) => 1,
            (3, 0) if frame_register != 0 => 1,
            (1, 0) | (4 | 8, _) => 2,
            (1, 1) | (5 | 9, _) => 3,
            _ => return false,
        };
        at += slots * 2;
    }
    if at != code_end {
        return false;
    }
    if flags == 0 {
        return true;
    }
    let handler = u64::from(u32::from_le_bytes(
        record[handler_offset..].try_into().unwrap(),
    ));
    handler != 0 && executable_handler(handler)
}

/// Report a nonzero `cryptid` from `LC_ENCRYPTION_INFO[_64]`. Several
/// commands are merged into one covering range and the first nonzero ID.
fn macho_encryption<'data, Mach, R>(
    file: &MachOFile<'data, Mach, R>,
) -> Result<Option<ImageEncryption>>
where
    Mach: MachHeader,
    R: ReadRef<'data>,
{
    let endian = file.endian();
    // The object parser keeps the commands that precede a malformed one, so
    // an image with a damaged command tail still opens. Read the same prefix
    // here: failing on the tail would refuse images that opened before this
    // check existed. A recognized encryption command that is too short to
    // carry its fields is still an error, because its `cryptid` is unknown.
    let Ok(mut commands) = file.macho_load_commands() else {
        return Ok(None);
    };
    let mut found: Option<(u32, u64, u64)> = None;
    while let Ok(Some(command)) = commands.next() {
        let (offset, size, cryptid) = match command.cmd() {
            macho::LC_ENCRYPTION_INFO => {
                let info = command.data::<macho::EncryptionInfoCommand32<Mach::Endian>>()?;
                (
                    info.cryptoff.get(endian),
                    info.cryptsize.get(endian),
                    info.cryptid.get(endian),
                )
            }
            macho::LC_ENCRYPTION_INFO_64 => {
                let info = command.data::<macho::EncryptionInfoCommand64<Mach::Endian>>()?;
                (
                    info.cryptoff.get(endian),
                    info.cryptsize.get(endian),
                    info.cryptid.get(endian),
                )
            }
            _ => continue,
        };
        // A zero `cryptid` or an empty range declares no ciphertext.
        if cryptid == 0 || size == 0 {
            continue;
        }
        let start = u64::from(offset);
        let end = start + u64::from(size);
        found = Some(match found {
            Some((first, low, high)) => (first, low.min(start), high.max(end)),
            None => (cryptid, start, end),
        });
    }
    Ok(found.map(|(cryptid, start, end)| ImageEncryption {
        status: "unsupported",
        scheme: "macho_encryption_info",
        cryptid,
        file_offset: start,
        size: end - start,
        reason: format!(
            "Mach-O encryption info declares cryptid {cryptid}: {} file bytes at offset 0x{start:x} are ciphertext and cannot be disassembled or decompiled",
            end - start
        ),
    }))
}

/// Layout warnings an image's trailer may add to its open warnings, and the
/// longest one kept (a layout writes at most this many, the summaries first,
/// each a few hundred bytes plus at most 16 unapplied-relocation examples).
const MAX_LAYOUT_WARNINGS: usize = 8;
const MAX_LAYOUT_WARNING_BYTES: usize = 8192;

fn bounded_warning(mut warning: String, limit: usize) -> String {
    if warning.len() > limit {
        let mut end = limit;
        while !warning.is_char_boundary(end) {
            end -= 1;
        }
        warning.truncate(end);
        warning.push_str(" [truncated]");
    }
    warning
}

const RAW_OBJECT_WARNING: &str = "{format} opened without its layout: a relocatable object's \
     sections have no addresses until it is linked. zword lays out x86-64 and AArch64 objects \
     (ELF and COFF) when they are analyzed from a store: import the file, then sweep-prepare, \
     decompile or the MCP tools analyze its laid-out image";

/// The kind of a COFF object or import object, from its header.
fn coff_object_kind(source: &mut ImageInput) -> Result<Option<crate::coff_obj::CoffKind>> {
    let length = source.len()?;
    let mut head = [0u8; 64];
    source.seek(SeekFrom::Start(0))?;
    let read = source.read(&mut head)?;
    Ok(crate::coff_obj::probe(&head[..read], length))
}

/// The open warning of a relocatable ELF object read as it is stored.
fn raw_relocatable_warning(source: &mut ImageInput) -> Result<Option<String>> {
    let mut head = [0u8; 20];
    source.seek(SeekFrom::Start(0))?;
    if source.read(&mut head)? < head.len() {
        return Ok(None);
    }
    if let Some(reason) = crate::elf_rel::unsupported_reason(&head) {
        return Ok(Some(reason));
    }
    Ok(
        crate::elf_rel::relocatable_architecture(&head).map(|architecture| {
            let warning = RAW_OBJECT_WARNING.replace("{format}", "relocatable ELF object (ET_REL)");
            if architecture == "arm" {
                // The text every other object has always had names two
                // architectures; an ARM object is told about its own.
                warning.replace(
                    "x86-64 and AArch64 objects (ELF and COFF)",
                    "ELF32 ARM objects, like x86-64 and AArch64 ones (ELF and COFF),",
                )
            } else {
                warning
            }
        }),
    )
}

/// The file in a stored object's directory that holds the binary ID of the
/// object's laid-out image. Versioned with the layout rules.
pub const OBJECT_LAYOUT_POINTER: &str = "object-layout-v2.id";

/// The file in a stored object's directory that holds the binary ID of a
/// Wii U RPX/RPL's laid-out ELF32 image. Versioned with the layout rules.
pub const RPX_LAYOUT_POINTER: &str = "wiiu-rpx-layout-v1.id";

/// The context of an error that is a property of a relocatable object (it
/// cannot be laid out), as opposed to an I/O or store failure while making
/// its layout. Callers that persist an explicit failed state check for it.
#[derive(Debug, Clone, Copy)]
pub struct ObjectLayoutFailed;

impl std::fmt::Display for ObjectLayoutFailed {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("laying out the relocatable object")
    }
}

/// Whether `error` says a relocatable object cannot be laid out.
pub fn is_object_layout_failure(error: &anyhow::Error) -> bool {
    error.downcast_ref::<ObjectLayoutFailed>().is_some()
}

/// An error that says an input is a relocatable object zword does not lay
/// out, so its code is not analyzed: an explicit unsupported state, not a
/// failure. The message says what the input is.
#[derive(Debug, Clone)]
pub struct UnsupportedObject(pub String);

impl std::fmt::Display for UnsupportedObject {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for UnsupportedObject {}

/// Whether a PS-X EXE uses a load layout outside its backend.
pub fn unsupported_psx(error: &anyhow::Error) -> bool {
    matches!(
        error.downcast_ref::<psx::ParseError>(),
        Some(psx::ParseError::Unsupported(_))
    )
}

/// Whether a parsed executable uses a load layout outside its backend.
pub fn unsupported_native_layout(error: &anyhow::Error) -> bool {
    unsupported_psx(error)
        || matches!(
            error.downcast_ref::<xbe::ParseError>(),
            Some(xbe::ParseError::Unsupported(_))
        )
        || error
            .downcast_ref::<UnsupportedMachoArchitecture>()
            .is_some()
}

/// A Mach-O image (or universal slice) whose CPU subtype zword recognizes
/// but does not analyze: an explicit unsupported state, not a failure. The
/// message names the architecture and the reason.
#[derive(Debug, Clone)]
pub struct UnsupportedMachoArchitecture(pub String);

impl std::fmt::Display for UnsupportedMachoArchitecture {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for UnsupportedMachoArchitecture {}

/// The CPU subtype ID (the low 24 bits of `cpusubtype`) of the arm64e.x1
/// slices of macOS 27 universal binaries, whose full `cpusubtype` is
/// 0x8000000c (the versioned pointer-authentication ABI flag and ID 12).
pub const CPU_SUBTYPE_ARM64E_X1_ID: u32 = crate::macho_fixups::CPU_SUBTYPE_ARM64E_X1;

/// Whether a Mach-O CPU type and subtype name an arm64e.x1 slice.
pub fn is_arm64e_x1_subtype(cpu_type: u32, cpu_subtype: u32) -> bool {
    cpu_type == macho::CPU_TYPE_ARM64.0 && cpu_subtype & 0x00ff_ffff == CPU_SUBTYPE_ARM64E_X1_ID
}

/// Why a Mach-O CPU type and subtype is not analyzed, or `None` when it
/// may be. Every subtype zword recognizes is analyzed: arm64e.x1 is read
/// with the arm64e rules, since its header, load commands, chained-fixup
/// formats and pointer-authentication data match the arm64e slice of the
/// same binary (`macho_fixups::CPU_SUBTYPE_ARM64E_X1`), and its code with
/// the instructions of `crate::aarch64_ext` decoded.
pub fn unsupported_macho_subtype(_cpu_type: u32, _cpu_subtype: u32) -> Option<String> {
    None
}

/// The refusal sweep profiles before v147 seal for an arm64e.x1 input, word
/// for word as the builds that refused every x1 slice wrote it, so a plan
/// made under such a profile keeps its unsupported state.
pub fn legacy_arm64e_x1_refusal(cpu_subtype: u32) -> String {
    format!(
        "arm64e.x1 (cpu_subtype {cpu_subtype:#x}, the macOS 27 / iOS 27 \
         pointer-authentication ABI) is not supported yet: its fixup and \
         pointer-authentication formats have not been checked against arm64e, so its \
         code is not analyzed"
    )
}

/// The message of an [`UnsupportedObject`] error.
pub fn unsupported_object(error: &anyhow::Error) -> Option<&str> {
    error
        .downcast_ref::<UnsupportedObject>()
        .map(|unsupported| unsupported.0.as_str())
}

/// For a Mach-O relocatable object (MH_OBJECT, filetype 1) whose header
/// starts at `offset`, why its code is not analyzed. Its branches and
/// address references are unrelocated (`bl #0`, `call` to the next
/// instruction, ADRP pages of 0) until it is linked, and zword lays out ELF
/// and COFF objects only (elf_rel, coff_obj), so reading its single segment
/// as code would invent call targets.
pub fn macho_object_reason(file: &mut File, offset: u64) -> Result<Option<String>> {
    let mut header = [0u8; 16];
    file.seek(SeekFrom::Start(offset))?;
    let mut read = 0;
    while read < header.len() {
        match file.read(&mut header[read..])? {
            0 => return Ok(None),
            count => read += count,
        }
    }
    let little = match header[..4] {
        [0xcf | 0xce, 0xfa, 0xed, 0xfe] => true,
        [0xfe, 0xed, 0xfa, 0xcf | 0xce] => false,
        _ => return Ok(None),
    };
    let word = |at: usize| {
        let raw = [header[at], header[at + 1], header[at + 2], header[at + 3]];
        if little {
            u32::from_le_bytes(raw)
        } else {
            u32::from_be_bytes(raw)
        }
    };
    if word(12) != macho::MH_OBJECT.0 {
        return Ok(None);
    }
    let architecture = match word(4) {
        0x0100_000c => "arm64".to_owned(),
        0x0200_000c => "arm64_32".to_owned(),
        0x0100_0007 => "x86_64".to_owned(),
        7 => "i386".to_owned(),
        12 => "arm".to_owned(),
        other => format!("CPU type {other:#x}"),
    };
    Ok(Some(format!(
        "this is a relocatable Mach-O object (MH_OBJECT, {architecture}): its branches and \
         address references stay unrelocated until it is linked, and zword lays out and \
         relocates ELF and COFF objects only, so its code is not analyzed. Analyze the image it \
         is linked into; its symbol table is listed as stored (CLI symbols, MCP read_symbols)"
    )))
}

/// Which relocatable object `path` is, when zword lays it out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RelocatableObject {
    Elf,
    Coff,
}

/// Whether `path` is an object [`object_layout_snapshot`] lays out.
pub fn relocatable_object(path: &Path) -> Result<Option<RelocatableObject>> {
    let mut file = File::open(path)?;
    let length = file.metadata()?.len();
    let mut head = [0u8; 64];
    let read = file.read(&mut head)?;
    let head = &head[..read];
    if crate::elf_rel::relocatable_architecture(head).is_some() {
        return Ok(Some(RelocatableObject::Elf));
    }
    Ok(match crate::coff_obj::probe(head, length) {
        Some(kind) if crate::coff_obj::unsupported_reason(kind).is_none() => {
            Some(RelocatableObject::Coff)
        }
        _ => None,
    })
}

/// The store root of a snapshot path `<root>/objects/<id[..2]>/<id>/input*.bin`,
/// with the snapshot's binary ID.
fn snapshot_store_root(path: &Path) -> Option<(PathBuf, String)> {
    let file = path.file_name()?.to_str()?;
    if !(file.starts_with("input") && file.ends_with(".bin")) {
        return None;
    }
    let directory = path.parent()?;
    let id = directory.file_name()?.to_str()?;
    if id.len() != 64 || !id.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return None;
    }
    let prefix = directory.parent()?;
    if prefix.file_name()?.to_str()? != &id[..2] {
        return None;
    }
    let objects = prefix.parent()?;
    if objects.file_name()?.to_str()? != "objects" {
        return None;
    }
    Some((objects.parent()?.to_path_buf(), id.to_ascii_lowercase()))
}

/// For a stored relocatable object (ELF `ET_REL` x86-64/AArch64/ARM32, COFF
/// AMD64/ARM64), the verified snapshot of its laid-out image (see
/// [`crate::elf_rel`] and [`crate::coff_obj`]), made and stored on first
/// use. `None` for every other input, and for an object that is not in a
/// store directory. `resolve` returns the verified snapshot of a binary ID.
///
/// The laid-out image is a store object of its own, recorded in the
/// object's directory by [`OBJECT_LAYOUT_POINTER`], so every reader of the
/// object (sweeps, decompilation, names, references) reads the same bytes.
pub fn object_layout_snapshot(
    path: &Path,
    resolve: &mut dyn FnMut(&str) -> Result<PathBuf>,
) -> Result<Option<PathBuf>> {
    let Some(kind) = relocatable_object(path)? else {
        return Ok(None);
    };
    let Some(directory) = path.parent() else {
        return Ok(None);
    };
    let Some((root, source_id)) = snapshot_store_root(path) else {
        return Ok(None);
    };
    let pointer = directory.join(OBJECT_LAYOUT_POINTER);
    let recorded = std::fs::read_to_string(&pointer).ok();
    #[cfg(windows)]
    let recorded = recorded.filter(|_| {
        crate::store::trust::origin(&root) != crate::store::trust::Origin::Local
            || (crate::windows_path_trust::windows_profile::verify_confidential_directory(
                directory,
            )
            .is_ok()
                && File::open(&pointer).is_ok_and(|file| {
                    crate::windows_path_trust::windows_profile::verify_private_file(&file).is_ok()
                }))
    });
    if let Some(recorded) = recorded {
        let id = recorded.trim();
        if id.len() == 64 && id.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            // A missing or damaged layout is made again below.
            if let Ok(snapshot) = resolve(id) {
                return Ok(Some(snapshot));
            }
        }
    }
    let length = std::fs::metadata(path)?.len();
    if length > crate::elf_rel::MAX_OBJECT_BYTES {
        return Err(anyhow::anyhow!(
            "relocatable object is {length} bytes; zword lays out objects of at most {} MiB",
            crate::elf_rel::MAX_OBJECT_BYTES >> 20
        )
        .context(ObjectLayoutFailed));
    }
    let bytes = std::fs::read(path)?;
    let layout = match kind {
        RelocatableObject::Elf => crate::elf_rel::layout(&bytes, &source_id),
        RelocatableObject::Coff => crate::coff_obj::layout(&bytes, &source_id),
    }
    .context(ObjectLayoutFailed)?;
    drop(bytes);
    let digest = {
        use sha2::{Digest, Sha256};
        format!("{:x}", Sha256::digest(&layout.bytes))
    };
    let staged = crate::store::Materialization::new(&root)?;
    {
        use std::io::Write;
        let staged_path = staged.directory().join(&digest);
        #[cfg(unix)]
        let mut file = crate::store::private_file_options().open(&staged_path)?;
        #[cfg(windows)]
        let mut file = crate::windows_path_trust::windows_profile::create_private_generated_file(
            &staged_path,
        )?;
        #[cfg(not(any(unix, windows)))]
        let mut file = File::create(&staged_path)?;
        #[cfg(target_os = "macos")]
        {
            use std::os::fd::AsRawFd;
            crate::macos_path_trust::admit_fd(
                file.as_raw_fd(),
                crate::macos_path_trust::ObjectKind::ConfidentialFile,
            )
            .with_context(|| {
                crate::macos_path_trust::refusal("materialized image staging file", &staged_path)
            })?;
        }
        file.write_all(&layout.bytes)?;
        file.sync_all()?;
        #[cfg(windows)]
        crate::windows_path_trust::windows_profile::verify_private_file(&file)?;
    }
    let snapshot = crate::store::adopt_materialized(staged, &digest, layout.bytes.len() as u64)?;
    // Record the layout for later opens: written beside, then renamed over.
    let temporary = directory.join(format!(
        ".{OBJECT_LAYOUT_POINTER}.{}.{}.tmp",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |elapsed| elapsed.as_nanos())
    ));
    let recorded = (|| -> Result<()> {
        #[cfg(windows)]
        {
            use std::io::Write;

            crate::windows_path_trust::windows_profile::verify_confidential_directory(directory)?;
            let mut file =
                crate::windows_path_trust::windows_profile::create_private_generated_file(
                    &temporary,
                )?;
            file.write_all(digest.as_bytes())?;
            file.sync_all()?;
            crate::windows_path_trust::windows_profile::verify_private_file(&file)?;
            drop(file);
        }
        #[cfg(not(windows))]
        std::fs::write(&temporary, &digest)?;
        #[cfg(windows)]
        {
            std::fs::hard_link(&temporary, &pointer)?;
            if let Err(error) = crate::windows_path_trust::windows_profile::verify_private_file(
                &File::open(&pointer)?,
            ) {
                let _ = std::fs::remove_file(&pointer);
                return Err(error);
            }
            std::fs::remove_file(&temporary)?;
        }
        #[cfg(not(windows))]
        std::fs::rename(&temporary, &pointer)?;
        Ok(())
    })();
    if recorded.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    Ok(Some(snapshot.path))
}

/// For a stored Wii U RPX/RPL, the verified snapshot of its laid-out ELF32
/// image (see [`crate::wiiu_rpx`]), made and stored on first use. `None`
/// for every other input, and for an RPX that is not in a store directory.
/// `resolve` returns the verified snapshot of a binary ID.
///
/// The laid-out image is a store object of its own, recorded in the
/// object's directory by [`RPX_LAYOUT_POINTER`], so every reader of the
/// input (sweeps, decompilation, names, references) reads the same bytes.
pub fn rpx_layout_snapshot(
    path: &Path,
    resolve: &mut dyn FnMut(&str) -> Result<PathBuf>,
) -> Result<Option<PathBuf>> {
    let mut file = File::open(path)?;
    let mut head = [0u8; 64];
    let read = file.read(&mut head)?;
    if !crate::wiiu_rpx::is_wiiu_rpx(&head[..read]) {
        return Ok(None);
    }
    let Some(directory) = path.parent() else {
        return Ok(None);
    };
    let Some((root, _source_id)) = snapshot_store_root(path) else {
        return Ok(None);
    };
    let pointer = directory.join(RPX_LAYOUT_POINTER);
    let recorded = std::fs::read_to_string(&pointer).ok();
    #[cfg(windows)]
    let recorded = recorded.filter(|_| {
        crate::store::trust::origin(&root) != crate::store::trust::Origin::Local
            || (crate::windows_path_trust::windows_profile::verify_confidential_directory(
                directory,
            )
            .is_ok()
                && File::open(&pointer).is_ok_and(|file| {
                    crate::windows_path_trust::windows_profile::verify_private_file(&file).is_ok()
                }))
    });
    if let Some(recorded) = recorded {
        let id = recorded.trim();
        if id.len() == 64 && id.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            // A missing or damaged layout is made again below.
            if let Ok(snapshot) = resolve(id) {
                return Ok(Some(snapshot));
            }
        }
    }
    let length = file.metadata()?.len();
    if length > crate::wiiu_rpx::MAX_RPX_BYTES {
        return Err(anyhow::anyhow!(
            "Wii U RPX/RPL is {length} bytes; zword lays out inputs of at most {} MiB",
            crate::wiiu_rpx::MAX_RPX_BYTES >> 20
        )
        .context(ObjectLayoutFailed));
    }
    file.seek(SeekFrom::Start(0))?;
    let mut bytes = Vec::new();
    (&mut file)
        .take(crate::wiiu_rpx::MAX_RPX_BYTES + 1)
        .read_to_end(&mut bytes)?;
    drop(file);
    if bytes.len() as u64 > crate::wiiu_rpx::MAX_RPX_BYTES {
        return Err(anyhow::anyhow!(
            "Wii U RPX/RPL is larger than {} MiB",
            crate::wiiu_rpx::MAX_RPX_BYTES >> 20
        )
        .context(ObjectLayoutFailed));
    }
    let layout = crate::wiiu_rpx::layout(&bytes).context(ObjectLayoutFailed)?;
    drop(bytes);
    let digest = {
        use sha2::{Digest, Sha256};
        format!("{:x}", Sha256::digest(&layout.bytes))
    };
    let staged = crate::store::Materialization::new(&root)?;
    {
        use std::io::Write;
        let staged_path = staged.directory().join(&digest);
        #[cfg(unix)]
        let mut file = crate::store::private_file_options().open(&staged_path)?;
        #[cfg(windows)]
        let mut file = crate::windows_path_trust::windows_profile::create_private_generated_file(
            &staged_path,
        )?;
        #[cfg(not(any(unix, windows)))]
        let mut file = File::create(&staged_path)?;
        #[cfg(target_os = "macos")]
        {
            use std::os::fd::AsRawFd;
            crate::macos_path_trust::admit_fd(
                file.as_raw_fd(),
                crate::macos_path_trust::ObjectKind::ConfidentialFile,
            )
            .with_context(|| {
                crate::macos_path_trust::refusal("materialized image staging file", &staged_path)
            })?;
        }
        file.write_all(&layout.bytes)?;
        file.sync_all()?;
        #[cfg(windows)]
        crate::windows_path_trust::windows_profile::verify_private_file(&file)?;
    }
    let snapshot = crate::store::adopt_materialized(staged, &digest, layout.bytes.len() as u64)?;
    // Record the layout for later opens: written beside, then renamed over.
    let temporary = directory.join(format!(
        ".{RPX_LAYOUT_POINTER}.{}.{}.tmp",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |elapsed| elapsed.as_nanos())
    ));
    let recorded = (|| -> Result<()> {
        #[cfg(windows)]
        {
            use std::io::Write;

            crate::windows_path_trust::windows_profile::verify_confidential_directory(directory)?;
            let mut file =
                crate::windows_path_trust::windows_profile::create_private_generated_file(
                    &temporary,
                )?;
            file.write_all(digest.as_bytes())?;
            file.sync_all()?;
            crate::windows_path_trust::windows_profile::verify_private_file(&file)?;
            drop(file);
        }
        #[cfg(not(windows))]
        std::fs::write(&temporary, &digest)?;
        #[cfg(windows)]
        {
            std::fs::hard_link(&temporary, &pointer)?;
            if let Err(error) = crate::windows_path_trust::windows_profile::verify_private_file(
                &File::open(&pointer)?,
            ) {
                let _ = std::fs::remove_file(&pointer);
                return Err(error);
            }
            std::fs::remove_file(&temporary)?;
        }
        #[cfg(not(windows))]
        std::fs::rename(&temporary, &pointer)?;
        Ok(())
    })();
    if recorded.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    Ok(Some(snapshot.path))
}

fn parse_object(
    source: &ImageInput,
    open_warnings: &mut Vec<String>,
) -> Result<(ImageInfo, BTreeSet<usize>, bool)> {
    let cache = object::read::ReadCache::new(source.try_clone()?);
    let bounded = BoundedObjectRead::new(&cache, None);
    let object = object::File::parse(&bounded).map_err(|error| {
        bounded.parse_error(
            error,
            "parsing executable image within metadata read budget",
        )
    })?;
    let (info, high_vm_segments) = parse_object_info(&object, source.len()?, open_warnings)?;
    Ok((info, high_vm_segments, bounded.symbols_hidden()))
}

fn parse_object_info<'data, R: ReadRef<'data>>(
    object: &object::File<'data, R>,
    length: u64,
    open_warnings: &mut Vec<String>,
) -> Result<(ImageInfo, BTreeSet<usize>)> {
    let i386 = object.architecture() == object::Architecture::I386;
    if i386 && matches!(object, object::File::Pe64(_)) {
        bail!("i386 PE requires a PE32 optional header");
    }
    let mut segments = Vec::new();
    for segment in object.segments() {
        let (file_offset, file_size) = segment.file_range();
        if file_size != 0
            && file_offset
                .checked_add(file_size)
                .is_none_or(|end| end > length)
        {
            bail!("image segment extends beyond the file");
        }
        let flags = segment.flags();
        if i386
            && matches!(object, object::File::Pe32(_))
            && segment
                .address()
                .checked_add(segment.size())
                .is_none_or(|end| end > (1u64 << 32))
        {
            bail!("i386 PE segment exceeds the 32-bit address space");
        }
        let high_vm =
            matches!(flags, SegmentFlags::MachO { flags, .. } if flags.contains(macho::SG_HIGHVM));
        let (readable, writable, executable) = match flags {
            SegmentFlags::MachO { initprot, .. } => (
                initprot.contains(macho::VM_PROT_READ),
                initprot.contains(macho::VM_PROT_WRITE),
                initprot.contains(macho::VM_PROT_EXECUTE),
            ),
            _ => {
                let permissions = segment.permissions();
                (
                    permissions.readable(),
                    permissions.writable(),
                    permissions.executable(),
                )
            }
        };
        segments.push((
            Segment {
                name: segment.name().ok().flatten().map(str::to_owned),
                address: segment.address(),
                memory_size: segment.size(),
                file_offset,
                file_size,
                readable,
                writable,
                executable,
            },
            high_vm,
        ));
    }
    segments.sort_by_key(|(segment, _)| segment.address);
    let high_vm_segments = segments
        .iter()
        .enumerate()
        .filter_map(|(index, (_, high_vm))| high_vm.then_some(index))
        .collect();
    let segments: Vec<_> = segments.into_iter().map(|(segment, _)| segment).collect();
    let cli_entry = pe::IMAGE_DIRECTORY_ENTRY_COM_DESCRIPTOR;
    let cli_directory = match object {
        object::File::Pe32(file) => file.data_directory(cli_entry),
        object::File::Pe64(file) => file.data_directory(cli_entry),
        _ => None,
    }
    .and_then(|entry| {
        let rva = entry.virtual_address.get(object::LittleEndian);
        let size = entry.size.get(object::LittleEndian);
        (rva != 0 || size != 0).then_some(PeCliDirectory { rva, size })
    });
    use object::read::pe::{ImageNtHeaders as _, ImageOptionalHeader as _};
    let entry = match object {
        object::File::MachO32(file) => macho_entry(file, &segments)?,
        object::File::MachO64(file) => macho_entry(file, &segments)?,
        // PE/COFF: in a DLL an AddressOfEntryPoint of zero means the image
        // has no entry point (resource-only and /NOENTRY DLLs never have
        // one). object::File::entry() still returns ImageBase + 0, which
        // named the DOS header as the entry of every such DLL found by the
        // robustness sweep (for example Windows.UI.Xaml.Resources.win8rtm.dll).
        // An EXE has no such rule: the loader starts it at ImageBase + 0.
        object::File::Pe32(file) => pe_entry(
            file.nt_headers()
                .file_header
                .characteristics
                .get(object::LittleEndian),
            file.nt_headers().optional_header().address_of_entry_point(),
            object.entry(),
        ),
        object::File::Pe64(file) => pe_entry(
            file.nt_headers()
                .file_header
                .characteristics
                .get(object::LittleEndian),
            file.nt_headers().optional_header().address_of_entry_point(),
            object.entry(),
        ),
        _ => {
            let entry = object.entry();
            (entry != 0).then_some(entry)
        }
    };
    let encryption = match object {
        object::File::MachO32(file) => macho_encryption(file)?,
        object::File::MachO64(file) => macho_encryption(file)?,
        _ => None,
    };
    if let object::File::MachO64(file) = object {
        let header = file.macho_header();
        let endian = file.endian();
        if let Some(reason) =
            unsupported_macho_subtype(header.cputype(endian).0, header.cpusubtype(endian).0)
        {
            return Err(UnsupportedMachoArchitecture(reason).into());
        }
    }
    let architecture_variant = match object {
        object::File::MachO64(file) => {
            let header = file.macho_header();
            let endian = file.endian();
            crate::macho_fixups::architecture_variant(
                header.cputype(endian).0,
                header.cpusubtype(endian).0,
            )
        }
        _ => None,
    };
    let mut info = ImageInfo {
        format: format!("{:?}", object.format()).to_lowercase(),
        architecture: if object.sub_architecture() == Some(SubArchitecture::Arm64EC) {
            "arm64ec".to_owned()
        } else {
            format!("{:?}", object.architecture()).to_lowercase()
        },
        entry,
        segments,
        cli_directory,
        encryption,
        architecture_variant,
        armv7_macho_entry: None,
    };
    if let object::File::MachO32(file) = object
        && is_macho_armv7(file)
    {
        validate_macho_layout(file, length)?;
        match prove_macho_armv7_entry(file, &info, &high_vm_segments, length) {
            Ok(entry) => info.armv7_macho_entry = Some(entry),
            Err(reason) => open_warnings.push(format!(
                "Mach-O ARMv7 native entry analysis is unsupported: {reason:#}"
            )),
        }
    }
    Ok((info, high_vm_segments))
}

/// The entry of a PE image: `None` for a DLL (IMAGE_FILE_DLL) whose
/// AddressOfEntryPoint is zero (PE/COFF specification, optional header: "For
/// DLLs, an entry point is optional. When no entry point is present, this
/// field must be zero"), else ImageBase + AddressOfEntryPoint. The zero rule
/// is specified for DLLs only: an EXE with AddressOfEntryPoint zero is
/// started by the Windows loader at ImageBase, so that address stays the
/// observed entry, as before.
fn pe_entry(
    characteristics: object::pe::FileFlags,
    address_of_entry_point: u32,
    entry: u64,
) -> Option<u64> {
    let dll = characteristics.contains(object::pe::IMAGE_FILE_DLL);
    (entry != 0 && !(dll && address_of_entry_point == 0)).then_some(entry)
}

fn fileset_entry(
    mut commands: LoadCommandIterator<'_, object::LittleEndian>,
    segments: &[Segment],
    header_offset: u64,
    cpu: macho::CpuType,
) -> Result<Option<u64>> {
    let mut main = None;
    let mut thread = None;
    while let Some(command) = commands.next()? {
        if let Some(entry) = command.entry_point()? {
            if main
                .replace(entry.entryoff.get(object::LittleEndian))
                .is_some()
            {
                bail!("multiple LC_MAIN commands in selected fileset image");
            }
        } else if let Some((_, state)) = command.unix_thread()? {
            let (flavor, register_words, pc_offset) = match cpu {
                macho::CPU_TYPE_ARM64 => (6, 68, 8 + 32 * 8),
                macho::CPU_TYPE_X86_64 => (4, 42, 8 + 16 * 8),
                _ => unreachable!("fileset CPU was already validated"),
            };
            if u32_at(state, 0, 1)? != flavor {
                continue;
            }
            if u32_at(state, 4, 1)? != register_words
                || state.len() < 8 + register_words as usize * 4
            {
                bail!("invalid LC_UNIXTHREAD register state in selected fileset image");
            }
            if thread.replace(u64_at(state, pc_offset, 1)?).is_some() {
                bail!("multiple LC_UNIXTHREAD entry points in selected fileset image");
            }
        }
    }
    match main {
        Some(offset) => {
            let entry = macho_main_address(segments, header_offset, offset)?;
            if mapped_file_offset(segments, entry, 1, true).is_none() {
                bail!("selected fileset entry point is outside file-backed executable memory");
            }
            Ok(Some(entry))
        }
        // LC_UNIXTHREAD carries a raw program counter, not an offset into
        // this image. XNU's own entry in an arm64e kernelcache fileset (iOS
        // 27.2.1, com.apple.kernel) holds pc 0xfffffc000ebb4000, outside every
        // segment of the image. An unmapped pc is not an observed entry of
        // this image, so it is left out (entry null) instead of refusing the
        // whole selection, which made the kernel impossible to analyze. Thin
        // Mach-O images keep their LC_UNIXTHREAD pc unchecked in macho_entry.
        None => Ok(thread.filter(|&address| {
            address != 0 && mapped_file_offset(segments, address, 1, true).is_some()
        })),
    }
}

fn macho_main_address(segments: &[Segment], header_offset: u64, entry_offset: u64) -> Result<u64> {
    let mut text_segments = segments
        .iter()
        .filter(|segment| segment.name.as_deref() == Some("__TEXT"));
    let text = text_segments
        .next()
        .context("LC_MAIN has no __TEXT mapping")?;
    if text_segments.next().is_some() || text.file_offset != header_offset {
        bail!("LC_MAIN requires a unique __TEXT mapping at the Mach-O header");
    }
    text.address
        .checked_add(entry_offset)
        .context("LC_MAIN address overflow")
}

fn macho_entry<'data, Mach: MachHeader, R: ReadRef<'data>>(
    file: &MachOFile<'data, Mach, R>,
    segments: &[Segment],
) -> Result<Option<u64>> {
    if file.macho_header().filetype(file.endian()) == macho::MH_FILESET {
        bail!("Mach-O fileset requires selection of an embedded image");
    }
    let mut commands = file.macho_load_commands()?;
    while let Some(command) = commands.next()? {
        if let Some(entry) = command.entry_point()? {
            let offset = entry.entryoff.get(file.endian());
            let address = macho_main_address(segments, 0, offset)?;
            let mut targets = segments.iter().filter(|segment| {
                segment.executable
                    && address
                        .checked_sub(segment.address)
                        .is_some_and(|relative| {
                            relative < segment.file_size.min(segment.memory_size)
                        })
            });
            if targets.next().is_none() || targets.next().is_some() {
                bail!("LC_MAIN entry is outside a unique file-backed executable mapping");
            }
            return Ok(Some(address));
        }
    }
    // LC_UNIXTHREAD already carries a virtual program counter.
    let entry = file.entry();
    Ok((entry != 0).then_some(entry))
}

fn is_macho_armv7<'data, E: object::Endian, R: ReadRef<'data>>(
    file: &MachOFile<'data, macho::MachHeader32<E>, R>,
) -> bool {
    let header = file.macho_header();
    let endian = file.endian();
    file.is_little_endian()
        && header.cputype(endian) == macho::CPU_TYPE_ARM
        && header.cpusubtype(endian).id() == macho::CPU_SUBTYPE_ARM_V7
}

fn validate_macho_layout<'data, Mach: MachHeader, R: ReadRef<'data>>(
    file: &MachOFile<'data, Mach, R>,
    length: u64,
) -> Result<()> {
    let header = file.macho_header();
    let endian = file.endian();
    let (alignment, wrong_segment) = if header.is_type_64() {
        (8, macho::LC_SEGMENT)
    } else {
        (4, macho::LC_SEGMENT_64)
    };
    // The object parser can stop at a damaged command and return the prefix.
    let mut commands = file.macho_load_commands()?;
    let mut command_bytes = 0;
    while let Some(command) = commands.next()? {
        ensure!(
            command.cmdsize() % alignment == 0 && command.cmd() != wrong_segment,
            "invalid load command in Mach-O image"
        );
        command_bytes += u64::from(command.cmdsize());
        if let Some((segment, data)) = command.segment_32()? {
            segment.sections(endian, data)?;
        }
    }
    ensure!(
        command_bytes == u64::from(header.sizeofcmds(endian)),
        "Mach-O load command sizes disagree with the header"
    );
    for section in file.sections() {
        if let Some((offset, size)) = section.file_range()
            && size != 0
        {
            ensure!(
                offset.checked_add(size).is_some_and(|end| end <= length),
                "Mach-O section extends beyond the selected image"
            );
        }
    }
    Ok(())
}

fn prove_macho_armv7_entry<'data, E: object::Endian, R: ReadRef<'data>>(
    file: &MachOFile<'data, macho::MachHeader32<E>, R>,
    info: &ImageInfo,
    high_vm_segments: &BTreeSet<usize>,
    length: u64,
) -> Result<Armv7MachoEntry> {
    use macho::*;
    let endian = file.endian();
    let header = file.macho_header();
    ensure!(
        header.filetype(endian) == MH_EXECUTE,
        "the image is not an executable"
    );
    ensure!(
        info.encryption.is_none(),
        "the Mach-O declares encrypted bytes"
    );

    let mut entry_offset = None;
    let mut starts = None;
    let mut dice = None;
    let mut encryption_seen = false;
    let mut commands = file.macho_load_commands()?;
    while let Some(command) = commands.next()? {
        match command.cmd() {
            LC_MAIN => {
                let row = command.data::<EntryPointCommand<E>>()?;
                ensure!(
                    command.cmdsize() as usize == size_of::<EntryPointCommand<E>>()
                        && entry_offset.replace(row.entryoff.get(endian)).is_none(),
                    "invalid or duplicate LC_MAIN"
                );
            }
            LC_FUNCTION_STARTS | LC_DATA_IN_CODE => {
                let row = command.data::<LinkeditDataCommand<E>>()?;
                let table = if command.cmd() == LC_FUNCTION_STARTS {
                    &mut starts
                } else {
                    &mut dice
                };
                ensure!(
                    command.cmdsize() as usize == size_of::<LinkeditDataCommand<E>>()
                        && table.replace(row).is_none(),
                    "invalid or duplicate Mach-O linkedit command for ARMv7 entry analysis"
                );
            }
            LC_ENCRYPTION_INFO => {
                let row = command.data::<EncryptionInfoCommand32<E>>()?;
                ensure!(
                    !encryption_seen
                        && command.cmdsize() as usize == size_of::<EncryptionInfoCommand32<E>>()
                        && row.cryptid.get(endian) == 0
                        && u64::from(row.cryptoff.get(endian))
                            + u64::from(row.cryptsize.get(endian))
                            <= length,
                    "invalid or encrypted LC_ENCRYPTION_INFO"
                );
                encryption_seen = true;
            }
            LC_ENCRYPTION_INFO_64 => bail!("invalid 64-bit encryption command in ARMv7 Mach-O"),
            _ => {}
        }
    }
    let entry_offset = entry_offset.context("LC_MAIN is absent")?;
    let observed_entry = macho_main_address(&info.segments, 0, entry_offset)?;
    ensure!(
        entry_offset & 1 != 0 && observed_entry & 1 != 0 && info.entry == Some(observed_entry),
        "LC_MAIN does not supply a verified tagged Thumb entry"
    );

    let (text_index, text) = info
        .segments
        .iter()
        .enumerate()
        .find(|(_, segment)| segment.name.as_deref() == Some("__TEXT"))
        .context("missing __TEXT mapping")?;
    ensure!(
        text.readable && text.executable && !high_vm_segments.contains(&text_index),
        "__TEXT does not have an ordinary readable executable mapping"
    );
    let starts = starts.context("LC_FUNCTION_STARTS is absent")?;
    let starts_offset = u64::from(starts.dataoff.get(endian));
    let starts_size = u64::from(starts.datasize.get(endian));
    ensure!(
        starts_size != 0
            && macho_linkedit_contains_range(&info.segments, starts_offset, starts_size),
        "LC_FUNCTION_STARTS is outside a unique __LINKEDIT mapping"
    );
    let mut starts = starts.function_starts(endian, file.data(), text.address)?;
    ensure!(
        starts.next()? == Some(observed_entry),
        "first LC_FUNCTION_STARTS address disagrees with tagged LC_MAIN"
    );
    let start = observed_entry & !1;
    let end = starts
        .next()?
        .context("missing next LC_FUNCTION_STARTS address")?
        & !1;
    ensure!(
        end > start
            && end < (1u64 << 32)
            && mapped_file_offset(&info.segments, end, 2, true).is_some(),
        "the next function start is not a distinct mapped code address"
    );

    let file_offset = entry_offset & !1;
    let file_size = end - start;
    ensure!(
        segment_file_offset(text, start, file_size) == Some(file_offset)
            && info.segments.iter().enumerate().all(|(index, segment)| {
                index == text_index
                    || !ranges_overlap(start..end, segment.address, segment.memory_size)
            }),
        "the Thumb entry window is outside a unique executable mapping"
    );
    let mut sections = file.sections().filter(|section| {
        section.segment_name_bytes().ok().flatten() == Some(b"__TEXT")
            && section.name_bytes().ok() == Some(b"__text")
    });
    let section = sections.next().context("missing __TEXT,__text section")?;
    let object::SectionFlags::MachO { flags, .. } = section.flags() else {
        bail!("invalid __TEXT,__text section flags");
    };
    let (offset, size) = section
        .file_range()
        .context("unbacked __TEXT,__text section")?;
    let header_end = size_of::<MachHeader32<E>>() as u64 + u64::from(header.sizeofcmds(endian));
    ensure!(
        sections.next().is_none()
            && flags.typ() == S_REGULAR
            && flags.contains(S_ATTR_PURE_INSTRUCTIONS)
            && offset >= header_end
            && section
                .address()
                .checked_add(section.size())
                .is_some_and(|limit| end <= limit)
            && start
                .checked_sub(section.address())
                .and_then(|delta| offset.checked_add(delta))
                == Some(file_offset)
            && offset
                .checked_add(size)
                .is_some_and(|limit| file_offset + file_size <= limit),
        "the Thumb entry window does not match the file-backed __TEXT,__text section"
    );
    if let Some(dice) = dice {
        let offset = u64::from(dice.dataoff.get(endian));
        let size = u64::from(dice.datasize.get(endian));
        let stride = size_of::<DataInCodeEntry<E>>() as u64;
        if size != 0 {
            ensure!(
                size.is_multiple_of(stride)
                    && size / stride <= 65_536
                    && macho_linkedit_contains_range(&info.segments, offset, size),
                "invalid LC_DATA_IN_CODE table range"
            );
            let rows = file
                .data()
                .read_slice_at::<DataInCodeEntry<E>>(offset, (size / stride) as usize)
                .map_err(|_| anyhow!("reading LC_DATA_IN_CODE entries"))?;
            for row in rows {
                let offset = u64::from(row.offset.get(endian));
                let size = u64::from(row.length.get(endian));
                ensure!(
                    size != 0 && offset + size <= length,
                    "invalid LC_DATA_IN_CODE entry"
                );
                ensure!(
                    !ranges_overlap(file_offset..file_offset + file_size, offset, size),
                    "LC_DATA_IN_CODE marks bytes inside the Thumb entry window"
                );
            }
        }
    }
    Ok(Armv7MachoEntry {
        observed_entry,
        start,
        end,
        mode: ArmMode::Thumb,
        file_offset,
        file_size,
    })
}

// object::ReadCache retains every requested range. Keep malformed metadata from
// forcing arbitrary allocations while still allowing large executable files.
struct BoundedObjectRead<'a> {
    cache: &'a object::read::ReadCache<ImageInput>,
    slice: Option<&'a Range<u64>>,
    bytes_requested: Cell<u64>,
    read_operations: Cell<u32>,
    /// Set once a read that lies inside the file is refused by the per-read,
    /// cumulative byte or operation limit. The object parser reports such a
    /// refusal as invalid input, so callers consult this flag to name the
    /// real cause.
    budget_refused: Cell<bool>,
    /// The headers of an image whose symbol or string table is larger than
    /// one metadata read, with that table's counts set to zero. The object
    /// parser reads such a table whole when it opens the image; served these
    /// headers it opens the image without the table instead of failing.
    hidden_symbols: Option<Vec<u8>>,
}

impl<'a> BoundedObjectRead<'a> {
    const MAX_SINGLE_READ: u64 = 8 * 1024 * 1024;

    fn new(cache: &'a object::read::ReadCache<ImageInput>, slice: Option<&'a Range<u64>>) -> Self {
        let mut reader = Self {
            cache,
            slice,
            bytes_requested: Cell::new(0),
            read_operations: Cell::new(0),
            budget_refused: Cell::new(false),
            hidden_symbols: None,
        };
        reader.hidden_symbols = reader.headers_without_oversized_symbols();
        reader
    }

    /// Whether this reader presents the image without its symbol table.
    fn symbols_hidden(&self) -> bool {
        self.hidden_symbols.is_some()
    }

    /// Copy the image headers with the symbol table removed, when a Mach-O
    /// `LC_SYMTAB` or a PE COFF header names a symbol or string table that
    /// lies inside the file and is larger than one metadata read.
    fn headers_without_oversized_symbols(&self) -> Option<Vec<u8>> {
        const MAX_HEADER_BYTES: u64 = 256 * 1024;
        let length = self.slice.map_or_else(
            || self.cache.len().ok(),
            |range| Some(range.end - range.start),
        )?;
        let raw = |offset: u64, size: u64| {
            let range = self.file_range(offset..offset.checked_add(size)?).ok()?;
            self.cache.read_bytes_at(range.start, size).ok()
        };
        let oversized = |offset: u64, size: u64| {
            size > Self::MAX_SINGLE_READ
                && offset.checked_add(size).is_some_and(|end| end <= length)
        };
        let u32_le = |bytes: &[u8], at: usize| {
            bytes
                .get(at..at + 4)
                .map(|raw| u32::from_le_bytes(raw.try_into().expect("four bytes")))
        };
        let head = raw(0, 64.min(length))?;
        match u32_le(head, 0)? {
            magic @ (0xfeed_face | 0xfeed_facf) => {
                let (header, row) = if magic == 0xfeed_facf {
                    (32, 16)
                } else {
                    (28, 12)
                };
                let total = header + u64::from(u32_le(head, 20)?);
                if total > MAX_HEADER_BYTES || total > length {
                    return None;
                }
                let commands = raw(0, total)?;
                let mut cursor = header as usize;
                let mut hidden = None;
                for _ in 0..u32_le(commands, 16)? {
                    let size = u32_le(commands, cursor + 4)? as usize;
                    if size < 8 || cursor.checked_add(size)? > commands.len() {
                        break;
                    }
                    // LC_SYMTAB: symoff, nsyms, stroff, strsize.
                    if u32_le(commands, cursor)? == 2 && size >= 24 {
                        let symbols = u64::from(u32_le(commands, cursor + 12)?) * row;
                        let strings = u64::from(u32_le(commands, cursor + 20)?);
                        if oversized(u32_le(commands, cursor + 8)?.into(), symbols)
                            || oversized(u32_le(commands, cursor + 16)?.into(), strings)
                        {
                            let patched = hidden.get_or_insert_with(|| commands.to_vec());
                            patched[cursor + 12..cursor + 16].fill(0);
                            patched[cursor + 20..cursor + 24].fill(0);
                        }
                    }
                    cursor += size;
                }
                hidden
            }
            _ if head.starts_with(b"MZ") && head.len() >= 64 => {
                let headers = u64::from(u32_le(head, 0x3c)?);
                let file_header = raw(headers, 24)?;
                if &file_header[..4] != b"PE\0\0" {
                    return None;
                }
                let optional = u64::from(u16::from_le_bytes([file_header[20], file_header[21]]));
                let total = headers.checked_add(24 + optional)?;
                let pointer = u64::from(u32_le(file_header, 12)?);
                let symbols = u64::from(u32_le(file_header, 16)?) * 18;
                // The COFF string table follows the symbols and starts with its length.
                let strings = pointer
                    .checked_add(symbols)
                    .and_then(|at| Some((at, u64::from(u32_le(raw(at, 4)?, 0)?))));
                if pointer == 0
                    || total > MAX_HEADER_BYTES
                    || total > length
                    || !(oversized(pointer, symbols)
                        || strings.is_some_and(|(at, size)| oversized(at, size)))
                {
                    return None;
                }
                let mut patched = raw(0, total)?.to_vec();
                let at = headers as usize;
                patched[at + 12..at + 20].fill(0);
                Some(patched)
            }
            _ => None,
        }
    }

    fn budget_refused(&self) -> bool {
        self.budget_refused.get()
    }

    /// Describe a failed parse. When this reader refused a read that lies
    /// inside the file, the image is not at fault: its headers, symbol table
    /// or string table are larger than the budget, and that is said plainly.
    fn parse_error(&self, error: object::Error, context: &'static str) -> anyhow::Error {
        if self.budget_refused() {
            anyhow!(
                "unsupported: {context}: a header, symbol or string table of this image \
                 exceeds the metadata read budget (8 MiB per table, 64 MiB and 65,536 reads \
                 per image). This is a limit of the reader, not a defect of the image: {error}"
            )
        } else {
            anyhow!(error).context(context)
        }
    }

    /// Record a refused read as a budget refusal only when the request lies
    /// inside the file. A request past the end is a defect of the image.
    fn note_refusal(&self, offset: u64, size: u64) {
        let inside = offset
            .checked_add(size)
            .and_then(|end| self.file_range(offset..end).ok())
            .is_some_and(|range| self.cache.len().is_ok_and(|length| range.end <= length));
        if inside {
            self.budget_refused.set(true);
        }
    }

    /// Clear the sticky refusal flag before a read whose own refusals are
    /// inspected separately. Refusals from earlier reads of the same image
    /// (for example a symbol table the object parser opened without) must
    /// not be attributed to it.
    fn clear_budget_refused(&self) {
        self.budget_refused.set(false);
    }

    fn file_base(&self) -> u64 {
        self.slice.map_or(0, |range| range.start)
    }

    fn file_range(&self, logical: Range<u64>) -> Result<Range<u64>, ()> {
        if let Some(slice) = self.slice {
            if logical.start > logical.end || logical.end > slice.end - slice.start {
                return Err(());
            }
            return Ok(slice.start + logical.start..slice.start + logical.end);
        }
        Ok(logical)
    }

    fn charge(&self, bytes: u64) -> Result<(), ()> {
        self.charge_with_limit(bytes, Self::MAX_SINGLE_READ)
    }

    fn read_go_table(&self, offset: u64, size: u64) -> Result<&'a [u8], ()> {
        self.charge_with_limit(size, go_pclntab::MAX_TABLE_BYTES as u64)
            .inspect_err(|()| self.note_refusal(offset, size))?;
        let range = self.file_range(offset..offset.checked_add(size).ok_or(())?)?;
        self.cache.read_bytes_at(range.start, size)
    }

    fn charge_with_limit(&self, bytes: u64, max_single_read: u64) -> Result<(), ()> {
        const MAX_TOTAL_READS: u64 = 64 * 1024 * 1024;
        const MAX_OPERATIONS: u32 = 65_536;
        if bytes > max_single_read {
            return Err(());
        }
        let total = self.bytes_requested.get().checked_add(bytes).ok_or(())?;
        let operations = self.read_operations.get().checked_add(1).ok_or(())?;
        if total > MAX_TOTAL_READS || operations > MAX_OPERATIONS {
            return Err(());
        }
        self.bytes_requested.set(total);
        self.read_operations.set(operations);
        Ok(())
    }
}

impl<'a> ReadRef<'a> for &'a BoundedObjectRead<'a> {
    fn len(self) -> Result<u64, ()> {
        self.slice
            .map_or_else(|| self.cache.len(), |range| Ok(range.end - range.start))
    }

    fn read_bytes_at(self, offset: u64, size: u64) -> Result<&'a [u8], ()> {
        self.charge(size)
            .inspect_err(|()| self.note_refusal(offset, size))?;
        if let Some(headers) = &self.hidden_symbols
            && let Some(end) = offset.checked_add(size)
            && end <= headers.len() as u64
        {
            return Ok(&headers[offset as usize..end as usize]);
        }
        let range = self.file_range(offset..offset.checked_add(size).ok_or(())?)?;
        self.cache.read_bytes_at(range.start, size)
    }

    fn read_bytes_at_until(self, range: Range<u64>, delimiter: u8) -> Result<&'a [u8], ()> {
        let size = range.end.saturating_sub(range.start).min(4096);
        self.charge(size)
            .inspect_err(|()| self.note_refusal(range.start, size))?;
        self.cache
            .read_bytes_at_until(self.file_range(range)?, delimiter)
    }
}

fn parse_elf(file: &mut ImageInput) -> Result<(ImageInfo, ElfMetadata)> {
    let length = file.len()?;
    if length < 52 {
        bail!("ELF header is truncated");
    }
    file.seek(SeekFrom::Start(0))?;
    let mut header = [0_u8; 64];
    let count = length.min(header.len() as u64) as usize;
    file.read_exact(&mut header[..count])?;
    let class = header[4];
    let endian = header[5];
    if !matches!(class, 1 | 2) || !matches!(endian, 1 | 2) {
        bail!("unsupported ELF class or byte order");
    }
    if class == 2 && length < 64 {
        bail!("ELF64 header is truncated");
    }
    let file_type = elf::FileType(u16_at(&header, 16, endian)?);
    let machine = u16_at(&header, 18, endian)?;
    if machine == elf::EM_386.0 && (class != 1 || endian != 1) {
        bail!("i386 ELF requires a little-endian ELF32 header");
    }
    let section_offset = if class == 2 {
        u64_at(&header, 40, endian)?
    } else {
        u64::from(u32_at(&header, 32, endian)?)
    };
    let (entry, ph_offset, ph_size, ph_count, expected_size) = if class == 2 {
        (
            u64_at(&header, 24, endian)?,
            u64_at(&header, 32, endian)?,
            u16_at(&header, 54, endian)? as u64,
            u16_at(&header, 56, endian)? as u64,
            56_u64,
        )
    } else {
        (
            u32_at(&header, 24, endian)? as u64,
            u32_at(&header, 28, endian)? as u64,
            u16_at(&header, 42, endian)? as u64,
            u16_at(&header, 44, endian)? as u64,
            32_u64,
        )
    };
    if ph_count == 0xffff {
        bail!("ELF extended program-header count is not supported yet");
    }
    if ph_count > 4096 || (ph_count > 0 && (ph_size < expected_size || ph_size > 4096)) {
        bail!("invalid ELF program-header dimensions");
    }
    let table_size = ph_size
        .checked_mul(ph_count)
        .context("ELF program-header overflow")?;
    let table_end = ph_offset
        .checked_add(table_size)
        .context("ELF program-header overflow")?;
    if table_end > length {
        bail!("ELF program headers extend beyond the file");
    }
    let mut segments = Vec::new();
    let arm32 = machine == elf::EM_ARM.0
        && class == 1
        && endian == 1
        && matches!(file_type, elf::ET_EXEC | elf::ET_DYN);
    let mips_i = machine == elf::EM_MIPS.0
        && class == 1
        && psx::supports_mips_i_elf(
            false,
            endian == 1,
            file_type.0,
            u32_at(&header, 36, endian)?,
        );
    let r5900 = crate::mips::is_r5900_elf_header(&header);
    let cell_isa = CellIsa::for_elf_header(&header);
    let power = crate::power::Variant::for_elf_header(&header);
    let mips = crate::mips64::Variant::for_elf_header(&header[..count]);
    let mut elf_metadata = ElfMetadata {
        linked_sections: matches!(file_type, elf::ET_EXEC | elf::ET_DYN) && section_offset != 0,
        lifecycle_file_type: (class == 2 && matches!(file_type, elf::ET_EXEC | elf::ET_DYN))
            .then_some(file_type),
        little_endian_elf64: class == 2 && endian == 1,
        sectionless_prospero: class == 2
            && endian == 1
            && header[7..9] == [9, 2]
            && file_type.0 == 0xfe18
            && machine == elf::EM_X86_64.0
            && section_offset == 0,
        arm32,
        arm32_static_executable: arm32 && file_type == elf::ET_EXEC,
        r5900_elf_flags: r5900.then(|| u32::from_le_bytes(header[36..40].try_into().unwrap())),
        os_abi: header[7],
        cell_isa,
        ..ElfMetadata::default()
    };
    let mut ph = [0_u8; 56];
    for index in 0..ph_count {
        file.seek(SeekFrom::Start(ph_offset + index * ph_size))?;
        file.read_exact(&mut ph[..expected_size as usize])?;
        let (type_, flags, offset, address, file_size, memory_size) = if class == 2 {
            (
                u32_at(&ph, 0, endian)?,
                u32_at(&ph, 4, endian)?,
                u64_at(&ph, 8, endian)?,
                u64_at(&ph, 16, endian)?,
                u64_at(&ph, 32, endian)?,
                u64_at(&ph, 40, endian)?,
            )
        } else {
            (
                u32_at(&ph, 0, endian)?,
                u32_at(&ph, 24, endian)?,
                u32_at(&ph, 4, endian)? as u64,
                u32_at(&ph, 8, endian)? as u64,
                u32_at(&ph, 16, endian)? as u64,
                u32_at(&ph, 20, endian)? as u64,
            )
        };
        let regions = match type_ {
            0x6474_e550 => Some(&mut elf_metadata.unwind_headers),
            2 if class == 2 => Some(&mut elf_metadata.dynamic_regions),
            _ => None,
        };
        elf_metadata.has_interpreter |= type_ == elf::PT_INTERP.0;
        if type_ == elf::PT_DYNAMIC.0 || type_ == elf::PT_INTERP.0 {
            elf_metadata.arm32_static_executable = false;
        }
        // PT_OPENBSD_MUTABLE (0x65a3dbe5) to PT_OPENBSD_BOOTDATA (0x65a41be6).
        elf_metadata.openbsd_program_header |= (0x65a3_dbe5..=0x65a4_1be6).contains(&type_);
        if let Some(regions) = regions {
            regions.push(ElfMetadataRegion {
                address,
                offset,
                size: file_size,
                memory_size,
                endian,
            });
        }
        if type_ != 1 {
            continue;
        }
        if file_size > memory_size {
            bail!("ELF LOAD segment {index} file size exceeds its memory size");
        }
        if offset.checked_add(file_size).is_none_or(|end| end > length) {
            bail!("ELF LOAD segment {index} extends beyond the file");
        }
        let end = address
            .checked_add(memory_size)
            .with_context(|| format!("ELF LOAD segment {index} address overflows"))?;
        if machine == elf::EM_386.0 && end > (1u64 << 32) {
            bail!("i386 ELF LOAD segment {index} exceeds the 32-bit address space");
        }
        if arm32 && end > (1u64 << 32) {
            bail!("ARM ELF LOAD segment {index} exceeds the 32-bit address space");
        }
        if mips_i && end > (1u64 << 32) {
            bail!("MIPS-I ELF LOAD segment {index} exceeds the 32-bit address space");
        }
        if matches!(
            machine,
            crate::sparc::EM_SPARC | crate::sparc::EM_SPARC32PLUS
        ) && class == 1
            && end > (1u64 << 32)
        {
            bail!("SPARC ELF32 LOAD segment {index} exceeds the 32-bit address space");
        }
        if machine == crate::xtensa::EM_XTENSA && class == 1 && end > (1u64 << 32) {
            bail!("Xtensa ELF32 LOAD segment {index} exceeds the 32-bit address space");
        }
        if machine == crate::power::EM_PPC && class == 1 && end > (1u64 << 32) {
            bail!("PowerPC ELF32 LOAD segment {index} exceeds the 32-bit address space");
        }
        if machine == crate::riscv::EM_RISCV && class == 1 && end > (1u64 << 32) {
            bail!("RISC-V ELF32 LOAD segment {index} exceeds the 32-bit address space");
        }
        if r5900 && end > (1u64 << 32) {
            bail!("R5900 ELF LOAD segment {index} exceeds the 32-bit address space");
        }
        if mips.is_some_and(|variant| !variant.wide()) && end > (1u64 << 32) {
            bail!("MIPS ELF32 LOAD segment {index} exceeds the 32-bit address space");
        }
        segments.push(Segment {
            name: Some(format!("LOAD_{index}")),
            address,
            memory_size,
            file_offset: offset,
            file_size,
            readable: flags & 4 != 0,
            writable: flags & 2 != 0,
            executable: flags & 1 != 0,
        });
    }
    segments.sort_by_key(|s| s.address);
    validate_elf_overlaps(&segments)?;
    if elf_metadata
        .r5900_elf_flags
        .is_some_and(|flags| flags & crate::mips::R5900_ABI2 != 0)
    {
        // ABI2 executables can place Vector Unit instructions in the same
        // executable LOAD as Emotion Engine code.
        elf_metadata.r5900_code_ranges = Some(
            r5900_elf_code_ranges(file, &segments, true)
                .context("unsupported R5900 ABI2 executable section metadata")?
                .context("unsupported R5900 ABI2 image without verified Emotion Engine text")?,
        );
    } else if r5900 && section_offset != 0 {
        elf_metadata.r5900_code_ranges =
            r5900_elf_code_ranges(file, &segments, false).ok().flatten();
    }
    let mut display_entry = (entry != 0).then_some(entry);
    if power == Some(crate::power::Variant::Ppc64) {
        // The ABI field of `e_flags` says ELFv1 (1) or ELFv2 (2), but some
        // linkers (ld.lld) write 2 for ELFv1 output too: an entry that is a
        // function descriptor also shows ELFv1.
        elf_metadata.power_elfv1 = u32_at(&header, 48, endian)? & 3 != 2;
        // ELFv1 `e_entry` names a function descriptor in data; its first
        // doubleword is the code address.
        if entry != 0
            && mapped_file_offset(&segments, entry, 8, true).is_none()
            && let Some(offset) = mapped_file_offset(&segments, entry, 8, false)
        {
            let mut word = [0_u8; 8];
            file.seek(SeekFrom::Start(offset))?;
            file.read_exact(&mut word)?;
            let code = u64::from_be_bytes(word);
            if code.is_multiple_of(4) && mapped_file_offset(&segments, code, 4, true).is_some() {
                display_entry = Some(code);
                elf_metadata.power_elfv1 = true;
            }
        }
    }
    // Xtensa: the ABI (windowed or call0) is inferred from the entry
    // point's first instruction.
    let mut xtensa_architecture = crate::xtensa::WINDOWED_ARCHITECTURE;
    if machine == crate::xtensa::EM_XTENSA && class == 1 && endian == 1 && entry != 0 {
        let mut bytes = [0_u8; 3];
        let read = match mapped_file_offset(&segments, entry, 3, true) {
            Some(offset) => {
                file.seek(SeekFrom::Start(offset))?;
                file.read_exact(&mut bytes).is_ok()
            }
            None => false,
        };
        xtensa_architecture = crate::xtensa::architecture_for_entry(read.then_some(&bytes[..]));
    }
    if arm32 && entry != 0 {
        let mode = arm32_pointer_mode(entry);
        let address = entry & !1;
        let width = arm32_min_width(mode);
        display_entry = Some(address);
        if address.is_multiple_of(width)
            && mapped_file_offset(&segments, address, width, true).is_some()
        {
            elf_metadata.arm32_entry_mode = Some(mode);
        }
    }
    let architecture = match machine {
        3 => "i386".to_owned(),
        8 if mips_i => psx::ARCHITECTURE.to_owned(),
        8 if r5900 => crate::mips::R5900_ARCHITECTURE.to_owned(),
        8 if mips.is_some() => mips
            .map(crate::mips64::Variant::architecture)
            .unwrap_or_default()
            .to_owned(),
        8 => "mips".to_owned(),
        21 | 23 if cell_isa.is_some() => cell_isa.unwrap().architecture().to_owned(),
        40 => "arm".to_owned(),
        62 => "x86_64".to_owned(),
        183 => "aarch64".to_owned(),
        243 if endian == 1 && class == 2 => crate::riscv::RV64_ARCHITECTURE.to_owned(),
        243 if endian == 1 => crate::riscv::RV32_ARCHITECTURE.to_owned(),
        243 => "riscv".to_owned(),
        20 | 21 if power.is_some() => power
            .map(crate::power::Variant::architecture)
            .unwrap_or_default()
            .to_owned(),
        83 if class == 1 && endian == 1 => crate::avr::ARCHITECTURE.to_owned(),
        94 if class == 1 && endian == 1 => xtensa_architecture.to_owned(),
        2 | 18 | 43 if crate::sparc::Variant::for_elf(machine, class, endian).is_some() => {
            crate::sparc::Variant::for_elf(machine, class, endian)
                .map(crate::sparc::Variant::architecture)
                .unwrap_or_default()
                .to_owned()
        }
        _ => format!("machine_{machine}"),
    };
    let info = ImageInfo {
        format: "elf".to_owned(),
        architecture,
        entry: display_entry,
        segments,
        cli_directory: None,
        encryption: None,
        architecture_variant: None,
        armv7_macho_entry: None,
    };
    if let Some(isa) = cell_isa
        && section_offset != 0
        && info
            .segments
            .iter()
            .all(|load| load.address + load.memory_size <= isa.address_space_end())
    {
        match isa {
            CellIsa::Ppu => {
                if let Ok((mut code, entry)) = ps3_ppu::native_layout(file, &info) {
                    code.sort_unstable_by_key(|r| (r.start, r.end));
                    elf_metadata.cell_code_ranges = merge_instruction_ranges(code);
                    elf_metadata.ppu_entry = entry;
                }
            }
            CellIsa::Spu => {
                elf_metadata.cell_code_ranges =
                    spu_elf_code_ranges(file, &info.segments).ok().flatten();
            }
        }
    }
    Ok((info, elf_metadata))
}

fn spu_elf_code_ranges(file: &ImageInput, segments: &[Segment]) -> Result<Option<Vec<Range<u64>>>> {
    let cache = object::read::ReadCache::new(file.try_clone()?);
    let bounded = BoundedObjectRead::new(&cache, None);
    let object = object::File::parse(&bounded)?;
    let executable = elf_executable_sections(&object, segments, 16_384, None)?;
    let mut ranges = object
        .sections()
        .filter_map(|section| {
            let name = section.name_bytes().ok()?;
            if !matches!(name, b".init" | b".text" | b".fini") && !name.starts_with(b".text.") {
                return None;
            }
            let &(start, end) = executable.get(&section.index().0)?;
            (start.is_multiple_of(4) && end.is_multiple_of(4)).then_some(start..end)
        })
        .collect::<Vec<_>>();
    ranges.sort_unstable_by_key(|r| (r.start, r.end));
    Ok(merge_instruction_ranges(ranges))
}

fn r5900_elf_code_ranges(
    file: &ImageInput,
    segments: &[Segment],
    abi2: bool,
) -> Result<Option<Vec<Range<u64>>>> {
    let cache = object::read::ReadCache::new(file.try_clone()?);
    let bounded = BoundedObjectRead::new(&cache, None);
    let object = object::File::parse(&bounded)?;
    let executable = elf_executable_sections(&object, segments, 16_384, None)?;
    let mut sections = object
        .sections()
        .filter_map(|section| {
            if abi2 {
                let name = section.name_bytes().ok()?;
                if !matches!(name, b".init" | b".text" | b".fini") && !name.starts_with(b".text.") {
                    return None;
                }
            }
            executable.get(&section.index().0).copied()
        })
        .filter(|(start, end)| start.is_multiple_of(4) && end.is_multiple_of(4))
        .collect::<Vec<_>>();
    sections.sort_unstable();
    Ok(merge_instruction_ranges(
        sections.into_iter().map(|(start, end)| start..end),
    ))
}

fn merge_instruction_ranges(
    sections: impl IntoIterator<Item = Range<u64>>,
) -> Option<Vec<Range<u64>>> {
    let mut ranges: Vec<Range<u64>> = Vec::new();
    for Range { start, end } in sections {
        match ranges.last_mut() {
            Some(last) if start <= last.end => last.end = last.end.max(end),
            _ => ranges.push(start..end),
        }
    }
    (!ranges.is_empty()).then_some(ranges)
}

fn add_encoded_offset(base: u64, bytes: &[u8], offset: usize, endian: u8) -> Result<u64> {
    base.checked_add_signed(i64::from(u32_at(bytes, offset, endian)? as i32))
        .context("ELF unwind index offset overflow")
}

fn validate_elf_overlaps(segments: &[Segment]) -> Result<()> {
    for (index, left) in segments.iter().enumerate() {
        let left_end = left.address + left.memory_size;
        for right in &segments[index + 1..] {
            if right.address >= left_end {
                break;
            }
            if right.memory_size == 0 || !(left.executable || right.executable) {
                continue;
            }
            let overlap_len = (left_end - right.address).min(right.memory_size);
            let left_delta = right.address - left.address;
            let left_backed = left.file_size.saturating_sub(left_delta).min(overlap_len);
            let right_backed = right.file_size.min(overlap_len);
            if left.executable != right.executable
                || left_backed != right_backed
                || (left_backed != 0 && left.file_offset + left_delta != right.file_offset)
            {
                bail!(
                    "ambiguous ELF executable LOAD mapping at 0x{:x}",
                    right.address
                );
            }
        }
    }
    Ok(())
}

fn u16_at(data: &[u8], offset: usize, endian: u8) -> Result<u16> {
    let bytes: [u8; 2] = data[offset..offset + 2].try_into()?;
    Ok(if endian == 1 {
        u16::from_le_bytes(bytes)
    } else {
        u16::from_be_bytes(bytes)
    })
}

fn u32_at(data: &[u8], offset: usize, endian: u8) -> Result<u32> {
    let bytes: [u8; 4] = data[offset..offset + 4].try_into()?;
    Ok(if endian == 1 {
        u32::from_le_bytes(bytes)
    } else {
        u32::from_be_bytes(bytes)
    })
}

fn u64_at(data: &[u8], offset: usize, endian: u8) -> Result<u64> {
    let bytes: [u8; 8] = data[offset..offset + 8].try_into()?;
    Ok(if endian == 1 {
        u64::from_le_bytes(bytes)
    } else {
        u64::from_be_bytes(bytes)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn fileset_reverification_keeps_a_separate_table_hash_limit() -> Result<()> {
        let scratch = crate::strings::fixtures::Scratch::new("fileset-hash-limit");
        let bytes = fileset_starts::tests::kernel();
        // A plain path has no verification record, so both calls hash it.
        let path = crate::strings::fixtures::write(&scratch.0, &bytes);
        let parent = crate::strings::import_fixture(&scratch.0, &bytes);
        let id = crate::fileset_view::view_id(&parent, 0, false)?;
        let image = Image::open_fileset_image(&path, 0)?;
        let limit = bytes.len() as u64 - 1;
        let error = image
            .verified_fileset_read(&id, false, Some(limit), |_| Ok((0, ())))
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("input grew above configured limit")
        );
        image.verify_fileset_view(&id)?;
        Ok(())
    }

    /// A PE32+ x64 image whose `.rdata` holds a load configuration with a
    /// one-row control-flow guard table, `.rdata` being `rdata_size` bytes
    /// of file data; the data directory gives `directory_size` and the
    /// structure's own `Size` field `structure_size` (PR #54's fixture).
    fn guard_image(rdata_size: u32, directory_size: u32, structure_size: u32) -> Result<Image> {
        let mut bytes = crate::strings::fixtures::pe64();
        bytes.resize(0x400 + rdata_size as usize, 0);
        for (offset, value) in [
            (0x98 + 56, 0x2000 + rdata_size), // SizeOfImage
            (0x188 + 40 + 8, rdata_size),     // .rdata VirtualSize
            (0x188 + 40 + 16, rdata_size),    // .rdata SizeOfRawData
            (0x98 + 112 + 10 * 8, 0x2000),    // load configuration RVA
            (0x98 + 112 + 10 * 8 + 4, directory_size),
            (0x400, structure_size), // the structure's Size
            (0x400 + 0x90, 0x500),   // GuardFlags: instrumented, table present
            (0x500, 0x1000),         // the one CFG target: .text
        ] {
            bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }
        // GuardCFFunctionTable (RVA 0x2100, file 0x500) and its count.
        bytes[0x480..0x488].copy_from_slice(&0x1_4000_2100_u64.to_le_bytes());
        bytes[0x488..0x490].copy_from_slice(&1_u64.to_le_bytes());
        Image::open_snapshot_bytes(Path::new("guard.dll"), bytes.into())
    }

    /// PR #54: in a `.rdata` larger than one metadata read the reader
    /// before refuses the load configuration, which it reads to the end of
    /// the section; the bounded reader reads its first 0x94 bytes only.
    #[test]
    fn pe_guard_table_in_a_large_section_reads_only_the_fields_it_needs() -> Result<()> {
        let image = guard_image(0x80_1000, 0x94, 0x94)?;
        assert!(image.pe_guard_cf_functions(1).is_err());
        assert_eq!(
            image.pe_guard_cf_functions_bounded(1)?,
            (vec![(0x1_4000_1000, 0x500)], false)
        );
        Ok(())
    }

    /// The bounded read goes by the structure's own `Size`, as the reader
    /// before it and the loader do, not by the data directory's: a directory
    /// that gives fewer bytes than `GuardFlags` needs still finds the table,
    /// and a structure whose `Size` ends before `GuardFlags` has none.
    #[test]
    fn the_bounded_guard_read_goes_by_the_structures_own_size() -> Result<()> {
        for rdata in [0x1000, 0x80_1000] {
            let image = guard_image(rdata, 0x40, 0x94)?;
            assert_eq!(
                image.pe_guard_cf_functions_bounded(1)?,
                (vec![(0x1_4000_1000, 0x500)], false),
                "{rdata:#x}"
            );
            let image = guard_image(rdata, 0x94, 0x90)?;
            assert_eq!(image.pe_guard_cf_functions_bounded(1)?, (Vec::new(), false));
        }
        // In a small section both readers agree.
        for (directory, structure) in [(0x40, 0x94), (0x94, 0x94), (0x94, 0x90)] {
            let image = guard_image(0x1000, directory, structure)?;
            assert_eq!(
                image.pe_guard_cf_functions(1)?,
                image.pe_guard_cf_functions_bounded(1)?
            );
        }
        Ok(())
    }

    const CORTEX_M: &[u8] = include_bytes!("../tests/fixtures/arm32_modes/cortex-m.elf");
    const CORTEX_A: &[u8] = include_bytes!("../tests/fixtures/arm32_modes/cortex-a.elf");

    fn arm32_fixture(name: &str, bytes: &[u8]) -> Image {
        Image::open_snapshot_bytes(Path::new(name), Arc::from(bytes)).unwrap()
    }

    /// The executable section that bounds a function's extent for v134
    /// discovery: `.text` of the stripped branches fixture spans
    /// 0x10054..0x100ec (its readelf dump); the bytes after it, and every
    /// address of a non-ARM image, are in none.
    #[test]
    fn arm32_code_section_is_the_executable_section_holding_an_address() {
        let image = arm32_fixture(
            "cortex-a-branches.elf",
            include_bytes!("../tests/fixtures/arm32_modes/cortex-a-branches.elf"),
        );
        for address in [0x10054, 0x10098, 0x100eb] {
            assert_eq!(
                image.arm32_code_section(address),
                Some(0x10054..0x100ec),
                "{address:#x}"
            );
        }
        for address in [0x10053, 0x100ec, 0] {
            assert_eq!(image.arm32_code_section(address), None, "{address:#x}");
        }
        let elf64 = Image::open_snapshot_bytes(
            Path::new("elf64"),
            Arc::from(&crate::strings::fixtures::elf64()[..]),
        )
        .unwrap();
        assert_eq!(elf64.arm32_code_section(elf64.info.entry.unwrap()), None);
    }

    #[test]
    fn arm32_inline_tables_require_an_immutable_fixed_mapping() {
        let image = arm32_fixture("static", CORTEX_A);
        let address = image.info.entry.unwrap();
        let mut word = [0; 4];
        image
            .read_static_arm32_dispatch(address, &mut word)
            .unwrap();
        assert_eq!(word.as_slice(), image.read_code(address, 4).unwrap());
        assert!(
            image
                .read_static_arm32_dispatch(u64::MAX - 1, &mut word)
                .is_none()
        );
        // The first of three program headers maps executable code, the
        // third is a GNU_STACK header that can stand in for PT_DYNAMIC.
        for (offset, replacement) in [
            (52 + 24, 7u32),
            (52 + 64, 2),
            (52 + 64, 3),
            (16, 0x0028_0003),
        ] {
            let mut bytes = CORTEX_A.to_vec();
            bytes[offset..offset + 4].copy_from_slice(&replacement.to_le_bytes());
            let image = arm32_fixture("not-static", &bytes);
            assert!(
                image
                    .read_static_arm32_dispatch(address, &mut word)
                    .is_none()
            );
        }
    }

    #[test]
    fn arm32_go_section_reads_share_the_file_position_with_code_reads() {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/arm32_modes/cortex-a.elf");
        let image = Image::open(&path).unwrap();
        let entry = image.info.entry.unwrap();
        let code = image.read_code(entry, 16).unwrap();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                for _ in 0..32 {
                    assert!(!image.arm32_go_sections().unwrap());
                }
            });
            for _ in 0..128 {
                assert_eq!(image.read_code(entry, 16).unwrap(), code);
            }
        });
    }

    /// The hard-float AAPCS32 as `readelf -h -A` reports it: the GCC
    /// ARMv7-A link and the Cortex-M4F `-mfloat-abi=hard` image carry
    /// `EF_ARM_ABI_FLOAT_HARD` and `Tag_ABI_VFP_args: VFP registers`; the
    /// clang Cortex-M3 link and the `-mfloat-abi=softfp` image are
    /// soft-float (flags 0x5000200, no `Tag_ABI_VFP_args`).
    #[test]
    fn arm32_vfp_arguments_follow_the_elf_float_abi() {
        let gcc = |name: &str| {
            std::fs::read(format!(
                "{}/tests/fixtures/arm32_gcc/{name}.elf",
                env!("CARGO_MANIFEST_DIR")
            ))
            .unwrap()
        };
        for (name, bytes, hard) in [
            ("cortex-a.elf", CORTEX_A.to_vec(), true),
            ("cortex-m.elf", CORTEX_M.to_vec(), false),
            ("m4-hard-O2.elf", gcc("m4-hard-O2"), true),
            ("m4-softfp-O2.elf", gcc("m4-softfp-O2"), false),
        ] {
            assert_eq!(
                arm32_fixture(name, &bytes).arm32_vfp_arguments(),
                hard,
                "{name}"
            );
        }
    }

    /// The file-scope `aeabi` attributes of the clang Cortex-M3 and GCC
    /// ARMv7-A links (clang writes `Tag_conformance`, a string tag above 32,
    /// first), and the forms the reader refuses rather than misreads.
    #[test]
    fn arm32_build_attributes_read_the_file_scope_isa_tags() {
        let section = |bytes: &[u8]| {
            let object =
                object::read::elf::ElfFile32::<object::LittleEndian, _>::parse(bytes).unwrap();
            arm32_elf_attributes(&object)
        };
        assert_eq!(
            section(CORTEX_M),
            Some(Arm32BuildAttributes {
                cpu_arch_profile: u64::from(b'M'),
                arm_isa_use: 0,
                thumb_isa_use: 2,
                abi_vfp_args: 0,
            })
        );
        assert_eq!(
            section(CORTEX_A),
            Some(Arm32BuildAttributes {
                cpu_arch_profile: u64::from(b'A'),
                arm_isa_use: 1,
                thumb_isa_use: 2,
                abi_vfp_args: 1,
            })
        );
        // Version 'A', one "aeabi" subsection, one Tag_File sub-subsection:
        // Tag_CPU_name "x", Tag_CPU_arch_profile 'M', Tag_THUMB_ISA_use 2;
        // Tag_ARM_ISA_use is absent and so 0.
        let file = [5, b'x', 0, 7, b'M', 9, 2];
        let mut sub = vec![1];
        sub.extend((5 + file.len() as u32).to_le_bytes());
        sub.extend(file);
        let mut bytes = vec![b'A'];
        bytes.extend((4 + 6 + sub.len() as u32).to_le_bytes());
        bytes.extend(b"aeabi\0");
        bytes.extend(&sub);
        let thumb_only = Arm32BuildAttributes {
            cpu_arch_profile: u64::from(b'M'),
            arm_isa_use: 0,
            thumb_isa_use: 2,
            abi_vfp_args: 0,
        };
        assert_eq!(parse_arm32_build_attributes(&bytes), Some(thumb_only));
        // Another vendor's subsection is skipped.
        let mut vendor = vec![b'A'];
        vendor.extend(12_u32.to_le_bytes());
        vendor.extend(b"gnu\0\x01\x02\x03\x04");
        vendor.extend(&bytes[1..]);
        assert_eq!(parse_arm32_build_attributes(&vendor), Some(thumb_only));
        // Another format version, a length past the end, an unterminated
        // string and a truncated ULEB128 are no evidence.
        let mut version = bytes.clone();
        version[0] = b'B';
        assert_eq!(parse_arm32_build_attributes(&version), None);
        let mut long = bytes.clone();
        long[1] = long[1].wrapping_add(1);
        assert_eq!(parse_arm32_build_attributes(&long), None);
        assert_eq!(
            parse_arm32_build_attributes(&bytes[..bytes.len() - 5]),
            None
        );
        let mut uleb = bytes.clone();
        *uleb.last_mut().unwrap() = 0x82;
        assert_eq!(parse_arm32_build_attributes(&uleb), None);
        assert_eq!(parse_arm32_build_attributes(b"A"), None);
    }

    /// The stripped Cortex-M3 fixture declares a Thumb-only core; the
    /// ARMv7-A one, an 'A' profile copy of the Cortex-M3 one, and a copy
    /// whose entry and reset vector are both even, do not. The raw-view
    /// core mode (`arm32_core_mode`) of every ELF stays `None`.
    #[test]
    fn a_stripped_cortex_m_elf_declares_a_thumb_only_core() {
        let image = arm32_fixture("cortex-m.elf", CORTEX_M);
        for address in [0x0800_0010, 0x0800_0038, 0x0800_0048] {
            assert_eq!(image.arm32_elf_core_mode(address), Some(ArmMode::Thumb));
            assert_eq!(image.arm32_core_mode(address), None);
        }
        // Odd addresses, the bss and unmapped addresses have no mode.
        for address in [0x0800_0049, 0x2000_0000, 0x0900_0000] {
            assert_eq!(image.arm32_elf_core_mode(address), None);
        }
        let image = arm32_fixture("cortex-a.elf", CORTEX_A);
        assert_eq!(image.arm32_elf_core_mode(0x10094), None);
        assert_eq!(image.arm32_relocated_pointer_mode(0x100a0), None);
        // The PIE fixture's table in .data holds R_ARM_RELATIVE words 0x16d
        // (T32 via_pointer) and 0x174 (A32 arm_pointed); its literal pool in
        // .text holds two more, which name data.
        let pie = include_bytes!("../tests/fixtures/arm32_modes/cortex-a-pie.elf");
        let image = arm32_fixture("cortex-a-pie.elf", pie);
        assert_eq!(
            image.arm32_relocated_pointer_mode(0x16c),
            Some(ArmMode::Thumb)
        );
        assert_eq!(
            image.arm32_relocated_pointer_mode(0x174),
            Some(ArmMode::Arm)
        );
        for address in [0x16d, 0x175, 0x17c] {
            assert_eq!(
                image.arm32_relocated_pointer_mode(address),
                None,
                "{address:#x}"
            );
        }
        assert_eq!(
            image.arm32_relocated_pointer_starts(),
            [
                (0x16c, ArmMode::Thumb, 0x1254),
                (0x174, ArmMode::Arm, 0x1258)
            ]
        );
        // A core that declares no A32 code makes an even word no evidence.
        // Tag_CPU_arch_profile (7) 'A', Tag_ARM_ISA_use (8) 1.
        let mut thumb_only = pie.to_vec();
        let at = thumb_only
            .windows(4)
            .position(|window| window == [7, b'A', 8, 1])
            .unwrap();
        thumb_only[at + 3] = 0;
        let image = arm32_fixture("pie-thumb-only.elf", &thumb_only);
        assert_eq!(image.arm32_relocated_pointer_mode(0x174), None);
        assert_eq!(
            image.arm32_relocated_pointer_mode(0x16c),
            Some(ArmMode::Thumb)
        );

        let mut profile_a = CORTEX_M.to_vec();
        let at = profile_a
            .windows(6)
            .position(|window| window == [7, b'M', 8, 0, 9, 2])
            .unwrap();
        profile_a[at + 1] = b'A';
        let image = arm32_fixture("profile-a.elf", &profile_a);
        assert_eq!(image.arm32_elf_core_mode(0x0800_0048), None);

        let reset = 0x0800_0011_u32.to_le_bytes();
        let mut even = CORTEX_M.to_vec();
        even[24..28].copy_from_slice(&0x0800_0010_u32.to_le_bytes());
        let image = arm32_fixture("even-entry.elf", &even);
        assert_eq!(image.arm32_elf_core_mode(0x0800_0048), Some(ArmMode::Thumb));
        let at = 28
            + even[28..]
                .windows(4)
                .position(|window| window == reset)
                .unwrap();
        even[at] &= !1;
        let image = arm32_fixture("even-vector.elf", &even);
        assert_eq!(image.arm32_elf_core_mode(0x0800_0048), None);
    }

    #[cfg(windows)]
    #[test]
    fn relocatable_layout_files_are_private_on_windows() -> Result<()> {
        let root =
            PathBuf::from(std::env::var_os("LOCALAPPDATA").context("LOCALAPPDATA")?).join(format!(
                "zword-rel-layout-private-{}-{:x}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)?
                    .as_nanos()
            ));
        std::fs::create_dir(&root)?;
        let grant = std::process::Command::new("icacls")
            .arg(&root)
            .arg("/grant")
            .arg("*S-1-1-0:(OI)(CI)(R)")
            .output()?;
        ensure!(
            grant.status.success(),
            "icacls failed: {}",
            String::from_utf8_lossy(&grant.stderr)
        );
        let store = root.join("store");
        let fixture =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/relocatable/demo-x86_64.o");
        let source = root.join("demo-x86_64.o");
        std::fs::copy(fixture, &source)?;
        let snapshot = crate::store::snapshot_input(&source, &store, 1 << 20)?;
        let laid_out = object_layout_snapshot(&snapshot.path, &mut |id| {
            crate::store::open_snapshot(&store, id)
        })?
        .context("relocatable layout was not materialized")?;
        crate::windows_path_trust::windows_profile::verify_private_file(&File::open(&laid_out)?)?;
        let pointer = snapshot
            .path
            .parent()
            .context("snapshot has no object directory")?
            .join(OBJECT_LAYOUT_POINTER);
        crate::windows_path_trust::windows_profile::verify_private_file(&File::open(&pointer)?)?;
        let unrelated = root.join("unrelated.bin");
        std::fs::write(&unrelated, b"another stored input")?;
        let unrelated = crate::store::snapshot_input(&unrelated, &store, 1 << 20)?;
        std::fs::write(&pointer, &unrelated.binary_id)?;
        let public = std::process::Command::new("icacls")
            .arg(&pointer)
            .arg("/grant")
            .arg("*S-1-1-0:(M)")
            .output()?;
        ensure!(
            public.status.success(),
            "icacls failed: {}",
            String::from_utf8_lossy(&public.stderr)
        );
        assert_eq!(
            crate::store::trust::origin(&store),
            crate::store::trust::Origin::Local
        );
        let repeated = object_layout_snapshot(&snapshot.path, &mut |id| {
            crate::store::open_snapshot(&store, id)
        })?
        .context("relocatable layout was not revalidated")?;
        assert_eq!(repeated, laid_out);
        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn relocatable_snapshots_keep_original_layout_bytes_private() -> Result<()> {
        use sha2::{Digest, Sha256};
        use std::os::unix::fs::PermissionsExt;

        let root = std::env::temp_dir().canonicalize()?.join(format!(
            "zword-rel-layout-private-{}-{:x}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        ));
        std::fs::create_dir(&root)?;
        std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o700))?;
        let store = root.join("store");
        for name in ["demo-x86_64.o", "demo-msvc-x86_64.obj"] {
            let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/relocatable")
                .join(name);
            let source = root.join(name);
            std::fs::copy(fixture, &source)?;
            let snapshot = crate::store::snapshot_input(&source, &store, 1 << 20)?;
            let original = std::fs::read(&source)?;
            let expected = if name.ends_with(".obj") {
                crate::coff_obj::layout(&original, &snapshot.binary_id)?.bytes
            } else {
                crate::elf_rel::layout(&original, &snapshot.binary_id)?.bytes
            };
            let laid_out = object_layout_snapshot(&snapshot.path, &mut |id| {
                crate::store::open_snapshot(&store, id)
            })?
            .context("relocatable layout was not materialized")?;
            let stored = std::fs::read(&laid_out)?;
            assert_eq!(stored, expected);
            assert_eq!(
                laid_out.parent().and_then(|path| path.file_name()),
                Some(std::ffi::OsStr::new(&format!(
                    "{:x}",
                    Sha256::digest(&stored)
                )))
            );
            assert_eq!(
                std::fs::metadata(&laid_out)?.permissions().mode() & 0o077,
                0
            );
        }
        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    /// P2-M13: the function-start index answers as the per-address segment
    /// scan does, for overlapping, agreeing, conflicting, non-executable and
    /// top-of-address-space segments.
    #[test]
    fn mapped_code_index_matches_the_segment_scan() {
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = |bound: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % bound
        };
        for round in 0..2000 {
            let count = 1 + next(6);
            let top = round % 5 == 0;
            let segments: Vec<Segment> = (0..count)
                .map(|_| {
                    let address = if top {
                        u64::MAX - next(64)
                    } else {
                        0x1000 + next(64)
                    };
                    let file_offset = if next(8) == 0 {
                        u64::MAX - next(16)
                    } else {
                        next(64)
                    };
                    Segment {
                        name: None,
                        address,
                        memory_size: next(48),
                        file_offset,
                        file_size: next(48),
                        readable: true,
                        writable: false,
                        executable: next(4) != 0,
                    }
                })
                .collect();
            let index = MappedCodeIndex::new(&segments);
            let base = if top { u64::MAX - 80 } else { 0x1000 - 8 };
            for delta in 0..=120 {
                let Some(address) = base.checked_add(delta) else {
                    break;
                };
                assert_eq!(
                    index.maps(address),
                    mapped_file_offset(&segments, address, 1, true).is_some(),
                    "{address:#x} {segments:?}"
                );
            }
        }
    }

    #[test]
    fn macho_fixups_are_shared_by_readers_of_one_verified_capture() -> Result<()> {
        use sha2::{Digest, Sha256};

        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/macho_fixups/lld-arm64-chained.dylib");
        let bytes = std::fs::read(&path)?;
        let digest = format!("{:x}", Sha256::digest(&bytes));
        let capture =
            || input::PagedSnapshot::capture(File::open(&path)?, bytes.len() as u64, &digest, 4);
        let first = Image::open_paged_snapshot(&path, capture()?)?;
        let reopened = first.owned_snapshot().context("missing capture")?.open()?;
        let other = Image::open_paged_snapshot(&path, capture()?)?;
        let fixups = first.macho_fixups().context("missing fixups")?;

        assert!(!fixups.fixups.is_empty());
        assert!(Arc::ptr_eq(&fixups, &reopened.macho_fixups().unwrap()));
        assert!(!Arc::ptr_eq(&fixups, &other.macho_fixups().unwrap()));
        Ok(())
    }

    #[test]
    fn extent_coverage_rejects_shifted_and_conflicting_mappings() -> Result<()> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/macho_fixups/lld-arm64-chained.dylib");
        let mut image = Image::open(&path)?;
        let index = image
            .info
            .segments
            .iter()
            .position(|segment| segment.executable && segment.file_size != 0)
            .unwrap();
        let original = image.info.segments[index].clone();
        assert_eq!(image.extent_coverage_backing_issue(), None);

        image.info.segments.push(original.clone());
        assert_eq!(image.extent_coverage_backing_issue(), None);
        let extra = image.info.segments.last_mut().unwrap();
        extra.file_offset += 1;
        assert!(
            image
                .extent_coverage_backing_issue()
                .unwrap()
                .contains("conflicting")
        );
        image.info.segments.pop();

        image.info.segments[index].memory_size = original.file_size + 32;
        image.high_vm_segments.insert(index);
        assert!(
            image
                .extent_coverage_backing_issue()
                .unwrap()
                .contains("SG_HIGHVM")
        );
        assert!(image.is_executable_address(original.address));
        Ok(())
    }

    #[test]
    fn go_arm64_stub_rows_require_matching_code_and_got() {
        // The two stubs load slots 0x2000 and 0x2008 respectively.
        let code: Vec<_> = [
            0xb000_0010u32,
            0xf940_0211,
            0xd61f_0220,
            0xb000_0010,
            0xf940_0611,
            0xd61f_0220,
        ]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
        let indirect: Vec<_> = [3u32, 7, 3, 7]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let got = (0x2000, 2, 2, 8);
        let verify = |bytes, table| verified_go_arm64_stub_count(0x1000, bytes, 0, got, table);
        assert_eq!(verify(&code, &indirect), Some(2));
        assert_eq!(verify(&code[..code.len() - 1], &indirect), None);
        assert_eq!(verify(&code, &indirect[..indirect.len() - 1]), None);

        let mut different_branch = code.clone();
        different_branch[20..24].copy_from_slice(&0xd61f_0200u32.to_le_bytes());
        assert_eq!(verify(&different_branch, &indirect), None);

        let mut different_symbol = indirect.clone();
        different_symbol[12..16].copy_from_slice(&8u32.to_le_bytes());
        assert_eq!(verify(&code, &different_symbol), None);
        assert_eq!(
            verified_go_arm64_stub_count(0x1000, &code, 0, (0x2000, 2, 3, 8), &indirect),
            None
        );
    }

    #[test]
    fn pe_exception_entries_report_declared_extents_and_reject_unmapped_code() -> Result<()> {
        let code = Segment {
            name: None,
            address: 0x1000,
            memory_size: 32,
            file_offset: 0,
            file_size: 32,
            readable: true,
            writable: false,
            executable: true,
        };
        let data = Segment {
            address: 0x2000,
            file_offset: 32,
            executable: false,
            ..code.clone()
        };
        let segments = [code, data];
        let mut bytes = [0u8; 64];
        bytes[32..36].copy_from_slice(&0x1000u32.to_le_bytes());
        bytes[36..40].copy_from_slice(&0x1008u32.to_le_bytes());
        bytes[40..44].copy_from_slice(&0x2018u32.to_le_bytes());
        bytes[56] = 1 | (4 << 3); // x64 UNWIND_INFO with CHAININFO.
        let fragments = RuntimeUnwindRead::Fragments;
        let starts =
            pe_function_starts(&bytes[..], &segments, 0, 0x2000, 12, "x86_64", 1, fragments)?
                .context("missing x86-64 entries")?;
        assert_eq!(starts.entries.len(), 1);
        assert_eq!(starts.entries[0].address, 0x1000);
        assert_eq!(starts.entries[0].size, Some(8));
        assert!(starts.entries[0].fragment);

        bytes[36..40].copy_from_slice(&0x1030u32.to_le_bytes());
        assert!(
            pe_function_starts(&bytes[..], &segments, 0, 0x2000, 12, "x86_64", 1, fragments)
                .is_err()
        );

        bytes[36..40].copy_from_slice(&((3u32 << 2) | 1).to_le_bytes()); // ARM64 packed unwind.
        let starts =
            pe_function_starts(&bytes[..], &segments, 0, 0x2000, 8, "aarch64", 1, fragments)?
                .context("missing ARM64 entries")?;
        assert_eq!(starts.entries[0].size, Some(12));
        assert!(!starts.entries[0].fragment);
        Ok(())
    }

    /// H5: Go's linker has emitted `.pdata` rows out of BeginAddress order.
    /// The Windows loader repairs the order when it maps the image, so the
    /// order in the file carries no per-row meaning; the table is sorted
    /// rather than refused.
    #[test]
    fn pe_exception_rows_out_of_address_order_are_sorted_not_refused() -> Result<()> {
        let code = Segment {
            name: None,
            address: 0x1000,
            memory_size: 0x100,
            file_offset: 0x1000,
            file_size: 0x100,
            readable: true,
            writable: false,
            executable: true,
        };
        let data = Segment {
            name: None,
            address: 0x2000,
            memory_size: 0x100,
            file_offset: 0,
            file_size: 0x100,
            readable: true,
            writable: false,
            executable: false,
        };
        let segments = [code, data];
        let mut bytes = [0u8; 0x100];
        // Four 0x10-byte functions at 0x1000, 0x1010, 0x1020 and 0x1030,
        // written in the order a linker might have emitted them.
        for (index, begin) in [0x1000u32, 0x1030, 0x1010, 0x1020].into_iter().enumerate() {
            let at = index * 12;
            bytes[at..at + 4].copy_from_slice(&begin.to_le_bytes());
            bytes[at + 4..at + 8].copy_from_slice(&(begin + 0x10).to_le_bytes());
            bytes[at + 8..at + 12].copy_from_slice(&0x2040u32.to_le_bytes());
        }
        bytes[0x40] = 1; // V1 UNWIND_INFO without flags: a complete owner record.
        for read in [
            RuntimeUnwindRead::Fragments,
            RuntimeUnwindRead::VerifiedPeOwners,
        ] {
            let starts =
                pe_function_starts(&bytes[..], &segments, 0, 0x2000, 48, "x86_64", 4, read)?
                    .context("missing x86-64 entries")?;
            assert!(!starts.truncated);
            let rows: Vec<_> = starts
                .entries
                .iter()
                .map(|row| (row.address, row.size, row.fragment))
                .collect();
            assert_eq!(
                rows,
                [
                    (0x1000, Some(0x10), false),
                    (0x1010, Some(0x10), false),
                    (0x1020, Some(0x10), false),
                    (0x1030, Some(0x10), false),
                ]
            );
        }
        Ok(())
    }

    /// H5: one unwind-record read per `.pdata` row exhausted the 65,536-read
    /// metadata budget at 65,536 rows, which dropped every row of the table.
    #[test]
    fn pe_exception_rows_beyond_the_unwind_read_budget_keep_the_table() -> Result<()> {
        const ROWS: u64 = 65_537;
        let directory_bytes = ROWS * 12;
        let unwind_rva = 0x5_0000 + directory_bytes;
        let mut bytes = vec![0u8; (directory_bytes + 4) as usize];
        for row in 0..ROWS {
            let begin = 0x1000 + (row as u32) * 4;
            let at = (row * 12) as usize;
            bytes[at..at + 4].copy_from_slice(&begin.to_le_bytes());
            bytes[at + 4..at + 8].copy_from_slice(&(begin + 4).to_le_bytes());
            bytes[at + 8..at + 12].copy_from_slice(&(unwind_rva as u32).to_le_bytes());
        }
        bytes[directory_bytes as usize] = 1;
        let code = Segment {
            name: None,
            address: 0x1000,
            memory_size: 0x4_0004,
            file_offset: 0x80_0000,
            file_size: 0x4_0004,
            readable: true,
            writable: false,
            executable: true,
        };
        let data = Segment {
            name: None,
            address: 0x5_0000,
            memory_size: directory_bytes + 4,
            file_offset: 0,
            file_size: directory_bytes + 4,
            readable: true,
            writable: false,
            executable: false,
        };
        let cache =
            object::read::ReadCache::new(ImageInput::from_bytes(std::sync::Arc::from(bytes)));
        let bounded = BoundedObjectRead::new(&cache, None);
        let starts = pe_function_starts(
            &bounded,
            &[code, data],
            0,
            0x5_0000,
            directory_bytes,
            "x86_64",
            ROWS as usize,
            RuntimeUnwindRead::Fragments,
        )?
        .context("missing x86-64 entries")?;
        assert!(!starts.truncated);
        assert_eq!(starts.entries.len(), ROWS as usize);
        assert_eq!(starts.entries[0].address, 0x1000);
        assert_eq!(starts.entries[0].size, Some(4));
        assert_eq!(
            starts.entries.last().unwrap().address,
            0x1000 + 4 * (ROWS - 1)
        );
        assert!(starts.entries.iter().all(|row| !row.fragment));
        Ok(())
    }

    #[test]
    fn pe_x64_owner_extent_requires_an_exact_verified_unwind_record() -> Result<()> {
        const OPTIONAL: usize = 0x98;
        const DIRECTORIES: usize = OPTIONAL + 112;
        const SECTIONS: usize = DIRECTORIES + 16 * 8;
        const IMAGE_BASE: u64 = 0x140000000;
        const ENTRY: u64 = IMAGE_BASE + 0x1000;
        let mut bytes = vec![0_u8; 0x600];
        let put16 = |buffer: &mut [u8], offset: usize, value: u16| {
            buffer[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
        };
        let put32 = |buffer: &mut [u8], offset: usize, value: u32| {
            buffer[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        };
        bytes[..2].copy_from_slice(b"MZ");
        put32(&mut bytes, 0x3c, 0x80);
        bytes[0x80..0x84].copy_from_slice(b"PE\0\0");
        put16(&mut bytes, 0x84, pe::IMAGE_FILE_MACHINE_AMD64.0);
        put16(&mut bytes, 0x86, 2);
        put16(&mut bytes, 0x94, 240);
        put16(&mut bytes, 0x96, pe::IMAGE_FILE_EXECUTABLE_IMAGE.0);
        put16(&mut bytes, OPTIONAL, pe::IMAGE_NT_OPTIONAL_HDR64_MAGIC);
        bytes[OPTIONAL + 24..OPTIONAL + 32].copy_from_slice(&IMAGE_BASE.to_le_bytes());
        put32(&mut bytes, OPTIONAL + 32, 0x1000);
        put32(&mut bytes, OPTIONAL + 36, 0x200);
        put32(&mut bytes, OPTIONAL + 56, 0x3000);
        put32(&mut bytes, OPTIONAL + 60, 0x200);
        put32(&mut bytes, OPTIONAL + 108, 16);
        let exception = DIRECTORIES + 8 * pe::IMAGE_DIRECTORY_ENTRY_EXCEPTION;
        put32(&mut bytes, exception, 0x2000);
        put32(&mut bytes, exception + 4, 24);
        let code = pe::IMAGE_SCN_CNT_CODE | pe::IMAGE_SCN_MEM_READ | pe::IMAGE_SCN_MEM_EXECUTE;
        let data = pe::IMAGE_SCN_CNT_INITIALIZED_DATA | pe::IMAGE_SCN_MEM_READ;
        for (header, rva, raw, flags) in [
            (SECTIONS, 0x1000, 0x200, code),
            (SECTIONS + 40, 0x2000, 0x400, data),
        ] {
            put32(&mut bytes, header + 8, 0x100);
            put32(&mut bytes, header + 12, rva);
            put32(&mut bytes, header + 16, 0x200);
            put32(&mut bytes, header + 20, raw);
            put32(&mut bytes, header + 36, flags.0);
        }
        for (offset, word) in [
            (0x400, 0x1000),
            (0x404, 0x1020),
            (0x408, 0x2040),
            (0x40c, 0x1020),
            (0x410, 0x1040),
            (0x414, 0x2050),
        ] {
            put32(&mut bytes, offset, word);
        }
        bytes[0x440..0x44c].copy_from_slice(&[0x09, 1, 1, 0, 1, 0x30, 0, 0, 0x10, 0x10, 0, 0]);
        bytes[0x450] = 0x21; // V1 CHAININFO.
        let path =
            std::env::temp_dir().join(format!("zword-pe-unwind-owner-{}", std::process::id()));
        let check = |specimen: &[u8], expected: Option<Range<u64>>| -> Result<()> {
            std::fs::write(&path, specimen)?;
            let image = Image::open(&path)?;
            assert_eq!(image.pe_x64_unwind_owner_extent(ENTRY), expected);
            assert_eq!(image.pe_x64_unwind_owner_extent(ENTRY + 1), None);
            assert_eq!(image.pe_x64_unwind_owner_extent(ENTRY + 0x20), None);
            assert_eq!(image.pe_x64_unwind_owner_extent(ENTRY), expected);
            Ok(())
        };
        let result = (|| -> Result<()> {
            check(&bytes, Some(ENTRY..ENTRY + 0x20))?;
            for (offset, word) in [
                (0x408, 0x2041),        // indirect unwind reference
                (0x408, 0x2110),        // virtual tail outside original section data
                (0x40c, 0x101f),        // overlapping runtime function extents
                (0x40c, 0x1000),        // duplicate exact entry
                (exception + 4, 25),    // incomplete directory row
                (SECTIONS + 60, 0x200), // raw section alias
                (SECTIONS + 60, 0x100), // raw mapping into the PE headers
            ] {
                let mut damaged = bytes.clone();
                put32(&mut damaged, offset, word);
                check(&damaged, None)?;
            }
            let mut damaged = bytes.clone();
            damaged[0x445] = 0x01; // ALLOC_LARGE requires a second code slot.
            check(&damaged, None)?;
            damaged = bytes.clone();
            damaged[0x440] = 0x21; // CHAININFO on the formerly eligible row.
            check(&damaged, None)?;
            put16(&mut damaged, 0x84, pe::IMAGE_FILE_MACHINE_ARM64.0);
            check(&damaged, None)
        })();
        std::fs::remove_file(&path)?;
        result
    }

    /// A metadata refusal observed by one read must not be attributed to a
    /// later, independent read of the same image.
    #[test]
    fn budget_refused_flag_is_sticky_and_can_be_scoped() -> Result<()> {
        let length = BoundedObjectRead::MAX_SINGLE_READ + 1;
        let bytes = vec![0_u8; length as usize];
        let cache =
            object::read::ReadCache::new(ImageInput::from_bytes(std::sync::Arc::from(bytes)));
        let bounded = BoundedObjectRead::new(&cache, None);
        assert!(!bounded.budget_refused());
        assert!((&bounded).read_bytes_at(0, length).is_err());
        assert!(bounded.budget_refused());
        bounded.clear_budget_refused();
        assert!(!bounded.budget_refused());
        assert!((&bounded).read_bytes_at(0, 4).is_ok());
        assert!(!bounded.budget_refused());
        Ok(())
    }

    /// H5: the strict owner check spends two metadata reads per row. Past
    /// the operation budget the remaining rows cannot be verified, so no
    /// owner extent may be reported: a partial map cached as complete would
    /// silently extend per-function analysis limits from unverified rows.
    #[test]
    fn pe_owner_evidence_is_all_or_nothing_at_the_read_budget() -> Result<()> {
        const OPTIONAL: usize = 0x98;
        const DIRECTORIES: usize = OPTIONAL + 112;
        const SECTIONS: usize = DIRECTORIES + 16 * 8;
        const IMAGE_BASE: u64 = 0x140000000;
        const ENTRY: u64 = IMAGE_BASE + 0x1000;
        const ROWS: u32 = 33_000;
        const UNWIND_RVA: u32 = 0xA2F00;
        let mut bytes = vec![0_u8; 0xA2200];
        let put16 = |buffer: &mut [u8], offset: usize, value: u16| {
            buffer[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
        };
        let put32 = |buffer: &mut [u8], offset: usize, value: u32| {
            buffer[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        };
        bytes[..2].copy_from_slice(b"MZ");
        put32(&mut bytes, 0x3c, 0x80);
        bytes[0x80..0x84].copy_from_slice(b"PE\0\0");
        put16(&mut bytes, 0x84, pe::IMAGE_FILE_MACHINE_AMD64.0);
        put16(&mut bytes, 0x86, 2);
        put16(&mut bytes, 0x94, 240);
        put16(&mut bytes, 0x96, pe::IMAGE_FILE_EXECUTABLE_IMAGE.0);
        put16(&mut bytes, OPTIONAL, pe::IMAGE_NT_OPTIONAL_HDR64_MAGIC);
        bytes[OPTIONAL + 24..OPTIONAL + 32].copy_from_slice(&IMAGE_BASE.to_le_bytes());
        put32(&mut bytes, OPTIONAL + 32, 0x1000);
        put32(&mut bytes, OPTIONAL + 36, 0x200);
        put32(&mut bytes, OPTIONAL + 56, 0xA3000);
        put32(&mut bytes, OPTIONAL + 60, 0x200);
        put32(&mut bytes, OPTIONAL + 108, 16);
        let exception = DIRECTORIES + 8 * pe::IMAGE_DIRECTORY_ENTRY_EXCEPTION;
        put32(&mut bytes, exception, 0x42000);
        put32(&mut bytes, exception + 4, ROWS * 12);
        let code = pe::IMAGE_SCN_CNT_CODE | pe::IMAGE_SCN_MEM_READ | pe::IMAGE_SCN_MEM_EXECUTE;
        let data = pe::IMAGE_SCN_CNT_INITIALIZED_DATA | pe::IMAGE_SCN_MEM_READ;
        for (header, rva, raw, size, flags) in [
            (SECTIONS, 0x1000, 0x200, 0x41000, code),
            (SECTIONS + 40, 0x42000, 0x41200, 0x61000, data),
        ] {
            put32(&mut bytes, header + 8, size);
            put32(&mut bytes, header + 12, rva);
            put32(&mut bytes, header + 16, size);
            put32(&mut bytes, header + 20, raw);
            put32(&mut bytes, header + 36, flags.0);
        }
        // Every row names the same valid V1 owner record at the end of
        // .pdata, outside the exception directory itself.
        for index in 0..ROWS {
            let begin = 0x1000 + 8 * index;
            let at = 0x41200 + index as usize * 12;
            put32(&mut bytes, at, begin);
            put32(&mut bytes, at + 4, begin + 8);
            put32(&mut bytes, at + 8, UNWIND_RVA);
        }
        bytes[0x41200 + (UNWIND_RVA as usize - 0x42000)] = 1;
        let path =
            std::env::temp_dir().join(format!("zword-pe-owner-budget-{}", std::process::id()));
        std::fs::write(&path, &bytes)?;
        let result = (|| -> Result<()> {
            let image = Image::open(&path)?;
            // Two charged reads per row exceed the 65,536-operation budget
            // before the last rows, so no owner extent is reported at all.
            assert_eq!(image.pe_x64_unwind_owner_extent(ENTRY), None);
            Ok(())
        })();
        std::fs::remove_file(&path)?;
        result
    }

    #[test]
    fn pe_static_table_requires_clean_unambiguous_mapping() -> Result<()> {
        const OPTIONAL: usize = 0x98;
        const DIRECTORIES: usize = OPTIONAL + 112;
        const SECTIONS: usize = DIRECTORIES + 16 * 8;
        const IMAGE_BASE: u64 = 0x180000000;
        let mut bytes = vec![0_u8; 0x600];
        let put16 = |buffer: &mut [u8], offset: usize, value: u16| {
            buffer[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
        };
        let put32 = |buffer: &mut [u8], offset: usize, value: u32| {
            buffer[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        };
        bytes[..2].copy_from_slice(b"MZ");
        put32(&mut bytes, 0x3c, 0x80);
        bytes[0x80..0x84].copy_from_slice(b"PE\0\0");
        put16(&mut bytes, 0x84, pe::IMAGE_FILE_MACHINE_AMD64.0);
        put16(&mut bytes, 0x86, 2);
        put16(&mut bytes, 0x94, 240);
        put16(&mut bytes, 0x96, pe::IMAGE_FILE_EXECUTABLE_IMAGE.0);
        put16(&mut bytes, OPTIONAL, pe::IMAGE_NT_OPTIONAL_HDR64_MAGIC);
        bytes[OPTIONAL + 24..OPTIONAL + 32].copy_from_slice(&IMAGE_BASE.to_le_bytes());
        put32(&mut bytes, OPTIONAL + 32, 0x1000);
        put32(&mut bytes, OPTIONAL + 36, 0x200);
        put32(&mut bytes, OPTIONAL + 56, 0x3000);
        put32(&mut bytes, OPTIONAL + 60, 0x200);
        put32(&mut bytes, OPTIONAL + 108, 16);
        let read_only = pe::IMAGE_SCN_CNT_INITIALIZED_DATA | pe::IMAGE_SCN_MEM_READ;
        for (header, rva, raw) in [(SECTIONS, 0x1000, 0x200), (SECTIONS + 40, 0x2000, 0x400)] {
            put32(&mut bytes, header + 8, 32);
            put32(&mut bytes, header + 12, rva);
            put32(&mut bytes, header + 16, 0x200);
            put32(&mut bytes, header + 20, raw);
            put32(&mut bytes, header + 36, read_only.0);
        }
        bytes[0x204..0x208].copy_from_slice(&[1, 2, 3, 4]);
        let path = std::env::temp_dir().join(format!("zword-pe-table-{}", std::process::id()));
        std::fs::write(&path, &bytes)?;
        let result = (|| -> Result<()> {
            let image = Image::open(&path)?;
            assert_eq!(
                image.read_static_jump_table(IMAGE_BASE + 0x1004, 4)?,
                (0x204, vec![1, 2, 3, 4])
            );
            assert!(
                image
                    .read_static_jump_table(IMAGE_BASE + 0x1000, 513)
                    .is_err()
            );
            assert!(
                image
                    .read_static_jump_table(IMAGE_BASE + 0x101e, 4)
                    .is_err()
            );
            Ok(())
        })();
        std::fs::remove_file(&path)?;
        result?;

        let verify = |data: &[u8]| -> Result<u64> {
            let image = object::read::pe::PeFile64::parse(data)?;
            verify_pe_static_table(&image, IMAGE_BASE + 0x1004, 4, data.len() as u64)
        };
        put16(&mut bytes, 0x84, pe::IMAGE_FILE_MACHINE_ARM64.0);
        assert_eq!(verify(&bytes)?, 0x204);
        for (field, value, expected) in [
            (
                SECTIONS + 36,
                (read_only | pe::IMAGE_SCN_MEM_WRITE).0,
                "read-only",
            ),
            (SECTIONS + 20, 0x201, "geometry"),
            (SECTIONS + 16, 0x600, "geometry"),
            (SECTIONS + 40 + 12, 0x1000, "geometry"),
            (SECTIONS + 40 + 20, 0x200, "ambiguous"),
            (
                DIRECTORIES + pe::IMAGE_DIRECTORY_ENTRY_BASERELOC * 8,
                0x2000,
                "directory",
            ),
            (
                DIRECTORIES + pe::IMAGE_DIRECTORY_ENTRY_BASERELOC * 8 + 4,
                8,
                "directory",
            ),
            (
                DIRECTORIES + pe::IMAGE_DIRECTORY_ENTRY_IMPORT * 8,
                0x2000,
                "directory",
            ),
        ] {
            let mut malformed = bytes.clone();
            put32(&mut malformed, field, value);
            assert!(
                verify(&malformed)
                    .unwrap_err()
                    .to_string()
                    .contains(expected)
            );
        }
        Ok(())
    }

    #[test]
    fn macho_main_entry_can_target_separate_executable_segment() -> Result<()> {
        use object::macho;

        let mut bytes = [0_u8; 0x104];
        bytes[..4].copy_from_slice(&macho::MH_MAGIC_64.to_le_bytes());
        bytes[4..8].copy_from_slice(&macho::CPU_TYPE_ARM64.0.to_le_bytes());
        bytes[12..16].copy_from_slice(&macho::MH_EXECUTE.0.to_le_bytes());
        bytes[16..20].copy_from_slice(&3_u32.to_le_bytes());
        bytes[20..24].copy_from_slice(&168_u32.to_le_bytes());
        for (command, name, vm, file, size, protection) in [
            (32, &b"__TEXT"[..], 0x1000_u64, 0_u64, 0x100_u64, 1_u32),
            (104, &b"__TEXT_EXEC"[..], 0x2000, 0x100, 4, 5),
        ] {
            let entry = &mut bytes[command..command + 72];
            entry[..4].copy_from_slice(&macho::LC_SEGMENT_64.0.to_le_bytes());
            entry[4..8].copy_from_slice(&72_u32.to_le_bytes());
            entry[8..8 + name.len()].copy_from_slice(name);
            entry[24..32].copy_from_slice(&vm.to_le_bytes());
            entry[32..40].copy_from_slice(&size.to_le_bytes());
            entry[40..48].copy_from_slice(&file.to_le_bytes());
            entry[48..56].copy_from_slice(&size.to_le_bytes());
            entry[56..60].copy_from_slice(&7_u32.to_le_bytes());
            entry[60..64].copy_from_slice(&protection.to_le_bytes());
        }
        bytes[176..180].copy_from_slice(&macho::LC_MAIN.0.to_le_bytes());
        bytes[180..184].copy_from_slice(&24_u32.to_le_bytes());
        bytes[184..192].copy_from_slice(&0x1000_u64.to_le_bytes());
        bytes[0x100..].copy_from_slice(&0xd65f03c0_u32.to_le_bytes());
        let path = std::env::temp_dir().join(format!("zword-macho-main-{}", std::process::id()));
        std::fs::write(&path, bytes)?;
        let opened = parse_object(&File::open(&path)?.into(), &mut Vec::new());
        std::fs::remove_file(path)?;
        let (info, _, _) = opened?;
        assert_eq!(info.entry, Some(0x2000));
        assert!(!info.segments[0].executable);
        assert!(info.segments[1].executable);
        Ok(())
    }

    #[test]
    fn armv7_macho_bounds_the_same_thumb_entry_in_thin_and_fat_views() -> Result<()> {
        use object::macho::*;

        const FAT_OFFSET: usize = 0x400;
        const TEXT_VM: u32 = 0x4000;
        const START_FILE: u32 = 0x200;
        const LINKEDIT_FILE: u32 = 0x240;
        const THIN_SIZE: usize = 0x280;
        const THUMB: [u8; 4] = [0x00, 0xbf, 0x70, 0x47]; // nop; bx lr
        let put32 = |bytes: &mut [u8], offset: usize, value: u32| {
            bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        };
        let mut thin = vec![0_u8; THIN_SIZE];
        for (offset, value) in [
            (0, MH_MAGIC),
            (4, CPU_TYPE_ARM.0),
            (8, CPU_SUBTYPE_ARM_V7.0),
            (12, MH_EXECUTE.0),
            (16, 6),
            (20, 256),
            (28, LC_SEGMENT.0),
            (32, 124),
            (52, TEXT_VM),
            (56, LINKEDIT_FILE),
            (64, LINKEDIT_FILE),
            (68, 5),
            (72, 5),
            (76, 1),
            (116, TEXT_VM + START_FILE),
            (120, LINKEDIT_FILE - START_FILE),
            (124, START_FILE),
            (140, S_ATTR_PURE_INSTRUCTIONS.0),
            (152, LC_SEGMENT.0),
            (156, 56),
            (176, TEXT_VM + LINKEDIT_FILE),
            (180, THIN_SIZE as u32 - LINKEDIT_FILE),
            (184, LINKEDIT_FILE),
            (188, THIN_SIZE as u32 - LINKEDIT_FILE),
            (192, 1),
            (196, 1),
            (208, LC_MAIN.0),
            (212, 24),
            (216, START_FILE + 1),
            (232, LC_FUNCTION_STARTS.0),
            (236, 16),
            (240, LINKEDIT_FILE),
            (244, 4),
            (248, LC_DATA_IN_CODE.0),
            (252, 16),
            (256, LINKEDIT_FILE + 4),
            (260, 8),
            (264, LC_ENCRYPTION_INFO.0),
            (268, 20),
            (272, START_FILE),
            (276, LINKEDIT_FILE - START_FILE),
            (LINKEDIT_FILE as usize + 4, START_FILE + 0x10),
        ] {
            put32(&mut thin, offset, value);
        }
        thin[36..42].copy_from_slice(b"__TEXT");
        thin[84..90].copy_from_slice(b"__text");
        thin[100..106].copy_from_slice(b"__TEXT");
        thin[160..170].copy_from_slice(b"__LINKEDIT");
        let after = START_FILE as usize + THUMB.len();
        thin[START_FILE as usize..after].copy_from_slice(&THUMB);
        let linkedit = LINKEDIT_FILE as usize;
        thin[linkedit..linkedit + 4].copy_from_slice(&[0x81, 0x04, 4, 0]);
        thin[linkedit + 8..linkedit + 12].copy_from_slice(&[2, 0, 1, 0]);

        let open_thin = |bytes: Vec<u8>| {
            Image::open_snapshot_bytes(Path::new("test-armv7-macho"), Arc::from(bytes))
        };
        let image = open_thin(thin.clone())?;
        let start = u64::from(TEXT_VM + START_FILE);
        let expected = Armv7MachoEntry {
            observed_entry: start + 1,
            start,
            end: start + THUMB.len() as u64,
            mode: ArmMode::Thumb,
            file_offset: u64::from(START_FILE),
            file_size: THUMB.len() as u64,
        };
        assert_eq!(image.info.entry, Some(start + 1));
        assert_eq!(image.native_entry(), Some(start));
        assert_eq!(image.info.armv7_macho_entry, Some(expected));
        assert_eq!(image.read_code(start, THUMB.len())?, THUMB);

        let mut fat = vec![0; FAT_OFFSET];
        for (index, value) in [
            FAT_MAGIC,
            1,
            CPU_TYPE_ARM.0,
            CPU_SUBTYPE_ARM_V7.0,
            FAT_OFFSET as u32,
            THIN_SIZE as u32,
            10,
        ]
        .into_iter()
        .enumerate()
        {
            fat[index * 4..index * 4 + 4].copy_from_slice(&value.to_be_bytes());
        }
        fat.extend_from_slice(&thin);
        let path = std::env::temp_dir().join(format!("zword-fat-armv7-{}", std::process::id()));
        std::fs::write(&path, &fat)?;
        let selected = Image::open_macho_slice(&path, 0).and_then(|(image, _)| {
            let file_offset = FAT_OFFSET as u64 + u64::from(START_FILE);
            assert_eq!(image.info.entry, Some(start + 1));
            assert_eq!(
                image.armv7_macho_entry_window(),
                Some((start, expected.end))
            );
            assert_eq!(
                image.info.armv7_macho_entry,
                Some(Armv7MachoEntry {
                    file_offset,
                    ..expected
                })
            );
            assert_eq!(
                image.read_mapped_bytes(start, THUMB.len())?.file_offset,
                file_offset
            );
            assert_eq!(image.read_code(start, THUMB.len())?, THUMB);
            Ok(())
        });
        std::fs::remove_file(&path)?;
        selected?;

        for (offset, value) in [
            (216, START_FILE),          // untagged LC_MAIN disagrees with tagged starts
            (244, 2),                   // no second function start within the table
            (linkedit + 4, START_FILE), // a data-in-code row overlaps the entry
            (280, 1),                   // the entry is stored as ciphertext
        ] {
            let mut unproved = thin.clone();
            put32(&mut unproved, offset, value);
            let image = open_thin(unproved)?;
            assert!(
                image.armv7_macho_entry_window().is_none(),
                "offset {offset}"
            );
            assert!(!image.open_warnings.is_empty(), "offset {offset}");
        }
        put32(&mut thin, 20, 260); // the declared command table has unused bytes
        assert!(open_thin(thin).is_err());
        Ok(())
    }

    #[test]
    fn macho_slice_preserves_vm_and_bounds_parent_reads() -> Result<()> {
        use object::macho::*;

        const SLICE: usize = 0x400;
        const SIZE: usize = 0x120;
        const VM: u64 = 0x1_0000_0000;
        let mut parent = vec![0; 0x804];
        for (i, value) in [
            FAT_MAGIC,
            1,
            CPU_TYPE_ARM64.0,
            2,
            SLICE as u32,
            SIZE as u32,
            10,
        ]
        .into_iter()
        .enumerate()
        {
            parent[i * 4..i * 4 + 4].copy_from_slice(&value.to_be_bytes());
        }
        let thin = &mut parent[SLICE..];
        let put32 = |buffer: &mut [u8], offset: usize, value: u32| {
            buffer[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        };
        let put64 = |buffer: &mut [u8], offset: usize, value: u64| {
            buffer[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
        };
        for (offset, value) in [
            (0, MH_MAGIC_64),
            (4, CPU_TYPE_ARM64.0),
            (8, 0x8000_0002),
            (12, MH_EXECUTE.0),
            (16, 4),
            (20, 184),
            (176, LC_MAIN.0),
            (180, 24),
            (200, LC_FUNCTION_STARTS.0),
            (204, 16),
            (208, 0x110),
            (212, 3),
        ] {
            put32(thin, offset, value);
        }
        put64(thin, 184, 0x100);
        for (at, name, vm, offset, size, prot) in [
            (32, &b"__TEXT"[..], VM, 0, 0x110, 5),
            (104, &b"__LINKEDIT"[..], VM + 0x1000, 0x110, 0x10, 1),
        ] {
            let command = &mut thin[at..at + 72];
            put32(command, 0, LC_SEGMENT_64.0);
            put32(command, 4, 72);
            command[8..8 + name.len()].copy_from_slice(name);
            put64(command, 24, vm);
            put64(command, 32, size);
            put64(command, 40, offset);
            put64(command, 48, size);
            put32(command, 60, prot);
        }
        let ret = 0xd65f03c0_u32.to_le_bytes();
        thin[0x100..0x104].copy_from_slice(&ret);
        thin[0x110..0x113].copy_from_slice(&[0x80, 2, 0]);
        let path = std::env::temp_dir().join(format!("zword-macho-slice-{}", std::process::id()));
        std::fs::write(&path, &parent)?;
        let result = (|| -> Result<()> {
            let (mut image, slice) = Image::open_macho_slice(&path, 0)?;
            assert_eq!(slice.offset, SLICE as u64);
            assert_eq!(image.info.entry, Some(VM + 0x100));
            assert_eq!(image.info.segments[0].file_offset, SLICE as u64);
            assert_eq!(image.read_code(VM + 0x100, 4)?, ret);
            assert_eq!(
                image.read_mapped_bytes(VM + 0x1000, 3)?,
                MappedBytes {
                    address: VM + 0x1000,
                    source_index: 0,
                    file_offset: (SLICE + 0x110) as u64,
                    bytes: vec![0x80, 2, 0],
                }
            );
            assert!(image.read_mapped_bytes(VM, 0).is_err());
            assert!(
                image
                    .read_mapped_bytes(VM, MAX_MAPPED_BYTE_READ + 1)
                    .is_err()
            );
            assert!(image.read_mapped_bytes(u64::MAX, 1).is_err());
            assert!(image.read_mapped_bytes(VM + 0x100f, 2).is_err());
            assert_eq!(
                image.read_mapped_prefix(VM + 0x1000, 24)?,
                image.read_mapped_bytes(VM + 0x1000, 16)?
            );
            assert!(image.read_mapped_prefix(VM + 0x1010, 2).is_err());
            let overlap = Segment {
                address: VM + 0x102,
                memory_size: 2,
                file_offset: (SLICE + 0x102) as u64,
                file_size: 2,
                ..image.info.segments[0].clone()
            };
            image.info.segments.push(overlap);
            assert_eq!(image.read_mapped_bytes(VM + 0x100, 4)?.bytes, ret);
            image.info.segments[2].file_offset += 1;
            assert!(image.read_mapped_bytes(VM + 0x100, 4).is_err());
            assert!(image.read_mapped_prefix(VM + 0x100, 4).is_err());
            image.info.segments[2].file_offset -= 1;
            image.info.segments[2].file_size = 1;
            assert!(image.read_mapped_bytes(VM + 0x100, 4).is_err());
            image.info.segments[2].file_size = 2;
            image.info.segments[2].readable = false;
            assert!(image.read_mapped_bytes(VM + 0x100, 4).is_err());
            image.info.segments.pop();
            let starts = image
                .runtime_function_starts(4)?
                .context("missing LC_FUNCTION_STARTS")?;
            assert_eq!(starts.entries.len(), 1);
            assert_eq!(starts.entries[0].address, VM + 0x100);
            let metadata = image
                .macho_discovery_metadata(4)?
                .context("missing Mach-O discovery metadata")?;
            assert_eq!(metadata.header_range, Some(VM..VM + 216));
            assert!(metadata.code_ranges.is_none());
            assert!(metadata.section_ranges.is_empty());
            let shared_go_index = OnceLock::new();
            image.reuse_go_call_index(&shared_go_index);
            assert!(matches!(shared_go_index.get(), Some(Ok(None))));
            let (second_handle, _) = Image::open_macho_slice(&path, 0)?;
            second_handle.reuse_go_call_index(&shared_go_index);
            assert!(matches!(second_handle.go_call_index.get(), Some(Ok(None))));
            assert!(
                image
                    .read_source(0, (SLICE + SIZE - 1) as u64, &mut [0; 2])
                    .is_err()
            );
            drop(image);

            let mut high_vm = parent.clone();
            put32(&mut high_vm[SLICE..], 104 + 32, 0x20);
            put32(&mut high_vm[SLICE..], 104 + 68, SG_HIGHVM.0);
            std::fs::write(&path, &high_vm)?;
            let (image, _) = Image::open_macho_slice(&path, 0)?;
            let error = image.read_mapped_bytes(VM + 0x1000, 1).unwrap_err();
            assert!(error.to_string().contains("SG_HIGHVM"));
            drop(image);

            let mut invalid = parent.clone();
            put32(&mut invalid[SLICE..], 208, SIZE as u32);
            std::fs::write(&path, &invalid)?;
            let (image, _) = Image::open_macho_slice(&path, 0)?;
            assert!(image.runtime_function_starts(4).is_err());
            drop(image);

            for (offset, value, message) in [
                (8, 0, "CPU type or subtype"),
                (20, SIZE as u32, "load command"),
                (104 + 48, 0x20, "segment extends beyond"),
            ] {
                let mut invalid = parent.clone();
                put32(&mut invalid[SLICE..], offset, value);
                std::fs::write(&path, &invalid)?;
                let error = Image::open_macho_slice(&path, 0)
                    .err()
                    .context("opened invalid slice")?;
                assert!(format!("{error:#}").contains(message), "{error:#}");
            }
            Ok(())
        })();
        std::fs::remove_file(path)?;
        result
    }

    #[test]
    fn macho_static_table_requires_clean_unambiguous_mapping() -> Result<()> {
        use object::macho::*;

        let mut bytes = [0_u8; 0x204];
        let put32 = |buffer: &mut [u8], offset: usize, value: u32| {
            buffer[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        };
        let put64 = |buffer: &mut [u8], offset: usize, value: u64| {
            buffer[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
        };
        put32(&mut bytes, 0, MH_MAGIC_64);
        put32(&mut bytes, 4, CPU_TYPE_ARM64.0);
        put32(&mut bytes, 12, MH_DYLIB.0);
        put32(&mut bytes, 16, 2);
        put32(&mut bytes, 20, 168);
        put32(&mut bytes, 32, LC_SEGMENT_64.0);
        put32(&mut bytes, 36, 152);
        bytes[40..46].copy_from_slice(b"__TEXT");
        put64(&mut bytes, 56, 0x1000);
        put64(&mut bytes, 64, 0x1000);
        put64(&mut bytes, 80, 0x204);
        put32(&mut bytes, 88, VM_PROT_READ.0);
        put32(&mut bytes, 92, VM_PROT_READ.0);
        put32(&mut bytes, 96, 1);
        bytes[104..111].copy_from_slice(b"__const");
        bytes[120..126].copy_from_slice(b"__TEXT");
        put64(&mut bytes, 136, 0x1200);
        put64(&mut bytes, 144, 4);
        put32(&mut bytes, 152, 0x200);
        put32(&mut bytes, 184, LC_DYLD_CHAINED_FIXUPS.0);
        put32(&mut bytes, 188, 16);
        bytes[0x200..].copy_from_slice(&[0, 3, 1, 2]);

        let path =
            std::env::temp_dir().join(format!("zword-macho-static-data-{}", std::process::id()));
        let result = (|| -> Result<()> {
            std::fs::write(&path, bytes)?;
            let image = Image::open(&path)?;
            assert_eq!(
                image.read_static_jump_table(0x1200, 4)?,
                (0x200, vec![0, 3, 1, 2])
            );
            assert!(image.read_static_jump_table(0x11ff, 2).is_err());
            assert!(image.read_static_jump_table(0x1200, 513).is_err());
            drop(image);

            for (offset, value, reason) in [
                (92, (VM_PROT_READ | VM_PROT_WRITE).0, "read-only"),
                (152, 0x1ff, "unique regular file-backed section"),
                (164, 1, "section relocation"),
                (196, 4, "chained fixups"),
            ] {
                let mut malformed = bytes;
                put32(&mut malformed, offset, value);
                std::fs::write(&path, malformed)?;
                let error = Image::open(&path)?
                    .read_static_jump_table(0x1200, 4)
                    .unwrap_err();
                assert!(error.to_string().contains(reason), "{error:#}");
            }
            let mut aliased = bytes;
            put32(&mut aliased, 16, 3);
            put32(&mut aliased, 20, 240);
            put32(&mut aliased, 200, LC_SEGMENT_64.0);
            put32(&mut aliased, 204, 72);
            put64(&mut aliased, 224, 0x2000);
            put64(&mut aliased, 232, 0x1000);
            put64(&mut aliased, 240, 0x200);
            put64(&mut aliased, 248, 4);
            std::fs::write(&path, aliased)?;
            let error = Image::open(&path)?
                .read_static_jump_table(0x1200, 4)
                .unwrap_err();
            assert!(error.to_string().contains("conflicting"), "{error:#}");
            Ok(())
        })();
        let _ = std::fs::remove_file(path);
        result
    }

    #[test]
    fn macho_absolute_dispatch_requires_plain_rebases_and_post_fixup_read_only() -> Result<()> {
        use macho::*;

        const TABLE: usize = 0x400;
        const OPCODES: usize = 0x500;
        const DATA_COMMAND: usize = 32 + 152;
        const DWARF_COMMAND: usize = DATA_COMMAND + 152 + 72;
        let mut bytes = vec![0u8; OPCODES + 5 + 16];
        let put32 = |bytes: &mut [u8], at: usize, value: u32| {
            bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
        };
        let put64 = |bytes: &mut [u8], at: usize, value: u64| {
            bytes[at..at + 8].copy_from_slice(&value.to_le_bytes());
        };
        put32(&mut bytes, 0, MH_MAGIC_64);
        put32(&mut bytes, 4, CPU_TYPE_ARM64.0);
        put32(&mut bytes, 12, MH_EXECUTE.0);
        put32(&mut bytes, 16, 6);
        put32(&mut bytes, 20, 152 + 152 + 72 + 72 + 48 + 32);
        put32(&mut bytes, 24, (MH_PIE | MH_DYLDLINK).0);
        let mut segment =
            |at, name: &[u8], va, offset, length, protection, flags, section: Option<&[u8]>| {
                put32(&mut bytes, at, LC_SEGMENT_64.0);
                put32(&mut bytes, at + 4, if section.is_some() { 152 } else { 72 });
                bytes[at + 8..at + 8 + name.len()].copy_from_slice(name);
                put64(&mut bytes, at + 24, va);
                put64(&mut bytes, at + 32, 0x1000);
                put64(&mut bytes, at + 40, offset);
                put64(&mut bytes, at + 48, length);
                put32(&mut bytes, at + 56, protection);
                put32(&mut bytes, at + 60, protection);
                put32(&mut bytes, at + 64, u32::from(section.is_some()));
                put32(&mut bytes, at + 68, flags);
                if let Some(section) = section {
                    let section_file = if at == 32 { 0x300 } else { offset };
                    let section_vm = va + section_file - offset;
                    bytes[at + 72..at + 72 + section.len()].copy_from_slice(section);
                    bytes[at + 88..at + 88 + name.len()].copy_from_slice(name);
                    put64(&mut bytes, at + 104, section_vm);
                    put64(&mut bytes, at + 112, 0x10);
                    put32(&mut bytes, at + 120, section_file as u32);
                    if at == 32 {
                        put32(&mut bytes, at + 136, S_ATTR_PURE_INSTRUCTIONS.0);
                    }
                }
            };
        segment(
            32,
            b"__TEXT",
            0x1000,
            0,
            0x400,
            (VM_PROT_READ | VM_PROT_EXECUTE).0,
            0,
            Some(b"__text"),
        );
        segment(
            DATA_COMMAND,
            b"__DATA_CONST",
            0x2000,
            TABLE as u64,
            0x10,
            (VM_PROT_READ | VM_PROT_WRITE).0,
            SG_READ_ONLY.0,
            Some(b"__rodata"),
        );
        segment(
            DATA_COMMAND + 152,
            b"__LINKEDIT",
            0x3000,
            OPCODES as u64,
            5,
            VM_PROT_READ.0,
            0,
            None,
        );
        segment(
            DWARF_COMMAND,
            b"__DWARF",
            0x4000,
            (OPCODES + 5) as u64,
            16,
            0,
            0,
            None,
        );
        put64(&mut bytes, DWARF_COMMAND + 32, 0);
        let info = DWARF_COMMAND + 72;
        put32(&mut bytes, info, LC_DYLD_INFO_ONLY.0);
        put32(&mut bytes, info + 4, 48);
        put32(&mut bytes, info + 8, OPCODES as u32);
        put32(&mut bytes, info + 12, 5);
        let dylinker = info + 48;
        put32(&mut bytes, dylinker, LC_LOAD_DYLINKER.0);
        put32(&mut bytes, dylinker + 4, 32);
        put32(&mut bytes, dylinker + 8, 12);
        bytes[dylinker + 12..dylinker + 25].copy_from_slice(b"/usr/lib/dyld");
        // Plain pointer rebases, segment 1 offset 0, two consecutive rows.
        bytes[OPCODES..OPCODES + 5].copy_from_slice(&[0x11, 0x21, 0, 0x52, 0]);
        put64(&mut bytes, TABLE, 0x1300);
        put64(&mut bytes, TABLE + 8, 0x1304);
        let path =
            std::env::temp_dir().join(format!("zword-macho-rebased-table-{}", std::process::id()));
        let result = (|| -> Result<()> {
            std::fs::write(&path, &bytes)?;
            let image = Image::open(&path)?;
            assert_eq!(
                image.read_verified_bounded_dispatch_table(0x2000, 16)?,
                (TABLE as u64, bytes[TABLE..TABLE + 16].to_vec())
            );
            assert!(image.read_static_dispatch_table(0x2000, 16).is_err());
            assert!(
                image
                    .read_verified_bounded_dispatch_table(0x2004, 8)
                    .is_err()
            );
            drop(image);
            for (at, value, reason) in [
                (DATA_COMMAND + 68, 0, "unsupported segment mappings"),
                (OPCODES + 3, 0x51, "no opcode rebase"),
                (TABLE + 1, 0x20, "stored executable value"),
                (24, 0, "dyld-linked Mach-O executable"),
                (dylinker + 12, b'x', "unique system dyld command"),
                (
                    DWARF_COMMAND + 41,
                    4,
                    "Mach-O segment file size exceeds its memory size",
                ),
            ] {
                let mut invalid = bytes.clone();
                invalid[at] = value;
                std::fs::write(&path, invalid)?;
                let error = Image::open(&path)?
                    .read_verified_bounded_dispatch_table(0x2000, 16)
                    .unwrap_err();
                assert!(error.to_string().contains(reason), "{error:#}");
            }
            Ok(())
        })();
        let _ = std::fs::remove_file(path);
        result
    }

    #[test]
    fn detects_ambiguous_elf_executable_overlap() -> Result<()> {
        let segment = Segment {
            name: None,
            address: 0x1000,
            memory_size: 0x100,
            file_offset: 0x200,
            file_size: 0x100,
            readable: true,
            writable: false,
            executable: true,
        };
        let mut overlapping = Segment {
            address: 0x1080,
            file_offset: 0x280,
            ..segment.clone()
        };
        validate_elf_overlaps(&[segment.clone(), overlapping.clone()])?;
        overlapping.file_offset += 1;
        assert!(validate_elf_overlaps(&[segment, overlapping]).is_err());
        Ok(())
    }

    #[test]
    fn reads_only_unambiguous_nonrelocatable_elf_data() -> Result<()> {
        use elf::*;

        let mut bytes = [0_u8; 0x140];
        bytes[..6].copy_from_slice(b"\x7fELF\x02\x01");
        bytes[16..18].copy_from_slice(&ET_DYN.0.to_le_bytes());
        bytes[18..20].copy_from_slice(&EM_X86_64.0.to_le_bytes());
        bytes[32..40].copy_from_slice(&64_u64.to_le_bytes());
        bytes[54..56].copy_from_slice(&56_u16.to_le_bytes());
        bytes[56..58].copy_from_slice(&2_u16.to_le_bytes());
        for (start, ty, flags, offset, address, filesz, memsz) in [
            (64, PT_LOAD, PF_R, 0_u64, 0x1000_u64, 0x140_u64, 0x148_u64),
            (120, PT_DYNAMIC, PF_R, 0xc0, 0x10c0, 16, 16),
        ] {
            bytes[start..start + 4].copy_from_slice(&ty.0.to_le_bytes());
            bytes[start + 4..start + 8].copy_from_slice(&flags.0.to_le_bytes());
            bytes[start + 8..start + 16].copy_from_slice(&offset.to_le_bytes());
            bytes[start + 16..start + 24].copy_from_slice(&address.to_le_bytes());
            bytes[start + 32..start + 40].copy_from_slice(&filesz.to_le_bytes());
            bytes[start + 40..start + 48].copy_from_slice(&memsz.to_le_bytes());
        }
        bytes[0x100..0x104].copy_from_slice(&[1, 2, 3, 4]);
        let path =
            std::env::temp_dir().join(format!("zword-elf-static-data-{}", std::process::id()));
        let check = || -> Result<()> {
            std::fs::write(&path, bytes)?;
            let mut image = Image::open(&path)?;
            assert_eq!(
                image.read_static_elf_data(0x1100, 4)?,
                (0x100, vec![1, 2, 3, 4])
            );
            assert!(image.read_static_elf_data(0x113f, 2).is_err());
            assert!(image.read_static_elf_data(0x1100, 513).is_err());
            image.info.segments[0].writable = true;
            assert!(image.read_static_elf_data(0x1100, 4).is_err());
            image.info.segments[0].writable = false;
            image.info.segments.push(image.info.segments[0].clone());
            assert!(image.read_static_elf_data(0x1100, 4).is_err());
            drop(image);

            // Use a new handle because dynamic metadata is cached per image.
            for (first, value, dynamic_size) in [
                (DT_TEXTREL, 0_u64, 32_u64),
                (DT_FLAGS, DF_TEXTREL.0, 32),
                (DT_FLAGS, 0, 16),
            ] {
                let mut malformed = bytes;
                malformed[152..160].copy_from_slice(&dynamic_size.to_le_bytes());
                malformed[160..168].copy_from_slice(&dynamic_size.to_le_bytes());
                malformed[0xc0..0xc8].copy_from_slice(&first.0.to_le_bytes());
                malformed[0xc8..0xd0].copy_from_slice(&value.to_le_bytes());
                std::fs::write(&path, malformed)?;
                let image = Image::open(&path)?;
                assert!(image.read_static_elf_data(0x1100, 4).is_err());
            }
            Ok(())
        };
        let checked = check();
        std::fs::remove_file(&path)?;
        checked
    }

    #[test]
    fn the_gnu_c_library_is_known_by_the_libraries_an_image_needs() -> Result<()> {
        use elf::*;

        // One segment that loads the file at 0x1000, a dynamic section at
        // 0xc0 and the string table at 0x100.
        let image = |os_abi: u8, class: u8, needed: Option<&[u8]>| -> Result<bool> {
            let mut bytes = [0_u8; 0x140];
            bytes[..6].copy_from_slice(&[0x7f, b'E', b'L', b'F', class, 1]);
            bytes[7] = os_abi;
            bytes[16..18].copy_from_slice(&ET_DYN.0.to_le_bytes());
            bytes[18..20].copy_from_slice(&EM_X86_64.0.to_le_bytes());
            bytes[32..40].copy_from_slice(&64_u64.to_le_bytes());
            bytes[54..56].copy_from_slice(&56_u16.to_le_bytes());
            let headers = 1 + u16::from(needed.is_some());
            bytes[56..58].copy_from_slice(&headers.to_le_bytes());
            for (start, ty, offset, size) in
                [(64, PT_LOAD, 0_u64, 0x140_u64), (120, PT_DYNAMIC, 0xc0, 64)]
            {
                bytes[start..start + 4].copy_from_slice(&ty.0.to_le_bytes());
                bytes[start + 4..start + 8].copy_from_slice(&PF_R.0.to_le_bytes());
                bytes[start + 8..start + 16].copy_from_slice(&offset.to_le_bytes());
                bytes[start + 16..start + 24].copy_from_slice(&(0x1000 + offset).to_le_bytes());
                bytes[start + 32..start + 40].copy_from_slice(&size.to_le_bytes());
                bytes[start + 40..start + 48].copy_from_slice(&size.to_le_bytes());
            }
            let name = needed.unwrap_or_default();
            bytes[0x101..0x101 + name.len()].copy_from_slice(name);
            let size = name.len() as u64 + 2;
            for (row, (tag, value)) in [(1_u64, 1_u64), (5, 0x1100), (10, size), (0, 0)]
                .into_iter()
                .enumerate()
            {
                let at = 0xc0 + 16 * row;
                bytes[at..at + 8].copy_from_slice(&tag.to_le_bytes());
                bytes[at + 8..at + 16].copy_from_slice(&value.to_le_bytes());
            }
            let image = Image::open_snapshot_bytes(Path::new("needed.elf"), Arc::from(&bytes[..]))?;
            Ok(image.elf_gnu_c_library())
        };
        assert!(image(0, 2, Some(b"libc.so.6"))?);
        assert!(image(3, 2, Some(b"ld-linux-x86-64.so.2"))?);
        // musl, bionic, FreeBSD and NetBSD, a longer name, and no C library.
        for other in [
            &b"libc.musl-x86_64.so.1"[..],
            b"libc.so",
            b"libc.so.7",
            b"libc.so.12",
            b"libc.so.60",
            b"libz.so.1",
        ] {
            assert!(!image(0, 2, Some(other))?);
        }
        // FreeBSD's byte with a Linux library name, and static images.
        assert!(!image(9, 2, Some(b"libc.so.6"))?);
        assert!(image(3, 2, None)?);
        assert!(!image(0, 2, None)?);
        Ok(())
    }

    #[test]
    fn rejects_elf_load_file_bytes_beyond_memory_range() -> Result<()> {
        let mut bytes = [0_u8; 128];
        bytes[..6].copy_from_slice(b"\x7fELF\x02\x01");
        bytes[32..40].copy_from_slice(&64_u64.to_le_bytes());
        bytes[54..56].copy_from_slice(&56_u16.to_le_bytes());
        bytes[56..58].copy_from_slice(&1_u16.to_le_bytes());
        bytes[64..68].copy_from_slice(&1_u32.to_le_bytes());
        bytes[72..80].copy_from_slice(&120_u64.to_le_bytes());
        bytes[96..104].copy_from_slice(&8_u64.to_le_bytes());
        bytes[104..112].copy_from_slice(&4_u64.to_le_bytes());
        let path = std::env::temp_dir().join(format!("zword-elf-load-{}", std::process::id()));
        let mut file = File::create(&path)?;
        file.write_all(&bytes)?;
        drop(file);
        let opened = Image::open(&path);
        std::fs::remove_file(path)?;
        assert!(
            opened
                .err()
                .context("ELF should be rejected")?
                .to_string()
                .contains("file size exceeds its memory size")
        );
        Ok(())
    }
}

#[cfg(test)]
mod import_slot_tests;
