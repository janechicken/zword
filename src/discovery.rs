use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ops::Range;

use anyhow::Result;
use iced_x86::{FlowControl, Mnemonic};
use serde::{Deserialize, Serialize};
use yaxpeax_arm::armv8::a64::Opcode;

use crate::aarch64;
use crate::analysis::{
    DecodedInstruction, InstructionDecoder, InstructionSet, observed_arm_mode_with,
};
use crate::arm32::{ArmLocation, ArmMode};
use crate::go_pclntab::GoPclnLayout;
use crate::image::{
    ElfLifecycleKind, GoImageFunctions, Image, MachoDiscovery, MachoObjcTailSections,
    RuntimeStartSource,
};
use crate::thumb_it::{ThumbItState, ThumbItStep};

pub(crate) mod elf_plt;
mod hybrid_code;
mod macho_inline_data;
pub(crate) mod prelinked;
mod thumb_calls;
pub(crate) use elf_plt::is_orbis_elf_file;
pub(crate) use macho_inline_data::MAX_MACHO_INLINE_DATA_ENTRIES;
pub use macho_inline_data::{MachoInlineDataEntry, MachoInlineDataKind};
#[cfg(test)]
pub(crate) use thumb_calls::thumb_call_fixture;

const WINDOW_BYTES: usize = 16 * 1024;
/// Resource ceilings of one discovery. They bound memory and time on hostile
/// input; reaching a requested limit below them is reported as a partial
/// discovery with a named limit, never as a silent truncation.
pub const MAX_DISCOVERY_CANDIDATES: usize = 4_000_000;
pub const MAX_DISCOVERY_DECODE_ATTEMPTS: usize = 1 << 30;
pub const MAX_DISCOVERY_SCAN_BYTES: usize = 1 << 30;
const MAX_CANDIDATES: usize = MAX_DISCOVERY_CANDIDATES;
/// Unwind rows whose left-out prologue patterns are counted one by one.
const MAX_INTERIOR_ROWS: usize = 64;
const MAX_DECODE_ATTEMPTS: usize = MAX_DISCOVERY_DECODE_ATTEMPTS;
const MAX_SCAN_BYTES: usize = MAX_DISCOVERY_SCAN_BYTES;
/// File bytes read for decoding before any executable byte was seen. The
/// budget of one discovery adds a multiple of the executable bytes.
const MIN_DECODE_READ_BYTES: usize = 128 * 1024 * 1024;
/// Aligned code chunks kept for decoding. Traversal jumps between distant
/// functions, so one window is reread for most branch targets.
const CODE_CHUNK_BYTES: usize = 32 * 1024;
const CODE_CHUNK_OVERLAP: usize = 32;
const MAX_CACHED_CODE_BYTES: usize = 16 * 1024 * 1024;
/// Addresses per bitmap page of the decoded-instruction sets.
const BITS_PAGE_SHIFT: u32 = 15;
const BITS_PAGE_WORDS: usize = 1 << (BITS_PAGE_SHIFT - 6);
/// Dense page slots, covering a 4 GiB span above the lowest code address.
const MAX_DENSE_BIT_PAGES: u64 = 1 << 17;
const MAX_OBJC_TAIL_WITNESSES: usize = 16_384;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DiscoveryLimits {
    pub max_candidates: usize,
    /// Includes unsuccessful attempts to decode a reachable instruction.
    pub max_instructions: usize,
    /// Number of gap bytes to scan for entry patterns. Zero disables the scan.
    pub max_scan_bytes: usize,
}

impl Default for DiscoveryLimits {
    /// Covers a binary with a million functions and 256 MiB of code. Memory
    /// stays bounded by the code size (three bits per executable byte) and
    /// by the candidate count, not by these limits.
    fn default() -> Self {
        Self {
            max_candidates: 1 << 20,
            max_instructions: 1 << 27,
            max_scan_bytes: 512 * 1024 * 1024,
        }
    }
}

impl DiscoveryLimits {
    /// The limits every sweep profile up to v45 accepted at most.
    pub const LEGACY_MAXIMUM: Self = Self {
        max_candidates: 20_000,
        max_instructions: 250_000,
        max_scan_bytes: 64 * 1024 * 1024,
    };
}

/// A resource bound that stopped part of a discovery. Each one leaves the
/// discovery partial and is also described by a warning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiscoveryLimitReached {
    Candidates,
    DecodeAttempts,
    DecodeReadBytes,
    GapScanBytes,
    MetadataRows,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiscoveryStatus {
    /// All file-backed executable bytes were decoded without unresolved edges.
    /// This measures byte coverage only. Function boundaries remain inferred.
    Complete,
    Partial,
    Unsupported,
    Failed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiscoveryScope {
    MachoInstructionSections,
    MachoSegmentsExcludingHeader,
    R5900InstructionSections,
    CellInstructionSections,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CandidateConfidence {
    Speculative,
    Inferred,
    UnwindTable,
    RuntimeTable,
    SymbolTable,
    ImageEntry,
    /// A start a user defined (`zword define-function`, MCP
    /// define_function). Neither observed in the image nor inferred by
    /// zword: stated by the user, and kept above every other confidence so
    /// the user's definition wins for its address.
    User,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CandidateEvidence {
    ImageEntry,
    /// A checked Cell PPU descriptor associates its original data words with code.
    PpuDescriptor {
        #[serde(flatten)]
        witness: Box<PpuDescriptorEvidence>,
    },
    UnwindTable,
    /// A frame description in a file-backed R5900 .eh_frame section.
    R5900Frame {
        declared_size: u64,
        #[serde(flatten)]
        witness: Box<R5900FrameEvidence>,
    },
    ElfSymbol {
        declared_size: Option<u64>,
        dynamic: bool,
    },
    ElfLifecycle {
        entry: ElfLifecycleKind,
        slot: Option<u64>,
        relative_relocation: bool,
    },
    ElfLifecycleTailJump {
        thunk: u64,
        source: u64,
    },
    MachoFunctionStarts,
    MachoSymbol {
        external: bool,
    },
    /// An Objective-C method implementation or `objc_msgSend$selector` stub
    /// that the image's Objective-C metadata lists (`crate::objc`). The row
    /// is observed; that it starts a function is the runtime's contract.
    MachoObjcMetadata,
    /// A Swift type metadata access function or the Swift entry point that
    /// the image's Swift metadata lists (`crate::swift`).
    MachoSwiftMetadata,
    GoRuntimeFunction {
        layout: GoPclnLayout,
        table_entry_file_offset: u64,
        declared_size: u64,
    },
    PeExceptionDirectory {
        declared_size: Option<u64>,
        fragment: bool,
    },
    PeExport {
        ordinal: u32,
        address_table_file_offset: u64,
    },
    /// An image-relative NXDK export address backed by executable file bytes.
    XbeExport {
        #[serde(flatten)]
        witness: Box<XbeExportEvidence>,
    },
    /// The end of INT3 padding in a PE x86-64 executable gap: the first byte
    /// after padding that opens the gap, or a 16-byte boundary directly
    /// after at least two padding bytes. Speculative.
    PaddingAlignedStart,
    /// A row of the load configuration's control-flow guard function table
    /// (`GuardCFFunctionTable`): the linker lists every function whose
    /// address the image takes, the valid indirect call targets.
    PeControlFlowGuard {
        table_entry_file_offset: u64,
    },
    DirectCall {
        source: u64,
    },
    ExecutableRangeStart,
    ProloguePattern,
    PltResolverPattern {
        got: u64,
    },
    /// An x86-64 PLT entry corroborated by its original jump and RELA row.
    ElfPltStub {
        #[serde(flatten)]
        witness: Box<ElfPltStubEvidence>,
    },
    /// The resolver prefix corroborated by the linked PLT and GOT.
    ElfPltResolver {
        #[serde(flatten)]
        witness: Box<ElfPltResolverEvidence>,
    },
    /// A pointer-sized value stored at `slot` in a data segment of a PE
    /// image names this address, and no exception-directory range has the
    /// address in its interior. Typical of leaf functions and thunks that
    /// are reached only through tables. In v134 discovery of an ARM32 ELF,
    /// an interworking pointer in an `R_ARM_RELATIVE` word at `slot`
    /// (`Image::arm32_relocated_pointer_mode`), which also gives the mode.
    DataPointer {
        slot: u64,
    },
    /// An ARM32 `LDR PC, [PC, #imm]` at `source`, in code decoded from
    /// another entry, loads this address from the literal word at `slot`
    /// (v134 discovery of an ARM32 ELF). The load is an interworking branch:
    /// bit 0 of the word selects the mode. Inferred.
    LiteralBranch {
        source: u64,
        slot: u64,
    },
    /// A decoded ARM32 literal load at `source` reads a code pointer from
    /// the mapped word at `slot` (raw firmware sweep v146). Inferred.
    Arm32LiteralPool {
        source: u64,
        slot: u64,
    },
    /// Two distinct BL encodings point to a Thumb push saving LR. The
    /// encodings are observed, their use as calls and this start speculative.
    Arm32ThumbCalls {
        sources: [u64; 2],
    },
    /// A Thumb `BL` at `source`, on a path decoded only speculatively from
    /// an [`CandidateEvidence::Arm32ThumbCalls`] start, reaches this
    /// address. The ordinary walk reached neither the call nor the path.
    /// Speculative.
    Arm32SpeculativeCall {
        source: u64,
    },
    /// A RIP-relative `lea` at `source`, in code decoded from another
    /// entry, computes this address in a PE x86-64 image. The address
    /// starts a run of instructions after INT3 padding or after an
    /// instruction that leaves its function (a return or a direct jump),
    /// is not inside a decoded instruction, an exception-directory range or
    /// a run already decoded from another entry. Typical of callbacks and
    /// leaf functions whose address is passed in a register. Inferred.
    CodeReference {
        source: u64,
    },
    /// A direct jump at `source`, inside the range an exception-directory
    /// row declares for its function, reaches this address of a PE x86-64
    /// image outside that range and outside every other declared range: a
    /// tail call to a function without unwind data (a leaf or a thunk).
    /// In v134 discovery of an ARM32 ELF, an unconditional direct branch
    /// right after an instruction that pops LR (not the PC) from the stack:
    /// the frame is gone and the callee returns to the caller's caller. Or
    /// any direct branch (`B`, `B<cond>`, `CBZ`, `CBNZ`) whose target lies
    /// outside the function the branch lies in (from the candidate start at
    /// or before it to the next, within its section), decoded before any
    /// call of its run or after a pop of LR that follows it: a branch never
    /// changes the instruction set, so the target takes the branch's mode.
    /// Inferred.
    TailJump {
        source: u64,
    },
    /// After INT3 padding in a PE x86-64 executable gap, a `jmp qword ptr
    /// [rip+disp32]` through the import address table row `slot`: a thunk
    /// for that import. Inferred.
    PeImportThunk {
        slot: u64,
    },
    /// An entry of a Mach-O symbol stub section (`S_SYMBOL_STUBS`) whose
    /// indirect symbol table row, at `indirect_symbol_file_offset`, names an
    /// undefined symbol: linker-generated code that jumps to that import.
    MachoSymbolStub {
        indirect_symbol_file_offset: u64,
    },
    /// A direct AArch64 `B` in ordinary Mach-O text reaches a verified
    /// linker-generated Objective-C selector stub at its exact entry.
    MachoObjcTailStub {
        #[serde(flatten)]
        witness: Box<MachoObjcTailStubEvidence>,
    },
    /// A function start the user defined for this binary
    /// (crate::function_definitions). Not observed and not inferred.
    UserDefinition,
}

/// A user-defined function start that discovery seeds and traverses from
/// (crate::function_definitions). The address is the instruction address:
/// an ARM32 Thumb start has bit 0 clear and `arm_mode` Thumb.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UserStart {
    pub address: u64,
    pub arm_mode: Option<ArmMode>,
}

// A discovery of a large image holds one `CandidateEvidence` or more for each
// of several hundred thousand candidates. The witnesses of the rare kinds
// are boxed so that the common kinds, a word or two each, set the size of
// the enum: 24 bytes. Their fields are flattened into the variant, so the
// stored and printed form is that of the variant with the fields inline.
const _: () = assert!(std::mem::size_of::<CandidateEvidence>() == 24);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PpuDescriptorEvidence {
    pub descriptor_address: u64,
    pub descriptor_file_offset: u64,
    pub bytes: [u8; 8],
}

/// Where a frame description of [`CandidateEvidence::R5900Frame`] was read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct R5900FrameEvidence {
    pub fde_file_offset: u64,
    pub cie_file_offset: u64,
    pub pointer_range_bytes: [u8; 8],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ElfPltStubEvidence {
    pub stub_file_offset: u64,
    pub got_slot: u64,
    pub got_slot_file_offset: u64,
    pub relocation_file_offset: u64,
    pub symbol_file_offset: u64,
    pub name_file_offset: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ElfPltResolverEvidence {
    pub got: u64,
    pub got_file_offset: u64,
    pub resolver_file_offset: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MachoObjcTailStubEvidence {
    pub source: u64,
    pub source_file_offset: u64,
    pub branch_bytes: [u8; aarch64::INSTRUCTION_BYTES],
    pub stub_file_offset: u64,
    pub stub_bytes: [u8; crate::objc::SELECTOR_THUNK_BYTES],
    pub selector_reference: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct XbeExportEvidence {
    pub ordinal: u32,
    pub target_rva: u32,
    pub address_file_offset: u64,
    pub target_file_offset: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<XbeExportNameEvidence>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct XbeExportNameEvidence {
    pub file_offset: u64,
    pub pointer_file_offset: u64,
    pub ordinal_file_offset: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FunctionCandidate {
    pub address: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arm_mode: Option<ArmMode>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub confidence: CandidateConfidence,
    pub evidence: Vec<CandidateEvidence>,
    /// The contiguous address range attributed to this entry, with the
    /// evidence that bounds it. Absent in inventories of sweep profiles
    /// before v46 and for entries where nothing was decoded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extent: Option<FunctionExtent>,
    /// The instruction set of an ARM64X entry and its basis: the code map
    /// row that holds it (observed). Absent for every other image and in
    /// plans of sweep profiles before v121.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// Boxed: absent for nearly every candidate, and a whole-image plan
    /// holds hundreds of thousands of rows.
    pub code_architecture: Option<Box<CodeArchitectureEvidence>>,
}

/// The code map row of a hybrid PE image that declares an entry's
/// instruction set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodeArchitectureEvidence {
    pub architecture: crate::image::pe_hybrid::CodeArchitecture,
    pub basis: CodeArchitectureBasis,
    pub range_start: u64,
    pub range_end: u64,
    pub row_file_offset: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CodeArchitectureBasis {
    /// A row of the `IMAGE_ARM64EC_METADATA` code map.
    ChpeCodeMap,
}

impl CodeArchitectureEvidence {
    pub(crate) fn of(range: &crate::image::pe_hybrid::HybridCodeRange) -> Self {
        Self {
            architecture: range.architecture,
            basis: CodeArchitectureBasis::ChpeCodeMap,
            range_start: range.start,
            range_end: range.end,
            row_file_offset: range.row_file_offset,
        }
    }
}

/// What bounds the end of a function's attributed range.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExtentSource {
    /// A PE exception directory row declares the range.
    UnwindRange,
    /// An ELF symbol declares a nonzero size.
    SymbolSize,
    /// A Go runtime function table row declares the span.
    GoTableSpan,
    /// The next discovered function entry, with trailing undecoded bytes
    /// removed.
    NextFunctionStart,
    /// The end of the decoded bytes that start at the entry.
    DecodedRun,
}

/// An inferred function range `[address, end)`. `confidence` is `verified`
/// only when a table in the image declares the end and no other table-backed
/// entry starts inside the range.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FunctionExtent {
    /// Exclusive end.
    pub end: u64,
    pub confidence: crate::analysis::BoundaryConfidence,
    pub source: ExtentSource,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutableRange {
    pub start: u64,
    /// Exclusive end.
    pub end: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Discovery {
    pub status: DiscoveryStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope: Option<DiscoveryScope>,
    pub limits: DiscoveryLimits,
    pub candidates: Vec<FunctionCandidate>,
    /// Original table records withheld from the candidate list after
    /// verifying instructions that read their bytes as inline data.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inferred_macho_data: Vec<MachoInlineDataEntry>,
    /// File-backed executable bytes not covered by a successful decode.
    /// Heuristic scanning alone does not remove a range from this list.
    pub unexplored_ranges: Vec<ExecutableRange>,
    pub decoded_instructions: usize,
    pub decoded_bytes: usize,
    pub scanned_bytes: usize,
    pub warnings: Vec<String>,
    /// Resource bounds that stopped part of this discovery.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub limits_reached: Vec<DiscoveryLimitReached>,
}

/// Resolve the executable header entry and any matching symbol declaration.
/// This lookup neither decodes instructions nor enumerates candidate functions.
pub(crate) fn native_entry_candidate(image: &Image) -> Result<Option<FunctionCandidate>> {
    let Some(isa) = InstructionSet::for_image(image) else {
        return Ok(None);
    };
    let Some(address) = image.native_entry().filter(|&address| {
        address != 0 && address < isa.address_space_end() && image.is_executable_address(address)
    }) else {
        return Ok(None);
    };
    // One-function commands: the current mode evidence, an ELF's declared
    // Thumb-only core included.
    let isa = if isa.arm_mode().is_some() {
        let Some(mode) = observed_arm_mode_with(image, address, true) else {
            return Ok(None);
        };
        InstructionSet::Arm32(mode)
    } else {
        isa
    };
    if !isa.is_aligned(address) {
        return Ok(None);
    }
    let mut candidate = FunctionCandidate {
        address,
        arm_mode: isa.arm_mode(),
        code_architecture: None,
        name: None,
        confidence: CandidateConfidence::ImageEntry,
        evidence: vec![CandidateEvidence::ImageEntry],
        extent: None,
    };
    if let Some(row) = image.ppu_entry_descriptor() {
        candidate.evidence.push(ppu_evidence(row));
    }
    match image.info.format.as_str() {
        "elf" => {
            if let Ok(Some(symbol)) = image.elf_entry_symbol(address) {
                candidate.name = symbol.name;
                candidate.evidence.push(CandidateEvidence::ElfSymbol {
                    declared_size: symbol.size,
                    dynamic: symbol.dynamic,
                });
            }
        }
        "macho" => {
            if let Ok(Some(mut metadata)) = image.macho_entry_metadata(address) {
                let in_code = metadata.code_ranges.as_ref().map_or_else(
                    || {
                        !metadata
                            .header_range
                            .as_ref()
                            .is_some_and(|header| header.contains(&address))
                    },
                    |ranges| ranges.iter().any(|range| range.contains(&address)),
                );
                if !in_code {
                    return Ok(None);
                }
                if let Some(symbol) = metadata.symbols.entries.remove(&address) {
                    candidate.name = symbol.name;
                    candidate.evidence.push(CandidateEvidence::MachoSymbol {
                        external: symbol.dynamic,
                    });
                }
            }
        }
        "pe" => {
            // A lookup is optional and bounded to the first page of exports.
            const ENTRY_EXPORT_LIMIT: usize = 4_096;
            if let Ok((base, page)) = image.pe_discovery_exports(ENTRY_EXPORT_LIMIT)
                && let Some(export) = page
                    .records
                    .into_iter()
                    .find(|export| base.checked_add(u64::from(export.target_rva)) == Some(address))
            {
                candidate.name = export.name.map(|name| name.text);
                candidate.evidence.push(CandidateEvidence::PeExport {
                    ordinal: export.ordinal,
                    address_table_file_offset: export.address_table_file_offset,
                });
            }
        }
        crate::xbe::FORMAT => {
            if let Ok(Some(exports)) = image.xbe_exports()
                && let Some(export) = exports.entries.iter().find(|row| row.address == address)
            {
                let (evidence, name) = xbe_export_evidence(export);
                candidate.name = name.map(str::to_owned);
                candidate.evidence.push(evidence);
            }
        }
        _ => {}
    }
    Ok(Some(candidate))
}

pub fn discover(image: &Image, limits: DiscoveryLimits) -> Discovery {
    discover_with_decoded(image, limits).0
}

pub(crate) struct DiscoveryPolicy {
    pub xbe_exports: bool,
    pub elf_plt: bool,
    pub r5900_frames: bool,
    pub objc_tail_stubs: bool,
    /// Decode the AArch64 and x64 ranges of an ARM64X image's code map
    /// separately, each with its own instruction set (sweep v121 on).
    pub pe_hybrid_code_map: bool,
    /// Seed every x86-64 ELF `.plt`, `.plt.sec` and `.plt.got` entry that
    /// jumps through a relocated GOT slot as a named import stub, and keep
    /// alignment padding from starting a PE x86-64 function (sweep v125 on).
    pub stub_sections_and_padding: bool,
    /// Function starts the user defined. Each is a candidate of confidence
    /// [`CandidateConfidence::User`] whose body is traversed like any other.
    pub user_starts: Vec<UserStart>,
    /// Read the exception directory of a PE32+ x64 image larger than the
    /// readers of sweep v124 read in full
    /// (`Image::pe_x64_large_exception_directory`) whatever its size, and
    /// leave out, with a warning that counts them, the rows whose end is not
    /// after their start instead of skipping the whole table (sweep v129
    /// on). Every other image reads its rows as before.
    pub pe_any_size_runtime_table: bool,
    /// Read the exception directory of every PE32+ x64 image as
    /// `pe_any_size_runtime_table` reads a large one, whatever its row
    /// count: a row whose end is not after its start, or that starts where
    /// such a row does, is left out and counted instead of the whole table
    /// (sweep v139 on). Off in [`DiscoveryPolicy::CURRENT`], so the function
    /// and code indexes keep their candidates.
    pub pe_tolerant_runtime_table: bool,
    /// Read only the first 0x94 bytes of a PE32+ load configuration, the
    /// fields up to `GuardFlags`, within the structure's own `Size`, for the
    /// control-flow guard table (sweep v139 on). The reader before took the
    /// section data from the structure to the end of its section in one
    /// metadata read, which a large `.rdata` exceeds, so the table was
    /// skipped. Off in [`DiscoveryPolicy::CURRENT`].
    pub pe_bounded_guard_config: bool,
    /// Read the Thumb-only core a linked ARM ELF declares in its own
    /// metadata (`Image::arm32_elf_core_mode`) as the mode of its function
    /// seeds and call targets (sweep v134 on).
    pub arm32_elf_core: bool,
    /// v197 sweep discovery only. Function and code indexes retain v134.
    pub arm32_thumb_calls: bool,
    /// Follow ARM32 literal pool pointers in raw firmware (sweep v146).
    /// Function and code indexes keep their existing discovery policy.
    pub arm32_literal_pools: bool,
    /// In raw firmware whose entry is Thumb code (sweep v192; PR #78), seed
    /// the handlers of every ARMv7-M vector table, the prologue targets of
    /// runs of Thumb code pointers, and Thumb prologues in the gaps the
    /// walk leaves that run cleanly to a return. Every such candidate is
    /// inferred. Off in [`DiscoveryPolicy::CURRENT`]: function and code
    /// indexes keep their existing discovery policy.
    pub arm32_raw_tables: bool,
    /// Seed the functions a Mach-O image's Objective-C and Swift metadata
    /// list: method implementations, selector stubs, type metadata access
    /// functions and the Swift entry point (sweep plans with the discovery
    /// marker of v136). Without them a sweep of an image that lacks
    /// `LC_FUNCTION_STARTS` reaches only the methods its decoded control
    /// flow happens to call directly. Off in [`DiscoveryPolicy::CURRENT`]:
    /// the function index adds these starts from its own read of the
    /// metadata (`function_index::build_index`), and the function and code
    /// indexes keep the candidates they have until a function-index profile
    /// takes this seed.
    pub macho_metadata_starts: bool,
    /// Seed the function-entry rows of a Mach-O arm64 image's compact
    /// unwind index (`__TEXT,__unwind_info`), as the ELF unwind index
    /// already seeds an ELF image (sweep plans with the discovery marker of
    /// v143; PR #56). Each row starts a function, whether or not anything
    /// calls it directly, so the rows reach functions of an image without
    /// `LC_FUNCTION_STARTS` that only an indirect call reaches; ld64 merges
    /// neighbouring functions with the same encoding and no LSDA into one
    /// row, so not every function has one. Off in
    /// [`DiscoveryPolicy::CURRENT`], like `macho_metadata_starts`: the
    /// function and code indexes keep the candidates they have.
    pub macho_unwind_starts: bool,
    /// Read the compact unwind index of a Mach-O arm64 image as libunwind
    /// does, a run of rows at one function offset (an alias's) as its last
    /// row (`macho_unwind::RowOrder::Libunwind`), for the unwind starts
    /// above and for the inline-data screen (sweeps v148 and v149). Before,
    /// such a run refused the whole index: the starts were skipped and the
    /// screen kept every candidate. Off in [`DiscoveryPolicy::CURRENT`],
    /// whose function and code indexes keep their candidates.
    pub macho_unwind_libunwind_rows: bool,
    /// Sweep v193 adds the embedded instruction sections of a split
    /// ARM64 kernelcache, as does its v21 function index. Earlier plans
    /// and the code index keep their ranges.
    pub macho_prelinked_sections: bool,
    /// Only v196 carries a verified, section-ordered LC_FUNCTION_STARTS table from
    /// the opened fileset member. Other consumers keep the strict reader.
    pub fileset_starts: Option<crate::image::fileset_starts::OrderedStarts>,
    /// Do not take a prologue pattern as a function start when it lies
    /// inside the range of an x86-64 ELF frame description entry (FDE) that
    /// starts elsewhere. No sweep plan sets it: the function of the row does
    /// not show the code at such a label (the opcode handlers of CPython's
    /// `_PyEval_EvalFrameDefault` are reached only through a computed
    /// `goto`), so leaving the candidate out would leave that code in no
    /// function's pseudocode.
    /// The unwind table says the address is inside another function: the
    /// `endbr64` there marks an indirect jump target, such as the label of
    /// a computed `goto` or a case of a switch. A symbol, a direct call, an
    /// entry or any other evidence still starts a function there. The bytes
    /// stay with the later pass that decodes unreached code, and a warning
    /// counts the patterns left out. Off in [`DiscoveryPolicy::CURRENT`]
    /// too: the function and code indexes keep the candidates they have.
    pub elf_unwind_row_interiors: bool,
}

impl DiscoveryPolicy {
    pub(crate) const CURRENT: Self = Self {
        xbe_exports: true,
        elf_plt: true,
        r5900_frames: true,
        objc_tail_stubs: true,
        pe_hybrid_code_map: true,
        stub_sections_and_padding: true,
        user_starts: Vec::new(),
        pe_any_size_runtime_table: true,
        pe_tolerant_runtime_table: false,
        pe_bounded_guard_config: false,
        arm32_elf_core: true,
        arm32_thumb_calls: false,
        arm32_literal_pools: false,
        arm32_raw_tables: false,
        macho_metadata_starts: false,
        macho_unwind_starts: false,
        macho_unwind_libunwind_rows: false,
        macho_prelinked_sections: false,
        fileset_starts: None,
        elf_unwind_row_interiors: false,
    };

    /// How this policy reads a Mach-O compact unwind index.
    pub(crate) fn macho_unwind_rows(&self) -> crate::macho_unwind::RowOrder {
        if self.macho_unwind_libunwind_rows {
            crate::macho_unwind::RowOrder::Libunwind
        } else {
            crate::macho_unwind::RowOrder::Strict
        }
    }
}

/// Only the split kernel profile needs the checked code ranges again:
/// the outer section table alone cannot bound the indexed extents.
pub(crate) fn discover_for_function_index(
    image: &Image,
    limits: DiscoveryLimits,
    user_starts: Vec<UserStart>,
) -> Result<(Discovery, Option<Vec<ExecutableRange>>)> {
    let split = prelinked::split_index_image(image)?;
    let mut ranges = split.then(Vec::new);
    let (discovery, _) = discover_with_decoded_policy(
        image,
        limits,
        DiscoveryPolicy {
            user_starts,
            macho_prelinked_sections: split,
            ..DiscoveryPolicy::CURRENT
        },
        ranges.as_mut(),
    );
    Ok((discovery, ranges))
}

/// The direct reset transfer of a verified A32 exception vector table.
/// Its destination begins boot code and does not use an inherited AAPCS frame.
pub(crate) fn arm32_direct_reset_target(image: &Image) -> Option<u64> {
    let entry = image.info.entry?;
    let word = arm32_exception_vectors(image, entry, true)?[0];
    if arm32_literal_vector(word) {
        return None;
    }
    let displacement = ((word << 8) as i32) >> 6;
    Some(u64::from(
        u32::try_from(entry)
            .ok()?
            .wrapping_add(8)
            .wrapping_add_signed(displacement),
    ))
}

fn arm32_literal_vector(word: u32) -> bool {
    word & 0xff7f_f000 == 0xe51f_f000
}

fn arm32_exception_vectors(image: &Image, entry: u64, arm32_elf_core: bool) -> Option<[u32; 8]> {
    if observed_arm_mode_with(image, entry, arm32_elf_core) != Some(ArmMode::Arm) {
        return None;
    }
    let bytes: [u8; 32] = image.read_code(entry, 32).ok()?.try_into().ok()?;
    let words = std::array::from_fn(|index| {
        let offset = 4 * index;
        u32::from_le_bytes(bytes[offset..offset + 4].try_into().expect("four bytes"))
    });
    let vector = |word| {
        arm32_literal_vector(word) || word & 0xff00_0000 == 0xea00_0000 || word == 0xe320_f000
    };
    (words.iter().copied().all(vector)
        && words[0] != 0xe320_f000
        && words[1..].iter().copied().any(arm32_literal_vector))
    .then_some(words)
}

/// The v71 XBE plan and earlier profiles predate export-table seeds.
pub(crate) fn discover_with_policy(
    image: &Image,
    limits: DiscoveryLimits,
    policy: DiscoveryPolicy,
) -> Discovery {
    discover_with_decoded_policy(image, limits, policy, None).0
}

/// Discover and also return which instructions were decoded, for passes
/// that walk the decoded code again.
pub(crate) fn discover_with_decoded(
    image: &Image,
    limits: DiscoveryLimits,
) -> (Discovery, DecodedSet) {
    discover_with_decoded_policy(image, limits, DiscoveryPolicy::CURRENT, None)
}

fn discover_with_decoded_policy(
    image: &Image,
    limits: DiscoveryLimits,
    policy: DiscoveryPolicy,
    index_ranges: Option<&mut Vec<ExecutableRange>>,
) -> (Discovery, DecodedSet) {
    let mut warnings = image.dyld_warnings().to_vec();
    let mut macho = if valid_limits(limits) {
        match image.macho_discovery_metadata(limits.max_candidates) {
            Ok(metadata) => metadata,
            Err(error) => {
                warnings.push(format!("Mach-O discovery metadata skipped: {error:#}"));
                None
            }
        }
    } else {
        None
    };
    if policy.macho_prelinked_sections && valid_limits(limits) {
        prelinked::extend(image, &mut macho, &mut warnings);
    }
    if let Some(metadata) = &mut macho {
        warnings.append(&mut metadata.warnings);
    }
    let pe_go = if image.info.format == "pe" && valid_limits(limits) {
        match image.pe_go_discovery() {
            Ok(go) => go,
            Err(error) => {
                warnings.push(format!("PE Go discovery metadata skipped: {error:#}"));
                None
            }
        }
    } else {
        None
    };
    discover_core(image, limits, macho, pe_go, warnings, policy, index_ranges)
}

fn valid_limits(limits: DiscoveryLimits) -> bool {
    (1..=MAX_CANDIDATES).contains(&limits.max_candidates)
        && (1..=MAX_DECODE_ATTEMPTS).contains(&limits.max_instructions)
        && limits.max_scan_bytes <= MAX_SCAN_BYTES
}

#[cfg(test)]
fn discover_with_metadata(
    image: &Image,
    limits: DiscoveryLimits,
    macho: Option<MachoDiscovery>,
    pe_go: Option<&GoImageFunctions>,
    warnings: Vec<String>,
) -> Discovery {
    discover_core(
        image,
        limits,
        macho,
        pe_go,
        warnings,
        DiscoveryPolicy::CURRENT,
        None,
    )
    .0
}

fn discover_core(
    image: &Image,
    limits: DiscoveryLimits,
    mut macho: Option<MachoDiscovery>,
    pe_go: Option<&GoImageFunctions>,
    warnings: Vec<String>,
    mut policy: DiscoveryPolicy,
    index_ranges: Option<&mut Vec<ExecutableRange>>,
) -> (Discovery, DecodedSet) {
    let mut ranges = executable_ranges(image);
    let overlaps = ranges.windows(2).any(|pair| pair[0].end > pair[1].start);
    merge_ranges(&mut ranges);
    // Every executable file-backed byte, before code-range exclusions.
    let executable = ranges.clone();
    let mut scope = None;
    let mut section_ranges = Vec::new();
    if let Some(metadata) = &mut macho {
        if let Some(code) = metadata.code_ranges.take() {
            scope = Some(DiscoveryScope::MachoInstructionSections);
            section_ranges = std::mem::take(&mut metadata.section_ranges)
                .into_iter()
                .map(|range| ExecutableRange {
                    start: range.start,
                    end: range.end,
                })
                .collect();
            ranges = code
                .into_iter()
                .map(|range| ExecutableRange {
                    start: range.start,
                    end: range.end,
                })
                .collect();
            ranges.sort_unstable_by_key(|range| range.start);
            merge_ranges(&mut ranges);
        } else if let Some(header) = &metadata.header_range {
            scope = Some(DiscoveryScope::MachoSegmentsExcludingHeader);
            ranges = exclude_range(ranges, header);
        }
        if let Some(build_id) = metadata
            .symbols
            .go_functions
            .as_ref()
            .and_then(|go| go.build_id_range.as_ref())
        {
            ranges = exclude_range(ranges, build_id);
        }
    }
    if let Some(code) = index_ranges
        && scope == Some(DiscoveryScope::MachoInstructionSections)
    {
        // The same sorted, disjoint ranges used by traversal, after
        // merging overlaps and excluding data. Adjacent members stay apart.
        code.clone_from(&ranges);
    }
    let bounded_macho = scope.is_some();
    let cell_sections = image.cell_code_ranges();
    let scoped_elf_sections = cell_sections.or_else(|| image.r5900_code_ranges());
    if let Some(sections) = scoped_elf_sections {
        scope = Some(if cell_sections.is_some() {
            DiscoveryScope::CellInstructionSections
        } else {
            DiscoveryScope::R5900InstructionSections
        });
        ranges = sections
            .iter()
            .map(|range| ExecutableRange {
                start: range.start,
                end: range.end,
            })
            .collect();
        ranges.sort_unstable_by_key(|range| range.start);
        merge_ranges(&mut ranges);
    }
    let pe_build_id = pe_go.and_then(|go| go.build_id_range.as_ref());
    if let Some(build_id) = pe_build_id {
        ranges = exclude_range(ranges, build_id);
    }
    let mut warnings = warnings;
    let hybrid = hybrid_code::scope(image, policy.pe_hybrid_code_map, &mut warnings);
    let x64_ranges = match hybrid {
        Some(hybrid) => hybrid_code::split_ranges(hybrid, &mut ranges, &mut warnings),
        None => Vec::new(),
    };
    let executable = if scoped_elf_sections.is_some() {
        &ranges
    } else {
        &executable
    };
    let span = executable.first().map_or(0, |range| range.start)
        ..executable.last().map_or(0, |range| range.end);
    let mut discovery = Discovery {
        status: DiscoveryStatus::Partial,
        scope,
        limits,
        candidates: Vec::new(),
        inferred_macho_data: Vec::new(),
        unexplored_ranges: ranges.clone(),
        decoded_instructions: 0,
        decoded_bytes: 0,
        scanned_bytes: 0,
        warnings,
        limits_reached: Vec::new(),
    };
    let Some(isa) = InstructionSet::for_image(image) else {
        discovery.status = DiscoveryStatus::Unsupported;
        discovery.warnings.push(format!(
            "function discovery does not support {} images for {}",
            image.info.format, image.info.architecture
        ));
        return (discovery, DecodedSet::new(0..0));
    };
    if !valid_limits(limits) {
        discovery.status = DiscoveryStatus::Failed;
        discovery.warnings.push(format!(
            "invalid discovery limits: candidates 1..={MAX_CANDIDATES}, instructions 1..={MAX_DECODE_ATTEMPTS}, scan bytes 0..={MAX_SCAN_BYTES}"
        ));
        return (discovery, DecodedSet::new(0..0));
    }
    if ranges.is_empty() {
        discovery.status = DiscoveryStatus::Unsupported;
        discovery.warnings.push(if bounded_macho {
            "Mach-O discovery has no file-backed code ranges".into()
        } else if image.resource_only() {
            crate::pe_resources::RESOURCE_ONLY_MESSAGE.into()
        } else {
            "image has no file-backed executable ranges".into()
        });
        return (discovery, DecodedSet::new(0..0));
    }
    if isa.arm_mode().is_some()
        && let Err(error) = image.arm32_modes_status()
    {
        discovery
            .warnings
            .push(format!("ARM32 mode metadata skipped: {error}"));
    }

    let objc_tail_stubs = if policy.objc_tail_stubs
        && isa == InstructionSet::Aarch64
        && image.info.format == "macho"
        && image.fileset_header_range().is_none()
        && scope == Some(DiscoveryScope::MachoInstructionSections)
        && !overlaps
    {
        macho
            .as_mut()
            .and_then(|metadata| metadata.objc_tail_sections.take())
            .map(|sections| ObjcTailStubs {
                sections,
                sources: BTreeMap::new(),
            })
    } else {
        None
    };
    let mut state = Traversal {
        image,
        isa,
        limits,
        code_ranges: (bounded_macho
            || pe_build_id.is_some()
            || scoped_elf_sections.is_some()
            || hybrid.is_some())
        .then_some(&ranges),
        reuse_window: !overlaps,
        window: None,
        chunks: CodeChunks::default(),
        // The plain mapping test is exact unless a header or ciphertext
        // range is carved out of an executable segment.
        executable: (!overlaps
            && image.fileset_header_range().is_none()
            && image.info.encryption.is_none())
        .then_some(executable),
        candidates: BTreeMap::new(),
        decoded: DecodedSet::new(span.clone()),
        decoded_end: 0,
        pending: VecDeque::new(),
        queued: AddressBits::new(span),
        thumb_it_slots: BTreeSet::new(),
        arm_seeds: BTreeMap::new(),
        attempts: 0,
        decode_read_bytes: 0,
        decode_read_budget: executable
            .iter()
            .fold(MIN_DECODE_READ_BYTES, |total, range| {
                total.saturating_add(
                    usize::try_from(range.end - range.start)
                        .unwrap_or(usize::MAX)
                        .saturating_mul(8),
                )
            }),
        warnings: BTreeSet::new(),
        code_references: BTreeMap::new(),
        jump_references: BTreeMap::new(),
        objc_tail_stubs,
        strict_padding: policy.stub_sections_and_padding,
        unwind_row_interiors: policy.elf_unwind_row_interiors
            && isa == InstructionSet::X86
            && image.info.format == "elf",
        interior_prologues: 0,
        interior_rows: BTreeMap::new(),
        plt_sections: Vec::new(),
        macho_unwind_rows: policy.macho_unwind_rows(),
        arm32_elf_core: policy.arm32_elf_core,
        arm32_literal_pools: policy.arm32_literal_pools
            && image.info.format == "raw_firmware"
            && isa.arm_mode().is_some(),
        arm32_branches: Vec::new(),
        arm32_after_call: BTreeSet::new(),
    };
    if state.unwind_row_interiors {
        state.plt_sections = image
            .elf_stub_sections()
            .unwrap_or_default()
            .iter()
            .map(|section| section.address..section.address.saturating_add(section.size))
            .collect();
    }
    let entry = image
        .native_entry()
        .filter(|entry| state.is_code_address(*entry));
    let entry = entry.filter(|entry| {
        if isa.arm_mode().is_none() && !isa.is_aligned(*entry) {
            state
                .warnings
                .insert("image entry is not aligned to an AArch64 instruction boundary");
            return false;
        }
        true
    });
    if let Some(entry) = entry {
        state.candidate(
            entry,
            CandidateConfidence::ImageEntry,
            CandidateEvidence::ImageEntry,
        );
        if let Some(row) = image.ppu_entry_descriptor() {
            state.candidate(entry, CandidateConfidence::ImageEntry, ppu_evidence(row));
        }
    }
    // Exception vectors of a raw 68000-family image, and the addresses its
    // user named: entries the processor (or the user) starts execution at.
    for &address in image.vector_entries() {
        if isa.is_aligned(address) && state.is_code_address(address) {
            state.candidate(
                address,
                CandidateConfidence::ImageEntry,
                CandidateEvidence::ImageEntry,
            );
        }
    }
    if macho.is_none() {
        match image.function_symbols(limits.max_candidates) {
            Ok(symbols) => {
                discovery.warnings.extend(symbols.go_warning);
                if let Some(go) = &symbols.go_functions {
                    state.add_go_functions(go, &mut discovery.warnings);
                }
                if symbols.truncated {
                    state.warnings.insert("ELF symbol discovery limit reached");
                }
                if symbols.invalid_extent {
                    state
                        .warnings
                        .insert("ELF function symbol extends outside executable section bytes");
                }
                for symbol in symbols.entries.into_values() {
                    state.candidate(
                        symbol.address,
                        CandidateConfidence::SymbolTable,
                        CandidateEvidence::ElfSymbol {
                            declared_size: symbol.size,
                            dynamic: symbol.dynamic,
                        },
                    );
                    if let Some(candidate) = state.candidates.get_mut(&symbol.address)
                        && symbol.name.is_some()
                    {
                        candidate.name = symbol.name;
                    }
                }
            }
            Err(error) => discovery
                .warnings
                .push(format!("ELF symbol table skipped: {error:#}")),
        }
    }
    if matches!(isa, InstructionSet::Cell(crate::cell_decode::CellIsa::Ppu)) {
        match image.ps3_ppu_page(0, limits.max_candidates) {
            Ok(Some(page)) => {
                if page.next_offset.is_some() {
                    discovery
                        .limits_reached
                        .push(DiscoveryLimitReached::MetadataRows);
                }
                for row in page
                    .descriptors
                    .iter()
                    .filter(|row| row.code_file_offset.is_some())
                {
                    state.candidate(
                        u64::from(row.code_address),
                        CandidateConfidence::RuntimeTable,
                        ppu_evidence(row),
                    );
                }
            }
            Ok(None) => {}
            Err(error) => discovery
                .warnings
                .push(format!("PPU descriptor discovery skipped: {error:#}")),
        }
    }
    match image.unwind_function_starts() {
        Ok(starts) => {
            for address in starts {
                state.candidate(
                    address,
                    CandidateConfidence::UnwindTable,
                    CandidateEvidence::UnwindTable,
                );
            }
        }
        Err(error) => discovery
            .warnings
            .push(format!("ELF unwind index skipped: {error:#}")),
    }
    if policy.r5900_frames && isa == InstructionSet::R5900 {
        match image.r5900_frame_starts() {
            Ok(rows) => {
                for frame in rows {
                    state.candidate(
                        frame.start,
                        CandidateConfidence::UnwindTable,
                        CandidateEvidence::R5900Frame {
                            declared_size: frame.end - frame.start,
                            witness: Box::new(R5900FrameEvidence {
                                fde_file_offset: frame.fde_file_offset,
                                cie_file_offset: frame.cie_file_offset,
                                pointer_range_bytes: frame.pointer_range_bytes,
                            }),
                        },
                    );
                }
            }
            Err(error) => discovery
                .warnings
                .push(format!("R5900 .eh_frame discovery skipped: {error:#}")),
        }
    }
    let runtime_starts = if let Some(ordered) = policy.fileset_starts.take() {
        discovery.warnings.push(ordered.warning);
        Ok(Some(ordered.starts))
    } else if policy.pe_tolerant_runtime_table {
        image.runtime_function_starts_tolerant(limits.max_candidates)
    } else if policy.pe_any_size_runtime_table {
        image.runtime_function_starts_any_size(limits.max_candidates)
    } else {
        image.runtime_function_starts(limits.max_candidates)
    };
    match runtime_starts {
        Ok(Some(starts)) => {
            if starts.truncated {
                state
                    .warnings
                    .insert("runtime function discovery limit reached");
            }
            if starts.skipped_empty + starts.skipped_shared_start != 0 {
                discovery.warnings.push(format!(
                    concat!(
                        "runtime function table rows not seeded: {} empty or reversed, ",
                        "{} sharing a start with one"
                    ),
                    starts.skipped_empty, starts.skipped_shared_start
                ));
            }
            for start in starts.entries {
                let evidence = match starts.source {
                    RuntimeStartSource::MachOFunctionStarts => {
                        CandidateEvidence::MachoFunctionStarts
                    }
                    RuntimeStartSource::PeExceptionDirectory => {
                        CandidateEvidence::PeExceptionDirectory {
                            declared_size: start.size,
                            fragment: start.fragment,
                        }
                    }
                };
                let confidence = if start.fragment {
                    CandidateConfidence::Inferred
                } else {
                    CandidateConfidence::RuntimeTable
                };
                state.candidate(start.address, confidence, evidence);
            }
        }
        Ok(None) => {}
        Err(error) => discovery
            .warnings
            .push(format!("runtime function table skipped: {error:#}")),
    }
    if macho.is_some() {
        for &(address, row) in image.macho_symbol_stubs() {
            if state.is_code_address(address) {
                state.candidate(
                    address,
                    CandidateConfidence::RuntimeTable,
                    CandidateEvidence::MachoSymbolStub {
                        indirect_symbol_file_offset: row,
                    },
                );
            }
        }
    }
    if let Some(metadata) = macho {
        let symbols = metadata.symbols;
        discovery.warnings.extend(symbols.go_warning);
        if let Some(go) = &symbols.go_functions {
            state.add_go_functions(go, &mut discovery.warnings);
        }
        if symbols.truncated {
            state
                .warnings
                .insert("Mach-O symbol discovery limit reached");
        }
        if symbols.invalid_extent {
            state
                .warnings
                .insert("Mach-O function symbol lies outside file-backed code");
        }
        for symbol in symbols.entries.into_values() {
            state.candidate(
                symbol.address,
                CandidateConfidence::Inferred,
                CandidateEvidence::MachoSymbol {
                    external: symbol.dynamic,
                },
            );
            if let Some(candidate) = state.candidates.get_mut(&symbol.address)
                && symbol.name.is_some()
            {
                candidate.name = symbol.name;
            }
        }
    }
    if policy.macho_metadata_starts && image.info.format == "macho" {
        match crate::macho_meta_query::read_image(image) {
            Ok(Some(metadata)) => {
                for (address, name, named_by) in metadata.named_functions() {
                    if !state.is_code_address(address) {
                        continue;
                    }
                    state.candidate(
                        address,
                        CandidateConfidence::RuntimeTable,
                        match named_by {
                            crate::macho_meta_query::NamedBy::Objc => {
                                CandidateEvidence::MachoObjcMetadata
                            }
                            crate::macho_meta_query::NamedBy::Swift => {
                                CandidateEvidence::MachoSwiftMetadata
                            }
                        },
                    );
                    // A symbol table name of the same start keeps precedence.
                    if let Some(candidate) = state.candidates.get_mut(&address)
                        && candidate.name.is_none()
                    {
                        candidate.name = Some(name);
                    }
                }
            }
            Ok(None) => {}
            Err(error) => discovery
                .warnings
                .push(format!("Mach-O runtime metadata starts skipped: {error}")),
        }
    }
    if policy.macho_unwind_starts && image.info.format == "macho" {
        match image.macho_unwind_function_starts(policy.macho_unwind_rows()) {
            Ok(starts) => {
                for address in starts {
                    if state.is_code_address(address) {
                        state.candidate(
                            address,
                            CandidateConfidence::UnwindTable,
                            CandidateEvidence::UnwindTable,
                        );
                    }
                }
            }
            Err(error) => discovery
                .warnings
                .push(format!("Mach-O compact unwind starts skipped: {error:#}")),
        }
    }
    if image.info.format == "pe" {
        match image.pe_discovery_exports(limits.max_candidates) {
            Ok((base, exports)) => {
                if exports.next_offset.is_some() {
                    state.warnings.insert("PE export discovery limit reached");
                }
                discovery.warnings.extend(exports.diagnostic);
                for export in exports.records {
                    let Some(address) = base.checked_add(u64::from(export.target_rva)) else {
                        continue;
                    };
                    state.candidate(
                        address,
                        CandidateConfidence::SymbolTable,
                        CandidateEvidence::PeExport {
                            ordinal: export.ordinal,
                            address_table_file_offset: export.address_table_file_offset,
                        },
                    );
                    if let Some(candidate) = state.candidates.get_mut(&address)
                        && candidate.name.is_none()
                    {
                        candidate.name = export.name.map(|name| name.text);
                    }
                }
            }
            Err(error) => discovery
                .warnings
                .push(format!("PE export discovery skipped: {error:#}")),
        }
        let guard_functions = if policy.pe_bounded_guard_config {
            image.pe_guard_cf_functions_bounded(limits.max_candidates)
        } else {
            image.pe_guard_cf_functions(limits.max_candidates)
        };
        match guard_functions {
            Ok((entries, truncated)) => {
                if truncated {
                    state
                        .warnings
                        .insert("PE control-flow guard table discovery limit reached");
                }
                for (address, table_entry_file_offset) in entries {
                    state.candidate(
                        address,
                        CandidateConfidence::RuntimeTable,
                        CandidateEvidence::PeControlFlowGuard {
                            table_entry_file_offset,
                        },
                    );
                }
            }
            Err(error) => discovery.warnings.push(format!(
                "PE control-flow guard table discovery skipped: {error:#}"
            )),
        }
        if let Some(go) = pe_go {
            state.add_go_functions(go, &mut discovery.warnings);
        }
    }
    match image.elf_lifecycle_starts() {
        Ok(starts) => {
            for start in starts.entries {
                state.candidate(
                    start.address,
                    CandidateConfidence::RuntimeTable,
                    CandidateEvidence::ElfLifecycle {
                        entry: start.kind,
                        slot: start.slot,
                        relative_relocation: start.relative_relocation,
                    },
                );
            }
            discovery.warnings.extend(starts.warnings);
        }
        Err(error) => discovery
            .warnings
            .push(format!("ELF lifecycle metadata skipped: {error:#}")),
    }
    let mut orbis_plt = false;
    if policy.elf_plt && isa == InstructionSet::X86 && !overlaps {
        match elf_plt::discover(image) {
            Ok(Some(plt)) => {
                orbis_plt = true;
                if plt.unverified_slots {
                    state
                        .warnings
                        .insert("ELF PLT entries lack matching bytes or relocations");
                }
                for seed in plt.seeds {
                    state.candidate(seed.address, CandidateConfidence::Inferred, seed.evidence);
                    if let Some(candidate) = state.candidates.get_mut(&seed.address)
                        && candidate.name.is_none()
                    {
                        candidate.name = seed.name;
                    }
                }
            }
            Ok(None) => {}
            Err(error) => discovery
                .warnings
                .push(format!("ELF PLT discovery skipped: {error:#}")),
        }
    }
    if policy.stub_sections_and_padding
        && isa == InstructionSet::X86
        && image.info.format == "elf"
        && !overlaps
        && !orbis_plt
    {
        match elf_plt::import_stubs(image) {
            Ok(seeds) => {
                for seed in seeds {
                    state.candidate(seed.address, CandidateConfidence::Inferred, seed.evidence);
                    if let Some(candidate) = state.candidates.get_mut(&seed.address)
                        && candidate.name.is_none()
                    {
                        candidate.name = seed.name;
                    }
                }
            }
            Err(error) => discovery
                .warnings
                .push(format!("ELF PLT import stub discovery skipped: {error:#}")),
        }
    }
    // v134 discovery of an ARM32 ELF: interworking code pointers in
    // relocated words seed the functions reached only through tables, and
    // an A32 exception vector table at the entry point the handlers its
    // `LDR PC` vectors load.
    if policy.arm32_elf_core && isa.arm_mode().is_some() && image.info.format == "elf" {
        for (address, mode, slot) in image.arm32_relocated_pointer_starts() {
            if state.is_code_address(address) {
                state.inferred_arm_candidate(
                    address,
                    mode,
                    CandidateEvidence::DataPointer { slot },
                );
            }
        }
        if let Some(entry) = entry {
            state.seed_arm32_vector_table(entry);
        }
    }
    // A bare Cortex-M image is driven through ARM vector tables: arrays of
    // Thumb handler pointers whose first word is the initial stack pointer in
    // SRAM and whose second is the reset handler. An image may stack several
    // tables relocated through VTOR: a Nordic BLE dump holds an MBR, a
    // SoftDevice and the application, each reached only through its own. Seed
    // every table found in a readable segment (sweep v192).
    let raw_thumb_tables = policy.arm32_raw_tables
        && image.info.format == "raw_firmware"
        && image.info.architecture == "arm"
        && image.arm32_entry_mode() == Some(ArmMode::Thumb);
    if raw_thumb_tables {
        state.seed_cortex_m_vector_tables();
        state.seed_arm32_pointer_tables();
    }
    // The user's starts, after every seed the image gives: callers
    // validated each one against the image (crate::function_definitions);
    // one this image does not decode is dropped here with a warning, as
    // other seeds are.
    for start in &policy.user_starts {
        if !image.is_executable_address(start.address) {
            state
                .warnings
                .insert("a user-defined function start is not executable");
            continue;
        }
        let isa = match (state.isa.arm_mode(), start.arm_mode) {
            (Some(_), Some(mode)) => InstructionSet::Arm32(mode),
            (Some(_), None) => continue,
            _ => state.isa,
        };
        state.candidate_in_mode(
            start.address,
            CandidateConfidence::User,
            CandidateEvidence::UserDefinition,
            isa,
        );
    }
    if state.candidates.is_empty() {
        state
            .warnings
            .insert("image has no supported executable entry or function metadata seed");
    }
    state.traverse();

    if bounded_macho {
        let seed_ranges = if scope == Some(DiscoveryScope::MachoInstructionSections) {
            &section_ranges
        } else {
            &ranges
        };
        for range in seed_ranges {
            // Inline data can divide a code section into multiple read ranges.
            // Seed the section once and let branches reach its later code.
            if state
                .candidates
                .range(range.start..range.end)
                .next()
                .is_none()
                && state.decoded.next_start(range.start..range.end).is_none()
                && let Some(code) =
                    ranges.get(ranges.partition_point(|code| code.end <= range.start))
                && code.start < range.end
            {
                state.candidate(
                    range.start.max(code.start),
                    CandidateConfidence::Speculative,
                    CandidateEvidence::ExecutableRangeStart,
                );
            }
        }
        state.traverse();
    } else if entry.is_none()
        && (image.fileset_header_range().is_none() || state.candidates.is_empty())
    {
        for range in &ranges {
            if !state.decoded.is_start(range.start) {
                state.candidate(
                    range.start,
                    CandidateConfidence::Speculative,
                    CandidateEvidence::ExecutableRangeStart,
                );
            }
        }
    }

    if limits.max_scan_bytes > 0
        && image.info.format == "pe"
        && matches!(isa, InstructionSet::X86 | InstructionSet::Aarch64)
        && !overlaps
    {
        state.scan_data_pointers();
        state.traverse();
        if isa == InstructionSet::X86 {
            state.seed_code_references();
            state.traverse();
        }
    }
    if limits.max_scan_bytes > 0
        && image.info.format == "elf"
        && isa == InstructionSet::Power(crate::power::Variant::Ppc32)
        && !overlaps
    {
        state.seed_ppc32_data_pointers();
        state.traverse();
    }
    if limits.max_scan_bytes > 0 && isa.arm_mode().is_none() {
        if overlaps {
            state
                .warnings
                .insert("gap scan skipped for overlapping executable mappings");
        } else {
            let plt_got = if isa == InstructionSet::X86 {
                match image.plt_got() {
                    Ok(got) => got,
                    Err(error) => {
                        discovery
                            .warnings
                            .push(format!("ELF PLT metadata skipped: {error:#}"));
                        None
                    }
                }
            } else {
                None
            };
            let gaps = unexplored(&ranges, &state.decoded);
            discovery.scanned_bytes = state.scan(&gaps, plt_got);
            if state.interior_prologues != 0 {
                // Name the rows: the code at these addresses is decoded,
                // and is in a function's text only where the analysis of
                // the row's function reaches it.
                let mut rows: Vec<(u64, usize)> = std::mem::take(&mut state.interior_rows)
                    .into_iter()
                    .collect();
                rows.sort_unstable_by_key(|&(start, count)| (std::cmp::Reverse(count), start));
                let listed: usize = rows.iter().take(8).map(|row| row.1).sum();
                let mut places = rows
                    .iter()
                    .take(8)
                    .map(|(start, count)| format!("{count} in the row at 0x{start:x}"))
                    .collect::<Vec<_>>()
                    .join(", ");
                if listed < state.interior_prologues {
                    places.push_str(&format!(
                        ", and {} in other rows",
                        state.interior_prologues - listed
                    ));
                }
                discovery.warnings.push(format!(
                    concat!(
                        "{} prologue patterns inside ELF unwind rows that start elsewhere ",
                        "were not taken as function starts ({})"
                    ),
                    state.interior_prologues, places
                ));
            }
        }
    }
    state.traverse();
    // A raw Cortex-M image reaches some functions only through a computed call,
    // in neither a table nor a pool. Scan the gaps left after the walk for a
    // Thumb prologue that decodes cleanly to a return, and re-walk: each new
    // function closes further gaps.
    if raw_thumb_tables && limits.max_scan_bytes > 0 && !overlaps {
        for _ in 0..4 {
            let gaps = unexplored(&ranges, &state.decoded);
            let budget = limits
                .max_scan_bytes
                .saturating_sub(discovery.scanned_bytes);
            let (added, scanned) = state.seed_arm32_prologue_scan(&gaps, budget);
            discovery.scanned_bytes += scanned;
            if scanned >= budget {
                discovery
                    .limits_reached
                    .push(DiscoveryLimitReached::GapScanBytes);
                discovery
                    .warnings
                    .push("Thumb prologue scan reached its byte scan limit".to_owned());
            }
            if !added {
                break;
            }
            state.traverse();
            if scanned >= budget {
                break;
            }
        }
    }
    if limits.max_scan_bytes > 0
        && image.info.format == "pe"
        && isa == InstructionSet::X86
        && !overlaps
    {
        state.seed_tail_jumps();
        state.traverse();
    }
    // v134 discovery of an ARM32 ELF: a direct branch that leaves the
    // function it lies in starts a function at its target, in its own mode.
    if policy.arm32_elf_core && isa.arm_mode().is_some() && image.info.format == "elf" {
        state.seed_arm32_crossing_branches();
        state.traverse();
    }

    // Code that only a jump table or another unresolved transfer reaches is
    // still undecoded here. ELF and Mach-O toolchains keep data out of
    // x86-64 and AArch64 text, so a gap that decodes cleanly is taken as
    // code. PE text can hold dispatch tables and is left alone.
    if limits.max_scan_bytes > 0
        && !overlaps
        && matches!(image.info.format.as_str(), "elf" | "macho")
        && matches!(isa, InstructionSet::X86 | InstructionSet::Aarch64)
    {
        for _ in 0..4 {
            let gaps = unexplored(&ranges, &state.decoded);
            if !state.seed_unreached_code(&gaps) {
                break;
            }
            state.traverse();
        }
    }

    if policy.xbe_exports && image.info.format == crate::xbe::FORMAT {
        match image.xbe_exports() {
            Ok(Some(table)) => {
                discovery.warnings.extend(table.reason);
                if table.truncated {
                    discovery
                        .limits_reached
                        .push(DiscoveryLimitReached::MetadataRows);
                }
                // Keep the original traversal, then add validated export seeds.
                // This preserves the original instruction boundaries and candidate
                // population when a new export overlaps a prior inferred path.
                for export in &table.entries {
                    let (evidence, name) = xbe_export_evidence(export);
                    state.candidate(export.address, CandidateConfidence::SymbolTable, evidence);
                    if let Some(candidate) = state.candidates.get_mut(&export.address)
                        && candidate.name.is_none()
                    {
                        candidate.name = name.map(str::to_owned);
                    }
                }
                state.traverse();
            }
            Ok(None) => {}
            Err(error) => discovery
                .warnings
                .push(format!("XBE export table skipped: {error:#}")),
        }
    }

    if !state.thumb_it_slots.is_empty() {
        let before = state.candidates.len();
        state
            .candidates
            .retain(|address, _| !state.thumb_it_slots.contains(address));
        if state.candidates.len() != before {
            state
                .warnings
                .insert("function candidates entered a Thumb IT slot");
        }
    }
    if scope == Some(DiscoveryScope::MachoInstructionSections)
        && isa == InstructionSet::Aarch64
        && image.info.format == "macho"
        && !overlaps
        && limits.max_scan_bytes > 0
    {
        let remaining = limits
            .max_scan_bytes
            .saturating_sub(discovery.scanned_bytes);
        let screened = macho_inline_data::screen(&state, &ranges, remaining);
        discovery.scanned_bytes += screened.scanned_bytes;
        if screened.hit_scan_limit {
            discovery
                .limits_reached
                .push(DiscoveryLimitReached::GapScanBytes);
            discovery
                .warnings
                .push("Mach-O inline data screening reached its byte scan limit".to_owned());
        }
        if screened.hit_entry_limit {
            discovery
                .limits_reached
                .push(DiscoveryLimitReached::MetadataRows);
            discovery
                .warnings
                .push("Mach-O inline data evidence limit reached".to_owned());
        }
        if screened.hit_slot_limit {
            discovery
                .limits_reached
                .push(DiscoveryLimitReached::DecodeAttempts);
            discovery
                .warnings
                .push("Mach-O relative dispatch slot check limit reached".to_owned());
        }
        if screened.read_failed {
            discovery
                .warnings
                .push("Mach-O inline data screening could not read all code evidence".to_owned());
        }
        for record in &screened.entries {
            state.candidates.remove(&record.address);
        }
        discovery.inferred_macho_data = screened.entries;
    }
    state.seed_objc_tail_stubs(&discovery.inferred_macho_data);
    // Finish the entire v134 walk, including its IT conflict handling,
    // before spending any budget on speculative starts. Preserve even
    // entries for which the ordinary walk could establish no extent.
    let retained = (policy.arm32_thumb_calls
        && policy.arm32_elf_core
        && image.is_arm32_elf()
        && !overlaps
        && limits.max_scan_bytes > 0)
        .then(|| {
            let mut retained = AddressBits::new(0..0);
            attribute_rows(
                state.candidates.values_mut(),
                &ranges,
                &state.decoded,
                |address| {
                    retained.insert(address);
                    true
                },
            );
            state.seed_thumb_calls(&mut discovery, &policy.user_starts);
            retained
        });
    discovery.unexplored_ranges = unexplored(&ranges, &state.decoded);
    discovery.decoded_instructions = state.decoded.len();
    discovery.decoded_bytes = state.decoded.bytes;
    discovery.candidates = state.candidates.into_values().collect();
    if let Some(retained) = retained {
        attribute_rows(
            discovery.candidates.iter_mut(),
            &ranges,
            &state.decoded,
            |address| !retained.contains(address),
        );
    } else {
        attribute_extents(&mut discovery.candidates, &ranges, &state.decoded);
    }
    if let Some(hybrid) = hybrid {
        hybrid_code::discover_x64(image, hybrid, &x64_ranges, state.executable, &mut discovery);
    }
    for warning in &state.warnings {
        let limit = match *warning {
            "candidate limit reached" | "candidate limit reached during executable gap scan" => {
                DiscoveryLimitReached::Candidates
            }
            "instruction decode limit reached" => DiscoveryLimitReached::DecodeAttempts,
            "decode read budget reached" => DiscoveryLimitReached::DecodeReadBytes,
            "executable gap scan limit reached" | "data pointer scan limit reached" => {
                DiscoveryLimitReached::GapScanBytes
            }
            "ELF symbol discovery limit reached"
            | "runtime function discovery limit reached"
            | "Mach-O symbol discovery limit reached"
            | "Mach-O Objective-C tail branch evidence limit reached"
            | "PE export discovery limit reached" => DiscoveryLimitReached::MetadataRows,
            _ => continue,
        };
        if !discovery.limits_reached.contains(&limit) {
            discovery.limits_reached.push(limit);
        }
    }
    discovery.limits_reached.sort_unstable();
    discovery
        .warnings
        .extend(state.warnings.into_iter().map(str::to_owned));
    if discovery.unexplored_ranges.is_empty() && discovery.warnings.is_empty() {
        discovery.status = DiscoveryStatus::Complete;
    }
    (discovery, state.decoded)
}

fn xbe_export_evidence(export: &crate::xbe::XbeExport) -> (CandidateEvidence, Option<&str>) {
    let name = export
        .names
        .iter()
        .min_by(|a, b| (a.name.len(), &a.name).cmp(&(b.name.len(), &b.name)));
    (
        CandidateEvidence::XbeExport {
            witness: Box::new(XbeExportEvidence {
                ordinal: export.ordinal,
                target_rva: export.target_rva,
                address_file_offset: export.address_file_offset,
                target_file_offset: export.target_file_offset,
                name: name.map(|name| XbeExportNameEvidence {
                    file_offset: name.file_offset,
                    pointer_file_offset: name.pointer_file_offset,
                    ordinal_file_offset: name.ordinal_file_offset,
                }),
            }),
        },
        name.map(|name| name.name.as_str()),
    )
}

/// Attribute to every candidate the contiguous range that starts at its
/// entry. A declared end is taken from the image's own tables; without one
/// the range ends at the next entry, less trailing bytes nothing decoded.
fn attribute_extents(
    candidates: &mut [FunctionCandidate],
    ranges: &[ExecutableRange],
    decoded: &DecodedSet,
) {
    attribute_rows(candidates.iter_mut(), ranges, decoded, |_| true);
}

/// Both the ordinary inventory and v197's earlier walk use the same
/// neighbors. A retained entry still bounds its neighbors when skipped.
fn attribute_rows<'a>(
    candidates: impl DoubleEndedIterator<Item = &'a mut FunctionCandidate>,
    ranges: &[ExecutableRange],
    decoded: &DecodedSet,
    mut include: impl FnMut(u64) -> bool,
) {
    let table_backed = |candidate: &FunctionCandidate| {
        candidate.evidence.iter().any(|evidence| {
            matches!(
                evidence,
                CandidateEvidence::UnwindTable
                    | CandidateEvidence::ElfSymbol { .. }
                    | CandidateEvidence::MachoFunctionStarts
                    | CandidateEvidence::MachoSymbol { .. }
                    | CandidateEvidence::GoRuntimeFunction { .. }
                    | CandidateEvidence::PeExceptionDirectory { .. }
                    | CandidateEvidence::PeExport { .. }
                    | CandidateEvidence::XbeExport { .. }
                    | CandidateEvidence::PeControlFlowGuard { .. }
            )
        })
    };
    let mut next = None;
    let mut next_table = u64::MAX;
    for candidate in candidates.rev() {
        if include(candidate.address) {
            attribute_extent(candidate, next, next_table, ranges, decoded);
        }
        next = Some(candidate.address);
        if table_backed(candidate) {
            next_table = candidate.address;
        }
    }
}

fn attribute_extent(
    candidate: &mut FunctionCandidate,
    next: Option<u64>,
    next_table_entry: u64,
    ranges: &[ExecutableRange],
    decoded: &DecodedSet,
) {
    use crate::analysis::BoundaryConfidence;
    let address = candidate.address;
    let range_end = ranges
        .get(ranges.partition_point(|range| range.end <= address))
        .filter(|range| range.start <= address)
        .map(|range| range.end);
    let Some(range_end) = range_end else {
        return;
    };
    let next_entry = next.map_or(range_end, |next| next.min(range_end));
    let declared = candidate.evidence.iter().find_map(|evidence| {
        let (size, source) = match *evidence {
            CandidateEvidence::R5900Frame { declared_size, .. } => {
                (declared_size, ExtentSource::UnwindRange)
            }
            CandidateEvidence::PeExceptionDirectory {
                declared_size: Some(size),
                ..
            } => (size, ExtentSource::UnwindRange),
            CandidateEvidence::GoRuntimeFunction { declared_size, .. } => {
                (declared_size, ExtentSource::GoTableSpan)
            }
            CandidateEvidence::ElfSymbol {
                declared_size: Some(size),
                ..
            } => (size, ExtentSource::SymbolSize),
            _ => return None,
        };
        let end = address.checked_add(size)?;
        (size != 0 && end <= range_end).then_some((end, source))
    });
    candidate.extent = if let Some((end, source)) = declared {
        Some(FunctionExtent {
            end,
            confidence: if next_table_entry >= end {
                BoundaryConfidence::Verified
            } else {
                BoundaryConfidence::Inferred
            },
            source,
        })
    } else if !decoded.is_start(address) {
        None
    } else if let Some(end) = decoded
        .covered_end(address, next_entry)
        .filter(|_| next.is_some() && next_entry < range_end)
    {
        Some(FunctionExtent {
            end,
            confidence: BoundaryConfidence::Inferred,
            source: ExtentSource::NextFunctionStart,
        })
    } else {
        // No later entry bounds this one. Only the bytes decoded
        // contiguously from the entry are attributed to it.
        Some(FunctionExtent {
            end: decoded.covered.next_absent(address..next_entry),
            confidence: BoundaryConfidence::Unknown,
            source: ExtentSource::DecodedRun,
        })
    };
}

fn ppu_evidence(row: &crate::image::PpuDescriptor) -> CandidateEvidence {
    CandidateEvidence::PpuDescriptor {
        witness: Box::new(PpuDescriptorEvidence {
            descriptor_address: row.address,
            descriptor_file_offset: row.file_offset,
            bytes: row.bytes,
        }),
    }
}

struct ObjcTailStubs {
    sections: MachoObjcTailSections,
    /// One reachable direct branch source per possible stub entry.
    sources: BTreeMap<u64, u64>,
}

struct Traversal<'a> {
    image: &'a Image,
    isa: InstructionSet,
    limits: DiscoveryLimits,
    code_ranges: Option<&'a [ExecutableRange]>,
    reuse_window: bool,
    window: Option<(u64, Vec<u8>)>,
    chunks: CodeChunks,
    /// Merged executable ranges, when membership in them is exactly
    /// `Image::is_executable_address`.
    executable: Option<&'a [ExecutableRange]>,
    candidates: BTreeMap<u64, FunctionCandidate>,
    decoded: DecodedSet,
    decoded_end: u64,
    pending: VecDeque<(u64, CandidateConfidence, InstructionSet)>,
    queued: AddressBits,
    thumb_it_slots: BTreeSet<u64>,
    arm_seeds: BTreeMap<u64, FunctionCandidate>,
    attempts: usize,
    decode_read_bytes: usize,
    decode_read_budget: usize,
    warnings: BTreeSet<&'static str>,
    /// Code addresses computed by RIP-relative `lea` instructions of PE
    /// x86-64 code, with the first instruction seen computing each.
    code_references: BTreeMap<u64, u64>,
    /// Direct jump targets of PE x86-64 code, with the jumps reaching each
    /// (at most a few per target).
    jump_references: BTreeMap<u64, Vec<u64>>,
    objc_tail_stubs: Option<ObjcTailStubs>,
    /// Refuse a PE x86-64 padding-aligned start whose bytes are themselves
    /// padding (sweep v125 on, [`DiscoveryPolicy::stub_sections_and_padding`]).
    strict_padding: bool,
    /// [`DiscoveryPolicy::elf_unwind_row_interiors`], for an x86-64 ELF
    /// image.
    unwind_row_interiors: bool,
    /// Prologue patterns left out because an unwind row that starts
    /// elsewhere covers them.
    interior_prologues: usize,
    /// Those patterns by the start of the row that covers them, for the
    /// first [`MAX_INTERIOR_ROWS`] rows.
    interior_rows: BTreeMap<u64, usize>,
    /// The `.plt`, `.plt.sec` and `.plt.got` sections of an x86-64 ELF
    /// image, read when `unwind_row_interiors` is set.
    plt_sections: Vec<std::ops::Range<u64>>,
    /// [`DiscoveryPolicy::macho_unwind_rows`].
    macho_unwind_rows: crate::macho_unwind::RowOrder,
    /// [`DiscoveryPolicy::arm32_elf_core`].
    arm32_elf_core: bool,
    arm32_literal_pools: bool,
    /// v134 discovery of an ARM32 ELF: the direct branches of decoded code,
    /// as (branch, target, mode of the code), in traversal order, for
    /// [`Traversal::seed_arm32_crossing_branches`]. Bounded by the
    /// candidate limit.
    arm32_branches: Vec<(u64, u64, crate::arm32::ArmMode)>,
    /// v134 discovery of an ARM32 ELF: branch targets first queued by a run
    /// after it fell through a call (without a pop of LR since), whose own
    /// runs start the same way. A function seed is taken out.
    arm32_after_call: BTreeSet<u64>,
}

impl Traversal<'_> {
    fn add_go_functions(&mut self, go: &GoImageFunctions, warnings: &mut Vec<String>) {
        let rows = go.table.entries.len().min(self.limits.max_candidates);
        if go.table.truncated || rows < go.table.entries.len() {
            warnings.push(format!(
                "Go runtime table returned {} of {} entries within discovery limits",
                rows, go.table.total,
            ));
        }
        if go.table.invalid_names {
            self.warnings
                .insert("Go runtime function names unavailable or invalid");
        }
        for entry in &go.table.entries[..rows] {
            if go
                .build_id_range
                .as_ref()
                .is_some_and(|range| range.start == entry.address && range.end == entry.end)
            {
                continue;
            }
            let Some(table_entry_file_offset) =
                go.table_file_offset.checked_add(entry.table_offset)
            else {
                self.warnings
                    .insert("Go runtime table file offset overflow");
                continue;
            };
            self.candidate(
                entry.address,
                CandidateConfidence::RuntimeTable,
                CandidateEvidence::GoRuntimeFunction {
                    layout: go.table.layout,
                    table_entry_file_offset,
                    declared_size: entry.end - entry.address,
                },
            );
            if let Some(candidate) = self.candidates.get_mut(&entry.address)
                && candidate.name.is_none()
            {
                candidate.name.clone_from(&entry.name);
            }
        }
    }

    fn code_range_end(&self, address: u64) -> Option<u64> {
        let ranges = self.code_ranges?;
        let index = ranges.partition_point(|range| range.start <= address);
        let range = ranges.get(index.checked_sub(1)?)?;
        (address < range.end).then_some(range.end)
    }

    fn is_code_address(&self, address: u64) -> bool {
        if address >= self.isa.address_space_end() {
            return false;
        }
        if self.code_ranges.is_some() {
            self.code_range_end(address).is_some()
        } else {
            self.is_executable(address)
        }
    }

    fn is_executable(&self, address: u64) -> bool {
        match self.executable {
            Some(ranges) => ranges
                .get(ranges.partition_point(|range| range.end <= address))
                .is_some_and(|range| range.start <= address),
            None => self.image.is_executable_address(address),
        }
    }

    fn enqueue(&mut self, address: u64, confidence: CandidateConfidence, isa: InstructionSet) {
        if self.queued.insert(address) {
            self.pending.push_back((address, confidence, isa));
        }
    }

    fn candidate(
        &mut self,
        address: u64,
        confidence: CandidateConfidence,
        evidence: CandidateEvidence,
    ) {
        let isa = if self.isa.arm_mode().is_some() {
            let Some(mode) = observed_arm_mode_with(self.image, address, self.arm32_elf_core)
            else {
                self.warnings
                    .insert("ARM32 function seed lacks a verified code mode");
                return;
            };
            InstructionSet::Arm32(mode)
        } else {
            self.isa
        };
        self.candidate_in_mode(address, confidence, evidence, isa);
    }

    fn candidate_in_mode(
        &mut self,
        address: u64,
        confidence: CandidateConfidence,
        evidence: CandidateEvidence,
        isa: InstructionSet,
    ) {
        if address >= isa.address_space_end()
            || (self.code_ranges.is_some() && self.code_range_end(address).is_none())
        {
            return;
        }
        if !isa.is_aligned(address) {
            self.warnings.insert(if isa.arm_mode().is_some() {
                "ARM32 function seed is not aligned to its instruction mode"
            } else {
                "function seed is not aligned to an AArch64 instruction boundary"
            });
            return;
        }
        if let Some(candidate) = self.candidates.get_mut(&address) {
            if candidate.arm_mode != isa.arm_mode() {
                self.warnings
                    .insert("ARM32 function mode evidence conflicts");
                return;
            }
            candidate.confidence = candidate.confidence.max(confidence);
            if !candidate.evidence.iter().any(|previous| {
                std::mem::discriminant(previous) == std::mem::discriminant(&evidence)
            }) {
                // One more, not the next power of two: a candidate has one
                // evidence per kind at most, and most have one or two.
                candidate.evidence.reserve_exact(1);
                candidate.evidence.push(evidence);
            }
            return;
        }
        if self.candidates.len() == self.limits.max_candidates {
            self.warnings.insert("candidate limit reached");
            return;
        }
        self.candidates.insert(
            address,
            FunctionCandidate {
                address,
                arm_mode: isa.arm_mode(),
                code_architecture: None,
                name: None,
                confidence,
                evidence: vec![evidence],
                extent: None,
            },
        );
        // A function seed's own run, if it has not run yet, starts clean.
        self.arm32_after_call.remove(&address);
        self.enqueue(address, confidence, isa);
    }

    fn traverse(&mut self) {
        if self.isa.arm_mode().is_some() {
            // Work remaining between traversal passes consists of image
            // metadata and fallback range seeds, never queued branch targets.
            for &(address, _, _) in &self.pending {
                if let Some(candidate) = self.candidates.get(&address) {
                    self.arm_seeds.insert(address, candidate.clone());
                }
            }
        }
        // Each replay copies every seed again, for as little as one decoded
        // instruction (P2-L4). The copies are bounded in total; past the
        // bound the walk stops where it is and the result is partial.
        const MAX_REPLAYED_SEEDS: usize = 1 << 26;
        let mut replayed = 0_usize;
        while let Some(address) = self.traverse_pending() {
            self.warnings.insert("conflicting Thumb IT context");
            replayed = replayed.saturating_add(self.arm_seeds.len());
            if replayed > MAX_REPLAYED_SEEDS {
                self.warnings.insert("Thumb IT replay limit reached");
                return;
            }
            self.thumb_it_slots.insert(address);
            // An earlier walk decoded this entry without its governing IT.
            // Replay from image seeds so its decoded coverage, inferred
            // candidates, and inherited confidence cannot feed future walks.
            // Keep the original read and instruction budgets across replays.
            self.decoded.clear();
            self.decoded_end = 0;
            self.arm32_branches.clear();
            self.arm32_after_call.clear();
            self.pending.clear();
            self.queued.clear();
            self.candidates.clone_from(&self.arm_seeds);
            for candidate in self.candidates.values() {
                let Some(mode) = candidate.arm_mode else {
                    continue;
                };
                if self.queued.insert(candidate.address) {
                    self.pending.push_back((
                        candidate.address,
                        candidate.confidence,
                        InstructionSet::Arm32(mode),
                    ));
                }
            }
        }
    }

    fn traverse_pending(&mut self) -> Option<u64> {
        while let Some((mut cursor, confidence, isa)) = self.pending.pop_front() {
            let code_end = self.code_range_end(cursor);
            let mut lifecycle_landing_pad: Option<u64> = None;
            let mut thumb_it = ThumbItState::default();
            let mut previous = None;
            // The previous instruction of this run popped LR (and not the
            // PC) from the stack outside an IT block: v134 ARM32 ELF
            // discovery reads a direct branch after it as a tail call.
            let mut restored_link = false;
            let arm32_tail_calls =
                self.arm32_elf_core && isa.arm_mode().is_some() && self.image.info.format == "elf";
            // v134 ARM32 ELF discovery: this run fell through a call (or
            // starts where a run that had did branch to) and has not
            // popped LR since. A call may not return, and the bytes after
            // it may be a literal pool or another function, so its direct
            // branches are not recorded as branch-start evidence
            // (`Traversal::seed_arm32_crossing_branches`).
            let mut after_call = arm32_tail_calls && self.arm32_after_call.contains(&cursor);
            loop {
                let in_slot = thumb_it.slot_at(cursor).is_some();
                if isa == InstructionSet::Arm32(crate::arm32::ArmMode::Thumb)
                    && !in_slot
                    && self.thumb_it_slots.contains(&cursor)
                {
                    self.warnings.insert("control flow enters a Thumb IT slot");
                    break;
                }
                let may_overlap = cursor < self.decoded_end;
                if may_overlap && self.decoded.is_start(cursor) {
                    if in_slot
                        && !self.thumb_it_slots.contains(&cursor)
                        && self.image.arm32_location(cursor).is_none_or(|location| {
                            location == ArmLocation::Code(crate::arm32::ArmMode::Thumb)
                        })
                    {
                        return Some(cursor);
                    }
                    break;
                }
                if self.decode_read_bytes >= self.decode_read_budget {
                    self.warnings.insert("decode read budget reached");
                    self.pending.clear();
                    return None;
                }
                if self.attempts == self.limits.max_instructions {
                    self.warnings.insert("instruction decode limit reached");
                    self.pending.clear();
                    return None;
                }
                self.attempts += 1;
                if may_overlap && self.decoded.is_interior(cursor) {
                    self.warnings
                        .insert("control flow enters a previously decoded instruction");
                    break;
                }
                if cursor >= self.isa.address_space_end() || !self.is_executable(cursor) {
                    self.warnings
                        .insert("control flow reaches bytes outside executable mappings");
                    break;
                }
                let mut read_end = code_end;
                if let Some(mode) = isa.arm_mode() {
                    if self
                        .image
                        .arm32_location(cursor)
                        .is_some_and(|kind| kind != ArmLocation::Code(mode))
                    {
                        self.warnings
                            .insert("ARM32 control flow reaches data or changes mode");
                        break;
                    }
                    read_end = match (read_end, self.image.arm32_mode_boundary(cursor)) {
                        (Some(a), Some(b)) => Some(a.min(b)),
                        (a, b) => a.or(b),
                    };
                }
                if in_slot {
                    // A nested, unsupported, or truncated instruction is
                    // still reached in an IT slot.
                    self.thumb_it_slots.insert(cursor);
                }
                let decoded = self.decode(cursor, read_end, isa, &mut thumb_it);
                if in_slot
                    && self.thumb_it_slots.contains(&(cursor + 2))
                    && self.decoded.is_start(cursor + 2)
                {
                    return Some(cursor + 2);
                }
                let Some((instruction, mut flow, literal_pool)) = decoded else {
                    break;
                };
                if isa == InstructionSet::R5900
                    && matches!(flow, FlowControl::Interrupt | FlowControl::Exception)
                    && !self.queued.contains(cursor)
                    && let Some(previous) = previous
                    && self.r5900_setup_may_resume(previous, cursor)
                {
                    self.warnings.insert(
                        "R5900 setup syscall may resume; BIOS control and effects are unresolved",
                    );
                    flow = FlowControl::Next;
                }
                let mut next = instruction.next_ip(cursor);
                let wraps_32_bit = matches!(isa, InstructionSet::X86_32 | InstructionSet::Arm32(_))
                    || isa.is_mips();
                let end = if wraps_32_bit {
                    cursor + instruction.len() as u64
                } else {
                    next
                };
                if end <= cursor || (may_overlap && self.decoded.next_start(cursor..end).is_some())
                {
                    self.warnings
                        .insert("instruction overlaps a previously decoded instruction");
                    break;
                }
                self.decoded.insert(cursor, instruction.len() as u8);
                self.decoded_end = self.decoded_end.max(end);
                if confidence >= CandidateConfidence::Inferred
                    && let Some(pool) = literal_pool
                {
                    self.seed_arm32_literal_pointer(cursor, pool);
                }
                let slot = instruction.has_delay_slot().then_some(next);
                if let Some(slot) = slot {
                    let r5900 = isa == InstructionSet::R5900;
                    if flow == FlowControl::ConditionalBranch && instruction.annuls_delay_slot() {
                        // The not-taken continuation never reads the delay
                        // word. Keep it reachable if the taken slot fails.
                        let fallthrough = match isa {
                            InstructionSet::Sparc(variant) => variant.wrap(slot.wrapping_add(4)),
                            _ => u64::from((slot as u32).wrapping_add(4)),
                        };
                        if self.is_code_address(fallthrough) {
                            self.enqueue(fallthrough, confidence, isa);
                        }
                    }
                    if slot < cursor
                        || !self.is_executable(slot)
                        || (r5900 && read_end.is_some_and(|end| slot >= end))
                        || self.decode_read_bytes >= self.decode_read_budget
                    {
                        self.warnings.insert(if r5900 {
                            "R5900 transfer has an unreadable delay slot"
                        } else if matches!(isa, InstructionSet::Sparc(_)) {
                            "SPARC transfer has an unreadable delay slot"
                        } else {
                            "MIPS-I transfer has an unreadable delay slot"
                        });
                        break;
                    }
                    if self.attempts == self.limits.max_instructions {
                        self.warnings.insert("instruction decode limit reached");
                        self.pending.clear();
                        return None;
                    }
                    self.attempts += 1;
                    let Some((slot_instruction, FlowControl::Next, _)) =
                        self.decode(slot, read_end, isa, &mut thumb_it)
                    else {
                        self.warnings.insert(if r5900 {
                            "R5900 delay slot has unsupported control flow"
                        } else if matches!(isa, InstructionSet::Sparc(_)) {
                            "SPARC delay slot has unsupported control flow"
                        } else {
                            "MIPS-I delay slot has unsupported control flow"
                        });
                        break;
                    };
                    if slot_instruction.has_delay_slot() {
                        self.warnings.insert(if r5900 {
                            "nested R5900 control transfer in delay slot"
                        } else if matches!(isa, InstructionSet::Sparc(_)) {
                            "nested SPARC control transfer in delay slot"
                        } else {
                            "nested MIPS-I control transfer in delay slot"
                        });
                        break;
                    }
                    if !self.decoded.is_start(slot) {
                        self.decoded.insert(slot, slot_instruction.len() as u8);
                        self.decoded_end =
                            self.decoded_end.max(slot + slot_instruction.len() as u64);
                    }
                    next = slot_instruction.next_ip(slot);
                }
                if let DecodedInstruction::X86(x86) = &instruction
                    && x86.code() == iced_x86::Code::Lea_r64_m
                    && x86.is_ip_rel_memory_operand()
                    && self.image.info.format == "pe"
                    && self.code_references.len() < self.limits.max_candidates
                {
                    let target = x86.ip_rel_memory_address();
                    if self.is_code_address(target) {
                        self.code_references.entry(target).or_insert(cursor);
                    }
                }
                if self.isa == InstructionSet::X86
                    && self.image.info.format == "pe"
                    && matches!(
                        flow,
                        FlowControl::ConditionalBranch | FlowControl::UnconditionalBranch
                    )
                    && let Some(target) = instruction.direct_target(cursor)
                    && self.jump_references.len() < self.limits.max_candidates
                {
                    let sources = self.jump_references.entry(target).or_default();
                    if sources.len() < 4 {
                        sources.push(cursor);
                    }
                }
                let direct_target = instruction
                    .direct_target(cursor)
                    .filter(|target| Some(*target) != slot);
                let discovery_flow = if instruction.is_r5900_conditional_call() {
                    FlowControl::Call
                } else {
                    flow
                };
                match discovery_flow {
                    FlowControl::Call => {
                        // An ELFv2 call to a local entry point starts the
                        // function at its global entry (inferred from the
                        // TOC setup right before the target).
                        let direct_target = match isa {
                            InstructionSet::Power(variant) => direct_target.map(|target| {
                                crate::power::call_target(self.image, variant, target)
                            }),
                            _ => direct_target,
                        };
                        if let Some(target) =
                            direct_target.filter(|target| self.is_code_address(*target))
                        {
                            let target_isa = instruction
                                .arm_target_mode()
                                .map_or(isa, InstructionSet::Arm32);
                            if let Some(mode) = target_isa.arm_mode()
                                && (self.image.arm32_location(target) == Some(ArmLocation::Data)
                                    || observed_arm_mode_with(
                                        self.image,
                                        target,
                                        self.arm32_elf_core,
                                    )
                                    .is_some_and(|observed| observed != mode))
                            {
                                self.warnings.insert(
                                    "ARM32 direct call target conflicts with verified code mode",
                                );
                            } else {
                                self.candidate_in_mode(
                                    target,
                                    confidence.min(CandidateConfidence::Inferred),
                                    CandidateEvidence::DirectCall { source: cursor },
                                    target_isa,
                                );
                            }
                        } else {
                            self.warnings.insert(if self.code_ranges.is_some() {
                                if isa == InstructionSet::R5900 {
                                    "direct call target is outside R5900 discovery code ranges or unrepresentable"
                                } else if self.image.info.format == "pe" {
                                    "direct call target is outside PE discovery code ranges or unrepresentable"
                                } else {
                                    "direct call target is outside Mach-O discovery code ranges or unrepresentable"
                                }
                            } else {
                                "direct call target is outside executable mappings or unrepresentable"
                            });
                        }
                    }
                    FlowControl::IndirectCall => {
                        self.warnings
                            .insert("indirect calls have unresolved targets");
                    }
                    FlowControl::ConditionalBranch | FlowControl::UnconditionalBranch => {
                        if let Some(target) = direct_target.filter(|&target| {
                            (self.code_ranges.is_none() && !isa.is_mips())
                                || self.is_code_address(target)
                        }) {
                            // A CET landing pad followed immediately by a direct jump
                            // can forward a loader callback. Restrict the inference
                            // to nearby, separately aligned backward targets.
                            if flow == FlowControl::UnconditionalBranch
                                && let Some(thunk) = lifecycle_landing_pad
                                && thunk
                                    .checked_sub(target)
                                    .is_some_and(|distance| (16..=256).contains(&distance))
                                && target.is_multiple_of(16)
                                && self.image.is_executable_address(target)
                                && !self.decoded.is_interior(target)
                            {
                                self.candidate(
                                    target,
                                    CandidateConfidence::Inferred,
                                    CandidateEvidence::ElfLifecycleTailJump {
                                        thunk,
                                        source: cursor,
                                    },
                                );
                            }
                            if arm32_tail_calls
                                && restored_link
                                && flow == FlowControl::UnconditionalBranch
                                && let Some(mode) = isa.arm_mode()
                            {
                                self.inferred_arm_candidate(
                                    target,
                                    mode,
                                    CandidateEvidence::TailJump { source: cursor },
                                );
                            }
                            if arm32_tail_calls
                                && !after_call
                                && let Some(mode) = isa.arm_mode()
                            {
                                if self.arm32_branches.len() < self.limits.max_candidates {
                                    self.arm32_branches.push((cursor, target, mode));
                                } else {
                                    self.warnings
                                        .insert("ARM32 branch target evidence limit reached");
                                }
                            }
                            if after_call && !self.queued.contains(target) {
                                self.arm32_after_call.insert(target);
                            }
                            if self.objc_tail_stubs.is_some()
                                && confidence >= CandidateConfidence::Inferred
                                && matches!(
                                    &instruction,
                                    DecodedInstruction::Aarch64(Ok(instruction), 4)
                                        if instruction.opcode == Opcode::B
                                )
                            {
                                self.observe_objc_tail_stub(cursor, target);
                            }
                            self.enqueue(target, confidence, isa);
                        } else {
                            self.warnings.insert(if direct_target.is_some() {
                                if isa == InstructionSet::R5900 {
                                    "direct branch target is outside R5900 discovery code ranges"
                                } else if self.image.info.format == "pe" {
                                    "direct branch target is outside PE discovery code ranges"
                                } else {
                                    "direct branch target is outside Mach-O discovery code ranges"
                                }
                            } else {
                                "direct branch target is unrepresentable"
                            });
                        }
                        if flow == FlowControl::UnconditionalBranch {
                            break;
                        }
                    }
                    FlowControl::IndirectBranch | FlowControl::XbeginXabortXend => {
                        if let Some((target, mode, slot)) = self.arm32_literal_branch(cursor, isa) {
                            self.inferred_arm_candidate(
                                target,
                                mode,
                                CandidateEvidence::LiteralBranch {
                                    source: cursor,
                                    slot,
                                },
                            );
                        } else {
                            self.warnings
                                .insert("control flow has unresolved successors");
                        }
                        break;
                    }
                    FlowControl::Interrupt | FlowControl::Exception
                        if self.isa == InstructionSet::Aarch64 =>
                    {
                        self.warnings.insert("trap has unresolved successors");
                        break;
                    }
                    FlowControl::Return | FlowControl::Interrupt | FlowControl::Exception => break,
                    FlowControl::Next => {}
                }
                lifecycle_landing_pad = (self.isa == InstructionSet::X86 && matches!(&instruction,
                    DecodedInstruction::X86(instruction) if instruction.mnemonic() == Mnemonic::Endbr64)
                    )
                    .then(|| self.candidates.get(&cursor))
                    .flatten()
                    .filter(|candidate| candidate.evidence.iter().any(|evidence| {
                        matches!(evidence, CandidateEvidence::ElfLifecycle { .. })
                    }))
                    .map(|_| cursor);
                if wraps_32_bit && next < cursor {
                    self.enqueue(next, confidence, isa);
                    break;
                }
                if code_end.is_some_and(|end| next >= end) {
                    break;
                }
                previous =
                    (isa == InstructionSet::R5900 && flow == FlowControl::Next).then_some(cursor);
                restored_link = arm32_tail_calls
                    && !in_slot
                    && matches!(&instruction, DecodedInstruction::Arm32(decoded)
                        if decoded.restores_link_register());
                if arm32_tail_calls {
                    if matches!(flow, FlowControl::Call | FlowControl::IndirectCall) {
                        after_call = true;
                    } else if restored_link {
                        // The caller's return address is back in LR: the
                        // code from here on leaves this function.
                        after_call = false;
                    }
                }
                cursor = next;
            }
            if thumb_it.active() {
                self.warnings
                    .insert("Thumb IT block ended before its remaining slots");
            }
        }
        None
    }

    /// The target, mode and literal slot of an `LDR PC, [PC, #imm]` at
    /// `address` (A32 `LDR` literal, T32 `LDR.W` literal), read in v134
    /// discovery of an ARM32 ELF only. The literal word's bit 0 selects the
    /// mode, as for `BX`.
    fn arm32_literal_branch(
        &mut self,
        address: u64,
        isa: InstructionSet,
    ) -> Option<(u64, ArmMode, u64)> {
        if !self.arm32_elf_core || self.image.info.format != "elf" {
            return None;
        }
        let mode = isa.arm_mode()?;
        let bytes = self.image.read_code(address, 4).ok()?;
        let [b0, b1, b2, b3] = bytes[..] else {
            return None;
        };
        let pc = u32::try_from(address).ok()?;
        let slot = match mode {
            ArmMode::Arm => {
                let word = u32::from_le_bytes([b0, b1, b2, b3]);
                if word & 0xff7f_f000 != 0xe51f_f000 {
                    return None;
                }
                let base = pc.wrapping_add(8);
                if word & 0x0080_0000 != 0 {
                    base.wrapping_add(word & 0xfff)
                } else {
                    base.wrapping_sub(word & 0xfff)
                }
            }
            ArmMode::Thumb => {
                let first = u16::from_le_bytes([b0, b1]);
                let second = u32::from(u16::from_le_bytes([b2, b3]));
                if first & 0xff7f != 0xf85f || second & 0xf000 != 0xf000 {
                    return None;
                }
                let base = pc.wrapping_add(4) & !3;
                if first & 0x80 != 0 {
                    base.wrapping_add(second & 0xfff)
                } else {
                    base.wrapping_sub(second & 0xfff)
                }
            }
        };
        let slot = u64::from(slot);
        let word = self.image.read_code(slot, 4).ok()?;
        let value = u32::from_le_bytes(word.get(..4)?.try_into().ok()?);
        let target = u64::from(value & !1);
        let mode = if value & 1 == 1 {
            ArmMode::Thumb
        } else {
            ArmMode::Arm
        };
        self.is_code_address(target).then_some((target, mode, slot))
    }

    /// Seed the handlers of every ARMv7-M vector table in the readable
    /// segments of a raw Thumb image (ARMv7-M ARM B1.5.3), not only the one
    /// at the base: an image may stack several tables relocated through
    /// VTOR (a Nordic BLE dump holds an MBR, a SoftDevice and the
    /// application, each reached only through its own). A table starts at
    /// a multiple of 0x20 with a word-aligned initial stack pointer in the
    /// architecture's SRAM region (0x2000_0000 to 0x4000_0000, the top of
    /// the stack included), then a reset vector with the Thumb bit set
    /// naming code, and at least six more such handler words among the
    /// next thirty. Each handler is an inferred candidate.
    fn seed_cortex_m_vector_tables(&mut self) {
        const SRAM: std::ops::RangeInclusive<u64> = 0x2000_0004..=0x4000_0000;
        let mut window = MappedWindow::new(self.image);
        for (start, end) in readable_spans(self.image) {
            // A table is aligned to at least 0x20, so a 0x20 step reaches
            // every one.
            let Some(mut offset) = start.checked_add(0x1f).map(|start| start & !0x1f) else {
                continue;
            };
            while offset.saturating_add(0x40) <= end {
                let handler = |word: u32| {
                    let target = u64::from(word & !1);
                    word & 1 == 1 && self.is_code_address(target)
                };
                let is_table = window
                    .word(offset)
                    .is_some_and(|sp| sp % 4 == 0 && SRAM.contains(&u64::from(sp)))
                    && window.word(offset.saturating_add(4)).is_some_and(handler)
                    && (2..32)
                        .filter_map(|slot| window.word(offset.saturating_add(slot * 4)))
                        .filter(|&word| handler(word))
                        .count()
                        >= 6;
                if !is_table {
                    offset = offset.saturating_add(0x20);
                    continue;
                }
                // Seed from the reset vector through the table, skipping
                // reserved (zero) slots and stopping at the first word past
                // the 16 system vectors that names no handler, where
                // handler bodies begin.
                let mut handlers = Vec::new();
                for slot in (4..0x200).step_by(4) {
                    let Some(word) = window.word(offset.saturating_add(slot)) else {
                        break;
                    };
                    if word == 0 {
                        continue;
                    }
                    if !handler(word) {
                        if slot >= 0x40 {
                            break;
                        }
                        continue;
                    }
                    handlers.push((u64::from(word & !1), offset.saturating_add(slot)));
                }
                for (target, slot) in handlers {
                    if self.candidates.len() >= self.limits.max_candidates {
                        return;
                    }
                    self.inferred_arm_candidate(
                        target,
                        ArmMode::Thumb,
                        CandidateEvidence::DataPointer { slot },
                    );
                }
                offset = offset.saturating_add(0x40);
            }
        }
    }

    /// Whether a Thumb function prologue begins at an even code address: a
    /// `push {..., lr}` (T1) or `push.w {..., lr}` (T2). A non-leaf function
    /// opens this way, so the pattern marks a function entry with few false
    /// matches in data.
    fn thumb_entry_prologue(&self, window: &mut MappedWindow<'_>, address: u64) -> bool {
        if address & 1 != 0 || !self.is_code_address(address) {
            return false;
        }
        let Some(bytes) = window.get(address, 2) else {
            return false;
        };
        let first = u16::from_le_bytes([bytes[0], bytes[1]]);
        // push {registers, lr}: 1011 0101 register_list.
        if first & 0xff00 == 0xb500 {
            return true;
        }
        // push.w {registers, lr}: STMDB sp! with lr (bit 14) in the list.
        first == 0xe92d
            && window
                .get(address + 2, 2)
                .is_some_and(|second| second[1] & 0x40 != 0)
    }

    /// Seed the targets of ARM32 function pointer tables in data: a dispatch
    /// or callback table is a run of word-aligned Thumb code pointers. A run of
    /// at least two consecutive ones is required so an isolated literal-pool
    /// word is not taken, and each seeded target must open with a Thumb
    /// prologue: on a flat image the whole span is executable, so a code
    /// address alone does not tell a pointer from a small data integer.
    fn seed_arm32_pointer_tables(&mut self) {
        const MIN_RUN: usize = 2;
        let mut window = MappedWindow::new(self.image);
        let mut seeds: Vec<(u64, u64)> = Vec::new();
        for (start, end) in readable_spans(self.image) {
            let mut run: Vec<(u64, u64)> = Vec::new();
            let Some(mut address) = start.checked_add(3).map(|start| start & !3) else {
                continue;
            };
            while address.saturating_add(4) <= end {
                let word = window.word(address);
                match word.map(|word| (word, u64::from(word & !1))) {
                    Some((word, target)) if word & 1 == 1 && self.is_code_address(target) => {
                        run.push((address, target));
                    }
                    _ => {
                        if run.len() >= MIN_RUN {
                            seeds.append(&mut run);
                        }
                        run.clear();
                    }
                }
                address += 4;
            }
            if run.len() >= MIN_RUN {
                seeds.append(&mut run);
            }
        }
        for (slot, target) in seeds {
            if self.candidates.len() >= self.limits.max_candidates {
                break;
            }
            if !self.thumb_entry_prologue(&mut window, target) {
                continue;
            }
            self.inferred_arm_candidate(
                target,
                ArmMode::Thumb,
                CandidateEvidence::DataPointer { slot },
            );
        }
    }

    /// Where a Thumb run from `start` reaches its first unconditional
    /// transfer within a bounded window that ends before `end`: every
    /// instruction decodes with a known flow, and the run ends at a return,
    /// an unconditional branch to code (a tail call) or an indirect branch
    /// (a veneer). A compiler lays an inline literal pool only after such a
    /// transfer, so stopping at the first one keeps the scan out of the
    /// pool, while data decodes to an instruction without a known flow
    /// first and fails the run. `None` when the run fails.
    fn thumb_run_end(&self, start: u64, end: u64) -> Option<u64> {
        const MAX_BYTES: u64 = 2048;
        let want = end.checked_sub(start)?.min(MAX_BYTES) as usize;
        if want < 4 {
            return None;
        }
        let bytes = self.image.read_code(start, want).ok()?;
        let mut offset = 0;
        while offset + 2 <= bytes.len() {
            let address = start + offset as u64;
            let instruction = InstructionDecoder::new(
                InstructionSet::Arm32(ArmMode::Thumb),
                &bytes[offset..],
                address,
            )
            .decode();
            let length = instruction.len();
            if length == 0 || offset + length > bytes.len() {
                return None;
            }
            offset += length;
            match instruction.flow()? {
                FlowControl::Return | FlowControl::IndirectBranch => {
                    return Some(start + offset as u64);
                }
                FlowControl::UnconditionalBranch => {
                    let target = instruction.direct_target(address)?;
                    return (target & 1 == 0 && self.is_code_address(target))
                        .then_some(start + offset as u64);
                }
                _ => {}
            }
        }
        None
    }

    /// The start of the function whose prologue is at `prologue`, in a gap
    /// from `floor`: up to two 16-bit instructions before it that open a
    /// function ahead of its `push {..., lr}` (a variadic function's
    /// `push {r1-r3}` without LR, or the `cmp rN, #imm` or `cbz` of an early
    /// return the compiler placed before the prologue), as long as the run
    /// from there still decodes to its transfer.
    fn thumb_entry_before(
        &self,
        window: &mut MappedWindow<'_>,
        prologue: u64,
        floor: u64,
        end: u64,
    ) -> u64 {
        let mut start = prologue;
        for _ in 0..2 {
            let Some(before) = start.checked_sub(2).filter(|&before| before >= floor) else {
                break;
            };
            let Some(half) = window
                .get(before, 2)
                .map(|bytes| u16::from_le_bytes([bytes[0], bytes[1]]))
            else {
                break;
            };
            let opens = half & 0xff00 == 0xb400
                || (0x2800..=0x2fff).contains(&half)
                || half & 0xf500 == 0xb100;
            if !opens || self.thumb_run_end(before, end).is_none() {
                break;
            }
            start = before;
        }
        start
    }

    /// Seed functions in unexplored gaps that only a computed call reaches: a
    /// run opening with a Thumb prologue that decodes cleanly to a return. The
    /// prologue and the clean return together keep data in the text, which a
    /// flat image mixes with code, from being taken as a function. The scan
    /// resumes after the run it accepts, and stops after `budget` gap bytes;
    /// returns whether a candidate was added and the bytes scanned.
    fn seed_arm32_prologue_scan(
        &mut self,
        gaps: &[ExecutableRange],
        budget: usize,
    ) -> (bool, usize) {
        let mut window = MappedWindow::new(self.image);
        let mut seeds: Vec<u64> = Vec::new();
        let mut scanned = 0_usize;
        'gaps: for gap in gaps {
            let Some(mut cursor) = gap.start.checked_add(1).map(|start| start & !1) else {
                continue;
            };
            let mut floor = cursor;
            while cursor.saturating_add(4) <= gap.end {
                if scanned >= budget {
                    break 'gaps;
                }
                scanned += 2;
                if self.thumb_entry_prologue(&mut window, cursor)
                    && let Some(run_end) = self.thumb_run_end(cursor, gap.end)
                {
                    seeds.push(self.thumb_entry_before(&mut window, cursor, floor, gap.end));
                    // The run up to its transfer belongs to this function.
                    scanned = scanned.saturating_add(run_end.saturating_sub(cursor + 2) as usize);
                    cursor = run_end;
                    floor = run_end;
                    continue;
                }
                cursor += 2;
            }
        }
        let before = self.candidates.len();
        for target in seeds {
            if self.candidates.len() >= self.limits.max_candidates {
                break;
            }
            self.inferred_arm_candidate(target, ArmMode::Thumb, CandidateEvidence::ProloguePattern);
        }
        (self.candidates.len() != before, scanned)
    }

    /// An A32 exception vector table at the image entry (Arm ARM B1.8.1):
    /// eight words, the reset vector first, each an unconditional `B` or an
    /// `LDR PC, [PC, #imm]` (a `NOP` for a reserved vector). The words after
    /// the reset vector are then instructions too, entered by exceptions,
    /// and each `LDR PC` vector's literal names its handler. Nothing is
    /// seeded unless all eight words fit and one is an `LDR PC`.
    fn seed_arm32_vector_table(&mut self, entry: u64) {
        let isa = InstructionSet::Arm32(ArmMode::Arm);
        let Some(words) = arm32_exception_vectors(self.image, entry, self.arm32_elf_core) else {
            return;
        };
        for (index, &word) in words.iter().enumerate().skip(1) {
            let source = entry + 4 * index as u64;
            if arm32_literal_vector(word)
                && let Some((target, mode, slot)) = self.arm32_literal_branch(source, isa)
            {
                self.inferred_arm_candidate(
                    target,
                    mode,
                    CandidateEvidence::LiteralBranch { source, slot },
                );
            }
        }
    }

    /// A function seed whose mode is inferred (an interworking pointer or
    /// literal), refused where observed evidence names the other mode or
    /// data.
    fn inferred_arm_candidate(&mut self, address: u64, mode: ArmMode, evidence: CandidateEvidence) {
        if self.image.arm32_location(address) == Some(ArmLocation::Data)
            || observed_arm_mode_with(self.image, address, self.arm32_elf_core)
                .is_some_and(|observed| observed != mode)
        {
            self.warnings
                .insert("ARM32 inferred function mode conflicts with verified code mode");
            return;
        }
        self.candidate_in_mode(
            address,
            CandidateConfidence::Inferred,
            evidence,
            InstructionSet::Arm32(mode),
        );
    }

    /// Follow a mapped pool word from a reached load. A newly queued entry
    /// can expose more pools in the same traversal, within its limits.
    fn seed_arm32_literal_pointer(&mut self, source: u64, slot: u64) {
        const WORD_BYTES: usize = 4;
        if self
            .decode_read_budget
            .saturating_sub(self.decode_read_bytes)
            < WORD_BYTES
        {
            self.warnings.insert("decode read budget reached");
            return;
        }
        self.decode_read_bytes += WORD_BYTES;
        let Ok(word) = self.image.read_mapped_bytes(slot, WORD_BYTES) else {
            return;
        };
        let Ok(bytes) = word.bytes.as_slice().try_into() else {
            return;
        };
        let pointer = u32::from_le_bytes(bytes);
        let target = u64::from(pointer & !1);
        if pointer == 0
            || !self.is_code_address(target)
            || (slot..slot + WORD_BYTES as u64).contains(&target)
            || self.decoded.is_interior(target)
        {
            return;
        }
        let mode = if pointer & 1 != 0 {
            if !self.is_code_address(target + 1) || self.thumb_it_slots.contains(&target) {
                return;
            }
            ArmMode::Thumb
        } else {
            // Raw executable mappings may hold data. An even word in a
            // Thumb-only view cannot select A32. In other raw views, rely
            // on an independent direct call that established this entry
            // in A32; the pooled word alone cannot establish that mode.
            if self.image.arm32_core_mode(target) == Some(ArmMode::Thumb)
                || !self.candidates.get(&target).is_some_and(|candidate| {
                    candidate.arm_mode == Some(ArmMode::Arm)
                        && candidate.evidence.iter().any(|evidence| {
                            matches!(evidence, CandidateEvidence::DirectCall { .. })
                        })
                })
            {
                return;
            }
            ArmMode::Arm
        };
        self.inferred_arm_candidate(
            target,
            mode,
            CandidateEvidence::Arm32LiteralPool { source, slot },
        );
    }

    /// v134 discovery of an ARM32 ELF, after the traversal: a direct branch
    /// (`B`, `B<cond>`, `CBZ`, `CBNZ`) of decoded code whose target lies
    /// outside the function the branch lies in seeds a function at the
    /// target, in the mode of the code the branch was decoded in. A branch
    /// never changes the instruction set (Arm ARM, ARMv7-A/R A2.3.2: `B`
    /// and `CBZ` write the PC with `BranchWritePC`, which keeps it; only
    /// `BXWritePC` changes it), so the mode is the branch's own; that the
    /// target starts a function is inferred, as for a tail call.
    ///
    /// The function the branch lies in runs from the nearest candidate start
    /// at or before it to the next candidate start, within the branch's
    /// executable section, as the function index draws its extents. A branch
    /// with no candidate before it in its section, or to an address no walk
    /// decoded as an instruction, seeds nothing. Candidates found here are
    /// judged against the candidates of the traversal alone, so the result
    /// does not depend on branch order.
    ///
    /// The mode is no more than the branch's: a branch in code decoded in
    /// the wrong mode would carry it. So only branches decoded before any
    /// call of their run, or after a pop of LR that follows the last one,
    /// are recorded: discovery does not know which calls return, and the
    /// bytes after one that does not may be a literal pool or a function of
    /// the other mode (a mixed A32/T32 zlib link has a misdecoded `b` after
    /// its T32 entry's `blx abort`).
    fn seed_arm32_crossing_branches(&mut self) {
        let branches = std::mem::take(&mut self.arm32_branches);
        let starts: Vec<u64> = self.candidates.keys().copied().collect();
        for (source, target, mode) in branches {
            if self.candidates.contains_key(&target) || !self.decoded.is_start(target) {
                continue;
            }
            let Some(section) = self.image.arm32_code_section(source) else {
                continue;
            };
            let after = starts.partition_point(|&start| start <= source);
            let Some(owner) = after
                .checked_sub(1)
                .map(|index| starts[index])
                .filter(|owner| section.contains(owner))
            else {
                continue;
            };
            let end = starts
                .get(after)
                .map_or(section.end, |&next| next.min(section.end));
            if (owner..end).contains(&target) {
                continue;
            }
            self.inferred_arm_candidate(target, mode, CandidateEvidence::TailJump { source });
        }
    }

    fn observe_objc_tail_stub(&mut self, source: u64, target: u64) {
        let Some(tails) = &mut self.objc_tail_stubs else {
            return;
        };
        if !tails.sections.text.contains(&source)
            || !tails.sections.objc_stubs.contains(&target)
            || !(target - tails.sections.objc_stubs.start)
                .is_multiple_of(crate::objc::SELECTOR_THUNK_BYTES as u64)
            || self.candidates.contains_key(&target)
            || tails.sources.contains_key(&target)
        {
            return;
        }
        if tails.sources.len() >= self.limits.max_candidates.min(MAX_OBJC_TAIL_WITNESSES) {
            self.warnings
                .insert("Mach-O Objective-C tail branch evidence limit reached");
            return;
        }
        tails.sources.insert(target, source);
    }

    fn seed_objc_tail_stubs(&mut self, inline_data: &[MachoInlineDataEntry]) {
        let Some(tails) = self.objc_tail_stubs.take() else {
            return;
        };
        for (target, source) in tails.sources {
            // Existing names and evidence win, including direct calls seen
            // after the branch. No new traversal is needed for these targets.
            if self.candidates.contains_key(&target)
                || !self.decoded.is_start(target)
                || inline_data.iter().any(|data| {
                    (data.data_address
                        ..data.data_address.saturating_add(u64::from(data.data_bytes)))
                        .contains(&source)
                })
            {
                continue;
            }
            if let Some(witness) = self.objc_tail_witness(&tails.sections, source, target) {
                if self.candidates.len() == self.limits.max_candidates {
                    self.warnings.insert("candidate limit reached");
                    return;
                }
                self.candidate(
                    target,
                    CandidateConfidence::Inferred,
                    CandidateEvidence::MachoObjcTailStub {
                        witness: Box::new(witness),
                    },
                );
            }
        }
    }

    fn objc_tail_witness(
        &self,
        sections: &MachoObjcTailSections,
        source: u64,
        target: u64,
    ) -> Option<MachoObjcTailStubEvidence> {
        let branch_end = source.checked_add(aarch64::INSTRUCTION_BYTES as u64)?;
        let stub_end = target.checked_add(crate::objc::SELECTOR_THUNK_BYTES as u64)?;
        if branch_end > sections.text.end
            || branch_end > self.code_range_end(source)?
            || stub_end > self.code_range_end(target)?
        {
            return None;
        }
        let stub = self
            .image
            .read_code_evidence(target, crate::objc::SELECTOR_THUNK_BYTES)
            .ok()?;
        let selector_reference = crate::objc::recognize_selector_thunk(
            &sections.objc_stubs,
            target,
            &stub.bytes,
            self.image.info.architecture_variant.is_some(),
        )?;
        let branch = self
            .image
            .read_code_evidence(source, aarch64::INSTRUCTION_BYTES)
            .ok()?;
        let instruction = aarch64::decode(&branch.bytes).ok()?;
        if branch.source_index != 0
            || stub.source_index != 0
            || instruction.opcode != Opcode::B
            || aarch64::direct_target(source, &instruction) != Some(target)
        {
            return None;
        }
        Some(MachoObjcTailStubEvidence {
            source,
            source_file_offset: branch.file_offset,
            branch_bytes: branch.bytes.try_into().ok()?,
            stub_file_offset: stub.file_offset,
            stub_bytes: stub.bytes.try_into().ok()?,
            selector_reference,
        })
    }

    fn r5900_setup_may_resume(&mut self, previous: u64, cursor: u64) -> bool {
        if cursor.checked_sub(4) != Some(previous)
            || self
                .decode_read_budget
                .saturating_sub(self.decode_read_bytes)
                < 8
        {
            return false;
        }
        self.decode_read_bytes += 8;
        let Ok(bytes) = self.image.read_code(previous, 8) else {
            return false;
        };
        let [a, b, c, d, e, f, g, h] = bytes[..] else {
            return false;
        };
        crate::mips::r5900_setup_syscall(
            u32::from_le_bytes([a, b, c, d]),
            u32::from_le_bytes([e, f, g, h]),
        )
        .is_some()
    }

    fn decode(
        &mut self,
        address: u64,
        code_end: Option<u64>,
        isa: InstructionSet,
        thumb_it: &mut ThumbItState,
    ) -> Option<(DecodedInstruction, FlowControl, Option<u64>)> {
        if !isa.is_aligned(address) {
            self.warnings.insert(if isa.arm_mode().is_some() {
                "ARM32 control flow is not aligned to its instruction mode"
            } else {
                "control flow is not aligned to an AArch64 instruction boundary"
            });
            return None;
        }
        let max_instruction_bytes = isa.max_instruction_bytes();
        let bytes_to_boundary = code_end.map_or(isa.address_space_end(), |end| end) - address;
        let needed = bytes_to_boundary.min(max_instruction_bytes as u64) as usize;
        // An aligned chunk serves every later decode inside it, wherever
        // control flow goes in between. It is read only where it starts in
        // the same executable range, so its bytes are the ones a read at
        // `address` returns.
        let chunk_start = address & !(CODE_CHUNK_BYTES as u64 - 1);
        let chunk_offset = (address - chunk_start) as usize;
        let mut chunked = None;
        if self.reuse_window && self.executable.is_some() {
            if !self.chunks.chunks.contains_key(&chunk_start)
                && self.is_executable(chunk_start)
                && self.decode_read_bytes < self.decode_read_budget
            {
                let read_size = CODE_CHUNK_BYTES + CODE_CHUNK_OVERLAP;
                if let Ok(bytes) = self.image.read_code(chunk_start, read_size) {
                    self.decode_read_bytes += bytes.len();
                    self.chunks.insert(chunk_start, bytes);
                }
            }
            chunked = self
                .chunks
                .chunks
                .get(&chunk_start)
                .filter(|bytes| bytes.len().saturating_sub(chunk_offset) >= needed)
                .map(|_| chunk_offset);
        }
        let cached = chunked.or_else(|| {
            self.reuse_window
                .then(|| {
                    self.window.as_ref().and_then(|(start, bytes)| {
                        let offset = usize::try_from(address.checked_sub(*start)?).ok()?;
                        (bytes.len().saturating_sub(offset) >= needed).then_some(offset)
                    })
                })
                .flatten()
        });
        let offset = if let Some(offset) = cached {
            offset
        } else {
            let read_size = if self.reuse_window {
                WINDOW_BYTES
            } else {
                max_instruction_bytes
            };
            let read_size = read_size.min(
                self.decode_read_budget
                    .saturating_sub(self.decode_read_bytes),
            );
            let read_size = bytes_to_boundary.min(read_size as u64) as usize;
            self.decode_read_bytes += read_size;
            let Ok(bytes) = self.image.read_code(address, read_size) else {
                self.warnings
                    .insert("could not read executable bytes for decoding");
                return None;
            };
            self.window = Some((address, bytes));
            0
        };
        let bytes = match chunked {
            Some(_) => &self.chunks.chunks[&chunk_start],
            None => &self.window.as_ref().expect("code window is populated").1,
        };
        let end = offset + bytes_to_boundary.min(bytes[offset..].len() as u64) as usize;
        // v134 discovery of an ARM32 ELF decodes A32 as the current analysis
        // does (`DecodeProfile::System`).
        let profile = if self.arm32_elf_core && self.image.info.format == "elf" {
            crate::arm32::DecodeProfile::System
        } else {
            crate::arm32::DecodeProfile::Parallel
        };
        let instruction =
            InstructionDecoder::with_arm32_profile(isa, &bytes[offset..end], address, profile)
                .with_arm64e_x1(self.image.uses_arm64e_x1_decoder())
                .decode();
        let mut flow = instruction.flow();
        if isa == InstructionSet::Arm32(crate::arm32::ArmMode::Thumb) && instruction.len() != 0 {
            if thumb_it.slot_at(address).is_some() && instruction.len() == 4 {
                self.thumb_it_slots.insert(address + 2);
            }
            let encoded = &bytes[offset..offset + instruction.len()];
            match thumb_it.step(address, encoded, flow) {
                ThumbItStep::Instruction {
                    flow: effective, ..
                } => {
                    flow = effective;
                }
                ThumbItStep::Invalid => {
                    self.warnings.insert("malformed Thumb IT state");
                    return None;
                }
            }
        }
        let Some(flow) = flow else {
            let warning = if instruction.unknown_flow() {
                "reachable instruction has unsupported control flow"
            } else {
                "reachable instruction is invalid or truncated"
            };
            self.warnings.insert(warning);
            return None;
        };
        // Use the accepted instruction's bytes in the decode window.
        let literal_pool = if self.arm32_literal_pools {
            isa.arm_mode().and_then(|mode| {
                crate::quick_refs::arm32_literal_pool(
                    mode,
                    &bytes[offset..offset + instruction.len()],
                    address,
                )
            })
        } else {
            None
        };
        Some((instruction, flow, literal_pool))
    }

    /// Queue the start of each run of undecoded bytes that decodes as code
    /// from its first instruction to a transfer that ends it or to bytes
    /// already decoded. Padding is skipped and nothing becomes a function
    /// candidate: the bytes are decoded, at speculative confidence, so that
    /// what they reference is not lost. Returns whether anything was queued.
    fn seed_unreached_code(&mut self, gaps: &[ExecutableRange]) -> bool {
        /// Starts tried in one gap after a run was rejected.
        const MAX_REJECTED_STARTS: usize = 32;
        const MAX_RUN_BYTES: usize = 4096;
        let step = if self.isa == InstructionSet::Aarch64 {
            4
        } else {
            1
        };
        let mut queued = false;
        for gap in gaps {
            let mut cursor = gap.start;
            let mut rejected = 0;
            while cursor < gap.end && rejected < MAX_REJECTED_STARTS {
                if self.attempts >= self.limits.max_instructions {
                    self.warnings.insert("instruction decode limit reached");
                    return queued;
                }
                if !self.isa.is_aligned(cursor) {
                    cursor += 1;
                    continue;
                }
                let wanted = (gap.end - cursor).min(MAX_RUN_BYTES as u64) as usize;
                #[cfg(test)]
                GAP_READS.with(|reads| reads.set(reads.get() + 1));
                let Ok(bytes) = self.image.read_code(cursor, wanted) else {
                    break;
                };
                // Decode the run. `starts` are the offsets of its instructions
                // in `bytes`; `lead` is the length of the padding before it,
                // skipped within this read rather than read again per
                // padding instruction (P2-M6).
                // A run after skipped padding is decoded again from its own
                // start when this read stops short of the gap's end, so it
                // sees the same window as when each padding instruction was
                // read on its own; the same holds near the end of the read.
                let clipped = (wanted as u64) < gap.end - cursor;
                let (mut offset, mut starts, mut targets) = (0_usize, Vec::new(), Vec::new());
                let mut lead = 0_usize;
                let mut verdict = None;
                while verdict.is_none() {
                    if starts.is_empty() && lead != 0 && clipped && bytes.len() - offset < 16 {
                        // Read again from here (`lead == offset`).
                        break;
                    }
                    if offset == bytes.len() {
                        if starts.is_empty() && lead != 0 {
                            // Only padding: carry on after it.
                            break;
                        }
                        // The run reached decoded bytes, or it is longer than
                        // one read and traversal will carry on from it.
                        let reaches_code =
                            cursor + offset as u64 == gap.end && self.decoded.is_start(gap.end);
                        verdict = Some(reaches_code || bytes.len() == MAX_RUN_BYTES);
                        break;
                    }
                    self.attempts += 1;
                    let address = cursor + offset as u64;
                    let instruction = InstructionDecoder::new(self.isa, &bytes[offset..], address)
                        .with_arm64e_x1(self.image.uses_arm64e_x1_decoder())
                        .decode();
                    let length = instruction.len();
                    let Some(flow) = instruction
                        .flow()
                        .filter(|_| length != 0 && offset + length <= bytes.len())
                    else {
                        verdict = Some(false);
                        break;
                    };
                    let padding = match &instruction {
                        DecodedInstruction::X86(x86) => {
                            matches!(x86.mnemonic(), Mnemonic::Nop | Mnemonic::Int3)
                                // Zero fill decodes as `add [rax], al`.
                                || bytes[offset..offset + length] == [0, 0]
                        }
                        _ => {
                            let word = u32::from_le_bytes(
                                bytes[offset..offset + 4].try_into().expect("four bytes"),
                            );
                            word == 0xd503_201f || word == 0 || flow == FlowControl::Exception
                        }
                    };
                    if padding && starts.is_empty() {
                        // Leading padding is not part of a run.
                        offset += length;
                        lead = offset;
                        if self.attempts >= self.limits.max_instructions {
                            break;
                        }
                        continue;
                    }
                    if starts.is_empty() && lead != 0 && clipped {
                        // Decode this run again from its start, uncounted.
                        self.attempts -= 1;
                        break;
                    }
                    starts.push(offset);
                    if let Some(target) = instruction.direct_target(address) {
                        targets.push(target);
                    }
                    offset += length;
                    match flow {
                        FlowControl::Next
                        | FlowControl::Call
                        | FlowControl::IndirectCall
                        | FlowControl::ConditionalBranch => {}
                        _ => verdict = Some(true),
                    }
                }
                let run_start = cursor + lead as u64;
                let run_end = cursor + offset as u64;
                let Some(accepted) = verdict else {
                    // After padding only, or at a run to read again: in both
                    // cases nothing was taken past `offset`.
                    cursor = run_end;
                    continue;
                };
                // Every direct target must be an instruction boundary: one of
                // this run's, or code that is not inside a decoded instruction.
                let consistent = targets.iter().all(|&target| {
                    if (run_start..run_end).contains(&target) {
                        starts.binary_search(&((target - cursor) as usize)).is_ok()
                    } else {
                        self.is_code_address(target) && !self.decoded.is_interior(target)
                    }
                });
                if accepted && consistent && !starts.is_empty() {
                    self.enqueue(run_start, CandidateConfidence::Speculative, self.isa);
                    self.warnings
                        .insert("undecoded gaps that decode as code were decoded speculatively");
                    queued = true;
                    cursor = run_end;
                } else {
                    rejected += 1;
                    // A gap may end at the top of the address space.
                    cursor = run_start.saturating_add(step);
                }
            }
        }
        queued
    }

    /// Seed functions from the code addresses PE x86-64 code computes with
    /// RIP-relative `lea` (see [`CandidateEvidence::CodeReference`]). An
    /// address is rejected when it is inside a decoded instruction or an
    /// exception-directory range, already decoded as part of another run
    /// without an exit before it (a label of that function), not preceded
    /// by INT3 padding or an exit, or when its first instruction is padding
    /// or does not decode.
    fn seed_code_references(&mut self) {
        let declared = self.declared_ranges();
        let references = std::mem::take(&mut self.code_references);
        for (target, source) in references {
            if self.candidates.contains_key(&target)
                || self.decoded.is_interior(target)
                || inside_declared(&declared, target)
            {
                continue;
            }
            let after_exit = self.ends_with_exit(target);
            if self.decoded.is_start(target) && !after_exit {
                continue;
            }
            let Some(before) = target.checked_sub(1) else {
                continue;
            };
            let padded = self
                .image
                .read_code(before, 16)
                .ok()
                .filter(|bytes| bytes.len() > 1);
            let Some(bytes) = padded else {
                continue;
            };
            if bytes[0] != 0xcc && !after_exit {
                continue;
            }
            let first =
                iced_x86::Decoder::with_ip(64, &bytes[1..], target, iced_x86::DecoderOptions::NONE)
                    .decode();
            if first.is_invalid()
                || matches!(first.mnemonic(), Mnemonic::Int3 | Mnemonic::Nop)
                || bytes[1..].starts_with(&[0, 0])
            {
                continue;
            }
            if self.candidates.len() == self.limits.max_candidates {
                self.warnings.insert("candidate limit reached");
                return;
            }
            self.candidate(
                target,
                CandidateConfidence::Inferred,
                CandidateEvidence::CodeReference { source },
            );
        }
    }

    /// Seed functions from direct jumps that leave the function they are in
    /// (see [`CandidateEvidence::TailJump`]). A target is rejected when it
    /// is inside a decoded instruction or strictly inside any declared
    /// range, or when no jump to it either lies in a declared range that
    /// ends before it or starts after it, or lies outside every declared
    /// range with the target after at least two INT3 padding bytes at a
    /// 4-byte boundary (code without unwind data calls nothing, so it has
    /// no padding after a call that does not return).
    fn seed_tail_jumps(&mut self) {
        let declared = self.declared_ranges();
        let containing = |address: u64| {
            declared
                .get(
                    declared
                        .partition_point(|range| range.0 <= address)
                        .wrapping_sub(1),
                )
                .copied()
                .filter(|range| range.0 <= address && address < range.1)
        };
        let references = std::mem::take(&mut self.jump_references);
        for (target, sources) in references {
            if self.candidates.contains_key(&target)
                || self.decoded.is_interior(target)
                || !self.is_code_address(target)
                || inside_declared(&declared, target)
                || containing(target).is_some()
            {
                continue;
            }
            let padded = || {
                target.is_multiple_of(4)
                    && target
                        .checked_sub(2)
                        .and_then(|before| self.image.read_code(before, 2).ok())
                        .is_some_and(|bytes| bytes == [0xcc, 0xcc])
            };
            let Some(source) = sources
                .into_iter()
                .find(|&source| match containing(source) {
                    // A range's own end can continue it (MSVC's delay-load tail
                    // merge ends in a register jump after its declared range).
                    Some(range) => target < range.0 || target > range.1,
                    None => padded(),
                })
            else {
                continue;
            };
            if self.candidates.len() == self.limits.max_candidates {
                self.warnings.insert("candidate limit reached");
                return;
            }
            self.candidate(
                target,
                CandidateConfidence::Inferred,
                CandidateEvidence::TailJump { source },
            );
        }
    }

    /// `[start, end)` of every exception-directory row with a declared size.
    fn declared_ranges(&self) -> Vec<(u64, u64)> {
        self.candidates
            .values()
            .filter_map(|candidate| {
                candidate
                    .evidence
                    .iter()
                    .find_map(|evidence| match evidence {
                        CandidateEvidence::PeExceptionDirectory {
                            declared_size: Some(size),
                            ..
                        } => Some((candidate.address, candidate.address.checked_add(*size)?)),
                        _ => None,
                    })
            })
            .collect()
    }

    /// Seed functions from code pointers stored in the data of a PE image.
    /// Its exception directory gives every function with unwind data a
    /// range, so a pointer into the interior of one is not a function, and
    /// a pointer anywhere else in code is a leaf function or a thunk.
    fn scan_data_pointers(&mut self) {
        let declared: Vec<(u64, u64)> = self
            .candidates
            .values()
            .filter_map(|candidate| {
                candidate
                    .evidence
                    .iter()
                    .find_map(|evidence| match evidence {
                        CandidateEvidence::PeExceptionDirectory {
                            declared_size: Some(size),
                            ..
                        } => Some((candidate.address, candidate.address.checked_add(*size)?)),
                        _ => None,
                    })
            })
            .collect();
        if declared.is_empty() {
            return;
        }
        let mut scanned = 0_usize;
        for index in 0..self.image.info.segments.len() {
            let segment = &self.image.info.segments[index];
            if segment.executable || !segment.readable {
                continue;
            }
            let (base, backed) = (segment.address, segment.file_size.min(segment.memory_size));
            // Pointers are stored at their natural alignment.
            let mut delta = base.wrapping_neg() & 7;
            while delta.checked_add(8).is_some_and(|end| end <= backed) {
                if scanned >= self.limits.max_scan_bytes {
                    self.warnings.insert("data pointer scan limit reached");
                    return;
                }
                let wanted = (self.limits.max_scan_bytes - scanned).min(WINDOW_BYTES * 4);
                let Ok(bytes) = self.image.read_data_chunk(index, delta, wanted.max(8)) else {
                    self.warnings
                        .insert("could not read data bytes for the pointer scan");
                    break;
                };
                let usable = bytes.len() & !7;
                if usable == 0 {
                    break;
                }
                for (row, value) in bytes[..usable].chunks_exact(8).enumerate() {
                    let target = u64::from_le_bytes(value.try_into().expect("eight bytes"));
                    if !self.is_code_address(target) || self.decoded.is_interior(target) {
                        continue;
                    }
                    let inside = declared
                        .get(
                            declared
                                .partition_point(|range| range.0 < target)
                                .wrapping_sub(1),
                        )
                        .is_some_and(|range| range.0 < target && target < range.1);
                    if inside {
                        continue;
                    }
                    if self.candidates.len() == self.limits.max_candidates
                        && !self.candidates.contains_key(&target)
                    {
                        self.warnings.insert("candidate limit reached");
                        return;
                    }
                    let Some(slot) = base.checked_add(delta + (row * 8) as u64) else {
                        continue;
                    };
                    self.candidate(
                        target,
                        CandidateConfidence::Inferred,
                        CandidateEvidence::DataPointer { slot },
                    );
                }
                delta += usable as u64;
                scanned += usable;
            }
        }
    }

    /// Whether the decoded x86-64 instruction that ends at `end` is a return,
    /// a direct unconditional jump, or a jump through a RIP-relative memory
    /// slot (a thunk or tail call through a constant pointer): the last
    /// instruction of a function. A register jump is not one: it can be a
    /// dispatch the traversal did not resolve.
    fn ends_with_exit(&self, end: u64) -> bool {
        (1..=15_u64).any(|length| {
            let Some(start) = end.checked_sub(length) else {
                return false;
            };
            if !self.decoded.is_start(start) || self.decoded.instruction_end(start) != end {
                return false;
            }
            let Ok(bytes) = self.image.read_code(start, length as usize) else {
                return false;
            };
            let instruction =
                iced_x86::Decoder::with_ip(64, &bytes, start, iced_x86::DecoderOptions::NONE)
                    .decode();
            !instruction.is_invalid()
                && instruction.len() as u64 == length
                && (instruction.flow_control() == FlowControl::Return
                    || (instruction.flow_control() == FlowControl::UnconditionalBranch
                        && instruction.is_jmp_short_or_near())
                    || (instruction.code() == iced_x86::Code::Jmp_rm64
                        && instruction.is_ip_rel_memory_operand()))
        })
    }

    /// Whether the x86-64 bytes at `address` are alignment padding rather
    /// than the start of a function: INT3, zero fill (`add [rax], al`) or an
    /// undecodable byte, possibly after NOPs, or NOPs (the two-byte
    /// hot-patch `xchg ax, ax` among them) followed only by a return. Such
    /// a run executes nothing a function would; between padding it is the
    /// filler of an alignment gap. The window is clipped to the executable
    /// bytes that remain.
    fn padding_only_run(&self, address: u64) -> bool {
        const MAX_PADDING_BYTES: usize = 32;
        let Some(bytes) = [MAX_PADDING_BYTES, 16, 8, 4, 2]
            .into_iter()
            .find_map(|length| self.image.read_code(address, length).ok())
        else {
            return false;
        };
        let mut decoder =
            iced_x86::Decoder::with_ip(64, &bytes, address, iced_x86::DecoderOptions::NONE);
        let mut offset = 0_usize;
        let mut nops = 0_usize;
        while offset < bytes.len() {
            if bytes[offset..].starts_with(&[0, 0]) {
                return true;
            }
            let instruction = decoder.decode();
            if instruction.is_invalid() || offset + instruction.len() > bytes.len() {
                return true;
            }
            match instruction.mnemonic() {
                Mnemonic::Nop => nops += 1,
                Mnemonic::Int3 => return true,
                Mnemonic::Ret => return nops > 0,
                _ => return false,
            }
            offset += instruction.len();
        }
        // Only NOPs within the window.
        true
    }

    /// Whether `address` lies inside the range of an x86-64 ELF frame
    /// description entry that starts before it: the unwind table then
    /// describes it as the interior of the function or part that starts at
    /// the row. Only rows whose FDE was read and starts at the row count
    /// (`Image::unwind_facts`).
    ///
    /// A procedure linkage table is the exception. One FDE covers the
    /// whole table, and each entry is entered on its own (the lazy-binding
    /// trampolines `endbr64; push index; jmp header` of a table built for
    /// indirect branch tracking are reached only through their GOT slots).
    /// A row is the table's when the address is in a PLT section, or when
    /// the row starts with the lazy-binding header of `plt_got`.
    fn inside_unwind_row(&self, address: u64, plt_got: Option<u64>) -> Option<u64> {
        let (&start, &end) = self
            .image
            .unwind_facts()
            .ranges
            .range(..address)
            .next_back()?;
        if address >= end {
            return None;
        }
        if self
            .plt_sections
            .iter()
            .any(|section| section.start <= address && address < section.end)
        {
            return None;
        }
        let header = plt_got.is_some_and(|got| {
            self.image
                .read_code(start, 13)
                .is_ok_and(|bytes| matches_plt_header(&bytes, start, got))
        });
        (!header).then_some(start)
    }

    fn seed_ppc32_data_pointers(&mut self) {
        let mut window = MappedWindow::new(self.image);
        let mut scanned = 0_usize;
        let mut seeds: Vec<(u64, u64)> = Vec::new();
        for index in 0..self.image.info.segments.len() {
            let segment = &self.image.info.segments[index];
            if segment.executable || !segment.readable {
                continue;
            }
            let (base, backed) = (segment.address, segment.file_size.min(segment.memory_size));
            let mut delta = base.wrapping_neg() & 3;
            let mut pending: Vec<(u64, u64, bool)> = Vec::new();
            let flush = |pending: &mut Vec<(u64, u64, bool)>, seeds: &mut Vec<(u64, u64)>| {
                if pending.len() >= 2 {
                    for &(slot, target, _) in pending.iter() {
                        seeds.push((slot, target));
                    }
                } else if let Some(&(slot, target, true)) = pending.first() {
                    seeds.push((slot, target));
                }
                pending.clear();
            };
            while delta.checked_add(4).is_some_and(|end| end <= backed) {
                if scanned >= self.limits.max_scan_bytes {
                    self.warnings.insert("data pointer scan limit reached");
                    flush(&mut pending, &mut seeds);
                    break;
                }
                let wanted = (self.limits.max_scan_bytes - scanned).min(WINDOW_BYTES * 4);
                let Ok(bytes) = self.image.read_data_chunk(index, delta, wanted.max(4)) else {
                    self.warnings
                        .insert("could not read data bytes for the pointer scan");
                    flush(&mut pending, &mut seeds);
                    break;
                };
                let usable = bytes.len() & !3;
                if usable == 0 {
                    break;
                }
                for (row, value) in bytes[..usable].as_chunks::<4>().0.iter().enumerate() {
                    let target = u64::from(u32::from_be_bytes(*value));
                    if target.is_multiple_of(4)
                        && self.is_code_address(target)
                        && !self.decoded.is_covered(target)
                    {
                        let prologue = if let Some(code) = window.get(target, 12) {
                            Some(ppc32_entry_prologue(code).is_some())
                        } else {
                            window
                                .get(target, 8)
                                .map(|code| ppc32_entry_prologue(code).is_some())
                        };
                        if let Some(prologue) = prologue {
                            let prev_boundary = target.checked_sub(4).is_some_and(|prev_addr| {
                                self.image
                                    .read_code(prev_addr, 4)
                                    .ok()
                                    .and_then(|bytes| <[u8; 4]>::try_from(bytes.as_slice()).ok())
                                    .map(u32::from_be_bytes)
                                    .is_some_and(is_ppc32_prev_boundary)
                            });
                            if prologue || prev_boundary {
                                let slot = base + delta + (row as u64) * 4;
                                pending.push((slot, target, prologue));
                                continue;
                            }
                        }
                    }
                    flush(&mut pending, &mut seeds);
                }
                scanned = scanned.saturating_add(usable);
                delta = delta.saturating_add(usable as u64);
            }
            flush(&mut pending, &mut seeds);
            if scanned >= self.limits.max_scan_bytes {
                break;
            }
        }
        for (slot, target) in seeds {
            if self.candidates.len() >= self.limits.max_candidates {
                self.warnings
                    .insert("candidate limit reached during data pointer scan");
                break;
            }
            if !self.decoded.is_covered(target) {
                self.candidate(
                    target,
                    CandidateConfidence::Inferred,
                    CandidateEvidence::DataPointer { slot },
                );
            }
        }
    }

    fn scan(&mut self, gaps: &[ExecutableRange], plt_got: Option<u64>) -> usize {
        let lookahead = match self.isa {
            InstructionSet::X86 if plt_got.is_some() => 11,
            InstructionSet::X86 | InstructionSet::X86_32 | InstructionSet::X86_16 => 3,
            InstructionSet::Aarch64 => 15,
            InstructionSet::Power(crate::power::Variant::Ppc32) => 11,
            InstructionSet::Arm32(_)
            | InstructionSet::MipsI
            | InstructionSet::R5900
            | InstructionSet::Cell(_)
            | InstructionSet::Riscv(_)
            | InstructionSet::Power(_)
            | InstructionSet::Sparc(_)
            | InstructionSet::Avr
            | InstructionSet::Xtensa => return 0,
            InstructionSet::Mips(_) => return 0,
            // 68000-family code is found from entries, vectors and direct
            // calls only: bytes after a function are as often data.
            InstructionSet::M68k(_) => return 0,
        };
        let mut scanned = 0;
        // Where exception-directory ranges end: a gap that opens there
        // follows the end of a function, whatever its last instruction.
        let declared_ends: BTreeSet<u64> = if self.image.info.format == "pe" {
            self.declared_ranges()
                .into_iter()
                .map(|range| range.1)
                .collect()
        } else {
            BTreeSet::new()
        };
        for gap in gaps {
            let mut cursor = gap.start;
            let mut last_endbr = None;
            let mut last_frame = None;
            // Consecutive INT3 padding bytes seen just before the cursor.
            let mut padding = 0_usize;
            let pe_padding = self.isa == InstructionSet::X86 && self.image.info.format == "pe";
            while cursor < gap.end {
                let remaining_budget = self.limits.max_scan_bytes - scanned;
                if remaining_budget == 0 {
                    self.warnings.insert("executable gap scan limit reached");
                    return scanned;
                }
                if self.candidates.len() == self.limits.max_candidates {
                    self.warnings
                        .insert("candidate limit reached during executable gap scan");
                    return scanned;
                }
                let remaining_gap = gap.end - cursor;
                let count = (remaining_gap.min((WINDOW_BYTES - lookahead) as u64) as usize)
                    .min(remaining_budget);
                let read_size = remaining_gap.min((count + lookahead) as u64) as usize;
                let Ok(bytes) = self.image.read_code(cursor, read_size) else {
                    self.warnings
                        .insert("could not read executable bytes for gap scan");
                    break;
                };
                let positions = count.min(bytes.len());
                if positions == 0 {
                    break;
                }
                for index in 0..positions {
                    let address = cursor + index as u64;
                    let suffix = &bytes[index..];
                    if self.isa == InstructionSet::Aarch64 {
                        if self.isa.is_aligned(address)
                            && last_frame.is_none_or(|last| address > last)
                            && let Some(frame) =
                                aarch64::frame_sequence(suffix, self.image.uses_arm64e_x1_decoder())
                        {
                            last_frame = address.checked_add(frame as u64);
                            self.candidate(
                                address,
                                CandidateConfidence::Speculative,
                                CandidateEvidence::ProloguePattern,
                            );
                        }
                        continue;
                    }
                    if self.isa == InstructionSet::Power(crate::power::Variant::Ppc32) {
                        if self.isa.is_aligned(address)
                            && last_frame.is_none_or(|last| address >= last)
                            && let Some(frame) = ppc32_entry_prologue(suffix)
                        {
                            last_frame = address.checked_add(frame as u64);
                            self.candidate(
                                address,
                                CandidateConfidence::Speculative,
                                CandidateEvidence::ProloguePattern,
                            );
                        }
                        continue;
                    }
                    if pe_padding {
                        if suffix.first() == Some(&0xcc) {
                            padding += 1;
                        } else {
                            // MSVC pads between functions with INT3 up to the
                            // next 16-byte boundary, or the next 4-byte one
                            // between small leaves, thunks and unwind
                            // funclets. The first byte after a run of padding
                            // at such a boundary starts code that nothing
                            // decoded reaches: a function whose address is
                            // taken, or one no caller remains for.
                            // A gap that opens with padding directly follows
                            // decoded code, whose last instruction ended a
                            // function: the padding ends at the next one,
                            // whatever its alignment.
                            let leading = address == gap.start + padding as u64;
                            // A NOP after padding aligns a loop inside a
                            // function, and code behind a register jump is
                            // a case of a dispatch the traversal did not
                            // resolve. Neither starts a function.
                            // A hot-patchable function opens with the two-byte
                            // `xchg ax, ax` and then an instruction that is
                            // not alignment padding. Such a function starts
                            // at a 4-byte boundary at least; a two-byte NOP
                            // two bytes before one aligns what follows it,
                            // such as the rows of a jump table in code.
                            let hotpatch = address.is_multiple_of(4)
                                && suffix.starts_with(&[0x66, 0x90])
                                && suffix
                                    .get(2)
                                    .is_some_and(|byte| !matches!(byte, 0x90 | 0x66 | 0x0f | 0xcc));
                            let nop = suffix.starts_with(&[0x90])
                                || suffix.starts_with(&[0x0f, 0x1f])
                                || (suffix.starts_with(&[0x66, 0x90]) && !hotpatch)
                                || suffix.starts_with(&[0x66, 0x0f, 0x1f])
                                || suffix.starts_with(&[0x66, 0x66]);
                            // An import thunk: one jump through an import
                            // address table row, after padding.
                            if padding >= 1
                                && suffix.len() >= 6
                                && suffix.starts_with(&[0xff, 0x25])
                                && let Some(slot) = address.checked_add(6).and_then(|next| {
                                    next.checked_add_signed(i64::from(i32::from_le_bytes([
                                        suffix[2], suffix[3], suffix[4], suffix[5],
                                    ])))
                                })
                                && matches!(self.image.pe_import_index(),
                                    Ok(Some(imports)) if imports.contains_key(&slot))
                            {
                                self.candidate(
                                    address,
                                    CandidateConfidence::Inferred,
                                    CandidateEvidence::PeImportThunk { slot },
                                );
                                padding = 0;
                                continue;
                            }
                            // Padding that opens a gap must follow a
                            // decoded RET or direct JMP: MSVC also pads
                            // after a call that does not return, inside the
                            // calling function, and after a dispatch jump.
                            let ends_function = leading
                                && (self.ends_with_exit(gap.start)
                                    || declared_ends.contains(&gap.start));
                            // An MSVC x64 unwind funclet opens with
                            // `lea rcx, [rdx+disp]` or `mov rcx, [rdx+disp]`:
                            // the object at an offset of the establisher
                            // frame its caller passes in RDX, or a pointer
                            // stored there. Funclets are packed without
                            // alignment.
                            let funclet = [[0x48, 0x8d, 0x8a], [0x48, 0x8d, 0x4a]]
                                .iter()
                                .chain(&[[0x48, 0x8b, 0x8a], [0x48, 0x8b, 0x4a]])
                                .any(|opening| suffix.starts_with(opening));
                            if !nop
                                && ((padding >= 1 && ends_function)
                                    || (padding >= 2
                                        && (address.is_multiple_of(4) || funclet)
                                        && (!leading || ends_function)))
                                && !(self.strict_padding && self.padding_only_run(address))
                            {
                                self.candidate(
                                    address,
                                    CandidateConfidence::Speculative,
                                    CandidateEvidence::PaddingAlignedStart,
                                );
                            }
                            padding = 0;
                        }
                    }
                    if let Some(got) =
                        plt_got.filter(|got| matches_plt_resolver(suffix, address, *got))
                    {
                        self.candidate(
                            address,
                            CandidateConfidence::Inferred,
                            CandidateEvidence::PltResolverPattern { got },
                        );
                    }
                    let (endbr, frame) = if self.isa == InstructionSet::X86_32 {
                        (
                            suffix.starts_with(&[0xf3, 0x0f, 0x1e, 0xfb]),
                            suffix.starts_with(&[0x55, 0x89, 0xe5])
                                || suffix.starts_with(&[0x55, 0x8b, 0xec]),
                        )
                    } else {
                        (
                            suffix.starts_with(&[0xf3, 0x0f, 0x1e, 0xfa]),
                            suffix.starts_with(&[0x55, 0x48, 0x89, 0xe5])
                                || suffix.starts_with(&[0x55, 0x48, 0x8b, 0xec]),
                        )
                    };
                    if endbr {
                        last_endbr = address.checked_add(4);
                    }
                    if endbr || (frame && last_endbr != Some(address)) {
                        if self.unwind_row_interiors
                            && let Some(row) = self.inside_unwind_row(address, plt_got)
                        {
                            self.interior_prologues += 1;
                            if self.interior_rows.len() < MAX_INTERIOR_ROWS
                                || self.interior_rows.contains_key(&row)
                            {
                                *self.interior_rows.entry(row).or_default() += 1;
                            }
                            continue;
                        }
                        self.candidate(
                            address,
                            CandidateConfidence::Speculative,
                            CandidateEvidence::ProloguePattern,
                        );
                    }
                }
                cursor += positions as u64;
                scanned += positions;
            }
        }
        scanned
    }
}

#[cfg(test)]
thread_local! {
    /// Image reads the unreached-code scan made on this thread.
    static GAP_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Whether `address` is strictly inside one of the sorted `[start, end)`
/// ranges.
fn inside_declared(declared: &[(u64, u64)], address: u64) -> bool {
    declared
        .get(
            declared
                .partition_point(|range| range.0 < address)
                .wrapping_sub(1),
        )
        .is_some_and(|range| range.0 < address && address < range.1)
}

/// The lazy-binding header of a procedure linkage table at `address`:
/// `push [GOT+8]; jmp [GOT+16]`, the jump with or without a `bnd` prefix
/// (System V x86-64 psABI, "Procedure Linkage Table").
fn matches_plt_header(bytes: &[u8], address: u64, got: u64) -> bool {
    if bytes.len() < 12 || bytes[..2] != [0xff, 0x35] {
        return false;
    }
    let jump = if bytes[6] == 0xf2 { 7 } else { 6 };
    let Some(operand) = bytes.get(jump + 2..jump + 6) else {
        return false;
    };
    if bytes[jump..jump + 2] != [0xff, 0x25] {
        return false;
    }
    let relative = |next: u64, raw: &[u8]| {
        address
            .checked_add(next)?
            .checked_add_signed(i64::from(i32::from_le_bytes(raw.try_into().ok()?)))
    };
    relative(6, &bytes[2..6]) == got.checked_add(8)
        && relative(jump as u64 + 6, operand) == got.checked_add(16)
}

fn matches_plt_resolver(bytes: &[u8], address: u64, got: u64) -> bool {
    let Some(bytes) = bytes.get(..12) else {
        return false;
    };
    if !address.is_multiple_of(16) || bytes[..2] != [0xff, 0x35] || bytes[6..8] != [0xff, 0x25] {
        return false;
    }
    let push_displacement = i32::from_le_bytes(bytes[2..6].try_into().expect("four bytes"));
    let jump_displacement = i32::from_le_bytes(bytes[8..12].try_into().expect("four bytes"));
    let push_target = address
        .checked_add(6)
        .and_then(|next| next.checked_add_signed(i64::from(push_displacement)));
    let jump_target = address
        .checked_add(12)
        .and_then(|next| next.checked_add_signed(i64::from(jump_displacement)));
    push_target.is_some()
        && jump_target.is_some()
        && push_target == got.checked_add(8)
        && jump_target == got.checked_add(16)
}

fn executable_ranges(image: &Image) -> Vec<ExecutableRange> {
    let address_space_end =
        InstructionSet::for_image(image).map_or(u64::MAX, InstructionSet::address_space_end);
    let mut ranges: Vec<_> = image
        .info
        .segments
        .iter()
        .filter_map(|segment| {
            let end = segment
                .address
                .saturating_add(segment.file_size.min(segment.memory_size))
                .min(address_space_end);
            // The fileset parser anchors the observed header and commands at
            // the start of one segment. Keep those bytes out of code discovery.
            let start = image
                .fileset_header_range()
                .filter(|header| header.start == segment.address)
                .map_or(segment.address, |header| header.end);
            (segment.executable && start < end).then_some(ExecutableRange { start, end })
        })
        .collect();
    ranges.sort_unstable_by_key(|range| range.start);
    ranges
}

/// The ranges discovery reads code in, for checking a user-defined start:
/// a Mach-O's instruction sections (or its executable segments without the
/// header), the code sections of a Cell or R5900 ELF, and otherwise every
/// file-backed executable range. Merged and sorted.
pub(crate) fn user_start_code_ranges(image: &Image) -> Result<Vec<ExecutableRange>> {
    let mut ranges = executable_ranges(image);
    merge_ranges(&mut ranges);
    let to_ranges = |sections: &[Range<u64>]| {
        let mut ranges: Vec<ExecutableRange> = sections
            .iter()
            .map(|range| ExecutableRange {
                start: range.start,
                end: range.end,
            })
            .collect();
        ranges.sort_unstable_by_key(|range| range.start);
        merge_ranges(&mut ranges);
        ranges
    };
    let mut macho = image
        .macho_discovery_metadata(DiscoveryLimits::default().max_candidates)
        .unwrap_or_default();
    let split = prelinked::split_index_image(image)?;
    if split {
        // The index reports skipped headers. For validation a missing
        // section is sufficient to refuse the requested address.
        prelinked::extend(image, &mut macho, &mut Vec::new());
    }
    if let Some(metadata) = macho {
        if let Some(code) = &metadata.code_ranges {
            ranges = to_ranges(code);
            if split
                && let Some(build_id) = metadata
                    .symbols
                    .go_functions
                    .as_ref()
                    .and_then(|go| go.build_id_range.as_ref())
            {
                ranges = exclude_range(ranges, build_id);
            }
        } else if let Some(header) = &metadata.header_range {
            ranges = exclude_range(ranges, header);
        }
    }
    if let Some(sections) = image
        .cell_code_ranges()
        .or_else(|| image.r5900_code_ranges())
    {
        ranges = to_ranges(sections);
    }
    if split {
        // The inner sections already have a whole number of instructions.
        // A short tail of an outer section cannot contain a four-byte start.
        for range in &mut ranges {
            range.end &= !3;
        }
        ranges.retain(|r| r.start < r.end);
    }
    Ok(ranges)
}

/// The file-backed executable address ranges of an image, merged and sorted.
pub(crate) fn executable_code_ranges(image: &Image) -> Vec<ExecutableRange> {
    let mut ranges = executable_ranges(image);
    merge_ranges(&mut ranges);
    ranges
}

fn merge_ranges(ranges: &mut Vec<ExecutableRange>) {
    let mut output: Vec<ExecutableRange> = Vec::with_capacity(ranges.len());
    for &range in ranges.iter() {
        if let Some(last) = output.last_mut().filter(|last| last.end > range.start) {
            last.end = last.end.max(range.end);
        } else {
            output.push(range);
        }
    }
    *ranges = output;
}

fn exclude_range(ranges: Vec<ExecutableRange>, excluded: &Range<u64>) -> Vec<ExecutableRange> {
    ranges
        .into_iter()
        .flat_map(|range| {
            if range.end <= excluded.start || range.start >= excluded.end {
                return [Some(range), None];
            }
            [
                (range.start < excluded.start).then_some(ExecutableRange {
                    start: range.start,
                    end: excluded.start,
                }),
                (excluded.end < range.end).then_some(ExecutableRange {
                    start: excluded.end,
                    end: range.end,
                }),
            ]
        })
        .flatten()
        .collect()
}

/// The file-backed span of each readable segment, for the raw ARM32 scans.
fn readable_spans(image: &Image) -> Vec<(u64, u64)> {
    image
        .info
        .segments
        .iter()
        .filter(|segment| segment.readable)
        .filter_map(|segment| {
            let backed = segment.file_size.min(segment.memory_size);
            Some((segment.address, segment.address.checked_add(backed)?))
        })
        .collect()
}

fn is_ppc32_prev_boundary(word: u32) -> bool {
    // blr, bctr, zero/nop padding, or unconditional branch (`b` / `ba`).
    word == 0x4e80_0020
        || word == 0x4e80_0420
        || word == 0x0000_0000
        || word == 0x6000_0000
        || ((word >> 26) == 18 && (word & 1) == 0)
}

fn ppc32_entry_prologue(bytes: &[u8]) -> Option<usize> {
    if bytes.len() < 8 {
        return None;
    }
    let word_at = |offset: usize| -> Option<u32> {
        Some(u32::from_be_bytes(
            bytes.get(offset..offset + 4)?.try_into().ok()?,
        ))
    };
    let is_stwu_r1_neg = |w: u32| -> bool {
        let disp = w as u16 as i16;
        (w & 0xffff_8000) == 0x9421_8000 && disp < 0 && (disp & 7) == 0
    };
    let is_mflr_r0 = |w: u32| w == 0x7c08_02a6;
    let is_nonneg_stack_save = |w: u32| -> bool {
        (w & 0x8000) == 0
            && matches!(
                w & 0xfc1f_0000,
                0x9001_0000 | 0xd801_0000 | 0xd001_0000 | 0xbc01_0000
            )
    };
    let w0 = word_at(0)?;
    let w1 = word_at(4)?;
    if is_mflr_r0(w0) && is_stwu_r1_neg(w1) {
        return Some(8);
    }
    if is_mflr_r0(w0) && (w1 & 0xffff_8000) == 0x9001_0000 && word_at(8).is_some_and(is_stwu_r1_neg)
    {
        return Some(12);
    }
    if is_stwu_r1_neg(w0) {
        if is_mflr_r0(w1) {
            return Some(8);
        }
        if word_at(8).is_some_and(is_mflr_r0) {
            return Some(12);
        }
        if is_nonneg_stack_save(w1) {
            return Some(8);
        }
    }
    None
}

/// Mapped bytes read 4 KiB at a time, so a scan over every word of an
/// image reads each byte about once.
struct MappedWindow<'a> {
    image: &'a Image,
    start: u64,
    bytes: Vec<u8>,
}

impl<'a> MappedWindow<'a> {
    fn new(image: &'a Image) -> Self {
        Self {
            image,
            start: 0,
            bytes: Vec::new(),
        }
    }

    fn get(&mut self, address: u64, len: usize) -> Option<&[u8]> {
        let cached = address
            .checked_sub(self.start)
            .and_then(|offset| usize::try_from(offset).ok())
            .and_then(|offset| offset.checked_add(len))
            .is_some_and(|end| end <= self.bytes.len());
        if !cached {
            self.bytes.clear();
            let mapped = self
                .image
                .read_mapped_prefix(address, crate::image::MAX_MAPPED_BYTE_READ)
                .ok()?;
            self.start = address;
            self.bytes = mapped.bytes;
        }
        let offset = usize::try_from(address - self.start).ok()?;
        self.bytes.get(offset..offset.checked_add(len)?)
    }

    fn word(&mut self, address: u64) -> Option<u32> {
        Some(u32::from_le_bytes(self.get(address, 4)?.try_into().ok()?))
    }
}

fn unexplored(ranges: &[ExecutableRange], decoded: &DecodedSet) -> Vec<ExecutableRange> {
    let mut gaps = Vec::new();
    for range in ranges {
        let mut cursor = range.start;
        let mut from = range.start;
        // Whole runs of adjacent instructions are passed at once.
        while let Some(start) = decoded.next_start(from..range.end) {
            if cursor < start {
                gaps.push(ExecutableRange {
                    start: cursor,
                    end: start,
                });
            }
            cursor = decoded
                .covered
                .next_absent(start..range.end.max(start.saturating_add(16)));
            if cursor >= range.end {
                break;
            }
            from = cursor;
        }
        if cursor < range.end {
            gaps.push(ExecutableRange {
                start: cursor,
                end: range.end,
            });
        }
    }
    gaps
}

type BitsPage = Box<[u64; BITS_PAGE_WORDS]>;

/// A set of addresses stored as one bit per address in lazily allocated
/// pages. Pages near the image's code are indexed directly; any other page
/// is kept in an ordered map, so memory follows the touched addresses.
pub(crate) struct AddressBits {
    base_page: u64,
    dense: Vec<Option<BitsPage>>,
    sparse: BTreeMap<u64, BitsPage>,
}

impl AddressBits {
    /// `span` is the address range expected to hold most members.
    pub(crate) fn new(span: Range<u64>) -> Self {
        let base_page = span.start >> BITS_PAGE_SHIFT;
        let pages = (span.end.saturating_sub(1) >> BITS_PAGE_SHIFT)
            .saturating_sub(base_page)
            .saturating_add(1)
            .min(MAX_DENSE_BIT_PAGES);
        let mut dense = Vec::new();
        if span.start < span.end {
            dense.resize_with(pages as usize, || None);
        }
        Self {
            base_page,
            dense,
            sparse: BTreeMap::new(),
        }
    }

    fn page(&self, page: u64) -> Option<&BitsPage> {
        match page.checked_sub(self.base_page) {
            Some(index) if index < self.dense.len() as u64 => self.dense[index as usize].as_ref(),
            _ => self.sparse.get(&page),
        }
    }

    fn page_mut(&mut self, page: u64) -> &mut BitsPage {
        let empty = || Box::new([0; BITS_PAGE_WORDS]);
        match page.checked_sub(self.base_page) {
            Some(index) if index < self.dense.len() as u64 => {
                self.dense[index as usize].get_or_insert_with(empty)
            }
            _ => self.sparse.entry(page).or_insert_with(empty),
        }
    }

    fn slot(address: u64) -> (u64, usize, u64) {
        let bit = address & ((1 << BITS_PAGE_SHIFT) - 1);
        (
            address >> BITS_PAGE_SHIFT,
            (bit >> 6) as usize,
            1 << (bit & 63),
        )
    }

    pub(crate) fn contains(&self, address: u64) -> bool {
        let (page, word, mask) = Self::slot(address);
        self.page(page).is_some_and(|page| page[word] & mask != 0)
    }

    /// Add one address. Returns whether it was absent.
    pub(crate) fn insert(&mut self, address: u64) -> bool {
        let (page, word, mask) = Self::slot(address);
        let page = self.page_mut(page);
        let absent = page[word] & mask == 0;
        page[word] |= mask;
        absent
    }

    /// Add a short range, such as the bytes of one instruction.
    fn insert_range(&mut self, range: Range<u64>) {
        for address in range {
            self.insert(address);
        }
    }

    /// The first member in `range`. The cost is the number of pages and
    /// words passed, so a caller that advances monotonically stays linear.
    pub(crate) fn next_member(&self, range: Range<u64>) -> Option<u64> {
        self.scan(range, false)
    }

    /// The first address in `range` that is not a member, or `range.end`.
    pub(crate) fn next_absent(&self, range: Range<u64>) -> u64 {
        let end = range.end;
        self.scan(range, true).unwrap_or(end)
    }

    fn scan(&self, range: Range<u64>, absent: bool) -> Option<u64> {
        let mut cursor = range.start;
        while cursor < range.end {
            let (page_number, word, _) = Self::slot(cursor);
            let Some(page) = self.page(page_number) else {
                if absent {
                    return Some(cursor);
                }
                cursor = (page_number + 1).checked_mul(1 << BITS_PAGE_SHIFT)?;
                continue;
            };
            let mut bits = if absent { !page[word] } else { page[word] };
            bits &= u64::MAX << (cursor & 63);
            if bits != 0 {
                let found = (cursor & !63) + u64::from(bits.trailing_zeros());
                return (found < range.end).then_some(found);
            }
            cursor = (cursor | 63).checked_add(1)?;
        }
        None
    }

    /// The last member below `end` and at or above `start`.
    fn previous_member(&self, start: u64, end: u64) -> Option<u64> {
        let mut cursor = end;
        while cursor > start {
            let last = cursor - 1;
            let (page_number, word, _) = Self::slot(last);
            let Some(page) = self.page(page_number) else {
                cursor = page_number << BITS_PAGE_SHIFT;
                continue;
            };
            let bits = page[word] & (u64::MAX >> (63 - (last & 63)));
            if bits != 0 {
                let found = (last & !63) + u64::from(63 - bits.leading_zeros());
                return (found >= start).then_some(found);
            }
            cursor = last & !63;
        }
        None
    }

    fn clear(&mut self) {
        self.dense.iter_mut().for_each(|page| *page = None);
        self.sparse.clear();
    }
}

/// The instructions a discovery decoded: where each one starts and which
/// bytes they cover. Instructions never overlap, so a start's length is the
/// distance to the next start or to the first uncovered byte.
pub(crate) struct DecodedSet {
    starts: AddressBits,
    covered: AddressBits,
    count: usize,
    bytes: usize,
}

impl DecodedSet {
    fn new(span: Range<u64>) -> Self {
        Self {
            starts: AddressBits::new(span.clone()),
            covered: AddressBits::new(span),
            count: 0,
            bytes: 0,
        }
    }

    pub(crate) fn is_start(&self, address: u64) -> bool {
        self.starts.contains(address)
    }

    /// Whether an instruction that starts below `address` covers it.
    pub(crate) fn is_interior(&self, address: u64) -> bool {
        self.covered.contains(address) && !self.starts.contains(address)
    }

    fn is_covered(&self, address: u64) -> bool {
        self.covered.contains(address)
    }

    fn insert(&mut self, address: u64, len: u8) {
        self.starts.insert(address);
        self.covered
            .insert_range(address..address.saturating_add(u64::from(len)));
        self.count += 1;
        self.bytes += usize::from(len);
    }

    pub(crate) fn len(&self) -> usize {
        self.count
    }

    fn clear(&mut self) {
        self.starts.clear();
        self.covered.clear();
        self.count = 0;
        self.bytes = 0;
    }

    /// The first instruction start in `range`.
    pub(crate) fn next_start(&self, range: Range<u64>) -> Option<u64> {
        self.starts.next_member(range)
    }

    /// The exclusive end of the instruction that starts at `start`.
    pub(crate) fn instruction_end(&self, start: u64) -> u64 {
        let limit = start.saturating_add(16);
        let uncovered = self.covered.next_absent(start..limit);
        self.starts
            .next_member(start.saturating_add(1)..uncovered)
            .unwrap_or(uncovered)
    }

    /// The exclusive end of the last decoded byte in `[start, end)`.
    fn covered_end(&self, start: u64, end: u64) -> Option<u64> {
        self.covered
            .previous_member(start, end)
            .map(|last| last + 1)
    }
}

/// Hashes a chunk's start address with one multiply: every decode looks its
/// chunk up, and SipHash of those keys was 7% of a cold one-call answer on
/// shell32 (benchmarks/results/speed-batch11-floor).
#[derive(Clone, Copy, Default)]
struct ChunkHasher(u64);

impl std::hash::Hasher for ChunkHasher {
    fn write_u64(&mut self, value: u64) {
        let mixed = value.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        self.0 = mixed ^ (mixed >> 29);
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = (self.0.rotate_left(8) ^ u64::from(byte)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
    }

    fn finish(&self) -> u64 {
        self.0
    }
}

/// Aligned chunks of executable bytes, bounded in total size.
#[derive(Default)]
struct CodeChunks {
    chunks: std::collections::HashMap<u64, Vec<u8>, std::hash::BuildHasherDefault<ChunkHasher>>,
    order: VecDeque<u64>,
    bytes: usize,
}

impl CodeChunks {
    fn insert(&mut self, start: u64, bytes: Vec<u8>) {
        while self.bytes + bytes.len() > MAX_CACHED_CODE_BYTES {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            if let Some(evicted) = self.chunks.remove(&oldest) {
                self.bytes -= evicted.len();
            }
        }
        self.bytes += bytes.len();
        self.order.push_back(start);
        self.chunks.insert(start, bytes);
    }
}

#[cfg(test)]
#[path = "discovery/padding_tests.rs"]
mod padding_tests;

#[cfg(test)]
#[path = "discovery/pe_any_size_tests.rs"]
mod pe_any_size_tests;

#[cfg(test)]
#[path = "discovery/unwind_row_tests.rs"]
pub(crate) mod unwind_row_tests;

#[cfg(test)]
mod tests {
    use std::{
        fs,
        path::Path,
        sync::atomic::{AtomicUsize, Ordering},
    };

    use super::*;

    fn sectionless_image(entry: u64, machine: u16, code: &[u8]) -> Image {
        sectionless_image_with_unwind(entry, machine, code, None)
    }

    /// v134 discovery (`arm32_elf_core`) reads the Thumb-only core a
    /// stripped Cortex-M ELF declares: with its entry point's bit 0 clear
    /// (as in images whose entry symbol is not typed as a Thumb function),
    /// the entry and the functions it calls are Thumb. Earlier policies
    /// decode that entry as A32 and never reach the calls.
    #[test]
    fn arm32_elf_core_policy_seeds_an_even_entry_cortex_m_image_in_thumb() {
        let mut bytes = include_bytes!("../tests/fixtures/arm32_modes/cortex-m.elf").to_vec();
        bytes[24..28].copy_from_slice(&0x0800_0010_u32.to_le_bytes());
        let image = Image::open_snapshot_bytes(
            Path::new("even-entry.elf"),
            std::sync::Arc::from(&bytes[..]),
        )
        .unwrap();
        let modes = |arm32_elf_core| {
            discover_with_policy(
                &image,
                DiscoveryLimits::default(),
                DiscoveryPolicy {
                    arm32_elf_core,
                    ..DiscoveryPolicy::CURRENT
                },
            )
            .candidates
            .iter()
            .map(|candidate| (candidate.address, candidate.arm_mode))
            .collect::<Vec<_>>()
        };
        let current = modes(true);
        for address in [0x0800_0010, 0x0800_0038, 0x0800_0040] {
            assert!(
                current.contains(&(address, Some(ArmMode::Thumb))),
                "{address:#x}: {current:x?}"
            );
        }
        assert!(
            current
                .iter()
                .all(|(_, mode)| *mode == Some(ArmMode::Thumb))
        );
        let legacy = modes(false);
        assert!(
            legacy.contains(&(0x0800_0010, Some(ArmMode::Arm))),
            "{legacy:x?}"
        );
        assert!(
            !legacy.iter().any(|&(address, _)| address == 0x0800_0038),
            "{legacy:x?}"
        );
        // The one-function entry lookup reads the declared core as well.
        let entry = native_entry_candidate(&image).unwrap().unwrap();
        assert_eq!(
            (entry.address, entry.arm_mode),
            (0x0800_0010, Some(ArmMode::Thumb))
        );
    }

    /// v134 discovery of an ARM32 ELF seeds a function at the target of a
    /// direct branch that leaves the function it lies in, in the branch's
    /// mode (tests/fixtures/arm32_modes/cortex-a-branches.elf, see its
    /// README and listing): A32 from the `b` and `bne` of the leaf at
    /// 0x10098 and from the `b` at 0x100dc after `pop {r4, lr}`, T32 from
    /// the `b.w` at 0x100b6. The loop branch back to 0x1009c and the branch
    /// to 0x100c4, right after its own function, stay inside their function;
    /// the branch at 0x100e8 follows a call with LR not restored. None of
    /// them seeds a function, and earlier policies (v70) seed none of these.
    #[test]
    fn arm32_elf_core_policy_seeds_branch_targets_outside_their_function_in_the_branch_mode() {
        let bytes = include_bytes!("../tests/fixtures/arm32_modes/cortex-a-branches.elf");
        let image = Image::open_snapshot_bytes(
            Path::new("cortex-a-branches.elf"),
            std::sync::Arc::from(&bytes[..]),
        )
        .unwrap();
        let candidates = |arm32_elf_core| {
            discover_with_policy(
                &image,
                DiscoveryLimits::default(),
                DiscoveryPolicy {
                    arm32_elf_core,
                    ..DiscoveryPolicy::CURRENT
                },
            )
            .candidates
        };
        let current = candidates(true);
        let found = |address: u64| {
            current
                .iter()
                .find(|candidate| candidate.address == address)
        };
        // The entry and the functions it calls: bl, blx (T32), bl, bl, bl.
        for (address, mode) in [
            (0x10054, ArmMode::Arm),
            (0x10098, ArmMode::Arm),
            (0x100b4, ArmMode::Thumb),
            (0x100bc, ArmMode::Arm),
            (0x100cc, ArmMode::Arm),
            (0x100e0, ArmMode::Arm),
        ] {
            let candidate = found(address).unwrap_or_else(|| panic!("{address:#x}: {current:x?}"));
            assert_eq!(candidate.arm_mode, Some(mode), "{address:#x}");
        }
        for (address, mode, source) in [
            (0x10074, ArmMode::Arm, 0x100b0),
            (0x1007c, ArmMode::Arm, 0x100ac),
            (0x10084, ArmMode::Arm, 0x100dc),
            (0x10094, ArmMode::Thumb, 0x100b6),
        ] {
            let candidate = found(address).unwrap_or_else(|| panic!("{address:#x}: {current:x?}"));
            assert_eq!(candidate.arm_mode, Some(mode), "{address:#x}");
            assert_eq!(
                candidate.confidence,
                CandidateConfidence::Inferred,
                "{address:#x}"
            );
            assert_eq!(
                candidate.evidence,
                [CandidateEvidence::TailJump { source }],
                "{address:#x}"
            );
        }
        for address in [0x1008c, 0x1009c, 0x100c4] {
            assert!(found(address).is_none(), "{address:#x}: {current:x?}");
        }
        assert_eq!(current.len(), 10, "{current:x?}");
        let legacy = candidates(false);
        for address in [0x10074, 0x1007c, 0x10084, 0x10094] {
            assert!(
                !legacy.iter().any(|candidate| candidate.address == address),
                "{address:#x}: {legacy:x?}"
            );
        }
    }

    #[test]
    fn macho_discovery_does_not_decode_or_scan_outside_observed_code() {
        use crate::image::{FunctionSymbol, FunctionSymbols};

        let mut bytes = [0x90; 0x20];
        bytes[..5].copy_from_slice(&[0x55, 0x48, 0x89, 0xe5, 0xc3]);
        bytes[9..14].copy_from_slice(&[0xe8, 0xf2, 0xff, 0xff, 0xff]);
        bytes[14..19].copy_from_slice(&[0xe9, 0, 0, 0, 0]);
        bytes[24..26].copy_from_slice(&[0xeb, 2]);
        let image = sectionless_image(0x1000, 62, &bytes);
        let metadata = MachoDiscovery {
            code_ranges: Some(vec![0x1008..0x1010, 0x1014..0x1016, 0x1018..0x101a]),
            section_ranges: vec![0x1008..0x1010, 0x1014..0x1016, 0x1018..0x101a],
            objc_tail_sections: None,
            header_range: Some(0x1000..0x1008),
            symbols: FunctionSymbols {
                entries: [(
                    0x1009,
                    FunctionSymbol {
                        address: 0x1009,
                        size: None,
                        name: Some("_named".into()),
                        dynamic: false,
                    },
                )]
                .into(),
                ..FunctionSymbols::default()
            },
            warnings: Vec::new(),
        };
        let result = discover_with_metadata(
            &image,
            DiscoveryLimits::default(),
            Some(metadata),
            None,
            Vec::new(),
        );
        assert_eq!(result.scope, Some(DiscoveryScope::MachoInstructionSections));
        assert_eq!(result.status, DiscoveryStatus::Partial);
        assert_eq!(
            result
                .candidates
                .iter()
                .map(|row| row.address)
                .collect::<Vec<_>>(),
            [0x1009, 0x1014, 0x1018]
        );
        let named = &result.candidates[0];
        assert_eq!(named.name.as_deref(), Some("_named"));
        assert_eq!(named.confidence, CandidateConfidence::Inferred);
        assert_eq!(
            named.evidence,
            [CandidateEvidence::MachoSymbol { external: false }]
        );
        assert_eq!(result.decoded_bytes, 9);
        assert_eq!(result.scanned_bytes, 3);
        assert_eq!(
            result.unexplored_ranges,
            [
                ExecutableRange {
                    start: 0x1008,
                    end: 0x1009
                },
                ExecutableRange {
                    start: 0x100e,
                    end: 0x1010
                }
            ]
        );
        for expected in [
            "direct call target",
            "direct branch target",
            "invalid or truncated",
        ] {
            assert!(
                result
                    .warnings
                    .iter()
                    .any(|warning| warning.contains(expected))
            );
        }
    }

    #[test]
    fn cached_go_table_preserves_offsets_and_obeys_requested_row_limit() {
        use crate::go_pclntab::{GoFunction, GoTable};
        use crate::image::FunctionSymbols;

        let image = sectionless_image(0x1000, 62, &[0xc3; 3]);
        let limits = DiscoveryLimits {
            max_candidates: 2,
            max_scan_bytes: 0,
            ..DiscoveryLimits::default()
        };
        let metadata = MachoDiscovery {
            code_ranges: Some(vec![0x1000..0x1003]),
            section_ranges: vec![0x1000..0x1003],
            objc_tail_sections: None,
            header_range: None,
            symbols: FunctionSymbols {
                go_functions: Some(GoImageFunctions {
                    recovery_non_code: Ok(Vec::new()),
                    table_file_offset: 0x400,
                    build_id_range: None,
                    stack_abi_version: None,
                    table: GoTable {
                        layout: GoPclnLayout::Go120,
                        entries: (0..3)
                            .map(|row| GoFunction {
                                address: 0x1000 + row,
                                end: 0x1001 + row,
                                table_offset: 0x50 + row * 8,
                                name: Some(format!("main.fn{row}")),
                                func_id: 0,
                                func_id_offset: 0,
                                flag: 0,
                                flag_offset: 0,
                                args_size: None,
                                args_size_offset: 0,
                                defer_return: None,
                                arg_liveness: None,
                            })
                            .collect(),
                        total: 3,
                        truncated: false,
                        invalid_names: false,
                    },
                }),
                ..FunctionSymbols::default()
            },
            warnings: Vec::new(),
        };
        let result = discover_with_metadata(&image, limits, Some(metadata), None, Vec::new());
        assert_eq!(result.candidates.len(), 2);
        assert_eq!(
            result.candidates[0].confidence,
            CandidateConfidence::ImageEntry
        );
        assert_eq!(result.candidates[1].name.as_deref(), Some("main.fn1"));
        assert_eq!(
            result.candidates[1].evidence,
            [CandidateEvidence::GoRuntimeFunction {
                layout: GoPclnLayout::Go120,
                table_entry_file_offset: 0x458,
                declared_size: 1,
            }]
        );
        assert!(
            result
                .warnings
                .iter()
                .any(|warning| warning.contains("2 of 3 entries"))
        );
    }

    #[test]
    fn macho_inline_data_does_not_create_another_function_seed() {
        let bytes = [0, 0, 0, 0, 0xeb, 4, 0x55, 0x48, 0x89, 0xe5, 0xc3, 0, 0xc3];
        let image = sectionless_image(0x1000, 62, &bytes);
        let result = discover_with_metadata(
            &image,
            DiscoveryLimits::default(),
            Some(MachoDiscovery {
                code_ranges: Some(vec![0x1004..0x1006, 0x100a..0x100b, 0x100c..0x100d]),
                section_ranges: vec![0x1004..0x100b, 0x100c..0x100d],
                objc_tail_sections: None,
                header_range: Some(0x1000..0x1004),
                symbols: Default::default(),
                warnings: Vec::new(),
            }),
            None,
            Vec::new(),
        );
        assert_eq!(
            result
                .candidates
                .iter()
                .map(|row| row.address)
                .collect::<Vec<_>>(),
            [0x1004, 0x100c]
        );
        assert_eq!(result.decoded_bytes, 4);
        assert_eq!(result.scanned_bytes, 0);
        assert!(result.unexplored_ranges.is_empty());
    }

    #[test]
    fn macho_discovery_distinguishes_empty_code_from_header_only_fallback() {
        let image = sectionless_image(
            0x1000,
            62,
            &[0x55, 0x48, 0x89, 0xe5, 0xc3, 0x90, 0x90, 0x90, 0xc3, 0xcc],
        );
        let limits = DiscoveryLimits {
            max_scan_bytes: 0,
            ..DiscoveryLimits::default()
        };
        let discover = |code_ranges| {
            discover_with_metadata(
                &image,
                limits,
                Some(MachoDiscovery {
                    code_ranges,
                    section_ranges: Vec::new(),
                    objc_tail_sections: None,
                    header_range: Some(0x1000..0x1008),
                    symbols: Default::default(),
                    warnings: Vec::new(),
                }),
                None,
                Vec::new(),
            )
        };
        let empty = discover(Some(Vec::new()));
        assert_eq!(empty.scope, Some(DiscoveryScope::MachoInstructionSections));
        assert_eq!(empty.status, DiscoveryStatus::Unsupported);
        assert!(empty.candidates.is_empty() && empty.unexplored_ranges.is_empty());
        let fallback = discover(None);
        assert_eq!(
            fallback.scope,
            Some(DiscoveryScope::MachoSegmentsExcludingHeader)
        );
        assert_eq!(fallback.candidates.len(), 1);
        assert_eq!(fallback.candidates[0].address, 0x1008);
        assert_eq!(
            fallback.unexplored_ranges,
            [ExecutableRange {
                start: 0x1009,
                end: 0x100a
            }]
        );
    }

    fn sectionless_image_with_unwind(
        entry: u64,
        machine: u16,
        code: &[u8],
        unwind_target: Option<u64>,
    ) -> Image {
        sectionless_image_with_metadata(entry, machine, code, unwind_target, &[], &[])
    }

    fn sectionless_image_with_metadata(
        entry: u64,
        machine: u16,
        code: &[u8],
        unwind_target: Option<u64>,
        dynamic: &[(u64, u64)],
        data: &[(usize, u64)],
    ) -> Image {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let mut bytes = vec![0_u8; 0x100 + code.len()];
        bytes[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
        bytes[18..20].copy_from_slice(&machine.to_le_bytes());
        bytes[24..32].copy_from_slice(&entry.to_le_bytes());
        bytes[32..40].copy_from_slice(&64_u64.to_le_bytes());
        bytes[54..56].copy_from_slice(&56_u16.to_le_bytes());
        bytes[56..58].copy_from_slice(&1_u16.to_le_bytes());
        bytes[64..68].copy_from_slice(&1_u32.to_le_bytes());
        bytes[68..72].copy_from_slice(&5_u32.to_le_bytes());
        bytes[72..80].copy_from_slice(&0x100_u64.to_le_bytes());
        bytes[80..88].copy_from_slice(&0x1000_u64.to_le_bytes());
        bytes[96..104].copy_from_slice(&(code.len() as u64).to_le_bytes());
        bytes[104..112].copy_from_slice(&(code.len() as u64).to_le_bytes());
        bytes[0x100..].copy_from_slice(code);
        if let Some(target) = unwind_target {
            bytes.resize(0x240, 0);
            bytes[56..58].copy_from_slice(&3_u16.to_le_bytes());
            for (program_header, kind, size) in [(120, 1_u32, 64_u64), (176, 0x6474_e550, 20)] {
                bytes[program_header..program_header + 4].copy_from_slice(&kind.to_le_bytes());
                bytes[program_header + 4..program_header + 8].copy_from_slice(&4_u32.to_le_bytes());
                bytes[program_header + 8..program_header + 16]
                    .copy_from_slice(&0x200_u64.to_le_bytes());
                bytes[program_header + 16..program_header + 24]
                    .copy_from_slice(&0x2000_u64.to_le_bytes());
                bytes[program_header + 32..program_header + 40]
                    .copy_from_slice(&size.to_le_bytes());
                bytes[program_header + 40..program_header + 48]
                    .copy_from_slice(&size.to_le_bytes());
            }
            bytes[0x200..0x204].copy_from_slice(&[1, 0x1b, 0x03, 0x3b]);
            bytes[0x204..0x208].copy_from_slice(&28_i32.to_le_bytes());
            bytes[0x208..0x20c].copy_from_slice(&1_u32.to_le_bytes());
            bytes[0x20c..0x210].copy_from_slice(&((target as i64 - 0x2000) as i32).to_le_bytes());
            bytes[0x210..0x214].copy_from_slice(&36_i32.to_le_bytes());
        }
        if !dynamic.is_empty() {
            bytes.resize(0x300, 0);
            bytes[16..18].copy_from_slice(&3_u16.to_le_bytes()); // ET_DYN
            bytes[56..58].copy_from_slice(&3_u16.to_le_bytes());
            let dynamic_size = (dynamic.len() as u64 + 1) * 16;
            for (program_header, kind, size) in [(120, 1_u32, 256_u64), (176, 2, dynamic_size)] {
                bytes[program_header..program_header + 4].copy_from_slice(&kind.to_le_bytes());
                bytes[program_header + 4..program_header + 8].copy_from_slice(&4_u32.to_le_bytes());
                bytes[program_header + 8..program_header + 16]
                    .copy_from_slice(&0x200_u64.to_le_bytes());
                bytes[program_header + 16..program_header + 24]
                    .copy_from_slice(&0x2000_u64.to_le_bytes());
                bytes[program_header + 32..program_header + 40]
                    .copy_from_slice(&size.to_le_bytes());
                bytes[program_header + 40..program_header + 48]
                    .copy_from_slice(&size.to_le_bytes());
            }
            for (index, (tag, value)) in dynamic.iter().enumerate() {
                let offset = 0x200 + index * 16;
                bytes[offset..offset + 8].copy_from_slice(&tag.to_le_bytes());
                bytes[offset + 8..offset + 16].copy_from_slice(&value.to_le_bytes());
            }
            for &(offset, value) in data {
                bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
            }
        }
        let path = std::env::temp_dir().join(format!(
            "zword-discovery-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::write(&path, bytes).unwrap();
        let image = Image::open(&path).unwrap();
        fs::remove_file(path).unwrap();
        image
    }

    #[test]
    fn sectionless_elf_lifecycle_seeds_require_valid_metadata_and_a_tail_thunk() {
        const RAW_POINTER: usize = 0x280;
        const RELA: usize = 0x290;
        let mut code = vec![0xcc; 0x40];
        code[0] = 0xc3;
        code[0x10] = 0xc3;
        code[0x20..0x29].copy_from_slice(&[0xf3, 0x0f, 0x1e, 0xfa, 0xe9, 0xe7, 0xff, 0xff, 0xff]);
        for (size, info, valid_metadata, valid_tail) in [
            (8, 8, true, true),               // x86-64 RELATIVE, no symbol index
            (8, (1 << 32) | 8, false, false), // RELATIVE cannot name a symbol
            (8, 37, false, false),            // IRELATIVE calls a resolver
            (9, 8, false, false),             // unaligned extent
            (8, 8, true, false),              // ordinary instruction preceding a direct jump
        ] {
            if valid_metadata && !valid_tail {
                code[0x20..0x24].fill(0x90);
            }
            let image = sectionless_image_with_metadata(
                0x1000,
                62,
                &code,
                None,
                &[(25, 0x2080), (27, size), (7, 0x2090), (8, 24), (9, 24)],
                &[
                    (RAW_POINTER, 0x1030),
                    (RELA, 0x2080),
                    (RELA + 8, info),
                    (RELA + 16, 0x1020),
                ],
            );
            let result = discover(
                &image,
                DiscoveryLimits {
                    max_scan_bytes: 0,
                    ..DiscoveryLimits::default()
                },
            );
            let candidate = |address| {
                result
                    .candidates
                    .iter()
                    .find(|candidate| candidate.address == address)
            };
            assert!(candidate(0x1030).is_none());
            assert_eq!(
                candidate(0x1020)
                    .map(|candidate| (candidate.confidence, candidate.evidence[0].clone())),
                valid_metadata.then_some((
                    CandidateConfidence::RuntimeTable,
                    CandidateEvidence::ElfLifecycle {
                        entry: ElfLifecycleKind::InitArray,
                        slot: Some(0x2080),
                        relative_relocation: true,
                    }
                )),
            );
            assert_eq!(
                candidate(0x1010)
                    .map(|candidate| (candidate.confidence, candidate.evidence[0].clone())),
                valid_tail.then_some((
                    CandidateConfidence::Inferred,
                    CandidateEvidence::ElfLifecycleTailJump {
                        thunk: 0x1020,
                        source: 0x1024,
                    }
                )),
            );
            assert_eq!(result.warnings.is_empty(), valid_metadata);
        }
    }

    #[test]
    fn gap_scan_requires_dynamic_got_corroboration_for_plt_resolver() {
        let mut code = vec![0xcc; 0x20];
        code[0] = 0xc3;
        code[0x10..0x1c].copy_from_slice(&[
            0xff, 0x35, 0x42, 0x10, 0x00, 0x00, // push [0x2058]
            0xff, 0x25, 0x44, 0x10, 0x00, 0x00, // jmp [0x2060]
        ]);
        for (got, matches) in [(0x2050, true), (0x2048, false), (0x3000, false)] {
            let image = sectionless_image_with_metadata(
                0x1000,
                62,
                &code,
                None,
                &[(2, 16), (3, got), (23, 0x2070)],
                &[],
            );
            let discovered = discover(&image, DiscoveryLimits::default());
            let candidate = discovered
                .candidates
                .iter()
                .find(|candidate| candidate.address == 0x1010);
            assert_eq!(candidate.is_some(), matches);
            if let Some(candidate) = candidate {
                assert_eq!(candidate.confidence, CandidateConfidence::Inferred);
                assert_eq!(
                    candidate.evidence,
                    [CandidateEvidence::PltResolverPattern { got }]
                );
            }
        }
    }

    #[test]
    fn seeds_from_sectionless_unwind_index_and_rejects_unmapped_target() {
        let limits = DiscoveryLimits {
            max_scan_bytes: 0,
            ..DiscoveryLimits::default()
        };
        let image = sectionless_image_with_unwind(0, 62, &[0xc3, 0xcc, 0xc3], Some(0x1002));
        let discovered = discover(&image, limits);
        assert_eq!(discovered.candidates.len(), 2);
        assert_eq!(
            discovered.candidates[1],
            FunctionCandidate {
                address: 0x1002,
                arm_mode: None,
                code_architecture: None,
                name: None,
                confidence: CandidateConfidence::UnwindTable,
                evidence: vec![CandidateEvidence::UnwindTable],
                // The one-byte RET at 0x1002 is the last decoded byte and
                // no later entry or declared size bounds the function.
                extent: Some(FunctionExtent {
                    end: 0x1003,
                    confidence: crate::analysis::BoundaryConfidence::Unknown,
                    source: ExtentSource::DecodedRun,
                }),
            }
        );

        let image = sectionless_image_with_unwind(0, 62, &[0xc3, 0xcc, 0xc3], Some(0x1003));
        let discovered = discover(&image, limits);
        assert_eq!(discovered.candidates.len(), 1);
        assert!(
            discovered
                .warnings
                .iter()
                .any(|warning| warning.contains("invalid ELF unwind index row"))
        );
    }

    #[test]
    fn separates_calls_tail_branches_and_heuristics() {
        let image = sectionless_image(
            0x1000,
            62,
            &[
                0xe8, 3, 0, 0, 0, // 0x1000: call 0x1008
                0xeb, 3, // 0x1005: jmp 0x100a
                0xcc, 0xc3, 0xcc, 0xc3, 0xcc, 0x55, 0x48, 0x89, 0xe5, 0x5d,
                0xc3, // 0x100c: unreferenced frame prologue
            ],
        );
        let result = discover(&image, DiscoveryLimits::default());
        let candidates: Vec<_> = result
            .candidates
            .iter()
            .map(|candidate| (candidate.address, candidate.confidence))
            .collect();
        assert_eq!(
            candidates,
            [
                (0x1000, CandidateConfidence::ImageEntry),
                (0x1008, CandidateConfidence::Inferred),
                (0x100c, CandidateConfidence::Speculative),
            ]
        );
        assert_eq!(
            result.candidates[1].evidence,
            [CandidateEvidence::DirectCall { source: 0x1000 }]
        );
        assert_eq!(result.status, DiscoveryStatus::Partial);
        assert_eq!(
            result.unexplored_ranges,
            [
                ExecutableRange {
                    start: 0x1007,
                    end: 0x1008
                },
                ExecutableRange {
                    start: 0x1009,
                    end: 0x100a
                },
                ExecutableRange {
                    start: 0x100b,
                    end: 0x100c
                },
            ]
        );
    }

    #[test]
    fn native_entry_requires_aligned_executable_header_address() {
        for (entry, machine) in [(0, 62), (0x2000, 62), (0x1001, 183)] {
            let image = sectionless_image(entry, machine, &[0; 4]);
            assert!(native_entry_candidate(&image).unwrap().is_none());
        }
        let image = sectionless_image(0x1000, 62, &[0xc3]);
        let candidate = native_entry_candidate(&image).unwrap().unwrap();
        assert_eq!(candidate.address, 0x1000);
        assert_eq!(candidate.confidence, CandidateConfidence::ImageEntry);
        assert_eq!(candidate.evidence, [CandidateEvidence::ImageEntry]);
        assert!(candidate.name.is_none());
        let code = image.read_code_evidence(candidate.address, 16).unwrap();
        assert_eq!(code.address, candidate.address);
        assert_eq!(code.source_index, 0);
        assert_eq!(code.file_offset, 0x100);
        assert_eq!(code.bytes, [0xc3]);
    }

    #[test]
    fn handles_entryless_images_and_reports_limits() {
        let image = sectionless_image(0, 62, &[0xc3, 0xcc, 0x55, 0x48, 0x89, 0xe5, 0x5d, 0xc3]);
        let result = discover(&image, DiscoveryLimits::default());
        assert_eq!(result.status, DiscoveryStatus::Partial);
        assert_eq!(
            result.candidates[0].confidence,
            CandidateConfidence::Speculative
        );
        assert_eq!(
            result.candidates[0].evidence,
            [CandidateEvidence::ExecutableRangeStart]
        );
        assert_eq!(result.candidates[1].address, 0x1002);
        let limited = discover(
            &image,
            DiscoveryLimits {
                max_candidates: 2,
                max_instructions: 1,
                max_scan_bytes: 1,
            },
        );
        assert_eq!(limited.candidates.len(), 1);
        assert_eq!(limited.decoded_bytes, 1);
        assert_eq!(limited.scanned_bytes, 1);
        assert!(
            limited
                .warnings
                .iter()
                .any(|warning| warning.contains("scan limit"))
        );
    }

    #[test]
    fn reports_unsupported_architecture_and_invalid_limits() {
        let unsupported = discover(&sectionless_image(0, 40, &[0]), DiscoveryLimits::default());
        assert_eq!(unsupported.status, DiscoveryStatus::Unsupported);
        assert_eq!(unsupported.unexplored_ranges.len(), 1);
        let failed = discover(
            &sectionless_image(0, 62, &[0]),
            DiscoveryLimits {
                max_instructions: 0,
                ..DiscoveryLimits::default()
            },
        );
        assert_eq!(failed.status, DiscoveryStatus::Failed);
    }

    #[test]
    fn thumb_it_conflict_retracts_coverage_and_calls_from_illegal_path() {
        let code: Vec<_> = [
            0xd003_u16, // 0x1000: BEQ 0x100a, queued first
            0xe001,     // 0x1002: B 0x1008, queued second
            0xbf00, 0xbf00, 0xbf04, // 0x1008: ITT EQ
            0xf000, 0xf803, // 0x100a: BL 0x1014, illegal in the first slot
            0x4770, // 0x100e: BX LR
            0xbf00, 0xbf00, 0x4770, // 0x1014: BX LR
        ]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect();
        let mut elf = vec![0; 0x100];
        elf[..7].copy_from_slice(b"\x7fELF\x01\x01\x01");
        elf[16..18].copy_from_slice(&2_u16.to_le_bytes()); // ET_EXEC
        elf[18..20].copy_from_slice(&40_u16.to_le_bytes()); // EM_ARM
        elf[20..24].copy_from_slice(&1_u32.to_le_bytes());
        elf[24..28].copy_from_slice(&0x1001_u32.to_le_bytes()); // Thumb entry
        elf[28..32].copy_from_slice(&52_u32.to_le_bytes());
        elf[40..42].copy_from_slice(&52_u16.to_le_bytes());
        elf[42..44].copy_from_slice(&32_u16.to_le_bytes());
        elf[44..46].copy_from_slice(&1_u16.to_le_bytes());
        elf[52..56].copy_from_slice(&1_u32.to_le_bytes()); // PT_LOAD
        elf[56..60].copy_from_slice(&0x100_u32.to_le_bytes());
        elf[60..64].copy_from_slice(&0x1000_u32.to_le_bytes());
        elf[68..72].copy_from_slice(&(code.len() as u32).to_le_bytes());
        elf[72..76].copy_from_slice(&(code.len() as u32).to_le_bytes());
        elf[76..80].copy_from_slice(&5_u32.to_le_bytes()); // PF_R | PF_X
        elf[80..84].copy_from_slice(&0x100_u32.to_le_bytes());
        elf.extend_from_slice(&code);
        let path =
            std::env::temp_dir().join(format!("zword-discovery-thumb-it-{}", std::process::id()));
        fs::write(&path, elf).unwrap();
        let image = Image::open(&path).unwrap();
        fs::remove_file(path).unwrap();

        let entry = native_entry_candidate(&image).unwrap().unwrap();
        assert_eq!(entry.address, 0x1000);
        assert_eq!(entry.arm_mode, Some(ArmMode::Thumb));

        let result = discover(&image, DiscoveryLimits::default());
        assert_eq!(result.status, DiscoveryStatus::Partial);
        assert_eq!(result.decoded_instructions, 3);
        assert_eq!(result.candidates.len(), 1);
        assert_eq!(result.candidates[0].address, 0x1000);
        assert!(
            result
                .warnings
                .iter()
                .any(|warning| warning == "conflicting Thumb IT context")
        );
        assert!(
            result
                .warnings
                .iter()
                .any(|warning| warning == "malformed Thumb IT state")
        );
        assert!(
            result
                .unexplored_ranges
                .iter()
                .any(|range| range.start <= 0x100a && range.end >= 0x1016)
        );
    }

    #[test]
    fn macho_objc_tail_candidates_require_reached_direct_b_and_full_stub_bytes() {
        use crate::image::{FunctionSymbol, FunctionSymbols};

        const SOURCE: u64 = 0x1000;
        const TARGET: u64 = 0x1040;
        const DIRECT_B: u32 = 0x1400_0010;
        const STUB: [u32; 8] = [
            0x9000_0001,
            0xf940_0821,
            0x9000_0010,
            0xf940_0210,
            0xd61f_0200,
            0xd420_0020,
            0xd420_0020,
            0xd420_0020,
        ];
        let result = |branch, text_start, end, tail_policy, has_call| {
            let mut words = [0xd65f_03c0_u32; 24]; // RET between entry paths.
            words[0] = branch;
            words[16..].copy_from_slice(&STUB);
            let mut symbols = FunctionSymbols::default();
            if has_call {
                words[4] = 0x9400_000c; // BL from 0x1010 to the same stub.
                symbols.entries.insert(
                    0x1010,
                    FunctionSymbol {
                        address: 0x1010,
                        size: None,
                        name: None,
                        dynamic: false,
                    },
                );
            }
            let bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
            let mut image = sectionless_image(SOURCE, 183, &bytes);
            // Use the established mapped-code fixture with the checked Mach-O
            // metadata the production loader passes into this discovery pass.
            image.info.format = "macho".into();
            discover_core(
                &image,
                DiscoveryLimits {
                    max_scan_bytes: 0,
                    ..DiscoveryLimits::default()
                },
                Some(MachoDiscovery {
                    code_ranges: Some(vec![SOURCE..end]),
                    section_ranges: vec![SOURCE..TARGET, TARGET..0x1060],
                    objc_tail_sections: Some(MachoObjcTailSections {
                        text: text_start..TARGET,
                        objc_stubs: TARGET..0x1060,
                    }),
                    header_range: None,
                    symbols,
                    warnings: Vec::new(),
                }),
                None,
                Vec::new(),
                DiscoveryPolicy {
                    objc_tail_stubs: tail_policy,
                    ..DiscoveryPolicy::CURRENT
                },
                None,
            )
            .0
        };
        let found = result(DIRECT_B, SOURCE, 0x1060, true, false);
        let stub = found
            .candidates
            .iter()
            .find(|c| c.address == TARGET)
            .unwrap();
        assert_eq!(stub.confidence, CandidateConfidence::Inferred);
        assert_eq!(
            stub.evidence,
            [CandidateEvidence::MachoObjcTailStub {
                witness: Box::new(MachoObjcTailStubEvidence {
                    source: SOURCE,
                    source_file_offset: 0x100,
                    branch_bytes: DIRECT_B.to_le_bytes(),
                    stub_file_offset: 0x140,
                    stub_bytes: STUB
                        .into_iter()
                        .flat_map(u32::to_le_bytes)
                        .collect::<Vec<_>>()
                        .try_into()
                        .unwrap(),
                    selector_reference: 0x1010,
                }),
            }]
        );

        for (branch, text_start, end, policy) in [
            (DIRECT_B, SOURCE, 0x1060, false),    // Older sweep profile.
            (0x5400_020e, SOURCE, 0x1060, true),  // B.AL enters the same entry.
            (0x1400_0011, SOURCE, 0x1060, true),  // B enters the interior.
            (DIRECT_B, SOURCE + 4, 0x1060, true), // Source outside ordinary text.
            (DIRECT_B, SOURCE, 0x105c, true),     // A code exclusion cuts the stub.
        ] {
            let denied = result(branch, text_start, end, policy, false);
            assert!(
                denied
                    .candidates
                    .iter()
                    .all(|candidate| candidate.address != TARGET)
            );
        }

        let direct_call = result(DIRECT_B, SOURCE, 0x1060, true, true);
        let stub = direct_call
            .candidates
            .iter()
            .find(|c| c.address == TARGET)
            .unwrap();
        assert_eq!(
            stub.evidence,
            [CandidateEvidence::DirectCall { source: 0x1010 }]
        );
    }

    #[test]
    fn aarch64_discovers_direct_calls_and_aligned_frames() {
        let code: Vec<_> = [
            0x9400_0003_u32, // BL 0x100c
            0x1400_0002,     // B 0x100c
            0xd503_201f,     // NOP, unreachable
            0xd65f_03c0,     // RET
            0xd503_245f,     // BTI c
            0xd503_233f,     // PACIASP
            0xa9bf_7bfd,     // STP x29, x30, [sp, #-16]!
            0x9100_03fd,     // MOV x29, sp
            0xd65f_0bff,     // RETAA
        ]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
        let result = discover(
            &sectionless_image(0x1000, 183, &code),
            DiscoveryLimits::default(),
        );
        assert_eq!(result.status, DiscoveryStatus::Partial);
        assert_eq!(
            result.unexplored_ranges,
            [ExecutableRange {
                start: 0x1008,
                end: 0x100c
            }]
        );
        assert_eq!(result.candidates.len(), 3);
        assert_eq!(result.candidates[1].address, 0x100c);
        assert_eq!(
            result.candidates[1].evidence,
            [CandidateEvidence::DirectCall { source: 0x1000 }]
        );
        assert_eq!(result.candidates[2].address, 0x1010);
        assert_eq!(
            result.candidates[2].confidence,
            CandidateConfidence::Speculative
        );
    }

    #[test]
    fn real_artifact_smoke() {
        let Some(path) = std::env::var_os("ZWORD_DISCOVERY_SAMPLE") else {
            return;
        };
        let image = Image::open(Path::new(&path)).unwrap();
        let result = discover(&image, DiscoveryLimits::default());
        assert!(!result.candidates.is_empty());
        assert!(result.decoded_instructions > 0);
        if let Some(entry) = native_entry_candidate(&image).unwrap() {
            assert_eq!(Some(entry.address), image.info.entry);
            assert!(entry.evidence.contains(&CandidateEvidence::ImageEntry));
            eprintln!(
                "header entry at {:#x}, name {:?}",
                entry.address, entry.name
            );
        }
        eprintln!(
            "{:?}, {} candidates, {} decoded instructions, {} decoded bytes, {} scanned positions, {} unexplored ranges",
            result.status,
            result.candidates.len(),
            result.decoded_instructions,
            result.decoded_bytes,
            result.scanned_bytes,
            result.unexplored_ranges.len(),
        );
    }

    #[test]
    fn boxed_evidence_is_stored_as_the_variant_with_its_fields_inline() {
        // The exact text sweep plans and result pages of earlier builds hold
        // for these kinds, when their fields were fields of the variant.
        let cases = [
            (
                CandidateEvidence::PpuDescriptor {
                    witness: Box::new(PpuDescriptorEvidence {
                        descriptor_address: 0x10200,
                        descriptor_file_offset: 0x200,
                        bytes: [0, 1, 2, 3, 4, 5, 6, 7],
                    }),
                },
                r#"{"kind":"ppu_descriptor","descriptor_address":66048,"descriptor_file_offset":512,"bytes":[0,1,2,3,4,5,6,7]}"#,
            ),
            (
                CandidateEvidence::R5900Frame {
                    declared_size: 0x40,
                    witness: Box::new(R5900FrameEvidence {
                        fde_file_offset: 0x418,
                        cie_file_offset: 0x400,
                        pointer_range_bytes: [0, 0x10, 0, 0, 0x10, 0, 0, 0],
                    }),
                },
                r#"{"kind":"r5900_frame","declared_size":64,"fde_file_offset":1048,"cie_file_offset":1024,"pointer_range_bytes":[0,16,0,0,16,0,0,0]}"#,
            ),
            (
                CandidateEvidence::ElfPltStub {
                    witness: Box::new(ElfPltStubEvidence {
                        stub_file_offset: 0x130,
                        got_slot: 0x20f8,
                        got_slot_file_offset: 0x2f8,
                        relocation_file_offset: 0x290,
                        symbol_file_offset: 0x2c0,
                        name_file_offset: 0x2d9,
                    }),
                },
                r#"{"kind":"elf_plt_stub","stub_file_offset":304,"got_slot":8440,"got_slot_file_offset":760,"relocation_file_offset":656,"symbol_file_offset":704,"name_file_offset":729}"#,
            ),
            (
                CandidateEvidence::ElfPltResolver {
                    witness: Box::new(ElfPltResolverEvidence {
                        got: 0x20e0,
                        got_file_offset: 0x2e0,
                        resolver_file_offset: 0x120,
                    }),
                },
                r#"{"kind":"elf_plt_resolver","got":8416,"got_file_offset":736,"resolver_file_offset":288}"#,
            ),
        ];
        for (evidence, text) in cases {
            assert_eq!(serde_json::to_string(&evidence).unwrap(), text);
            assert_eq!(
                serde_json::from_str::<CandidateEvidence>(text).unwrap(),
                evidence
            );
        }
    }
    /// A Mach-O object from the fuzzer whose executable gap ends at the top
    /// of the address space: stepping past a rejected start overflowed.
    #[test]
    fn gap_scan_at_the_top_of_the_address_space() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/fuzz/gap-scan-cursor-overflow.bin");
        let image = Image::open(&path).unwrap();
        let limits = DiscoveryLimits {
            max_candidates: 256,
            max_instructions: 8_000,
            max_scan_bytes: 16_384,
        };
        discover(&image, limits);
    }

    /// P2-M6: a run of padding in an undecoded gap is read once per window,
    /// not once per padding instruction.
    #[test]
    fn unreached_code_scan_reads_a_padding_run_once_per_window() {
        // A return, 64 KiB of NOPs, and a return nothing refers to.
        let mut code = vec![0x90; 0x1_0000];
        code[0] = 0xc3;
        *code.last_mut().unwrap() = 0xc3;
        let image = sectionless_image(0x1000, 62, &code);
        GAP_READS.with(|reads| reads.set(0));
        let discovered = discover(&image, DiscoveryLimits::default());
        let reads = GAP_READS.with(std::cell::Cell::get);
        assert!(reads > 0, "the scan did not run: {:?}", discovered.warnings);
        // Four passes over the gap, each of 17 windows and the run behind
        // the padding.
        assert!(reads <= 4 * 32, "{reads} reads");
    }

    /// The candidates of a raw ARM32 view of `code` at address 0 whose
    /// entry is the Thumb code at `entry`, under `policy`.
    fn raw_thumb_candidates(
        code: &[u8],
        entry: u64,
        label: &str,
        policy: DiscoveryPolicy,
    ) -> Vec<FunctionCandidate> {
        use crate::raw_firmware::{RawFirmwareView, ViewSegment};
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "zword-raw-{label}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::write(&path, code).unwrap();
        let view = RawFirmwareView {
            version: 1,
            parent_binary_id: "0".repeat(64),
            label: label.to_owned(),
            architecture: "arm".to_owned(),
            entry: Some(entry),
            entry_mode: Some(ArmMode::Thumb),
            base: Some(0),
            base_state: "declared".to_owned(),
            base_confidence: "user".to_owned(),
            layout_state: "declared".to_owned(),
            segments: vec![ViewSegment {
                name: "flash".to_owned(),
                address: 0,
                file_offset: 0,
                file_size: code.len() as u64,
                memory_size: code.len() as u64,
                executable: true,
                writable: false,
            }],
            entries: Vec::new(),
            abi: None,
        };
        let image = Image::open_raw_firmware(&path, &view).unwrap();
        fs::remove_file(&path).unwrap();
        discover_with_policy(&image, DiscoveryLimits::default(), policy).candidates
    }

    /// The policy of sweep v192 (PR #78).
    fn raw_tables() -> DiscoveryPolicy {
        DiscoveryPolicy {
            arm32_literal_pools: true,
            arm32_raw_tables: true,
            ..DiscoveryPolicy::CURRENT
        }
    }

    fn addresses(candidates: &[FunctionCandidate]) -> Vec<u64> {
        candidates
            .iter()
            .map(|candidate| candidate.address)
            .collect()
    }

    /// Two stacked vector tables: one at 0x00 whose handlers are 0x100, and
    /// one at `second` with initial stack pointer `sp` whose handlers are
    /// 0x110. Both handlers are `bx lr`.
    fn stacked_tables(second: usize, sp: u32) -> Vec<u8> {
        let mut code = vec![0u8; 0x120];
        let set = |code: &mut [u8], at: usize, word: u32| {
            code[at..at + 4].copy_from_slice(&word.to_le_bytes());
        };
        // Table A at 0x00: initial SP in SRAM, reset handler at 0x100, and six
        // more Thumb handler pointers to it (the table signature needs six).
        set(&mut code, 0x00, 0x2000_1000);
        for slot in (0x04..0x20).step_by(4) {
            set(&mut code, slot, 0x101);
        }
        // Table B relocated to `second`: its handlers point to 0x110, reached
        // only through this table.
        set(&mut code, second, sp);
        for slot in (second + 4..second + 0x20).step_by(4) {
            set(&mut code, slot, 0x111);
        }
        code[0x100..0x102].copy_from_slice(&0x4770u16.to_le_bytes()); // bx lr
        code[0x110..0x112].copy_from_slice(&0x4770u16.to_le_bytes()); // bx lr
        code
    }

    /// A raw Cortex-M image stacks several vector tables; discovery seeds the
    /// handlers of every table, not only the one at the base, so a handler
    /// reached solely through a relocated table is found.
    #[test]
    fn cortex_m_vector_table_scan_seeds_handlers_of_every_table() {
        let found = raw_thumb_candidates(
            &stacked_tables(0x80, 0x2000_1000),
            0x100,
            "vt",
            raw_tables(),
        );
        let candidates = addresses(&found);
        assert!(
            candidates.contains(&0x100),
            "base table handler not seeded: {candidates:x?}"
        );
        assert!(
            candidates.contains(&0x110),
            "relocated table handler not seeded: {candidates:x?}"
        );
        let handler = found
            .iter()
            .find(|candidate| candidate.address == 0x110)
            .unwrap();
        assert_eq!(handler.confidence, CandidateConfidence::Inferred);
        assert_eq!(handler.arm_mode, Some(ArmMode::Thumb));
        assert_eq!(
            handler.evidence,
            [CandidateEvidence::DataPointer { slot: 0x84 }]
        );
    }

    /// The initial stack pointer may be the top of SRAM itself (0x2004_0000
    /// on an nRF52840); one outside SRAM or not word-aligned is no table.
    /// Without the v192 policy no table past the entry is read.
    #[test]
    fn cortex_m_vector_table_needs_an_aligned_stack_pointer_in_sram() {
        for (sp, policy, seeded) in [
            (0x2004_0000, raw_tables(), true),
            (0x4000_0000, raw_tables(), true),
            (0x4000_0004, raw_tables(), false),
            (0x1000_1000, raw_tables(), false),
            (0x2000_1002, raw_tables(), false),
            (0x2000_1000, DiscoveryPolicy::CURRENT, false),
        ] {
            let candidates = addresses(&raw_thumb_candidates(
                &stacked_tables(0xc0, sp),
                0x100,
                "vt-sp",
                policy,
            ));
            assert_eq!(
                candidates.contains(&0x110),
                seeded,
                "{sp:#x}: {candidates:x?}"
            );
        }
    }

    /// A run of word-aligned Thumb code pointers in data seeds the functions
    /// it names, each gated by a prologue: a target without one, and an
    /// isolated pointer, are both left alone.
    #[test]
    fn arm32_pointer_table_seeds_prologue_targets_only() {
        let mut code = vec![0u8; 0x210];
        let set = |code: &mut [u8], at: usize, word: u32| {
            code[at..at + 4].copy_from_slice(&word.to_le_bytes());
        };
        let prologue = |code: &mut [u8], at: usize| {
            code[at..at + 2].copy_from_slice(&0xb500u16.to_le_bytes()); // push {lr}
            code[at + 2..at + 4].copy_from_slice(&0xbd00u16.to_le_bytes()); // pop {pc}
        };
        // A table of three consecutive pointers at 0x40 names 0x120, 0x130 and
        // 0x200; an isolated pointer at 0x60 names 0x140. 0x120 and 0x130 open
        // with a prologue and return. 0x200 is not a prologue (zero fill). 0x140
        // opens with a prologue but never returns, so the gap scan leaves it to
        // prove the run requirement by itself.
        set(&mut code, 0x40, 0x121);
        set(&mut code, 0x44, 0x131);
        set(&mut code, 0x48, 0x201);
        set(&mut code, 0x60, 0x141);
        code[0x100..0x102].copy_from_slice(&0x4770u16.to_le_bytes()); // entry: bx lr
        prologue(&mut code, 0x120);
        prologue(&mut code, 0x130);
        code[0x140..0x142].copy_from_slice(&0xb500u16.to_le_bytes()); // push {lr}, no return
        let found = raw_thumb_candidates(&code, 0x100, "ptr", raw_tables());
        let candidates = addresses(&found);
        assert!(
            candidates.contains(&0x120) && candidates.contains(&0x130),
            "table targets not seeded: {candidates:x?}"
        );
        assert!(
            !candidates.contains(&0x200),
            "target without a prologue seeded: {candidates:x?}"
        );
        assert!(
            !candidates.contains(&0x140),
            "isolated pointer seeded: {candidates:x?}"
        );
        let target = found
            .iter()
            .find(|candidate| candidate.address == 0x120)
            .unwrap();
        assert_eq!(target.confidence, CandidateConfidence::Inferred);
        assert!(
            target
                .evidence
                .contains(&CandidateEvidence::DataPointer { slot: 0x40 })
        );
        // The entry alone without the v192 policy.
        assert_eq!(
            addresses(&raw_thumb_candidates(
                &code,
                0x100,
                "ptr-off",
                DiscoveryPolicy::CURRENT
            )),
            [0x100]
        );
    }

    /// A gap that only a computed call reaches is seeded when it opens with a
    /// Thumb prologue and runs to a return; a prologue whose run never returns
    /// is left alone, so a prologue byte pattern in data is not taken.
    #[test]
    fn arm32_prologue_scan_seeds_a_returning_gap_function_only() {
        let mut code = vec![0u8; 0x120];
        let hw = |code: &mut [u8], at: usize, value: u16| {
            code[at..at + 2].copy_from_slice(&value.to_le_bytes());
        };
        // A function at 0x40 reached by nothing: push {lr}; movs; pop {pc}.
        hw(&mut code, 0x40, 0xb500);
        hw(&mut code, 0x44, 0xbd00);
        // A function at 0x60 that ends in a tail call: push {lr}; b.n 0x100. It
        // never returns, but the branch is an unconditional transfer, so it is
        // still taken as a function.
        hw(&mut code, 0x60, 0xb500);
        hw(&mut code, 0x62, 0xe04d); // b.n 0x100
        // A prologue at 0x80 whose run never returns (zero fill decodes as
        // movs through the end of the gap).
        hw(&mut code, 0x80, 0xb500);
        hw(&mut code, 0x100, 0x4770); // entry: bx lr, calls nothing
        let found = raw_thumb_candidates(&code, 0x100, "pro", raw_tables());
        let candidates = addresses(&found);
        assert!(
            candidates.contains(&0x40),
            "returning gap function not seeded: {candidates:x?}"
        );
        assert!(
            candidates.contains(&0x60),
            "tail-call gap function not seeded: {candidates:x?}"
        );
        assert!(
            !candidates.contains(&0x80),
            "non-returning prologue seeded: {candidates:x?}"
        );
        let gap = found
            .iter()
            .find(|candidate| candidate.address == 0x40)
            .unwrap();
        assert_eq!(gap.confidence, CandidateConfidence::Inferred);
        assert_eq!(gap.evidence, [CandidateEvidence::ProloguePattern]);
    }

    /// A variadic function pushes its argument registers before LR, and an
    /// early return may test its argument before the prologue: the start is
    /// the first of those instructions, not the `push {..., lr}`.
    #[test]
    fn arm32_prologue_scan_starts_before_an_argument_push_or_test() {
        let mut code = vec![0u8; 0x120];
        let hw = |code: &mut [u8], at: usize, value: u16| {
            code[at..at + 2].copy_from_slice(&value.to_le_bytes());
        };
        hw(&mut code, 0x40, 0xb40e); // push {r1, r2, r3}
        hw(&mut code, 0x42, 0xb500); // push {lr}
        hw(&mut code, 0x44, 0xbd00); // pop {pc}
        hw(&mut code, 0x60, 0x2817); // cmp r0, #23
        hw(&mut code, 0x62, 0xb570); // push {r4, r5, r6, lr}
        hw(&mut code, 0x64, 0xbd70); // pop {r4, r5, r6, pc}
        hw(&mut code, 0x80, 0x4770); // bx lr, ending the code before
        hw(&mut code, 0x82, 0xb510); // push {r4, lr}
        hw(&mut code, 0x84, 0xbd10); // pop {r4, pc}
        hw(&mut code, 0x100, 0x4770); // entry: bx lr
        let candidates = addresses(&raw_thumb_candidates(&code, 0x100, "before", raw_tables()));
        for (start, prologue) in [(0x40, 0x42), (0x60, 0x62)] {
            assert!(candidates.contains(&start), "{start:#x}: {candidates:x?}");
            assert!(
                !candidates.contains(&prologue),
                "{prologue:#x}: {candidates:x?}"
            );
        }
        assert!(candidates.contains(&0x82), "{candidates:x?}");
    }

    /// A prologue whose run ends in a branch out of the image's code is no
    /// tail call, and the scan honours a zero gap scan limit.
    #[test]
    fn arm32_prologue_scan_needs_a_tail_call_into_code() {
        let mut code = vec![0u8; 0x120];
        let hw = |code: &mut [u8], at: usize, value: u16| {
            code[at..at + 2].copy_from_slice(&value.to_le_bytes());
        };
        hw(&mut code, 0x40, 0xb500); // push {lr}
        hw(&mut code, 0x42, 0xbd00); // pop {pc}
        hw(&mut code, 0xa0, 0xb500); // push {lr}
        hw(&mut code, 0xa2, 0xe200); // b.n 0x4a6, past the end of the image
        hw(&mut code, 0x100, 0x4770); // entry: bx lr
        let candidates = addresses(&raw_thumb_candidates(&code, 0x100, "far", raw_tables()));
        assert!(candidates.contains(&0x40), "{candidates:x?}");
        assert!(!candidates.contains(&0xa0), "{candidates:x?}");
        use crate::raw_firmware::{RawFirmwareView, ViewSegment};
        let path = std::env::temp_dir().join(format!("zword-raw-noscan-{}", std::process::id()));
        fs::write(&path, &code).unwrap();
        let view = RawFirmwareView {
            version: 1,
            parent_binary_id: "0".repeat(64),
            label: "noscan".to_owned(),
            architecture: "arm".to_owned(),
            entry: Some(0x100),
            entry_mode: Some(ArmMode::Thumb),
            base: Some(0),
            base_state: "declared".to_owned(),
            base_confidence: "user".to_owned(),
            layout_state: "declared".to_owned(),
            segments: vec![ViewSegment {
                name: "flash".to_owned(),
                address: 0,
                file_offset: 0,
                file_size: code.len() as u64,
                memory_size: code.len() as u64,
                executable: true,
                writable: false,
            }],
            entries: Vec::new(),
            abi: None,
        };
        let image = Image::open_raw_firmware(&path, &view).unwrap();
        fs::remove_file(&path).unwrap();
        let limits = DiscoveryLimits {
            max_scan_bytes: 0,
            ..DiscoveryLimits::default()
        };
        assert_eq!(
            addresses(&discover_with_policy(&image, limits, raw_tables()).candidates),
            [0x100]
        );
    }

    /// Images shorter than a vector table, and words at the end of the
    /// image, are read without a panic.
    #[test]
    fn raw_thumb_scans_accept_tiny_images() {
        for length in [2, 6, 0x22, 0x41] {
            let mut code = vec![0u8; length];
            code[..2].copy_from_slice(&0x4770u16.to_le_bytes());
            if length > 0x20 {
                code[length - 4..length - 2].copy_from_slice(&0xb500u16.to_le_bytes());
            }
            let candidates = addresses(&raw_thumb_candidates(&code, 0, "tiny", raw_tables()));
            assert!(candidates.contains(&0), "{length}: {candidates:x?}");
        }
    }
}
