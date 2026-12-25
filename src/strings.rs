//! Pinned string index for one stored native image.
//!
//! The file offset, byte length, and bytes of every row are observed. The
//! claim that those bytes form a string, its encoding, and its boundaries are
//! inferred from byte patterns and loader metadata, and each row says how
//! strong that evidence is.

use std::{
    collections::HashMap,
    fs::{self, File, OpenOptions},
    io::{BufReader, BufWriter, ErrorKind, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    nav_format::{self, Layout, Opened, Region, Source, ViewOrigin},
    references,
    store::{Materialization, is_redirect, object_directory, open_snapshot, validate_binary_id},
};

pub const STRING_INDEX_SCHEMA_VERSION: u32 = 1;
/// Identifies the scanner rules. A change to which bytes become rows needs a
/// new profile so existing index IDs keep their original contents.
///
/// v2 scans the bytes outside executable regions first and the executable
/// regions after them with the rows that are left, so a large code section
/// no longer fills the rows before read-only data is reached (issue #39),
/// and each stored region says whether every run in it was stored. v1
/// scanned in file order and stopped at the first run with no room.
pub const STRING_PROFILE: &str = "native-strings-v2";
/// Laid-out Wii U RPX/RPL string indexes use a distinct profile so indexes
/// scanned from raw compressed bytes under `STRING_PROFILE` are not reused.
const WIIU_RPX_STRING_PROFILE: &str = "native-strings-v2-wiiu-rpx";

pub(crate) fn expected_profile(root: &Path, binary_id: &str) -> &'static str {
    let is_rpx = object_directory(root, binary_id, false)
        .ok()
        .is_some_and(|dir| crate::wiiu_rpx::is_wiiu_rpx_file(&dir.join("input.bin")));
    if is_rpx {
        WIIU_RPX_STRING_PROFILE
    } else {
        STRING_PROFILE
    }
}
pub const MAX_STRING_PAGE: usize = 256;
pub const MAX_STRING_REFERENCE_STRINGS: usize = 32;
/// Bound on `limit * max_references` for one string reference page, so the
/// largest page stays well inside one bounded response.
pub const MAX_STRING_REFERENCE_ROWS: usize = 1024;
pub const MIN_INDEXED_CHARS: usize = 4;
/// Longer text is stored as a prefix. The byte length still covers the run.
pub const MAX_TEXT_BYTES: usize = 256;
/// Rows of one index, of every kind together. Runs outside executable
/// regions are stored first; runs inside them take the rows that are left.
pub const MAX_STRINGS: usize = 1_000_000;
pub const MAX_SCAN_BYTES: u64 = 2 * 1024 * 1024 * 1024;
const MAX_STORED_REGIONS: usize = 4096;
const MAX_QUERY_BYTES: usize = 256;
const ROWS_PER_CHUNK: usize = 1024;
const ROW_HEADER_BYTES: usize = 31;
const MAX_MANIFEST_BYTES: u64 = 4 * 1024 * 1024;
const TRAILER_MAGIC: &[u8; 8] = b"ZWORDS01";
const TRAILER_BYTES: u64 = 16;
const NO_REGION: u16 = u16::MAX;
const NO_ADDRESS: u64 = u64::MAX;
const MAX_INDEX_FILES: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Encoding {
    /// Printable 7-bit bytes, tab, line feed, and carriage return.
    Ascii,
    /// A run that also contains well-formed multi-byte UTF-8 scalars.
    Utf8,
    /// 16-bit little-endian units in U+0009, U+000A, U+000D, U+0020..U+007E
    /// and U+00A0..U+00FF.
    Utf16le,
}

impl std::str::FromStr for Encoding {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "ascii" => Ok(Self::Ascii),
            "utf8" => Ok(Self::Utf8),
            "utf16le" => Ok(Self::Utf16le),
            _ => Err("expected ascii, utf8, or utf16le".to_owned()),
        }
    }
}

/// Why the bytes are believed to be a string, strongest first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StringEvidence {
    /// NUL-terminated run in a loaded region that is neither writable nor code.
    TerminatedReadOnlyData,
    /// NUL-terminated run in a loaded writable region.
    TerminatedWritableData,
    /// Loaded data run that is not followed by a NUL terminator.
    UnterminatedData,
    /// Run inside an executable section or segment. Often instruction bytes.
    ExecutableRegion,
    /// Run in file bytes that no section or segment maps.
    UnmappedFileBytes,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Confidence {
    High,
    Medium,
    Low,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StringStatus {
    /// Every byte of the image was scanned with a parsed layout.
    Complete,
    /// A scan or row budget was reached, or the layout was not fully parsed.
    Partial,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StringCoverage {
    pub image_bytes: u64,
    pub scanned_bytes: u64,
    pub strings: usize,
    pub ascii: usize,
    pub utf8: usize,
    pub utf16le: usize,
    pub terminated_read_only_data: usize,
    pub terminated_writable_data: usize,
    pub unterminated_data: usize,
    pub executable_region: usize,
    pub unmapped_file_bytes: usize,
    pub truncated_texts: usize,
    pub min_chars: usize,
    pub max_text_bytes: usize,
    /// The row or scan budget left runs out: the two offsets below say
    /// which runs and from where.
    pub budget_limited: bool,
    /// Every run outside executable regions (every evidence class but
    /// `executable_region`) that starts before this file offset is stored.
    /// Absent when all of them are.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data_complete_before_file_offset: Option<u64>,
    /// Every run inside executable regions that starts before this file
    /// offset is stored. These runs are scanned after all the others and
    /// take the rows they leave. Absent when all of them are stored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub executable_complete_before_file_offset: Option<u64>,
    /// The budgets that left runs out, when `budget_limited`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bounded_by: Vec<ScanBound>,
}

/// A budget of one string scan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScanBound {
    /// [`MAX_STRINGS`] rows were stored.
    MaxRows,
    /// The image is larger than [`MAX_SCAN_BYTES`].
    MaxScanBytes,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StringMetadata {
    pub schema_version: u32,
    pub profile: String,
    pub binary_id: String,
    pub status: StringStatus,
    pub format: String,
    pub architecture: String,
    /// `binary` when row offsets index the stored file, `universal_parent`
    /// when they index the parent of a selected Mach-O slice.
    pub file_offset_base: String,
    pub coverage: StringCoverage,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct StringIndex {
    pub index_id: String,
    #[serde(flatten)]
    pub metadata: StringMetadata,
}

/// A stored object that is not one thin ELF, PE, or Mach-O image.
#[derive(Debug, Clone, Serialize)]
pub struct Unsupported {
    pub status: &'static str,
    pub binary_id: String,
    pub message: String,
}

#[derive(Debug, Serialize)]
#[serde(untagged)]
#[allow(clippy::large_enum_variant)]
pub enum StringBuild {
    Built(StringIndex),
    Unsupported(Unsupported),
}

#[derive(Debug, Clone, Serialize)]
pub struct StringRow {
    /// Position of the row in the whole index, ordered by file offset.
    pub ordinal: usize,
    pub file_offset: u64,
    /// Preferred virtual address of the first byte when a loader maps it.
    pub address: Option<u64>,
    pub section: Option<String>,
    pub segment: Option<String>,
    pub encoding: Encoding,
    /// Bytes in the run, excluding any terminator.
    pub byte_length: u64,
    pub chars: u32,
    pub nul_terminated: bool,
    pub evidence: StringEvidence,
    pub confidence: Confidence,
    pub text: String,
    pub text_truncated: bool,
}

#[derive(Debug, Serialize)]
pub struct Provenance {
    pub observed: &'static [&'static str],
    pub inferred: &'static [&'static str],
}

const PROVENANCE: Provenance = Provenance {
    observed: &[
        "file_offset",
        "byte_length",
        "text bytes",
        "nul_terminated",
        "section",
        "segment",
        "address (from loader tables)",
    ],
    inferred: &["encoding", "string boundaries", "evidence", "confidence"],
};

#[derive(Debug, Serialize)]
pub struct StringPage {
    pub status: StringStatus,
    pub index: StringIndex,
    pub provenance: Provenance,
    pub offset: usize,
    pub total: usize,
    pub next_offset: Option<usize>,
    pub strings: Vec<StringRow>,
    /// Set when a deadline stopped an exact search before the last row:
    /// `total` then counts the matches in the rows scanned.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stopped: Option<ScanStop>,
    /// Set when the query names a section: whether the index holds every
    /// run that starts in it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub section_coverage: Option<SectionCoverage>,
}

/// Whether a string index holds every run of the section or segment a
/// query names.
#[derive(Debug, Clone, Serialize)]
pub struct SectionCoverage {
    pub section: String,
    /// Stored sections and segments with that name (a segment name also
    /// selects the sections inside it).
    pub regions: usize,
    pub status: SectionStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<&'static str>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SectionStatus {
    /// Every run that starts in the named regions is in the index.
    Complete,
    /// The scan left out runs that start in a named region.
    Partial,
    /// No section or segment of the image has the name.
    NotFound,
}

const SECTION_PARTIAL: &str = "The string index left out runs that start in this section \
     (coverage.data_complete_before_file_offset and \
     coverage.executable_complete_before_file_offset give the file offsets they start from), so \
     a string missing here is not evidence of absence. search_bytes (CLI: search-bytes \
     --section NAME) reads every byte of the section.";
const SECTION_NOT_FOUND: &str = "No indexed section or segment has this exact name.";

/// The coverage of the section `query` names, from the stored regions.
fn section_coverage(
    query: &StringQuery,
    regions: &[StoredRegion],
    status: StringStatus,
) -> Option<SectionCoverage> {
    let wanted = query.section.as_ref()?;
    let named: Vec<&StoredRegion> = regions
        .iter()
        .filter(|region| region.named(wanted))
        .collect();
    // An index from before per-region coverage is complete only as a whole.
    let complete = |region: &&StoredRegion| {
        region
            .rows_complete
            .unwrap_or(status == StringStatus::Complete)
    };
    let (status, note) = if named.is_empty() {
        (SectionStatus::NotFound, Some(SECTION_NOT_FOUND))
    } else if named.iter().all(complete) {
        (SectionStatus::Complete, None)
    } else {
        (SectionStatus::Partial, Some(SECTION_PARTIAL))
    };
    Some(SectionCoverage {
        section: wanted.clone(),
        regions: named.len(),
        status,
        note,
    })
}

/// Where a deadline stopped an exact search.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ScanStop {
    pub rows_scanned: usize,
    pub rows_total: usize,
}

/// A page offset past the last matching string. The only paging error a
/// caller may treat as an empty page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OffsetPastEnd {
    pub total: usize,
}

impl std::fmt::Display for OffsetPastEnd {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "string offset exceeds total {}", self.total)
    }
}

impl std::error::Error for OffsetPastEnd {}

/// Row filters. All supplied filters must match.
#[derive(Debug, Clone, Default)]
pub struct StringQuery {
    /// Substring of the stored text prefix.
    pub contains: Option<String>,
    pub ignore_case: bool,
    /// Minimum decoded characters. Values below the indexed minimum match all.
    pub min_chars: usize,
    pub encoding: Option<Encoding>,
    /// Exact section or segment name.
    pub section: Option<String>,
    /// Preferred virtual address inside the run.
    pub address: Option<u64>,
}

impl StringQuery {
    fn validate(&self) -> Result<()> {
        for text in [&self.contains, &self.section].into_iter().flatten() {
            ensure!(
                !text.is_empty() && text.len() <= MAX_QUERY_BYTES,
                "string filters must be 1..={MAX_QUERY_BYTES} bytes"
            );
        }
        Ok(())
    }

    fn is_unfiltered(&self) -> bool {
        self.contains.is_none()
            && self.min_chars <= MIN_INDEXED_CHARS
            && self.encoding.is_none()
            && self.section.is_none()
            && self.address.is_none()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoredRegion {
    name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    segment: Option<String>,
    section: bool,
    /// Whether every run that starts in the region's file bytes was
    /// stored. Absent in indexes built before profile v2.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    rows_complete: Option<bool>,
}

impl StoredRegion {
    /// A section filter selects a region by its own name or its segment's.
    fn named(&self, wanted: &str) -> bool {
        self.name == wanted || self.segment.as_deref() == Some(wanted)
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct Chunk {
    offset: u64,
    bytes: u32,
    rows: u32,
    first_file_offset: u64,
    last_file_offset: u64,
    sha256: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct Manifest {
    metadata: StringMetadata,
    regions: Vec<StoredRegion>,
    chunks: Vec<Chunk>,
}

#[derive(Debug, Clone)]
struct Row {
    file_offset: u64,
    address: u64,
    byte_length: u32,
    chars: u32,
    region: u16,
    encoding: Encoding,
    nul_terminated: bool,
    truncated: bool,
    evidence: StringEvidence,
    /// Exact-size text: a million rows are held at once while an index is
    /// built.
    text: Box<str>,
}

impl Row {
    fn encode(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.file_offset.to_le_bytes());
        out.extend_from_slice(&self.address.to_le_bytes());
        out.extend_from_slice(&self.byte_length.to_le_bytes());
        out.extend_from_slice(&self.chars.to_le_bytes());
        out.extend_from_slice(&self.region.to_le_bytes());
        out.push(match self.encoding {
            Encoding::Ascii => 0,
            Encoding::Utf8 => 1,
            Encoding::Utf16le => 2,
        });
        out.push(u8::from(self.nul_terminated) | u8::from(self.truncated) << 1);
        out.push(match self.evidence {
            StringEvidence::TerminatedReadOnlyData => 0,
            StringEvidence::TerminatedWritableData => 1,
            StringEvidence::UnterminatedData => 2,
            StringEvidence::ExecutableRegion => 3,
            StringEvidence::UnmappedFileBytes => 4,
        });
        out.extend_from_slice(&(self.text.len() as u16).to_le_bytes());
        out.extend_from_slice(self.text.as_bytes());
    }

    fn decode(bytes: &[u8], regions: usize) -> Result<(Self, usize)> {
        ensure!(bytes.len() >= ROW_HEADER_BYTES, "truncated string row");
        let text_len = u16::from_le_bytes([bytes[29], bytes[30]]) as usize;
        let end = ROW_HEADER_BYTES + text_len;
        ensure!(
            text_len <= MAX_TEXT_BYTES && bytes.len() >= end,
            "invalid string row text length"
        );
        let region = u16::from_le_bytes([bytes[24], bytes[25]]);
        let flags = bytes[27];
        ensure!(
            (region == NO_REGION || (region as usize) < regions) && flags < 4,
            "invalid string row region or flags"
        );
        let row = Self {
            file_offset: u64::from_le_bytes(bytes[..8].try_into()?),
            address: u64::from_le_bytes(bytes[8..16].try_into()?),
            byte_length: u32::from_le_bytes(bytes[16..20].try_into()?),
            chars: u32::from_le_bytes(bytes[20..24].try_into()?),
            region,
            encoding: match bytes[26] {
                0 => Encoding::Ascii,
                1 => Encoding::Utf8,
                2 => Encoding::Utf16le,
                _ => anyhow::bail!("invalid string row encoding"),
            },
            nul_terminated: flags & 1 != 0,
            truncated: flags & 2 != 0,
            evidence: match bytes[28] {
                0 => StringEvidence::TerminatedReadOnlyData,
                1 => StringEvidence::TerminatedWritableData,
                2 => StringEvidence::UnterminatedData,
                3 => StringEvidence::ExecutableRegion,
                4 => StringEvidence::UnmappedFileBytes,
                _ => anyhow::bail!("invalid string row evidence"),
            },
            text: std::str::from_utf8(&bytes[ROW_HEADER_BYTES..end])?.into(),
        };
        Ok((row, end))
    }

    fn key(&self) -> (u64, Encoding) {
        (self.file_offset, self.encoding)
    }

    fn present(&self, ordinal: usize, regions: &[StoredRegion]) -> StringRow {
        let region = regions.get(self.region as usize);
        let (section, segment) = match region {
            Some(region) if region.section => (Some(region.name.clone()), region.segment.clone()),
            Some(region) => (None, Some(region.name.clone())),
            None => (None, None),
        };
        StringRow {
            ordinal,
            file_offset: self.file_offset,
            address: (self.address != NO_ADDRESS).then_some(self.address),
            section,
            segment,
            encoding: self.encoding,
            byte_length: u64::from(self.byte_length),
            chars: self.chars,
            nul_terminated: self.nul_terminated,
            evidence: self.evidence,
            confidence: match (self.evidence, self.nul_terminated) {
                (StringEvidence::TerminatedReadOnlyData, _) => Confidence::High,
                (StringEvidence::TerminatedWritableData, _)
                | (StringEvidence::UnmappedFileBytes, true) => Confidence::Medium,
                _ => Confidence::Low,
            },
            text: self.text.to_string(),
            text_truncated: self.truncated,
        }
    }
}

/// One accepted run, in image-relative coordinates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Found {
    pub offset: u64,
    pub byte_length: u64,
    pub chars: u32,
    pub encoding: Encoding,
    pub nul_terminated: bool,
    pub text: String,
    pub truncated: bool,
}

#[derive(Default)]
struct Run {
    active: bool,
    start: u64,
    bytes: u64,
    chars: u32,
    visible: u32,
    wide: bool,
    text: String,
    truncated: bool,
}

impl Run {
    fn accept(&mut self, at: u64, bytes: u64, c: char) {
        if !self.active {
            // Keep the text buffer: most runs are too short to store, and
            // a new buffer for each was an allocation per run.
            let mut text = std::mem::take(&mut self.text);
            text.clear();
            *self = Self {
                active: true,
                start: at,
                text,
                ..Self::default()
            };
        }
        self.bytes += bytes;
        self.chars = self.chars.saturating_add(1);
        if !c.is_whitespace() {
            self.visible = self.visible.saturating_add(1);
        }
        self.wide |= !c.is_ascii();
        if !self.truncated && self.text.len() + c.len_utf8() <= MAX_TEXT_BYTES {
            self.text.push(c);
        } else {
            self.truncated = true;
        }
    }

    fn finish(&mut self, nul: bool, utf16: bool, out: &mut Vec<Found>) {
        if self.active && self.visible as usize >= MIN_INDEXED_CHARS {
            out.push(Found {
                offset: self.start,
                byte_length: self.bytes,
                chars: self.chars,
                encoding: if utf16 {
                    Encoding::Utf16le
                } else if self.wide {
                    Encoding::Utf8
                } else {
                    Encoding::Ascii
                },
                nul_terminated: nul,
                // An exact copy: a stored row holds no spare capacity.
                text: self.text.as_str().to_owned(),
                truncated: self.truncated,
            });
        }
        self.active = false;
    }
}

fn narrow_text(byte: u8) -> bool {
    matches!(byte, 0x20..=0x7e | b'\t' | b'\n' | b'\r')
}

#[derive(Default)]
struct Wide {
    run: Run,
    low: Option<u8>,
}

/// Streaming scanner. Feed every byte of the image once, in order.
#[derive(Default)]
pub(crate) struct Scanner {
    narrow: Run,
    pending: [u8; 4],
    pending_len: usize,
    pending_need: usize,
    pending_range: (u8, u8),
    /// Offset of the lead byte of the pending UTF-8 sequence.
    pending_start: u64,
    wide: [Wide; 2],
    pub found: Vec<Found>,
}

impl Scanner {
    pub fn push(&mut self, offset: u64, byte: u8) {
        self.push_narrow(offset, byte);
        let parity = (offset & 1) as usize;
        // A byte is the low half of a unit at its own parity and the high
        // half of the unit that started one byte earlier.
        if let Some(low) = self.wide[1 - parity].low.take() {
            let machine = &mut self.wide[1 - parity];
            let accepted = (byte == 0 && (narrow_text(low) || low >= 0xa0)).then_some(low as char);
            match accepted {
                Some(c) => machine.run.accept(offset - 1, 2, c),
                None => machine
                    .run
                    .finish(byte == 0 && low == 0, true, &mut self.found),
            }
        }
        self.wide[parity].low = Some(byte);
    }

    fn push_narrow(&mut self, offset: u64, byte: u8) {
        if self.pending_need > 0 {
            if (self.pending_range.0..=self.pending_range.1).contains(&byte) {
                self.pending[self.pending_len] = byte;
                self.pending_len += 1;
                self.pending_need -= 1;
                self.pending_range = (0x80, 0xbf);
                if self.pending_need == 0 {
                    let length = self.pending_len;
                    self.pending_len = 0;
                    let decoded = std::str::from_utf8(&self.pending[..length])
                        .ok()
                        .and_then(|text| text.chars().next())
                        .filter(|c| !c.is_control());
                    match decoded {
                        Some(c) => self
                            .narrow
                            .accept(offset + 1 - length as u64, length as u64, c),
                        None => self.narrow.finish(false, false, &mut self.found),
                    }
                }
                return;
            }
            // The incomplete sequence ends the run before its lead byte.
            self.pending_need = 0;
            self.pending_len = 0;
            self.narrow.finish(false, false, &mut self.found);
        }
        if narrow_text(byte) {
            self.narrow.accept(offset, 1, byte as char);
            return;
        }
        // Well-formed UTF-8 lead bytes and the range of their second byte.
        let sequence = match byte {
            0xc2..=0xdf => Some((1, (0x80, 0xbf))),
            0xe0 => Some((2, (0xa0, 0xbf))),
            0xe1..=0xec | 0xee..=0xef => Some((2, (0x80, 0xbf))),
            0xed => Some((2, (0x80, 0x9f))),
            0xf0 => Some((3, (0x90, 0xbf))),
            0xf1..=0xf3 => Some((3, (0x80, 0xbf))),
            0xf4 => Some((3, (0x80, 0x8f))),
            _ => None,
        };
        match sequence {
            Some((need, range)) => {
                self.pending[0] = byte;
                self.pending_len = 1;
                self.pending_need = need;
                self.pending_range = range;
                self.pending_start = offset;
            }
            None => self.narrow.finish(byte == 0, false, &mut self.found),
        }
    }

    pub fn finish(&mut self) {
        self.pending_need = 0;
        self.pending_len = 0;
        self.narrow.finish(false, false, &mut self.found);
        for machine in &mut self.wide {
            machine.low = None;
            machine.run.finish(false, true, &mut self.found);
        }
    }

    /// After the bytes before `at` were pushed: the smallest offset at
    /// which a run not yet in `found` may start. That is the start of an
    /// open run, of a pending UTF-8 sequence, or of a UTF-16 unit whose
    /// low byte was the last byte pushed.
    fn earliest_open(&self, at: u64) -> u64 {
        self.earliest_open_from(at, 0)
    }

    /// The lead bytes restore the scanner state at a range boundary, but
    /// a run starting there belongs to a different range.
    fn earliest_open_from(&self, at: u64, from: u64) -> u64 {
        let mut first = at.saturating_sub(1);
        if self.narrow.active && self.narrow.start >= from {
            first = first.min(self.narrow.start);
        }
        if self.pending_need > 0 && self.pending_start >= from {
            first = first.min(self.pending_start);
        }
        for machine in &self.wide {
            if machine.run.active && machine.run.start >= from {
                first = first.min(machine.run.start);
            }
        }
        first
    }
}

struct Resolver {
    stored: Vec<StoredRegion>,
    /// (start, end, stored index, region) sorted by start.
    sections: Vec<(u64, u64, u16, Region)>,
    segments: Vec<(u64, u64, u16, Region)>,
}

impl Resolver {
    fn new(layout: Option<&Layout>, warnings: &mut Vec<String>) -> Self {
        let mut resolver = Self {
            stored: Vec::new(),
            sections: Vec::new(),
            segments: Vec::new(),
        };
        let Some(layout) = layout else {
            return resolver;
        };
        let mut skipped = 0_usize;
        for (regions, section) in [(&layout.sections, true), (&layout.segments, false)] {
            let mut sorted: Vec<&Region> = regions.iter().collect();
            sorted.sort_by_key(|region| region.file_offset);
            let mut previous_end = 0_u64;
            for region in sorted {
                let Some(end) = region.file_offset.checked_add(region.file_size) else {
                    skipped += 1;
                    continue;
                };
                // Lookups assume disjoint ranges. Keep the first of an overlap.
                if region.file_offset < previous_end || resolver.stored.len() >= MAX_STORED_REGIONS
                {
                    skipped += 1;
                    continue;
                }
                previous_end = end;
                let index = resolver.stored.len() as u16;
                resolver.stored.push(StoredRegion {
                    name: region.name.clone(),
                    segment: region.segment.clone(),
                    section,
                    rows_complete: None,
                });
                let entry = (region.file_offset, end, index, region.clone());
                if section {
                    resolver.sections.push(entry);
                } else {
                    resolver.segments.push(entry);
                }
            }
        }
        if skipped > 0 {
            warnings.push(format!(
                "{skipped} overlapping or excess file regions were not used to label rows"
            ));
        }
        resolver
    }

    fn find(list: &[(u64, u64, u16, Region)], offset: u64) -> Option<&(u64, u64, u16, Region)> {
        let after = list.partition_point(|entry| entry.0 <= offset);
        list[..after].last().filter(|entry| offset < entry.1)
    }

    /// Returns the stored region index, mapped address, and evidence class.
    fn classify(&self, offset: u64, nul_terminated: bool) -> (u16, u64, StringEvidence) {
        let section = Self::find(&self.sections, offset);
        let segment = Self::find(&self.segments, offset);
        let address = |entry: &(u64, u64, u16, Region)| {
            entry
                .3
                .address
                .and_then(|base| base.checked_add(offset - entry.0))
        };
        let mapped = section
            .and_then(address)
            .or(segment.and_then(address))
            .unwrap_or(NO_ADDRESS);
        let label = section.or(segment).map_or(NO_REGION, |entry| entry.2);
        // A section's own flags are more specific than its segment's. The
        // sections of a relocatable object are loaded but have no address yet.
        let Some(owner) = section
            .filter(|entry| entry.3.loaded)
            .or(segment.filter(|entry| entry.3.loaded))
        else {
            return (label, NO_ADDRESS, StringEvidence::UnmappedFileBytes);
        };
        let flags = (owner.3.executable, owner.3.writable);
        let evidence = match (flags, nul_terminated) {
            ((true, _), _) => StringEvidence::ExecutableRegion,
            (_, false) => StringEvidence::UnterminatedData,
            ((false, true), true) => StringEvidence::TerminatedWritableData,
            ((false, false), true) => StringEvidence::TerminatedReadOnlyData,
        };
        (label, mapped, evidence)
    }

    /// The file ranges below `limit` in which a run is classified as an
    /// executable-region run, merged and in order. Between two adjacent
    /// region boundaries the class does not change.
    fn executable_ranges(&self, limit: u64) -> Vec<(u64, u64)> {
        let mut points: Vec<u64> = self
            .sections
            .iter()
            .chain(&self.segments)
            .flat_map(|entry| [entry.0.min(limit), entry.1.min(limit)])
            .collect();
        points.sort_unstable();
        points.dedup();
        let mut ranges: Vec<(u64, u64)> = Vec::new();
        for pair in points.windows(2) {
            let (start, end) = (pair[0], pair[1]);
            if self.classify(start, false).2 != StringEvidence::ExecutableRegion {
                continue;
            }
            match ranges.last_mut() {
                Some(last) if last.1 == start => last.1 = end,
                _ => ranges.push((start, end)),
            }
        }
        ranges
    }

    /// Mark each stored region with whether every run that starts in its
    /// file bytes was stored.
    fn mark_complete(&mut self, scan: &ScanRows) {
        let mut complete = vec![true; self.stored.len()];
        for (start, end, index, _) in self.sections.iter().chain(&self.segments) {
            complete[*index as usize] = scan.range_complete(*start, *end);
        }
        for (region, complete) in self.stored.iter_mut().zip(complete) {
            region.rows_complete = Some(complete);
        }
    }
}

/// Bytes read before a range so the scanner's state at the range matches
/// one pass from the start of the image: a UTF-8 sequence is at most four
/// bytes and a UTF-16 unit two, so a few bytes settle every state machine,
/// and each run that starts in the range is found as that pass finds it.
const RANGE_LEAD_BYTES: u64 = 16;
/// Step of the reads past the end of a range that finish its open runs.
const RANGE_TAIL_STEP: u64 = 4096;

/// The rows of one scan and the runs it left out. Offsets are relative to
/// the image (`Source` offsets).
struct ScanRows {
    rows: Vec<Row>,
    scanned_bytes: u64,
    /// The image bytes the scan could read: its size, or the byte budget.
    limit: u64,
    size: u64,
    /// The executable ranges below `limit`. Everything else below `limit`
    /// is data.
    code: Vec<(u64, u64)>,
    data_complete_before: Option<u64>,
    code_complete_before: Option<u64>,
    bounded_by: Vec<ScanBound>,
}

impl ScanRows {
    /// Whether every run that starts in `[start, end)` was stored.
    fn range_complete(&self, start: u64, end: u64) -> bool {
        if start >= end {
            return true;
        }
        if self.limit < self.size && end > self.limit {
            return false;
        }
        let code_bytes = |from: u64, to: u64| -> u64 {
            self.code
                .iter()
                .map(|&(start, end)| to.min(end).saturating_sub(from.max(start)))
                .sum()
        };
        let missing_code = self.code_complete_before.is_some_and(|before| {
            let from = start.max(before);
            from < end && code_bytes(from, end) > 0
        });
        let missing_data = self.data_complete_before.is_some_and(|before| {
            let from = start.max(before);
            from < end && code_bytes(from, end) < end - from
        });
        !(missing_code || missing_data)
    }
}

/// The parts of `[0, limit)` outside the sorted, disjoint `ranges`.
fn gaps(ranges: &[(u64, u64)], limit: u64) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    let mut at = 0;
    for &(start, end) in ranges {
        if at < start {
            out.push((at, start));
        }
        at = at.max(end);
    }
    if at < limit {
        out.push((at, limit));
    }
    out
}

fn lower(slot: &mut Option<u64>, offset: u64) {
    *slot = Some(slot.map_or(offset, |old| old.min(offset)));
}

/// How the scan of one range ended.
struct RangeScan {
    /// Bytes of the range read.
    scanned: u64,
    /// The offset from which the range's runs are missing.
    missing_from: Option<u64>,
    /// A run found no room in the rows.
    full: bool,
}

/// Store the found runs that start in `[start, end)`, in offset order.
/// Returns the offset from which runs are missing when one finds no room.
fn admit_found(
    scanner: &mut Scanner,
    at: u64,
    (start, end): (u64, u64),
    admit: &mut dyn FnMut(Found) -> bool,
) -> Option<u64> {
    scanner.found.sort_by_key(|item| item.offset);
    let open = scanner.earliest_open(at);
    for item in scanner.found.drain(..) {
        if !(start..end).contains(&item.offset) {
            continue;
        }
        let offset = item.offset;
        if !admit(item) {
            return Some(offset.min(open).max(start));
        }
    }
    None
}

/// Scan the runs that start in `[start, end)`: read a few bytes before it
/// (see [`RANGE_LEAD_BYTES`]), the range, and past its end until every run
/// that started in it has ended, as one pass over the image would.
fn scan_range(
    source: &mut Source,
    buffer: &mut [u8],
    range: (u64, u64),
    limit: u64,
    settled_before: &mut u64,
    admit: &mut dyn FnMut(Found) -> bool,
) -> Result<RangeScan> {
    let (start, end) = range;
    let mut scanner = Scanner::default();
    let mut at = start.saturating_sub(RANGE_LEAD_BYTES);
    // At a byte cutoff v2 also reports a range as partial when a run
    // from its lead bytes reaches the cutoff. For those images only, keep
    // that check until an earlier range has already settled the run or
    // recorded an earlier cutoff for this pass.
    let from = if limit < source.size && start > *settled_before {
        0
    } else {
        start
    };
    while at < limit && (at < end || scanner.earliest_open_from(at, from) < end) {
        let room = if at < end {
            end - at
        } else {
            (limit - at).min(RANGE_TAIL_STEP)
        };
        let want = room.min(buffer.len() as u64) as usize;
        let read = source.read_into(at, &mut buffer[..want])?;
        ensure!(read == want, "image ended during the string scan");
        for (index, byte) in buffer[..read].iter().enumerate() {
            scanner.push(at + index as u64, *byte);
        }
        at += read as u64;
        if let Some(missing) = admit_found(&mut scanner, at, range, admit) {
            return Ok(RangeScan {
                scanned: at.min(end).saturating_sub(start),
                missing_from: Some(missing),
                full: true,
            });
        }
    }
    let mut done = RangeScan {
        scanned: end - start,
        missing_from: None,
        full: false,
    };
    let open = scanner.earliest_open(at);
    if at == limit && open < end {
        if at >= source.size {
            // The end of the image ends the open runs, as at the end of
            // one pass.
            scanner.finish();
            if let Some(missing) = admit_found(&mut scanner, at, range, admit) {
                done.missing_from = Some(missing);
                done.full = true;
            }
        } else {
            // The byte budget ended the scan inside open runs.
            done.missing_from = Some(open.max(start));
            // Later ranges cannot lower this pass's missing offset.
            *settled_before = limit;
        }
    } else {
        *settled_before = (*settled_before).max(open);
    }
    Ok(done)
}

/// Bounds of one scan. Tests lower them to reach the budget states.
#[derive(Clone, Copy)]
pub(crate) struct ScanLimits {
    pub max_rows: usize,
    pub max_bytes: u64,
}

pub(crate) const SCAN_LIMITS: ScanLimits = ScanLimits {
    max_rows: MAX_STRINGS,
    max_bytes: MAX_SCAN_BYTES,
};

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn index_path(directory: &Path, index_id: &str) -> PathBuf {
    directory.join(format!("strings-{index_id}.bin"))
}

fn unsupported(binary_id: &str, message: impl Into<String>) -> StringBuild {
    StringBuild::Unsupported(Unsupported {
        status: "unsupported",
        binary_id: binary_id.to_owned(),
        message: message.into(),
    })
}

/// Scan a stored native image and publish its string index. Building again
/// returns the same index ID.
pub fn build(root: &Path, binary_id: &str) -> Result<StringBuild> {
    validate_binary_id(binary_id)?;
    let snapshot = open_snapshot(root, binary_id)?;
    build_with_snapshot(root, binary_id, &snapshot)
}

/// Build from a path the caller already verified for this binary ID.
pub fn build_with_snapshot(root: &Path, binary_id: &str, snapshot: &Path) -> Result<StringBuild> {
    build_with_limits(root, binary_id, snapshot, SCAN_LIMITS)
}

/// Which runs a full row budget left out, in file offsets of the rows.
fn row_budget_warning(scan: &ScanRows, max_rows: usize, base: u64) -> String {
    let code = scan.code_complete_before.map(|at| base + at);
    match scan.data_complete_before.map(|at| base + at) {
        Some(data) => {
            let code = code.map_or_else(String::new, |code| {
                format!(
                    ", and so are the runs inside executable regions from file offset {code} on"
                )
            });
            format!(
                "the {max_rows} rows of the budget were full before every run outside executable \
                 regions was stored, so those from file offset {data} on are missing{code}"
            )
        }
        None => format!(
            "the {max_rows} rows of the budget were full, so runs inside executable regions from \
             file offset {} on are missing; every run outside them, scanned first, is stored",
            code.unwrap_or(base + scan.limit)
        ),
    }
}

/// Everything one scan of an image produces before it is published.
struct Scanned {
    layout: Option<Layout>,
    warnings: Vec<String>,
    regions: Vec<StoredRegion>,
    scan: ScanRows,
}

/// Parse the layout and scan the bytes of one image. `Ok(None)` means the
/// bytes are not an ELF, PE, or thin Mach-O image. A layout that cannot be
/// parsed is not an error: the rows then carry file offsets only.
fn scan_image(source: &mut Source, limits: ScanLimits) -> Result<Option<Scanned>> {
    let mut warnings = Vec::new();
    let layout = match nav_format::parse(source) {
        Ok(Some(layout)) => Some(layout),
        Ok(None) => return Ok(None),
        Err(error) => {
            warnings.push(format!(
                "image layout could not be parsed, rows carry file offsets only: {error:#}"
            ));
            None
        }
    };
    if let Some(layout) = &layout {
        warnings.extend(layout.warnings.iter().take(16).cloned());
    }
    let mut resolver = Resolver::new(layout.as_ref(), &mut warnings);
    let scan = scan(source, &resolver, limits)?;
    let base = source.base;
    if scan.bounded_by.contains(&ScanBound::MaxScanBytes) {
        warnings.push(format!(
            "the scan stopped at its budget of {} bytes of {}, so strings from file offset {} \
             on are missing",
            limits.max_bytes,
            source.size,
            base + scan.limit
        ));
    }
    if scan.bounded_by.contains(&ScanBound::MaxRows) {
        warnings.push(row_budget_warning(&scan, limits.max_rows, base));
    }
    resolver.mark_complete(&scan);
    Ok(Some(Scanned {
        layout,
        warnings,
        regions: resolver.stored,
        scan,
    }))
}

pub(crate) fn build_with_limits(
    root: &Path,
    binary_id: &str,
    snapshot: &Path,
    limits: ScanLimits,
) -> Result<StringBuild> {
    validate_binary_id(binary_id)?;
    // A kernel collection member keeps the collection's file offsets and
    // addresses, so the collection header maps its strings: the index of a
    // fileset view holds the collection's strings at their true addresses,
    // with file offsets into the collection. A relocatable object is listed
    // as it is stored (observed section offsets), not through its layout.
    let source = nav_format::resolve_observed(root, snapshot)?;
    if matches!(source, crate::native_view::ImageSource::FilesetX1 { .. }) {
        // Indexing the parent would otherwise skip the V2 eligibility check.
        source.open()?.verify_fileset_x1_view(binary_id)?;
    }
    let opened = match source {
        crate::native_view::ImageSource::Fileset { parent, .. }
        | crate::native_view::ImageSource::FilesetX1 { parent, .. } => {
            nav_format::open_source(crate::native_view::ImageSource::Native(parent))?
        }
        source => nav_format::open_source(source)?,
    };
    let (mut source, origin) = match opened {
        Opened::Image(source, origin) => (source, origin),
        Opened::Unsupported(message) => return Ok(unsupported(binary_id, message)),
    };
    let Some(Scanned {
        layout,
        warnings,
        regions,
        scan,
    }) = scan_image(&mut source, limits)?
    else {
        return Ok(unsupported(
            binary_id,
            "The stored object is not an ELF, PE, or thin Mach-O image. For archives and \
             containers, materialize a member first.",
        ));
    };
    let rows = scan.rows;
    let budget_limited = !scan.bounded_by.is_empty();
    let mut coverage = StringCoverage {
        image_bytes: source.size,
        scanned_bytes: scan.scanned_bytes,
        strings: rows.len(),
        ascii: 0,
        utf8: 0,
        utf16le: 0,
        terminated_read_only_data: 0,
        terminated_writable_data: 0,
        unterminated_data: 0,
        executable_region: 0,
        unmapped_file_bytes: 0,
        truncated_texts: 0,
        min_chars: MIN_INDEXED_CHARS,
        max_text_bytes: MAX_TEXT_BYTES,
        budget_limited,
        data_complete_before_file_offset: scan.data_complete_before.map(|at| source.base + at),
        executable_complete_before_file_offset: scan
            .code_complete_before
            .map(|at| source.base + at),
        bounded_by: scan.bounded_by,
    };
    for row in &rows {
        *match row.encoding {
            Encoding::Ascii => &mut coverage.ascii,
            Encoding::Utf8 => &mut coverage.utf8,
            Encoding::Utf16le => &mut coverage.utf16le,
        } += 1;
        *match row.evidence {
            StringEvidence::TerminatedReadOnlyData => &mut coverage.terminated_read_only_data,
            StringEvidence::TerminatedWritableData => &mut coverage.terminated_writable_data,
            StringEvidence::UnterminatedData => &mut coverage.unterminated_data,
            StringEvidence::ExecutableRegion => &mut coverage.executable_region,
            StringEvidence::UnmappedFileBytes => &mut coverage.unmapped_file_bytes,
        } += 1;
        coverage.truncated_texts += usize::from(row.truncated);
    }
    let metadata = StringMetadata {
        schema_version: STRING_INDEX_SCHEMA_VERSION,
        profile: expected_profile(root, binary_id).to_owned(),
        binary_id: binary_id.to_owned(),
        status: if budget_limited || layout.is_none() {
            StringStatus::Partial
        } else {
            StringStatus::Complete
        },
        format: layout
            .as_ref()
            .map_or("unknown", |layout| layout.format)
            .to_owned(),
        architecture: layout.as_ref().map_or_else(
            || "unknown".to_owned(),
            |layout| layout.architecture.clone(),
        ),
        file_offset_base: match origin {
            ViewOrigin::Binary => "binary",
            ViewOrigin::MachoSliceParent { .. } => "universal_parent",
        }
        .to_owned(),
        coverage,
        warnings,
    };
    publish(
        root,
        Manifest {
            metadata,
            regions,
            chunks: Vec::new(),
        },
        &rows,
    )
    .map(StringBuild::Built)
}

/// Scan the image in two passes: the bytes outside executable regions in
/// file order, then the executable regions with the rows that are left.
/// Runs in code are mostly instruction bytes, so a large code section can
/// no longer use up the rows before the image's data is reached. The rows
/// are the ones a single pass in file order finds; only which of them are
/// kept when the rows run out differs.
fn scan(source: &mut Source, resolver: &Resolver, limits: ScanLimits) -> Result<ScanRows> {
    let limit = source.size.min(limits.max_bytes);
    let code = resolver.executable_ranges(limit);
    let data = gaps(&code, limit);
    let base = source.base;
    let mut rows = Vec::new();
    let mut admit = |item: Found| {
        if rows.len() >= limits.max_rows {
            return false;
        }
        let (region, address, evidence) = resolver.classify(item.offset, item.nul_terminated);
        rows.push(Row {
            file_offset: base + item.offset,
            address,
            byte_length: u32::try_from(item.byte_length).unwrap_or(u32::MAX),
            chars: item.chars,
            region,
            encoding: item.encoding,
            nul_terminated: item.nul_terminated,
            truncated: item.truncated,
            evidence,
            text: item.text.into_boxed_str(),
        });
        true
    };
    let mut buffer = vec![0_u8; 1024 * 1024];
    let mut scanned_bytes = 0;
    let mut before = [None, None];
    let mut bounded_by = Vec::new();
    'passes: for (class, ranges) in [&data, &code].into_iter().enumerate() {
        let mut settled_before = 0;
        for &range in ranges {
            let scan = scan_range(
                source,
                &mut buffer,
                range,
                limit,
                &mut settled_before,
                &mut admit,
            )?;
            scanned_bytes += scan.scanned;
            if let Some(missing) = scan.missing_from {
                lower(&mut before[class], missing);
            }
            if scan.full {
                bounded_by.push(ScanBound::MaxRows);
                // No later run of the pass, nor of the code pass after the
                // data pass, has room either.
                if class == 0
                    && let Some(&(first, _)) = code.first()
                {
                    lower(&mut before[1], first);
                }
                break 'passes;
            }
        }
    }
    if source.size > limit {
        bounded_by.push(ScanBound::MaxScanBytes);
        for slot in &mut before {
            lower(slot, limit);
        }
    }
    drop(admit);
    // Keys are unique (one narrow run and one UTF-16 run can start at an
    // offset), so an in-place sort orders the rows as a stable one would,
    // without a scratch copy of half of them.
    rows.sort_unstable_by_key(Row::key);
    let [data_complete_before, code_complete_before] = before;
    Ok(ScanRows {
        rows,
        scanned_bytes,
        limit,
        size: source.size,
        code,
        data_complete_before,
        code_complete_before,
        bounded_by,
    })
}

fn publish(root: &Path, mut manifest: Manifest, rows: &[Row]) -> Result<StringIndex> {
    let binary_id = manifest.metadata.binary_id.clone();
    let directory = object_directory(root, &binary_id, false)?;
    let staging = Materialization::new(root)?;
    let temporary = staging.directory().join("index");
    let mut output = BufWriter::new(
        OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&temporary)?,
    );
    let mut buffer = Vec::new();
    let mut written = 0_u64;
    for chunk in rows.chunks(ROWS_PER_CHUNK) {
        buffer.clear();
        for row in chunk {
            row.encode(&mut buffer);
        }
        output.write_all(&buffer)?;
        manifest.chunks.push(Chunk {
            offset: written,
            bytes: u32::try_from(buffer.len())?,
            rows: chunk.len() as u32,
            first_file_offset: chunk[0].file_offset,
            last_file_offset: chunk[chunk.len() - 1].file_offset,
            sha256: digest(&buffer),
        });
        written += buffer.len() as u64;
    }
    let metadata = serde_json::to_vec(&manifest)?;
    ensure!(
        metadata.len() as u64 <= MAX_MANIFEST_BYTES,
        "string index metadata exceeds limit"
    );
    let index_id = digest(&metadata);
    output.write_all(&metadata)?;
    output.write_all(&(metadata.len() as u64).to_le_bytes())?;
    output.write_all(TRAILER_MAGIC)?;
    output.flush()?;
    output.get_ref().sync_all()?;
    drop(output);
    let path = index_path(&directory, &index_id);
    match fs::hard_link(&temporary, &path) {
        Ok(()) => {
            if let Ok(directory) = File::open(&directory) {
                let _ = directory.sync_all();
            }
        }
        Err(error) if error.kind() == ErrorKind::AlreadyExists => {
            open_index(root, &path, &binary_id, &index_id)?;
        }
        Err(error) => return Err(error).context("publishing string index"),
    }
    Ok(StringIndex {
        index_id,
        metadata: manifest.metadata,
    })
}

fn open_index(
    root: &Path,
    path: &Path,
    binary_id: &str,
    index_id: &str,
) -> Result<(BufReader<File>, Manifest)> {
    let stat = fs::symlink_metadata(path).context(
        "string index not found. Build it with build_string_index (CLI: strings-build).",
    )?;
    ensure!(
        !is_redirect(&stat) && stat.is_file(),
        "invalid string index file"
    );
    let opened = File::open(path)?;
    crate::store::trust::admit_local_cached_file(root, path, &opened)?;
    let mut file = BufReader::new(opened);
    let length = file.get_ref().metadata()?.len();
    ensure!(length >= TRAILER_BYTES, "truncated string index");
    file.seek(SeekFrom::Start(length - TRAILER_BYTES))?;
    let mut trailer = [0; TRAILER_BYTES as usize];
    file.read_exact(&mut trailer)?;
    ensure!(
        &trailer[8..] == TRAILER_MAGIC,
        "invalid string index trailer"
    );
    let manifest_bytes = u64::from_le_bytes(trailer[..8].try_into()?);
    ensure!(
        (1..=MAX_MANIFEST_BYTES).contains(&manifest_bytes)
            && manifest_bytes <= length - TRAILER_BYTES,
        "invalid string manifest size"
    );
    let manifest_at = length - TRAILER_BYTES - manifest_bytes;
    file.seek(SeekFrom::Start(manifest_at))?;
    let mut bytes = vec![0; manifest_bytes as usize];
    file.read_exact(&mut bytes)?;
    ensure!(
        digest(&bytes) == index_id,
        "string manifest digest mismatch"
    );
    let manifest: Manifest = serde_json::from_slice(&bytes)?;
    let total = manifest.metadata.coverage.strings;
    let mut next = 0_u64;
    let mut rows = 0_usize;
    let contiguous = manifest.chunks.iter().all(|chunk| {
        let ok = chunk.offset == next
            && (1..=ROWS_PER_CHUNK as u32).contains(&chunk.rows)
            && chunk.first_file_offset <= chunk.last_file_offset;
        next += u64::from(chunk.bytes);
        rows += chunk.rows as usize;
        ok
    });
    ensure!(
        manifest.metadata.schema_version == STRING_INDEX_SCHEMA_VERSION
            && manifest.metadata.binary_id == binary_id
            && total <= MAX_STRINGS
            && manifest.regions.len() <= MAX_STORED_REGIONS
            && contiguous
            && rows == total
            && next == manifest_at
            && manifest.chunks.len() == total.div_ceil(ROWS_PER_CHUNK)
            && manifest
                .chunks
                .iter()
                .take(manifest.chunks.len().saturating_sub(1))
                .all(|chunk| chunk.rows as usize == ROWS_PER_CHUNK)
            && manifest
                .chunks
                .windows(2)
                .all(|pair| pair[0].last_file_offset <= pair[1].first_file_offset),
        "invalid string manifest identity or chunk index"
    );
    Ok((file, manifest))
}

fn read_chunk(
    file: &mut (impl Read + Seek),
    manifest: &Manifest,
    chunk: usize,
) -> Result<Vec<Row>> {
    let index = &manifest.chunks[chunk];
    let mut bytes = vec![0; index.bytes as usize];
    file.seek(SeekFrom::Start(index.offset))?;
    file.read_exact(&mut bytes)?;
    ensure!(
        digest(&bytes) == index.sha256,
        "string chunk digest mismatch"
    );
    let mut rows = Vec::with_capacity(index.rows as usize);
    let mut at = 0;
    while at < bytes.len() {
        let (row, used) = Row::decode(&bytes[at..], manifest.regions.len())?;
        rows.push(row);
        at += used;
    }
    ensure!(
        rows.len() == index.rows as usize
            && rows
                .first()
                .is_some_and(|row| row.file_offset == index.first_file_offset)
            && rows
                .last()
                .is_some_and(|row| row.file_offset == index.last_file_offset)
            && rows.windows(2).all(|pair| pair[0].key() <= pair[1].key()),
        "string chunk order disagrees with index"
    );
    Ok(rows)
}

/// Find the published index built with the current scanner profile.
pub fn find_index(root: &Path, binary_id: &str) -> Result<Option<StringIndex>> {
    validate_binary_id(binary_id)?;
    let Ok(directory) = object_directory(root, binary_id, false) else {
        return Ok(None);
    };
    let mut found: Option<StringIndex> = None;
    let expected = expected_profile(root, binary_id);
    for index_id in index_ids(&directory, "strings-")? {
        let Ok((_, manifest)) = open_index(
            root,
            &index_path(&directory, &index_id),
            binary_id,
            &index_id,
        ) else {
            continue;
        };
        if manifest.metadata.profile == expected
            && found.as_ref().is_none_or(|best| index_id < best.index_id)
        {
            found = Some(StringIndex {
                index_id,
                metadata: manifest.metadata,
            });
        }
    }
    Ok(found)
}

/// List the content IDs of `<prefix><64 hex>.bin` files in an object directory.
pub(crate) fn index_ids(directory: &Path, prefix: &str) -> Result<Vec<String>> {
    let mut ids = Vec::new();
    let entries = match fs::read_dir(directory) {
        Ok(entries) => entries,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(ids),
        Err(error) => return Err(error.into()),
    };
    for entry in entries {
        let name = entry?.file_name();
        let Some(id) = name
            .to_str()
            .and_then(|name| name.strip_prefix(prefix))
            .and_then(|name| name.strip_suffix(".bin"))
        else {
            continue;
        };
        if validate_binary_id(id).is_ok() && id.bytes().all(|b| !b.is_ascii_uppercase()) {
            ids.push(id.to_owned());
            if ids.len() == MAX_INDEX_FILES {
                break;
            }
        }
    }
    ids.sort_unstable();
    Ok(ids)
}

/// Describe every readable string index of a binary for the store catalog.
pub fn list_indexes(root: &Path, binary_id: &str) -> Result<Vec<StringIndex>> {
    validate_binary_id(binary_id)?;
    let Ok(directory) = object_directory(root, binary_id, false) else {
        return Ok(Vec::new());
    };
    Ok(index_ids(&directory, "strings-")?
        .into_iter()
        .filter_map(|index_id| {
            let (_, manifest) = open_index(
                root,
                &index_path(&directory, &index_id),
                binary_id,
                &index_id,
            )
            .ok()?;
            Some(StringIndex {
                index_id,
                metadata: manifest.metadata,
            })
        })
        .collect())
}

struct Matcher<'a> {
    query: &'a StringQuery,
    needle: Option<String>,
    regions: Vec<bool>,
    /// Compare the whole stored text, which must not be a cut prefix.
    whole: bool,
}

impl<'a> Matcher<'a> {
    fn new(query: &'a StringQuery, regions: &[StoredRegion]) -> Self {
        Self {
            whole: false,
            query,
            needle: query.contains.as_ref().map(|text| {
                if query.ignore_case {
                    text.to_lowercase()
                } else {
                    text.clone()
                }
            }),
            regions: regions
                .iter()
                .map(|region| {
                    query
                        .section
                        .as_ref()
                        .is_some_and(|wanted| region.named(wanted))
                })
                .collect(),
        }
    }

    fn matches(&self, row: &Row) -> bool {
        if (row.chars as usize) < self.query.min_chars
            || self.query.encoding.is_some_and(|e| e != row.encoding)
            || (self.query.section.is_some()
                && !self
                    .regions
                    .get(row.region as usize)
                    .is_some_and(|hit| *hit))
        {
            return false;
        }
        if let Some(address) = self.query.address
            && (row.address == NO_ADDRESS
                || address < row.address
                || address - row.address >= u64::from(row.byte_length.max(1)))
        {
            return false;
        }
        match &self.needle {
            None => true,
            Some(_) if self.whole && row.truncated => false,
            Some(needle) if self.whole && self.query.ignore_case => {
                row.text.to_lowercase() == *needle
            }
            Some(needle) if self.whole => *row.text == **needle,
            Some(needle) if self.query.ignore_case => row.text.to_lowercase().contains(needle),
            Some(needle) => row.text.contains(needle),
        }
    }
}

/// Read a page of rows from a pinned index. Offsets count matching rows.
pub fn page(
    root: &Path,
    binary_id: &str,
    index_id: &str,
    query: &StringQuery,
    offset: usize,
    limit: usize,
) -> Result<StringPage> {
    page_with(root, binary_id, index_id, query, offset, limit, None)
}

/// The rows whose whole stored text equals `query.contains` (folded when
/// `ignore_case`), in one pass: `total` counts them all, and the page
/// holds those from `offset`. A row whose text is a cut prefix of a longer
/// run never matches. `stop` is asked after each chunk of rows; when it
/// answers true the page says where the scan stopped.
pub fn page_exact(
    root: &Path,
    binary_id: &str,
    index_id: &str,
    query: &StringQuery,
    offset: usize,
    limit: usize,
    stop: &dyn Fn() -> bool,
) -> Result<StringPage> {
    page_with(root, binary_id, index_id, query, offset, limit, Some(stop))
}

fn page_with(
    root: &Path,
    binary_id: &str,
    index_id: &str,
    query: &StringQuery,
    offset: usize,
    limit: usize,
    exact: Option<&dyn Fn() -> bool>,
) -> Result<StringPage> {
    validate_binary_id(binary_id)?;
    validate_binary_id(index_id)?;
    query.validate()?;
    ensure!(
        (1..=MAX_STRING_PAGE).contains(&limit),
        "string page limit must be 1..={MAX_STRING_PAGE}"
    );
    ensure!(
        exact.is_none() || query.contains.is_some(),
        "an exact string search needs text"
    );
    let directory = object_directory(root, binary_id, false)?;
    let (mut file, manifest) =
        open_index(root, &index_path(&directory, index_id), binary_id, index_id)?;
    let mut strings = Vec::new();
    let mut stopped = None;
    let total;
    if exact.is_none() && query.is_unfiltered() {
        total = manifest.metadata.coverage.strings;
        if offset > total {
            return Err(OffsetPastEnd { total }.into());
        }
        let end = offset.saturating_add(limit).min(total);
        let mut at = offset;
        while at < end {
            let chunk = at / ROWS_PER_CHUNK;
            let rows = read_chunk(&mut file, &manifest, chunk)?;
            let base = chunk * ROWS_PER_CHUNK;
            let stop = end.min(base + rows.len());
            for (index, row) in rows[at - base..stop - base].iter().enumerate() {
                strings.push(row.present(at + index, &manifest.regions));
            }
            at = stop;
        }
    } else {
        let mut matcher = Matcher::new(query, &manifest.regions);
        matcher.whole = exact.is_some();
        let mut matched = 0_usize;
        let mut ordinal = 0_usize;
        for chunk in 0..manifest.chunks.len() {
            if chunk > 0 && exact.is_some_and(|stop| stop()) {
                stopped = Some(ScanStop {
                    rows_scanned: ordinal,
                    rows_total: manifest.metadata.coverage.strings,
                });
                break;
            }
            let rows = read_chunk(&mut file, &manifest, chunk)?;
            for row in &rows {
                if matcher.matches(row) {
                    if matched >= offset && strings.len() < limit {
                        strings.push(row.present(ordinal, &manifest.regions));
                    }
                    matched += 1;
                }
                ordinal += 1;
            }
        }
        total = matched;
        if offset > total && stopped.is_none() {
            return Err(OffsetPastEnd { total }.into());
        }
    }
    let next = offset + strings.len();
    let section_coverage = section_coverage(query, &manifest.regions, manifest.metadata.status);
    Ok(StringPage {
        status: manifest.metadata.status,
        index: StringIndex {
            index_id: index_id.to_owned(),
            metadata: manifest.metadata,
        },
        provenance: PROVENANCE,
        offset,
        total,
        next_offset: (next < total).then_some(next),
        strings,
        stopped,
        section_coverage,
    })
}

/// The rows whose stored text is a prefix of a longer run, in index order,
/// at most `max`. The flag is true when more such rows exist.
pub fn long_rows(
    root: &Path,
    binary_id: &str,
    index_id: &str,
    max: usize,
) -> Result<(Vec<StringRow>, bool)> {
    validate_binary_id(binary_id)?;
    validate_binary_id(index_id)?;
    let directory = object_directory(root, binary_id, false)?;
    let (mut file, manifest) =
        open_index(root, &index_path(&directory, index_id), binary_id, index_id)?;
    let mut found = Vec::new();
    if manifest.metadata.coverage.truncated_texts == 0 {
        return Ok((found, false));
    }
    let mut ordinal = 0_usize;
    for chunk in 0..manifest.chunks.len() {
        for row in &read_chunk(&mut file, &manifest, chunk)? {
            if row.truncated {
                if found.len() >= max {
                    return Ok((found, true));
                }
                found.push(row.present(ordinal, &manifest.regions));
            }
            ordinal += 1;
        }
    }
    Ok((found, false))
}

/// Rows a [`LoadedIndex`] holds. A larger index is searched from its file.
pub const MAX_LOADED_ROWS: usize = 400_000;
const MAX_LOADED_INDEX_BYTES: u64 = 64 * 1024 * 1024;

/// A verified string index held in memory, so a long-lived process answers
/// repeated searches without reading and checking the file each time.
/// Every chunk was verified against its digest when the index was loaded.
pub struct LoadedIndex {
    index: StringIndex,
    regions: Vec<StoredRegion>,
    rows: Vec<Row>,
}

/// Load a pinned index into memory. `Ok(None)` means the index is larger
/// than the in-memory bound; search it with [`page`] instead.
pub fn load(root: &Path, binary_id: &str, index_id: &str) -> Result<Option<LoadedIndex>> {
    validate_binary_id(binary_id)?;
    validate_binary_id(index_id)?;
    let directory = object_directory(root, binary_id, false)?;
    let path = index_path(&directory, index_id);
    let (mut file, manifest) = open_index(root, &path, binary_id, index_id)?;
    if manifest.metadata.coverage.strings > MAX_LOADED_ROWS
        || fs::metadata(&path)?.len() > MAX_LOADED_INDEX_BYTES
    {
        return Ok(None);
    }
    let mut rows = Vec::with_capacity(manifest.metadata.coverage.strings);
    for chunk in 0..manifest.chunks.len() {
        rows.append(&mut read_chunk(&mut file, &manifest, chunk)?);
        ensure!(
            rows.len() <= MAX_LOADED_ROWS,
            "string index holds more rows than it declares"
        );
    }
    Ok(Some(LoadedIndex {
        index: StringIndex {
            index_id: index_id.to_owned(),
            metadata: manifest.metadata,
        },
        regions: manifest.regions,
        rows,
    }))
}

impl LoadedIndex {
    pub fn index_id(&self) -> &str {
        &self.index.index_id
    }

    /// The same rows [`long_rows`] returns for this index.
    pub fn long_rows(&self, max: usize) -> (Vec<StringRow>, bool) {
        let mut found = Vec::new();
        for (ordinal, row) in self.rows.iter().enumerate() {
            if row.truncated {
                if found.len() >= max {
                    return (found, true);
                }
                found.push(row.present(ordinal, &self.regions));
            }
        }
        (found, false)
    }

    /// The same page [`page`] returns for this index and query.
    pub fn page(&self, query: &StringQuery, offset: usize, limit: usize) -> Result<StringPage> {
        self.page_with(query, offset, limit, None)
    }

    /// The same page [`page_exact`] returns for this index and query.
    pub fn page_exact(
        &self,
        query: &StringQuery,
        offset: usize,
        limit: usize,
        stop: &dyn Fn() -> bool,
    ) -> Result<StringPage> {
        self.page_with(query, offset, limit, Some(stop))
    }

    fn page_with(
        &self,
        query: &StringQuery,
        offset: usize,
        limit: usize,
        exact: Option<&dyn Fn() -> bool>,
    ) -> Result<StringPage> {
        query.validate()?;
        ensure!(
            (1..=MAX_STRING_PAGE).contains(&limit),
            "string page limit must be 1..={MAX_STRING_PAGE}"
        );
        ensure!(
            exact.is_none() || query.contains.is_some(),
            "an exact string search needs text"
        );
        let mut strings = Vec::new();
        let mut stopped = None;
        let total;
        if exact.is_none() && query.is_unfiltered() {
            total = self.rows.len();
            if offset > total {
                return Err(OffsetPastEnd { total }.into());
            }
            let end = offset.saturating_add(limit).min(total);
            for (index, row) in self.rows[offset..end].iter().enumerate() {
                strings.push(row.present(offset + index, &self.regions));
            }
        } else {
            let mut matcher = Matcher::new(query, &self.regions);
            matcher.whole = exact.is_some();
            let mut matched = 0_usize;
            for (ordinal, row) in self.rows.iter().enumerate() {
                if ordinal > 0
                    && ordinal.is_multiple_of(ROWS_PER_CHUNK)
                    && exact.is_some_and(|stop| stop())
                {
                    stopped = Some(ScanStop {
                        rows_scanned: ordinal,
                        rows_total: self.rows.len(),
                    });
                    break;
                }
                if matcher.matches(row) {
                    if matched >= offset && strings.len() < limit {
                        strings.push(row.present(ordinal, &self.regions));
                    }
                    matched += 1;
                }
            }
            total = matched;
            if offset > total && stopped.is_none() {
                return Err(OffsetPastEnd { total }.into());
            }
        }
        let next = offset + strings.len();
        Ok(StringPage {
            status: self.index.metadata.status,
            index: self.index.clone(),
            provenance: PROVENANCE,
            offset,
            total,
            next_offset: (next < total).then_some(next),
            strings,
            stopped,
            section_coverage: section_coverage(query, &self.regions, self.index.metadata.status),
        })
    }
}

/// State of the data-reference index used to resolve string users.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ReferenceIndexState {
    Ready,
    /// No reference index exists for this binary.
    NotBuilt,
    /// Reference indexes exist, but none was built with data references.
    NoDataReferences,
    /// The reference index records no data references for this instruction
    /// set, so no index can answer the question.
    UnsupportedArchitecture,
}

#[derive(Debug, Serialize)]
pub struct ReferenceIndexSummary {
    pub state: ReferenceIndexState,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub index: Option<references::ReferenceIndex>,
    /// What to run when the state is not `ready`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub next: Option<&'static str>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StringReferenceState {
    /// At least one indexed instruction encodes this string's first address.
    Found,
    /// The index has no instruction that encodes the first address.
    None,
    /// The string has no preferred virtual address, so code cannot address it.
    Unmapped,
    /// No data-reference index was available to search.
    IndexNotBuilt,
    /// Data references are not recorded for this image's instruction set.
    Unsupported,
}

#[derive(Debug, Serialize)]
pub struct StringUser {
    #[serde(flatten)]
    pub reference: references::Reference,
    /// Candidate name of the referencing function when the sweep recorded one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub function_name: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct StringReferences {
    pub string: StringRow,
    pub references_state: StringReferenceState,
    pub reference_total: usize,
    pub references_next_offset: Option<usize>,
    pub references: Vec<StringUser>,
}

#[derive(Debug, Serialize)]
pub struct StringReferencePage {
    /// `complete` or `partial` from the reference index, `index_not_built`,
    /// or `unsupported` when the instruction set has no data references.
    pub status: String,
    pub binary_id: String,
    pub string_index_id: String,
    pub reference_index: ReferenceIndexSummary,
    pub offset: usize,
    pub total: usize,
    pub next_offset: Option<usize>,
    pub strings: Vec<StringReferences>,
    pub note: &'static str,
}

const BUILD_REFERENCES: &str = "Run prepare_sweep, then run_sweep_slice until pending is 0, then \
     build_reference_index with include_data: true (CLI: sweep-prepare, sweep-run, xref-build \
     --include-data). Then repeat this call.";

/// How often `references_to_strings` chooses again when a build replaced the
/// index it chose before it could be opened.
const REPLACED_INDEX_RETRIES: usize = 3;

const UNSUPPORTED_REFERENCES: &str = "The reference index records data references for x86-64 and \
     AArch64 code only, so the users of a string in this image cannot be listed. Look for the \
     string's address in the pseudocode or instructions of candidate functions (decompile_at, \
     read_function).";

/// Architectures, as named in the string index, whose graphs produce no data
/// references: the reference index skips i386, ARM32 and PowerPC operands
/// (PowerPC data uses are found by the quick reference scan behind the
/// one-call tools instead).
fn lacks_data_references(architecture: &str) -> bool {
    matches!(architecture, "i386" | "arm")
        || crate::power::Variant::for_architecture(architecture).is_some()
        || crate::sparc::Variant::for_architecture(architecture).is_some()
        || architecture == crate::avr::ARCHITECTURE
        || crate::xtensa::is_xtensa(architecture)
        || crate::m68k::is_m68k(architecture)
}

/// Choose the data-reference index that covers the most graphs, among every
/// reference index file of the binary however many there are (the store
/// catalog's listing is cut, this is not). Of equals, an index that stopped
/// at no bound comes first, then the first in ID order.
pub fn find_data_reference_index(root: &Path, binary_id: &str) -> Result<ReferenceIndexSummary> {
    validate_binary_id(binary_id)?;
    let mut readable = 0;
    let mut best: Option<references::ReferenceIndex> = None;
    if let Ok(directory) = object_directory(root, binary_id, false) {
        references::each_index_id(&directory, |index_id| {
            let Ok(index) = references::describe(root, binary_id, index_id) else {
                return;
            };
            readable += 1;
            let rank = |index: &references::ReferenceIndex| {
                (
                    std::cmp::Reverse(index.metadata.coverage.graphs_indexed),
                    index.metadata.coverage.budget_limited,
                    index.index_id.clone(),
                )
            };
            if index.metadata.schema_version == 4
                && best.as_ref().is_none_or(|best| rank(&index) < rank(best))
            {
                best = Some(index);
            }
        })?;
    }
    Ok(match best {
        Some(index) => ReferenceIndexSummary {
            state: ReferenceIndexState::Ready,
            index: Some(index),
            next: None,
        },
        None => ReferenceIndexSummary {
            state: if readable == 0 {
                ReferenceIndexState::NotBuilt
            } else {
                ReferenceIndexState::NoDataReferences
            },
            index: None,
            next: Some(BUILD_REFERENCES),
        },
    })
}

/// Join matching strings with the functions whose instructions encode their
/// first address. Without a data-reference index the strings are still
/// returned and every row says the index was not built.
#[allow(clippy::too_many_arguments)]
pub fn references_to_strings(
    root: &Path,
    binary_id: &str,
    string_index_id: &str,
    reference_index_id: Option<&str>,
    query: &StringQuery,
    offset: usize,
    limit: usize,
    max_references: usize,
) -> Result<StringReferencePage> {
    ensure!(
        (1..=MAX_STRING_REFERENCE_STRINGS).contains(&limit),
        "string reference limit must be 1..={MAX_STRING_REFERENCE_STRINGS}"
    );
    ensure!(
        (1..=references::MAX_REFERENCE_PAGE).contains(&max_references),
        "max_references must be 1..={}",
        references::MAX_REFERENCE_PAGE
    );
    ensure!(
        limit * max_references <= MAX_STRING_REFERENCE_ROWS,
        "limit ({limit}) times max_references ({max_references}) must not exceed \
         {MAX_STRING_REFERENCE_ROWS}. Lower one of them and page with offset, or continue one \
         string's list with read_references_to (CLI: xref-to)."
    );
    let strings = page(root, binary_id, string_index_id, query, offset, limit)?;
    let unsupported = lacks_data_references(&strings.index.metadata.architecture);
    let mut summary = match reference_index_id {
        _ if unsupported => ReferenceIndexSummary {
            state: ReferenceIndexState::UnsupportedArchitecture,
            index: None,
            next: Some(UNSUPPORTED_REFERENCES),
        },
        Some(index_id) => {
            let index = references::describe(root, binary_id, index_id)?;
            if index.metadata.schema_version == 4 {
                ReferenceIndexSummary {
                    state: ReferenceIndexState::Ready,
                    index: Some(index),
                    next: None,
                }
            } else {
                ReferenceIndexSummary {
                    state: ReferenceIndexState::NoDataReferences,
                    index: Some(index),
                    next: Some(BUILD_REFERENCES),
                }
            }
        }
        None => find_data_reference_index(root, binary_id)?,
    };
    // Opened at the first string that has an address, and once for all of
    // them: opening reads and verifies the index's whole manifest.
    let mut opened: Option<references::OpenIndex> = None;
    // An index chosen here can be replaced by a build that finishes between
    // the choice and the first read. It is then opened now and, if its file
    // is gone, chosen again; an index the caller named is not exchanged.
    if reference_index_id.is_none()
        && summary.state == ReferenceIndexState::Ready
        && strings
            .strings
            .iter()
            .any(|string| string.address.is_some())
    {
        for _ in 0..REPLACED_INDEX_RETRIES {
            let Some(index) = summary.index.as_ref() else {
                break;
            };
            match references::open(root, binary_id, &index.index_id) {
                Ok(reader) => {
                    opened = Some(reader);
                    break;
                }
                Err(_) if references::is_absent(root, binary_id, &index.index_id) => {
                    summary = find_data_reference_index(root, binary_id)?;
                }
                Err(error) => return Err(error),
            }
        }
    }
    let ready = summary
        .index
        .as_ref()
        .filter(|_| summary.state == ReferenceIndexState::Ready);
    let mut rows = Vec::with_capacity(strings.strings.len());
    for string in strings.strings {
        let mut entry = StringReferences {
            references_state: if unsupported {
                StringReferenceState::Unsupported
            } else {
                StringReferenceState::IndexNotBuilt
            },
            reference_total: 0,
            references_next_offset: None,
            references: Vec::new(),
            string,
        };
        if let Some(index) = ready {
            match entry.string.address {
                None => entry.references_state = StringReferenceState::Unmapped,
                Some(address) => {
                    let reader = match &mut opened {
                        Some(reader) => reader,
                        None => opened.insert(references::open(root, binary_id, &index.index_id)?),
                    };
                    let found = reader.page(address, 0, max_references)?;
                    entry.reference_total = found.total;
                    entry.references_next_offset = found.next_offset;
                    entry.references_state = if found.total == 0 {
                        StringReferenceState::None
                    } else {
                        StringReferenceState::Found
                    };
                    entry.references = found
                        .references
                        .into_iter()
                        .map(|reference| StringUser {
                            reference,
                            function_name: None,
                        })
                        .collect();
                }
            }
        }
        rows.push(entry);
    }
    if let Some(index) = ready {
        let wanted: Vec<u64> = rows
            .iter()
            .flat_map(|row| {
                row.references
                    .iter()
                    .map(|user| user.reference.function_address)
            })
            .collect();
        // Names are a convenience. A missing or damaged sweep leaves them out.
        let names: HashMap<u64, String> =
            crate::lookup::candidate_names(root, binary_id, &index.metadata.sweep_id, &wanted)
                .unwrap_or_default();
        for user in rows.iter_mut().flat_map(|row| row.references.iter_mut()) {
            user.function_name = names.get(&user.reference.function_address).cloned();
        }
    }
    Ok(StringReferencePage {
        status: match ready {
            Some(index) => serde_json::to_value(index.metadata.status)?
                .as_str()
                .unwrap_or("partial")
                .to_owned(),
            None if unsupported => "unsupported".to_owned(),
            None => "index_not_built".to_owned(),
        },
        binary_id: binary_id.to_owned(),
        string_index_id: string_index_id.to_owned(),
        reference_index: summary,
        offset: strings.offset,
        total: strings.total,
        next_offset: strings.next_offset,
        strings: rows,
        note: "A reference is an instruction that encodes the string's first address. Uses \
               through a computed pointer, an offset into the string, or a function the sweep \
               has not published are not listed. Continue a long list with read_references_to.",
    })
}

#[cfg(test)]
#[path = "../tests/common/native_fixtures.rs"]
pub(crate) mod fixtures;

/// Import fixture bytes into a test store and return the binary ID.
#[cfg(test)]
pub(crate) fn import_fixture(root: &Path, bytes: &[u8]) -> String {
    let path = fixtures::write(root, bytes);
    crate::store::snapshot_input(&path, root, 1 << 20)
        .unwrap()
        .binary_id
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(windows)]
    #[test]
    fn public_local_string_index_is_not_used() {
        let root = crate::store::trust::tests::scratch("public-string-index");
        fs::create_dir(&root).unwrap();
        crate::store::trust::prepare_store_root(&root).unwrap();
        let binary_id = import_fixture(&root, &fixtures::elf64());
        let StringBuild::Built(index) = build(&root, &binary_id).unwrap() else {
            panic!("fixture should be supported");
        };
        let directory = object_directory(&root, &binary_id, false).unwrap();
        let path = index_path(&directory, &index.index_id);
        let grant = std::process::Command::new("icacls")
            .arg(&path)
            .arg("/grant")
            .arg("*S-1-1-0:(M)")
            .output()
            .unwrap();
        assert!(
            grant.status.success(),
            "{}",
            String::from_utf8_lossy(&grant.stderr)
        );
        assert!(find_index(&root, &binary_id).unwrap().is_none());
        let error = page(
            &root,
            &binary_id,
            &index.index_id,
            &StringQuery::default(),
            0,
            1,
        )
        .unwrap_err();
        assert!(
            error.is::<crate::store::trust::UnsafeLocalCache>(),
            "{error:#}"
        );
        fs::remove_dir_all(root).unwrap();
    }

    /// Finding AE-M1: an exact search over many matching rows reads the
    /// index once, and a deadline stops it between chunks.
    #[test]
    fn exact_pages_read_the_index_once_and_stop_at_the_deadline() {
        const ROWS: usize = 150_000;
        let scratch = fixtures::Scratch::new("strings-exact-one-pass");
        let root = &scratch.0;
        let mut bytes = fixtures::elf64();
        for _ in 0..ROWS {
            bytes.extend_from_slice(b"aaaa\0");
        }
        let binary_id = import_fixture(root, &bytes);
        let StringBuild::Built(index) = build(root, &binary_id).unwrap() else {
            panic!("the fixture is supported");
        };
        let query = StringQuery {
            contains: Some("aaaa".into()),
            ..StringQuery::default()
        };
        let chunks = index.metadata.coverage.strings.div_ceil(ROWS_PER_CHUNK);
        let loaded = load(root, &binary_id, &index.index_id).unwrap().unwrap();
        type Read<'a> = Box<dyn Fn(usize, &dyn Fn() -> bool) -> StringPage + 'a>;
        let reads: [(&str, Read); 2] = [
            (
                "file",
                Box::new(|offset, stop: &dyn Fn() -> bool| {
                    page_exact(root, &binary_id, &index.index_id, &query, offset, 8, stop).unwrap()
                }),
            ),
            (
                "loaded",
                Box::new(|offset, stop: &dyn Fn() -> bool| {
                    loaded.page_exact(&query, offset, 8, stop).unwrap()
                }),
            ),
        ];
        for (name, read) in reads {
            let asked = std::cell::Cell::new(0_usize);
            let count = || {
                asked.set(asked.get() + 1);
                false
            };
            let page = read(16, &count);
            assert_eq!(page.total, ROWS, "{name}");
            assert_eq!(page.strings.len(), 8, "{name}");
            assert!(page.strings.iter().all(|row| row.text == "aaaa"), "{name}");
            assert_eq!(page.next_offset, Some(24), "{name}");
            assert!(page.stopped.is_none(), "{name}");
            // Once per chunk after the first: one pass, not one per page of
            // 256 matches (which would be ROWS / 256 passes).
            assert_eq!(asked.get(), chunks - 1, "{name}");

            let asked = std::cell::Cell::new(0_usize);
            let third = || {
                asked.set(asked.get() + 1);
                asked.get() >= 3
            };
            let page = read(0, &third);
            let stop = page.stopped.expect(name);
            assert_eq!(stop.rows_scanned, 3 * ROWS_PER_CHUNK, "{name}");
            assert_eq!(stop.rows_total, index.metadata.coverage.strings, "{name}");
            assert!(page.total <= 3 * ROWS_PER_CHUNK, "{name}");
            // An offset past the rows scanned before the deadline is not an
            // error: the page is empty and says where the scan stopped.
            let asked = std::cell::Cell::new(0_usize);
            let first = || {
                asked.set(asked.get() + 1);
                true
            };
            let page = read(ROWS - 1, &first);
            assert!(page.strings.is_empty() && page.stopped.is_some(), "{name}");
        }
        // A cut prefix never equals the query, and folding applies.
        let folded = StringQuery {
            contains: Some("AAAA".into()),
            ignore_case: true,
            ..StringQuery::default()
        };
        assert_eq!(
            loaded.page_exact(&folded, 0, 1, &|| false).unwrap().total,
            ROWS
        );
        let longer = StringQuery {
            contains: Some("aaa".into()),
            ..StringQuery::default()
        };
        assert_eq!(
            loaded.page_exact(&longer, 0, 1, &|| false).unwrap().total,
            0
        );
        assert!(loaded.page(&longer, 0, 1).unwrap().total >= ROWS);
    }

    fn scan_bytes(bytes: &[u8]) -> Vec<Found> {
        let mut scanner = Scanner::default();
        for (offset, byte) in bytes.iter().enumerate() {
            scanner.push(offset as u64, *byte);
        }
        scanner.finish();
        let mut found = scanner.found;
        found.sort_by_key(|row| (row.offset, row.encoding));
        found
    }

    #[test]
    fn scanner_reports_offsets_lengths_and_terminators() {
        // "abc" is below the four character minimum. "abcd" ends in NUL.
        let found = scan_bytes(b"\x01abc\x00abcd\x00wxyz\x01");
        assert_eq!(found.len(), 2);
        assert_eq!((found[0].offset, found[0].byte_length), (5, 4));
        assert_eq!(found[0].text, "abcd");
        assert!(found[0].nul_terminated);
        assert_eq!(found[0].encoding, Encoding::Ascii);
        assert_eq!((found[1].offset, found[1].byte_length), (10, 4));
        assert!(!found[1].nul_terminated);
    }

    #[test]
    fn scanner_decodes_utf8_and_rejects_malformed_sequences() {
        // U+00EF is C3 AF and U+00E9 is C3 A9 in UTF-8 (RFC 3629).
        let found = scan_bytes(b"na\xc3\xafve caf\xc3\xa9\x00");
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].text, "na\u{ef}ve caf\u{e9}");
        assert_eq!(found[0].encoding, Encoding::Utf8);
        assert_eq!((found[0].byte_length, found[0].chars), (12, 10));
        assert!(found[0].nul_terminated);

        // C0 80 is an overlong NUL and ED A0 80 is a surrogate. Neither is
        // well formed, so each ends the run before its lead byte.
        let found = scan_bytes(b"good\xc0\x80more\xed\xa0\x80tail");
        let texts: Vec<_> = found.iter().map(|row| row.text.as_str()).collect();
        assert_eq!(texts, ["good", "more", "tail"]);
        assert!(found.iter().all(|row| row.encoding == Encoding::Ascii));
        // A truncated three byte sequence at the end of input is dropped.
        let found = scan_bytes(b"abcd\xe2\x82");
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].byte_length, 4);
    }

    #[test]
    fn scanner_finds_utf16le_at_both_alignments() {
        let wide: Vec<u8> = "Wide"
            .encode_utf16()
            .flat_map(|unit| unit.to_le_bytes())
            .collect();
        for pad in [0_usize, 1] {
            let mut bytes = vec![0xff; pad];
            bytes.extend_from_slice(&wide);
            bytes.extend_from_slice(&[0, 0]);
            let found = scan_bytes(&bytes);
            assert_eq!(found.len(), 1, "pad {pad}: {found:?}");
            assert_eq!(found[0].encoding, Encoding::Utf16le);
            assert_eq!(found[0].offset, pad as u64);
            assert_eq!((found[0].byte_length, found[0].chars), (8, 4));
            assert_eq!(found[0].text, "Wide");
            assert!(found[0].nul_terminated);
        }
        // A unit with a non-zero high byte ends the run without a terminator.
        let mut bytes = wide.clone();
        bytes.extend_from_slice(&[0x41, 0x30]);
        let found = scan_bytes(&bytes);
        assert_eq!(found.len(), 1);
        assert!(!found[0].nul_terminated);
    }

    #[test]
    fn scanner_keeps_line_breaks_inside_a_run_and_truncates_long_text() {
        let found = scan_bytes(b"line one\nline two\r\n\x00");
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].text, "line one\nline two\r\n");
        assert!(found[0].nul_terminated);
        // Whitespace alone never reaches the visible character minimum.
        assert!(scan_bytes(b"\n\n\n\n\n\n\x00").is_empty());

        let long = vec![b'x'; 1000];
        let found = scan_bytes(&long);
        assert_eq!(found[0].byte_length, 1000);
        assert_eq!(found[0].text.len(), MAX_TEXT_BYTES);
        assert!(found[0].truncated);
    }

    #[test]
    fn rows_round_trip_through_the_chunk_encoding() {
        let row = Row {
            file_offset: 0x1234_5678_9abc,
            address: NO_ADDRESS,
            byte_length: 9,
            chars: 7,
            region: NO_REGION,
            encoding: Encoding::Utf8,
            nul_terminated: true,
            truncated: false,
            evidence: StringEvidence::UnmappedFileBytes,
            text: "caf\u{e9} ok".into(),
        };
        let mut bytes = Vec::new();
        row.encode(&mut bytes);
        let (decoded, used) = Row::decode(&bytes, 0).unwrap();
        assert_eq!(used, bytes.len());
        assert_eq!(decoded.key(), row.key());
        assert_eq!(decoded.text, row.text);
        assert_eq!(decoded.evidence, row.evidence);
        // A region index past the manifest's table is rejected.
        bytes[24..26].copy_from_slice(&3_u16.to_le_bytes());
        assert!(Row::decode(&bytes, 3).is_err());
    }

    fn built(root: &Path, bytes: &[u8]) -> (String, StringIndex) {
        let binary_id = import_fixture(root, bytes);
        let StringBuild::Built(index) = build(root, &binary_id).unwrap() else {
            panic!("fixture should be supported");
        };
        (binary_id, index)
    }

    fn all(root: &Path, binary_id: &str, index_id: &str) -> Vec<StringRow> {
        page(root, binary_id, index_id, &StringQuery::default(), 0, 256)
            .unwrap()
            .strings
    }

    fn by_text<'a>(rows: &'a [StringRow], text: &str) -> &'a StringRow {
        rows.iter()
            .find(|row| row.text == text)
            .unwrap_or_else(|| panic!("missing {text:?} in {rows:#?}"))
    }

    #[test]
    fn elf_rows_carry_offsets_addresses_sections_and_evidence() {
        let scratch = fixtures::Scratch::new("strings-elf");
        let (binary_id, index) = built(&scratch.0, &fixtures::elf64());
        assert_eq!(index.metadata.format, "elf");
        assert_eq!(index.metadata.architecture, "x86_64");
        assert_eq!(index.metadata.status, StringStatus::Complete);
        let rows = all(&scratch.0, &binary_id, &index.index_id);
        assert!(
            rows.windows(2)
                .all(|pair| pair[0].file_offset <= pair[1].file_offset)
        );

        // .rodata is file 0x200 mapped read-only at 0x600200.
        let hello = by_text(&rows, "Hello, zword!");
        assert_eq!(hello.file_offset, 0x200);
        assert_eq!(hello.address, Some(0x600200));
        assert_eq!(hello.section.as_deref(), Some(".rodata"));
        assert_eq!(hello.encoding, Encoding::Ascii);
        assert_eq!(hello.byte_length, 13);
        assert!(hello.nul_terminated);
        assert_eq!(hello.evidence, StringEvidence::TerminatedReadOnlyData);
        assert_eq!(hello.confidence, Confidence::High);

        let wide = by_text(&rows, "Wide Zword");
        assert_eq!(wide.file_offset, 0x210);
        assert_eq!(wide.address, Some(0x600210));
        assert_eq!(wide.encoding, Encoding::Utf16le);
        assert_eq!((wide.byte_length, wide.chars), (20, 10));
        assert_eq!(wide.evidence, StringEvidence::TerminatedReadOnlyData);

        let accented = by_text(&rows, "na\u{ef}ve caf\u{e9}");
        assert_eq!(accented.file_offset, 0x230);
        assert_eq!(accented.encoding, Encoding::Utf8);
        assert_eq!((accented.byte_length, accented.chars), (12, 10));

        // Followed by 0x01, so there is no terminator.
        let tail = by_text(&rows, "tail-no-nul");
        assert_eq!(tail.file_offset, 0x248);
        assert_eq!(tail.evidence, StringEvidence::UnterminatedData);
        assert_eq!(tail.confidence, Confidence::Low);

        // .data is file 0x280 mapped writable at 0x700280.
        let writable = by_text(&rows, "rw-string");
        assert_eq!(writable.address, Some(0x700280));
        assert_eq!(writable.section.as_deref(), Some(".data"));
        assert_eq!(writable.evidence, StringEvidence::TerminatedWritableData);
        assert_eq!(writable.confidence, Confidence::Medium);

        // The same kind of run inside .text is weak evidence.
        let code = by_text(&rows, "CODEXYZ1");
        assert_eq!(code.file_offset, 0x120);
        assert_eq!(code.address, Some(0x400120));
        assert_eq!(code.section.as_deref(), Some(".text"));
        assert_eq!(code.evidence, StringEvidence::ExecutableRegion);
        assert_eq!(code.confidence, Confidence::Low);

        // .comment has no SHF_ALLOC flag and no load segment covers it.
        let comment = by_text(&rows, "GCC: fixture 1.0");
        assert_eq!(comment.file_offset, 0x2c0);
        assert_eq!(comment.address, None);
        assert_eq!(comment.section.as_deref(), Some(".comment"));
        assert_eq!(comment.evidence, StringEvidence::UnmappedFileBytes);

        assert!(rows.iter().all(|row| row.text != "abc"));
        assert_eq!(index.metadata.coverage.strings, rows.len());
        assert_eq!(
            index.metadata.coverage.image_bytes,
            fixtures::elf64().len() as u64
        );
        assert_eq!(
            index.metadata.coverage.scanned_bytes,
            fixtures::elf64().len() as u64
        );
    }

    #[test]
    fn pe_rows_use_image_base_and_section_names() {
        let scratch = fixtures::Scratch::new("strings-pe");
        let (binary_id, index) = built(&scratch.0, &fixtures::pe64());
        assert_eq!(index.metadata.format, "pe");
        let rows = all(&scratch.0, &binary_id, &index.index_id);
        // .rdata raw 0x400 maps at image base 0x140000000 plus RVA 0x2000.
        let narrow = by_text(&rows, "Hello from PE");
        assert_eq!(narrow.file_offset, 0x400);
        assert_eq!(narrow.address, Some(0x1_4000_2000));
        assert_eq!(narrow.section.as_deref(), Some(".rdata"));
        assert_eq!(narrow.evidence, StringEvidence::TerminatedReadOnlyData);
        let wide = by_text(&rows, "Wide PE string");
        assert_eq!(wide.file_offset, 0x420);
        assert_eq!(wide.address, Some(0x1_4000_2020));
        assert_eq!(wide.encoding, Encoding::Utf16le);
        assert_eq!(wide.byte_length, 28);
        assert_eq!(wide.evidence, StringEvidence::TerminatedReadOnlyData);
        // The DOS stub text sits in headers that no section maps.
        let stub = by_text(&rows, "DOS stub text");
        assert_eq!(stub.address, None);
        assert_eq!(stub.evidence, StringEvidence::UnmappedFileBytes);
    }

    #[test]
    fn macho_and_slice_view_rows_use_section_and_parent_coordinates() {
        let scratch = fixtures::Scratch::new("strings-macho");
        let (binary_id, index) = built(&scratch.0, &fixtures::macho64());
        assert_eq!(index.metadata.format, "macho");
        assert_eq!(index.metadata.file_offset_base, "binary");
        let rows = all(&scratch.0, &binary_id, &index.index_id);
        // __cstring is in the executable __TEXT segment, but the section
        // itself holds literals, so it is read-only data.
        let hello = by_text(&rows, "Hello Mach-O");
        assert_eq!(hello.file_offset, 0x320);
        assert_eq!(hello.address, Some(0x1_0000_0320));
        assert_eq!(hello.section.as_deref(), Some("__cstring"));
        assert_eq!(hello.segment.as_deref(), Some("__TEXT"));
        assert_eq!(hello.evidence, StringEvidence::TerminatedReadOnlyData);
        let wide = by_text(&rows, "Wide Mach");
        assert_eq!(wide.file_offset, 0x340);
        assert_eq!(wide.encoding, Encoding::Utf16le);

        // A universal file is not one image.
        let fat = import_fixture(&scratch.0, &fixtures::fat_macho());
        let StringBuild::Unsupported(state) = build(&scratch.0, &fat).unwrap() else {
            panic!("universal Mach-O must be unsupported");
        };
        assert_eq!(state.status, "unsupported");
        assert!(state.message.contains("select_macho_slice"));

        // The slice starts at 0x1000 in the parent. Addresses do not move.
        let parent = open_snapshot(&scratch.0, &fat).unwrap();
        let (view, _) = crate::macho_slice_view::select(&scratch.0, &parent, &fat, 0).unwrap();
        let StringBuild::Built(index) = build(&scratch.0, &view.binary_id).unwrap() else {
            panic!("slice view should be supported");
        };
        assert_eq!(index.metadata.file_offset_base, "universal_parent");
        let rows = all(&scratch.0, &view.binary_id, &index.index_id);
        let hello = by_text(&rows, "Hello Mach-O");
        assert_eq!(hello.file_offset, 0x1320);
        assert_eq!(hello.address, Some(0x1_0000_0320));
        assert_eq!(
            index.metadata.coverage.image_bytes,
            fixtures::macho64().len() as u64
        );
    }

    #[test]
    fn pages_filter_by_text_case_length_encoding_section_and_address() {
        let scratch = fixtures::Scratch::new("strings-query");
        let (binary_id, index) = built(&scratch.0, &fixtures::elf64());
        let find = |query: StringQuery, offset, limit| {
            page(
                &scratch.0,
                &binary_id,
                &index.index_id,
                &query,
                offset,
                limit,
            )
            .unwrap()
        };
        let total = index.metadata.coverage.strings;

        // Unfiltered paging visits every row exactly once.
        let mut seen = Vec::new();
        let mut offset = Some(0);
        while let Some(at) = offset {
            let page = find(StringQuery::default(), at, 3);
            assert_eq!(page.total, total);
            assert!(page.strings.len() <= 3);
            seen.extend(page.strings.iter().map(|row| row.ordinal));
            offset = page.next_offset;
        }
        assert_eq!(seen, (0..total).collect::<Vec<_>>());

        let exact = find(
            StringQuery {
                contains: Some("zword".to_owned()),
                ..StringQuery::default()
            },
            0,
            8,
        );
        assert_eq!(exact.total, 1);
        assert_eq!(exact.strings[0].text, "Hello, zword!");
        let folded = find(
            StringQuery {
                contains: Some("ZWORD".to_owned()),
                ignore_case: true,
                ..StringQuery::default()
            },
            0,
            1,
        );
        assert_eq!(folded.total, 2);
        assert_eq!(folded.strings.len(), 1);
        assert_eq!(folded.next_offset, Some(1));
        let second = find(
            StringQuery {
                contains: Some("ZWORD".to_owned()),
                ignore_case: true,
                ..StringQuery::default()
            },
            1,
            1,
        );
        assert_eq!(second.strings[0].text, "Wide Zword");
        assert_eq!(second.next_offset, None);

        let wide = find(
            StringQuery {
                encoding: Some(Encoding::Utf16le),
                ..StringQuery::default()
            },
            0,
            8,
        );
        assert_eq!(wide.total, 1);
        let long = find(
            StringQuery {
                min_chars: 13,
                ..StringQuery::default()
            },
            0,
            64,
        );
        assert!(long.strings.iter().all(|row| row.chars >= 13));
        assert!(long.strings.iter().any(|row| row.text == "Hello, zword!"));
        assert!(long.strings.iter().all(|row| row.text != "rw-string"));
        let data = find(
            StringQuery {
                section: Some(".data".to_owned()),
                ..StringQuery::default()
            },
            0,
            8,
        );
        assert_eq!(data.total, 1);
        assert_eq!(data.strings[0].text, "rw-string");
        // 0x600205 is inside "Hello, zword!" at 0x600200..0x60020d.
        let inside = find(
            StringQuery {
                address: Some(0x600205),
                ..StringQuery::default()
            },
            0,
            8,
        );
        assert_eq!(inside.total, 1);
        assert_eq!(inside.strings[0].address, Some(0x600200));
        let none = find(
            StringQuery {
                contains: Some("absent text".to_owned()),
                ..StringQuery::default()
            },
            0,
            8,
        );
        assert_eq!(
            (none.total, none.strings.len(), none.next_offset),
            (0, 0, None)
        );

        let page_error = |offset, limit| {
            page(
                &scratch.0,
                &binary_id,
                &index.index_id,
                &StringQuery::default(),
                offset,
                limit,
            )
            .is_err()
        };
        assert!(page_error(0, 0));
        assert!(page_error(0, MAX_STRING_PAGE + 1));
        assert!(page_error(total + 1, 1));
    }

    /// Paging past the last match is the one error a caller may read as an
    /// empty page; a damaged index is a different error.
    #[test]
    fn only_an_offset_past_the_end_is_an_offset_past_end_error() {
        let scratch = fixtures::Scratch::new("strings-past-end");
        let (binary_id, index) = built(&scratch.0, &fixtures::elf64());
        let total = index.metadata.coverage.strings;
        let zword = StringQuery {
            contains: Some("zword".to_owned()),
            ..StringQuery::default()
        };
        let loaded = load(&scratch.0, &binary_id, &index.index_id)
            .unwrap()
            .unwrap();
        for (query, matches) in [(StringQuery::default(), total), (zword, 1)] {
            let on_disk = |offset| page(&scratch.0, &binary_id, &index.index_id, &query, offset, 4);
            // At the end: an empty page, not an error.
            assert!(on_disk(matches).unwrap().strings.is_empty());
            assert!(loaded.page(&query, matches, 4).unwrap().strings.is_empty());
            for error in [
                on_disk(matches + 1).unwrap_err(),
                loaded.page(&query, matches + 1, 4).unwrap_err(),
            ] {
                assert_eq!(
                    error.downcast_ref::<OffsetPastEnd>(),
                    Some(&OffsetPastEnd { total: matches })
                );
                assert_eq!(
                    error.to_string(),
                    format!("string offset exceeds total {matches}")
                );
            }
        }
        // A damaged chunk fails with an error of another kind.
        let directory = object_directory(&scratch.0, &binary_id, false).unwrap();
        let path = index_path(&directory, &index.index_id);
        let mut damaged = fs::read(&path).unwrap();
        damaged[ROW_HEADER_BYTES] ^= 0x20;
        fs::remove_file(&path).unwrap();
        fs::write(&path, &damaged).unwrap();
        let error = page(
            &scratch.0,
            &binary_id,
            &index.index_id,
            &StringQuery::default(),
            1,
            4,
        )
        .unwrap_err();
        assert!(error.downcast_ref::<OffsetPastEnd>().is_none(), "{error:#}");
    }

    #[test]
    fn index_is_content_addressed_rediscoverable_and_verified() {
        let scratch = fixtures::Scratch::new("strings-verify");
        assert!(find_index(&scratch.0, &"0".repeat(64)).unwrap().is_none());
        let (binary_id, index) = built(&scratch.0, &fixtures::elf64());
        let StringBuild::Built(again) = build(&scratch.0, &binary_id).unwrap() else {
            panic!("second build should succeed");
        };
        assert_eq!(again.index_id, index.index_id);
        let found = find_index(&scratch.0, &binary_id).unwrap().unwrap();
        assert_eq!(found.index_id, index.index_id);
        assert_eq!(list_indexes(&scratch.0, &binary_id).unwrap().len(), 1);

        let directory = object_directory(&scratch.0, &binary_id, false).unwrap();
        let path = index_path(&directory, &index.index_id);
        let original = fs::read(&path).unwrap();
        // Damage one text byte of the first row. The chunk digest rejects it.
        let mut damaged = original.clone();
        damaged[ROW_HEADER_BYTES] ^= 0x20;
        fs::remove_file(&path).unwrap();
        fs::write(&path, &damaged).unwrap();
        let error = page(
            &scratch.0,
            &binary_id,
            &index.index_id,
            &StringQuery::default(),
            0,
            4,
        )
        .unwrap_err();
        assert!(format!("{error:#}").contains("chunk digest mismatch"));
        // Damage the manifest. Its digest no longer equals the index ID.
        let mut damaged = original.clone();
        let at = damaged.len() - TRAILER_BYTES as usize - 2;
        damaged[at] ^= 1;
        fs::write(&path, &damaged).unwrap();
        assert!(find_index(&scratch.0, &binary_id).unwrap().is_none());
        fs::write(&path, &original).unwrap();
        assert!(find_index(&scratch.0, &binary_id).unwrap().is_some());

        // A non-native object is an explicit unsupported state.
        let text = import_fixture(&scratch.0, b"plain text that is not an image");
        assert!(matches!(
            build(&scratch.0, &text).unwrap(),
            StringBuild::Unsupported(_)
        ));
    }

    #[test]
    fn string_users_require_a_data_reference_index() {
        use crate::{discovery::DiscoveryLimits, sweep};

        let scratch = fixtures::Scratch::new("strings-xref");
        let root = &scratch.0;
        let (binary_id, index) = built(root, &fixtures::elf64());
        let query = StringQuery {
            contains: Some("Hello, zword!".to_owned()),
            ..StringQuery::default()
        };
        let join = |reference_index: Option<&str>| {
            references_to_strings(
                root,
                &binary_id,
                &index.index_id,
                reference_index,
                &query,
                0,
                4,
                8,
            )
            .unwrap()
        };

        // No sweep and no index: the string is returned with an explicit state.
        let missing = join(None);
        assert_eq!(missing.status, "index_not_built");
        assert_eq!(missing.reference_index.state, ReferenceIndexState::NotBuilt);
        assert!(missing.reference_index.next.is_some());
        assert_eq!(missing.strings.len(), 1);
        assert_eq!(
            missing.strings[0].references_state,
            StringReferenceState::IndexNotBuilt
        );

        let limits = DiscoveryLimits {
            max_scan_bytes: 0,
            ..DiscoveryLimits::default()
        };
        let prepared = sweep::prepare_sweep(root, &binary_id, limits).unwrap();
        let mut progress = prepared.clone();
        while progress.pending > 0 {
            progress = sweep::run_sweep_slice(root, &binary_id, &prepared.sweep_id, 8).unwrap();
        }

        // An index without data references cannot answer the question.
        let control = references::build(root, &binary_id, &prepared.sweep_id).unwrap();
        let without = join(None);
        assert_eq!(without.status, "index_not_built");
        assert_eq!(
            without.reference_index.state,
            ReferenceIndexState::NoDataReferences
        );
        let pinned = join(Some(&control.index_id));
        assert_eq!(pinned.status, "index_not_built");

        let data =
            references::build_with_options(root, &binary_id, &prepared.sweep_id, true).unwrap();
        let joined = join(None);
        assert_ne!(joined.status, "index_not_built");
        assert_eq!(joined.reference_index.state, ReferenceIndexState::Ready);
        assert_eq!(
            joined.reference_index.index.as_ref().unwrap().index_id,
            data.index_id
        );
        let row = &joined.strings[0];
        assert_eq!(row.references_state, StringReferenceState::Found);
        assert_eq!(row.reference_total, 1);
        // `lea rax, [rip+0x2000f9]` at 0x400100 in `main` addresses 0x600200.
        let user = &row.references[0];
        assert_eq!(user.reference.source, 0x400100);
        assert_eq!(user.reference.function_address, 0x400100);
        assert_eq!(user.reference.bytes, "488d05f9002000");
        assert_eq!(user.function_name.as_deref(), Some("main"));

        // A mapped string that no instruction addresses, and an unmapped one.
        let unused = references_to_strings(
            root,
            &binary_id,
            &index.index_id,
            None,
            &StringQuery {
                contains: Some("rw-string".to_owned()),
                ..StringQuery::default()
            },
            0,
            4,
            8,
        )
        .unwrap();
        assert_eq!(
            unused.strings[0].references_state,
            StringReferenceState::None
        );
        let unmapped = references_to_strings(
            root,
            &binary_id,
            &index.index_id,
            None,
            &StringQuery {
                contains: Some("GCC: fixture".to_owned()),
                ..StringQuery::default()
            },
            0,
            4,
            8,
        )
        .unwrap();
        assert_eq!(
            unmapped.strings[0].references_state,
            StringReferenceState::Unmapped
        );
    }

    #[test]
    fn elf32_rows_use_the_32_bit_header_layouts() {
        let scratch = fixtures::Scratch::new("strings-elf32");
        let (binary_id, index) = built(&scratch.0, &fixtures::elf32());
        assert_eq!(index.metadata.format, "elf");
        assert_eq!(index.metadata.architecture, "i386");
        assert_eq!(index.metadata.status, StringStatus::Complete);
        let rows = all(&scratch.0, &binary_id, &index.index_id);
        // .rodata is file 0x120 at 0x08048120, inside the R+X load segment.
        // The section has only SHF_ALLOC, so it is read-only data.
        let hello = by_text(&rows, "Hello, elf32!");
        assert_eq!(hello.file_offset, 0x120);
        assert_eq!(hello.address, Some(0x0804_8120));
        assert_eq!(hello.section.as_deref(), Some(".rodata"));
        assert_eq!(hello.evidence, StringEvidence::TerminatedReadOnlyData);
        // .dynstr at 0x190 has no SHF_ALLOC flag and is past the segment.
        let name = by_text(&rows, "write");
        assert_eq!(name.file_offset, 0x191);
        assert_eq!(name.address, None);
        assert_eq!(name.section.as_deref(), Some(".dynstr"));
    }

    #[test]
    fn relocatable_object_rows_have_no_address_but_keep_section_evidence() {
        let scratch = fixtures::Scratch::new("strings-reloc");
        let (binary_id, index) = built(&scratch.0, &fixtures::elf64_relocatable());
        assert!(
            index
                .metadata
                .warnings
                .iter()
                .any(|warning| warning.contains("relocatable object")),
            "{:?}",
            index.metadata.warnings
        );
        let rows = all(&scratch.0, &binary_id, &index.index_id);
        // Both sections have sh_addr 0. Reporting 0 + offset would give two
        // different strings the same address, so no address is reported.
        let first = by_text(&rows, "first-text");
        let second = by_text(&rows, "second-text");
        assert_eq!((first.file_offset, second.file_offset), (0x100, 0x200));
        assert_eq!((first.address, second.address), (None, None));
        assert_eq!(first.section.as_deref(), Some(".rodata.a"));
        assert_eq!(second.section.as_deref(), Some(".rodata.b"));
        // The sections are still allocated read-only data.
        assert_eq!(first.evidence, StringEvidence::TerminatedReadOnlyData);
        assert_eq!(first.confidence, Confidence::High);
        // A non-allocated table stays unmapped file bytes.
        let name = by_text(&rows, "shared");
        assert_eq!(name.evidence, StringEvidence::UnmappedFileBytes);
        // An address filter cannot match a row without an address.
        let at_zero = page(
            &scratch.0,
            &binary_id,
            &index.index_id,
            &StringQuery {
                address: Some(0),
                ..StringQuery::default()
            },
            0,
            8,
        )
        .unwrap();
        assert_eq!(at_zero.total, 0);
    }

    #[test]
    fn scan_budgets_stop_the_scan_and_mark_the_index_partial() {
        let scratch = fixtures::Scratch::new("strings-budget");
        let root = &scratch.0;
        let binary_id = import_fixture(root, &fixtures::elf64());
        let snapshot = open_snapshot(root, &binary_id).unwrap();
        let build = |limits| {
            let StringBuild::Built(index) =
                build_with_limits(root, &binary_id, &snapshot, limits).unwrap()
            else {
                panic!("fixture should be supported");
            };
            index
        };
        let whole = build(SCAN_LIMITS);
        assert_eq!(whole.metadata.status, StringStatus::Complete);
        assert!(!whole.metadata.coverage.budget_limited);
        assert!(whole.metadata.coverage.strings > 2);

        let rows = build(ScanLimits {
            max_rows: 2,
            ..SCAN_LIMITS
        });
        assert_eq!(rows.metadata.status, StringStatus::Partial);
        assert!(rows.metadata.coverage.budget_limited);
        assert_eq!(rows.metadata.coverage.strings, 2);
        assert!(
            rows.metadata
                .warnings
                .iter()
                .any(|warning| warning.contains("budget")),
            "{:?}",
            rows.metadata.warnings
        );
        assert_ne!(rows.index_id, whole.index_id);

        // 0x210 bytes end after "Hello, zword!" at 0x200 and before the
        // UTF-16 string at 0x210 and everything after it.
        let bytes = build(ScanLimits {
            max_bytes: 0x210,
            ..SCAN_LIMITS
        });
        assert_eq!(bytes.metadata.status, StringStatus::Partial);
        assert!(bytes.metadata.coverage.budget_limited);
        assert_eq!(bytes.metadata.coverage.scanned_bytes, 0x210);
        assert_eq!(
            bytes.metadata.coverage.image_bytes,
            fixtures::elf64().len() as u64
        );
        let listed = all(root, &binary_id, &bytes.index_id);
        assert!(listed.iter().any(|row| row.text == "Hello, zword!"));
        assert!(listed.iter().all(|row| row.file_offset < 0x210));
        assert!(listed.iter().all(|row| row.text != "rw-string"));
        // Each budget produced its own content-addressed index.
        assert_eq!(list_indexes(root, &binary_id).unwrap().len(), 3);
    }

    #[test]
    fn string_users_are_unsupported_for_instruction_sets_without_data_references() {
        use crate::{discovery::DiscoveryLimits, sweep};

        let scratch = fixtures::Scratch::new("strings-xref-i386");
        let root = &scratch.0;
        let (binary_id, index) = built(root, &fixtures::elf32());
        let query = StringQuery {
            contains: Some("Hello, elf32!".to_owned()),
            ..StringQuery::default()
        };
        let join = || {
            references_to_strings(root, &binary_id, &index.index_id, None, &query, 0, 4, 8).unwrap()
        };
        let before = join();
        assert_eq!(before.status, "unsupported");
        assert_eq!(
            before.reference_index.state,
            ReferenceIndexState::UnsupportedArchitecture
        );
        assert!(before.reference_index.next.unwrap().contains("x86-64"));
        assert_eq!(
            before.strings[0].references_state,
            StringReferenceState::Unsupported
        );

        // Even a data-reference index for this image holds no data rows, so
        // "none" would wrongly read as "no function uses the string".
        let limits = DiscoveryLimits {
            max_scan_bytes: 0,
            ..DiscoveryLimits::default()
        };
        let prepared = sweep::prepare_sweep(root, &binary_id, limits).unwrap();
        while sweep::run_sweep_slice(root, &binary_id, &prepared.sweep_id, 8)
            .unwrap()
            .pending
            > 0
        {}
        let data =
            references::build_with_options(root, &binary_id, &prepared.sweep_id, true).unwrap();
        assert_eq!(data.metadata.coverage.data_references, 0);
        let after = join();
        assert_eq!(after.status, "unsupported");
        assert_eq!(
            after.strings[0].references_state,
            StringReferenceState::Unsupported
        );
        assert!(after.strings[0].references.is_empty());
    }

    #[test]
    fn string_reference_pages_bound_their_total_rows() {
        let scratch = fixtures::Scratch::new("strings-xref-bound");
        let root = &scratch.0;
        let (binary_id, index) = built(root, &fixtures::elf64());
        let join = |limit, max_references| {
            references_to_strings(
                root,
                &binary_id,
                &index.index_id,
                None,
                &StringQuery::default(),
                0,
                limit,
                max_references,
            )
        };
        // 32 strings of 128 references each is 4096 rows, four times the bound.
        let error = join(32, 128).unwrap_err();
        let message = format!("{error:#}");
        assert!(message.contains("must not exceed 1024"), "{message}");
        assert!(message.contains("read_references_to"), "{message}");
        assert!(join(32, 32).is_ok());
        assert!(join(8, 128).is_ok());
        assert!(join(9, 128).is_err());
    }

    #[test]
    fn damaged_headers_never_panic_and_stay_bounded() {
        let images = [
            fixtures::elf64(),
            fixtures::elf32(),
            fixtures::elf64_relocatable(),
            fixtures::pe64(),
            fixtures::macho64(),
        ];
        let mut scanned = 0_usize;
        for fixture in &images {
            // The headers and load commands, and for ELF the section table.
            let mut damaged = fixtures::mutations(fixture, 0x240);
            let tail = fixture.len().saturating_sub(0x2c0);
            for mut copy in fixtures::mutations(&fixture[tail..], 0x2c0) {
                let mut whole = fixture[..tail].to_vec();
                whole.append(&mut copy);
                damaged.push(whole);
            }
            for bytes in damaged {
                let length = bytes.len() as u64;
                let single_pass = runs(&scan_bytes(&bytes));
                let mut source = Source::from_bytes(bytes);
                // Not being an image, or failing to parse, is fine. A panic,
                // an out-of-file row, or an unbounded warning list is not.
                let Ok(Some(result)) = scan_image(&mut source, SCAN_LIMITS) else {
                    continue;
                };
                scanned += 1;
                assert!(result.warnings.len() <= 20, "{:?}", result.warnings);
                assert!(result.regions.len() <= MAX_STORED_REGIONS);
                assert_eq!(result.scan.scanned_bytes, length);
                for row in &result.scan.rows {
                    assert!(row.file_offset + u64::from(row.byte_length) <= length);
                    assert!(
                        row.region == NO_REGION || (row.region as usize) < result.regions.len()
                    );
                }
                // Scanning data first and code second, each range on its
                // own, finds the runs of one pass over the whole file.
                assert_eq!(stored_runs(&result.scan.rows), single_pass);
                assert!(
                    result
                        .regions
                        .iter()
                        .all(|region| region.rows_complete == Some(true))
                );
            }
        }
        // Most single-field changes leave a file the scanner still accepts.
        assert!(scanned > 1000, "{scanned}");
    }

    type RunKey = (u64, u64, Encoding, bool, String);

    fn runs(found: &[Found]) -> Vec<RunKey> {
        let mut runs: Vec<RunKey> = found
            .iter()
            .map(|run| {
                let text = run.text.clone();
                (
                    run.offset,
                    run.byte_length,
                    run.encoding,
                    run.nul_terminated,
                    text,
                )
            })
            .collect();
        runs.sort();
        runs
    }

    fn stored_runs(rows: &[Row]) -> Vec<RunKey> {
        let mut runs: Vec<RunKey> = rows
            .iter()
            .map(|row| {
                let length = u64::from(row.byte_length);
                let text = row.text.to_string();
                (
                    row.file_offset,
                    length,
                    row.encoding,
                    row.nul_terminated,
                    text,
                )
            })
            .collect();
        runs.sort();
        runs
    }

    /// `count` NUL-terminated runs `"{prefix}{n:05}"`, one after another.
    fn numbered(prefix: &str, count: usize) -> Vec<u8> {
        let mut bytes = Vec::new();
        for n in 0..count {
            bytes.extend_from_slice(format!("{prefix}{n:05}\0").as_bytes());
        }
        bytes
    }

    #[test]
    fn a_run_started_in_the_lead_does_not_force_another_scan_to_eof() {
        let mut source = Source::from_bytes(vec![b'A'; 96]);
        // A read past the first tail chunk would fail. The long narrow
        // run is owned by an earlier range. Only a final wide unit can
        // still start here.
        source.size = 1 << 20;
        let limit = source.size;
        let result = scan_range(
            &mut source,
            &mut [0; 32],
            (32, 64),
            limit,
            &mut 0,
            &mut |_| panic!("foreign row"),
        )
        .unwrap();
        assert_eq!(result.missing_from, None);
        assert_eq!(result.scanned, 32);
    }

    #[test]
    fn a_byte_cutoff_keeps_the_first_partial_range_without_repeating_its_tail() {
        let mut source = Source::from_bytes(vec![b'A'; 4097]);
        let mut settled = 0;
        let first = scan_range(
            &mut source,
            &mut [0; 32],
            (32, 64),
            4096,
            &mut settled,
            &mut |_| panic!("foreign row"),
        )
        .unwrap();
        assert_eq!(first.missing_from, Some(32));
        // The cutoff is known. The second range must not reread the
        // remaining thousands of bytes to obtain the same bound.
        let mut shorter = Source::from_bytes(vec![b'A'; 160]);
        shorter.size = 4097;
        let next = scan_range(
            &mut shorter,
            &mut [0; 32],
            (96, 128),
            4096,
            &mut settled,
            &mut |_| panic!("foreign row"),
        )
        .unwrap();
        assert_eq!(next.scanned, 32);
    }

    #[test]
    fn missing_section_note_only_describes_the_index() {
        let query = StringQuery {
            section: Some(".unindexed".to_owned()),
            ..Default::default()
        };
        let result = section_coverage(&query, &[], StringStatus::Partial).unwrap();
        assert_eq!(result.status, SectionStatus::NotFound);
        assert_eq!(
            result.note,
            Some("No indexed section or segment has this exact name.")
        );
    }

    /// Runs that cross a section boundary in either direction, in both
    /// encodings, start in the section they start in, as in one pass.
    #[test]
    fn runs_across_region_boundaries_match_one_pass() {
        // .text is 0x200 file bytes at 0x200. Its last bytes start a run
        // that continues into .rdata, and a UTF-16 run ends .rdata's first
        // unit after the boundary.
        let mut text = vec![0xc3_u8; 0x200];
        text[0x1f8..].copy_from_slice(b"crossesA");
        let mut rdata = b"ndKeepsGoing\0".to_vec();
        rdata.extend_from_slice(b"\0\0\0");
        for unit in "wide in rdata".encode_utf16() {
            rdata.extend_from_slice(&unit.to_le_bytes());
        }
        rdata.extend_from_slice(&[0, 0]);
        let mut utf16_text = vec![0_u8; 0x200];
        for (index, unit) in "wide crossing code".encode_utf16().enumerate() {
            let at = 0x1f0 + 2 * index;
            if at + 2 <= utf16_text.len() {
                utf16_text[at..at + 2].copy_from_slice(&unit.to_le_bytes());
            }
        }
        let mut wide_rdata = Vec::new();
        for unit in "rest of the wide run".encode_utf16() {
            wide_rdata.extend_from_slice(&unit.to_le_bytes());
        }
        wide_rdata.extend_from_slice(&[0, 0]);
        for bytes in [
            fixtures::pe64_sections(&text, &rdata),
            fixtures::pe64_sections(&utf16_text, &wide_rdata),
            fixtures::elf64(),
            fixtures::macho64(),
            fixtures::elf32(),
        ] {
            let single_pass = runs(&scan_bytes(&bytes));
            let mut source = Source::from_bytes(bytes);
            let scanned = scan_image(&mut source, SCAN_LIMITS).unwrap().unwrap();
            assert_eq!(stored_runs(&scanned.scan.rows), single_pass);
        }
        let scratch = fixtures::Scratch::new("strings-boundary");
        let (binary_id, index) = built(&scratch.0, &fixtures::pe64_sections(&text, &rdata));
        let rows = all(&scratch.0, &binary_id, &index.index_id);
        let crossing = by_text(&rows, "crossesAndKeepsGoing");
        assert_eq!(crossing.section.as_deref(), Some(".text"));
        assert_eq!(crossing.evidence, StringEvidence::ExecutableRegion);
        assert_eq!(index.metadata.status, StringStatus::Complete);
        assert!(index.metadata.coverage.bounded_by.is_empty());
    }

    /// Issue #39: the runs of a large code section used to fill the rows in
    /// file order before the scan reached `.rdata`. Data is scanned first
    /// now, and code takes the rows that are left.
    #[test]
    fn code_runs_give_way_to_data_runs_when_the_rows_run_out() {
        let scratch = fixtures::Scratch::new("strings-code-gives-way");
        let root = &scratch.0;
        let mut text = vec![0xc3];
        text.extend(numbered("code", 8));
        let rdata = numbered("data", 3);
        let bytes = fixtures::pe64_sections(&text, &rdata);
        let binary_id = import_fixture(root, &bytes);
        let snapshot = open_snapshot(root, &binary_id).unwrap();
        let build = |max_rows| {
            let StringBuild::Built(index) = build_with_limits(
                root,
                &binary_id,
                &snapshot,
                ScanLimits {
                    max_rows,
                    ..SCAN_LIMITS
                },
            )
            .unwrap() else {
                panic!("fixture should be supported");
            };
            index
        };
        // Each run is 10 bytes: "code00000\0". .text starts at 0x200 with
        // `ret`, .rdata at 0x400.
        let code_run = |n: u64| 0x201 + 10 * n;
        let data_run = |n: u64| 0x400 + 10 * n;
        let whole = build(MAX_STRINGS);
        assert_eq!(whole.metadata.status, StringStatus::Complete);
        // The section names in the headers, 3 runs of data and 8 of code.
        assert_eq!(whole.metadata.coverage.strings, 13);
        assert_eq!(whole.metadata.coverage.executable_region, 8);

        // 2 header runs and 3 data runs, then the first code run.
        let six = build(6);
        let coverage = &six.metadata.coverage;
        assert_eq!(six.metadata.status, StringStatus::Partial);
        assert!(coverage.budget_limited);
        assert_eq!(coverage.bounded_by, [ScanBound::MaxRows]);
        assert_eq!(coverage.strings, 6);
        assert_eq!(coverage.terminated_read_only_data, 3);
        assert_eq!(coverage.executable_region, 1);
        assert_eq!(coverage.data_complete_before_file_offset, None);
        assert_eq!(
            coverage.executable_complete_before_file_offset,
            Some(code_run(1))
        );
        assert!(
            six.metadata
                .warnings
                .iter()
                .any(|warning| warning.contains("inside executable regions")),
            "{:?}",
            six.metadata.warnings
        );
        let rows = all(root, &binary_id, &six.index_id);
        assert_eq!(by_text(&rows, "data00002").file_offset, data_run(2));
        assert_eq!(by_text(&rows, "code00000").file_offset, code_run(0));
        assert!(rows.iter().all(|row| row.text != "code00001"));

        // A section query says whether the section is whole in the index.
        let section = |index: &StringIndex, name: &str| {
            let query = StringQuery {
                section: Some(name.to_owned()),
                ..StringQuery::default()
            };
            let page = page(root, &binary_id, &index.index_id, &query, 0, 32).unwrap();
            let loaded = load(root, &binary_id, &index.index_id).unwrap().unwrap();
            let held = loaded.page(&query, 0, 32).unwrap();
            assert_eq!(
                serde_json::to_value(&held.section_coverage).unwrap(),
                serde_json::to_value(&page.section_coverage).unwrap()
            );
            (page.total, page.section_coverage.unwrap())
        };
        let (total, rdata_coverage) = section(&six, ".rdata");
        assert_eq!(total, 3);
        assert_eq!(rdata_coverage.status, SectionStatus::Complete);
        assert_eq!((rdata_coverage.regions, rdata_coverage.note), (1, None));
        let (total, text_coverage) = section(&six, ".text");
        assert_eq!(total, 1);
        assert_eq!(text_coverage.status, SectionStatus::Partial);
        assert!(text_coverage.note.unwrap().contains("search_bytes"));
        let (total, missing) = section(&six, ".nothere");
        assert_eq!(total, 0);
        assert_eq!(missing.status, SectionStatus::NotFound);
        let (_, whole_text) = section(&whole, ".text");
        assert_eq!(whole_text.status, SectionStatus::Complete);
        let unfiltered = page(
            root,
            &binary_id,
            &six.index_id,
            &StringQuery::default(),
            0,
            1,
        )
        .unwrap();
        assert!(unfiltered.section_coverage.is_none());

        // The data runs alone fill 3 rows: the third data run and every
        // code run are missing.
        let three = build(3);
        let coverage = &three.metadata.coverage;
        assert_eq!(coverage.strings, 3);
        assert_eq!(coverage.executable_region, 0);
        assert_eq!(coverage.data_complete_before_file_offset, Some(data_run(1)));
        assert_eq!(coverage.executable_complete_before_file_offset, Some(0x200));
        assert_eq!(section(&three, ".rdata").1.status, SectionStatus::Partial);
        assert_eq!(section(&three, ".text").1.status, SectionStatus::Partial);
    }

    /// The same at the real row budget: a `.text` with more printable runs
    /// than the index holds, then one string in `.rdata`.
    #[test]
    fn a_string_in_rdata_is_indexed_past_a_code_section_that_fills_the_rows() {
        let scratch = fixtures::Scratch::new("strings-issue-39");
        let root = &scratch.0;
        let mut text = Vec::with_capacity(5 * (MAX_STRINGS + 1000));
        for _ in 0..MAX_STRINGS + 1000 {
            text.extend_from_slice(b"aaaa\0");
        }
        let bytes = fixtures::pe64_sections(&text, b"remote-debugging-port\0");
        let rdata_offset = 0x200 + (text.len() as u64).next_multiple_of(0x200);
        let path = fixtures::write(root, &bytes);
        let binary_id = crate::store::snapshot_input(&path, root, 16 << 20)
            .unwrap()
            .binary_id;
        let StringBuild::Built(index) = build(root, &binary_id).unwrap() else {
            panic!("fixture should be supported");
        };
        let coverage = &index.metadata.coverage;
        assert_eq!(index.metadata.profile, "native-strings-v2");
        assert_eq!(index.metadata.status, StringStatus::Partial);
        assert_eq!(coverage.strings, MAX_STRINGS);
        assert_eq!(coverage.terminated_read_only_data, 1);
        assert_eq!(coverage.data_complete_before_file_offset, None);
        // Two section names in the headers and the .rdata string were
        // stored first.
        assert_eq!(coverage.executable_region, MAX_STRINGS - 3);
        assert_eq!(
            coverage.executable_complete_before_file_offset,
            Some(0x200 + 5 * (MAX_STRINGS as u64 - 3))
        );
        let query = |section: Option<&str>| StringQuery {
            contains: Some("remote-debugging-port".to_owned()),
            section: section.map(str::to_owned),
            ..StringQuery::default()
        };
        for section in [None, Some(".rdata")] {
            let found = page(root, &binary_id, &index.index_id, &query(section), 0, 8).unwrap();
            assert_eq!(found.total, 1);
            let row = &found.strings[0];
            assert_eq!(row.file_offset, rdata_offset);
            assert_eq!(row.section.as_deref(), Some(".rdata"));
            assert_eq!(row.evidence, StringEvidence::TerminatedReadOnlyData);
        }
        let in_rdata = page(
            root,
            &binary_id,
            &index.index_id,
            &query(Some(".rdata")),
            0,
            8,
        )
        .unwrap()
        .section_coverage
        .unwrap();
        assert_eq!(in_rdata.status, SectionStatus::Complete);
        let text_query = StringQuery {
            section: Some(".text".to_owned()),
            ..StringQuery::default()
        };
        let in_text = page(root, &binary_id, &index.index_id, &text_query, 0, 1)
            .unwrap()
            .section_coverage
            .unwrap();
        assert_eq!(in_text.status, SectionStatus::Partial);
    }
}
