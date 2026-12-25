//! Wii U RPX/RPL loader and standard ELF32 synthesizer.
//!
//! An RPX/RPL is a big-endian PowerPC ELF32 with the Cafe OS ABI marker,
//! compressed sections, RPL import/export tables, and relocations against
//! link-time placeholder addresses. `layout` decompresses the sections,
//! applies relocations, builds import thunks and REL24 trampolines, and
//! emits a conventional `ET_EXEC` ELF32 that ordinary ELF readers accept.

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs::File,
    io::Read,
    path::Path,
};

use anyhow::{Context, Result, anyhow, bail, ensure};
use flate2::read::ZlibDecoder;

pub const LAYOUT_VERSION: u32 = 1;
pub const MAX_RPX_BYTES: u64 = 256 << 20;

const MAX_UNCOMPRESSED_SECTION_BYTES: u64 = 256 << 20;
const MAX_UNCOMPRESSED_TOTAL_BYTES: u64 = 512 << 20;

const SHF_WRITE: u32 = 0x1;
const SHF_ALLOC: u32 = 0x2;
const SHF_EXECINSTR: u32 = 0x4;
const SHF_RPL_ZLIB: u32 = 0x0800_0000;

const SHT_NULL: u32 = 0;
const SHT_PROGBITS: u32 = 1;
const SHT_SYMTAB: u32 = 2;
const SHT_STRTAB: u32 = 3;
const SHT_RELA: u32 = 4;
const SHT_NOBITS: u32 = 8;
const SHT_RPL_EXPORTS: u32 = 0x8000_0001;
const SHT_RPL_IMPORTS: u32 = 0x8000_0002;
const SHT_RPL_FILEINFO: u32 = 0x8000_0004;

const ELFCLASS32: u8 = 1;
const ELFDATA2MSB: u8 = 2;
const ELF_IDENT_OS_CAFE: u8 = 0xCA;
const ELF_FILETYPE_CAFE_RPL: u16 = 0xFE01;
const EM_PPC: u16 = 20;

const STB_LOCAL: u8 = 0;
const STB_GLOBAL: u8 = 1;
const STB_WEAK: u8 = 2;
const STT_OBJECT: u8 = 1;
const STT_FUNC: u8 = 2;
const STT_TLS: u8 = 6;

const PF_X: u32 = 1;
const PF_W: u32 = 2;
const PF_R: u32 = 4;

const R_PPC_NONE: u8 = 0;
const R_PPC_ADDR32: u8 = 1;
const R_PPC_ADDR16_LO: u8 = 4;
const R_PPC_ADDR16_HI: u8 = 5;
const R_PPC_ADDR16_HA: u8 = 6;
const R_PPC_REL24: u8 = 10;
const R_PPC_REL14: u8 = 11;
const R_PPC_DTPMOD32: u8 = 68;
const R_PPC_DTPREL32: u8 = 78;
const R_PPC_EMB_SDA21: u8 = 109;
const R_PPC_GHS_REL16_HA: u8 = 251;
const R_PPC_GHS_REL16_HI: u8 = 252;
const R_PPC_GHS_REL16_LO: u8 = 253;

const THUNK_SIZE: u32 = 16;
const TRAMPOLINE_SIZE: u32 = 16;
const IMPORT_HEADER_SIZE: u32 = 8;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RpxLayout {
    pub bytes: Vec<u8>,
    pub warnings: Vec<String>,
}

/// Returns whether `head` starts with a Wii U RPX/RPL ELF32 header.
pub fn is_wiiu_rpx(head: &[u8]) -> bool {
    if head.len() < 20 {
        return false;
    }
    let magic_ok = &head[..4] == b"\x7fELF" || &head[..4] == b"\x7eELF";
    magic_ok
        && head[4] == ELFCLASS32
        && head[5] == ELFDATA2MSB
        && head[7] == ELF_IDENT_OS_CAFE
        && u16::from_be_bytes([head[16], head[17]]) == ELF_FILETYPE_CAFE_RPL
        && u16::from_be_bytes([head[18], head[19]]) == EM_PPC
}

/// Returns whether `path` begins with a Wii U RPX/RPL ELF32 header.
pub fn is_wiiu_rpx_file(path: &Path) -> bool {
    let mut header = [0_u8; 20];
    File::open(path)
        .and_then(|mut file| file.read_exact(&mut header))
        .is_ok()
        && is_wiiu_rpx(&header)
}

fn u16_be(data: &[u8], offset: usize) -> Option<u16> {
    let end = offset.checked_add(2)?;
    let bytes: [u8; 2] = data.get(offset..end)?.try_into().ok()?;
    Some(u16::from_be_bytes(bytes))
}

fn u32_be(data: &[u8], offset: usize) -> Option<u32> {
    let end = offset.checked_add(4)?;
    let bytes: [u8; 4] = data.get(offset..end)?.try_into().ok()?;
    Some(u32::from_be_bytes(bytes))
}

fn i16_be(data: &[u8], offset: usize) -> Option<i16> {
    u16_be(data, offset).map(|value| value as i16)
}

fn c_string(data: &[u8], offset: u32) -> Option<String> {
    let start = usize::try_from(offset).ok()?;
    let tail = data.get(start..)?;
    let end = tail
        .iter()
        .position(|&byte| byte == 0)
        .unwrap_or(tail.len());
    Some(String::from_utf8_lossy(&tail[..end]).into_owned())
}

fn align_up(value: u64, align: u64) -> Option<u64> {
    if align <= 1 {
        return Some(value);
    }
    let mask = align.checked_sub(1)?;
    value.checked_add(mask).map(|v| v & !mask)
}

fn align_down(value: u64, align: u64) -> u64 {
    if align <= 1 {
        value
    } else {
        value & !(align - 1)
    }
}

struct RawSection {
    name_off: u32,
    sh_type: u32,
    sh_flags: u32,
    sh_addr: u32,
    sh_size: u32,
    sh_link: u32,
    sh_info: u32,
    sh_addralign: u32,
    sh_entsize: u32,
    data: Vec<u8>,
    name: String,
}

impl RawSection {
    fn mapped_size(&self) -> Result<u32> {
        if self.sh_type == SHT_NOBITS {
            return Ok(self.sh_size);
        }
        u32::try_from(self.data.len()).context("decompressed section exceeds 4 GiB")
    }
}

struct RawShdr {
    name_off: u32,
    sh_type: u32,
    sh_flags: u32,
    sh_addr: u32,
    sh_offset: u32,
    sh_size: u32,
    sh_link: u32,
    sh_info: u32,
    sh_addralign: u32,
    sh_entsize: u32,
}

fn parse_shdr(data: &[u8], offset: usize) -> Result<RawShdr> {
    let end = offset
        .checked_add(40)
        .context("section header offset overflow")?;
    let bytes = data
        .get(offset..end)
        .ok_or_else(|| anyhow!("section header at {offset:#x} extends beyond the file"))?;
    let read = |at: usize| -> Result<u32> {
        u32_be(bytes, at).ok_or_else(|| anyhow!("truncated section header at {offset:#x}"))
    };
    Ok(RawShdr {
        name_off: read(0)?,
        sh_type: read(4)?,
        sh_flags: read(8)?,
        sh_addr: read(12)?,
        sh_offset: read(16)?,
        sh_size: read(20)?,
        sh_link: read(24)?,
        sh_info: read(28)?,
        sh_addralign: read(32)?,
        sh_entsize: read(36)?,
    })
}

#[derive(Clone, Copy, Default)]
struct FileInfo {
    present: bool,
    text_size: u32,
    tramp_adj: u32,
    sda_base: u32,
    sda2_base: u32,
    is_rpx: bool,
    tls_module_index: Option<i16>,
}

fn parse_sections(bytes: &[u8], warnings: &mut Vec<String>) -> Result<Vec<RawSection>> {
    let shoff = u32_be(bytes, 32).context("ELF header lacks e_shoff")? as usize;
    let shentsize = usize::from(u16_be(bytes, 46).context("ELF header lacks e_shentsize")?);
    let raw_shnum = u16_be(bytes, 48).context("ELF header lacks e_shnum")?;
    let raw_shstrndx = u16_be(bytes, 50).context("ELF header lacks e_shstrndx")?;
    ensure!(
        shentsize >= 40,
        "ELF section header entry size {shentsize} is below 40"
    );

    let sh0 = parse_shdr(bytes, shoff)?;
    let shnum_u32 = if raw_shnum == 0 {
        sh0.sh_size
    } else {
        u32::from(raw_shnum)
    };
    let shstr_u32 = if raw_shstrndx == 0xFFFF {
        sh0.sh_link
    } else {
        u32::from(raw_shstrndx)
    };
    ensure!(shnum_u32 >= 1, "ELF section count is zero");
    ensure!(
        shnum_u32 <= 65_280,
        "ELF has too many section headers ({shnum_u32} > 65280)"
    );
    let shnum = shnum_u32 as usize;
    let shstrndx = if (shstr_u32 as usize) < shnum {
        Some(shstr_u32 as usize)
    } else {
        warnings.push(format!(
            "ELF section string table index {shstr_u32} is outside {shnum} sections; section names omitted"
        ));
        None
    };
    let table_size = shentsize
        .checked_mul(shnum)
        .context("ELF section header table size overflows")?;
    let table_end = shoff
        .checked_add(table_size)
        .context("ELF section header table end overflows")?;
    ensure!(
        table_end <= bytes.len(),
        "ELF section header table extends beyond the file"
    );

    let mut headers = Vec::with_capacity(shnum);
    for index in 0..shnum {
        let offset = shoff + index * shentsize;
        let hdr =
            parse_shdr(bytes, offset).with_context(|| format!("invalid section header {index}"))?;
        headers.push(hdr);
    }

    let mut sections = Vec::with_capacity(shnum);
    let mut total_uncompressed: u64 = 0;
    let charge_total = |total: &mut u64, add: u64, index: usize| -> Result<()> {
        let new_total = total
            .checked_add(add)
            .context("uncompressed size total overflows")?;
        ensure!(
            new_total <= MAX_UNCOMPRESSED_TOTAL_BYTES,
            "section {index} would raise the total uncompressed size above {MAX_UNCOMPRESSED_TOTAL_BYTES} bytes"
        );
        *total = new_total;
        Ok(())
    };
    for (index, hdr) in headers.into_iter().enumerate() {
        let required = hdr.sh_flags & SHF_ALLOC != 0
            || matches!(
                hdr.sh_type,
                SHT_SYMTAB | SHT_STRTAB | SHT_RELA | SHT_RPL_FILEINFO
            );
        let mut data = Vec::new();
        if hdr.sh_type != SHT_NOBITS && hdr.sh_size > 0 {
            let start = u64::from(hdr.sh_offset);
            let end = start
                .checked_add(u64::from(hdr.sh_size))
                .with_context(|| format!("section {index} file range overflows"))?;
            ensure!(
                end <= bytes.len() as u64,
                "section {index} file range {start:#x}..{end:#x} extends beyond the file"
            );
            let raw = &bytes[start as usize..end as usize];
            if hdr.sh_flags & SHF_RPL_ZLIB != 0 {
                if hdr.sh_size < 4 {
                    if required {
                        bail!(
                            "section {index} is marked zlib-compressed but is shorter than 4 bytes"
                        );
                    }
                    charge_total(&mut total_uncompressed, raw.len() as u64, index)?;
                    warnings.push(format!(
                        "section {index}: zlib-compressed section is shorter than 4 bytes; keeping raw bytes"
                    ));
                    data.extend_from_slice(raw);
                } else {
                    let declared = u32_be(raw, 0)
                        .ok_or_else(|| anyhow!("section {index} has no declared zlib size"))?;
                    let declared_u64 = u64::from(declared);
                    ensure!(
                        declared_u64 <= MAX_UNCOMPRESSED_SECTION_BYTES,
                        "section {index} declares {declared_u64} uncompressed bytes, above the {MAX_UNCOMPRESSED_SECTION_BYTES}-byte per-section limit"
                    );
                    let new_total = total_uncompressed
                        .checked_add(declared_u64)
                        .context("uncompressed size total overflows")?;
                    ensure!(
                        new_total <= MAX_UNCOMPRESSED_TOTAL_BYTES,
                        "section {index} would raise the total uncompressed size above {MAX_UNCOMPRESSED_TOTAL_BYTES} bytes"
                    );
                    let decoder = ZlibDecoder::new(&raw[4..]);
                    let limit = declared_u64.saturating_add(1);
                    let mut out = Vec::new();
                    let result = decoder.take(limit).read_to_end(&mut out);
                    let failure = match result {
                        Ok(_) if out.len() as u64 == declared_u64 => None,
                        Ok(_) if out.len() as u64 > declared_u64 => Some(format!(
                            "decompressed data exceeds the declared {declared_u64} bytes"
                        )),
                        Ok(_) => Some(format!(
                            "decompressed length {} does not match declared {declared_u64} bytes",
                            out.len()
                        )),
                        Err(error) => Some(format!("zlib decode failed: {error}")),
                    };
                    if let Some(reason) = failure {
                        if required {
                            bail!("failed to decompress required section {index}: {reason}");
                        }
                        charge_total(&mut total_uncompressed, raw.len() as u64, index)?;
                        warnings.push(format!(
                            "section {index}: failed to decompress optional zlib section ({reason}); keeping raw bytes"
                        ));
                        data.clear();
                        data.extend_from_slice(raw);
                    } else {
                        total_uncompressed = new_total;
                        data = out;
                    }
                }
            } else {
                charge_total(&mut total_uncompressed, raw.len() as u64, index)?;
                data.extend_from_slice(raw);
            }
        }
        sections.push(RawSection {
            name_off: hdr.name_off,
            sh_type: hdr.sh_type,
            sh_flags: hdr.sh_flags,
            sh_addr: hdr.sh_addr,
            sh_size: hdr.sh_size,
            sh_link: hdr.sh_link,
            sh_info: hdr.sh_info,
            sh_addralign: hdr.sh_addralign,
            sh_entsize: hdr.sh_entsize,
            data,
            name: String::new(),
        });
    }

    let shstr_data = shstrndx
        .and_then(|idx| sections.get(idx))
        .map(|section| section.data.clone())
        .unwrap_or_default();
    for section in &mut sections {
        section.name = c_string(&shstr_data, section.name_off).unwrap_or_default();
    }
    Ok(sections)
}

fn parse_file_info(sections: &[RawSection], warnings: &mut Vec<String>) -> FileInfo {
    let Some(section) = sections
        .iter()
        .find(|section| section.sh_type == SHT_RPL_FILEINFO)
    else {
        return FileInfo::default();
    };
    let data = &section.data;
    if data.len() < 44 {
        warnings.push(format!(
            "RPL FILEINFO section is shorter than 44 bytes ({} bytes); ignoring fileinfo",
            data.len()
        ));
        return FileInfo::default();
    }
    let Some(version) = u32_be(data, 0) else {
        return FileInfo::default();
    };
    let Some(text_size) = u32_be(data, 4) else {
        return FileInfo::default();
    };
    let Some(tramp_adj) = u32_be(data, 32) else {
        return FileInfo::default();
    };
    let Some(sda_base) = u32_be(data, 36) else {
        return FileInfo::default();
    };
    let Some(sda2_base) = u32_be(data, 40) else {
        return FileInfo::default();
    };
    let is_rpx = version >= 0xCAFE_0401
        && data.len() >= 64
        && u32_be(data, 52).is_some_and(|flags| (flags & 0x2) != 0);
    let tls_module_index = if version >= 0xCAFE_0402 && data.len() >= 96 {
        i16_be(data, 88)
    } else {
        None
    };
    FileInfo {
        present: true,
        text_size,
        tramp_adj,
        sda_base,
        sda2_base,
        is_rpx,
        tls_module_index,
    }
}

struct Symbol {
    name: String,
    value: u32,
    size: u32,
    info: u8,
    other: u8,
    shndx: u16,
}

fn parse_symbols(sections: &[RawSection]) -> Result<Vec<Symbol>> {
    let Some(symtab) = sections.iter().find(|s| s.sh_type == SHT_SYMTAB) else {
        return Ok(Vec::new());
    };
    let entsize = if symtab.sh_entsize >= 16 {
        symtab.sh_entsize as usize
    } else {
        16
    };
    let strtab = sections
        .get(symtab.sh_link as usize)
        .map(|s| s.data.as_slice())
        .unwrap_or(&[]);
    let mut symbols = Vec::new();
    for chunk in symtab.data.chunks(entsize) {
        if chunk.len() < 16 {
            break;
        }
        let name_off = u32_be(chunk, 0).unwrap_or(0);
        let value = u32_be(chunk, 4).unwrap_or(0);
        let size = u32_be(chunk, 8).unwrap_or(0);
        let info = chunk[12];
        let other = chunk[13];
        let shndx = u16_be(chunk, 14).unwrap_or(0);
        let name = c_string(strtab, name_off).unwrap_or_default();
        symbols.push(Symbol {
            name,
            value,
            size,
            info,
            other,
            shndx,
        });
    }
    Ok(symbols)
}

struct Import {
    name: String,
    is_function: bool,
    is_tls: bool,
    table_ea: u32,
    orig_shndx: usize,
    thunk_ea: Option<u32>,
    tls_module_index: Option<u32>,
}

struct Imports {
    entries: Vec<Import>,
    by_symbol: HashMap<usize, usize>,
}

fn collect_imports(sections: &[RawSection], symbols: &[Symbol], fileinfo: &FileInfo) -> Imports {
    let mut entries = Vec::new();
    let mut by_symbol = HashMap::new();
    let mut dedup: HashMap<(String, String, bool, bool), usize> = HashMap::new();
    let mut tls_modules: HashMap<String, u32> = HashMap::new();
    let base = fileinfo
        .tls_module_index
        .map(|v| i32::from(v).max(0))
        .unwrap_or(0);
    let mut next_tls_index = base as u32 + 1;

    for (index, symbol) in symbols.iter().enumerate() {
        if index == 0 || symbol.shndx == 0 {
            continue;
        }
        let Some(section) = sections.get(symbol.shndx as usize) else {
            continue;
        };
        if section.sh_type != SHT_RPL_IMPORTS {
            continue;
        }
        if symbol.name.is_empty() {
            continue;
        }
        if u64::from(symbol.value) < u64::from(section.sh_addr) + u64::from(IMPORT_HEADER_SIZE) {
            continue;
        }
        let is_function =
            section.name.starts_with(".fimport_") || (section.sh_flags & SHF_EXECINSTR) != 0;
        let is_tls = (symbol.info & 0xF) == STT_TLS;
        let module = section
            .name
            .strip_prefix(".fimport_")
            .or_else(|| section.name.strip_prefix(".dimport_"))
            .unwrap_or(&section.name)
            .to_owned();
        let key = (module.clone(), symbol.name.clone(), is_tls, is_function);
        if let Some(&existing) = dedup.get(&key) {
            by_symbol.insert(index, existing);
            continue;
        }
        let tls_module_index = if is_tls {
            let next = next_tls_index;
            let entry = tls_modules.entry(module.clone()).or_insert_with(|| {
                next_tls_index = next_tls_index.saturating_add(1);
                next
            });
            Some(*entry)
        } else {
            None
        };
        let entry_index = entries.len();
        entries.push(Import {
            name: symbol.name.clone(),
            is_function,
            is_tls,
            table_ea: symbol.value,
            orig_shndx: symbol.shndx as usize,
            thunk_ea: None,
            tls_module_index,
        });
        dedup.insert(key, entry_index);
        by_symbol.insert(index, entry_index);
    }
    Imports { entries, by_symbol }
}

struct Export {
    name: String,
    addr: u32,
    is_function: bool,
}

fn collect_exports(sections: &[RawSection]) -> Vec<Export> {
    let mut exports = Vec::new();
    for section in sections {
        if section.sh_type != SHT_RPL_EXPORTS {
            continue;
        }
        let data = &section.data;
        if data.len() < 8 {
            continue;
        }
        let is_function = section.name == ".fexports"
            || (section.name.is_empty() && (section.sh_flags & SHF_EXECINSTR) != 0);
        // Layout: an 8-byte header (4-byte count + 4-byte CRC32), then
        // count 8-byte rows of (address, name offset in this section; high
        // bit is a flag).
        let max_rows = ((data.len() / 8) - 1) as u32;
        let num_exports = u32_be(data, 0).unwrap_or(0).min(max_rows);
        for row in 0..num_exports {
            let Some(offset) = (row as usize + 1).checked_mul(8) else {
                break;
            };
            let (Some(addr), Some(name_word)) = (u32_be(data, offset), u32_be(data, offset + 4))
            else {
                break;
            };
            let name_off = name_word & 0x7FFF_FFFF;
            let Some(name) = c_string(data, name_off) else {
                continue;
            };
            if name.is_empty() {
                continue;
            }
            exports.push(Export {
                name,
                addr,
                is_function,
            });
        }
    }
    exports
}

struct Reloc {
    target_section: usize,
    offset: u32,
    symbol: usize,
    kind: u8,
    addend: i32,
}

fn collect_relocs(sections: &[RawSection], warnings: &mut Vec<String>) -> Vec<Reloc> {
    let mut relocations = Vec::new();
    let mut malformed = 0usize;
    for section in sections {
        if section.sh_type != SHT_RELA {
            continue;
        }
        let (chunks, remainder) = section.data.as_chunks::<12>();
        if !remainder.is_empty() {
            malformed += 1;
        }
        for chunk in chunks {
            let offset = u32_be(chunk, 0).unwrap_or(0);
            let info = u32_be(chunk, 4).unwrap_or(0);
            let addend = u32_be(chunk, 8).unwrap_or(0) as i32;
            relocations.push(Reloc {
                target_section: section.sh_info as usize,
                offset,
                symbol: (info >> 8) as usize,
                kind: (info & 0xFF) as u8,
                addend,
            });
        }
    }
    if malformed > 0 {
        warnings.push(format!(
            "{malformed} RELA section(s) have trailing bytes that are not a whole 12-byte record"
        ));
    }
    relocations
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Direction {
    Up,
    Down,
}

struct CodeRegion {
    name: String,
    start: u64,
    end: u64,
    cursor: u64,
    direction: Direction,
    allocations: Vec<(u64, [u8; THUNK_SIZE as usize])>,
}

impl CodeRegion {
    fn up(name: &str, start: u64, end: u64) -> Self {
        Self {
            name: name.to_owned(),
            start,
            end,
            cursor: start,
            direction: Direction::Up,
            allocations: Vec::new(),
        }
    }

    fn down(name: &str, start: u64, end: u64) -> Self {
        Self {
            name: name.to_owned(),
            start,
            end,
            cursor: end,
            direction: Direction::Down,
            allocations: Vec::new(),
        }
    }

    fn allocate(&mut self, bytes: [u8; THUNK_SIZE as usize]) -> Option<u64> {
        match self.direction {
            Direction::Up => {
                let ea = self.cursor;
                let next = ea.checked_add(u64::from(THUNK_SIZE))?;
                if next > self.end {
                    return None;
                }
                self.cursor = next;
                self.allocations.push((ea, bytes));
                Some(ea)
            }
            Direction::Down => {
                let ea = self.cursor.checked_sub(u64::from(THUNK_SIZE))?;
                if ea < self.start {
                    return None;
                }
                self.cursor = ea;
                self.allocations.push((ea, bytes));
                Some(ea)
            }
        }
    }

    fn finalize(self) -> Option<CodeRange> {
        if self.allocations.is_empty() {
            return None;
        }
        let start = self
            .allocations
            .iter()
            .map(|(ea, _)| *ea)
            .min()
            .unwrap_or(self.start);
        let end = self
            .allocations
            .iter()
            .map(|(ea, bytes)| *ea + bytes.len() as u64)
            .max()
            .unwrap_or(start);
        let len = usize::try_from(end.saturating_sub(start)).ok()?;
        let mut bytes = vec![0_u8; len];
        for (ea, data) in &self.allocations {
            let offset = usize::try_from(ea.saturating_sub(start)).ok()?;
            let dest = bytes.get_mut(offset..offset + data.len())?;
            dest.copy_from_slice(data);
        }
        Some(CodeRange {
            name: self.name,
            vaddr: start,
            bytes,
        })
    }
}

struct CodeRange {
    name: String,
    vaddr: u64,
    bytes: Vec<u8>,
}

fn thunk_bytes() -> [u8; 16] {
    let words = [0x4E80_0020_u32, 0x6000_0000, 0x6000_0000, 0x6000_0000];
    let mut out = [0_u8; 16];
    for (index, word) in words.iter().enumerate() {
        out[index * 4..index * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

fn trampoline_bytes(target: u32) -> [u8; 16] {
    let words = [
        0x3D60_0000 | ((target >> 16) & 0xFFFF),
        0x616B_0000 | (target & 0xFFFF),
        0x7D69_03A6,
        0x4E80_0420,
    ];
    let mut out = [0_u8; 16];
    for (index, word) in words.iter().enumerate() {
        out[index * 4..index * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

struct Allocator {
    reserved_thunks: CodeRegion,
    reserved_tramps: CodeRegion,
    pre_tramps: Option<CodeRegion>,
    fallback_thunks: CodeRegion,
    fallback_tramps: CodeRegion,
}

impl Allocator {
    fn allocate_thunk(&mut self, bytes: [u8; THUNK_SIZE as usize]) -> Option<u32> {
        if self.reserved_thunks.cursor + u64::from(THUNK_SIZE) <= self.reserved_tramps.cursor
            && let Some(ea) = self.reserved_thunks.allocate(bytes)
        {
            return u32::try_from(ea).ok();
        }
        let ea = self.fallback_thunks.allocate(bytes)?;
        u32::try_from(ea).ok()
    }

    fn allocate_trampoline(&mut self, target: u32) -> Option<u32> {
        let bytes = trampoline_bytes(target);
        if self.reserved_tramps.cursor
            >= self
                .reserved_tramps
                .start
                .saturating_add(u64::from(TRAMPOLINE_SIZE))
            && self.reserved_tramps.cursor - u64::from(TRAMPOLINE_SIZE)
                >= self.reserved_thunks.cursor
            && let Some(ea) = self.reserved_tramps.allocate(bytes)
        {
            return u32::try_from(ea).ok();
        }
        if let Some(region) = self.pre_tramps.as_mut()
            && let Some(ea) = region.allocate(bytes)
        {
            return u32::try_from(ea).ok();
        }
        let ea = self.fallback_tramps.allocate(bytes)?;
        u32::try_from(ea).ok()
    }

    fn finish(self) -> Vec<CodeRange> {
        let mut ranges = Vec::new();
        if let Some(range) = self.pre_tramps.and_then(CodeRegion::finalize) {
            ranges.push(range);
        }
        if let Some(range) = self.reserved_thunks.finalize() {
            ranges.push(range);
        }
        if let Some(range) = self.fallback_thunks.finalize() {
            ranges.push(range);
        }
        if let Some(range) = self.reserved_tramps.finalize() {
            ranges.push(range);
        }
        if let Some(range) = self.fallback_tramps.finalize() {
            ranges.push(range);
        }
        ranges
    }
}

fn patch_slice(data: &mut [u8], offset: usize, bytes: &[u8]) -> bool {
    let Some(end) = offset.checked_add(bytes.len()) else {
        return false;
    };
    let Some(dest) = data.get_mut(offset..end) else {
        return false;
    };
    dest.copy_from_slice(bytes);
    true
}

struct OutSymbol {
    name: String,
    value: u32,
    size: u32,
    info: u8,
    other: u8,
    shndx: u16,
}

pub fn layout(bytes: &[u8]) -> Result<RpxLayout> {
    ensure!(
        bytes.len() as u64 <= MAX_RPX_BYTES,
        "RPX input is {} bytes, above the {MAX_RPX_BYTES}-byte limit",
        bytes.len()
    );
    ensure!(bytes.len() >= 52, "Wii U RPX header is truncated");
    ensure!(is_wiiu_rpx(bytes), "input is not a Wii U RPX/RPL ELF32");
    let entry = u32_be(bytes, 24).context("RPX header lacks e_entry")?;

    let mut warnings = Vec::new();
    let mut sections = parse_sections(bytes, &mut warnings)?;
    let fileinfo = parse_file_info(&sections, &mut warnings);
    let symbols = parse_symbols(&sections)?;
    let mut imports = collect_imports(&sections, &symbols, &fileinfo);
    let relocations = collect_relocs(&sections, &mut warnings);

    // Map the allocated sections and compute their virtual extents.
    let mut mapped_indices = Vec::new();
    let mut mapped_sizes: Vec<u32> = vec![0; sections.len()];
    let mut is_mapped = vec![false; sections.len()];
    for (index, section) in sections.iter().enumerate() {
        if section.sh_flags & SHF_ALLOC == 0 || section.sh_type == SHT_NULL {
            continue;
        }
        // Symbol, string and relocation tables are metadata, even when an
        // RPX marks them allocated. The laid-out ELF carries its own
        // synthesized tables instead; the original tables are what `layout`
        // reads to build them.
        if matches!(section.sh_type, SHT_SYMTAB | SHT_STRTAB | SHT_RELA) {
            continue;
        }
        let size = section
            .mapped_size()
            .with_context(|| format!("section {index} mapped size is invalid"))?;
        if size == 0 {
            continue;
        }
        mapped_sizes[index] = size;
        is_mapped[index] = true;
        mapped_indices.push(index);
    }

    let mut mapped_ranges: Vec<(u64, u64)> = Vec::new();
    let mut max_mapped_end: u64 = 0;
    for &index in &mapped_indices {
        let section = &sections[index];
        let start = u64::from(section.sh_addr);
        let end = start
            .checked_add(u64::from(mapped_sizes[index]))
            .with_context(|| format!("section {index} virtual range overflows"))?;
        ensure!(
            end <= (1_u64 << 32),
            "section {index} virtual range exceeds 32-bit address space"
        );
        max_mapped_end = max_mapped_end.max(end);
        mapped_ranges.push((start, end));
    }
    mapped_ranges.sort_unstable();
    for pair in mapped_ranges.windows(2) {
        ensure!(
            pair[0].1 <= pair[1].0,
            "mapped sections overlap at virtual address {:#x}",
            pair[1].0
        );
    }
    let overlaps_mapped = |start: u64, end: u64| -> bool {
        mapped_ranges.iter().any(|&(lo, hi)| start < hi && lo < end)
    };

    // Reserved text allocation region.
    let mut text_load_start: Option<u64> = None;
    let mut text_load_end: Option<u64> = None;
    for &index in &mapped_indices {
        let section = &sections[index];
        if section.sh_flags & SHF_EXECINSTR == 0
            || section.sh_type == SHT_RPL_IMPORTS
            || section.sh_type == SHT_RPL_EXPORTS
        {
            continue;
        }
        let start = u64::from(section.sh_addr);
        let end = start
            .checked_add(u64::from(mapped_sizes[index]))
            .context("executable section virtual range overflows")?;
        text_load_start = Some(text_load_start.map_or(start, |current| current.min(start)));
        text_load_end = Some(text_load_end.map_or(end, |current| current.max(end)));
    }
    let text_alloc_base = if fileinfo.present && fileinfo.text_size > 0 {
        text_load_start.and_then(|start| start.checked_sub(u64::from(fileinfo.tramp_adj)))
    } else {
        None
    };
    let text_alloc_end =
        text_alloc_base.and_then(|base| base.checked_add(u64::from(fileinfo.text_size)));

    let have_text_region = match (
        text_alloc_base,
        text_alloc_end,
        text_load_start,
        text_load_end,
    ) {
        (Some(base), Some(end), Some(load_start), Some(load_end)) => {
            end > load_start && end > load_end && base <= load_start
        }
        _ => false,
    };

    let reserved_end = if have_text_region {
        align_down(
            text_alloc_end.unwrap_or(0).min(1_u64 << 32),
            u64::from(TRAMPOLINE_SIZE),
        )
    } else {
        0
    };
    let reserved_start = if have_text_region {
        align_up(text_load_end.unwrap_or(0), u64::from(THUNK_SIZE))
            .unwrap_or(u64::from(u32::MAX) + 1)
    } else {
        0
    };
    let reserved_valid = have_text_region
        && reserved_start < reserved_end
        && !overlaps_mapped(reserved_start, reserved_end);

    let pre_region = if have_text_region {
        let base = text_alloc_base.unwrap_or(0);
        let load_start = text_load_start.unwrap_or(0);
        let pre_end = align_down(load_start, u64::from(TRAMPOLINE_SIZE));
        if base < pre_end && !overlaps_mapped(base, pre_end) {
            Some(CodeRegion::down(".rpl.tramp_pre", base, pre_end))
        } else {
            None
        }
    } else {
        None
    };

    let fallback_thunk_slots = imports.entries.iter().filter(|imp| imp.is_function).count() as u64;
    let fallback_thunk_bytes = fallback_thunk_slots.saturating_mul(u64::from(THUNK_SIZE));
    let fallback_limit_default = u64::from(u32::MAX) + 1;

    // Prefer placing fallback thunks/trampolines right after `.text` (and any
    // reserved text region) when there is unmapped space before the next
    // section, so REL24 calls from `.text` stay within +/-32 MiB.
    let near_text_region = text_load_end.and_then(|load_end| {
        let base = if reserved_valid {
            load_end.max(reserved_end)
        } else {
            load_end
        };
        let start = align_up(base, 0x1000)?;
        if start == 0 || start >= fallback_limit_default {
            return None;
        }
        let next_mapped = mapped_ranges
            .iter()
            .map(|&(lo, _)| lo)
            .find(|&lo| lo >= start)
            .unwrap_or(fallback_limit_default);
        let min_needed = align_up(fallback_thunk_bytes, u64::from(TRAMPOLINE_SIZE))?;
        if start.checked_add(min_needed)? <= next_mapped && !overlaps_mapped(start, next_mapped) {
            Some((start, next_mapped))
        } else {
            None
        }
    });

    let (fallback_start, fallback_limit) = if let Some((start, limit)) = near_text_region {
        (start, limit)
    } else {
        let mut start = align_up(max_mapped_end, 0x1000).unwrap_or(max_mapped_end);
        if start == 0 {
            start = 0x1000;
        }
        if let Some(end) = text_alloc_end {
            let after_reserved = align_up(end, 0x1000).unwrap_or(end);
            start = start.max(after_reserved);
        }
        (start, fallback_limit_default)
    };
    ensure!(
        fallback_start < fallback_limit,
        "fallback code region exceeds the 32-bit address space"
    );
    let fallback_tramp_start = align_up(
        fallback_start.saturating_add(fallback_thunk_bytes),
        u64::from(TRAMPOLINE_SIZE),
    )
    .unwrap_or(fallback_limit);
    ensure!(
        fallback_tramp_start <= fallback_limit,
        "fallback code region exceeds the 32-bit address space"
    );

    let mut allocator = Allocator {
        reserved_thunks: if reserved_valid {
            CodeRegion::up(".rpl.thunks", reserved_start, reserved_end)
        } else {
            CodeRegion::up(".rpl.thunks", reserved_end, reserved_end)
        },
        reserved_tramps: if reserved_valid {
            CodeRegion::down(".rpl.tramp_post", reserved_start, reserved_end)
        } else {
            CodeRegion::down(".rpl.tramp_post", reserved_end, reserved_end)
        },
        pre_tramps: pre_region,
        fallback_thunks: CodeRegion::up(".rpl.thunks", fallback_start, fallback_tramp_start),
        fallback_tramps: CodeRegion::up(".rpl.tramp_post", fallback_tramp_start, fallback_limit),
    };

    // First place every import thunk referenced by a branch relocation.
    for reloc in &relocations {
        if reloc.kind != R_PPC_REL14 && reloc.kind != R_PPC_REL24 {
            continue;
        }
        let Some(&import_index) = imports.by_symbol.get(&reloc.symbol) else {
            continue;
        };
        if !imports.entries[import_index].is_function
            || imports.entries[import_index].thunk_ea.is_some()
        {
            continue;
        }
        let bytes = thunk_bytes();
        if let Some(ea) = allocator.allocate_thunk(bytes) {
            imports.entries[import_index].thunk_ea = Some(ea);
        }
    }

    // Keep downward-growing post-text trampolines clear of the upward-grown
    // import thunk region so the two allocations can never overlap.
    allocator.reserved_tramps.start = allocator
        .reserved_tramps
        .start
        .max(allocator.reserved_thunks.cursor);
    if allocator.reserved_tramps.cursor < allocator.reserved_tramps.start {
        allocator.reserved_tramps.cursor = allocator.reserved_tramps.start;
    }

    // Apply relocations to the decompressed section data.
    let mut skipped: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut trampolines: BTreeMap<u32, u32> = BTreeMap::new();
    for reloc in &relocations {
        if reloc.kind == R_PPC_NONE {
            continue;
        }
        if !is_mapped
            .get(reloc.target_section)
            .copied()
            .unwrap_or(false)
        {
            *skipped.entry("target section is not mapped").or_default() += 1;
            continue;
        }
        let target_orig = reloc.target_section;
        let target = &sections[target_orig];
        if target.sh_type == SHT_NOBITS {
            *skipped.entry("target section is NOBITS").or_default() += 1;
            continue;
        }
        let Some(patch_offset) = reloc.offset.checked_sub(target.sh_addr) else {
            *skipped
                .entry("patch offset lies before its section")
                .or_default() += 1;
            continue;
        };
        let patch_offset = patch_offset as usize;
        let Some(symbol) = symbols.get(reloc.symbol) else {
            *skipped.entry("symbol index is out of range").or_default() += 1;
            continue;
        };
        let symbol_value: i64 = if symbol.shndx == 0 {
            0
        } else {
            i64::from(symbol.value)
        };
        let addend = i64::from(reloc.addend);
        let place = i64::from(reloc.offset);
        let value = symbol_value + addend;
        let import_index = imports.by_symbol.get(&reloc.symbol).copied();
        let imported_function = import_index
            .map(|index| imports.entries[index].is_function)
            .unwrap_or(false);
        let imported_tls = import_index
            .map(|index| imports.entries[index].is_tls)
            .unwrap_or(false);
        let weak = (symbol.info >> 4) == STB_WEAK;
        let undef_placeholder = symbol.shndx == 0 && symbol.name == "$UNDEF";
        let is_tls = (symbol.info & 0xF) == STT_TLS;
        let data = &mut sections[target_orig].data;

        match reloc.kind {
            R_PPC_ADDR32 => {
                if !patch_slice(data, patch_offset, &(value as u32).to_be_bytes()) {
                    *skipped.entry("4-byte patch is out of bounds").or_default() += 1;
                }
            }
            R_PPC_ADDR16_LO | R_PPC_ADDR16_HI | R_PPC_ADDR16_HA => {
                let word = match reloc.kind {
                    R_PPC_ADDR16_LO => (value & 0xFFFF) as u16,
                    R_PPC_ADDR16_HI => ((value >> 16) & 0xFFFF) as u16,
                    _ => (((value + 0x8000) >> 16) & 0xFFFF) as u16,
                };
                if !patch_slice(data, patch_offset, &word.to_be_bytes()) {
                    *skipped.entry("2-byte patch is out of bounds").or_default() += 1;
                }
            }
            R_PPC_REL24 => {
                let mut branch_target = value;
                if imported_function {
                    match import_index.and_then(|index| imports.entries[index].thunk_ea) {
                        Some(thunk) => branch_target = i64::from(thunk),
                        None => {
                            *skipped.entry("imported function has no thunk").or_default() += 1;
                            continue;
                        }
                    }
                }
                if (weak || undef_placeholder) && symbol_value == 0 {
                    branch_target = place + addend;
                }
                let Some(inst) = u32_be(data, patch_offset) else {
                    *skipped
                        .entry("4-byte instruction patch is out of bounds")
                        .or_default() += 1;
                    continue;
                };
                let mut distance = branch_target - place;
                if (distance & 3) != 0 || !(-0x200_0000..=0x1ff_fffc).contains(&distance) {
                    let Ok(target_u32) = u32::try_from(branch_target) else {
                        *skipped.entry("REL24 target exceeds 32 bits").or_default() += 1;
                        continue;
                    };
                    let trampoline = if let Some(&ea) = trampolines.get(&target_u32) {
                        Some(ea)
                    } else {
                        allocator.allocate_trampoline(target_u32).inspect(|&ea| {
                            trampolines.insert(target_u32, ea);
                        })
                    };
                    let Some(trampoline) = trampoline else {
                        *skipped
                            .entry("no code space for REL24 trampoline")
                            .or_default() += 1;
                        continue;
                    };
                    branch_target = i64::from(trampoline);
                    distance = branch_target - place;
                }
                if (distance & 3) != 0 || !(-0x200_0000..=0x1ff_fffc).contains(&distance) {
                    *skipped
                        .entry("REL24 displacement out of range")
                        .or_default() += 1;
                    continue;
                }
                let patched = (inst & 0xFC00_0003) | ((distance as u32) & 0x03FF_FFFC);
                if !patch_slice(data, patch_offset, &patched.to_be_bytes()) {
                    *skipped
                        .entry("4-byte instruction patch is out of bounds")
                        .or_default() += 1;
                }
            }
            R_PPC_REL14 => {
                let mut branch_target = value;
                if imported_function {
                    match import_index.and_then(|index| imports.entries[index].thunk_ea) {
                        Some(thunk) => branch_target = i64::from(thunk),
                        None => {
                            *skipped.entry("imported function has no thunk").or_default() += 1;
                            continue;
                        }
                    }
                }
                if (weak || undef_placeholder) && symbol_value == 0 {
                    branch_target = place + addend;
                }
                let Some(inst) = u32_be(data, patch_offset) else {
                    *skipped
                        .entry("4-byte instruction patch is out of bounds")
                        .or_default() += 1;
                    continue;
                };
                let distance = branch_target - place;
                if (distance & 3) != 0 || !(-0x8000..=0x7ffc).contains(&distance) {
                    *skipped
                        .entry("REL14 displacement out of range")
                        .or_default() += 1;
                    continue;
                }
                let patched = (inst & 0xFFFF_0003) | ((distance as u32) & 0xFFFC);
                if !patch_slice(data, patch_offset, &patched.to_be_bytes()) {
                    *skipped
                        .entry("4-byte instruction patch is out of bounds")
                        .or_default() += 1;
                }
            }
            R_PPC_DTPMOD32 => {
                let module = if is_tls {
                    if imported_tls {
                        import_index
                            .and_then(|index| imports.entries[index].tls_module_index)
                            .unwrap_or(0)
                    } else {
                        fileinfo
                            .tls_module_index
                            .map(|value| i32::from(value).max(0) as u32)
                            .unwrap_or(0)
                    }
                } else {
                    0
                };
                if !patch_slice(data, patch_offset, &module.to_be_bytes()) {
                    *skipped.entry("4-byte patch is out of bounds").or_default() += 1;
                }
            }
            R_PPC_DTPREL32 => {
                if is_tls {
                    let value = if imported_tls {
                        addend as u32
                    } else {
                        value as u32
                    };
                    if !patch_slice(data, patch_offset, &value.to_be_bytes()) {
                        *skipped.entry("4-byte patch is out of bounds").or_default() += 1;
                    }
                }
            }
            R_PPC_EMB_SDA21 => {
                if !fileinfo.present || !fileinfo.is_rpx {
                    continue;
                }
                let Some(inst) = u32_be(data, patch_offset) else {
                    *skipped
                        .entry("4-byte instruction patch is out of bounds")
                        .or_default() += 1;
                    continue;
                };
                let ra = (inst >> 16) & 0x1F;
                let base = match ra {
                    2 => u64::from(fileinfo.sda2_base),
                    13 => u64::from(fileinfo.sda_base),
                    0 => 0,
                    _ => continue,
                };
                let low = (value as u64).wrapping_sub(base) as u32 & 0xFFFF;
                let patched = (inst & 0xFFFF_0000) | low;
                if !patch_slice(data, patch_offset, &patched.to_be_bytes()) {
                    *skipped
                        .entry("4-byte instruction patch is out of bounds")
                        .or_default() += 1;
                }
            }
            R_PPC_GHS_REL16_HA | R_PPC_GHS_REL16_HI | R_PPC_GHS_REL16_LO => {
                let rel = value - place;
                let word = match reloc.kind {
                    R_PPC_GHS_REL16_HA => (((rel + 0x8000) >> 16) & 0xFFFF) as u16,
                    R_PPC_GHS_REL16_HI => ((rel >> 16) & 0xFFFF) as u16,
                    _ => (rel & 0xFFFF) as u16,
                };
                if !patch_slice(data, patch_offset, &word.to_be_bytes()) {
                    *skipped.entry("2-byte patch is out of bounds").or_default() += 1;
                }
            }
            _ => {
                *skipped.entry("unknown relocation type").or_default() += 1;
            }
        }
    }
    let exports = collect_exports(&sections);
    let code_ranges = allocator.finish();
    let skipped_total: usize = skipped.values().sum();
    if skipped_total > 0 {
        let parts: Vec<String> = skipped
            .iter()
            .map(|(reason, count)| format!("{count} {reason}"))
            .collect();
        warnings.push(format!(
            "skipped {skipped_total} relocation(s): {}",
            parts.join(", ")
        ));
    }

    synthesize_elf(
        &SynthesisInput {
            entry,
            sections: &sections,
            mapped_indices: &mapped_indices,
            mapped_sizes: &mapped_sizes,
            symbols: &symbols,
            imports: &imports,
            exports: &exports,
            code_ranges: &code_ranges,
        },
        warnings,
    )
}

struct OutSection {
    name: String,
    sh_type: u32,
    sh_flags: u32,
    sh_addr: u32,
    sh_link: u32,
    sh_info: u32,
    sh_addralign: u32,
    sh_entsize: u32,
    size: u32,
    data: Option<Vec<u8>>,
}

impl OutSection {
    fn file_size(&self) -> u64 {
        self.data.as_ref().map_or(0, |data| data.len() as u64)
    }

    fn memory_size(&self) -> u64 {
        u64::from(self.size)
    }
}

struct StringTable {
    bytes: Vec<u8>,
    cache: HashMap<String, u32>,
}

impl StringTable {
    fn new() -> Self {
        Self {
            bytes: vec![0],
            cache: HashMap::new(),
        }
    }

    fn add(&mut self, text: &str) -> Result<u32> {
        if text.is_empty() {
            return Ok(0);
        }
        if let Some(&offset) = self.cache.get(text) {
            return Ok(offset);
        }
        let offset = u32::try_from(self.bytes.len()).context("string table offset overflows")?;
        self.bytes.extend_from_slice(text.as_bytes());
        self.bytes.push(0);
        self.cache.insert(text.to_owned(), offset);
        Ok(offset)
    }
}

fn find_containing_range(ranges: &[CodeRange], ea: u32) -> Option<usize> {
    ranges.iter().position(|range| {
        let start = range.vaddr;
        let end = start.saturating_add(range.bytes.len() as u64);
        u64::from(ea) >= start && u64::from(ea) < end
    })
}

struct SynthesisInput<'a> {
    entry: u32,
    sections: &'a [RawSection],
    mapped_indices: &'a [usize],
    mapped_sizes: &'a [u32],
    symbols: &'a [Symbol],
    imports: &'a Imports,
    exports: &'a [Export],
    code_ranges: &'a [CodeRange],
}

fn synthesize_elf(input: &SynthesisInput<'_>, mut warnings: Vec<String>) -> Result<RpxLayout> {
    let SynthesisInput {
        entry,
        sections,
        mapped_indices,
        mapped_sizes,
        symbols,
        imports,
        exports,
        code_ranges,
    } = *input;
    let mut out_sections: Vec<OutSection> = Vec::new();
    out_sections.push(OutSection {
        name: String::new(),
        sh_type: SHT_NULL,
        sh_flags: 0,
        sh_addr: 0,
        sh_link: 0,
        sh_info: 0,
        sh_addralign: 0,
        sh_entsize: 0,
        size: 0,
        data: None,
    });

    let mut orig_to_out = vec![0usize; sections.len()];
    for &orig in mapped_indices {
        let section = &sections[orig];
        let is_nobits = section.sh_type == SHT_NOBITS;
        let sh_type = match section.sh_type {
            SHT_RPL_IMPORTS | SHT_RPL_EXPORTS => SHT_PROGBITS,
            other => other,
        };
        let mut sh_flags = section.sh_flags & !SHF_RPL_ZLIB;
        if matches!(section.sh_type, SHT_RPL_IMPORTS | SHT_RPL_EXPORTS) {
            sh_flags &= !SHF_EXECINSTR;
        }
        let out_index = out_sections.len();
        orig_to_out[orig] = out_index;
        out_sections.push(OutSection {
            name: section.name.clone(),
            sh_type,
            sh_flags,
            sh_addr: section.sh_addr,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: section.sh_addralign.max(1),
            sh_entsize: 0,
            size: mapped_sizes[orig],
            data: if is_nobits {
                None
            } else {
                Some(section.data.clone())
            },
        });
    }

    let code_out_base = out_sections.len();
    for range in code_ranges {
        out_sections.push(OutSection {
            name: range.name.clone(),
            sh_type: SHT_PROGBITS,
            sh_flags: SHF_ALLOC | SHF_EXECINSTR,
            sh_addr: u32::try_from(range.vaddr).context("synthesized code address overflows")?,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: 4,
            sh_entsize: 0,
            size: u32::try_from(range.bytes.len())
                .context("synthesized code range exceeds 4 GiB")?,
            data: Some(range.bytes.clone()),
        });
    }

    let mut strtab = StringTable::new();
    let mut locals: Vec<OutSymbol> = Vec::new();
    let mut globals: Vec<OutSymbol> = Vec::new();
    let mut existing_symbols: HashSet<(String, u32)> = HashSet::new();

    for (index, symbol) in symbols.iter().enumerate() {
        if index == 0 || symbol.shndx == 0 {
            continue;
        }
        let Some(section) = sections.get(symbol.shndx as usize) else {
            continue;
        };
        if section.sh_type == SHT_RPL_IMPORTS {
            continue;
        }
        let Some(&out_index) = orig_to_out.get(symbol.shndx as usize) else {
            continue;
        };
        if out_index == 0 {
            continue;
        }
        if symbol.name.is_empty() {
            continue;
        }
        let out = OutSymbol {
            name: symbol.name.clone(),
            value: symbol.value,
            size: symbol.size,
            info: symbol.info,
            other: symbol.other,
            shndx: out_index as u16,
        };
        existing_symbols.insert((symbol.name.clone(), symbol.value));
        if (symbol.info >> 4) == STB_LOCAL {
            locals.push(out);
        } else {
            globals.push(out);
        }
    }

    for export in exports {
        if export.name.is_empty() {
            continue;
        }
        let key = (export.name.clone(), export.addr);
        if existing_symbols.contains(&key) {
            continue;
        }
        let containing = mapped_indices
            .iter()
            .copied()
            .find(|&orig| {
                let section = &sections[orig];
                u64::from(export.addr) >= u64::from(section.sh_addr)
                    && u64::from(export.addr)
                        < u64::from(section.sh_addr) + u64::from(mapped_sizes[orig])
            })
            .map(|orig| orig_to_out[orig]);
        let Some(out_index) = containing else {
            warnings.push(format!(
                "export {} at {:#x} does not lie in a mapped section; symbol omitted",
                export.name, export.addr
            ));
            continue;
        };
        existing_symbols.insert(key);
        let info = (STB_GLOBAL << 4)
            | if export.is_function {
                STT_FUNC
            } else {
                STT_OBJECT
            };
        globals.push(OutSymbol {
            name: export.name.clone(),
            value: export.addr,
            size: 0,
            info,
            other: 0,
            shndx: out_index as u16,
        });
    }

    for import in &imports.entries {
        if import.name.is_empty() {
            continue;
        }
        let (value, size, info, out_index) = if let Some(thunk_ea) = import.thunk_ea {
            let Some(range_index) = find_containing_range(code_ranges, thunk_ea) else {
                continue;
            };
            (
                thunk_ea,
                THUNK_SIZE,
                (STB_GLOBAL << 4) | STT_FUNC,
                code_out_base + range_index,
            )
        } else {
            let Some(&out_index) = orig_to_out.get(import.orig_shndx) else {
                continue;
            };
            if out_index == 0 {
                continue;
            }
            let kind = if import.is_function {
                STT_FUNC
            } else {
                STT_OBJECT
            };
            (import.table_ea, 8, (STB_GLOBAL << 4) | kind, out_index)
        };
        if !existing_symbols.insert((import.name.clone(), value)) {
            continue;
        }
        globals.push(OutSymbol {
            name: import.name.clone(),
            value,
            size,
            info,
            other: 0,
            shndx: out_index as u16,
        });
    }

    let local_count = locals.len();
    let symtab_index = out_sections.len();
    let strtab_index = symtab_index + 1;
    let shstrtab_index = symtab_index + 2;
    let mut symtab_data = Vec::with_capacity((local_count + globals.len() + 1) * 16);
    symtab_data.extend_from_slice(&[0_u8; 16]);
    for sym in locals.iter().chain(globals.iter()) {
        let name_off = strtab.add(&sym.name)?;
        symtab_data.extend_from_slice(&name_off.to_be_bytes());
        symtab_data.extend_from_slice(&sym.value.to_be_bytes());
        symtab_data.extend_from_slice(&sym.size.to_be_bytes());
        symtab_data.push(sym.info);
        symtab_data.push(sym.other);
        symtab_data.extend_from_slice(&sym.shndx.to_be_bytes());
    }
    let symtab_size = u32::try_from(symtab_data.len()).context("symtab exceeds 4 GiB")?;
    out_sections.push(OutSection {
        name: ".symtab".to_owned(),
        sh_type: SHT_SYMTAB,
        sh_flags: 0,
        sh_addr: 0,
        sh_link: strtab_index as u32,
        sh_info: (local_count + 1) as u32,
        sh_addralign: 4,
        sh_entsize: 16,
        size: symtab_size,
        data: Some(symtab_data),
    });
    let strtab_size = u32::try_from(strtab.bytes.len()).context("strtab exceeds 4 GiB")?;
    out_sections.push(OutSection {
        name: ".strtab".to_owned(),
        sh_type: SHT_STRTAB,
        sh_flags: 0,
        sh_addr: 0,
        sh_link: 0,
        sh_info: 0,
        sh_addralign: 1,
        sh_entsize: 0,
        size: strtab_size,
        data: Some(strtab.bytes.clone()),
    });

    let mut shstrtab = StringTable::new();
    let mut name_offsets = Vec::with_capacity(out_sections.len() + 1);
    for section in &out_sections {
        name_offsets.push(shstrtab.add(&section.name)?);
    }
    name_offsets.push(shstrtab.add(".shstrtab")?);
    let shstrtab_size = u32::try_from(shstrtab.bytes.len()).context("shstrtab exceeds 4 GiB")?;
    out_sections.push(OutSection {
        name: ".shstrtab".to_owned(),
        sh_type: SHT_STRTAB,
        sh_flags: 0,
        sh_addr: 0,
        sh_link: 0,
        sh_info: 0,
        sh_addralign: 1,
        sh_entsize: 0,
        size: shstrtab_size,
        data: Some(shstrtab.bytes.clone()),
    });

    let mut offsets: Vec<u64> = vec![0; out_sections.len()];
    let phnum = mapped_indices.len() + code_ranges.len();
    ensure!(phnum <= 4096, "too many PT_LOAD segments ({phnum} > 4096)");
    let mut cursor = 52_u64 + 32_u64 * phnum as u64;
    for (index, section) in out_sections.iter().enumerate() {
        if index == 0 {
            offsets[index] = 0;
            continue;
        }
        if section.sh_type == SHT_NOBITS {
            offsets[index] = cursor;
            continue;
        }
        cursor = align_up(cursor, 4).context("file offset overflow")?;
        offsets[index] = cursor;
        cursor = cursor
            .checked_add(section.file_size())
            .context("output file size overflows")?;
    }
    cursor = align_up(cursor, 4).context("section header offset overflow")?;
    let shoff = cursor;
    let shnum = out_sections.len();
    let table_len = 40_u64
        .checked_mul(shnum as u64)
        .context("section header table size overflows")?;
    let file_len = shoff
        .checked_add(table_len)
        .context("output file size overflows")?;
    let file_len_usize = usize::try_from(file_len).context("output file exceeds address space")?;
    let mut out = vec![0_u8; file_len_usize];

    // ELF header.
    out[0..4].copy_from_slice(b"\x7fELF");
    out[4] = ELFCLASS32;
    out[5] = ELFDATA2MSB;
    out[6] = 1;
    out[7] = 0;
    out[16..18].copy_from_slice(&2_u16.to_be_bytes());
    out[18..20].copy_from_slice(&EM_PPC.to_be_bytes());
    out[20..24].copy_from_slice(&1_u32.to_be_bytes());
    out[24..28].copy_from_slice(&entry.to_be_bytes());
    out[28..32].copy_from_slice(&52_u32.to_be_bytes());
    let shoff_u32 = u32::try_from(shoff).context("ELF section header offset exceeds 4 GiB")?;
    out[32..36].copy_from_slice(&shoff_u32.to_be_bytes());
    out[36..40].copy_from_slice(&0_u32.to_be_bytes());
    out[40..42].copy_from_slice(&52_u16.to_be_bytes());
    out[42..44].copy_from_slice(&32_u16.to_be_bytes());
    out[44..46].copy_from_slice(&(phnum as u16).to_be_bytes());
    out[46..48].copy_from_slice(&40_u16.to_be_bytes());
    out[48..50].copy_from_slice(&(shnum as u16).to_be_bytes());
    out[50..52].copy_from_slice(&(shstrtab_index as u16).to_be_bytes());

    // Copy section data.
    for (index, section) in out_sections.iter().enumerate() {
        if let Some(data) = &section.data {
            let start = offsets[index] as usize;
            out[start..start + data.len()].copy_from_slice(data);
        }
    }

    // Program headers, sorted by virtual address.
    struct Load {
        flags: u32,
        offset: u32,
        vaddr: u32,
        filesz: u32,
        memsz: u32,
    }
    let mut loads: Vec<Load> = Vec::new();
    for (position, _) in mapped_indices.iter().enumerate() {
        let out_index = position + 1;
        let section = &out_sections[out_index];
        let mut flags = PF_R;
        if section.sh_flags & SHF_WRITE != 0 {
            flags |= PF_W;
        }
        if section.sh_flags & SHF_EXECINSTR != 0 {
            flags |= PF_X;
        }
        loads.push(Load {
            flags,
            offset: u32::try_from(offsets[out_index]).context("LOAD offset overflows 32 bits")?,
            vaddr: section.sh_addr,
            filesz: u32::try_from(section.file_size()).context("LOAD file size overflows")?,
            memsz: u32::try_from(section.memory_size()).context("LOAD memory size overflows")?,
        });
    }
    for (position, _) in code_ranges.iter().enumerate() {
        let out_index = code_out_base + position;
        let section = &out_sections[out_index];
        loads.push(Load {
            flags: PF_R | PF_X,
            offset: u32::try_from(offsets[out_index]).context("LOAD offset overflows 32 bits")?,
            vaddr: section.sh_addr,
            filesz: u32::try_from(section.file_size()).context("LOAD file size overflows")?,
            memsz: u32::try_from(section.memory_size()).context("LOAD memory size overflows")?,
        });
    }
    loads.sort_by_key(|load| load.vaddr);
    for (index, load) in loads.iter().enumerate() {
        let start = 52 + index * 32;
        out[start..start + 4].copy_from_slice(&1_u32.to_be_bytes());
        out[start + 4..start + 8].copy_from_slice(&load.offset.to_be_bytes());
        out[start + 8..start + 12].copy_from_slice(&load.vaddr.to_be_bytes());
        out[start + 12..start + 16].copy_from_slice(&load.vaddr.to_be_bytes());
        out[start + 16..start + 20].copy_from_slice(&load.filesz.to_be_bytes());
        out[start + 20..start + 24].copy_from_slice(&load.memsz.to_be_bytes());
        out[start + 24..start + 28].copy_from_slice(&load.flags.to_be_bytes());
        out[start + 28..start + 32].copy_from_slice(&4_u32.to_be_bytes());
    }

    // Section headers.
    for (index, section) in out_sections.iter().enumerate() {
        let start = shoff as usize + index * 40;
        let header = &mut out[start..start + 40];
        header[0..4].copy_from_slice(&name_offsets[index].to_be_bytes());
        header[4..8].copy_from_slice(&section.sh_type.to_be_bytes());
        header[8..12].copy_from_slice(&section.sh_flags.to_be_bytes());
        header[12..16].copy_from_slice(&section.sh_addr.to_be_bytes());
        let offset = if index == 0 {
            0_u32
        } else {
            u32::try_from(offsets[index]).context("section offset overflows 32 bits")?
        };
        header[16..20].copy_from_slice(&offset.to_be_bytes());
        header[20..24].copy_from_slice(&section.size.to_be_bytes());
        header[24..28].copy_from_slice(&section.sh_link.to_be_bytes());
        header[28..32].copy_from_slice(&section.sh_info.to_be_bytes());
        header[32..36].copy_from_slice(&section.sh_addralign.to_be_bytes());
        header[36..40].copy_from_slice(&section.sh_entsize.to_be_bytes());
    }

    Ok(RpxLayout {
        bytes: out,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use object::{Object, ObjectSection, ObjectSegment, ObjectSymbol};
    use std::sync::Arc;

    fn flate(data: &[u8]) -> Vec<u8> {
        use flate2::{Compression, write::ZlibEncoder};
        use std::io::Write;
        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(data).unwrap();
        encoder.finish().unwrap()
    }

    fn compressed_section(data: &[u8]) -> Vec<u8> {
        let mut out = (data.len() as u32).to_be_bytes().to_vec();
        out.extend_from_slice(&flate(data));
        out
    }

    fn header(magic: &[u8; 4]) -> Vec<u8> {
        let mut out = vec![0_u8; 52];
        out[..4].copy_from_slice(magic);
        out[4] = 1;
        out[5] = 2;
        out[6] = 1;
        out[7] = 0xCA;
        out[16..18].copy_from_slice(&0xFE01_u16.to_be_bytes());
        out[18..20].copy_from_slice(&20_u16.to_be_bytes());
        out[20..24].copy_from_slice(&1_u32.to_be_bytes());
        out
    }

    #[test]
    fn detects_rpx_headers() {
        let good = header(b"\x7fELF");
        assert!(is_wiiu_rpx(&good));
        let mut alternate = header(b"\x7eELF");
        assert!(is_wiiu_rpx(&alternate));
        alternate[4] = 2;
        assert!(!is_wiiu_rpx(&alternate));
        let mut le = good.clone();
        le[5] = 1;
        assert!(!is_wiiu_rpx(&le));
        let mut osabi = good.clone();
        osabi[7] = 0;
        assert!(!is_wiiu_rpx(&osabi));
        let mut filetype = good.clone();
        filetype[17] = 0;
        assert!(!is_wiiu_rpx(&filetype));
        let mut machine = good.clone();
        machine[19] = 21;
        assert!(!is_wiiu_rpx(&machine));
        assert!(!is_wiiu_rpx(&good[..19]));
        assert!(!is_wiiu_rpx(b"not an elf"));
    }

    struct SectionSpec {
        name: &'static str,
        sh_type: u32,
        sh_flags: u32,
        sh_addr: u32,
        sh_link: u32,
        sh_info: u32,
        sh_entsize: u32,
        data: Vec<u8>,
        nobits: bool,
    }

    fn build_rpx(sections: Vec<SectionSpec>) -> Vec<u8> {
        let shstrtab = {
            let mut names = vec![0_u8];
            for section in &sections {
                names.extend_from_slice(section.name.as_bytes());
                names.push(0);
            }
            names.extend_from_slice(b".shstrtab\0");
            names
        };
        let mut all = sections;
        all.push(SectionSpec {
            name: ".shstrtab",
            sh_type: SHT_STRTAB,
            sh_flags: 0,
            sh_addr: 0,
            sh_link: 0,
            sh_info: 0,
            sh_entsize: 0,
            data: shstrtab,
            nobits: false,
        });
        let shstrndx = all.len();
        let shnum = all.len() + 1;
        let mut out = header(b"\x7fELF");
        out[24..28].copy_from_slice(&0x1000_u32.to_be_bytes());
        let phoff = 52_u32;
        out[28..32].copy_from_slice(&phoff.to_be_bytes());
        out[40..42].copy_from_slice(&32_u16.to_be_bytes());
        out[42..44].copy_from_slice(&32_u16.to_be_bytes());
        out[46..48].copy_from_slice(&40_u16.to_be_bytes());
        out[48..50].copy_from_slice(&(shnum as u16).to_be_bytes());
        out[50..52].copy_from_slice(&(shstrndx as u16).to_be_bytes());

        let mut offsets = vec![0_u32; all.len() + 1];
        let mut cursor = 52_u32;
        for (index, section) in all.iter().enumerate() {
            if !section.nobits && !section.data.is_empty() {
                while !cursor.is_multiple_of(4) {
                    out.push(0);
                    cursor += 1;
                }
                offsets[index + 1] = cursor;
                out.extend_from_slice(&section.data);
                cursor += section.data.len() as u32;
            }
        }
        while !cursor.is_multiple_of(4) {
            out.push(0);
            cursor += 1;
        }
        let shoff = cursor;
        out[32..36].copy_from_slice(&shoff.to_be_bytes());

        out.extend_from_slice(&[0_u8; 40]);
        let mut name_offset = 1_u32;
        for (index, section) in all.iter().enumerate() {
            let mut shdr = [0_u8; 40];
            shdr[0..4].copy_from_slice(&name_offset.to_be_bytes());
            shdr[4..8].copy_from_slice(&section.sh_type.to_be_bytes());
            shdr[8..12].copy_from_slice(&section.sh_flags.to_be_bytes());
            shdr[12..16].copy_from_slice(&section.sh_addr.to_be_bytes());
            shdr[16..20].copy_from_slice(&offsets[index + 1].to_be_bytes());
            let size = section.data.len() as u32;
            shdr[20..24].copy_from_slice(&size.to_be_bytes());
            shdr[24..28].copy_from_slice(&section.sh_link.to_be_bytes());
            shdr[28..32].copy_from_slice(&section.sh_info.to_be_bytes());
            shdr[32..36].copy_from_slice(&4_u32.to_be_bytes());
            shdr[36..40].copy_from_slice(&section.sh_entsize.to_be_bytes());
            out.extend_from_slice(&shdr);
            name_offset += section.name.len() as u32 + 1;
        }
        out
    }

    fn symbol_bytes(name: u32, value: u32, size: u32, info: u8, shndx: u16) -> [u8; 16] {
        let mut out = [0_u8; 16];
        out[0..4].copy_from_slice(&name.to_be_bytes());
        out[4..8].copy_from_slice(&value.to_be_bytes());
        out[8..12].copy_from_slice(&size.to_be_bytes());
        out[12] = info;
        out[14..16].copy_from_slice(&shndx.to_be_bytes());
        out
    }

    fn rela_bytes(offset: u32, sym: u32, kind: u8, addend: i32) -> [u8; 12] {
        let mut out = [0_u8; 12];
        out[0..4].copy_from_slice(&offset.to_be_bytes());
        out[4..8].copy_from_slice(&((sym << 8) | u32::from(kind)).to_be_bytes());
        out[8..12].copy_from_slice(&addend.to_be_bytes());
        out
    }

    fn build_fixture() -> Vec<u8> {
        build_fixture_with_tramp_adj(0x100)
    }

    fn build_fixture_with_tramp_adj(tramp_adj: u32) -> Vec<u8> {
        // Section indices in the input:
        // 0 null, 1 .text, 2 .rodata, 3 .bss, 4 .fimport_coreinit,
        // 5 .fexports, 6 .rela.text, 7 .symtab, 8 .strtab, 9 FILEINFO,
        // 10 .shstrtab.
        let text_addr = 0x1000_u32;
        let rodata_addr = 0x2000_u32;
        let bss_addr = 0x3000_u32;
        let import_addr = 0x4000_u32;
        let export_addr = 0x5000_u32;
        let data_target = rodata_addr + 4;
        let function_target = text_addr + 0x40;

        let mut text = vec![0_u8; 0x100];
        let write_inst = |text: &mut Vec<u8>, index: usize, word: u32| {
            text[index * 4..index * 4 + 4].copy_from_slice(&word.to_be_bytes());
        };
        // 0: ADDR32
        write_inst(&mut text, 0, 0x1111_1111);
        // 1: ADDR16_HA
        write_inst(&mut text, 1, 0x3C60_0000);
        // 2: ADDR16_LO
        write_inst(&mut text, 2, 0x6063_0000);
        // 3: REL24 internal
        write_inst(&mut text, 3, 0x4800_0000);
        // 4: REL24 import
        write_inst(&mut text, 4, 0x4800_0000);
        // 5: EMB_SDA21 r2
        write_inst(&mut text, 5, 0x8062_0000);
        // 6: EMB_SDA21 r13
        write_inst(&mut text, 6, 0x806D_0000);
        // 7..10: GHS HA / HI / LO at offsets 28, 32, 36
        write_inst(&mut text, 7, 0x3C60_0000);
        write_inst(&mut text, 8, 0x3C60_0000);
        write_inst(&mut text, 9, 0x3C60_0000);
        // target function at +0x40: blr
        write_inst(&mut text, 16, 0x4E80_0020);

        let rodata = b"MatchmakeTest\0\0\0".to_vec();

        let strtab = {
            let mut s = vec![0_u8];
            let mut add = |name: &str| -> u32 {
                let offset = s.len() as u32;
                s.extend_from_slice(name.as_bytes());
                s.push(0);
                offset
            };
            add("_start");
            add("data_target");
            add("import_func");
            add("local_func");
            s
        };
        let name_start = 1;
        let name_data = name_start + "_start".len() as u32 + 1;
        let name_import = name_data + "data_target".len() as u32 + 1;
        let name_local = name_import + "import_func".len() as u32 + 1;

        let mut symtab = Vec::new();
        symtab.extend_from_slice(&[0_u8; 16]);
        symtab.extend_from_slice(&symbol_bytes(
            name_start,
            text_addr,
            0x100,
            (STB_GLOBAL << 4) | STT_FUNC,
            1,
        ));
        symtab.extend_from_slice(&symbol_bytes(
            name_data,
            data_target,
            0,
            (STB_LOCAL << 4) | STT_OBJECT,
            2,
        ));
        symtab.extend_from_slice(&symbol_bytes(
            name_import,
            import_addr + 8,
            0,
            (STB_GLOBAL << 4) | STT_FUNC,
            4,
        ));
        symtab.extend_from_slice(&symbol_bytes(
            name_local,
            function_target,
            0,
            (STB_LOCAL << 4) | STT_FUNC,
            1,
        ));

        let mut rela = Vec::new();
        rela.extend_from_slice(&rela_bytes(text_addr, 2, R_PPC_ADDR32, 4));
        rela.extend_from_slice(&rela_bytes(text_addr + 6, 2, R_PPC_ADDR16_HA, 0));
        rela.extend_from_slice(&rela_bytes(text_addr + 10, 2, R_PPC_ADDR16_LO, 0));
        rela.extend_from_slice(&rela_bytes(text_addr + 12, 4, R_PPC_REL24, 0));
        rela.extend_from_slice(&rela_bytes(text_addr + 16, 3, R_PPC_REL24, 0));
        rela.extend_from_slice(&rela_bytes(text_addr + 20, 2, R_PPC_EMB_SDA21, 0));
        rela.extend_from_slice(&rela_bytes(text_addr + 24, 2, R_PPC_EMB_SDA21, 0));
        rela.extend_from_slice(&rela_bytes(text_addr + 30, 4, R_PPC_GHS_REL16_HA, 0));
        rela.extend_from_slice(&rela_bytes(text_addr + 34, 4, R_PPC_GHS_REL16_HI, 0));
        rela.extend_from_slice(&rela_bytes(text_addr + 38, 4, R_PPC_GHS_REL16_LO, 0));

        let mut fexports = Vec::new();
        fexports.extend_from_slice(&1_u32.to_be_bytes());
        fexports.extend_from_slice(&0_u32.to_be_bytes());
        fexports.extend_from_slice(&text_addr.to_be_bytes());
        fexports.extend_from_slice(&16_u32.to_be_bytes());
        fexports.extend_from_slice(b"exported_fn\0");

        let mut fileinfo = vec![0_u8; 96];
        fileinfo[0..4].copy_from_slice(&0xCAFE_0402_u32.to_be_bytes());
        fileinfo[4..8].copy_from_slice(&0x800_u32.to_be_bytes());
        fileinfo[32..36].copy_from_slice(&tramp_adj.to_be_bytes());
        fileinfo[36..40].copy_from_slice(&0x9000_u32.to_be_bytes());
        fileinfo[40..44].copy_from_slice(&0xA000_u32.to_be_bytes());
        fileinfo[52..56].copy_from_slice(&2_u32.to_be_bytes());
        fileinfo[88..90].copy_from_slice(&3_u16.to_be_bytes());

        let sections = vec![
            SectionSpec {
                name: ".text",
                sh_type: SHT_PROGBITS,
                sh_flags: SHF_ALLOC | SHF_EXECINSTR | SHF_RPL_ZLIB,
                sh_addr: text_addr,
                sh_link: 0,
                sh_info: 0,
                sh_entsize: 0,
                data: compressed_section(&text),
                nobits: false,
            },
            SectionSpec {
                name: ".rodata",
                sh_type: SHT_PROGBITS,
                sh_flags: SHF_ALLOC | SHF_RPL_ZLIB,
                sh_addr: rodata_addr,
                sh_link: 0,
                sh_info: 0,
                sh_entsize: 0,
                data: compressed_section(&rodata),
                nobits: false,
            },
            SectionSpec {
                name: ".bss",
                sh_type: SHT_NOBITS,
                sh_flags: SHF_ALLOC | SHF_WRITE,
                sh_addr: bss_addr,
                sh_link: 0,
                sh_info: 0,
                sh_entsize: 0,
                data: vec![0_u8; 0x100],
                nobits: true,
            },
            SectionSpec {
                name: ".fimport_coreinit",
                sh_type: SHT_RPL_IMPORTS,
                sh_flags: SHF_ALLOC | SHF_EXECINSTR,
                sh_addr: import_addr,
                sh_link: 0,
                sh_info: 0,
                sh_entsize: 0,
                data: vec![0_u8; 0x20],
                nobits: false,
            },
            SectionSpec {
                name: ".fexports",
                sh_type: SHT_RPL_EXPORTS,
                sh_flags: SHF_ALLOC,
                sh_addr: export_addr,
                sh_link: 0,
                sh_info: 0,
                sh_entsize: 0,
                data: fexports,
                nobits: false,
            },
            SectionSpec {
                name: ".rela.text",
                sh_type: SHT_RELA,
                sh_flags: SHF_RPL_ZLIB,
                sh_addr: 0,
                sh_link: 7,
                sh_info: 1,
                sh_entsize: 12,
                data: compressed_section(&rela),
                nobits: false,
            },
            SectionSpec {
                name: ".symtab",
                sh_type: SHT_SYMTAB,
                sh_flags: 0,
                sh_addr: 0,
                sh_link: 8,
                sh_info: 1,
                sh_entsize: 16,
                data: symtab,
                nobits: false,
            },
            SectionSpec {
                name: ".strtab",
                sh_type: SHT_STRTAB,
                sh_flags: 0,
                sh_addr: 0,
                sh_link: 0,
                sh_info: 0,
                sh_entsize: 0,
                data: strtab,
                nobits: false,
            },
            SectionSpec {
                name: ".rpl.fileinfo",
                sh_type: SHT_RPL_FILEINFO,
                sh_flags: 0,
                sh_addr: 0,
                sh_link: 0,
                sh_info: 0,
                sh_entsize: 0,
                data: fileinfo,
                nobits: false,
            },
        ];
        build_rpx(sections)
    }

    #[test]
    fn lays_out_a_synthetic_rpx() {
        let input = build_fixture();
        assert!(is_wiiu_rpx(&input));
        let layout = layout(&input).unwrap();
        assert!(layout.warnings.is_empty(), "{:?}", layout.warnings);
        let file = object::File::parse(layout.bytes.as_slice()).unwrap();
        assert_eq!(file.format(), object::BinaryFormat::Elf);
        assert_eq!(file.architecture(), object::Architecture::PowerPc);
        assert_eq!(file.entry(), 0x1000);

        let rodata = file.section_by_name(".rodata").unwrap();
        assert_eq!(rodata.data().unwrap(), b"MatchmakeTest\0\0\0");

        let text = file.section_by_name(".text").unwrap();
        let text_data = text.data().unwrap();
        let word =
            |offset: usize| u32::from_be_bytes(text_data[offset..offset + 4].try_into().unwrap());

        // ADDR32: S + A = (0x2004) + 4 = 0x2008.
        assert_eq!(word(0), 0x2008);
        // ADDR16_HA: ((0x2004 + 0x8000) >> 16) & 0xffff = 0.
        assert_eq!(word(4) & 0xFFFF, 0);
        // ADDR16_LO: 0x2004.
        assert_eq!(word(8) & 0xFFFF, 0x2004);
        // REL24 internal: target 0x1040 - 0x100C = 0x34.
        assert_eq!(word(12) & 0x03FF_FFFC, 0x34);
        // REL24 import: patched to a thunk, displacement aligned.
        let import_disp = word(16) & 0x03FF_FFFC;
        assert_ne!(import_disp, 0);
        let thunk_ea = 0x1010_u32.wrapping_add(import_disp);
        // EMB_SDA21 r2: (0x2004 - 0xA000) & 0xffff.
        assert_eq!(
            word(20) & 0xFFFF,
            ((0x2004_u32).wrapping_sub(0xA000)) & 0xFFFF
        );
        // EMB_SDA21 r13: (0x2004 - 0x9000) & 0xffff.
        assert_eq!(
            word(24) & 0xFFFF,
            ((0x2004_u32).wrapping_sub(0x9000)) & 0xFFFF
        );
        // GHS REL16_HA/HI/LO against symbol 4 (`local_func` = 0x1040).
        // Each patches the low half of the instruction it addresses, with
        // the relocation's own offset as the place.
        let ghs = |offset: usize, kind: u8| -> u32 {
            let rel = 0x1040_i32 - (0x1000_i32 + offset as i32);
            match kind {
                R_PPC_GHS_REL16_HA => (((rel + 0x8000) >> 16) & 0xFFFF) as u32,
                R_PPC_GHS_REL16_HI => ((rel >> 16) & 0xFFFF) as u32,
                _ => (rel & 0xFFFF) as u32,
            }
        };
        assert_eq!(word(28) & 0xFFFF, ghs(30, R_PPC_GHS_REL16_HA));
        assert_eq!(word(32) & 0xFFFF, ghs(34, R_PPC_GHS_REL16_HI));
        assert_eq!(word(36) & 0xFFFF, ghs(38, R_PPC_GHS_REL16_LO));

        // Thunk bytes and non-executable import table flags.
        let fimport = file.section_by_name(".fimport_coreinit").unwrap();
        let object::SectionFlags::Elf { sh_flags, .. } = fimport.flags() else {
            panic!("expected ELF flags for .fimport_coreinit");
        };
        assert!(!sh_flags.contains(object::elf::SHF_EXECINSTR));
        let fimport_seg = file
            .segments()
            .find(|segment| segment.address() == fimport.address())
            .unwrap();
        assert!(!fimport_seg.permissions().executable());

        let thunk = file.section_by_name(".rpl.thunks").unwrap();
        let object::SectionFlags::Elf { sh_flags, .. } = thunk.flags() else {
            panic!("expected ELF flags for .rpl.thunks");
        };
        assert!(sh_flags.contains(object::elf::SHF_EXECINSTR));
        let thunk_seg = file
            .segments()
            .find(|segment| segment.address() == thunk.address())
            .unwrap();
        assert!(thunk_seg.permissions().executable());
        let thunk_data = thunk.data().unwrap();
        let thunk_offset = usize::try_from(u64::from(thunk_ea) - thunk.address()).unwrap();
        assert_eq!(
            &thunk_data[thunk_offset..thunk_offset + 4],
            &0x4E80_0020_u32.to_be_bytes()
        );

        // Segments: non-overlapping and sorted, bss has zero filesz.
        let mut previous_end = 0_u64;
        for segment in file.segments() {
            assert!(segment.address() >= previous_end);
            assert!(segment.file_range().1 <= segment.size());
            previous_end = segment.address() + segment.size();
        }

        // Symbols.
        let mut saw_import = false;
        let mut saw_export = false;
        for symbol in file.symbols() {
            if symbol.name() == Ok("import_func") {
                assert_eq!(symbol.address(), u64::from(thunk_ea));
                assert_eq!(symbol.kind(), object::SymbolKind::Text);
                saw_import = true;
            }
            if symbol.name() == Ok("exported_fn") {
                assert_eq!(symbol.address(), 0x1000);
                assert_eq!(symbol.kind(), object::SymbolKind::Text);
                saw_export = true;
            }
        }
        assert!(saw_import);
        assert!(saw_export);

        // Image reader.
        let image = crate::image::Image::open_snapshot_bytes(
            std::path::Path::new("synthetic.rpx"),
            Arc::from(layout.bytes.as_slice()),
        )
        .unwrap();
        assert_eq!(image.info.architecture, "ppc");
        assert!(image.info.segments.iter().any(|segment| segment.executable));
    }

    #[test]
    fn uses_reserved_text_region_when_tramp_adj_is_zero() {
        let input = build_fixture_with_tramp_adj(0);
        let layout = layout(&input).unwrap();
        assert!(layout.warnings.is_empty(), "{:?}", layout.warnings);
        let file = object::File::parse(layout.bytes.as_slice()).unwrap();
        let thunk = file.section_by_name(".rpl.thunks").unwrap();
        assert_eq!(thunk.address(), 0x1100);
    }

    #[test]
    fn handles_short_fileinfo_relocated_exports_and_near_text_thunks() {
        let text_addr = 0x0200_0000_u32;
        let rodata_addr = 0x1000_0000_u32;
        let import_addr = 0xC000_0060_u32;
        let export_addr = 0xC000_0020_u32;

        // .text: bl import_fn; blr.
        let mut text = vec![0_u8; 8];
        text[0..4].copy_from_slice(&0x4800_0001_u32.to_be_bytes());
        text[4..8].copy_from_slice(&0x4E80_0020_u32.to_be_bytes());

        // .fexports has a 0 placeholder patched by .rela.fexports.
        let mut fexports = Vec::new();
        fexports.extend_from_slice(&1_u32.to_be_bytes());
        fexports.extend_from_slice(&0_u32.to_be_bytes());
        fexports.extend_from_slice(&0_u32.to_be_bytes());
        fexports.extend_from_slice(&16_u32.to_be_bytes());
        fexports.extend_from_slice(b"rpl_init\0");

        let mut strtab = vec![0_u8];
        let name_import = strtab.len() as u32;
        strtab.extend_from_slice(b"OSReport\0");
        let name_text = strtab.len() as u32;
        strtab.extend_from_slice(b".text\0");

        const STT_SECTION: u8 = 3;
        let mut symtab = Vec::new();
        symtab.extend_from_slice(&[0_u8; 16]);
        // sym 1: .text section symbol (section 1)
        symtab.extend_from_slice(&symbol_bytes(
            name_text,
            text_addr,
            8,
            (STB_LOCAL << 4) | STT_SECTION,
            1,
        ));
        // sym 2: OSReport in .fimport_coreinit (section 3)
        symtab.extend_from_slice(&symbol_bytes(
            name_import,
            import_addr + 8,
            0,
            (STB_GLOBAL << 4) | STT_FUNC,
            3,
        ));

        let rela_text = rela_bytes(text_addr, 2, R_PPC_REL24, 0).to_vec();
        let rela_fexports = rela_bytes(export_addr + 8, 1, R_PPC_ADDR32, 0).to_vec();

        // Short FILEINFO (< 44 bytes) must warn and fall back, not fail.
        let short_fileinfo = vec![0xCA, 0xFE, 0x04, 0x02, 0, 0, 0, 0];

        let sections = vec![
            SectionSpec {
                name: ".text",
                sh_type: SHT_PROGBITS,
                sh_flags: SHF_ALLOC | SHF_EXECINSTR | SHF_RPL_ZLIB,
                sh_addr: text_addr,
                sh_link: 0,
                sh_info: 0,
                sh_entsize: 0,
                data: compressed_section(&text),
                nobits: false,
            },
            SectionSpec {
                name: ".rodata",
                sh_type: SHT_PROGBITS,
                sh_flags: SHF_ALLOC,
                sh_addr: rodata_addr,
                sh_link: 0,
                sh_info: 0,
                sh_entsize: 0,
                data: b"ok\0\0".to_vec(),
                nobits: false,
            },
            SectionSpec {
                name: ".fimport_coreinit",
                sh_type: SHT_RPL_IMPORTS,
                sh_flags: SHF_ALLOC | SHF_EXECINSTR,
                sh_addr: import_addr,
                sh_link: 0,
                sh_info: 0,
                sh_entsize: 0,
                data: vec![0_u8; 0x20],
                nobits: false,
            },
            SectionSpec {
                name: ".fexports",
                sh_type: SHT_RPL_EXPORTS,
                sh_flags: SHF_ALLOC | SHF_EXECINSTR,
                sh_addr: export_addr,
                sh_link: 0,
                sh_info: 0,
                sh_entsize: 0,
                data: fexports,
                nobits: false,
            },
            SectionSpec {
                name: ".rela.text",
                sh_type: SHT_RELA,
                sh_flags: 0,
                sh_addr: 0,
                sh_link: 7,
                sh_info: 1,
                sh_entsize: 12,
                data: rela_text,
                nobits: false,
            },
            SectionSpec {
                name: ".rela.fexports",
                sh_type: SHT_RELA,
                sh_flags: 0,
                sh_addr: 0,
                sh_link: 7,
                sh_info: 4,
                sh_entsize: 12,
                data: rela_fexports,
                nobits: false,
            },
            SectionSpec {
                name: ".symtab",
                sh_type: SHT_SYMTAB,
                sh_flags: 0,
                sh_addr: 0,
                sh_link: 8,
                sh_info: 2,
                sh_entsize: 16,
                data: symtab,
                nobits: false,
            },
            SectionSpec {
                name: ".strtab",
                sh_type: SHT_STRTAB,
                sh_flags: 0,
                sh_addr: 0,
                sh_link: 0,
                sh_info: 0,
                sh_entsize: 0,
                data: strtab,
                nobits: false,
            },
            SectionSpec {
                name: ".rpl.fileinfo",
                sh_type: SHT_RPL_FILEINFO,
                sh_flags: 0,
                sh_addr: 0,
                sh_link: 0,
                sh_info: 0,
                sh_entsize: 0,
                data: short_fileinfo,
                nobits: false,
            },
        ];

        let mut input = build_rpx(sections);
        input[24..28].copy_from_slice(&text_addr.to_be_bytes());
        let laid = layout(&input).unwrap();
        assert!(
            laid.warnings
                .iter()
                .any(|w| w.contains("RPL FILEINFO section is shorter than 44 bytes")),
            "{:?}",
            laid.warnings
        );
        // No skipped relocations: thunk must sit near .text, within REL24 reach.
        assert!(
            !laid.warnings.iter().any(|w| w.contains("skipped")),
            "{:?}",
            laid.warnings
        );
        let file = object::File::parse(laid.bytes.as_slice()).unwrap();
        let thunk = file.section_by_name(".rpl.thunks").unwrap();
        assert_eq!(thunk.address(), 0x0200_1000);
        assert!(
            file.symbols()
                .any(|sym| sym.name() == Ok("rpl_init") && sym.address() == u64::from(text_addr))
        );
        assert!(
            file.symbols()
                .any(|sym| sym.name() == Ok("OSReport") && sym.address() == 0x0200_1000)
        );
    }

    #[test]
    fn rel14_preserves_bo_bit_for_bdz() {
        let text_addr = 0x1000_u32;
        let target_addr = text_addr + 0x10;
        let mut text = vec![0_u8; 0x20];
        // bdz +0 (OPCD=16, BO=18 -> bit 22 set)
        text[0..4].copy_from_slice(&0x4240_0000_u32.to_be_bytes());
        // target at +0x10: blr
        text[0x10..0x14].copy_from_slice(&0x4E80_0020_u32.to_be_bytes());

        let mut strtab = vec![0_u8];
        let name_target = strtab.len() as u32;
        strtab.extend_from_slice(b"loop_exit\0");

        let mut symtab = Vec::new();
        symtab.extend_from_slice(&[0_u8; 16]);
        symtab.extend_from_slice(&symbol_bytes(
            name_target,
            target_addr,
            4,
            (STB_LOCAL << 4) | STT_FUNC,
            1,
        ));

        let rela_text = rela_bytes(text_addr, 1, R_PPC_REL14, 0).to_vec();
        let sections = vec![
            SectionSpec {
                name: ".text",
                sh_type: SHT_PROGBITS,
                sh_flags: SHF_ALLOC | SHF_EXECINSTR,
                sh_addr: text_addr,
                sh_link: 0,
                sh_info: 0,
                sh_entsize: 0,
                data: text,
                nobits: false,
            },
            SectionSpec {
                name: ".rela.text",
                sh_type: SHT_RELA,
                sh_flags: 0,
                sh_addr: 0,
                sh_link: 3,
                sh_info: 1,
                sh_entsize: 12,
                data: rela_text,
                nobits: false,
            },
            SectionSpec {
                name: ".symtab",
                sh_type: SHT_SYMTAB,
                sh_flags: 0,
                sh_addr: 0,
                sh_link: 4,
                sh_info: 2,
                sh_entsize: 16,
                data: symtab,
                nobits: false,
            },
            SectionSpec {
                name: ".strtab",
                sh_type: SHT_STRTAB,
                sh_flags: 0,
                sh_addr: 0,
                sh_link: 0,
                sh_info: 0,
                sh_entsize: 0,
                data: strtab,
                nobits: false,
            },
        ];
        let input = build_rpx(sections);
        let laid = layout(&input).unwrap();
        assert!(laid.warnings.is_empty(), "{:?}", laid.warnings);
        let file = object::File::parse(laid.bytes.as_slice()).unwrap();
        let text_out = file.section_by_name(".text").unwrap();
        let data = text_out.data().unwrap();
        let inst = u32::from_be_bytes(data[0..4].try_into().unwrap());
        assert_eq!(inst & 0x0040_0000, 0x0040_0000);
        assert_eq!(inst, 0x4240_0010);
    }

    #[test]
    fn rejects_overlapping_uncompressed_sections_above_total_limit() {
        let blob_size = 1_usize << 20;
        let section_count = 513_usize;
        let shnum = section_count + 1;
        let shoff = 52 + blob_size;
        let mut input = header(b"\x7fELF");
        input[32..36].copy_from_slice(&(shoff as u32).to_be_bytes());
        input[46..48].copy_from_slice(&40_u16.to_be_bytes());
        input[48..50].copy_from_slice(&(shnum as u16).to_be_bytes());
        input[50..52].copy_from_slice(&0_u16.to_be_bytes());
        input.resize(shoff + shnum * 40, 0);

        let mut shdr = [0_u8; 40];
        shdr[4..8].copy_from_slice(&SHT_PROGBITS.to_be_bytes());
        shdr[16..20].copy_from_slice(&52_u32.to_be_bytes());
        shdr[20..24].copy_from_slice(&(blob_size as u32).to_be_bytes());
        for index in 1..shnum {
            let start = shoff + index * 40;
            input[start..start + 40].copy_from_slice(&shdr);
        }

        let err = layout(&input).unwrap_err();
        assert!(
            format!("{err:#}").contains("total uncompressed size"),
            "{err:#}"
        );
    }
}
