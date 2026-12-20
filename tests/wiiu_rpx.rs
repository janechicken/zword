//! End-to-end integration of Wii U RPX/RPL layout with image opening,
//! artifact classification, native view resolution, string scanning and
//! symbol listing.
//!
//! The fixture is a minimal synthetic big-endian PowerPC RPX: compressed
//! `.text` (`li r3, 42; bl OSReport; blr`), compressed `.rodata`
//! (`"MatchmakeTest\0"`), a `.fimport_coreinit` import table for `OSReport`,
//! a `.fexports` export table for `main_entry`, `SHT_RPL_FILEINFO`, and
//! compressed `.rela.text` / `.symtab` / `.strtab`.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use zword::artifact::{self, ArtifactKind};
use zword::image::Image;
use zword::native_view::ImageSource;
use zword::store;
use zword::strings::{self, StringBuild, StringQuery};
use zword::symbols::{self, SymbolOutcome, SymbolQuery};

struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        #[cfg(windows)]
        let parent = PathBuf::from(std::env::var_os("LOCALAPPDATA").expect("LOCALAPPDATA"));
        #[cfg(not(windows))]
        let parent = std::env::temp_dir();
        let dir = parent.join(format!(
            "zword-wiiu-rpx-{name}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("creating scratch directory");
        Self(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn flate(data: &[u8]) -> Result<Vec<u8>> {
    use flate2::{Compression, write::ZlibEncoder};
    use std::io::Write;
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(data)?;
    Ok(encoder.finish()?)
}

/// A compressed RPX section: declared uncompressed length followed by zlib
/// data, as SHF_RPL_ZLIB sections store it.
fn compressed_section(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = (data.len() as u32).to_be_bytes().to_vec();
    out.extend_from_slice(&flate(data)?);
    Ok(out)
}

const SHF_ALLOC: u32 = 0x2;
const SHF_EXECINSTR: u32 = 0x4;
const SHF_RPL_ZLIB: u32 = 0x0800_0000;

const SHT_PROGBITS: u32 = 1;
const SHT_SYMTAB: u32 = 2;
const SHT_STRTAB: u32 = 3;
const SHT_RELA: u32 = 4;
const SHT_RPL_EXPORTS: u32 = 0x8000_0001;
const SHT_RPL_IMPORTS: u32 = 0x8000_0002;
const SHT_RPL_FILEINFO: u32 = 0x8000_0004;

const STB_GLOBAL: u8 = 1;
const STT_FUNC: u8 = 2;

const R_PPC_REL24: u8 = 10;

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

fn header() -> Vec<u8> {
    let mut out = vec![0_u8; 52];
    out[..4].copy_from_slice(b"\x7fELF");
    out[4] = 1; // ELFCLASS32
    out[5] = 2; // ELFDATA2MSB
    out[6] = 1;
    out[7] = 0xCA; // OS/ABI Cafe
    out[16..18].copy_from_slice(&0xFE01_u16.to_be_bytes());
    out[18..20].copy_from_slice(&20_u16.to_be_bytes());
    out[20..24].copy_from_slice(&1_u32.to_be_bytes());
    out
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
    let mut out = header();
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
        shdr[20..24].copy_from_slice(&(section.data.len() as u32).to_be_bytes());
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

/// Build the minimal synthetic RPX described in the module docs.
fn build_fixture() -> Result<Vec<u8>> {
    let text_addr = 0x1000_u32;
    let rodata_addr = 0x2000_u32;
    let import_addr = 0x4000_u32;
    let export_addr = 0x5000_u32;

    // .text: li r3, 42; bl OSReport; blr.
    let mut text = vec![0_u8; 12];
    text[0..4].copy_from_slice(&0x3860_002A_u32.to_be_bytes());
    text[4..8].copy_from_slice(&0x4800_0001_u32.to_be_bytes());
    text[8..12].copy_from_slice(&0x4E80_0020_u32.to_be_bytes());
    let rodata = b"MatchmakeTest\0".to_vec();

    // .symtab: null entry, then OSReport in .fimport_coreinit (index 3).
    let strtab = {
        let mut s = vec![0_u8];
        s.extend_from_slice(b"OSReport\0");
        s
    };
    let mut symtab = Vec::new();
    symtab.extend_from_slice(&[0_u8; 16]);
    symtab.extend_from_slice(&symbol_bytes(
        1,
        import_addr + 8,
        0,
        (STB_GLOBAL << 4) | STT_FUNC,
        3,
    ));

    // .rela.text: R_PPC_REL24 against OSReport at the `bl` instruction.
    let rela = rela_bytes(text_addr + 4, 1, R_PPC_REL24, 0);

    // .fexports: one function export `main_entry` at .text.
    let mut fexports = Vec::new();
    fexports.extend_from_slice(&1_u32.to_be_bytes());
    fexports.extend_from_slice(&0_u32.to_be_bytes());
    fexports.extend_from_slice(&text_addr.to_be_bytes());
    fexports.extend_from_slice(&16_u32.to_be_bytes());
    fexports.extend_from_slice(b"main_entry\0");

    // SHT_RPL_FILEINFO: 96-byte Cafe file info, version 0xCAFE0402.
    let mut fileinfo = vec![0_u8; 96];
    fileinfo[0..4].copy_from_slice(&0xCAFE_0402_u32.to_be_bytes());

    // Input section indices:
    // 0 null, 1 .text, 2 .rodata, 3 .fimport_coreinit, 4 .fexports,
    // 5 .rela.text, 6 .symtab, 7 .strtab, 8 .rpl.fileinfo, 9 .shstrtab.
    let sections = vec![
        SectionSpec {
            name: ".text",
            sh_type: SHT_PROGBITS,
            sh_flags: SHF_ALLOC | SHF_EXECINSTR | SHF_RPL_ZLIB,
            sh_addr: text_addr,
            sh_link: 0,
            sh_info: 0,
            sh_entsize: 0,
            data: compressed_section(&text)?,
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
            data: compressed_section(&rodata)?,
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
            sh_link: 6,
            sh_info: 1,
            sh_entsize: 12,
            data: compressed_section(&rela)?,
            nobits: false,
        },
        SectionSpec {
            name: ".symtab",
            sh_type: SHT_SYMTAB,
            sh_flags: SHF_RPL_ZLIB,
            sh_addr: 0,
            sh_link: 7,
            sh_info: 1,
            sh_entsize: 16,
            data: compressed_section(&symtab)?,
            nobits: false,
        },
        SectionSpec {
            name: ".strtab",
            sh_type: SHT_STRTAB,
            sh_flags: SHF_RPL_ZLIB,
            sh_addr: 0,
            sh_link: 0,
            sh_info: 0,
            sh_entsize: 0,
            data: compressed_section(&strtab)?,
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
    let bytes = build_rpx(sections);
    assert!(zword::wiiu_rpx::is_wiiu_rpx(&bytes));
    Ok(bytes)
}

fn open_layout(path: &Path) -> Result<Image> {
    let image = Image::open(path)?;
    assert_eq!(image.info.architecture, "ppc");
    assert!(
        image.info.segments.iter().any(|segment| segment.executable),
        "laid-out RPX has no executable segment"
    );
    Ok(image)
}

#[test]
fn synthetic_wiiu_rpx_is_classified_opened_and_laid_out_in_a_store() -> Result<()> {
    let scratch = Scratch::new("end-to-end");
    let root = scratch.0.join("store");
    let rpx_path = scratch.0.join("matchmaker.rpx");
    let rpx = build_fixture()?;
    std::fs::write(&rpx_path, &rpx)?;

    // Artifact classification: the Cafe ELF32 marker is an ELF artifact.
    assert_eq!(artifact::kind(&rpx_path)?, ArtifactKind::Elf);
    let info = artifact::inspect(&rpx_path, 32)?;
    assert_eq!(info.kind, ArtifactKind::Elf);
    let image_info = info
        .image
        .as_ref()
        .context("artifact inspection omitted the RPX image layout")?;
    assert_eq!(image_info.architecture, "ppc");
    assert!(
        image_info.segments.iter().any(|segment| segment.executable),
        "artifact inspection reported no executable segment"
    );

    // Direct Image::open lays out the compressed RPX in memory.
    let direct = open_layout(&rpx_path)?;
    assert_eq!(direct.info.entry, Some(0x1000));
    assert!(direct.is_executable_address(0x1000));
    let code = direct.read_code(0x1000, 12)?;
    assert_eq!(&code[0..4], &0x3860_002A_u32.to_be_bytes());
    assert_eq!(&code[8..12], &0x4E80_0020_u32.to_be_bytes());
    // The `bl OSReport` was relocated to a synthesized import thunk.
    assert_eq!(&code[4..6], &[0x48, 0x00][..]);
    assert_ne!(&code[6..8], &[0x00, 0x01][..]);
    let rodata = direct.read_mapped_bytes(0x2000, b"MatchmakeTest\0".len())?;
    assert_eq!(rodata.bytes, b"MatchmakeTest\0");

    // Import into a store and resolve through both native view routes.
    let snapshot = store::snapshot_input(&rpx_path, &root, rpx.len() as u64)?;

    let source = ImageSource::resolve_in_store(&root, &snapshot.path)?;
    let ImageSource::Native(layout_path) = source else {
        bail!("resolve_in_store did not resolve the RPX to a native layout snapshot");
    };
    assert_ne!(layout_path, snapshot.path);
    let laid_out_bytes = std::fs::read(&layout_path)?;
    assert_eq!(&laid_out_bytes[..4], b"\x7fELF");
    let laid_out = open_layout(&layout_path)?;
    assert_eq!(laid_out.info.entry, Some(0x1000));
    let rodata = laid_out.read_mapped_bytes(0x2000, b"MatchmakeTest\0".len())?;
    assert_eq!(rodata.bytes, b"MatchmakeTest\0");

    let observed =
        ImageSource::resolve_observed(&snapshot.path, |id| store::open_snapshot(&root, id))?;
    let ImageSource::Native(observed_layout) = observed else {
        bail!("resolve_observed did not resolve the RPX to a native layout snapshot");
    };
    assert_eq!(observed_layout, layout_path);
    let observed_image = open_layout(&observed_layout)?;
    assert_eq!(observed_image.info.architecture, "ppc");

    // Repeating the resolution reuses the recorded pointer snapshot.
    let again = ImageSource::resolve_in_store(&root, &snapshot.path)?;
    let ImageSource::Native(again_path) = again else {
        bail!("second resolve_in_store did not resolve the RPX to a native layout snapshot");
    };
    assert_eq!(again_path, layout_path);

    // String scanning sees the decompressed .rodata text.
    let index = match strings::build_with_snapshot(&root, &snapshot.binary_id, &snapshot.path)? {
        StringBuild::Built(index) => index,
        StringBuild::Unsupported(unsupported) => {
            bail!("string index unsupported: {}", unsupported.message)
        }
    };
    let page = strings::page(
        &root,
        &snapshot.binary_id,
        &index.index_id,
        &StringQuery {
            contains: Some("MatchmakeTest".to_owned()),
            ..StringQuery::default()
        },
        0,
        16,
    )?;
    assert!(
        page.strings
            .iter()
            .any(|row| row.text.contains("MatchmakeTest")),
        "string index did not find MatchmakeTest: {:?}",
        page.strings
    );

    // Symbol listing finds both the export and the import thunk.
    for expected in ["main_entry", "OSReport"] {
        let outcome = symbols::page_with_snapshot(
            &root,
            &snapshot.binary_id,
            &snapshot.path,
            &SymbolQuery {
                name_contains: Some(expected.to_owned()),
                ..SymbolQuery::default()
            },
            0,
            16,
        )?;
        let SymbolOutcome::Page(page) = outcome else {
            bail!("symbol listing for {expected} was unsupported");
        };
        assert!(
            page.symbols.iter().any(|row| row.name == expected),
            "symbol listing did not include {expected}: {:?}",
            page.symbols
        );
    }

    Ok(())
}
