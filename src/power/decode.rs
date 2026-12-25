//! PowerPC instruction decoding (Power ISA 3.1, Book I user instructions,
//! the Book II cache, synchronization and time-base instructions, VMX and
//! VSX), for 32-bit and 64-bit code of either byte order.
//!
//! Encodings follow the Power ISA Version 3.1 instruction descriptions and
//! its opcode maps (Appendix "Opcode Maps"). Mnemonics and extended
//! mnemonics follow `llvm-objdump` so that the text can be compared word by
//! word; registers carry `r`, `f`, `v`, `vs` and `cr` prefixes, condition
//! register bits are plain numbers. A word with a reserved or unknown
//! encoding decodes to `None`, never to a guess.
//!
//! This module is a pure function of the instruction words: it depends on
//! nothing else in the crate.

use std::fmt;

/// How control continues after an instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Flow {
    Next,
    /// Unconditional direct branch.
    Branch,
    /// Conditional branch with a direct target (or a conditional return or
    /// indirect branch when `target` is `None`).
    Conditional,
    /// Direct call (`bl`, and `bcl` with BO "always").
    Call,
    /// Unconditional branch through CTR, TAR or a conditional LR form.
    IndirectBranch,
    /// Call through CTR, LR or TAR.
    IndirectCall,
    /// `blr`.
    Return,
    /// Unconditional trap: no fallthrough.
    Trap,
    /// Conditional trap.
    ConditionalTrap,
    /// System call: the kernel returns to the next instruction.
    Syscall,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Op {
    /// General-purpose register.
    R(u8),
    /// Floating-point register.
    F(u8),
    /// Vector (VMX) register.
    V(u8),
    /// Vector-scalar register 0-63.
    Vs(u8),
    /// Condition register field.
    Cr(u8),
    /// Signed or unsigned immediate, printed in decimal.
    Imm(i64),
    /// `displacement(base)`; base 0 prints as the literal `0`.
    Mem(i64, u8),
    /// Absolute branch target.
    Target(u64),
}

/// One decoded instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Insn {
    pub word: u32,
    /// Bytes: 4, or 8 for a Power10 prefixed instruction.
    pub len: u8,
    pub mnemonic: &'static str,
    /// OE form: an `o` follows the mnemonic.
    pub oe: bool,
    /// Record form: a `.` follows the mnemonic (and the `o`).
    pub rc: bool,
    pub ops: [Op; 6],
    pub count: u8,
    pub flow: Flow,
    pub target: Option<u64>,
}

impl Insn {
    pub(crate) fn operands(&self) -> &[Op] {
        &self.ops[..usize::from(self.count)]
    }
}

impl fmt::Display for Op {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Op::R(n) => write!(f, "r{n}"),
            Op::F(n) => write!(f, "f{n}"),
            Op::V(n) => write!(f, "v{n}"),
            Op::Vs(n) => write!(f, "vs{n}"),
            Op::Cr(n) => write!(f, "cr{n}"),
            Op::Imm(v) => write!(f, "{v}"),
            Op::Mem(d, 0) => write!(f, "{d}(0)"),
            Op::Mem(d, b) => write!(f, "{d}(r{b})"),
            Op::Target(t) => write!(f, "{t:#x}"),
        }
    }
}

impl fmt::Display for Insn {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.mnemonic)?;
        if self.oe {
            f.write_str("o")?;
        }
        if self.rc {
            f.write_str(".")?;
        }
        for (index, op) in self.operands().iter().enumerate() {
            f.write_str(if index == 0 { " " } else { ", " })?;
            write!(f, "{op}")?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct W(u32);

impl W {
    fn op(self) -> u32 {
        self.0 >> 26
    }
    /// Bits 6-10 (RT, RS, BO, TO, FRT, VRT).
    fn t(self) -> u8 {
        ((self.0 >> 21) & 31) as u8
    }
    /// Bits 11-15 (RA, BI, FRA, VRA).
    fn a(self) -> u8 {
        ((self.0 >> 16) & 31) as u8
    }
    /// Bits 16-20 (RB, FRB, VRB, SH).
    fn b(self) -> u8 {
        ((self.0 >> 11) & 31) as u8
    }
    /// Bits 21-25 (FRC, MB, VRC).
    fn c(self) -> u8 {
        ((self.0 >> 6) & 31) as u8
    }
    fn xo10(self) -> u32 {
        (self.0 >> 1) & 0x3ff
    }
    fn xo9(self) -> u32 {
        (self.0 >> 1) & 0x1ff
    }
    fn xo5(self) -> u32 {
        (self.0 >> 1) & 0x1f
    }
    fn rc(self) -> bool {
        self.0 & 1 != 0
    }
    fn oe(self) -> bool {
        self.0 & (1 << 10) != 0
    }
    fn si(self) -> i64 {
        i64::from(self.0 as u16 as i16)
    }
    fn ui(self) -> i64 {
        i64::from(self.0 as u16)
    }
    fn bf(self) -> u8 {
        ((self.0 >> 23) & 7) as u8
    }
}

struct B {
    ops: [Op; 6],
    count: u8,
}

impl B {
    fn new() -> Self {
        B {
            ops: [Op::Imm(0); 6],
            count: 0,
        }
    }
    fn push(mut self, op: Op) -> Self {
        self.ops[usize::from(self.count)] = op;
        self.count += 1;
        self
    }
    fn r(self, n: u8) -> Self {
        self.push(Op::R(n))
    }
    fn f(self, n: u8) -> Self {
        self.push(Op::F(n))
    }
    fn v(self, n: u8) -> Self {
        self.push(Op::V(n))
    }
    fn vs(self, n: u8) -> Self {
        self.push(Op::Vs(n))
    }
    fn cr(self, n: u8) -> Self {
        self.push(Op::Cr(n))
    }
    fn i(self, v: i64) -> Self {
        self.push(Op::Imm(v))
    }
    fn mem(self, d: i64, base: u8) -> Self {
        self.push(Op::Mem(d, base))
    }
    /// An RA operand that reads as zero when it is r0 (X-form addresses).
    fn ra0(self, n: u8) -> Self {
        if n == 0 { self.i(0) } else { self.r(n) }
    }
}

fn insn(word: u32, mnemonic: &'static str, b: B) -> Insn {
    Insn {
        word,
        len: 4,
        mnemonic,
        oe: false,
        rc: false,
        ops: b.ops,
        count: b.count,
        flow: Flow::Next,
        target: None,
    }
}

fn with_rc(mut i: Insn, rc: bool) -> Insn {
    i.rc = rc;
    i
}

fn with_flow(mut i: Insn, flow: Flow, target: Option<u64>) -> Insn {
    i.flow = flow;
    i.target = target;
    i
}

fn sext(value: u64, bits: u32) -> i64 {
    let shift = 64 - bits;
    ((value << shift) as i64) >> shift
}

/// Decode the instruction at `address`. `word` is the first word in the
/// image's byte order already converted to a number; `next` is the
/// following word when one is mapped (needed only for prefixed forms).
/// `wide` is false for 32-bit code, whose branch targets wrap at 2^32.
pub(crate) fn decode(word: u32, next: Option<u32>, address: u64, wide: bool) -> Option<Insn> {
    let w = W(word);
    let wrap = |target: u64| if wide { target } else { target & 0xffff_ffff };
    let rt = w.t();
    let ra = w.a();
    let si = w.si();
    let ui = w.ui();
    let n = |m| Some(insn(word, m, B::new()));
    Some(match w.op() {
        0 if w.xo10() == 256 => insn(word, "attn", B::new()),
        1 => return prefixed(word, next?, address),
        2 | 3 => {
            let name = trap_name(w.op() == 2, true, rt);
            let b = B::new();
            let b = if name.1 { b } else { b.i(i64::from(rt)) };
            let flow = trap_flow(rt);
            with_flow(insn(word, name.0, b.r(ra).i(si)), flow, None)
        }
        4 if !wide => return paired_single_op4(w).or_else(|| vmx(w)),
        4 => return vmx(w),
        6 => {
            // lxvp / stxvp (DQ form): TP is bits 6-9, TX bit 10.
            let tp = ((word >> 22) & 15) as u8;
            let tx = ((word >> 21) & 1) as u8;
            let xt = 32 * tx + 2 * tp;
            let dq = sext(u64::from(word & 0xfff0), 16);
            let name = match word & 15 {
                0 => "lxvp",
                1 => "stxvp",
                _ => return None,
            };
            insn(word, name, B::new().vs(xt).mem(dq, ra))
        }
        7 => insn(word, "mulli", B::new().r(rt).r(ra).i(si)),
        8 => insn(word, "subfic", B::new().r(rt).r(ra).i(si)),
        10 | 11 => {
            if word & (1 << 22) != 0 {
                return None;
            }
            let wide_cmp = word & (1 << 21) != 0;
            let (name, imm) = match (w.op(), wide_cmp) {
                (10, false) => ("cmplwi", ui),
                (10, true) => ("cmpldi", ui),
                (11, false) => ("cmpwi", si),
                _ => ("cmpdi", si),
            };
            let bf = w.bf();
            let b = if bf == 0 { B::new() } else { B::new().cr(bf) };
            insn(word, name, b.r(ra).i(imm))
        }
        12 => insn(word, "addic", B::new().r(rt).r(ra).i(si)),
        13 => insn(word, "addic.", B::new().r(rt).r(ra).i(si)),
        14 if ra == 0 => insn(word, "li", B::new().r(rt).i(si)),
        14 => insn(word, "addi", B::new().r(rt).r(ra).i(si)),
        15 if ra == 0 => insn(word, "lis", B::new().r(rt).i(si)),
        15 => insn(word, "addis", B::new().r(rt).r(ra).i(si)),
        16 => return branch_conditional(w, address, wrap),
        17 => {
            if word & 3 == 2 && word & 0x03ff_f01c == 0 {
                let level = (word >> 5) & 127;
                let b = if level == 0 {
                    B::new()
                } else {
                    B::new().i(i64::from(level))
                };
                with_flow(insn(word, "sc", b), Flow::Syscall, None)
            } else if word & 3 == 1 && word & 0x03ff_f01c == 0 {
                let level = (word >> 5) & 127;
                with_flow(
                    insn(word, "scv", B::new().i(i64::from(level))),
                    Flow::Syscall,
                    None,
                )
            } else {
                return None;
            }
        }
        18 => {
            let offset = sext(u64::from(word & 0x03ff_fffc), 26);
            let aa = word & 2 != 0;
            let lk = word & 1 != 0;
            let target = wrap(if aa {
                offset as u64
            } else {
                address.wrapping_add_signed(offset)
            });
            let name = ["b", "bl", "ba", "bla"][(word & 3) as usize];
            let flow = if lk && target != wrap(address.wrapping_add(4)) {
                Flow::Call
            } else {
                Flow::Branch
            };
            with_flow(
                insn(word, name, B::new().push(Op::Target(target))),
                flow,
                Some(target),
            )
        }
        19 => return op19(w, address, wrap),
        20 | 21 | 23 => return rotate_word(w),
        24 if word == 0x6000_0000 => return n("nop"),
        24 => insn(word, "ori", B::new().r(ra).r(rt).i(ui)),
        25 => insn(word, "oris", B::new().r(ra).r(rt).i(ui)),
        26 => insn(word, "xori", B::new().r(ra).r(rt).i(ui)),
        27 => insn(word, "xoris", B::new().r(ra).r(rt).i(ui)),
        28 => insn(word, "andi.", B::new().r(ra).r(rt).i(ui)),
        29 => insn(word, "andis.", B::new().r(ra).r(rt).i(ui)),
        30 => return rotate_double(w),
        31 => return op31(w),
        32..=55 => {
            const NAMES: [&str; 24] = [
                "lwz", "lwzu", "lbz", "lbzu", "stw", "stwu", "stb", "stbu", "lhz", "lhzu", "lha",
                "lhau", "sth", "sthu", "lmw", "stmw", "lfs", "lfsu", "lfd", "lfdu", "stfs",
                "stfsu", "stfd", "stfdu",
            ];
            let op = w.op();
            let name = NAMES[(op - 32) as usize];
            let update = op != 46 && op != 47 && op & 1 == 1;
            let load_gpr = matches!(op, 32..=35 | 40..=43);
            if update && (ra == 0 || (load_gpr && ra == rt)) {
                return None;
            }
            if op == 46 && ra >= rt && ra != 0 {
                return None; // lmw: RA in the range of loaded registers.
            }
            let b = if op >= 48 {
                B::new().f(rt)
            } else {
                B::new().r(rt)
            };
            insn(word, name, b.mem(si, ra))
        }
        56 if !wide => return paired_single_mem(w, "psq_l", false),
        56 => {
            // lq RTp, DQ(RA): RTp even, not equal to RA.
            if word & 15 != 0 || rt & 1 != 0 || rt == ra {
                return None;
            }
            insn(
                word,
                "lq",
                B::new().r(rt).mem(sext(u64::from(word & 0xfff0), 16), ra),
            )
        }
        57 if !wide => return paired_single_mem(w, "psq_lu", true),
        57 => {
            let ds = sext(u64::from(word & 0xfffc), 16);
            match word & 3 {
                0 if rt & 1 == 0 => insn(word, "lfdp", B::new().f(rt).mem(ds, ra)),
                2 => insn(word, "lxsd", B::new().v(rt).mem(ds, ra)),
                3 => insn(word, "lxssp", B::new().v(rt).mem(ds, ra)),
                _ => return None,
            }
        }
        58 => {
            let ds = sext(u64::from(word & 0xfffc), 16);
            match word & 3 {
                0 => insn(word, "ld", B::new().r(rt).mem(ds, ra)),
                1 if ra != 0 && ra != rt => insn(word, "ldu", B::new().r(rt).mem(ds, ra)),
                2 => insn(word, "lwa", B::new().r(rt).mem(ds, ra)),
                _ => return None,
            }
        }
        59 => return fp(w, true),
        60 if !wide => return paired_single_mem(w, "psq_st", false),
        60 => return vsx(w),
        61 if !wide => return paired_single_mem(w, "psq_stu", true),
        61 => {
            let ds = sext(u64::from(word & 0xfffc), 16);
            match word & 7 {
                1 | 5 => {
                    let x = 32 * ((word >> 3) & 1) as u8 + rt;
                    let dq = sext(u64::from(word & 0xfff0), 16);
                    let name = if word & 7 == 1 { "lxv" } else { "stxv" };
                    insn(word, name, B::new().vs(x).mem(dq, ra))
                }
                0 | 4 if rt & 1 == 0 => insn(word, "stfdp", B::new().f(rt).mem(ds, ra)),
                2 | 6 => insn(word, "stxsd", B::new().v(rt).mem(ds, ra)),
                3 | 7 => insn(word, "stxssp", B::new().v(rt).mem(ds, ra)),
                _ => return None,
            }
        }
        62 => {
            let ds = sext(u64::from(word & 0xfffc), 16);
            match word & 3 {
                0 => insn(word, "std", B::new().r(rt).mem(ds, ra)),
                1 if ra != 0 => insn(word, "stdu", B::new().r(rt).mem(ds, ra)),
                2 if rt & 1 == 0 => insn(word, "stq", B::new().r(rt).mem(ds, ra)),
                _ => return None,
            }
        }
        63 => return fp(w, false),
        _ => return None,
    })
}

/// Trap mnemonic for TO; the bool says the TO operand is implied.
fn trap_name(doubleword: bool, immediate: bool, to: u8) -> (&'static str, bool) {
    macro_rules! pick {
        ($($to:literal => $tw:literal, $twi:literal, $td:literal, $tdi:literal;)*) => {
            match to {
                $($to => return (match (doubleword, immediate) {
                    (false, false) => $tw,
                    (false, true) => $twi,
                    (true, false) => $td,
                    (true, true) => $tdi,
                }, true),)*
                _ => {}
            }
        };
    }
    // TO values with two extended mnemonics (ge/nl, le/ng, lge/lnl,
    // lle/lng) keep the plain form, as llvm-objdump prints them.
    pick! {
        16 => "twlt", "twlti", "tdlt", "tdlti";
        4 => "tweq", "tweqi", "tdeq", "tdeqi";
        8 => "twgt", "twgti", "tdgt", "tdgti";
        24 => "twne", "twnei", "tdne", "tdnei";
        2 => "twllt", "twllti", "tdllt", "tdllti";
        1 => "twlgt", "twlgti", "tdlgt", "tdlgti";
        31 => "twu", "twui", "tdu", "tdui";
    }
    (
        match (doubleword, immediate) {
            (false, false) => "tw",
            (false, true) => "twi",
            (true, false) => "td",
            (true, true) => "tdi",
        },
        false,
    )
}

fn trap_flow(to: u8) -> Flow {
    match to {
        0 => Flow::Next,
        31 => Flow::Trap,
        _ => Flow::ConditionalTrap,
    }
}

fn branch_target(word: u32, address: u64, offset: i64, wrap: impl Fn(u64) -> u64) -> u64 {
    wrap(if word & 2 != 0 {
        offset as u64
    } else {
        address.wrapping_add_signed(offset)
    })
}

/// Every BO value has a meaning: the "z" bits are ignored and the "at" bits
/// are hints (Power ISA 3.1, Book I, Figure 40). BO values the forms of
/// `bclr`, `bcctr` and `bctar` exclude are checked by their callers.
fn valid_bo(_bo: u8) -> bool {
    true
}

/// A BO of the form 1z1zz: branch always.
pub(crate) fn bo_always(bo: u8) -> bool {
    bo & 0x14 == 0x14
}

/// Extended mnemonics of `bc` that `llvm-objdump` prints, by BO, then LK
/// and AA (`l`, `a`, `la`). `true` when the BI operand is printed.
fn bc_alias(bo: u8, bi: u8, link_absolute: u32) -> Option<(&'static str, bool)> {
    const NAMES: [(u8, bool, [&str; 4]); 16] = [
        (0, true, ["bdnzf", "bdnzfl", "bdnzfa", "bdnzfla"]),
        (2, true, ["bdzf", "bdzfl", "bdzfa", "bdzfla"]),
        (4, true, ["bf", "bfl", "bfa", "bfla"]),
        (6, true, ["bf-", "bfl-", "bfa-", "bfla-"]),
        (7, true, ["bf+", "bfl+", "bfa+", "bfla+"]),
        (8, true, ["bdnzt", "bdnztl", "bdnzta", "bdnztla"]),
        (10, true, ["bdzt", "bdztl", "bdzta", "bdztla"]),
        (12, true, ["bt", "btl", "bta", "btla"]),
        (14, true, ["bt-", "btl-", "bta-", "btla-"]),
        (15, true, ["bt+", "btl+", "bta+", "btla+"]),
        (16, false, ["bdnz", "bdnzl", "bdnza", "bdnzla"]),
        (18, false, ["bdz", "bdzl", "bdza", "bdzla"]),
        (24, false, ["bdnz-", "bdnzl-", "bdnza-", "bdnzla-"]),
        (25, false, ["bdnz+", "bdnzl+", "bdnza+", "bdnzla+"]),
        (26, false, ["bdz-", "bdzl-", "bdza-", "bdzla-"]),
        (27, false, ["bdz+", "bdzl+", "bdza+", "bdzla+"]),
    ];
    let (_, with_bi, names) = NAMES.iter().find(|(value, _, _)| *value == bo)?;
    if !*with_bi && bi != 0 {
        return None;
    }
    // Encoded order is AA (bit 1) then LK (bit 0); the names are l, a, la.
    let index = match link_absolute {
        0 => 0,
        1 => 1,
        2 => 2,
        _ => 3,
    };
    Some((names[index], *with_bi))
}

fn branch_conditional(w: W, address: u64, wrap: impl Fn(u64) -> u64) -> Option<Insn> {
    let word = w.0;
    let bo = w.t();
    let bi = w.a();
    if !valid_bo(bo) {
        return None;
    }
    let target = branch_target(word, address, sext(u64::from(word & 0xfffc), 16), &wrap);
    let lk = word & 1 != 0;
    let flow = if bo_always(bo) {
        if lk && target != wrap(address.wrapping_add(4)) {
            Flow::Call
        } else {
            Flow::Branch
        }
    } else {
        Flow::Conditional
    };
    let t = Op::Target(target);
    let i = match bc_alias(bo, bi, word & 3) {
        Some((name, true)) => insn(word, name, B::new().i(i64::from(bi)).push(t)),
        Some((name, false)) => insn(word, name, B::new().push(t)),
        None => {
            let name = ["bc", "bcl", "bca", "bcla"][(word & 3) as usize];
            insn(
                word,
                name,
                B::new().i(i64::from(bo)).i(i64::from(bi)).push(t),
            )
        }
    };
    Some(with_flow(i, flow, Some(target)))
}

fn op19(w: W, address: u64, wrap: impl Fn(u64) -> u64) -> Option<Insn> {
    let word = w.0;
    let bt = w.t();
    let ba = w.a();
    let bb = w.b();
    if w.xo5() == 2 {
        // addpcis RT, D (DX form): d0 bits 16-25, d1 bits 11-15, d2 bit 31.
        let d = ((word >> 6) & 0x3ff) << 6 | ((word >> 16) & 31) << 1 | (word & 1);
        // llvm-objdump prints the 16-bit field unsigned; it is signed.
        let b = B::new().r(bt);
        return Some(if d == 0 {
            insn(word, "lnia", b)
        } else {
            insn(word, "addpcis", b.i(i64::from(d)))
        });
    }
    let i = match w.xo10() {
        0 => {
            if word & 0x0063_f801 != 0 {
                return None;
            }
            insn(
                word,
                "mcrf",
                B::new().cr(w.bf()).cr(((word >> 18) & 7) as u8),
            )
        }
        16 | 528 | 560 => {
            let bo = bt;
            let bh = bb & 3;
            if !valid_bo(bo) || bb > 3 || (w.xo10() != 16 && bo & 4 == 0) {
                return None;
            }
            let lk = w.rc();
            let always = bo & 0x14 == 0x14;
            let (base, plain) = match w.xo10() {
                16 => ("bclr", "blr"),
                528 => ("bcctr", "bctr"),
                _ => ("bctar", "btar"),
            };
            let flow = match (lk, always) {
                (true, _) => Flow::IndirectCall,
                (false, true) if w.xo10() == 16 => Flow::Return,
                (false, true) => Flow::IndirectBranch,
                (false, false) => Flow::Conditional,
            };
            if bo == 20 && ba == 0 && bh == 0 {
                let name = match (plain, lk) {
                    ("blr", false) => "blr",
                    ("blr", true) => "blrl",
                    ("bctr", false) => "bctr",
                    ("bctr", true) => "bctrl",
                    ("btar", false) => "btar",
                    _ => "btarl",
                };
                return Some(with_flow(insn(word, name, B::new()), flow, None));
            }
            let name = match (base, lk) {
                ("bclr", false) => "bclr",
                ("bclr", true) => "bclrl",
                ("bcctr", false) => "bcctr",
                ("bcctr", true) => "bcctrl",
                ("bctar", false) => "bctar",
                _ => "bctarl",
            };
            let b = B::new().i(i64::from(bo)).i(i64::from(ba));
            let b = if bh != 0 { b.i(i64::from(bh)) } else { b };
            return Some(with_flow(insn(word, name, b), flow, None));
        }
        150 if word & 0x03ff_f801 == 0 => insn(word, "isync", B::new()),
        18 if word & 0x03ff_f801 == 0 => {
            with_flow(insn(word, "rfid", B::new()), Flow::IndirectBranch, None)
        }
        50 if word & 0x03ff_f801 == 0 => {
            with_flow(insn(word, "rfi", B::new()), Flow::IndirectBranch, None)
        }
        274 if word & 0x03ff_f801 == 0 => {
            with_flow(insn(word, "hrfid", B::new()), Flow::IndirectBranch, None)
        }
        82 if word & 0x03ff_f801 == 0 => {
            with_flow(insn(word, "rfscv", B::new()), Flow::IndirectBranch, None)
        }
        xo if !w.rc() => {
            let name = match xo {
                33 => "crnor",
                129 => "crandc",
                193 => "crxor",
                225 => "crnand",
                257 => "crand",
                289 => "creqv",
                417 => "crorc",
                449 => "cror",
                _ => return None,
            };
            let same = ba == bb;
            let (name, b) = match name {
                "creqv" if same && bt == ba => ("crset", B::new().i(i64::from(bt))),
                "crxor" if same && bt == ba => ("crclr", B::new().i(i64::from(bt))),
                "cror" if same => ("crmove", B::new().i(i64::from(bt)).i(i64::from(ba))),
                "crnor" if same => ("crnot", B::new().i(i64::from(bt)).i(i64::from(ba))),
                _ => (
                    name,
                    B::new().i(i64::from(bt)).i(i64::from(ba)).i(i64::from(bb)),
                ),
            };
            insn(word, name, b)
        }
        _ => return None,
    };
    let _ = (address, wrap);
    Some(i)
}

fn rotate_word(w: W) -> Option<Insn> {
    let word = w.0;
    let rs = w.t();
    let ra = w.a();
    let sh = w.b();
    let mb = w.c();
    let me = ((word >> 1) & 31) as u8;
    let rc = w.rc();
    let i = match w.op() {
        20 => insn(
            word,
            "rlwimi",
            B::new()
                .r(ra)
                .r(rs)
                .i(i64::from(sh))
                .i(i64::from(mb))
                .i(i64::from(me)),
        ),
        21 => {
            if !rc && mb == 0 && me == 31 - sh {
                insn(word, "slwi", B::new().r(ra).r(rs).i(i64::from(sh)))
            } else if !rc && sh != 0 && mb == 32 - sh && me == 31 {
                insn(word, "srwi", B::new().r(ra).r(rs).i(i64::from(mb)))
            } else if mb == 0 && me == 31 {
                insn(word, "rotlwi", B::new().r(ra).r(rs).i(i64::from(sh)))
            } else if sh == 0 && me == 31 {
                insn(word, "clrlwi", B::new().r(ra).r(rs).i(i64::from(mb)))
            } else {
                insn(
                    word,
                    "rlwinm",
                    B::new()
                        .r(ra)
                        .r(rs)
                        .i(i64::from(sh))
                        .i(i64::from(mb))
                        .i(i64::from(me)),
                )
            }
        }
        _ => {
            if mb == 0 && me == 31 {
                insn(word, "rotlw", B::new().r(ra).r(rs).r(sh))
            } else {
                insn(
                    word,
                    "rlwnm",
                    B::new().r(ra).r(rs).r(sh).i(i64::from(mb)).i(i64::from(me)),
                )
            }
        }
    };
    Some(with_rc(i, rc))
}

fn rotate_double(w: W) -> Option<Insn> {
    let word = w.0;
    let rs = w.t();
    let ra = w.a();
    let sh = i64::from(w.b()) | (i64::from((word >> 1) & 1) << 5);
    let mb = i64::from((word >> 6) & 31) | (i64::from((word >> 5) & 1) << 5);
    let rc = w.rc();
    let b = || B::new().r(ra).r(rs);
    let i = match (word >> 2) & 7 {
        0 => {
            if mb == 0 {
                insn(word, "rotldi", b().i(sh))
            } else if sh == 0 {
                insn(word, "clrldi", b().i(mb))
            } else {
                insn(word, "rldicl", b().i(sh).i(mb))
            }
        }
        1 => {
            if !rc && mb == 63 - sh {
                insn(word, "sldi", b().i(sh))
            } else {
                insn(word, "rldicr", b().i(sh).i(mb))
            }
        }
        2 => insn(word, "rldic", b().i(sh).i(mb)),
        3 => insn(word, "rldimi", b().i(sh).i(mb)),
        4 => {
            let rb = w.b();
            match (word >> 1) & 1 {
                0 if mb == 0 => insn(word, "rotld", b().r(rb)),
                0 => insn(word, "rldcl", b().r(rb).i(mb)),
                _ => insn(word, "rldcr", b().r(rb).i(mb)),
            }
        }
        _ => return None,
    };
    Some(with_rc(i, rc))
}

fn op31(w: W) -> Option<Insn> {
    let word = w.0;
    let rt = w.t();
    let ra = w.a();
    let rb = w.b();
    let rc = w.rc();
    let xo = w.xo10();
    let x = |name| Some(insn(word, name, B::new().r(rt).ra0(ra).r(rb)));
    let logic = |name| Some(with_rc(insn(word, name, B::new().r(ra).r(rt).r(rb)), rc));
    let unary = |name| {
        if rb != 0 {
            None
        } else {
            Some(with_rc(insn(word, name, B::new().r(ra).r(rt)), rc))
        }
    };
    let vx = |name| {
        let t = 32 * (word & 1) as u8 + rt;
        Some(insn(word, name, B::new().vs(t).ra0(ra).r(rb)))
    };
    let vmx_mem = |name| {
        if rc {
            None
        } else {
            Some(insn(word, name, B::new().v(rt).ra0(ra).r(rb)))
        }
    };
    let float_mem = |name, update: bool| {
        if rc || (update && ra == 0) {
            None
        } else {
            Some(insn(word, name, B::new().f(rt).ra0(ra).r(rb)))
        }
    };
    if w.xo5() == 15 && !rc {
        // isel RT, RA|0, RB, BC.
        let bc = w.c();
        let b = B::new().r(rt).ra0(ra).r(rb);
        return Some(match bc {
            0 => insn(word, "isellt", b),
            1 => insn(word, "iselgt", b),
            2 => insn(word, "iseleq", b),
            _ => insn(word, "isel", b.i(i64::from(bc))),
        });
    }
    if (word >> 1) & 0xff == 170 {
        // addex RT, RA, RB, CY (Z23 form).
        let cy = i64::from((word >> 9) & 3);
        if rc {
            return None;
        }
        return Some(insn(word, "addex", B::new().r(rt).r(ra).r(rb).i(cy)));
    }
    match xo {
        722 | 754 | 658 | 690 => {
            // hashst / hashchk (and privileged p forms): RB, D(RA) with D
            // = -512 + 8 * (DX || D5).
            let name = match xo {
                722 => "hashst",
                754 => "hashchk",
                658 => "hashstp",
                _ => "hashchkp",
            };
            let d = (i64::from(word & 1) << 5 | i64::from(rt)) * 8 - 512;
            return Some(insn(word, name, B::new().r(rb).mem(d, ra)));
        }
        0 | 32 => {
            if word & (1 << 22) != 0 || rc {
                return None;
            }
            let wide = word & (1 << 21) != 0;
            let name = match (xo, wide) {
                (0, false) => "cmpw",
                (0, true) => "cmpd",
                (_, false) => "cmplw",
                _ => "cmpld",
            };
            let bf = w.bf();
            let b = if bf == 0 { B::new() } else { B::new().cr(bf) };
            return Some(insn(word, name, b.r(ra).r(rb)));
        }
        4 | 68 if !rc => {
            if xo == 4 && word == 0x7fe0_0008 {
                return Some(with_flow(insn(word, "trap", B::new()), Flow::Trap, None));
            }
            let (name, implied) = trap_name(xo == 68, false, rt);
            let b = if implied {
                B::new()
            } else {
                B::new().i(i64::from(rt))
            };
            return Some(with_flow(
                insn(word, name, b.r(ra).r(rb)),
                trap_flow(rt),
                None,
            ));
        }
        6 => return vmx_mem("lvsl"),
        38 => return vmx_mem("lvsr"),
        7 => return vmx_mem("lvebx"),
        39 => return vmx_mem("lvehx"),
        71 => return vmx_mem("lvewx"),
        103 => return vmx_mem("lvx"),
        359 => return vmx_mem("lvxl"),
        135 => return vmx_mem("stvebx"),
        167 => return vmx_mem("stvehx"),
        199 => return vmx_mem("stvewx"),
        231 => return vmx_mem("stvx"),
        487 => return vmx_mem("stvxl"),
        19 => {
            if rc || word & (1 << 11) != 0 {
                return None;
            }
            let mask = ((word >> 12) & 255) as i64;
            return Some(if word & (1 << 20) == 0 {
                if mask != 0 {
                    return None;
                }
                insn(word, "mfcr", B::new().r(rt))
            } else {
                insn(word, "mfocrf", B::new().r(rt).i(mask))
            });
        }
        144 => {
            if rc || word & (1 << 11) != 0 {
                return None;
            }
            let mask = ((word >> 12) & 255) as i64;
            return Some(if word & (1 << 20) == 0 {
                if mask == 255 {
                    insn(word, "mtcr", B::new().r(rt))
                } else {
                    insn(word, "mtcrf", B::new().i(mask).r(rt))
                }
            } else {
                insn(word, "mtocrf", B::new().i(mask).r(rt))
            });
        }
        20 | 84 | 52 | 116 | 276 => {
            let name = match xo {
                20 => "lwarx",
                84 => "ldarx",
                52 => "lbarx",
                116 => "lharx",
                _ => "lqarx",
            };
            let b = B::new().r(rt).ra0(ra).r(rb);
            let b = if rc { b.i(1) } else { b };
            return Some(insn(word, name, b));
        }
        150 | 214 | 694 | 726 | 182 => {
            if !rc {
                return None;
            }
            let name = match xo {
                150 => "stwcx.",
                214 => "stdcx.",
                694 => "stbcx.",
                726 => "sthcx.",
                _ => "stqcx.",
            };
            return Some(insn(word, name, B::new().r(rt).ra0(ra).r(rb)));
        }
        24 => return logic("slw"),
        27 => return logic("sld"),
        28 => return logic("and"),
        60 => return logic("andc"),
        124 if rt == rb => return Some(with_rc(insn(word, "not", B::new().r(ra).r(rt)), rc)),
        124 => return logic("nor"),
        284 => return logic("eqv"),
        316 => return logic("xor"),
        412 => return logic("orc"),
        444 if rt == rb => return Some(with_rc(insn(word, "mr", B::new().r(ra).r(rt)), rc)),
        444 => return logic("or"),
        476 => return logic("nand"),
        536 => return logic("srw"),
        539 => return logic("srd"),
        792 => return logic("sraw"),
        794 => return logic("srad"),
        508 if !rc => return logic("cmpb"),
        26 => return unary("cntlzw"),
        58 => return unary("cntlzd"),
        538 => return unary("cnttzw"),
        570 => return unary("cnttzd"),
        922 => return unary("extsh"),
        954 => return unary("extsb"),
        986 => return unary("extsw"),
        122 if !rc => return unary("popcntb"),
        378 if !rc => return unary("popcntw"),
        506 if !rc => return unary("popcntd"),
        154 if !rc => return unary("prtyw"),
        186 if !rc => return unary("prtyd"),
        155 if !rc => return unary("brw"),
        187 if !rc => return unary("brd"),
        219 if !rc => return unary("brh"),
        824 => {
            return Some(with_rc(
                insn(word, "srawi", B::new().r(ra).r(rt).i(i64::from(rb))),
                rc,
            ));
        }
        826 | 827 => {
            let sh = i64::from(rb) | (i64::from(xo & 1) << 5);
            return Some(with_rc(insn(word, "sradi", B::new().r(ra).r(rt).i(sh)), rc));
        }
        890 | 891 => {
            let sh = i64::from(rb) | (i64::from(xo & 1) << 5);
            return Some(with_rc(
                insn(word, "extswsli", B::new().r(ra).r(rt).i(sh)),
                rc,
            ));
        }
        339 | 467 if !rc => {
            let spr = (u32::from(rb) << 5) | u32::from(ra);
            let get = xo == 339;
            let name = match (spr, get) {
                (1, true) => "mfxer",
                (8, true) => "mflr",
                (9, true) => "mfctr",
                (1, false) => "mtxer",
                (8, false) => "mtlr",
                (9, false) => "mtctr",
                (26, true) => "mfsrr0",
                (27, true) => "mfsrr1",
                (26, false) => "mtsrr0",
                (27, false) => "mtsrr1",
                (_, true) => {
                    return Some(insn(word, "mfspr", B::new().r(rt).i(i64::from(spr))));
                }
                (_, false) => {
                    return Some(insn(word, "mtspr", B::new().i(i64::from(spr)).r(rt)));
                }
            };
            return Some(insn(word, name, B::new().r(rt)));
        }
        371 if !rc => {
            let spr = (u32::from(rb) << 5) | u32::from(ra);
            return Some(match spr {
                268 => insn(word, "mftb", B::new().r(rt)),
                269 => insn(word, "mftbu", B::new().r(rt)),
                _ => return None,
            });
        }
        83 if !rc && ra == 0 && rb == 0 => return Some(insn(word, "mfmsr", B::new().r(rt))),
        146 if !rc => {
            let l = (word >> 16) & 1;
            let b = B::new().r(rt);
            return Some(insn(word, "mtmsr", if l != 0 { b.i(1) } else { b }));
        }
        178 if !rc => {
            let l = (word >> 16) & 1;
            let b = B::new().r(rt);
            return Some(insn(word, "mtmsrd", if l != 0 { b.i(1) } else { b }));
        }
        86 | 54 | 1014 | 982 | 470 | 758 if !rc => {
            let name = match xo {
                86 => {
                    let l = rt & 7;
                    if rt & !7 != 0 {
                        return None;
                    }
                    let b = B::new().ra0(ra).r(rb);
                    return Some(match l {
                        0 => insn(word, "dcbf", b),
                        1 => insn(word, "dcbfl", b),
                        3 => insn(word, "dcbflp", b),
                        _ => insn(word, "dcbf", b.i(i64::from(l))),
                    });
                }
                54 => "dcbst",
                1014 => "dcbz",
                982 => "icbi",
                470 => "dcbi",
                _ => "dcba",
            };
            if rt != 0 {
                return None;
            }
            return Some(insn(word, name, B::new().ra0(ra).r(rb)));
        }
        278 | 246 if !rc => {
            let name = if xo == 278 { "dcbt" } else { "dcbtst" };
            let b = B::new().ra0(ra).r(rb);
            return Some(insn(
                word,
                name,
                if rt == 0 { b } else { b.i(i64::from(rt)) },
            ));
        }
        598 if !rc => {
            let l = (word >> 21) & 3;
            if word & 0x0390_f800 != 0 {
                return None;
            }
            return Some(match l {
                0 => insn(word, "sync", B::new()),
                1 => insn(word, "lwsync", B::new()),
                2 => insn(word, "ptesync", B::new()),
                _ => return None,
            });
        }
        854 if !rc && word & 0x03ff_f800 == 0 => return Some(insn(word, "eieio", B::new())),
        854 if !rc && word & 0x001f_f800 == 0 => {
            return Some(insn(word, "mbar", B::new().i(i64::from(rt))));
        }
        30 if !rc && word & 0x0390_f800 == 0 => {
            let wc = (word >> 21) & 3;
            return Some(insn(
                word,
                "wait",
                if wc == 0 {
                    B::new()
                } else {
                    B::new().i(i64::from(wc))
                },
            ));
        }
        21 | 23 | 53 | 55 | 87 | 119 | 149 | 151 | 181 | 183 | 215 | 247 | 279 | 311 | 341
        | 343 | 373 | 375 | 407 | 439
            if !rc =>
        {
            let (name, update, load) = match xo {
                21 => ("ldx", false, true),
                23 => ("lwzx", false, true),
                53 => ("ldux", true, true),
                55 => ("lwzux", true, true),
                87 => ("lbzx", false, true),
                119 => ("lbzux", true, true),
                149 => ("stdx", false, false),
                151 => ("stwx", false, false),
                181 => ("stdux", true, false),
                183 => ("stwux", true, false),
                215 => ("stbx", false, false),
                247 => ("stbux", true, false),
                279 => ("lhzx", false, true),
                311 => ("lhzux", true, true),
                341 => ("lwax", false, true),
                343 => ("lhax", false, true),
                373 => ("lwaux", true, true),
                375 => ("lhaux", true, true),
                407 => ("sthx", false, false),
                _ => ("sthux", true, false),
            };
            if update && (ra == 0 || (load && ra == rt)) {
                return None;
            }
            return x(name);
        }
        534 if !rc => return x("lwbrx"),
        662 if !rc => return x("stwbrx"),
        790 if !rc => return x("lhbrx"),
        918 if !rc => return x("sthbrx"),
        532 if !rc => return x("ldbrx"),
        660 if !rc => return x("stdbrx"),
        533 if !rc => return x("lswx"),
        661 if !rc => return x("stswx"),
        597 | 725 if !rc => {
            let name = if xo == 597 { "lswi" } else { "stswi" };
            return Some(insn(word, name, B::new().r(rt).ra0(ra).i(i64::from(rb))));
        }
        535 => return float_mem("lfsx", false),
        567 => return float_mem("lfsux", true),
        599 => return float_mem("lfdx", false),
        631 => return float_mem("lfdux", true),
        663 => return float_mem("stfsx", false),
        695 => return float_mem("stfsux", true),
        727 => return float_mem("stfdx", false),
        759 => return float_mem("stfdux", true),
        983 => return float_mem("stfiwx", false),
        855 => return float_mem("lfiwax", false),
        887 => return float_mem("lfiwzx", false),
        12 => return vx("lxsiwzx"),
        76 => return vx("lxsiwax"),
        140 => return vx("stxsiwx"),
        524 => return vx("lxsspx"),
        588 => return vx("lxsdx"),
        652 => return vx("stxsspx"),
        716 => return vx("stxsdx"),
        780 => return vx("lxvw4x"),
        812 => return vx("lxvh8x"),
        844 => return vx("lxvd2x"),
        876 => return vx("lxvb16x"),
        908 => return vx("stxvw4x"),
        940 => return vx("stxvh8x"),
        972 => return vx("stxvd2x"),
        1004 => return vx("stxvb16x"),
        332 => return vx("lxvdsx"),
        268 => return vx("lxvx"),
        396 => return vx("stxvx"),
        364 => return vx("lxvwsx"),
        781 => return vx("lxsibzx"),
        813 => return vx("lxsihzx"),
        909 => return vx("stxsibx"),
        941 => return vx("stxsihx"),
        269 => return vx("lxvl"),
        301 => return vx("lxvll"),
        397 => return vx("stxvl"),
        429 => return vx("stxvll"),
        13 => return vx("lxvrbx"),
        45 => return vx("lxvrhx"),
        77 => return vx("lxvrwx"),
        109 => return vx("lxvrdx"),
        141 => return vx("stxvrbx"),
        173 => return vx("stxvrhx"),
        205 => return vx("stxvrwx"),
        237 => return vx("stxvrdx"),
        51 | 115 | 307 => {
            // mfvsrd / mfvsrwz / mfvsrld RA, XS.
            if rb != 0 {
                return None;
            }
            let s = 32 * (word & 1) as u8 + rt;
            let name = match (xo, s < 32) {
                (51, true) => "mffprd",
                (51, false) => "mfvsrd",
                (115, true) => "mffprwz",
                (115, false) => "mfvsrwz",
                _ => "mfvsrld",
            };
            let b = B::new().r(ra);
            return Some(insn(
                word,
                name,
                if s < 32 && xo != 307 { b.f(s) } else { b.vs(s) },
            ));
        }
        179 | 211 | 243 | 403 => {
            if rb != 0 {
                return None;
            }
            let t = 32 * (word & 1) as u8 + rt;
            let name = match (xo, t < 32) {
                (179, true) => "mtfprd",
                (179, false) => "mtvsrd",
                (211, true) => "mtfprwa",
                (211, false) => "mtvsrwa",
                (243, true) => "mtfprwz",
                (243, false) => "mtvsrwz",
                _ => "mtvsrws",
            };
            let b = if t < 32 && xo != 403 {
                B::new().f(t)
            } else {
                B::new().vs(t)
            };
            return Some(insn(word, name, b.r(ra)));
        }
        435 => {
            let t = 32 * (word & 1) as u8 + rt;
            return Some(insn(word, "mtvsrdd", B::new().vs(t).ra0(ra).r(rb)));
        }
        576 if !rc && word & 0x007f_f800 == 0 => {
            return Some(insn(word, "mcrxrx", B::new().cr(w.bf())));
        }
        128 if !rc && word & 0x0003_f800 == 0 => {
            return Some(insn(
                word,
                "setb",
                B::new().r(rt).cr(((word >> 18) & 7) as u8),
            ));
        }
        384 | 416 | 448 | 480 if !rc && rb == 0 => {
            let name = match xo {
                384 => "setbc",
                416 => "setbcr",
                448 => "setnbc",
                _ => "setnbcr",
            };
            return Some(insn(word, name, B::new().r(rt).i(i64::from(ra))));
        }
        265 | 267 | 777 | 779 if !rc => {
            let name = match xo {
                265 => "modud",
                267 => "moduw",
                777 => "modsd",
                _ => "modsw",
            };
            return Some(insn(word, name, B::new().r(rt).r(ra).r(rb)));
        }
        755 if !rc && word & 0x001c_f800 == 0 => {
            return Some(insn(
                word,
                "darn",
                B::new().r(rt).i(i64::from((word >> 16) & 3)),
            ));
        }
        _ => {}
    }
    // XO-form arithmetic: OE at bit 21 (LSB 10), XO at bits 22-30.
    let oe = w.oe();
    let (name, kind) = match w.xo9() {
        8 => ("subfc", 0),
        9 => ("mulhdu", 2),
        10 => ("addc", 0),
        11 => ("mulhwu", 2),
        40 => ("subf", 0),
        73 => ("mulhd", 2),
        75 => ("mulhw", 2),
        104 => ("neg", 1),
        136 => ("subfe", 0),
        138 => ("adde", 0),
        200 => ("subfze", 1),
        202 => ("addze", 1),
        232 => ("subfme", 1),
        233 => ("mulld", 0),
        234 => ("addme", 1),
        235 => ("mullw", 0),
        266 => ("add", 0),
        393 => ("divdeu", 0),
        395 => ("divweu", 0),
        425 => ("divde", 0),
        427 => ("divwe", 0),
        457 => ("divdu", 0),
        459 => ("divwu", 0),
        489 => ("divd", 0),
        491 => ("divw", 0),
        _ => return None,
    };
    if kind == 2 && oe {
        return None; // mulh* have no OE form.
    }
    if kind == 1 && rb != 0 {
        return None;
    }
    let (name, b) = match (name, kind) {
        ("subf", _) => ("sub", B::new().r(rt).r(rb).r(ra)),
        ("subfc", _) => ("subc", B::new().r(rt).r(rb).r(ra)),
        (_, 1) => (name, B::new().r(rt).r(ra)),
        _ => (name, B::new().r(rt).r(ra).r(rb)),
    };
    let mut i = with_rc(insn(word, name, b), rc);
    i.oe = oe;
    Some(i)
}

fn fp(w: W, single: bool) -> Option<Insn> {
    let word = w.0;
    let t = w.t();
    let a = w.a();
    let b = w.b();
    let c = w.c();
    let rc = w.rc();
    // A-form: XO in bits 26-30.
    let a_form = match (w.xo5(), single) {
        (18, _) => Some(("fdiv", 'b')),
        (20, _) => Some(("fsub", 'b')),
        (21, _) => Some(("fadd", 'b')),
        (22, _) => Some(("fsqrt", 'u')),
        (23, false) => Some(("fsel", 'm')),
        (24, _) => Some(("fre", 'u')),
        (25, _) => Some(("fmul", 'c')),
        (26, _) => Some(("frsqrte", 'u')),
        (28, _) => Some(("fmsub", 'm')),
        (29, _) => Some(("fmadd", 'm')),
        (30, _) => Some(("fnmsub", 'm')),
        (31, _) => Some(("fnmadd", 'm')),
        _ => None,
    };
    if let Some((base, form)) = a_form {
        let name: &'static str = if single {
            match base {
                "fdiv" => "fdivs",
                "fsub" => "fsubs",
                "fadd" => "fadds",
                "fsqrt" => "fsqrts",
                "fre" => "fres",
                "fmul" => "fmuls",
                "frsqrte" => "frsqrtes",
                "fmsub" => "fmsubs",
                "fmadd" => "fmadds",
                "fnmsub" => "fnmsubs",
                _ => "fnmadds",
            }
        } else {
            base
        };
        let i = match form {
            'b' if c == 0 => insn(word, name, B::new().f(t).f(a).f(b)),
            'c' if b == 0 => insn(word, name, B::new().f(t).f(a).f(c)),
            'u' if a == 0 && c == 0 => insn(word, name, B::new().f(t).f(b)),
            'm' => insn(word, name, B::new().f(t).f(a).f(c).f(b)),
            _ => return None,
        };
        return Some(with_rc(i, rc));
    }
    let xo = w.xo10();
    let unary = |name| {
        if a != 0 {
            None
        } else {
            Some(with_rc(insn(word, name, B::new().f(t).f(b)), rc))
        }
    };
    if single {
        return match xo {
            846 => unary("fcfids"),
            974 => unary("fcfidus"),
            _ => None,
        };
    }
    match xo {
        0 | 32 | 128 => {
            if word & 0x0060_0001 != 0 {
                return None;
            }
            let name = match xo {
                0 => "fcmpu",
                32 => "fcmpo",
                _ => "ftdiv",
            };
            Some(insn(word, name, B::new().cr(w.bf()).f(a).f(b)))
        }
        160 if word & 0x007f_0001 == 0 => Some(insn(word, "ftsqrt", B::new().cr(w.bf()).f(b))),
        12 => unary("frsp"),
        14 => unary("fctiw"),
        15 => unary("fctiwz"),
        142 => unary("fctiwu"),
        143 => unary("fctiwuz"),
        814 => unary("fctid"),
        815 => unary("fctidz"),
        942 => unary("fctidu"),
        943 => unary("fctiduz"),
        846 => unary("fcfid"),
        974 => unary("fcfidu"),
        40 => unary("fneg"),
        72 => unary("fmr"),
        136 => unary("fnabs"),
        264 => unary("fabs"),
        392 => unary("frin"),
        424 => unary("friz"),
        456 => unary("frip"),
        488 => unary("frim"),
        8 => Some(with_rc(insn(word, "fcpsgn", B::new().f(t).f(a).f(b)), rc)),
        583 => {
            let sel = a;
            match (sel, b) {
                (0, 0) => Some(with_rc(insn(word, "mffs", B::new().f(t)), rc)),
                (1, 0) if !rc => Some(insn(word, "mffsce", B::new().f(t))),
                (20, _) if !rc => Some(insn(word, "mffscdrn", B::new().f(t).f(b))),
                (22, _) if !rc => Some(insn(word, "mffscrn", B::new().f(t).f(b))),
                (24, 0) if !rc => Some(insn(word, "mffsl", B::new().f(t))),
                _ => None,
            }
        }
        711 => {
            let flm = i64::from((word >> 17) & 255);
            let l = (word >> 25) & 1;
            let wbit = (word >> 16) & 1;
            let i = if l == 0 && wbit == 0 {
                insn(word, "mtfsf", B::new().i(flm).f(b))
            } else {
                insn(
                    word,
                    "mtfsf",
                    B::new().i(flm).f(b).i(i64::from(l)).i(i64::from(wbit)),
                )
            };
            Some(with_rc(i, rc))
        }
        70 | 38 if a == 0 && b == 0 => {
            let name = if xo == 70 { "mtfsb0" } else { "mtfsb1" };
            Some(with_rc(insn(word, name, B::new().i(i64::from(t))), rc))
        }
        134 => {
            let u = i64::from((word >> 12) & 15);
            let wbit = (word >> 16) & 1;
            if word & 0x007e_0800 != 0 {
                return None;
            }
            let b = B::new().cr(w.bf()).i(u);
            Some(with_rc(
                insn(word, "mtfsfi", if wbit == 0 { b } else { b.i(1) }),
                rc,
            ))
        }
        64 if word & 0x0063_f801 == 0 => Some(insn(
            word,
            "mcrfs",
            B::new().cr(w.bf()).cr(((word >> 18) & 7) as u8),
        )),
        _ => None,
    }
}

/// VMX (opcode 4) instructions, and the integer multiply-add VA forms.
/// Decode PowerPC 750CL/Broadway/Espresso quantized paired-single load/store
/// forms (`psq_l`, `psq_lu`, `psq_st`, `psq_stu`).
fn paired_single_mem(w: W, name: &'static str, update: bool) -> Option<Insn> {
    let rt = w.t();
    let ra = w.a();
    if update && (ra == 0 || (name == "psq_lu" && ra == rt)) {
        return None;
    }
    let w_flag = i64::from((w.0 >> 15) & 1);
    let i_gqr = i64::from((w.0 >> 12) & 7);
    let disp = sext(u64::from(w.0 & 0x0fff), 12);
    Some(insn(
        w.0,
        name,
        B::new().f(rt).mem(disp, ra).i(w_flag).i(i_gqr),
    ))
}

/// Decode PowerPC 750CL/Broadway/Espresso paired-single opcode-4 forms.
fn paired_single_op4(w: W) -> Option<Insn> {
    let (rt, ra, rb, fc) = (w.t(), w.a(), w.b(), w.c());
    let rc = w.rc();
    let xo5 = w.xo5();
    let xo6 = (w.0 >> 1) & 0x3f;
    let xo10 = w.xo10();
    let w_flag = i64::from((w.0 >> 10) & 1);
    let i_gqr = i64::from((w.0 >> 7) & 7);

    let a_form = match xo5 {
        10 => Some(("ps_sum0", B::new().f(rt).f(ra).f(fc).f(rb))),
        11 => Some(("ps_sum1", B::new().f(rt).f(ra).f(fc).f(rb))),
        12 if rb == 0 => Some(("ps_muls0", B::new().f(rt).f(ra).f(fc))),
        13 if rb == 0 => Some(("ps_muls1", B::new().f(rt).f(ra).f(fc))),
        14 => Some(("ps_madds0", B::new().f(rt).f(ra).f(fc).f(rb))),
        15 => Some(("ps_madds1", B::new().f(rt).f(ra).f(fc).f(rb))),
        18 if fc == 0 => Some(("ps_div", B::new().f(rt).f(ra).f(rb))),
        20 if fc == 0 => Some(("ps_sub", B::new().f(rt).f(ra).f(rb))),
        21 if fc == 0 => Some(("ps_add", B::new().f(rt).f(ra).f(rb))),
        23 => Some(("ps_sel", B::new().f(rt).f(ra).f(fc).f(rb))),
        24 if ra == 0 && fc == 0 => Some(("ps_res", B::new().f(rt).f(rb))),
        25 if rb == 0 => Some(("ps_mul", B::new().f(rt).f(ra).f(fc))),
        26 if ra == 0 && fc == 0 => Some(("ps_rsqrte", B::new().f(rt).f(rb))),
        28 => Some(("ps_msub", B::new().f(rt).f(ra).f(fc).f(rb))),
        29 => Some(("ps_madd", B::new().f(rt).f(ra).f(fc).f(rb))),
        30 => Some(("ps_nmsub", B::new().f(rt).f(ra).f(fc).f(rb))),
        31 => Some(("ps_nmadd", B::new().f(rt).f(ra).f(fc).f(rb))),
        _ => None,
    };
    if let Some((name, b)) = a_form {
        return Some(with_rc(insn(w.0, name, b), rc));
    }

    match xo6 {
        6 if !rc => {
            return Some(insn(
                w.0,
                "psq_lx",
                B::new().f(rt).ra0(ra).r(rb).i(w_flag).i(i_gqr),
            ));
        }
        7 if !rc => {
            return Some(insn(
                w.0,
                "psq_stx",
                B::new().f(rt).ra0(ra).r(rb).i(w_flag).i(i_gqr),
            ));
        }
        38 if !rc && ra != 0 && ra != rt => {
            return Some(insn(
                w.0,
                "psq_lux",
                B::new().f(rt).r(ra).r(rb).i(w_flag).i(i_gqr),
            ));
        }
        39 if !rc && ra != 0 => {
            return Some(insn(
                w.0,
                "psq_stux",
                B::new().f(rt).r(ra).r(rb).i(w_flag).i(i_gqr),
            ));
        }
        _ => {}
    }

    Some(match xo10 {
        0 if (w.0 & 0x0060_0001) == 0 => insn(w.0, "ps_cmpu0", B::new().cr(w.bf()).f(ra).f(rb)),
        32 if (w.0 & 0x0060_0001) == 0 => insn(w.0, "ps_cmpo0", B::new().cr(w.bf()).f(ra).f(rb)),
        40 if ra == 0 => with_rc(insn(w.0, "ps_neg", B::new().f(rt).f(rb)), rc),
        64 if (w.0 & 0x0060_0001) == 0 => insn(w.0, "ps_cmpu1", B::new().cr(w.bf()).f(ra).f(rb)),
        72 if ra == 0 => with_rc(insn(w.0, "ps_mr", B::new().f(rt).f(rb)), rc),
        96 if (w.0 & 0x0060_0001) == 0 => insn(w.0, "ps_cmpo1", B::new().cr(w.bf()).f(ra).f(rb)),
        136 if ra == 0 => with_rc(insn(w.0, "ps_nabs", B::new().f(rt).f(rb)), rc),
        264 if ra == 0 => with_rc(insn(w.0, "ps_abs", B::new().f(rt).f(rb)), rc),
        528 => with_rc(insn(w.0, "ps_merge00", B::new().f(rt).f(ra).f(rb)), rc),
        560 => with_rc(insn(w.0, "ps_merge01", B::new().f(rt).f(ra).f(rb)), rc),
        592 => with_rc(insn(w.0, "ps_merge10", B::new().f(rt).f(ra).f(rb)), rc),
        624 => with_rc(insn(w.0, "ps_merge11", B::new().f(rt).f(ra).f(rb)), rc),
        1014 if rt == 0 && !rc => insn(w.0, "dcbz_l", B::new().ra0(ra).r(rb)),
        _ => return None,
    })
}

fn vmx(w: W) -> Option<Insn> {
    let word = w.0;
    let t = w.t();
    let a = w.a();
    let b = w.b();
    let c = w.c();
    let xo6 = word & 0x3f;
    if xo6 >= 32 {
        let three = |name| Some(insn(word, name, B::new().v(t).v(a).v(b).v(c)));
        return match xo6 {
            32 => three("vmhaddshs"),
            33 => three("vmhraddshs"),
            34 => three("vmladduhm"),
            35 => three("vmsumudm"),
            36 => three("vmsumubm"),
            37 => three("vmsummbm"),
            38 => three("vmsumuhm"),
            39 => three("vmsumuhs"),
            40 => three("vmsumshm"),
            41 => three("vmsumshs"),
            42 => three("vsel"),
            43 => three("vperm"),
            44 if c & 16 == 0 => Some(insn(
                word,
                "vsldoi",
                B::new().v(t).v(a).v(b).i(i64::from(c & 15)),
            )),
            45 => three("vpermxor"),
            46 => Some(insn(word, "vmaddfp", B::new().v(t).v(a).v(c).v(b))),
            47 => Some(insn(word, "vnmsubfp", B::new().v(t).v(a).v(c).v(b))),
            48 | 49 | 51 => {
                let name = match xo6 {
                    48 => "maddhd",
                    49 => "maddhdu",
                    _ => "maddld",
                };
                Some(insn(word, name, B::new().r(t).r(a).r(b).r(c)))
            }
            59 => three("vpermr"),
            60 => three("vaddeuqm"),
            61 => three("vaddecuq"),
            62 => three("vsubeuqm"),
            63 => three("vsubecuq"),
            _ => None,
        };
    }
    let xo10 = word & 0x3ff;
    let rc = word & (1 << 10) != 0;
    let compare = match xo10 {
        6 => Some("vcmpequb"),
        70 => Some("vcmpequh"),
        134 => Some("vcmpequw"),
        199 => Some("vcmpequd"),
        455 => Some("vcmpequq"),
        7 => Some("vcmpneb"),
        71 => Some("vcmpneh"),
        135 => Some("vcmpnew"),
        263 => Some("vcmpnezb"),
        327 => Some("vcmpnezh"),
        391 => Some("vcmpnezw"),
        518 => Some("vcmpgtub"),
        582 => Some("vcmpgtuh"),
        646 => Some("vcmpgtuw"),
        711 => Some("vcmpgtud"),
        647 => Some("vcmpgtuq"),
        774 => Some("vcmpgtsb"),
        838 => Some("vcmpgtsh"),
        902 => Some("vcmpgtsw"),
        967 => Some("vcmpgtsd"),
        903 => Some("vcmpgtsq"),
        198 => Some("vcmpeqfp"),
        454 => Some("vcmpgefp"),
        710 => Some("vcmpgtfp"),
        966 => Some("vcmpbfp"),
        _ => None,
    };
    if let Some(name) = compare {
        return Some(with_rc(insn(word, name, B::new().v(t).v(a).v(b)), rc));
    }
    let xo = word & 0x7ff;
    let three = |name| Some(insn(word, name, B::new().v(t).v(a).v(b)));
    let two = |name| {
        if a != 0 {
            None
        } else {
            Some(insn(word, name, B::new().v(t).v(b)))
        }
    };
    let splat = |name, bits: u8| {
        if a >> bits != 0 {
            None
        } else {
            Some(insn(word, name, B::new().v(t).v(b).i(i64::from(a))))
        }
    };
    let splat_imm = |name| {
        if b != 0 {
            None
        } else {
            Some(insn(word, name, B::new().v(t).i(sext(u64::from(a), 5))))
        }
    };
    let convert = |name| Some(insn(word, name, B::new().v(t).v(b).i(i64::from(a))));
    match xo {
        0 => three("vaddubm"),
        64 => three("vadduhm"),
        128 => three("vadduwm"),
        192 => three("vaddudm"),
        256 => three("vadduqm"),
        320 => three("vaddcuq"),
        384 => three("vaddcuw"),
        512 => three("vaddubs"),
        576 => three("vadduhs"),
        640 => three("vadduws"),
        768 => three("vaddsbs"),
        832 => three("vaddshs"),
        896 => three("vaddsws"),
        1024 => three("vsububm"),
        1088 => three("vsubuhm"),
        1152 => three("vsubuwm"),
        1216 => three("vsubudm"),
        1280 => three("vsubuqm"),
        1344 => three("vsubcuq"),
        1408 => three("vsubcuw"),
        1536 => three("vsububs"),
        1600 => three("vsubuhs"),
        1664 => three("vsubuws"),
        1792 => three("vsubsbs"),
        1856 => three("vsubshs"),
        1920 => three("vsubsws"),
        2 => three("vmaxub"),
        66 => three("vmaxuh"),
        130 => three("vmaxuw"),
        194 => three("vmaxud"),
        258 => three("vmaxsb"),
        322 => three("vmaxsh"),
        386 => three("vmaxsw"),
        450 => three("vmaxsd"),
        514 => three("vminub"),
        578 => three("vminuh"),
        642 => three("vminuw"),
        706 => three("vminud"),
        770 => three("vminsb"),
        834 => three("vminsh"),
        898 => three("vminsw"),
        962 => three("vminsd"),
        1026 => three("vavgub"),
        1090 => three("vavguh"),
        1154 => three("vavguw"),
        1282 => three("vavgsb"),
        1346 => three("vavgsh"),
        1410 => three("vavgsw"),
        1027 => three("vabsdub"),
        1091 => three("vabsduh"),
        1155 => three("vabsduw"),
        4 => three("vrlb"),
        68 => three("vrlh"),
        132 => three("vrlw"),
        196 => three("vrld"),
        260 => three("vslb"),
        324 => three("vslh"),
        388 => three("vslw"),
        1476 => three("vsld"),
        452 => three("vsl"),
        516 => three("vsrb"),
        580 => three("vsrh"),
        644 => three("vsrw"),
        1732 => three("vsrd"),
        708 => three("vsr"),
        772 => three("vsrab"),
        836 => three("vsrah"),
        900 => three("vsraw"),
        964 => three("vsrad"),
        1028 => three("vand"),
        1092 => three("vandc"),
        1156 if a == b => Some(insn(word, "vmr", B::new().v(t).v(a))),
        1156 => three("vor"),
        1220 => three("vxor"),
        1284 if a == b => Some(insn(word, "vnot", B::new().v(t).v(a))),
        1284 => three("vnor"),
        1348 => three("vorc"),
        1412 => three("vnand"),
        1668 => three("veqv"),
        1036 => three("vslo"),
        1100 => three("vsro"),
        12 => three("vmrghb"),
        76 => three("vmrghh"),
        140 => three("vmrghw"),
        268 => three("vmrglb"),
        332 => three("vmrglh"),
        396 => three("vmrglw"),
        1932 => three("vmrgew"),
        1676 => three("vmrgow"),
        524 => splat("vspltb", 4),
        588 => splat("vsplth", 3),
        652 => splat("vspltw", 2),
        780 => splat_imm("vspltisb"),
        844 => splat_imm("vspltish"),
        908 => splat_imm("vspltisw"),
        14 => three("vpkuhum"),
        78 => three("vpkuwum"),
        1102 => three("vpkudum"),
        142 => three("vpkuhus"),
        206 => three("vpkuwus"),
        1230 => three("vpkudus"),
        270 => three("vpkshus"),
        334 => three("vpkswus"),
        1358 => three("vpksdus"),
        398 => three("vpkshss"),
        462 => three("vpkswss"),
        1486 => three("vpksdss"),
        526 => two("vupkhsb"),
        590 => two("vupkhsh"),
        654 => two("vupklsb"),
        718 => two("vupklsh"),
        1614 => two("vupkhsw"),
        1742 => two("vupklsw"),
        8 => three("vmuloub"),
        72 => three("vmulouh"),
        136 => three("vmulouw"),
        264 => three("vmulosb"),
        328 => three("vmulosh"),
        392 => three("vmulosw"),
        520 => three("vmuleub"),
        584 => three("vmuleuh"),
        648 => three("vmuleuw"),
        776 => three("vmulesb"),
        840 => three("vmulesh"),
        904 => three("vmulesw"),
        137 => three("vmuluwm"),
        457 => three("vmulld"),
        1544 => three("vsum4ubs"),
        1800 => three("vsum4sbs"),
        1608 => three("vsum4shs"),
        1672 => three("vsum2sws"),
        1928 => three("vsumsws"),
        10 => three("vaddfp"),
        74 => three("vsubfp"),
        1034 => three("vmaxfp"),
        1098 => three("vminfp"),
        266 => two("vrefp"),
        330 => two("vrsqrtefp"),
        394 => two("vexptefp"),
        458 => two("vlogefp"),
        522 => two("vrfin"),
        586 => two("vrfiz"),
        650 => two("vrfip"),
        714 => two("vrfim"),
        778 => convert("vcfux"),
        842 => convert("vcfsx"),
        906 => convert("vctuxs"),
        970 => convert("vctsxs"),
        1794 => two("vclzb"),
        1858 => two("vclzh"),
        1922 => two("vclzw"),
        1986 => two("vclzd"),
        1795 => two("vpopcntb"),
        1859 => two("vpopcnth"),
        1923 => two("vpopcntw"),
        1987 => two("vpopcntd"),
        1032 => three("vpmsumb"),
        1096 => three("vpmsumh"),
        1160 => three("vpmsumw"),
        1224 => three("vpmsumd"),
        1356 => three("vbpermq"),
        1484 => three("vbpermd"),
        1292 => two("vgbbd"),
        1288 => three("vcipher"),
        1289 => three("vcipherlast"),
        1352 => three("vncipher"),
        1353 => three("vncipherlast"),
        1480 if b == 0 => Some(insn(word, "vsbox", B::new().v(t).v(a))),
        1666 | 1730 => {
            let name = if xo == 1666 {
                "vshasigmaw"
            } else {
                "vshasigmad"
            };
            Some(insn(
                word,
                name,
                B::new().v(t).v(a).i(i64::from(b >> 4)).i(i64::from(b & 15)),
            ))
        }
        1540 if a == 0 && b == 0 => Some(insn(word, "mfvscr", B::new().v(t))),
        1604 if t == 0 && a == 0 => Some(insn(word, "mtvscr", B::new().v(b))),
        _ => None,
    }
}

/// VSX (opcode 60) instructions.
fn vsx(w: W) -> Option<Insn> {
    let word = w.0;
    let tx = (word & 1) as u8;
    let bx = ((word >> 1) & 1) as u8;
    let ax = ((word >> 2) & 1) as u8;
    let t = 32 * tx + w.t();
    let a = 32 * ax + w.a();
    let b = 32 * bx + w.b();
    // XX4: xxsel.
    if (word >> 4) & 3 == 3 {
        let c = 32 * ((word >> 3) & 1) as u8 + w.c();
        return Some(insn(word, "xxsel", B::new().vs(t).vs(a).vs(b).vs(c)));
    }
    let xo8 = (word >> 3) & 0xff;
    let three = |name| Some(insn(word, name, B::new().vs(t).vs(a).vs(b)));
    // XX3 with DM / SHW fields.
    let bit21 = word & (1 << 10) == 0;
    match xo8 & 0x1f {
        10 if bit21 => {
            let dm = (word >> 8) & 3;
            let b0 = B::new().vs(t).vs(a);
            return Some(match (dm, a == b) {
                (0, true) => insn(word, "xxspltd", b0.i(0)),
                (3, true) => insn(word, "xxspltd", b0.i(1)),
                (2, true) => insn(word, "xxswapd", b0),
                (0, false) => insn(word, "xxmrghd", b0.vs(b)),
                (3, false) => insn(word, "xxmrgld", b0.vs(b)),
                _ => insn(word, "xxpermdi", b0.vs(b).i(i64::from(dm))),
            });
        }
        2 if bit21 => {
            let shw = (word >> 8) & 3;
            return Some(insn(
                word,
                "xxsldwi",
                B::new().vs(t).vs(a).vs(b).i(i64::from(shw)),
            ));
        }
        _ => {}
    }
    let xo7 = (word >> 3) & 0x7f;
    let vector_compare = match xo7 {
        99 => Some("xvcmpeqdp"),
        107 => Some("xvcmpgtdp"),
        115 => Some("xvcmpgedp"),
        67 => Some("xvcmpeqsp"),
        75 => Some("xvcmpgtsp"),
        83 => Some("xvcmpgesp"),
        _ => None,
    };
    if let Some(name) = vector_compare {
        let rc = word & (1 << 10) != 0;
        return Some(with_rc(insn(word, name, B::new().vs(t).vs(a).vs(b)), rc));
    }
    let xx3 = match xo8 {
        32 => Some("xsadddp"),
        40 => Some("xssubdp"),
        48 => Some("xsmuldp"),
        56 => Some("xsdivdp"),
        0 => Some("xsaddsp"),
        8 => Some("xssubsp"),
        16 => Some("xsmulsp"),
        24 => Some("xsdivsp"),
        33 => Some("xsmaddadp"),
        41 => Some("xsmaddmdp"),
        49 => Some("xsmsubadp"),
        57 => Some("xsmsubmdp"),
        161 => Some("xsnmaddadp"),
        169 => Some("xsnmaddmdp"),
        177 => Some("xsnmsubadp"),
        185 => Some("xsnmsubmdp"),
        1 => Some("xsmaddasp"),
        9 => Some("xsmaddmsp"),
        17 => Some("xsmsubasp"),
        25 => Some("xsmsubmsp"),
        129 => Some("xsnmaddasp"),
        137 => Some("xsnmaddmsp"),
        145 => Some("xsnmsubasp"),
        153 => Some("xsnmsubmsp"),
        160 => Some("xsmaxdp"),
        168 => Some("xsmindp"),
        176 => Some("xscpsgndp"),
        128 => Some("xsmaxcdp"),
        136 => Some("xsmincdp"),
        144 => Some("xsmaxjdp"),
        152 => Some("xsminjdp"),
        3 => Some("xscmpeqdp"),
        11 => Some("xscmpgtdp"),
        19 => Some("xscmpgedp"),
        96 => Some("xvadddp"),
        104 => Some("xvsubdp"),
        112 => Some("xvmuldp"),
        120 => Some("xvdivdp"),
        64 => Some("xvaddsp"),
        72 => Some("xvsubsp"),
        80 => Some("xvmulsp"),
        88 => Some("xvdivsp"),
        97 => Some("xvmaddadp"),
        105 => Some("xvmaddmdp"),
        113 => Some("xvmsubadp"),
        121 => Some("xvmsubmdp"),
        65 => Some("xvmaddasp"),
        73 => Some("xvmaddmsp"),
        81 => Some("xvmsubasp"),
        89 => Some("xvmsubmsp"),
        225 => Some("xvnmaddadp"),
        233 => Some("xvnmaddmdp"),
        241 => Some("xvnmsubadp"),
        249 => Some("xvnmsubmdp"),
        193 => Some("xvnmaddasp"),
        201 => Some("xvnmaddmsp"),
        209 => Some("xvnmsubasp"),
        217 => Some("xvnmsubmsp"),
        224 => Some("xvmaxdp"),
        232 => Some("xvmindp"),
        240 => Some("xvcpsgndp"),
        192 => Some("xvmaxsp"),
        200 => Some("xvminsp"),
        208 => Some("xvcpsgnsp"),
        130 => Some("xxland"),
        138 => Some("xxlandc"),
        146 => Some("xxlor"),
        154 => Some("xxlxor"),
        162 => Some("xxlnor"),
        170 => Some("xxlorc"),
        178 => Some("xxlnand"),
        186 => Some("xxleqv"),
        18 => Some("xxmrghw"),
        50 => Some("xxmrglw"),
        26 => Some("xxperm"),
        58 => Some("xxpermr"),
        _ => None,
    };
    if let Some(name) = xx3 {
        return three(name);
    }
    if matches!(xo8, 35 | 43 | 59 | 61) {
        if word & 0x0060_0001 != 0 {
            return None;
        }
        let name = match xo8 {
            35 => "xscmpudp",
            43 => "xscmpodp",
            59 => "xscmpexpdp",
            _ => "xstdivdp",
        };
        return Some(insn(word, name, B::new().cr(w.bf()).vs(a).vs(b)));
    }
    let xo9 = (word >> 2) & 0x1ff;
    let unary = |name| {
        if w.a() != 0 {
            None
        } else {
            Some(insn(word, name, B::new().vs(t).vs(b)))
        }
    };
    match xo9 {
        344 => unary("xscvdpsxds"),
        88 => unary("xscvdpsxws"),
        328 => unary("xscvdpuxds"),
        72 => unary("xscvdpuxws"),
        376 => unary("xscvsxddp"),
        360 => unary("xscvuxddp"),
        265 => unary("xscvdpsp"),
        329 => unary("xscvspdp"),
        267 => unary("xscvdpspn"),
        331 => unary("xscvspdpn"),
        312 => unary("xscvsxdsp"),
        296 => unary("xscvuxdsp"),
        345 => unary("xsabsdp"),
        361 => unary("xsnabsdp"),
        377 => unary("xsnegdp"),
        75 => unary("xssqrtdp"),
        11 => unary("xssqrtsp"),
        73 => unary("xsrdpi"),
        89 => unary("xsrdpiz"),
        105 => unary("xsrdpip"),
        121 => unary("xsrdpim"),
        107 => unary("xsrdpic"),
        90 => unary("xsredp"),
        26 => unary("xsresp"),
        74 => unary("xsrsqrtedp"),
        10 => unary("xsrsqrtesp"),
        248 => unary("xvcvsxwdp"),
        232 => unary("xvcvuxwdp"),
        504 => unary("xvcvsxddp"),
        488 => unary("xvcvuxddp"),
        472 => unary("xvcvdpsxds"),
        456 => unary("xvcvdpuxds"),
        216 => unary("xvcvdpsxws"),
        200 => unary("xvcvdpuxws"),
        152 => unary("xvcvspsxws"),
        136 => unary("xvcvspuxws"),
        184 => unary("xvcvsxwsp"),
        168 => unary("xvcvuxwsp"),
        393 => unary("xvcvdpsp"),
        457 => unary("xvcvspdp"),
        473 => unary("xvabsdp"),
        505 => unary("xvnegdp"),
        203 => unary("xvsqrtdp"),
        409 => unary("xvabssp"),
        441 => unary("xvnegsp"),
        139 => unary("xvsqrtsp"),
        201 => unary("xvrdpi"),
        217 => unary("xvrdpiz"),
        233 => unary("xvrdpip"),
        249 => unary("xvrdpim"),
        137 => unary("xvrspi"),
        153 => unary("xvrspiz"),
        169 => unary("xvrspip"),
        185 => unary("xvrspim"),
        164 => {
            if w.a() & !3 != 0 {
                return None;
            }
            Some(insn(
                word,
                "xxspltw",
                B::new().vs(t).vs(b).i(i64::from(w.a() & 3)),
            ))
        }
        475 => {
            let name = match w.a() {
                7 => "xxbrh",
                15 => "xxbrw",
                23 => "xxbrd",
                31 => "xxbrq",
                _ => return None,
            };
            Some(insn(word, name, B::new().vs(t).vs(b)))
        }
        _ => {
            // XX1: xxspltib T, IMM8.
            if (word >> 1) & 0x3ff == 360 && (word >> 19) & 3 == 0 {
                let imm = i64::from((word >> 11) & 255);
                return Some(insn(word, "xxspltib", B::new().vs(t).i(imm)));
            }
            None
        }
    }
}

/// Power10 prefixed instructions (8 bytes).
fn prefixed(prefix: u32, suffix: u32, address: u64) -> Option<Insn> {
    let kind = (prefix >> 24) & 3;
    let r = (prefix >> 20) & 1;
    let d0 = u64::from(prefix & 0x3ffff);
    let s = W(suffix);
    let mut i = match kind {
        // 8LS and MLS: a 34-bit displacement in d0 and d1.
        0 | 2 => {
            let d = sext((d0 << 16) | u64::from(suffix & 0xffff), 34);
            if prefix & 0x0080_0000 != 0 || prefix & 0x000c_0000 != 0 {
                return None;
            }
            let rt = s.t();
            let ra = s.a();
            if r == 1 && ra != 0 {
                return None;
            }
            let mem = |b: B| b.mem(d, ra).i(i64::from(r));
            let name_reg: (&'static str, char) = match (kind, s.op()) {
                (2, 14) => {
                    return Some(prefixed_finish(
                        if ra == 0 && r == 0 {
                            insn(suffix, "pli", B::new().r(rt).i(d))
                        } else {
                            insn(suffix, "paddi", B::new().r(rt).ra0(ra).i(d).i(i64::from(r)))
                        },
                        prefix,
                    ));
                }
                (2, 32) => ("plwz", 'r'),
                (2, 34) => ("plbz", 'r'),
                (2, 40) => ("plhz", 'r'),
                (2, 42) => ("plha", 'r'),
                (2, 36) => ("pstw", 'r'),
                (2, 38) => ("pstb", 'r'),
                (2, 44) => ("psth", 'r'),
                (2, 48) => ("plfs", 'f'),
                (2, 50) => ("plfd", 'f'),
                (2, 52) => ("pstfs", 'f'),
                (2, 54) => ("pstfd", 'f'),
                (0, 41) => ("plwa", 'r'),
                (0, 57) => ("pld", 'r'),
                (0, 61) => ("pstd", 'r'),
                (0, 56) => ("plq", 'r'),
                (0, 60) => ("pstq", 'r'),
                (0, 42) => ("plxsd", 'v'),
                (0, 43) => ("plxssp", 'v'),
                (0, 46) => ("pstxsd", 'v'),
                (0, 47) => ("pstxssp", 'v'),
                (0, 50 | 51) => ("plxv", 'x'),
                (0, 54 | 55) => ("pstxv", 'x'),
                (0, 58) => ("plxvp", 'p'),
                (0, 62) => ("pstxvp", 'p'),
                _ => return None,
            };
            let b = match name_reg.1 {
                'r' => B::new().r(rt),
                'f' => B::new().f(rt),
                'v' => B::new().v(rt),
                'x' => B::new().vs(32 * ((suffix >> 26) & 1) as u8 + rt),
                _ => {
                    let tp = (suffix >> 22) & 15;
                    let tx = (suffix >> 21) & 1;
                    B::new().vs((32 * tx + 2 * tp) as u8)
                }
            };
            insn(suffix, name_reg.0, mem(b))
        }
        // MRR / 8RR: xxspltidp, xxspltiw, xxsplti32dx.
        1 => {
            if s.op() != 32 {
                return None;
            }
            let t = 32 * (suffix & 1) as u8 + s.t();
            let imm = (d0 << 16) | u64::from(suffix & 0xffff);
            match (suffix >> 17) & 15 {
                2 => insn(
                    suffix,
                    "xxspltidp",
                    B::new().vs(t).i((imm & 0xffff_ffff) as i64),
                ),
                3 => insn(
                    suffix,
                    "xxspltiw",
                    B::new().vs(t).i((imm & 0xffff_ffff) as i64),
                ),
                0 | 1 => insn(
                    suffix,
                    "xxsplti32dx",
                    B::new()
                        .vs(t)
                        .i(i64::from((suffix >> 17) & 1))
                        .i((imm & 0xffff_ffff) as i64),
                ),
                _ => return None,
            }
        }
        _ => return None,
    };
    let _ = address;
    i = prefixed_finish(i, prefix);
    Some(i)
}

fn prefixed_finish(mut i: Insn, prefix: u32) -> Insn {
    i.len = 8;
    i.word = prefix;
    i
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(word: u32) -> String {
        decode(word, Some(0x6000_0000), 0x1000, true)
            .map(|i| i.to_string())
            .unwrap_or_else(|| "<unknown>".into())
    }

    #[test]
    fn decodes_common_forms_like_llvm() {
        assert_eq!(text(0x3884_ffff), "addi r4, r4, -1");
        assert_eq!(text(0x38a0_0000), "li r5, 0");
        assert_eq!(text(0x7ca3_2b78), "mr r3, r5");
        assert_eq!(text(0x2806_0000), "cmplwi r6, 0");
        assert_eq!(text(0x4e80_0020), "blr");
        assert_eq!(text(0x4d82_0020), "bclr 12, 2");
        assert_eq!(text(0x7cc4_1850), "sub r6, r3, r4");
        assert_eq!(text(0xf821_ff91), "stdu r1, -112(r1)");
        assert_eq!(text(0x5463_103a), "slwi r3, r3, 2");
        assert_eq!(text(0x5463_d97e), "srwi r3, r3, 5");
        assert_eq!(text(0x5484_683e), "rotlwi r4, r4, 13");
        assert_eq!(text(0x5463_07fe), "clrlwi r3, r3, 31");
        assert_eq!(text(0x7863_6800), "rotldi r3, r3, 13");
        assert_eq!(text(0x7c63_1e1e), "isel r3, r3, r3, 24");
        assert_eq!(text(0x7fe0_0008), "trap");
        assert_eq!(text(0x7ca0_2028), "lwarx r5, 0, r4");
        assert_eq!(text(0x7c60_21ad), "stdcx. r3, 0, r4");
        assert_eq!(text(0x4c00_012c), "isync");
        assert_eq!(text(0x7c20_04ac), "lwsync");
        assert_eq!(text(0x4400_0002), "sc");
        assert_eq!(text(0xfc00_0800), "fcmpu cr0, f0, f1");
        assert_eq!(text(0x1234_a484), "vmr v17, v20");
        assert_eq!(text(0x7d23_ee14), "addo r9, r3, r29");
    }

    #[test]
    fn classifies_flow_and_targets() {
        let call = decode(0x4800_0109, None, 0x10248, true).unwrap();
        assert_eq!(call.flow, Flow::Call);
        assert_eq!(call.target, Some(0x10350));
        // bl .+4 reads the PC: not a call.
        let pc = decode(0x4800_0005, None, 0x10300, true).unwrap();
        assert_eq!(pc.flow, Flow::Branch);
        let back = decode(0x4bff_ff80, None, 0x10314, true).unwrap();
        assert_eq!(back.target, Some(0x10294));
        assert_eq!(
            decode(0x4bff_fffe, None, 0x1000, false).unwrap().target,
            Some(0xffff_fffc)
        );
        assert_eq!(
            decode(0x409c_ffe0, None, 0x103d4, true).unwrap().flow,
            Flow::Conditional
        );
        assert_eq!(
            decode(0x4e80_0421, None, 0, true).unwrap().flow,
            Flow::IndirectCall
        );
        assert_eq!(
            decode(0x4e80_0420, None, 0, true).unwrap().flow,
            Flow::IndirectBranch
        );
        assert_eq!(decode(0x7fe0_0008, None, 0, true).unwrap().flow, Flow::Trap);
    }

    #[test]
    fn rejects_reserved_encodings() {
        for word in [0_u32, 0x4e00_0420, 0xe801_0083, 0xe821_0081, 0x2c40_0000] {
            assert!(decode(word, None, 0x1000, true).is_none(), "{word:08x}");
        }
        // A prefix without its suffix is not an instruction.
        assert!(decode(0x0600_0000, None, 0x1000, true).is_none());
    }

    #[test]
    fn decodes_prefixed_forms() {
        let i = decode(0x0600_aaaa, Some(0x38c0_aaaa), 0, true).unwrap();
        assert_eq!(i.len, 8);
        assert_eq!(i.to_string(), "pli r6, 2863311530");
        let i = decode(0x0410_0002, Some(0xe480_0170), 0, true).unwrap();
        assert_eq!(i.to_string(), "pld r4, 131440(0), 1");
    }

    #[test]
    fn decodes_espresso_paired_single_forms() {
        let ppc32 = |word: u32| decode(word, None, 0x0200_0000, false).unwrap().to_string();
        // psq_l f1, 16(r3), 0, 0
        assert_eq!(ppc32(0xe023_0010), "psq_l f1, 16(r3), 0, 0");
        // psq_st f2, -8(r4), 1, 2
        assert_eq!(ppc32(0xf044_aff8), "psq_st f2, -8(r4), 1, 2");
        // ps_muls0 f0, f1, f2
        assert_eq!(ppc32(0x1001_0098), "ps_muls0 f0, f1, f2");
        // ps_madds0 f3, f1, f2, f4
        assert_eq!(ppc32(0x1061_209c), "ps_madds0 f3, f1, f2, f4");
        // ps_add. f5, f1, f2
        assert_eq!(ppc32(0x10a1_102b), "ps_add. f5, f1, f2");
        // ps_merge00 f6, f1, f2
        assert_eq!(ppc32(0x10c1_1420), "ps_merge00 f6, f1, f2");
        // ps_cmpu0 cr0, f1, f2
        assert_eq!(ppc32(0x1001_1000), "ps_cmpu0 cr0, f1, f2");
        // psq_lx f0, 0, r4, 0, 0
        assert_eq!(ppc32(0x1000_200c), "psq_lx f0, 0, r4, 0, 0");
        // dcbz_l 0, r3
        assert_eq!(ppc32(0x1000_1fec), "dcbz_l 0, r3");
        // Reserved fields must not decode as paired-single instructions.
        let is_paired_single = |word: u32| {
            decode(word, None, 0x0200_0000, false)
                .is_some_and(|i| i.mnemonic.starts_with("ps") || i.mnemonic == "dcbz_l")
        };
        assert!(!is_paired_single(0x10a1_106b)); // ps_add. with fc != 0
        assert!(!is_paired_single(0x1001_0898)); // ps_muls0 with rb != 0
        assert!(!is_paired_single(0x1001_0030)); // ps_res with ra != 0
        assert!(!is_paired_single(0x1000_200d)); // psq_lx with rc = 1
        assert!(!is_paired_single(0x1001_1001)); // ps_cmpu0 with rc = 1
        assert!(!is_paired_single(0x1021_1000)); // ps_cmpu0 with reserved bit 10 set
        assert!(!is_paired_single(0x1001_0050)); // ps_neg with ra != 0
        assert!(!is_paired_single(0x1020_1fec)); // dcbz_l with rt != 0
        assert!(!is_paired_single(0x1000_1fed)); // dcbz_l with rc = 1
        // 64-bit mode still decodes VMX/Power10 encodings.
        assert_eq!(
            decode(0x1234_a484, None, 0x1000, true).unwrap().to_string(),
            "vmr v17, v20"
        );
    }
}
