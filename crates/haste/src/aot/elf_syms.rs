use super::{Buf, ExeSymbol, Executable, Plan, push_name};

const SECTION_NAMES: &[u8] =
    b"\0.text\0.symtab\0.strtab\0.shstrtab\0.rodata\0.data\0.bss\0.dynstr\0.dynamic\0.debug_line\0";
const LOCAL_FUNC_IN_TEXT: u32 = 0x0001_0002;
pub(super) const GLOBAL_FUNC_IN_TEXT: u32 = 0x0001_0012;

fn write_shdr(
    out: &mut Buf,
    [name, kind, link, info]: [u32; 4],
    [flags, addr, off, size, align, entsize]: [u64; 6],
) {
    out.words(&[name, kind]);
    out.u64s(&[flags, addr, off, size]);
    out.words(&[link, info]);
    out.u64s(&[align, entsize]);
}

pub(super) struct ElfSections {
    pub(super) rx_base: u64,
    pub(super) text_va: u64,
    pub(super) symtab_off: usize,
    pub(super) exec: (usize, usize),
    pub(super) ro: (u64, usize, usize),
    pub(super) rw: (u64, usize, usize),
    pub(super) bss: (u64, usize, usize),
    pub(super) dynstr: (usize, usize),
    pub(super) dynamic: (u64, usize, usize),
}

pub(super) fn write_symbols(out: &mut Buf, exe: &Executable, sec: &ElfSections, syms: &ElfSymData) {
    let has_syms = !exe.symbols.is_empty();
    let nlocals = 1 + syms.prelude.len() + syms.locals.len();
    let nsyms = if has_syms {
        nlocals + syms.globals.len()
    } else {
        0
    };
    out.0.resize(sec.symtab_off, 0);
    let mut strtab_off = sec.symtab_off;
    if has_syms {
        out.bytes(&[0; 24]);
        for &(off, size, strx) in &syms.prelude {
            out.words(&[strx, LOCAL_FUNC_IN_TEXT]);
            out.u64s(&[sec.rx_base + off as u64, size as u64]);
        }
        for &(strx, off, size) in &syms.locals {
            out.words(&[strx, LOCAL_FUNC_IN_TEXT]);
            out.u64s(&[sec.text_va + u64::from(off), u64::from(size)]);
        }
        for &(strx, off, size) in &syms.globals {
            out.words(&[strx, GLOBAL_FUNC_IN_TEXT]);
            out.u64s(&[sec.text_va + u64::from(off), u64::from(size)]);
        }
        strtab_off = out.pos();
        out.bytes(&syms.strtab);
    }
    let names_off = out.pos();
    out.bytes(SECTION_NAMES);
    let lines_off = out.pos();
    out.bytes(&syms.lines);
    out.align(8);
    out.bytes(&[0; 64]);
    write_shdr(
        out,
        [1, 1, 0, 0],
        [
            6,
            sec.rx_base + sec.exec.0 as u64,
            sec.exec.0 as u64,
            (sec.exec.1 - sec.exec.0) as u64,
            16,
            0,
        ],
    );
    if has_syms {
        write_shdr(
            out,
            [7, 2, 3, nlocals as u32],
            [0, 0, sec.symtab_off as u64, (nsyms * 24) as u64, 8, 24],
        );
        write_shdr(
            out,
            [15, 3, 0, 0],
            [0, 0, strtab_off as u64, syms.strtab.len() as u64, 1, 0],
        );
    }
    write_shdr(
        out,
        [23, 3, 0, 0],
        [0, 0, names_off as u64, SECTION_NAMES.len() as u64, 1, 0],
    );
    write_shdr(
        out,
        [33, 1, 0, 0],
        [2, sec.ro.0, sec.ro.1 as u64, sec.ro.2 as u64, 16, 0],
    );
    write_shdr(
        out,
        [41, 1, 0, 0],
        [3, sec.rw.0, sec.rw.1 as u64, sec.rw.2 as u64, 8, 0],
    );
    write_shdr(
        out,
        [47, 8, 0, 0],
        [3, sec.bss.0, sec.bss.1 as u64, sec.bss.2 as u64, 16, 0],
    );
    write_shdr(
        out,
        [52, 3, 0, 0],
        [
            2,
            sec.dynstr.0 as u64,
            sec.dynstr.0 as u64,
            sec.dynstr.1 as u64,
            1,
            0,
        ],
    );
    let dyn_link = if has_syms { 8 } else { 6 };
    write_shdr(
        out,
        [60, 6, dyn_link, 0],
        [
            3,
            sec.dynamic.0,
            sec.dynamic.1 as u64,
            sec.dynamic.2 as u64,
            8,
            16,
        ],
    );
    if !syms.lines.is_empty() {
        write_shdr(
            out,
            [69, 1, 0, 0],
            [0, 0, lines_off as u64, syms.lines.len() as u64, 1, 0],
        );
    }
}

fn build_prelude(
    plan: &Plan<'_>,
    shim_offs: &[usize],
    [
        stubs_off,
        stub_size,
        start_off,
        start_size,
        tramp_off,
        tramp_size,
        head_off,
    ]: [usize; 7],
    strtab: &mut Vec<u8>,
) -> Vec<(usize, usize, u32)> {
    let mut prelude: Vec<(usize, usize, u32)> = plan
        .imports
        .iter()
        .enumerate()
        .map(|(i, imp)| {
            (
                stubs_off + i * stub_size,
                stub_size,
                push_name(strtab, &[imp.name, "@plt"]),
            )
        })
        .collect();
    prelude.push((start_off, start_size, push_name(strtab, &["_start"])));
    prelude.push((
        tramp_off,
        tramp_size,
        push_name(strtab, &["haste_main_trampoline"]),
    ));
    for (i, (shim, &off)) in plan.shims.iter().zip(shim_offs).enumerate() {
        let end = shim_offs.get(i + 1).copied().unwrap_or(head_off);
        prelude.push((
            off,
            end - off,
            push_name(strtab, &["haste_", &format!("{shim:?}")]),
        ));
    }
    prelude
}

pub(super) struct ElfSymData {
    strtab: Vec<u8>,
    locals: Vec<(u32, u32, u32)>,
    globals: Vec<(u32, u32, u32)>,
    prelude: Vec<(usize, usize, u32)>,
    lines: Vec<u8>,
    pub(super) shdr_off: usize,
    pub(super) shstrndx: u16,
    pub(super) shnum: u16,
}

pub(super) fn build_optional_syms(
    exe: &Executable,
    plan: &Plan,
    shim_offs: &[usize],
    offs: [usize; 7],
    (symtab_off, text_va, fn_starts): (usize, u64, &[u32]),
) -> ElfSymData {
    let has_syms = !exe.symbols.is_empty();
    let mut strtab = Vec::new();
    let (locals, globals, prelude) = if has_syms {
        strtab.push(0);
        let (local_syms, export_syms) = exe.split_symbols();
        let local_strx = Executable::push_prefixed_names(&local_syms, "", &mut strtab);
        let export_strx = Executable::push_prefixed_names(&export_syms, "", &mut strtab);
        let span = |sym: &ExeSymbol| (sym.offset, exe.fn_size(fn_starts, sym.offset));
        let locals = local_strx
            .into_iter()
            .zip(&local_syms)
            .map(|(strx, s)| {
                let (off, sz) = span(s);
                (strx, off, sz)
            })
            .collect();
        let globals = export_strx
            .into_iter()
            .zip(&export_syms)
            .map(|(strx, s)| {
                let (off, sz) = span(s);
                (strx, off, sz)
            })
            .collect();
        (
            locals,
            globals,
            build_prelude(plan, shim_offs, offs, &mut strtab),
        )
    } else {
        (Vec::new(), Vec::new(), Vec::new())
    };
    let want_lines = !exe.sources.is_empty() || !exe.lines.is_empty();
    let lines = if want_lines {
        super::dwarf::debug_line(text_va, exe.text.len() as u32, &exe.lines, &exe.sources)
    } else {
        Vec::new()
    };
    let sym_bytes = if has_syms {
        (1 + prelude.len() + locals.len() + globals.len()) * 24 + strtab.len()
    } else {
        0
    };
    let shdr_off = (symtab_off + sym_bytes + SECTION_NAMES.len() + lines.len()).next_multiple_of(8);
    let shstrndx: u16 = if has_syms { 4 } else { 2 };
    let shnum: u16 = if has_syms { 10 } else { 8 } + u16::from(!lines.is_empty());
    ElfSymData {
        strtab,
        locals,
        globals,
        prelude,
        lines,
        shdr_off,
        shstrndx,
        shnum,
    }
}
