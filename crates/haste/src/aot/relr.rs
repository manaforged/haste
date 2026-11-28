pub(super) fn encode(mut addrs: Vec<u64>) -> Vec<u64> {
    if addrs.is_empty() {
        return Vec::new();
    }
    addrs.sort_unstable();
    addrs.dedup();
    let mut out = Vec::new();
    let mut i = 0;
    while i < addrs.len() {
        let base = addrs[i];
        debug_assert_eq!(base & 1, 0);
        out.push(base);
        i += 1;
        let mut where_va = base + 8;
        while i < addrs.len() {
            let mut bitmap = 0u64;
            while i < addrs.len() && addrs[i] < where_va + 63 * 8 {
                let delta = addrs[i] - where_va;
                if delta % 8 != 0 {
                    break;
                }
                bitmap |= 1u64 << (delta / 8);
                i += 1;
            }
            if bitmap == 0 {
                break;
            }
            out.push((bitmap << 1) | 1);
            where_va += 63 * 8;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::encode;

    fn decode(words: &[u64]) -> Vec<u64> {
        let mut out = Vec::new();
        let mut where_va = 0u64;
        for &w in words {
            if (w & 1) == 0 {
                out.push(w);
                where_va = w + 8;
            } else {
                let mut mask = w >> 1;
                let mut bit = 0u64;
                while mask != 0 {
                    if (mask & 1) != 0 {
                        out.push(where_va + bit * 8);
                    }
                    mask >>= 1;
                    bit += 1;
                }
                where_va += 63 * 8;
            }
        }
        out
    }

    #[test]
    fn relr_round_trips_dense_sparse_and_multi_bitmap_runs() {
        let mut addrs = Vec::new();
        for i in 0..140u64 {
            addrs.push(0x10000 + i * 8);
        }
        addrs.push(0x10000 + 8);
        addrs.push(0x20000);
        addrs.push(0x20000 + 62 * 8);
        addrs.push(0x20000 + 64 * 8);
        addrs.push(0x90000);
        let encoded = encode(addrs.clone());
        assert!(encoded.len() < addrs.len() / 10);
        let mut expected = addrs;
        expected.sort_unstable();
        expected.dedup();
        assert_eq!(decode(&encoded), expected);
    }

    #[test]
    fn elf_relr_layout_converges_monotonically_across_pointer_counts() {
        for count in [1usize, 2, 63, 64, 128] {
            let target = haste_codegen::Target::find("x86_64-unknown-linux-gnu").expect("x64");
            let mut exe = crate::aot::Executable::new(target);
            let main = exe.function(&[0xC3], 16, &[], &[]);
            exe.entry(main, main);
            let ro = exe.rodata(&vec![0u8; count * 8], 8);
            for i in 0..count {
                exe.pointer(true, ro + (i * 8) as u32, crate::aot::Symbol::Text(main));
            }
            let bytes = exe.encode().expect("encode ELF with RELR");
            assert!(bytes.starts_with(b"\x7FELF"));
        }
    }
}
