//! The stack arrays of a host function, counted from its text: every array and work struct the function declares, each at its
//! full size, with no reuse of one by another. The count is of what the text spells, so no array a writer adds escapes it.
use aether_contract::refuse::{nib, Refusal};

/// The widest vector the host spells (AVX-512), in bytes: the loop tile constant is at most `LOOP_REGISTERS` of them over a lane.
const WIDEST_VECTOR_BYTES: i64 = 64;
/// The registers of lanes one interchanged tile holds (`kHostLoopRegisters`).
const LOOP_REGISTERS: i64 = 8;
/// The most lanes of one chunk of the split's trip loop (`kHostChunk` times `kHostChunkVectors`) of any target the host spells.
const CHUNK_SAMPLES_MAX: i64 = 8 * 4;
/// The samples of a block of lane guards (`kHostLaneBlock`).
const GUARD_BLOCK_SAMPLES: i64 = 64;

/// What the text leaves open.
pub struct Symbols {
    /// The tile, when it is stated here; else read from the text's own `hawk_tile` line (the host's constant counts at its widest).
    pub tile: Option<i64>,
    /// The bytes of the unit's real (and of a lane of the guards).
    pub real_bytes: i64,
    /// The lanes of one chunk's vector set (`kHostChunk * kHostChunkVectors`) of the target the build states; the widest when it states none.
    pub chunk_base: i64,
    /// The bytes of one vector register of the target.
    pub vector_bytes: i64,
}

impl Symbols {
    /// The symbols of a unit of the vector instruction set `isa` (as the machine facts name it) and a real of `real_bytes`.
    pub fn of(isa: Option<&str>, real_bytes: i64) -> Symbols {
        let chunk_base = match isa {
            Some("neon") => 2 * 4,
            Some("sse2") => 2,
            Some("avx2") => 4,
            Some("avx512") => 8,
            _ => CHUNK_SAMPLES_MAX,
        };
        Symbols {
            tile: None,
            real_bytes,
            chunk_base,
            vector_bytes: vector_bytes(isa),
        }
    }
}

/// The tile the text states for its interchanged loops, in samples (0 when it states none).
pub fn tile(text: &str, sym: &Symbols) -> i64 {
    tile_of(text, sym)
}

/// The bytes of one vector register of the instruction set `isa` as the machine facts name it (the widest the host spells when the
/// build names none).
pub fn vector_bytes(isa: Option<&str>) -> i64 {
    match isa {
        Some("neon" | "sse2") => 16,
        Some("avx2") => 32,
        Some("avx512") => 64,
        _ => WIDEST_VECTOR_BYTES,
    }
}

/// The samples the host's loop tile constant holds on vectors of `vector_bytes`, for a real of `real_bytes`.
pub fn widest_loop_tile(vector_bytes: i64, real_bytes: i64) -> i64 {
    LOOP_REGISTERS * vector_bytes / real_bytes.max(1)
}

/// The bytes of one element of the type spelled `ty`; none for a type this count does not know.
pub fn element_bytes(ty: &str, real_bytes: i64) -> Option<i64> {
    Some(match ty {
        "Real" | "HAWK_LANE_T" => real_bytes,
        "double" | "std::int64_t" | "std::uint64_t" | "aether::offset_t" | "std::size_t" => 8,
        "float" | "int" | "std::int32_t" | "std::uint32_t" => 4,
        "std::int16_t" | "std::uint16_t" => 2,
        "bool" | "char" | "std::int8_t" | "std::uint8_t" => 1,
        _ => return None,
    })
}

/// The value of the tile as the text states it.
fn tile_of(text: &str, sym: &Symbols) -> i64 {
    if let Some(tile) = sym.tile {
        return tile;
    }
    let widest = widest_loop_tile(sym.vector_bytes, sym.real_bytes);
    for line in text.lines() {
        let line = line.trim();
        let Some(rest) = line
            .strip_prefix("constexpr aether::offset_t hawk_tile =")
            .map(|r| r.trim_end_matches(';').trim())
        else {
            continue;
        };
        if rest.contains("kHostLoopTile") {
            // `kHostLoopTile` or `kHostLoopTile < cap ? kHostLoopTile : cap`
            return rest
                .split_once('<')
                .and_then(|(_, cap)| cap.split_whitespace().next()?.parse::<i64>().ok())
                .map_or(widest, |cap| cap.min(widest));
        }
        if let Ok(n) = rest.parse::<i64>() {
            return n;
        }
    }
    0
}

/// The value of a size expression: whole numbers and the names the text leaves open, joined by `*` and `+`.
fn size_of(expr: &str, tile: i64, chunk: i64) -> Option<i64> {
    let mut total = 0i64;
    for sum in expr.split('+') {
        let mut product = 1i64;
        for factor in sum.split('*') {
            let factor = factor.trim();
            product *= match factor {
                "hawk_tile" => tile,
                "hawk_w" => chunk,
                "hawk_abi::kHostLaneBlock" => GUARD_BLOCK_SAMPLES,
                n => n.parse::<i64>().ok()?,
            };
        }
        total += product;
    }
    Some(total)
}

/// The stack arrays the text declares, each with its name and bytes, after the chunk of the trip loop is taken at its widest.
pub fn arrays(text: &str, sym: &Symbols) -> Vec<(String, i64)> {
    let tile = tile_of(text, sym);
    let chunk = chunk_of(text, sym.chunk_base);
    let mut found = vec![];
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with("//") || line.starts_with('#') {
            continue;
        }
        let line = line.strip_prefix("alignas(64) ").unwrap_or(line);
        // a table of constants lives in the program's data, not on the stack
        if line.starts_with("static ") || line.starts_with("constexpr ") {
            continue;
        }
        if let Some(found_struct) = linalg_struct(line, sym.real_bytes) {
            found.push(found_struct);
            continue;
        }
        if let Some(item) = item_local(line, sym.real_bytes) {
            found.push(item);
            continue;
        }
        found.extend(item_temporaries(line, sym.real_bytes));
        let Some((head, rest)) = line.split_once('[') else {
            continue;
        };
        let Some((size, tail)) = rest.split_once(']') else {
            continue;
        };
        if !(tail.trim() == ";" || tail.trim() == "= {};") {
            continue;
        }
        let Some((ty, name)) = head.trim().rsplit_once(' ') else {
            continue;
        };
        let ty = ty.trim().trim_start_matches("const ").trim();
        if ty.contains('=')
            || ty.contains('(')
            || name.contains(|c: char| !(c.is_alphanumeric() || c == '_'))
        {
            continue;
        }
        let Some(element) = element_bytes(ty, sym.real_bytes) else {
            continue;
        };
        if let Some(count) = size_of(size, tile, chunk) {
            found.push((name.to_string(), element * count));
        }
    }
    found
}

/// The lanes of one chunk of the split's trip loop, at the widest the host spells, or none when the text has no chunk.
fn chunk_of(text: &str, base: i64) -> i64 {
    let Some(line) = text
        .lines()
        .map(str::trim)
        .find(|l| l.starts_with("constexpr aether::offset_t hawk_w ="))
    else {
        return 0;
    };
    let vectors = line
        .trim_end_matches(';')
        .rsplit('*')
        .next()
        .and_then(|n| n.trim().parse::<i64>().ok())
        .unwrap_or(1);
    base * vectors
}

/// `aether::linalg::<Struct><Real, n> name;`: a work struct the function declares.
fn linalg_struct(line: &str, real_bytes: i64) -> Option<(String, i64)> {
    let rest = line.strip_prefix("aether::linalg::")?;
    let (name, rest) = rest.split_once('<')?;
    let (args, tail) = rest.split_once('>')?;
    let tail = tail.trim();
    let variable = tail.strip_suffix(';')?.trim();
    if variable.is_empty() || variable.contains(|c: char| !(c.is_alphanumeric() || c == '_')) {
        return None;
    }
    let mut parts = args.split(',').map(str::trim);
    let element = element_bytes(parts.next()?, real_bytes)?;
    let n: i64 = parts.next()?.parse().ok()?;
    let bytes =
        aether_writers::spell::group::factor_struct_bytes(name, n as usize, element as usize)?;
    Some((variable.to_string(), bytes as i64))
}

/// `aether::Item<Real, r, c> name ...`: a local matrix the function declares, whether a temporary or not (not a reference to one).
fn item_local(line: &str, real_bytes: i64) -> Option<(String, i64)> {
    let line = line.strip_prefix("const ").unwrap_or(line);
    let rest = line.strip_prefix("aether::Item<")?;
    let (args, tail) = rest.split_once('>')?;
    // a reference binds a value some array holds; a variable, with or without an initialiser, is its own
    let end = tail.find(['=', ';', '{', '('])?;
    if tail.trim_start().starts_with('&') {
        return None;
    }
    let variable = tail[..end].trim();
    if variable.is_empty() || variable.contains(|c: char| !(c.is_alphanumeric() || c == '_')) {
        return None;
    }
    let mut parts = args.split(',').map(str::trim);
    let element = element_bytes(parts.next()?, real_bytes)?;
    let mut count = 1i64;
    for dim in parts {
        count *= dim.parse::<i64>().ok()?;
    }
    Some((variable.to_string(), element * count))
}

/// `aether::Item<Real, r, c>(...)` inside an expression: a matrix the call makes, which lives in the function's frame until the
/// statement ends. One entry for each such spelling.
fn item_temporaries(line: &str, real_bytes: i64) -> Vec<(String, i64)> {
    let mut out = vec![];
    let mut rest = line;
    while let Some(at) = rest.find("aether::Item<") {
        rest = &rest[at + "aether::Item<".len()..];
        let Some(end) = rest.find('>') else { break };
        if rest[end + 1..].starts_with(['(', '{']) {
            let mut parts = rest[..end].split(',').map(str::trim);
            let element = parts.next().and_then(|t| element_bytes(t, real_bytes));
            let count: Option<i64> = parts.map(|d| d.parse::<i64>().ok()).product();
            if let (Some(element), Some(count)) = (element, count) {
                out.push(("a temporary matrix".to_string(), element * count));
            }
        }
    }
    out
}

/// The refusal of a function whose stack arrays pass `limit` at the smallest tile: its largest arrays with their bytes, and the way out.
pub fn refuse(unit: &str, found: &[(String, i64)], limit: i64, what: &str) -> Refusal {
    let sum: i64 = found.iter().map(|a| a.1).sum();
    let mut largest: Vec<&(String, i64)> = found.iter().collect();
    largest.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let named: Vec<String> = largest
        .iter()
        .take(6)
        .map(|(name, bytes)| format!("{name} {bytes} bytes"))
        .collect();
    nib(format!(
        "{unit}: the stack arrays of the host function take {sum} bytes {what}, past the {limit} bytes one thread's stack allows a body (largest: {}); fewer or narrower state vectors, fewer steps fused per launch, or a narrower element type bring it under",
        named.join(", ")
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn found(text: &str) -> Vec<(String, i64)> {
        arrays(text, &Symbols::of(Some("neon"), 8))
    }

    #[test]
    fn a_work_struct_counts_at_its_full_size_with_its_status_words_and_padding() {
        // 32 + 32 * 32 reals of 8 bytes and one 4-byte word, padded to 8
        assert_eq!(
            found("aether::linalg::Eigh<Real, 32> hawk_lf0;"),
            vec![("hawk_lf0".to_string(), 8456)]
        );
        assert_eq!(
            found("aether::linalg::Lu<float, 3> hawk_lf1;"),
            vec![("hawk_lf1".to_string(), 3 * 3 * 4 + 4 * 4)]
        );
    }

    #[test]
    fn rows_count_at_the_tile_the_text_states_and_chunk_rows_at_the_chunk_of_the_machine() {
        let text = "constexpr aether::offset_t hawk_tile = 192;\nconstexpr aether::offset_t hawk_w = hawk_abi::kHostChunk * hawk_abi::kHostChunkVectors * 2;\nalignas(64) Real hawk_lc0[10 * hawk_tile] = {};\nalignas(64) Real hawk_rc0[10 * hawk_w];";
        let got = found(text);
        assert_eq!(got[0], ("hawk_lc0".to_string(), 10 * 192 * 8));
        // neon: two lanes of four vectors, twice
        assert_eq!(got[1], ("hawk_rc0".to_string(), 10 * 16 * 8));
    }

    #[test]
    fn a_reference_to_a_matrix_is_no_array_and_a_temporary_one_is() {
        assert!(found("aether::Item<Real, 4>& x = at;").is_empty());
        assert_eq!(found("const aether::Item<Real, 4, 2> t = u;")[0].1, 64);
        assert_eq!(found("f(aether::Item<Real, 4>(u));")[0].1, 32);
    }

    #[test]
    fn a_brace_initialised_matrix_counts_as_a_declaration_and_as_a_temporary() {
        assert_eq!(
            found("aether::Item<Real, 512> hawk_x{hawk_y};"),
            vec![("hawk_x".to_string(), 512 * 8)]
        );
        assert_eq!(found("const aether::Item<Real, 4, 2> t = {a, b};")[0].1, 64);
        assert_eq!(found("f(aether::Item<Real, 512>{a});")[0].1, 512 * 8);
    }

    #[test]
    fn a_static_table_is_no_stack_array() {
        assert!(found("static const Real hawk_tab[64] = {1, 2};").is_empty());
        assert!(found("static constexpr double hawk_t[8] = {};").is_empty());
        assert_eq!(found("const Real hawk_loc[8] = {};")[0].1, 64);
    }

    #[test]
    fn the_tile_of_a_lowered_interchange_is_the_cap_under_the_widest() {
        let text = "constexpr aether::offset_t hawk_tile = hawk_abi::kHostLoopTile < 3 ? hawk_abi::kHostLoopTile : 3;";
        assert_eq!(tile(text, &Symbols::of(None, 8)), 3);
    }
}
