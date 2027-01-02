//! The layout of a host function's scratch: every array, work struct and wide value the function keeps off the stack gets one
//! slot in the thread's scratch, a constant offset from the pointer the function is given. The bodies and loops write one slot line
//! per object (`aether_writers::spell::slot`); `lay_out` places them, function by function, in the order they are written, and
//! replaces each line by its declaration with the checks the compiler runs: the object fits its slot, its alignment is within the
//! scratch's, it needs no destructor, and the end of the layout is within the bytes the unit states.
//!
//! The bytes of a slot are the writer's model (a count of elements of a type whose size it knows, or the bytes a library struct is
//! known to take); the compiler holds the model to the type, so a slot that is too small is a compile error naming the object.
use aether_contract::refuse::{nib, Refusal};
use aether_writers::spell::slot::{Init, Slot};

/// The alignment of the scratch a function is given, and so of every slot.
pub const ALIGN: i64 = 64;
/// The registers of lanes one interchanged tile holds (`kHostLoopRegisters`).
const LOOP_REGISTERS: i64 = 8;
/// The widest vector the host spells (AVX-512), in bytes.
const WIDEST_VECTOR_BYTES: i64 = 64;
/// The most samples of one chunk of the split's trip loop (`kHostChunk` times `kHostChunkVectors`) of any target the host spells.
const CHUNK_SAMPLES_MAX: i64 = 8 * 4;
/// The samples of a block of lane guards (`kHostLaneBlock`).
const GUARD_BLOCK_SAMPLES: i64 = 64;
/// The word that opens a host function in the text.
const FUNCTION_OPEN: &str = "extern \"C\" void ";
/// The name of the scratch the function is given.
const SCRATCH: &str = "hawk_scratch";

/// What the text leaves open when a slot's size is modelled.
pub struct Model {
    /// The bytes of the unit's real.
    pub real_bytes: i64,
    /// The samples of one chunk's vector set (`kHostChunk * kHostChunkVectors`) of the target the build states; the widest when it
    /// states none.
    pub chunk_base: i64,
    /// The bytes of one vector register of the target.
    pub vector_bytes: i64,
}

impl Model {
    /// The model of a unit of the vector instruction set `isa` (as the machine facts name it) and a real of `real_bytes`.
    pub fn of(isa: Option<&str>, real_bytes: i64) -> Model {
        let chunk_base = match isa {
            Some("neon") => 2 * 4,
            Some("sse2") => 2,
            Some("avx2") => 4,
            Some("avx512") => 8,
            _ => CHUNK_SAMPLES_MAX,
        };
        Model {
            real_bytes,
            chunk_base,
            vector_bytes: vector_bytes(isa),
        }
    }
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

/// The bytes of one element of the type spelled `ty`; none for a type the model does not know.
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

/// The slot line of an array of `count` elements of `ty` (a constant expression over `hawk_tile` and `hawk_w`), zero-filled when
/// `zero`.
pub fn array(ty: &str, name: &str, count: &str, zero: bool) -> String {
    Slot {
        array: true,
        ty: ty.to_string(),
        name: name.to_string(),
        count: count.to_string(),
        init: if zero { Init::Zero } else { Init::None },
    }
    .line()
}

/// The slot line of the matrix item type `ty` named `name`, read from a row of lanes as `value`: its bytes are the type's
/// elements. The layout keeps it a value of the function when it is no wider than the wing's stack bound. None when `ty` is not
/// an item type.
pub fn item(ty: &str, name: &str, value: &str) -> Option<String> {
    item_slot(ty, name, Init::Load(value.to_string()))
}

/// The slot line of the matrix item type `ty` that `value` makes and the statement puts into the lane row `row` as `held`. None
/// when `ty` is not an item type.
pub fn put(ty: &str, held: &str, row: &str, value: &str) -> Option<String> {
    item_slot(ty, held, Init::Put(row.to_string(), value.to_string()))
}

/// The slot line of the item type `ty` named `name`, with the initialiser `init`; none when `ty` is not an item type.
fn item_slot(ty: &str, name: &str, init: Init) -> Option<String> {
    let args = ty.strip_prefix("aether::Item<")?.strip_suffix('>')?;
    let mut parts = args.split(',').map(str::trim);
    let element = parts.next()?;
    let count: Vec<&str> = parts.collect();
    Some(
        Slot {
            array: false,
            ty: ty.to_string(),
            name: name.to_string(),
            count: format!("{}*{element}", count.join("*")),
            init,
        }
        .line(),
    )
}

/// The most bytes the rows of one function may take together for the function to keep them as locals (see `lay_out_function`).
const STAY_SUM_MAX: i64 = 32 * 1024;

/// The line a narrow load or put of a slot is written as, when it stays a value of the function.
fn staying(slot: &Slot, indent: &str) -> Option<String> {
    match &slot.init {
        Init::Load(value) => Some(format!(
            "{indent}const {} {} = {value};",
            slot.ty, slot.name
        )),
        Init::Put(row, value) => Some(format!(
            "{indent}hawk_abi::lane_put<hawk_tile>({row}, hawk_t, {}({value}));",
            slot.ty
        )),
        _ => None,
    }
}

/// The tile one function's text states for its interchanged loops, in samples, and the lanes of its chunk; both 0 when it states
/// none.
struct Sizes {
    /// The samples of one interchanged tile.
    tile: i64,
    /// The samples one chunk of the interchanged loop advances together.
    chunk: i64,
}

impl Sizes {
    /// The sizes the function text states (the host's constants count at their widest).
    fn of(function: &[&str], model: &Model) -> Sizes {
        let widest = widest_loop_tile(model.vector_bytes, model.real_bytes);
        let mut sizes = Sizes { tile: 0, chunk: 0 };
        for line in function.iter().map(|l| l.trim()) {
            if let Some(rest) = line.strip_prefix("constexpr aether::offset_t hawk_tile =") {
                let rest = rest.trim_end_matches(';').trim();
                sizes.tile = if rest.contains("kHostLoopTile") {
                    // `kHostLoopTile` or `kHostLoopTile < cap ? kHostLoopTile : cap`
                    rest.split_once('<')
                        .and_then(|(_, cap)| cap.split_whitespace().next()?.parse::<i64>().ok())
                        .map_or(widest, |cap| cap.min(widest))
                } else {
                    rest.parse().unwrap_or(0)
                };
            } else if let Some(rest) = line.strip_prefix("constexpr aether::offset_t hawk_w =") {
                let vectors = rest
                    .trim_end_matches(';')
                    .rsplit('*')
                    .next()
                    .and_then(|n| n.trim().parse::<i64>().ok())
                    .unwrap_or(1);
                sizes.chunk = model.chunk_base * vectors;
            }
        }
        sizes
    }

    /// The value of a count expression: whole numbers and the names the text leaves open, joined by `*` and `+`.
    fn value(&self, expr: &str, model: &Model) -> Option<i64> {
        let mut total = 0i64;
        for sum in expr.split('+') {
            let mut product = 1i64;
            for factor in sum.split('*') {
                product *= match factor.trim() {
                    t if element_bytes(t, model.real_bytes).is_some() => {
                        element_bytes(t, model.real_bytes)?
                    }
                    "hawk_tile" => self.tile,
                    "hawk_w" => self.chunk,
                    "hawk_abi::kHostLaneBlock" => GUARD_BLOCK_SAMPLES,
                    n => n.parse::<i64>().ok()?,
                };
            }
            total += product;
        }
        Some(total)
    }
}

/// The indent of a line.
fn indent_of(line: &str) -> &str {
    &line[..line.len() - line.trim_start().len()]
}

/// The bytes the model gives a slot.
fn modelled(slot: &Slot, sizes: &Sizes, model: &Model) -> Result<i64, Refusal> {
    let bad = |what: &str| {
        nib(format!(
            "host scratch: {what} of {} is not one the writer can size",
            slot.name
        ))
    };
    if !slot.array {
        return sizes
            .value(&slot.count, model)
            .ok_or_else(|| bad("the bytes"));
    }
    let element =
        element_bytes(&slot.ty, model.real_bytes).ok_or_else(|| bad("the element type"))?;
    let count = sizes
        .value(&slot.count, model)
        .ok_or_else(|| bad("the count"))?;
    Ok(element * count)
}

/// The lines that declare a slot at `offset` of `bytes` (rounded to the alignment): the checks, the object, its fill.
fn declaration(slot: &Slot, (offset, bytes): (i64, i64), indent: &str) -> Vec<String> {
    let place = format!("::new (hawk_abi::scratch_at({SCRATCH}, {offset}))");
    let name = &slot.name;
    // an object's type is named once, as an alias: it may be a type only the value's expression spells (`decltype`)
    let ty = if slot.array {
        slot.ty.clone()
    } else {
        format!("hawk_type_{name}")
    };
    let shape = if slot.array {
        format!("{ty}[{}]", slot.count)
    } else {
        ty.clone()
    };
    let mut lines = vec![];
    if !slot.array {
        lines.push(format!("{indent}using {ty} = {};", slot.ty));
    }
    lines.push(format!(
        "{indent}static_assert(sizeof({shape}) <= {bytes} && alignof({ty}) <= {ALIGN} && std::is_trivially_destructible_v<{ty}>, \"host scratch: {name} does not fit its slot\");"
    ));
    lines.push(format!(
        "{indent}static_assert({} <= hawk_scratch_total, \"host scratch: the layout passes the stated bytes\");",
        offset + bytes
    ));
    if slot.array {
        let count = &slot.count;
        lines.push(format!(
            "{indent}{ty}* const {name} = {place} {ty}[{count}];"
        ));
        if slot.init == Init::Zero {
            lines.push(format!(
                "{indent}for (std::size_t hawk_z = 0; hawk_z < {count}; ++hawk_z) {name}[hawk_z] = {ty}();"
            ));
        }
        return lines;
    }
    let built = match &slot.init {
        Init::From(value) | Init::Var(value) | Init::Load(value) | Init::Put(_, value) => {
            format!("({value})")
        }
        Init::Zero => "()".into(),
        Init::None => String::new(),
    };
    lines.push(format!("{indent}{ty}& {name} = *{place} {ty}{built};"));
    if let Init::Put(row, _) = &slot.init {
        lines.push(format!(
            "{indent}hawk_abi::lane_put<hawk_tile>({row}, hawk_t, {name});"
        ));
    }
    lines
}

/// The lines that declare a slot as a local of the function: an array as it was written before scratch (aligned, zero-filled
/// with `= {}` when asked), a value or a factor struct as its own object, with the size the writer modelled checked by the
/// compiler.
fn local(slot: &Slot, bytes: i64, indent: &str) -> Vec<String> {
    let name = &slot.name;
    if let Some(stays) = staying(slot, indent) {
        return vec![stays];
    }
    if slot.array {
        let (ty, count) = (&slot.ty, &slot.count);
        let fill = if slot.init == Init::Zero { " = {}" } else { "" };
        return vec![
            format!("{indent}alignas({ALIGN}) {ty} {name}[{count}]{fill};"),
            format!(
                "{indent}static_assert(sizeof({ty}[{count}]) <= {bytes}, \"host scratch: {name} is larger than the writer modelled\");"
            ),
        ];
    }
    let (Init::From(value) | Init::Var(value) | Init::Load(value) | Init::Put(_, value)) =
        &slot.init
    else {
        return vec![
            format!("{indent}{} {name};", slot.ty),
            format!(
                "{indent}static_assert(sizeof({}) <= {bytes}, \"host scratch: {name} is larger than the writer modelled\");",
                slot.ty
            ),
        ];
    };
    // a value of a type only its expression spells (`decltype`) is an `auto` local, as it was written before scratch
    let ty = if slot.ty.contains("decltype(") {
        "auto"
    } else {
        &slot.ty
    };
    // a variable a later line assigns is not a constant
    let constant = if matches!(slot.init, Init::Var(_)) {
        ""
    } else {
        "const "
    };
    vec![
        format!("{indent}{constant}{ty} {name} = {value};"),
        format!(
            "{indent}static_assert(sizeof({name}) <= {bytes}, \"host scratch: {name} is larger than the writer modelled\");"
        ),
    ]
}

/// The lines of one host function with its slots laid out; the bytes its layout takes.
///
/// The rule: a row that is a value (an object, not an array) of at most the wing's `stack_value_bytes` is always a local of the
/// function: the compiler keeps such a value in registers and splits it, which forcing it through memory would stop, and a
/// function with very many of them would then take the compiler's instruction selection a time that grows with the square of its
/// size. Only the arrays are subject to the budget: when the arrays of the function together take at most `STAY_SUM_MAX` bytes
/// they are locals too, and otherwise each takes a slot at the next offset of the function's scratch, as does an object wider
/// than the wing keeps. A function whose rows of every kind together take at most `STAY_SUM_MAX` keeps them all as locals and
/// needs no scratch. The sums are the bytes the writer models for the rows; the compiler checks each row's size against it. They
/// count the rows, not the function's frame, which the compiler's own temporaries and spills also fill.
fn lay_out_function(function: &[&str], model: &Model) -> Result<(Vec<String>, i64), Refusal> {
    let sizes = Sizes::of(function, model);
    let mut rows = vec![];
    let (mut every_row, mut arrays) = (0i64, 0i64);
    for line in function {
        if let Some(slot) = Slot::of_line(line) {
            let bytes = modelled(&slot, &sizes, model)?;
            every_row += bytes;
            if slot.array {
                arrays += bytes;
            }
            rows.push(bytes);
        }
    }
    let all_fit = every_row <= STAY_SUM_MAX;
    let arrays_fit = arrays <= STAY_SUM_MAX;
    let value_bytes = <crate::Host as aether_writers::unit::wing::Wing>::FACTS.stack_value_bytes;
    let mut rows = rows.into_iter();
    let mut out = vec![];
    let mut cursor = 0i64;
    let mut opened = false;
    for line in function {
        if !opened && line.trim() == "{" {
            opened = true;
            out.push((*line).to_string());
            out.push(format!("    (void){SCRATCH};"));
            continue;
        }
        let Some(slot) = Slot::of_line(line) else {
            out.push((*line).to_string());
            continue;
        };
        let modelled = rows.next().unwrap_or(0);
        let stays = if slot.array {
            arrays_fit
        } else {
            all_fit || modelled <= value_bytes
        };
        if stays {
            out.extend(local(&slot, modelled, indent_of(line)));
            continue;
        }
        let bytes = (modelled + ALIGN - 1) / ALIGN * ALIGN;
        out.extend(declaration(&slot, (cursor, bytes), indent_of(line)));
        cursor += bytes;
    }
    Ok((out, cursor))
}

/// The text with every slot line replaced by its declaration, each host function laid out on its own, and the unit's bytes: the
/// largest layout of any of its functions. The text states them as `<entry>_scratch_bytes`, which every function's layout is
/// checked against.
///
/// # Errors
/// A slot the model cannot size, and a slot line outside a host function, are refused by name.
pub fn lay_out(text: &str, entry: &str, model: &Model) -> Result<(String, i64), Refusal> {
    let lines: Vec<&str> = text.lines().collect();
    let starts: Vec<usize> = (0..lines.len())
        .filter(|&k| lines[k].starts_with(FUNCTION_OPEN))
        .collect();
    let Some(&first) = starts.first() else {
        return Err(nib("host scratch: the text has no host function"));
    };
    let mut out: Vec<String> = lines[..first].iter().map(|l| (*l).to_string()).collect();
    if let Some(slot) = lines[..first].iter().find_map(|l| Slot::of_line(l)) {
        return Err(nib(format!(
            "host scratch: {} is declared outside a host function, which has no scratch to hold it",
            slot.name
        )));
    }
    let mut total = 0i64;
    let mut laid = vec![];
    for (k, &start) in starts.iter().enumerate() {
        let end = starts.get(k + 1).copied().unwrap_or(lines.len());
        let (function, bytes) = lay_out_function(&lines[start..end], model)?;
        total = total.max(bytes);
        laid.extend(function);
    }
    out.push(format!(
        "constexpr std::uint64_t hawk_scratch_total = {total};"
    ));
    out.push(format!(
        "extern \"C\" const std::uint64_t {entry}_scratch_bytes = hawk_scratch_total;"
    ));
    out.extend(laid);
    let mut text = out.join("\n");
    if !lines.is_empty() {
        text.push('\n');
    }
    Ok((text, total))
}

#[cfg(test)]
mod tests {
    use super::*;

    const NEON: fn() -> Model = || Model::of(Some("neon"), 8);

    /// Oracle: two slots of one function are laid out one after the other at the alignment, and the unit's bytes are the sum.
    #[test]
    fn slots_of_a_function_follow_each_other_at_the_alignment() {
        let text = format!(
            "{open}k_host(void* const* params,\n    void* __restrict hawk_scratch)\n{{\n{a}\n{b}\n}}\n",
            open = FUNCTION_OPEN,
            a = array("Real", "x", "4096", false),
            b = array("Real", "y", "8", true),
        );
        let (laid, total) = lay_out(&text, "k_host", &NEON()).unwrap();
        assert_eq!(total, 32768 + 64);
        assert!(
            laid.contains("scratch_at(hawk_scratch, 0)) Real[4096]"),
            "{laid}"
        );
        assert!(
            laid.contains("scratch_at(hawk_scratch, 32768)) Real[8]"),
            "{laid}"
        );
        assert!(
            laid.contains("k_host_scratch_bytes = hawk_scratch_total"),
            "{laid}"
        );
    }

    /// Oracle: a slot outside a host function, and an element type the model does not know, are refused by name.
    #[test]
    fn a_slot_the_layout_cannot_place_is_refused_by_name() {
        let line = array("Real", "x", "4", false);
        let outside = format!("{line}\n{FUNCTION_OPEN}k_host(void* hawk_scratch)\n{{\n}}\n");
        assert!(lay_out(&outside, "k_host", &NEON())
            .unwrap_err()
            .reason
            .contains("outside a host function"));
        let odd = format!(
            "{FUNCTION_OPEN}k_host(void* hawk_scratch)\n{{\n{}\n}}\n",
            array("Odd", "y", "4", false)
        );
        assert!(lay_out(&odd, "k_host", &NEON())
            .unwrap_err()
            .reason
            .contains("y"));
    }
    /// The text of one host function holding the given slot lines.
    fn function_of(slots: &[String]) -> String {
        format!(
            "{open}k_host(void* const* params,\n    void* __restrict hawk_scratch)\n{{\n{}\n}}\n",
            slots.join("\n"),
            open = FUNCTION_OPEN
        )
    }

    /// Oracle: by hand, an item of 8 reals of 8 bytes is 64 bytes, within the host's 256: it is a value of the function (a load
    /// as `const T name = value;`, a put as the lane put of `T(value)`), and the function needs no scratch.
    #[test]
    fn an_item_row_within_the_stack_bound_stays_a_value_and_needs_no_scratch() {
        let ty = "aether::Item<Real, 8>";
        let text = function_of(&[
            item(ty, "hawk_v1_x", "load_x()").unwrap(),
            put(ty, "hawk_pv_row", "row", "hawk_v1_x").unwrap(),
        ]);
        let (laid, total) = lay_out(&text, "k_host", &NEON()).unwrap();
        assert_eq!(total, 0, "{laid}");
        assert!(
            laid.contains("const aether::Item<Real, 8> hawk_v1_x = load_x();"),
            "{laid}"
        );
        assert!(
            laid.contains(
                "hawk_abi::lane_put<hawk_tile>(row, hawk_t, aether::Item<Real, 8>(hawk_v1_x));"
            ),
            "{laid}"
        );
        assert!(!laid.contains("scratch_at"), "{laid}");
        assert!(
            laid.contains("k_host_scratch_bytes = hawk_scratch_total"),
            "{laid}"
        );
    }

    /// Oracle: the bound is the wing's 256 bytes: an item of 256 bytes stays, one of 257 takes a slot of 320 bytes (rounded to the
    /// alignment) and states it.
    #[test]
    fn an_item_row_of_257_bytes_takes_a_slot_and_one_of_256_stays() {
        let at = |bytes: i64| {
            let ty = format!("aether::Item<std::uint8_t, {bytes}>");
            // a first row of 33,000 bytes puts the function past the sum it keeps whole
            let text = function_of(&[
                object_of("big", 33_000, Init::None),
                item(&ty, "x", "load()").unwrap(),
            ]);
            lay_out(&text, "k_host", &NEON()).unwrap()
        };
        let (kept, none) = at(256);
        assert_eq!(none, 33_024, "{kept}");
        assert!(
            kept.contains("const aether::Item<std::uint8_t, 256> x = load();"),
            "{kept}"
        );
        let (slot, total) = at(257);
        assert_eq!(total, 33_024 + 320, "{slot}");
        assert!(
            slot.contains("scratch_at(hawk_scratch, 33024)) hawk_type_x(load())"),
            "{slot}"
        );
    }

    /// Oracle: by hand, 300 values of 256 bytes are 76,800 bytes and one array of 40,000 bytes: past the 32 KiB, yet every value is
    /// a local of the function (none is written through the scratch, whatever the rows total) and only the array takes a slot, so
    /// the unit states the array's 40,000 bytes (to the alignment) and nothing for the values.
    #[test]
    fn values_past_the_sum_stay_locals_and_only_arrays_take_slots() {
        let mut slots: Vec<String> = (0..300)
            .map(|k| object_of(&format!("x{k}"), 256, Init::From("make()".into())))
            .collect();
        slots.push(array("std::uint8_t", "big", "40000", false));
        let (laid, total) = lay_out(&function_of(&slots), "k_host", &NEON()).unwrap();
        assert_eq!(total, 40_000, "{laid}");
        assert_eq!(
            laid.matches("const aether::Item<std::uint8_t, 256> x")
                .count(),
            300,
            "{laid}"
        );
        assert_eq!(laid.matches("::new (hawk_abi::scratch_at").count(), 1);
        assert!(
            laid.contains("scratch_at(hawk_scratch, 0)) std::uint8_t[40000]"),
            "{laid}"
        );
    }

    /// Oracle: by hand, the arrays of a function take 8,192 bytes and its values 40,000: the rows together are past the 32 KiB, the
    /// arrays alone are under it, so the arrays are locals as well and the function needs no scratch.
    #[test]
    fn arrays_that_fit_alone_are_locals_beside_values_that_do_not() {
        let mut slots: Vec<String> = (0..150)
            .map(|k| object_of(&format!("x{k}"), 256, Init::From("make()".into())))
            .collect();
        slots.push(array("Real", "mid", "1024", true));
        let (laid, total) = lay_out(&function_of(&slots), "k_host", &NEON()).unwrap();
        assert_eq!(total, 0, "{laid}");
        assert!(!laid.contains("scratch_at"), "{laid}");
        assert!(laid.contains("alignas(64) Real mid[1024] = {};"), "{laid}");
    }

    /// An object slot of `bytes` modelled bytes of the item type of that many bytes, built from nothing the layout reads.
    fn object_of(name: &str, bytes: i64, init: Init) -> String {
        Slot {
            array: false,
            ty: format!("aether::Item<std::uint8_t, {bytes}>"),
            name: name.to_string(),
            count: format!("{bytes}"),
            init,
        }
        .line()
    }

    /// Oracle: by hand, ten rows of 768 bytes are 7,680 bytes, under the 32 KiB the function may keep; every one is a local of
    /// the function and the function needs 0 bytes of scratch, though each is past the 256 bytes of a single stay.
    #[test]
    fn a_function_whose_rows_together_fit_keeps_every_row_a_local() {
        let slots: Vec<String> = (0..10)
            .map(|k| object_of(&format!("x{k}"), 768, Init::From("make()".into())))
            .collect();
        let (laid, total) = lay_out(&function_of(&slots), "k_host", &NEON()).unwrap();
        assert_eq!(total, 0, "{laid}");
        assert!(!laid.contains("scratch_at"), "{laid}");
        assert!(
            laid.contains("const aether::Item<std::uint8_t, 768> x0 = make();"),
            "{laid}"
        );
        assert!(
            laid.contains("k_host_scratch_bytes = hawk_scratch_total"),
            "{laid}"
        );
    }

    /// Oracle: by hand, 32 rows of 1,024 bytes and one of 1 byte are 32,769 bytes, one past the 32 KiB: the function is laid out
    /// as it was, the 1,024-byte rows in slots and the 1-byte row a value.
    #[test]
    fn a_function_whose_rows_sum_past_the_cap_is_laid_out_in_slots() {
        let mut slots: Vec<String> = (0..32)
            .map(|k| object_of(&format!("x{k}"), 1024, Init::From("make()".into())))
            .collect();
        slots.push(item("aether::Item<std::uint8_t, 1>", "tiny", "load()").unwrap());
        let (laid, total) = lay_out(&function_of(&slots), "k_host", &NEON()).unwrap();
        assert_eq!(total, 32 * 1024, "{laid}");
        assert_eq!(
            laid.matches("::new (hawk_abi::scratch_at").count(),
            32,
            "{laid}"
        );
        assert!(
            laid.contains("const aether::Item<std::uint8_t, 1> tiny = load();"),
            "{laid}"
        );
    }

    /// Oracle: an array and a factor struct are rows like a value: under the cap they are locals, the array as it was written
    /// before scratch (aligned, zero-filled with `= {}`) and the struct left unset for the library call that fills it.
    #[test]
    fn an_array_and_a_factor_struct_stay_under_the_rule_like_a_value() {
        let factor = Slot {
            array: false,
            ty: "aether::linalg::Cholesky<Real, 5>".into(),
            name: "hawk_lf0".into(),
            count: "256".into(),
            init: Init::None,
        }
        .line();
        let slots = [
            array("Real", "hawk_on", "10", true),
            array("Real", "hawk_tg", "10", false),
            factor,
        ];
        let (laid, total) = lay_out(&function_of(&slots), "k_host", &NEON()).unwrap();
        assert_eq!(total, 0, "{laid}");
        assert!(
            laid.contains("alignas(64) Real hawk_on[10] = {};"),
            "{laid}"
        );
        assert!(laid.contains("alignas(64) Real hawk_tg[10];"), "{laid}");
        assert!(
            laid.contains("aether::linalg::Cholesky<Real, 5> hawk_lf0;"),
            "{laid}"
        );
        assert!(!laid.contains("scratch_at"), "{laid}");
    }
}
