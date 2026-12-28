//! The layout of the held planes `hd<k>`: how the sample's own value in a held plane is bound and how one of its elements is
//! spelled. A writer whose wing runs one sample per thread (the device writer) keeps every held plane ELEMENT-MAJOR, element
//! `k` of the sample `i` at `k * pitch + i`, so the lanes of a warp, adjacent samples, read one line per element; every other
//! writer keeps them CONTIGUOUS, the sample's slice at `i * size`. The pitch is the plane's own slice count,
//! `lut_hd<k>.extent(1)`, never the launch's. Every site that binds a held value or spells one of its elements asks here, so
//! no site decides the layout for itself.
use super::frame::namer::NameKind;
use super::Frame;
use aether_contract::names::binding_name;
use aether_contract::refuse::{fault, nib, Refusal};
use raptor_door::safe::RxCtxPtr;

/// A held value bound in its plane: the name the text reads it by and the binding of its plane.
pub(crate) struct HeldSlice {
    /// The name the text reads the value by: the item of its slice, or the proxy of its column of the element-major view.
    pub name: String,
    /// The binding of the held plane (`lut_hd<k>`).
    pub plane: String,
    /// The value's shape, whose row-major order numbers its elements.
    pub shape: Vec<usize>,
    /// The value's first element in the sample's slice: zero, or a part's place among the parts of a held factorisation.
    pub offset: usize,
}

/// The unit's own slice of a held plane, in both layouts: the sample of a unit or stage over the samples, the key of a stage
/// over keys, zero for a stage that runs once. Every entry binds `i` so: a once stage is launched over the range `(0, 1)` (or
/// binds the sample zero itself) and a stage over keys over `(0, keys)`, so the index stays below the plane's slice count. A
/// persistent entry claims samples and a tile runs several, each binding its own `i`.
const UNIT_SAMPLE: &str = "i";

/// Whether the frame keeps held planes element-major: the layout its stage states to the held plan.
fn element_major(f: &Frame) -> bool {
    f.held_stage().layout == raptor_door::decl::RW_HELD_ELEMENT_MAJOR
}

/// Declares the value at `p` as the sample's own value in the held plane at `leaf`, written and read where it lies
/// (`hawk_<plane>_<position>`); returns its name. Contiguous, the item of the sample's slice; element-major, the named view of
/// the plane in the value's shape and then its proxy at the sample (a proxy holds its view by reference, so the view is a
/// named local declared first, never a temporary).
pub(super) fn held_bind(f: &mut Frame, p: usize, resident: usize) -> Result<String, Refusal> {
    let (leaf, sample) = (f.opp(resident)[1], UNIT_SAMPLE);
    let name = super::values::text_field(f.ctx(), f.node(leaf).h, "name")?;
    let plane = binding_name("lookup", 0, &name)?;
    let text = format!("hawk_{name}_{p}");
    // the binding reads the plane and the sample index alone: the names the value's own line reads stay pending for it
    let pending = f.table.take_reads();
    if element_major(f) {
        refuse_unshaped(f, &name)?;
        let ty = f.node(p).ty.clone();
        let extents = format!(
            "aether::extents<{}, aether::dyn>",
            super::linalg::extents(&ty.shape)
        );
        let view = format!("{text}_v");
        let value = format!(
            "aether::View<{}, {extents}, aether::layout_right>({plane}.data(), aether::layout_right::mapping<{extents}>({extents}({plane}.extent(1))), {plane}.device())",
            crate::spell::element_type(&ty.dtype)?
        );
        f.declare_var(
            super::Name::new(view.clone(), NameKind::LeafView),
            "auto".into(),
            Some(&value),
        );
        f.declare_var(
            super::Name::new(text.clone(), NameKind::LeafView),
            "auto".into(),
            Some(&format!("{view}[{sample}]")),
        );
    } else {
        let base = super::team::slice_base(
            &format!("{sample}.global()"),
            super::linalg::slice_size(f, &name)?,
        );
        let item = super::linalg::item_type(f, p)?;
        f.declare_var(
            super::Name::new(text.clone(), NameKind::LeafView),
            format!("{item}&"),
            Some(&format!("aether::itemAt<{item}>({plane}.data() + {base})")),
        );
    }
    for read in pending {
        f.table.add_read(&read)
    }
    let shape = f.node(p).ty.shape.clone();
    f.held_slices.push(HeldSlice {
        name: text.clone(),
        plane,
        shape,
        offset: 0,
    });
    Ok(text)
}

/// One part of a held factorisation: the struct's field it is, the plane it lies in (its place among the `resident` op's
/// leaves after the factorisation: real, int32, work), its first element in the plane's slice and its shape.
struct FactorPart {
    /// The struct's field, or `s` for the work part.
    field: &'static str,
    /// The place of its plane among the `resident` op's leaves.
    plane: usize,
    /// Its first element in the plane's slice.
    offset: usize,
    /// Its shape.
    shape: Vec<usize>,
}

/// The fields of the library's factorisation struct `structure`, in the order the struct takes its storage.
fn struct_fields(structure: &str) -> Result<&'static [&'static str], Refusal> {
    Ok(match structure {
        "Lu" => &["a", "ints"],
        "Cholesky" => &["l", "ints"],
        "Eigh" => &["w", "v", "ints"],
        "EighValues" => &["w", "ints"],
        other => return Err(nib(format!("a held factorisation of the struct {other}"))),
    })
}

/// The parts of the factorisation struct `structure` of order `n` held by the core's rows `row` of its table of held parts
/// (`LINALG_HELD_PARTS`: kind, part, plane, extent), in the order the struct takes its storage, then the work part `s`, which
/// only the call that makes it reads. A plane's parts follow one another in the table's order; a real part is the struct's
/// field of its name, and the struct's `ints` is the whole int32 plane, its status word last as the library keeps it.
fn factor_parts(
    ctx: RxCtxPtr,
    row: &str,
    structure: &str,
    n: usize,
) -> Result<Vec<FactorPart>, Refusal> {
    let table = crate::ir::core_names(ctx, "LINALG_HELD_PARTS")?;
    let malformed = || {
        fault(
            "the core's LINALG_HELD_PARTS is not rows of kind, part, plane and extent".to_string(),
        )
    };
    if table.len() % 4 != 0 {
        return Err(malformed());
    }
    let (mut parts, mut taken) = (Vec::<FactorPart>::new(), [0usize; 3]);
    let mut last_int = "";
    for entry in table.chunks(4).filter(|entry| entry[0] == row) {
        let plane = ["real", "int32", "work"]
            .iter()
            .position(|&class| class == entry[2])
            .ok_or_else(malformed)?;
        let extent = match entry[3].as_str() {
            "n*n" => vec![n, n],
            "n" => vec![n],
            "1" => vec![1],
            _ => return Err(malformed()),
        };
        let size: usize = extent.iter().product();
        if plane == 1 {
            last_int = &entry[1];
        } else {
            let field = match entry[1].as_str() {
                "a" => "a",
                "l" => "l",
                "v" => "v",
                "w" => "w",
                "s" => "s",
                other => return Err(nib(format!("a held {structure} with the part {other}"))),
            };
            parts.push(FactorPart {
                field,
                plane,
                offset: taken[plane],
                shape: extent,
            });
        }
        taken[plane] += size;
    }
    if last_int != "info" {
        return Err(nib(format!(
            "a held {structure} whose int32 plane does not end in its status"
        )));
    }
    parts.push(FactorPart {
        field: "ints",
        plane: 1,
        offset: 0,
        shape: vec![taken[1]],
    });
    let mut ordered = vec![];
    for field in struct_fields(structure)?.iter().chain(&["s"]) {
        match parts.iter().position(|part| part.field == *field) {
            Some(k) => ordered.push(parts.remove(k)),
            None if *field == "s" => {}
            None => return Err(nib(format!("a held {structure} without its part {field}"))),
        }
    }
    if let Some(extra) = parts.first() {
        return Err(nib(format!(
            "a held {structure} with the part {}",
            extra.field
        )));
    }
    Ok(ordered)
}

/// The elements the held factorisation at `p`, of the struct `structure`, takes in the slice of each of its planes, by the
/// plane's place among its `resident` op's leaves.
pub(super) fn factor_plane_sizes(
    ctx: RxCtxPtr,
    (row, structure): (&str, &str),
    n: usize,
) -> Result<Vec<usize>, Refusal> {
    let mut sizes = vec![];
    for part in factor_parts(ctx, row, structure, n)? {
        if sizes.len() <= part.plane {
            sizes.resize(part.plane + 1, 0);
        }
        let end = part.offset + part.shape.iter().product::<usize>();
        sizes[part.plane] = sizes[part.plane].max(end);
    }
    Ok(sizes)
}

/// Declares the factorisation struct `structure<elem, n>` of the value at `p` over the sample's slices of the held planes
/// of the held `resident` op (real, int32, then work, after the factorisation and before its sample, when it names one), as the held plan placed its parts; returns the struct's name and the work part's text,
/// if the struct has one. Contiguous, each part is the item of its place in the slice; element-major, the proxy of a named
/// view of its plane at the sample. The struct and its views read the planes and the sample index alone, so a step binds
/// them again and reads the factor in place.
pub(super) fn held_factor_bind(
    f: &mut Frame,
    (row, structure, n, elem): (&str, &str, usize, &str),
    resident: usize,
) -> Result<(String, Option<String>), Refusal> {
    let sample = UNIT_SAMPLE;
    let leaves = f.opp(resident)[1..].to_vec();
    let name = f.names.factor().text;
    let pending = f.table.take_reads();
    let (mut types, mut values, mut work) = (vec![], vec![], None);
    for part in factor_parts(f.ctx(), row, structure, n)? {
        let leaf = *leaves.get(part.plane).ok_or_else(|| {
            nib(format!(
                "a held {structure} without its plane {} of real, int32 and work",
                part.plane
            ))
        })?;
        let plane_name = super::values::text_field(f.ctx(), f.node(leaf).h, "name")?;
        let plane = binding_name("lookup", 0, &plane_name)?;
        let element = if part.field == "ints" {
            "std::int32_t"
        } else {
            elem
        };
        let dims = super::linalg::extents(&part.shape);
        let storage = if element_major(f) {
            refuse_unshaped(f, &plane_name)?;
            let extents = format!("aether::extents<{dims}, aether::dyn>");
            let start = match part.offset {
                0 => format!("{plane}.data()"),
                k => format!("{plane}.data() + {k} * {plane}.extent(1)"),
            };
            let view = format!("{name}_{}_v", part.field);
            let value = format!(
                "aether::View<{element}, {extents}, aether::layout_right>({start}, aether::layout_right::mapping<{extents}>({extents}({plane}.extent(1))), {plane}.device())"
            );
            f.declare_var(
                super::Name::new(view.clone(), NameKind::LeafView),
                "auto".into(),
                Some(&value),
            );
            types.push(format!("decltype({view}[{sample}])"));
            format!("{view}[{sample}]")
        } else {
            let size = super::linalg::slice_size(f, &plane_name)?;
            let base = super::team::slice_base(&format!("{sample}.global()"), size);
            let item = format!("aether::Item<{element}, {dims}>");
            types.push(format!("{item}&"));
            let offset = match part.offset {
                0 => String::new(),
                k => format!(" + {k}"),
            };
            format!("aether::itemAt<{item}>({plane}.data() + {base}{offset})")
        };
        if part.field == "s" {
            types.pop();
            work = Some(storage);
            continue;
        }
        values.push(storage);
        f.held_slices.push(HeldSlice {
            name: format!("{name}.{}", part.field),
            plane,
            shape: part.shape,
            offset: part.offset,
        });
    }
    let value = format!(
        "aether::linalg::{structure}<{elem}, {n}, {}>{{{}}}",
        types.join(", "),
        values.join(", ")
    );
    f.declare_var(
        super::Name::new(name.clone(), NameKind::LeafView),
        "auto".into(),
        Some(&value),
    );
    for read in pending {
        f.table.add_read(&read)
    }
    Ok((name, work))
}

/// Refuses a held plane whose slot is not one slice of the plane, `[size]`: the element-major view reads its pitch as the
/// slot's second extent, which only that shape makes the plane's slice count.
fn refuse_unshaped(f: &Frame, name: &str) -> Result<(), Refusal> {
    let size = super::linalg::slice_size(f, name)?;
    let slots = f
        .unit
        .walk
        .as_ref()
        .map(|w| w.slots.as_slice())
        .unwrap_or_default();
    let slot = slots.iter().find(|s| s.name == name);
    match slot {
        Some(slot) if slot.shape == [size as i64] => Ok(()),
        _ => Err(nib(format!(
            "the held plane '{name}' has no slot of its slice's shape [{size}]: its pitch cannot be read from it"
        ))),
    }
}

/// Whether `name` is a held value `held_bind` declared.
pub(super) fn is_held_slice(f: &Frame, name: &str) -> bool {
    f.held_slices.iter().any(|h| h.name == name)
}

/// Whether `name` is a held value that only its elements, or a library call taking the sample's proxy, can read: a held value
/// of a writer that keeps held planes element-major, which no operator expression of the library takes.
pub(super) fn is_held_proxy(f: &Frame, name: &str) -> bool {
    element_major(f) && is_held_slice(f, name)
}

/// The component `component` (one index per axis) of the held value named `name` in a writer that keeps held planes
/// element-major, read where it lies, as `held_element` reads it at the component's row-major position. None for any other
/// value or writer: a contiguous slice is an item, whose own component reads hold.
pub(super) fn held_component(f: &Frame, name: &str, component: &[usize]) -> Option<String> {
    if !element_major(f) {
        return None;
    }
    let held = f.held_slices.iter().find(|h| h.name == name)?;
    let flat = component
        .iter()
        .zip(&held.shape)
        .fold(0, |k, (&index, &extent)| k * extent + index);
    held_element(f, name, &flat.to_string())
}

/// Element `k` (row-major, flat) of the held value named `name`, only in a writer that keeps held planes element-major (where
/// the value is a proxy, which has no subscript of its own).
pub(super) fn proxy_element(f: &Frame, name: &str, k: &str) -> Option<String> {
    element_major(f).then(|| held_element(f, name, k)).flatten()
}

/// Element `k` (row-major, flat) of the held value named `name`, read or written where it lies: contiguous, the slice item's
/// `data()[k]`; element-major, the plane's own view at `(k, <sample>.global())`. None when `name` is no held value.
pub(super) fn held_element(f: &Frame, name: &str, k: &str) -> Option<String> {
    let held = f.held_slices.iter().find(|h| h.name == name)?;
    Some(if element_major(f) && held.offset > 0 {
        format!(
            "{}({} + {k}, {UNIT_SAMPLE}.global())",
            held.plane, held.offset
        )
    } else if element_major(f) {
        format!("{}({k}, {UNIT_SAMPLE}.global())", held.plane)
    } else {
        format!("{name}.data()[{k}]")
    })
}

/// An array of the body's frame holds the held value at `p`, which no resident, leaf or plane holds: declares
/// `alignas(64) E hawk_fr<k>[size];` where the value's item would be declared (the scope of one run of the body: the sample's
/// iteration, a lambda, a segment, a lane iteration), and `name` as the item over it, a slice a library call fills or a copy
/// writes, read by `data()` as any contiguous slice is. Under `HAWK_FRAME_POISON` the array is filled at its declaration with
/// quiet NaN (an integer with -1), so that a read before a write shows. Returns the name.
///
/// # Errors
/// A writer with no frame (one sample per thread, or an embedded target), and a value made in a group's lane loop, whose
/// iteration is not the value's own.
pub(super) fn frame_item(f: &mut Frame, p: usize, name: super::Name) -> Result<String, Refusal> {
    if f.wing().facts.sample_per_thread || f.unit.build.form.held_frame_bytes.unwrap_or(0) <= 0 {
        return Err(nib(
            "a frame-held value on a writer with no frame: its stage gives the held plan no frame",
        ));
    }
    if f.keyed && !f.group_phase {
        return Err(nib(
            "a frame-held value outside a phase of a keyed group: its text is not one key's iteration, which holds the frame",
        ));
    }
    let ty = f.node(p).ty.clone();
    let element = crate::spell::element_type(&ty.dtype)?;
    let size = f.node(p).numel();
    let in_key = f.group_phase;
    let array = if in_key {
        f.names.key_frame_array(f.phase_index)
    } else {
        f.names.frame_array()
    };
    let item = super::linalg::item_type(f, p)?;
    let pending = f.table.take_reads();
    // the host keeps the array in the thread's scratch (its layout is the host writer's); any other wing declares it
    let in_scratch = f.wing().facts.stack_value_bytes > 0;
    let mut lines = vec![if in_scratch {
        crate::spell::slot::Slot {
            array: true,
            ty: element.clone(),
            name: array.clone(),
            count: size.to_string(),
            init: crate::spell::slot::Init::None,
        }
        .line()
    } else {
        format!("alignas(64) {element} {array}[{size}];")
    }];
    let fill = if ty.dtype.starts_with('f') {
        "static_cast<%E>(__builtin_nan(\"\"))"
    } else {
        "static_cast<%E>(-1)"
    }
    .replace("%E", &element);
    lines.push("#ifdef HAWK_FRAME_POISON".to_string());
    lines.push(if in_scratch {
        format!("for (std::size_t hawk_z = 0; hawk_z < {size}; ++hawk_z) {array}[hawk_z] = {fill};")
    } else {
        format!("for (auto& hawk_p : {array}) hawk_p = {fill};")
    });
    lines.push("#endif".to_string());
    if in_key {
        // the value is made in a phase's lane loop, but the array is the key's: declared at the top of the key iteration
        f.key_arrays.push(super::frame::needs::KeyArray {
            name: array.clone(),
            lines,
        });
    } else {
        for line in lines {
            f.emit(line);
        }
    }
    let text = name.text.clone();
    f.declare_var(
        name,
        format!("{item}&"),
        Some(&format!("aether::itemAt<{item}>({array})")),
    );
    for read in pending {
        f.table.add_read(&read)
    }
    f.held_slices.push(HeldSlice {
        name: text.clone(),
        plane: array,
        shape: ty.shape.clone(),
        offset: 0,
    });
    Ok(text)
}
