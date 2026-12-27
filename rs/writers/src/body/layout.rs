//! The layout of the held planes `hd<k>`: how the sample's own value in a held plane is bound and how one of its elements is
//! spelled. A writer whose wing runs one sample per thread (the device writer) keeps every held plane ELEMENT-MAJOR, element
//! `k` of the sample `i` at `k * pitch + i`, so the lanes of a warp, adjacent samples, read one line per element; every other
//! writer keeps them CONTIGUOUS, the sample's slice at `i * size`. The pitch is the plane's own slice count,
//! `lut_hd<k>.extent(1)`, never the launch's. Every site that binds a held value or spells one of its elements asks here, so
//! no site decides the layout for itself.
use super::frame::namer::NameKind;
use super::Frame;
use aether_contract::names::binding_name;
use aether_contract::refuse::{nib, Refusal};

/// A held value bound in its plane: the name the text reads it by and the binding of its plane.
pub(crate) struct HeldSlice {
    /// The name the text reads the value by: the item of its slice, or the proxy of its column of the element-major view.
    pub name: String,
    /// The binding of the held plane (`lut_hd<k>`).
    pub plane: String,
    /// The value's shape, whose row-major order numbers its elements.
    pub shape: Vec<usize>,
}

/// The index of the unit's own slice of a held plane, in both layouts: the sample of a unit or stage over the samples, the key
/// of a stage over keys, zero for a stage that runs once. Every entry binds `i` so: a once stage is launched over the range
/// `(0, 1)` (or binds the sample zero itself) and a stage over keys over `(0, keys)`, so the index stays below the plane's slice
/// count. A persistent entry claims samples and a tile runs several, each binding its own `i`.
const UNIT_INDEX: &str = "i.global()";

/// Whether the frame's writer keeps held planes element-major.
fn element_major(f: &Frame) -> bool {
    f.wing().facts.sample_per_thread
}

/// Declares the value at `p` as the sample's own value in the held plane at `leaf`, written and read where it lies
/// (`hawk_<plane>_<position>`); returns its name. Contiguous, the item of the sample's slice; element-major, the named view of
/// the plane in the value's shape and then its proxy at the sample (a proxy holds its view by reference, so the view is a
/// named local declared first, never a temporary).
pub(super) fn held_bind(f: &mut Frame, p: usize, leaf: usize) -> Result<String, Refusal> {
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
            super::linalg::element(&ty.dtype)?
        );
        f.declare_var(
            super::Name::new(view.clone(), NameKind::LeafView),
            "auto".into(),
            Some(&value),
        );
        f.declare_var(
            super::Name::new(text.clone(), NameKind::LeafView),
            "auto".into(),
            Some(&format!("{view}[i]")),
        );
    } else {
        let base = super::team::slice_base(UNIT_INDEX, super::linalg::slice_size(f, &name)?);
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
    });
    Ok(text)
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
/// `data()[k]`; element-major, the plane's own view at `(k, i.global())`. None when `name` is no held value.
pub(super) fn held_element(f: &Frame, name: &str, k: &str) -> Option<String> {
    let held = f.held_slices.iter().find(|h| h.name == name)?;
    Some(if element_major(f) {
        format!("{}({k}, {UNIT_INDEX})", held.plane)
    } else {
        format!("{name}.data()[{k}]")
    })
}
