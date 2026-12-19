//! The parameters of an author-form kernel: for each plane, scalar, axis and mask the kernel
//! touches, the role type an author declares it with, read from the facts the nodes state.
use super::graph::Graph;
use crate::ir::refused;
use crate::spell::integers::{integer_type, Text};
use aether_contract::refuse::Refusal;
use raptor_door::safe;

/// How a parameter is declared.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Form {
    /// An axis of the launch: its extent, none when it is known only at run time.
    Axis(Option<i64>),
    /// A value per sample, read: the scalar type.
    PerSample(String),
    /// A value for the whole run, read: the scalar type.
    Uniform(String),
    /// A view of integer indices, read at the sample.
    IndexView,
    /// A lookup plane read at a computed index.
    Table,
    /// A lookup plane of integers read at a computed index.
    IndexTable,
    /// A vector or matrix per sample, read or written: its shape and whether it is written.
    ElementView(Vec<i64>, bool),
    /// A value per sample, written: the scalar type.
    Mutable(String),
    /// A plane updated at a computed index: its element type.
    Updated(String),
    /// The mask of finished samples.
    Terminated,
}

impl Form {
    /// Where the parameter sits in the list: axes, then what is read, then what is written.
    fn rank(&self) -> usize {
        match self {
            Form::Axis(_) => 0,
            Form::PerSample(_)
            | Form::Uniform(_)
            | Form::IndexView
            | Form::Table
            | Form::IndexTable
            | Form::ElementView(_, false) => 1,
            _ => 2,
        }
    }
}

/// One parameter.
#[derive(Clone, Debug)]
pub(super) struct Param {
    /// The name the kernel's planes are bound by.
    pub name: String,
    /// How it is declared.
    pub form: Form,
}

impl Param {
    /// The declaration as written in the parameter list.
    pub fn declaration(&self) -> String {
        let name = &self.name;
        match &self.form {
            Form::Axis(Some(n)) => format!("aether::Axis<{n}> {name}"),
            Form::Axis(None) => format!("aether::Axis<aether::dyn> {name}"),
            Form::PerSample(t) => format!("aether::PerSample<{t}> {name}"),
            Form::Uniform(t) => format!("aether::Uniform<{t}> {name}"),
            Form::IndexView | Form::IndexTable => format!(
                "const aether::View<const std::int32_t, aether::extents<aether::dyn>> {name}"
            ),
            Form::Table => {
                format!("const aether::View<const double, aether::extents<aether::dyn>> {name}")
            }
            Form::ElementView(shape, false) => format!(
                "const aether::View<const double, aether::extents<{}, aether::dyn>> {name}",
                modes(shape)
            ),
            Form::ElementView(shape, true) => format!(
                "aether::View<double, aether::extents<{}, aether::dyn>> {name}",
                modes(shape)
            ),
            Form::Mutable(t) => format!("aether::Mutable<{t}> {name}"),
            Form::Updated(element) => {
                format!("aether::View<{element}, aether::extents<aether::dyn>> {name}")
            }
            Form::Terminated => format!("aether::Terminated {name}"),
        }
    }
}

/// The static modes of an element, as the extents of its view list them before the sample mode.
fn modes(shape: &[i64]) -> String {
    let each: Vec<String> = shape.iter().map(ToString::to_string).collect();
    each.join(", ")
}

/// The parameters of the kernel, in declaration order.
pub(super) struct Params(pub Vec<Param>);

impl Params {
    /// The parameter named `name`.
    pub fn find(&self, name: &str) -> Option<&Param> {
        self.0.iter().find(|p| p.name == name)
    }

    /// Reads the parameters from the nodes of the kernel, in the order the kernel reaches them,
    /// axes first, then the planes read, then the planes written.
    pub fn collect(g: &Graph<'_>) -> Result<Params, Refusal> {
        let mut found: Vec<Param> = Vec::new();
        for &node in g.order.iter().filter(|n| !g.companions.contains(n)) {
            for param in params_of(g, node)? {
                match found.iter().find(|p| p.name == param.name) {
                    Some(known) if known.form != param.form => {
                        return Err(g.refuse(format!(
                            "the plane {} used in two roles ({:?} and {:?})",
                            param.name, known.form, param.form
                        )));
                    }
                    Some(_) => {}
                    None => found.push(param),
                }
            }
        }
        found.sort_by_key(|p| p.form.rank());
        Ok(Params(found))
    }
}

/// The scalar type an author spells for a value of `dtype`.
pub(super) fn scalar_type(g: &Graph<'_>, dtype: &str) -> Result<String, Refusal> {
    match dtype {
        "f64" => Ok("aether::Real".into()),
        other => integer_type(Text::Author, other)
            .ok_or_else(|| g.refuse(format!("a value of type {other}"))),
    }
}

/// The parameters one node declares: none for most nodes.
fn params_of(g: &Graph<'_>, node: u32) -> Result<Vec<Param>, Refusal> {
    let one = |name: String, form: Form| Ok(vec![Param { name, form }]);
    match g.class(node)? {
        "Leaf" => leaf_param(g, node),
        "Assign" => {
            let ty = safe::ttype_of(g.ctx, node).map_err(refused)?;
            let name = g.text(node, "name")?;
            match ty.shape.as_slice() {
                [] => one(name, Form::Mutable(scalar_type(g, &ty.dtype)?)),
                [_, ..] if ty.dtype == "f64" => {
                    one(name, Form::ElementView(ty.shape.clone(), true))
                }
                _ => Err(g.refuse(format!("a written plane of type {}", ty.dtype))),
            }
        }
        "SampleSum" => {
            let ty = safe::ttype_of(g.ctx, node).map_err(refused)?;
            one(
                g.text(node, "name")?,
                Form::Mutable(scalar_type(g, &ty.dtype)?),
            )
        }
        "Update" if g.text(node, "role")? == "scratch" => Ok(Vec::new()),
        "Update" => {
            let ty = safe::ttype_of(g.ctx, node).map_err(refused)?;
            let element = match ty.dtype.as_str() {
                "f64" => "double".to_string(),
                "int32" => "std::int32_t".to_string(),
                other => return Err(g.refuse(format!("an update of a plane of type {other}"))),
            };
            one(g.text(node, "name")?, Form::Updated(element))
        }
        "Finish" => one(g.text(node, "name")?, Form::Terminated),
        "Group" | "ReduceSamples" | "BlockSum" => {
            let grid = safe::field_axes(g.ctx, node, "grid")
                .map_err(refused)?
                .unwrap_or_default();
            Ok(grid
                .into_iter()
                .map(|(name, extent)| Param {
                    name,
                    form: Form::Axis(extent),
                })
                .collect())
        }
        _ => Ok(Vec::new()),
    }
}

/// The parameter a leaf declares, none for the sample count.
fn leaf_param(g: &Graph<'_>, node: u32) -> Result<Vec<Param>, Refusal> {
    let kind = g.text(node, "kind")?;
    if kind == "nsamples" {
        return Ok(Vec::new());
    }
    let ty = safe::ttype_of(g.ctx, node).map_err(refused)?;
    let name = g.text(node, "name")?;
    let form = match (kind.as_str(), ty.shape.as_slice(), ty.tag.as_deref()) {
        ("vocab_read", [], None) => Form::PerSample(scalar_type(g, &ty.dtype)?),
        ("vocab_read", [], Some("index")) if ty.dtype == "int32" => Form::IndexView,
        ("vocab_read", [_, ..], None) if ty.dtype == "f64" => {
            Form::ElementView(ty.shape.clone(), false)
        }
        ("uniform", [], None) => Form::Uniform(scalar_type(g, &ty.dtype)?),
        ("table_read", [], None) if ty.dtype == "f64" => Form::Table,
        ("table_read", [], Some("index")) if ty.dtype == "int32" => Form::IndexTable,
        // the earlier contents of a written plane are read only to store a component
        ("prior_read", ..) => return Ok(Vec::new()),
        _ => return Err(g.refuse(format!("the {kind} leaf {name} of type {}", ty.dtype))),
    };
    Ok(vec![Param { name, form }])
}
