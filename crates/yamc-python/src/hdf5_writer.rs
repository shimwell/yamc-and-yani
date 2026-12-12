//! HDF5 output for the VTK-HDF exporters, written by the pure-Rust `hdf5-pure`
//! crate so the wheel needs neither the HDF5 C library nor h5py.
//!
//! The Python `to_vtkhdf` writers (`yamc/vtkhdf.py`, `yamc/_vtkhdf_writer.py`)
//! decide what a file holds. They describe it through the two classes here,
//! [`PyHdf5File`] and [`PyHdf5Group`], which record groups, datasets and
//! attributes in memory and emit the file in one go on `write`.
//!
//! Datasets are numpy arrays held by reference until then, so nothing is copied
//! when a dataset is added. `hdf5-pure` copies each array once while it stages
//! the file, which puts the peak at about twice the size of the data.
//!
//! # The multi-block workaround
//!
//! A VTK-HDF `PartitionedDataSetCollection` (the two-block `Model.to_vtkhdf`
//! file) needs two HDF5 features that `hdf5-pure` 0.48 cannot produce when it
//! creates a file:
//!
//! - groups that track link creation order
//!   (<https://github.com/CramBL/hdf5-pure/issues/1540>)
//! - soft links (<https://github.com/CramBL/hdf5-pure/issues/1541>)
//!
//! It can add to a file that already has them. So [`PyHdf5File::write_block_collection`]
//! starts from a skeleton made once with h5py and embedded below, which holds
//! only those parts, and fills in everything else with an in-place edit.
//!
//! Once both issues are resolved, `write_block_collection` can build the whole
//! file through `FileBuilder` like `write` does, and the skeletons in
//! `vtkhdf_templates/` and `scripts/make_vtkhdf_collection_templates.py` can go.

use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard};

use hdf5_pure::{
    AttrValue, DatasetBuilder, File, FileAccessProperties, FileBuilder, FileLocking, Group,
    GroupBuilder,
};
use numpy::{PyArray1, PyArrayDyn, PyArrayMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::{PyOSError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyString};
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

/// The block names a collection may hold, and the skeleton for each order.
const COLLECTION_SKELETONS: [(&[&str], &[u8]); 2] = [
    (
        &["geometry", "source"],
        include_bytes!("vtkhdf_templates/geometry_source.h5"),
    ),
    (
        &["source", "geometry"],
        include_bytes!("vtkhdf_templates/source_geometry.h5"),
    ),
];

/// Generates [`ArrayData`], one variant per element type a dataset can have.
macro_rules! array_data {
    ($($variant:ident: $ty:ty => $stage:ident,)*) => {
        /// A C-contiguous numpy array kept alive until the file is written.
        enum ArrayData {
            $($variant(Py<PyArrayDyn<$ty>>),)*
        }

        impl ArrayData {
            /// Wraps `array` if its dtype is one a dataset can be written as.
            fn from_array(array: &Bound<'_, PyAny>) -> Option<Self> {
                $(
                    if let Ok(typed) = array.cast::<PyArrayDyn<$ty>>() {
                        return Some(Self::$variant(typed.clone().unbind()));
                    }
                )*
                None
            }

            /// Hands the array's elements and shape to `builder`.
            fn stage(&self, py: Python<'_>, builder: &mut DatasetBuilder) -> PyResult<()> {
                match self {
                    $(
                        Self::$variant(array) => {
                            let array = array.bind(py);
                            let shape: Vec<u64> =
                                array.shape().iter().map(|&n| n as u64).collect();
                            let view = array.try_readonly().map_err(|e| {
                                PyRuntimeError::new_err(format!(
                                    "a dataset's array is being modified while the file is written: {e}"
                                ))
                            })?;
                            builder.$stage(view.as_slice()?).with_shape(&shape);
                        }
                    )*
                }
                Ok(())
            }
        }
    };
}

array_data! {
    F64: f64 => with_f64_data,
    F32: f32 => with_f32_data,
    I64: i64 => with_i64_data,
    I32: i32 => with_i32_data,
    I16: i16 => with_i16_data,
    I8: i8 => with_i8_data,
    U64: u64 => with_u64_data,
    U32: u32 => with_u32_data,
    U16: u16 => with_u16_data,
    U8: u8 => with_u8_data,
}

/// A dataset waiting to be written.
struct DatasetNode {
    data: ArrayData,
    attrs: Vec<(String, AttrValue)>,
}

enum Child {
    Group(SharedGroup),
    Dataset(DatasetNode),
}

/// A group waiting to be written. Attributes and children keep the order they
/// were added in.
#[derive(Default)]
struct GroupNode {
    attrs: Vec<(String, AttrValue)>,
    children: Vec<(String, Child)>,
}

type SharedGroup = Arc<Mutex<GroupNode>>;

fn lock(group: &SharedGroup) -> MutexGuard<'_, GroupNode> {
    // A panic while the lock is held leaves the tree as it was, so a poisoned
    // lock is still safe to read.
    group
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn check_name(name: &str) -> PyResult<()> {
    if name.is_empty() || name == "." || name.contains('/') {
        return Err(PyValueError::new_err(format!(
            "invalid HDF5 name {name:?}: it must be non-empty, not '.', and contain no '/'"
        )));
    }
    Ok(())
}

impl GroupNode {
    fn check_free(&self, name: &str) -> PyResult<()> {
        check_name(name)?;
        if self.children.iter().any(|(existing, _)| existing == name) {
            return Err(PyValueError::new_err(format!(
                "the group already has a member named {name:?}"
            )));
        }
        Ok(())
    }

    fn set_attr(&mut self, name: &str, value: AttrValue) -> PyResult<()> {
        check_name(name)?;
        match self.attrs.iter_mut().find(|(existing, _)| existing == name) {
            Some(slot) => slot.1 = value,
            None => self.attrs.push((name.to_string(), value)),
        }
        Ok(())
    }

    fn create_group(&mut self, name: &str) -> PyResult<SharedGroup> {
        self.check_free(name)?;
        let group = SharedGroup::default();
        self.children
            .push((name.to_string(), Child::Group(group.clone())));
        Ok(group)
    }
}

/// Turns a Python attribute value into the HDF5 attribute it is stored as.
///
/// The mapping follows what h5py does with the same values, so files keep the
/// attribute types they had when h5py wrote them: a `str` is a variable-length
/// UTF-8 string, an integer a 64-bit integer, a float a 64-bit float, and a 1-D
/// numpy array of int64, int32 or float64 an array of that type.
fn attr_value(value: &Bound<'_, PyAny>) -> PyResult<AttrValue> {
    if let Ok(text) = value.cast::<PyString>() {
        return Ok(AttrValue::VarLenString(text.to_string()));
    }
    if let Ok(array) = value.cast::<PyArray1<i64>>() {
        return Ok(AttrValue::I64Array(array.to_vec()?));
    }
    if let Ok(array) = value.cast::<PyArray1<i32>>() {
        return Ok(AttrValue::I32Array(array.to_vec()?));
    }
    if let Ok(array) = value.cast::<PyArray1<f64>>() {
        return Ok(AttrValue::F64Array(array.to_vec()?));
    }
    // Refuse the values Python or numpy would quietly turn into a number:
    // bool is an int in Python, and older numpy converts a one-element array
    // of any type to a scalar, which would drop its dtype and its shape.
    let is_array = value.cast::<PyUntypedArray>().is_ok();
    if !is_array && !value.is_instance_of::<PyBool>() {
        if value.is_instance_of::<PyFloat>() {
            return Ok(AttrValue::F64(value.extract()?));
        }
        if let Ok(integer) = value.extract::<i64>() {
            return Ok(AttrValue::I64(integer));
        }
        if let Ok(float) = value.extract::<f64>() {
            return Ok(AttrValue::F64(float));
        }
    }
    Err(PyTypeError::new_err(format!(
        "unsupported HDF5 attribute value of type {}: expected a str, an int, a float, \
         or a contiguous 1-D numpy array of int64, int32 or float64",
        value.get_type().name()?
    )))
}

fn ascii(value: &str, what: &str) -> PyResult<String> {
    if !value.is_ascii() {
        return Err(PyValueError::new_err(format!(
            "{what} must be ASCII, got {value:?}"
        )));
    }
    Ok(value.to_string())
}

/// Collects the `attrs` argument of `create_dataset`.
fn dataset_attrs(attrs: Option<&Bound<'_, PyDict>>) -> PyResult<Vec<(String, AttrValue)>> {
    let Some(attrs) = attrs else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(attrs.len());
    for (key, value) in attrs.iter() {
        let name: String = key.extract()?;
        check_name(&name)?;
        out.push((name, attr_value(&value)?));
    }
    Ok(out)
}

fn stage_dataset(
    py: Python<'_>,
    dataset: &DatasetNode,
    builder: &mut DatasetBuilder,
) -> PyResult<()> {
    dataset.data.stage(py, builder)?;
    for (name, value) in &dataset.attrs {
        builder.set_attr(name, value.clone());
    }
    Ok(())
}

/// Copies `node` into `builder`, depth first.
fn build_group(py: Python<'_>, node: &GroupNode, builder: &mut GroupBuilder) -> PyResult<()> {
    for (name, value) in &node.attrs {
        builder.set_attr(name, value.clone());
    }
    for (name, child) in &node.children {
        match child {
            Child::Dataset(dataset) => stage_dataset(py, dataset, builder.create_dataset(name))?,
            Child::Group(group) => {
                let mut sub = builder.create_group(name);
                build_group(py, &lock(group), &mut sub)?;
                builder.add_group(sub.finish());
            }
        }
    }
    Ok(())
}

/// Adds `node`'s attributes and members to `target`, a group that already
/// exists in a file open for editing.
fn fill_existing_group(py: Python<'_>, node: &GroupNode, target: &Group) -> PyResult<()> {
    for (name, value) in &node.attrs {
        target.set_attr(name, value.clone()).map_err(hdf5_error)?;
    }
    for (name, child) in &node.children {
        match child {
            Child::Dataset(dataset) => {
                let mut staged = Ok(());
                target
                    .create_dataset(name, |builder| staged = stage_dataset(py, dataset, builder))
                    .map_err(hdf5_error)?;
                staged?;
            }
            Child::Group(group) => {
                let created = target.create_group(name).map_err(hdf5_error)?;
                fill_existing_group(py, &lock(group), &created)?;
            }
        }
    }
    Ok(())
}

/// An I/O failure keeps its own Python exception (`FileNotFoundError`,
/// `PermissionError`, ...); anything else is a file `hdf5-pure` refused to
/// build.
fn hdf5_error(error: hdf5_pure::Error) -> PyErr {
    match error {
        hdf5_pure::Error::Io(io) => io.into(),
        other => PyOSError::new_err(format!("could not write the HDF5 file: {other}")),
    }
}

/// An HDF5 file being assembled in memory, written by `write`.
///
/// Private to yamc: the VTK-HDF exporters are its only users, and it covers
/// only what they need.
#[gen_stub_pyclass]
#[pyclass(module = "yamc._core", name = "_Hdf5File")]
pub struct PyHdf5File {
    root: SharedGroup,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyHdf5File {
    #[new]
    fn new() -> Self {
        Self {
            root: SharedGroup::default(),
        }
    }

    /// Add a group at the top of the file and return it.
    fn create_group(&self, name: &str) -> PyResult<PyHdf5Group> {
        Ok(PyHdf5Group {
            node: lock(&self.root).create_group(name)?,
        })
    }

    /// Write the file to `filename`, replacing any file already there.
    fn write(&self, py: Python<'_>, filename: PathBuf) -> PyResult<()> {
        let mut builder = FileBuilder::new();
        for (name, child) in &lock(&self.root).children {
            // `create_group` is the only way to add to the root, so every
            // member is a group.
            if let Child::Group(group) = child {
                let mut top = builder.create_group(name);
                build_group(py, &lock(group), &mut top)?;
                builder.add_group(top.finish());
            }
        }
        builder.write(filename).map_err(hdf5_error)
    }

    /// Write the file as a VTK-HDF PartitionedDataSetCollection.
    ///
    /// The file must hold one top-level group, `VTKHDF`, whose member groups
    /// are the blocks, in order. This adds what the collection layout needs
    /// around them: link creation-order tracking on `VTKHDF` and on each
    /// block, and an `Assembly` group with a soft link to each block.
    ///
    /// Only the blocks `geometry` and `source`, one of each in either order,
    /// are supported, because the file starts from a skeleton made for those
    /// two. The comment at the top of `hdf5_writer.rs` explains why, and when
    /// that limit can go.
    fn write_block_collection(&self, py: Python<'_>, filename: PathBuf) -> PyResult<()> {
        let root = lock(&self.root);
        let vtkhdf = match root.children.as_slice() {
            [(name, Child::Group(group))] if name == "VTKHDF" => lock(group),
            _ => {
                return Err(PyValueError::new_err(
                    "a block collection needs exactly one top-level group, 'VTKHDF'",
                ));
            }
        };
        let mut blocks = Vec::with_capacity(vtkhdf.children.len());
        for (name, child) in &vtkhdf.children {
            match child {
                Child::Group(group) => blocks.push((name.as_str(), group)),
                Child::Dataset(_) => {
                    return Err(PyValueError::new_err(format!(
                        "a block collection's 'VTKHDF' group may hold only block groups, \
                         but {name:?} is a dataset"
                    )));
                }
            }
        }
        let names: Vec<&str> = blocks.iter().map(|(name, _)| *name).collect();
        let Some((_, skeleton)) = COLLECTION_SKELETONS
            .iter()
            .find(|(order, _)| *order == names.as_slice())
        else {
            return Err(PyValueError::new_err(format!(
                "a block collection must hold the blocks 'geometry' and 'source', \
                 one of each, got {names:?}"
            )));
        };

        let path = filename.as_path();
        std::fs::write(path, skeleton)?;
        let filled = (|| {
            // The file was created a line ago and nothing else knows it yet, so
            // there is no one to lock it against. Skipping the lock also keeps
            // this working on filesystems that have none.
            let access = FileAccessProperties::new().with_locking(FileLocking::Disabled);
            let file = File::open_rw_with_options(path, access).map_err(hdf5_error)?;
            let target = file.group("VTKHDF").map_err(hdf5_error)?;
            for (name, value) in &vtkhdf.attrs {
                target.set_attr(name, value.clone()).map_err(hdf5_error)?;
            }
            for (name, group) in &blocks {
                let block = target.group(name).map_err(hdf5_error)?;
                fill_existing_group(py, &lock(group), &block)?;
            }
            file.commit().map_err(hdf5_error)
        })();
        if filled.is_err() {
            // Do not leave a skeleton behind that looks like a finished file.
            let _ = std::fs::remove_file(path);
        }
        filled
    }
}

/// A group of an HDF5 file being assembled (see `_Hdf5File`).
#[gen_stub_pyclass]
#[pyclass(module = "yamc._core", name = "_Hdf5Group")]
pub struct PyHdf5Group {
    node: SharedGroup,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyHdf5Group {
    /// Add a group inside this one and return it.
    fn create_group(&self, name: &str) -> PyResult<PyHdf5Group> {
        Ok(PyHdf5Group {
            node: lock(&self.node).create_group(name)?,
        })
    }

    /// Add a dataset holding `data`.
    ///
    /// `data` is anything `numpy.ascontiguousarray` accepts, converted to
    /// `dtype` when one is given. Pass `dtype` whenever `data` is not already
    /// an array of the intended type: it is what fixes the type on disk, and
    /// VTK-HDF readers require particular ones. The supported types are
    /// float64, float32 and the 8, 16, 32 and 64-bit signed and unsigned
    /// integers.
    ///
    /// The array is read when the file is written, not here, so it must not
    /// be modified in between. `attrs` maps attribute names to values, with
    /// the types `set_attr` accepts.
    #[pyo3(signature = (name, data, dtype=None, attrs=None))]
    fn create_dataset(
        &self,
        py: Python<'_>,
        name: &str,
        data: &Bound<'_, PyAny>,
        dtype: Option<&str>,
        attrs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        let numpy = py.import("numpy")?;
        let array = match dtype {
            Some(dtype) => numpy.call_method1("ascontiguousarray", (data, dtype))?,
            None => numpy.call_method1("ascontiguousarray", (data,))?,
        };
        let Some(data) = ArrayData::from_array(&array) else {
            return Err(PyTypeError::new_err(format!(
                "dataset {name:?} has unsupported dtype {}: expected float64, float32, \
                 or an 8, 16, 32 or 64-bit signed or unsigned integer in native byte order",
                array.getattr("dtype")?.str()?
            )));
        };
        let attrs = dataset_attrs(attrs)?;
        let mut node = lock(&self.node);
        node.check_free(name)?;
        node.children.push((
            name.to_string(),
            Child::Dataset(DatasetNode { data, attrs }),
        ));
        Ok(())
    }

    /// Set an attribute on this group, replacing one of the same name.
    ///
    /// A `str` is stored as a variable-length UTF-8 string, an `int` as a
    /// 64-bit integer, a `float` as a 64-bit float, and a contiguous 1-D numpy
    /// array of int64, int32 or float64 as an array of that type.
    fn set_attr(&self, name: &str, value: &Bound<'_, PyAny>) -> PyResult<()> {
        lock(&self.node).set_attr(name, attr_value(value)?)
    }

    /// Set a fixed-length ASCII string attribute, as wide as `value`.
    ///
    /// This is the form VTK-HDF requires for a group's `Type`.
    fn set_fixed_ascii_attr(&self, name: &str, value: &str) -> PyResult<()> {
        let value = ascii(value, &format!("attribute {name:?}"))?;
        lock(&self.node).set_attr(name, AttrValue::AsciiString(value))
    }

    /// Set an attribute holding an array of variable-length ASCII strings.
    fn set_ascii_strings_attr(&self, name: &str, values: Vec<String>) -> PyResult<()> {
        let what = format!("each string of attribute {name:?}");
        let values = values
            .iter()
            .map(|value| ascii(value, &what))
            .collect::<PyResult<Vec<_>>>()?;
        lock(&self.node).set_attr(name, AttrValue::VarLenAsciiStringArray(values))
    }
}
