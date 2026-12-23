//! The Python module `engine_fast`: the batch interface as numpy arrays, on the CPU or
//! the GPU backend. README.md here documents every call. Every array is a fresh copy
//! owned by the caller, except the GPU's `device_arrays`, which are device memory.

use ::engine_fast::reset::Config;
use ::engine_fast::view::{View, TILE_PLANES};
use batch::outputs::{
    Plane, OUTPUTS, PLAYER_FIELDS, PROGRESSION_LEN, SCALAR_FIELDS, SCOREBOARD_FIELDS, VIEW_SEATS,
};
use engine_fast_batch as batch;
use numpy::ndarray::{Array1, Array2, Array3, Axis};
use numpy::{
    AllowTypeChange, IntoPyArray, PyArray1, PyArray2, PyArray3, PyArrayLike1, PyArrayLikeDyn,
    PyReadonlyArray1,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use sha2::Digest;
use std::borrow::Cow;

/// The rules the package carries: rules version 124 in the engine's own format.
const RULES: &str = include_str!("../../rules/rules-124.json");
/// The SHA-256 of the game's own rule asset of rules version 124 (game build 2.18.0.16751),
/// which `rules=` or `ENGINE_FAST_RULES` may name instead.
const ASSET_SHA256: &str = "c6806c77963b5377bdbc2570bf0a3abece622e4e148883754dd190b02f890086";

#[cfg(feature = "cuda")]
mod device;

/// The rules version a loaded state and a written command carry in front.
const RULES_VERSION: u32 = 124;

fn refuse(e: String) -> PyErr {
    PyValueError::new_err(e)
}

/// The rule text: the file at `path`, else the file `ENGINE_FAST_RULES` names, else the rules
/// the package carries. A file in the engine's own format is taken as it is; the game's asset
/// only when it is rules version 124's.
fn rules(path: Option<String>) -> PyResult<Cow<'static, str>> {
    let named = || {
        std::env::var("ENGINE_FAST_RULES")
            .ok()
            .filter(|p| !p.is_empty())
    };
    let Some(path) = path.or_else(named) else {
        return Ok(Cow::Borrowed(RULES));
    };
    let text = std::fs::read_to_string(&path).map_err(|e| refuse(format!("{path}: {e}")))?;
    let own = serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(&text)
        .map_err(|e| refuse(format!("{path}: {e}")))?
        .contains_key("format");
    if !own && sha256(&text) != ASSET_SHA256 {
        return Err(refuse(format!(
            "{path} is neither rules in the engine's format nor the game's rules version 124"
        )));
    }
    Ok(Cow::Owned(text))
}

fn sha256(text: &str) -> String {
    sha2::Sha256::digest(text.as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// A row of a fresh array, which is contiguous.
fn slice<T>(row: Option<&mut [T]>) -> PyResult<&mut [T]> {
    row.ok_or_else(|| refuse("array layout".into()))
}

/// Flatten a 1D or 2D numpy array-like in standard row-major order into a `Vec<T>`, validating
/// exact 2D axis lengths when `ndim == 2` so transposed arrays are rejected cleanly.
fn flat_vec_checked_2d<T: numpy::Element + Copy>(
    name: &str,
    arr: PyArrayLikeDyn<'_, T, AllowTypeChange>,
    expected_rows: Option<usize>,
    expected_cols: Option<usize>,
) -> PyResult<Vec<T>> {
    let view = arr.as_array();
    match view.ndim() {
        1 => {}
        2 => {
            let shape = view.shape();
            if let Some(r) = expected_rows {
                if shape[0] != r {
                    return Err(refuse(format!(
                        "{name} 2D shape {shape:?} expected {r} rows"
                    )));
                }
            }
            if let Some(c) = expected_cols {
                if shape[1] != c {
                    return Err(refuse(format!(
                        "{name} 2D shape {shape:?} expected {c} columns"
                    )));
                }
            }
        }
        d => {
            return Err(refuse(format!("{name} must be 1D or 2D, got {d}D")));
        }
    }
    Ok(view.as_standard_layout().iter().copied().collect())
}

/// Extract own researched tech IDs from either:
/// - a multi-hot `uint8` / `bool` mask of exact length `tech_ids` (returning indices where non-zero), or
/// - a signed integer array of tech IDs padded with `-1` (matching `Batch.views()[3]` and Arena `Turn.tech`).
fn extract_own_tech(obj: &Bound<'_, PyAny>, tech_ids: usize) -> PyResult<Vec<i16>> {
    if let Ok(mask) = obj.extract::<PyReadonlyArray1<'_, u8>>() {
        let view = mask.as_array();
        if view.len() != tech_ids || view.len() > i16::MAX as usize {
            return Err(refuse(format!(
                "uint8 tech mask length {} must equal tech_ids ({tech_ids})",
                view.len()
            )));
        }
        return Ok(view
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| (v != 0).then_some(i as i16))
            .collect());
    }
    if let Ok(mask) = obj.extract::<PyReadonlyArray1<'_, bool>>() {
        let view = mask.as_array();
        if view.len() != tech_ids || view.len() > i16::MAX as usize {
            return Err(refuse(format!(
                "bool tech mask length {} must equal tech_ids ({tech_ids})",
                view.len()
            )));
        }
        return Ok(view
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| v.then_some(i as i16))
            .collect());
    }
    let ids: PyArrayLike1<'_, i16, AllowTypeChange> = obj.extract()?;
    Ok(ids.as_array().iter().copied().collect())
}

/// `(tiles, scalars, players, tech)` of `Batch.views`.
type Views<'py> = (
    Bound<'py, PyArray3<i16>>,
    Bound<'py, PyArray2<i32>>,
    Bound<'py, PyArray3<i64>>,
    Bound<'py, PyArray2<i16>>,
);

/// The engine behind a `Batch`: the CPU batch, or with the `cuda` feature the GPU's.
#[allow(clippy::large_enum_variant)] // one per Python batch, never moved in a loop
enum Inner {
    Cpu(batch::Batch),
    #[cfg(feature = "cuda")]
    Gpu(Box<engine_fast_gpu::batch::GpuBatch>),
}

/// Each call goes to whichever engine the batch was made with.
macro_rules! each {
    ($inner:expr, $b:ident => $call:expr) => {
        match $inner {
            Inner::Cpu($b) => $call,
            #[cfg(feature = "cuda")]
            Inner::Gpu($b) => $call,
        }
    };
}

impl Inner {
    /// The host calls see the device's state after device calls (`step_device`, `reset_device`,
    /// `restart_finished`).
    fn sync(&mut self) -> Result<(), String> {
        match self {
            Inner::Cpu(_) => Ok(()),
            #[cfg(feature = "cuda")]
            Inner::Gpu(b) => b.sync(),
        }
    }
    fn len(&self) -> usize {
        each!(self, b => b.len())
    }
    fn tech_ids(&self) -> usize {
        each!(self, b => b.tech_ids())
    }
    fn reset(&mut self, games: &[(usize, Config)]) -> Result<(), String> {
        match self {
            Inner::Cpu(b) => b.reset(games),
            // Every Python host read calls `sync()` before reading slot state, so device-side
            // reset skips full-batch D2H readback (`read_slots` + `read_rows`) with identical
            // semantics for both host-mode and device-mode callers.
            #[cfg(feature = "cuda")]
            Inner::Gpu(b) => b.reset_device(games),
        }
    }
    fn clone_slots(&mut self, src: usize, dsts: &[usize]) -> Result<(), String> {
        each!(self, b => b.clone_slots(src, dsts))
    }
    fn clone_pairs(
        &mut self,
        srcs: &[usize],
        dsts: &[usize],
        rng_salts: Option<&[u64]>,
    ) -> Result<(), String> {
        match self {
            Inner::Cpu(b) => {
                if srcs.len() != dsts.len() {
                    return Err("srcs and dsts must have the same length".into());
                }
                if let Some(salts) = rng_salts {
                    if salts.len() != srcs.len() {
                        return Err("rng_salts must have the same length as srcs and dsts".into());
                    }
                    if salts.iter().any(|&s| s != 0) {
                        return Err(
                            "clone_pairs: non-zero rng_salts require the gpu backend".into()
                        );
                    }
                }
                let games = b.len();
                let mut is_src = vec![false; games];
                for &src in srcs {
                    *is_src.get_mut(src).ok_or("src slot out of range")? = true;
                }
                let mut is_dst = vec![false; games];
                for &dst in dsts {
                    if dst >= games {
                        return Err("dst slot out of range".into());
                    }
                    if is_src[dst] {
                        return Err(format!("dst slot {dst} also appears in srcs"));
                    }
                    if std::mem::replace(&mut is_dst[dst], true) {
                        return Err(format!("dst slot {dst} named twice"));
                    }
                }
                let mut by_src: std::collections::BTreeMap<usize, Vec<usize>> =
                    std::collections::BTreeMap::new();
                for (&src, &dst) in srcs.iter().zip(dsts.iter()) {
                    by_src.entry(src).or_default().push(dst);
                }
                for (src, group) in by_src {
                    b.clone_slots(src, &group)?;
                }
                Ok(())
            }
            #[cfg(feature = "cuda")]
            Inner::Gpu(b) => b.clone_pairs(srcs, dsts, rng_salts),
        }
    }
    fn step(&mut self, moves: &[i32], applied: &mut [batch::Applied]) -> Result<(), String> {
        each!(self, b => b.step(moves, applied))
    }
    fn status(&self, slot: usize) -> batch::Status {
        each!(self, b => b.status(slot))
    }
    fn winner(&self, slot: usize) -> i32 {
        each!(self, b => b.winner(slot))
    }
    fn reason(&self, slot: usize) -> &str {
        each!(self, b => b.reason(slot))
    }
    fn moves(&self, slot: usize) -> &[batch::Move] {
        each!(self, b => b.moves(slot))
    }
    fn view(&mut self, slot: usize) -> Result<Option<&View>, String> {
        match self {
            Inner::Cpu(b) => Ok(b.view(slot)),
            #[cfg(feature = "cuda")]
            Inner::Gpu(b) => b.view(slot),
        }
    }
    fn other_view(&mut self, slot: usize) -> Result<Option<Cow<'_, View>>, String> {
        match self {
            Inner::Cpu(b) => Ok(b.other_view(slot)?.map(Cow::Owned)),
            #[cfg(feature = "cuda")]
            Inner::Gpu(b) => Ok(b.other_view(slot)?.map(Cow::Borrowed)),
        }
    }
    fn plane(&mut self, slot: usize, p: Plane) -> Result<Option<Vec<i16>>, String> {
        each!(self, b => b.plane(slot, p))
    }
    fn income(&mut self, slot: usize) -> Result<Option<i32>, String> {
        each!(self, b => b.income(slot))
    }
    fn city_score(&mut self, slot: usize) -> Result<Option<Vec<i32>>, String> {
        match self {
            Inner::Cpu(b) => Ok(b.city_score(slot)),
            #[cfg(feature = "cuda")]
            Inner::Gpu(b) => b.city_score(slot),
        }
    }
    fn progression(&mut self, slot: usize) -> Result<Option<Vec<i32>>, String> {
        each!(self, b => b.progression(slot))
    }
    fn scoreboard(&mut self, slot: usize) -> Result<Option<Vec<i64>>, String> {
        each!(self, b => b.scoreboard(slot))
    }
}

/// `games` slots of one board size (side 11 to 30, or 8 for nano), played on `workers` threads (default:
/// one, the caller's own). `backend` "cpu" (the default) or, in a package built with the `cuda`
/// feature, "gpu": the same interface with the games kept on GPU 0. `rules` is the path of a rule
/// file, in the engine's format or the game's asset (default: the `ENGINE_FAST_RULES` environment
/// variable, else the rules the package carries).
#[pyclass]
struct Batch {
    inner: Inner,
    size: i32,
    /// the optional outputs asked for when the batch was made, from `OUTPUTS`
    outputs: Vec<&'static str>,
    /// of the rule text the batch was made with
    rules_sha256: String,
}

impl Batch {
    /// Refuses a call for an output the batch was made without.
    fn asked(&self, name: &str) -> PyResult<()> {
        if self.outputs.contains(&name) {
            Ok(())
        } else {
            Err(refuse(format!(
                "the batch was made without outputs=(\"{name}\",)"
            )))
        }
    }

    /// The cpu batch, for a call only it answers.
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
    fn cpu(&self, name: &str) -> PyResult<&batch::Batch> {
        match &self.inner {
            Inner::Cpu(b) => Ok(b),
            #[cfg(feature = "cuda")]
            Inner::Gpu(_) => Err(refuse(format!("{name}: the cpu backend only"))),
        }
    }

    /// The cpu batch, mutable.
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
    fn cpu_mut(&mut self, name: &str) -> PyResult<&mut batch::Batch> {
        match &mut self.inner {
            Inner::Cpu(b) => Ok(b),
            #[cfg(feature = "cuda")]
            Inner::Gpu(_) => Err(refuse(format!("{name}: the cpu backend only"))),
        }
    }

    /// The mover's views (`views`), or with `other` the other seat's (`other_views`).
    fn view_arrays<'py>(&mut self, py: Python<'py>, other: bool) -> PyResult<Views<'py>> {
        let n = self.inner.len();
        let cells = (self.size as usize).pow(2);
        let techs = self.inner.tech_ids();
        let mut tiles = Array3::from_elem((n, TILE_PLANES.len(), cells), -1i16);
        let mut scalars = Array2::from_elem((n, SCALAR_FIELDS.len()), -1i32);
        let mut players = Array3::from_elem((n, VIEW_SEATS, PLAYER_FIELDS.len()), -1i64);
        let mut tech = Array2::from_elem((n, techs), -1i16);
        for i in 0..n {
            let v = if other {
                self.inner.other_view(i)
            } else {
                self.inner.view(i).map(|v| v.map(Cow::Borrowed))
            };
            let Some(v) = v.map_err(refuse)? else {
                continue;
            };
            batch::outputs::view_rows(
                &v,
                slice(tiles.index_axis_mut(Axis(0), i).into_slice())?,
                slice(scalars.index_axis_mut(Axis(0), i).into_slice())?,
                slice(players.index_axis_mut(Axis(0), i).into_slice())?,
                slice(tech.index_axis_mut(Axis(0), i).into_slice())?,
            )
            .map_err(|e| refuse(format!("slot {i}: {e}")))?;
        }
        Ok((
            tiles.into_pyarray(py),
            scalars.into_pyarray(py),
            players.into_pyarray(py),
            tech.into_pyarray(py),
        ))
    }

    /// One row of `width` per slot, `[games, width]`, -1 for a slot without one.
    fn rows<'py, T: numpy::Element + Copy + From<i8>>(
        &self,
        py: Python<'py>,
        width: usize,
        rows: Vec<Option<Vec<T>>>,
    ) -> PyResult<Bound<'py, PyArray2<T>>> {
        let mut out = Array2::from_elem((rows.len(), width), T::from(-1i8));
        for (slot, row) in rows.into_iter().enumerate() {
            let Some(r) = row else { continue };
            if r.len() != width {
                return Err(refuse(format!("slot {slot}: a row larger than the batch's")));
            }
            out.row_mut(slot).assign(&Array1::from_vec(r));
        }
        Ok(out.into_pyarray(py))
    }

    /// Plane `p` of every slot as int16 `[games, size * size]`, -1 in slots not playing.
    fn plane_rows<'py>(&mut self, py: Python<'py>, p: Plane) -> PyResult<Bound<'py, PyArray2<i16>>> {
        self.asked(p.name())?;
        self.inner.sync().map_err(refuse)?;
        let planes = (0..self.inner.len())
            .map(|slot| self.inner.plane(slot, p))
            .collect::<Result<Vec<_>, String>>()
            .map_err(refuse)?;
        self.rows(py, (self.size as usize).pow(2), planes)
    }
}

#[pymethods]
impl Batch {
    #[new]
    #[pyo3(signature = (games, size=11, workers=1, backend="cpu", outputs=Vec::new(), rules=None))]
    fn new(
        games: usize,
        size: i32,
        workers: usize,
        backend: &str,
        outputs: Vec<String>,
        rules: Option<String>,
    ) -> PyResult<Self> {
        if !::engine_fast::reset::side_admitted(size) {
            return Err(refuse("board side is neither 11 to 30 nor nano (8)".into()));
        }
        if let Some(o) = outputs.iter().find(|o| !OUTPUTS.contains(&o.as_str())) {
            return Err(refuse(format!("unknown output {o:?}: one of {OUTPUTS:?}")));
        }
        let wanted: Vec<&'static str> = OUTPUTS
            .into_iter()
            .filter(|n| outputs.iter().any(|o| o == n))
            .collect();
        let rules = self::rules(rules)?;
        let inner = match backend {
            "cpu" => Inner::Cpu(batch::Batch::new(&rules, games, workers).map_err(refuse)?),
            #[cfg(feature = "cuda")]
            "gpu" => Inner::Gpu(Box::new(
                engine_fast_gpu::batch::GpuBatch::with_outputs(
                    &rules,
                    games,
                    workers,
                    size as usize,
                    engine_fast_gpu::device::Outputs::named(&wanted).map_err(refuse)?,
                )
                .map_err(refuse)?,
            )),
            #[cfg(not(feature = "cuda"))]
            "gpu" => return Err(refuse("built without the cuda feature".into())),
            _ => return Err(refuse("backend \"cpu\" or \"gpu\"".into())),
        };
        Ok(Batch {
            inner,
            size,
            outputs: wanted,
            rules_sha256: sha256(&rules),
        })
    }

    /// The GPU batch's outputs in device memory, by name (see `DEVICE_ARRAYS`), as CUDA arrays
    /// that torch and others read in place (`torch.as_tensor(a, device="cuda")`); each keeps
    /// the batch alive and changes with every step. The gpu backend only.
    fn device_arrays<'py>(slf: Bound<'py, Self>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let py = slf.py();
        let owner: PyObject = slf.clone().into_any().unbind();
        let mut this = slf.borrow_mut();
        match &mut this.inner {
            #[cfg(feature = "cuda")]
            Inner::Gpu(b) => {
                let games = b.len();
                let x = b.exports().map_err(refuse)?;
                device::arrays(py, owner, &x, games)
            }
            _ => {
                let _ = (py, owner);
                Err(refuse("device_arrays: the gpu backend only".into()))
            }
        }
    }

    /// One decision per slot from `actions`, a contiguous int32 CUDA array (a policy's output,
    /// for example a torch tensor) of one row index per slot, `SKIP` to skip; the step runs on
    /// the GPU and returns `(slots not playing, slots that stopped in this call)`, the only data
    /// it copies to the host. Per slot, `device_arrays()["applied"]` says what was done (see
    /// `APPLIED`). The host calls (`status`, `moves`, `views`, ...) still work, after copying
    /// the device's state back. The gpu backend only.
    fn step_device(&mut self, actions: &Bound<'_, PyAny>) -> PyResult<(u32, u32)> {
        match &mut self.inner {
            #[cfg(feature = "cuda")]
            Inner::Gpu(b) => {
                let (ptr, bytes) = device::actions(actions, b.len())?;
                let w = b.step_device(ptr, bytes).map_err(refuse)?;
                Ok((w[0], w[1]))
            }
            _ => {
                let _ = actions;
                Err(refuse("step_device: the gpu backend only".into()))
            }
        }
    }

    /// Bytes copied (to the device, to the host) by this batch's calls so far; zero for the
    /// cpu backend.
    fn traffic(&self) -> (u64, u64) {
        match &self.inner {
            #[cfg(feature = "cuda")]
            Inner::Gpu(b) => b.traffic(),
            _ => (0, 0),
        }
    }

    /// The attack preview of every legal row, as `moves()` lists them: int16 `[rows,
    /// len(PREVIEW_FIELDS)]`, zero for rows without one. Needs `outputs=("previews",)`.
    fn previews<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<i16>>> {
        self.asked("previews")?;
        self.inner.sync().map_err(refuse)?;
        let mut rows: Vec<i16> = Vec::new();
        for slot in 0..self.inner.len() {
            let p = match &mut self.inner {
                Inner::Cpu(b) => b.previews(slot),
                #[cfg(feature = "cuda")]
                Inner::Gpu(b) => b.previews(slot).map_err(refuse)?,
            };
            rows.extend(p.iter().flatten());
        }
        let shape = (rows.len() / 4, 4);
        Ok(Array2::from_shape_vec(shape, rows)
            .map_err(|e| refuse(e.to_string()))?
            .into_pyarray(py))
    }

    /// The defence bonus (tenths; 10 none) of each unit the player to move sees, int16
    /// `[games, size * size]`, -1 elsewhere and in slots not playing. Can show hidden state.
    /// Needs `outputs=("defence",)`.
    fn defence<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<i16>>> {
        self.plane_rows(py, Plane::Defence)
    }

    /// The maximum health the unit panel displays (a carrier: its passenger's unless it has
    /// Protect) of each unit the player to move sees, int16 `[games, size * size]`, -1
    /// elsewhere and in slots not playing. Shows a seen foreign carrier's passenger through
    /// it, as the game's screen does. Needs `outputs=("max_health",)`.
    fn max_health<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<i16>>> {
        self.plane_rows(py, Plane::MaxHealth)
    }

    /// The movement the unit panel displays (with boost, Swift, Bubble and poison) of each unit
    /// the player to move sees, int16 `[games, size * size]`, -1 elsewhere and in slots not
    /// playing. Shows a seen foreign unit's effects. Needs `outputs=("movement",)`.
    fn movement<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<i16>>> {
        self.plane_rows(py, Plane::Movement)
    }

    /// The attack modifier the unit panel displays (tenths of the attack: 50 when boosted, else
    /// 0) of each unit the player to move sees, int16 `[games, size * size]`, -1 elsewhere and
    /// in slots not playing. Needs `outputs=("attack_modifier",)`.
    fn attack_modifier<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<i16>>> {
        self.plane_rows(py, Plane::AttackModifier)
    }

    /// The stars per turn each city the player to move sees gives it, as the city displays
    /// them (units hidden from it absent), int16 `[games, size * size]`, -1 elsewhere and in
    /// slots not playing. Needs `outputs=("city_work",)`.
    fn city_work<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<i16>>> {
        self.plane_rows(py, Plane::CityWork)
    }

    /// The population slots taken by units homed in each own city (units hidden from the
    /// player to move absent; another player's unit homed there counts), int16 `[games, size *
    /// size]`, -1 elsewhere and in slots not playing. Needs `outputs=("city_units",)`.
    fn city_units<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<i16>>> {
        self.plane_rows(py, Plane::CityUnits)
    }

    /// 1 on an explored, owned city with another player's unit the player to move sees in it,
    /// 0 on other explored tiles, -1 elsewhere and in slots not playing; not who. Int16
    /// `[games, size * size]`. Needs `outputs=("city_siege",)`.
    fn city_siege<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<i16>>> {
        self.plane_rows(py, Plane::CitySiege)
    }

    /// The sides of each explored tile where its owner's territory ends, as bits (1 north,
    /// y + 1; 2 south; 4 east; 8 west), int16 `[games, size * size]`, -1 elsewhere and in slots
    /// not playing. Shows whether an unexplored neighbour has the same owner, as the game's
    /// border does. Needs `outputs=("border_edges",)`.
    fn border_edges<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<i16>>> {
        self.plane_rows(py, Plane::BorderEdges)
    }

    /// 1 on each of the player to move's own units with an info panel that stands adjacent to an
    /// invisible foreign unit not at peace (the game's eye/detect indicator for Cloaks and
    /// Dinghies), 0 on its other own panel units, -1 elsewhere and in slots not playing. Int16
    /// `[games, size * size]`. Needs `outputs=("hidden_enemy_nearby",)`.
    fn hidden_enemy_nearby<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<i16>>> {
        self.plane_rows(py, Plane::HiddenEnemyNearby)
    }

    /// The income the player to move is shown (units hidden from it count as absent), int32
    /// `[games]`, -1 in slots not playing. Needs `outputs=("income",)`.
    fn income<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i32>>> {
        self.asked("income")?;
        self.inner.sync().map_err(refuse)?;
        let out = (0..self.inner.len())
            .map(|slot| self.inner.income(slot).map(|v| v.unwrap_or(-1)))
            .collect::<Result<Vec<i32>, String>>()
            .map_err(refuse)?;
        Ok(Array1::from_vec(out).into_pyarray(py))
    }

    /// The score of each city the player to move sees (a foreign city's shows its population
    /// progress, as the building popup does), int32 `[games, size * size]`, -1 elsewhere and in
    /// slots not playing. Needs `outputs=("city_score",)`.
    fn city_score<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<i32>>> {
        self.asked("city_score")?;
        self.inner.sync().map_err(refuse)?;
        let rows = (0..self.inner.len())
            .map(|slot| self.inner.city_score(slot))
            .collect::<Result<Vec<_>, String>>()
            .map_err(refuse)?;
        self.rows(py, (self.size as usize).pow(2), rows)
    }

    /// The player to move's progression row (see `PROGRESSION`: units lost, start tile,
    /// revealed resources, monuments, tasks, lighthouses, embassies), int32 `[games,
    /// PROGRESSION_LEN]`, -1 past each list's end and in slots not playing. Needs
    /// `outputs=("progression",)`.
    fn progression<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<i32>>> {
        self.asked("progression")?;
        self.inner.sync().map_err(refuse)?;
        let rows = (0..self.inner.len())
            .map(|slot| self.inner.progression(slot))
            .collect::<Result<Vec<_>, String>>()
            .map_err(refuse)?;
        self.rows(py, PROGRESSION_LEN, rows)
    }

    /// Every non-Nature player's `(seat, score)` from Turn 0 (viewer first, then remaining seats
    /// in ascending order; see `SCOREBOARD_FIELDS`), int64 `[games, 4, 2]`, -1 in unused rows and
    /// in slots not playing. Never includes tribe, relation, stars, or cities. Needs
    /// `outputs=("scoreboard",)`.
    fn scoreboard<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<i64>>> {
        self.asked("scoreboard")?;
        self.inner.sync().map_err(refuse)?;
        let n = self.inner.len();
        let mut out = Array3::from_elem((n, VIEW_SEATS, SCOREBOARD_FIELDS.len()), -1i64);
        for slot in 0..n {
            if let Some(row) = self.inner.scoreboard(slot).map_err(refuse)? {
                out.index_axis_mut(Axis(0), slot)
                    .as_slice_mut()
                    .unwrap()
                    .copy_from_slice(&row);
            }
        }
        Ok(out.into_pyarray(py))
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    /// The board side of every game in the batch.
    #[getter]
    fn size(&self) -> i32 {
        self.size
    }

    /// The SHA-256 of the rule text the batch plays on, however it was named.
    #[getter]
    fn rules_sha256(&self) -> &str {
        &self.rules_sha256
    }

    /// Start a new game in each of `slots` (each named once) with the matching entry of
    /// `seeds`. `tribes` has one tribe id per seat (two to four); `map` and `mode` are the
    /// game's preset and mode ids; a game stops as truncated after `action_limit` decisions.
    /// A configuration the engine does not take refuses the slot (status 4), not the call.
    #[pyo3(signature = (slots, seeds, tribes, map=2, mode=4, action_limit=1000))]
    #[allow(clippy::too_many_arguments)] // Python's keyword arguments
    fn reset(
        &mut self,
        py: Python<'_>,
        slots: PyArrayLike1<i64, AllowTypeChange>,
        seeds: PyArrayLike1<i64, AllowTypeChange>,
        tribes: Vec<i32>,
        map: i32,
        mode: i32,
        action_limit: u32,
    ) -> PyResult<()> {
        let (slots, seeds) = (slots.as_array(), seeds.as_array());
        if slots.len() != seeds.len() {
            return Err(refuse("one seed per slot".into()));
        }
        let mut games = Vec::with_capacity(slots.len());
        for (&slot, &seed) in slots.iter().zip(seeds) {
            let config = Config {
                rules: 124,
                seed: i32::try_from(seed).map_err(|_| refuse("seed out of range".into()))?,
                size: self.size,
                map,
                mode,
                tribes: tribes.clone(),
                action_limit,
            };
            let slot = usize::try_from(slot).map_err(|_| refuse("slot out of range".into()))?;
            games.push((slot, config));
        }
        let inner = &mut self.inner;
        py.allow_threads(|| inner.reset(&games)).map_err(refuse)
    }

    /// Start games for `restart_finished` on background threads (gpu backend), after any
    /// queued before: one per entry of `seeds`, with the rest as in `reset`.
    #[pyo3(signature = (seeds, tribes, map=2, mode=4, action_limit=1000))]
    fn queue(
        &mut self,
        seeds: PyArrayLike1<i64, AllowTypeChange>,
        tribes: Vec<i32>,
        map: i32,
        mode: i32,
        action_limit: u32,
    ) -> PyResult<()> {
        let seeds = seeds.as_array();
        let mut games = Vec::with_capacity(seeds.len());
        for &seed in seeds {
            games.push(Config {
                rules: 124,
                seed: i32::try_from(seed).map_err(|_| refuse("seed out of range".into()))?,
                size: self.size,
                map,
                mode,
                tribes: tribes.clone(),
                action_limit,
            });
        }
        match &mut self.inner {
            Inner::Cpu(_) => Err(refuse("queue needs the gpu backend".into())),
            #[cfg(feature = "cuda")]
            Inner::Gpu(b) => b.queue(games).map_err(refuse),
        }
    }

    /// Games queued and not yet used, and of those the ones already built: (queued, ready).
    fn queue_depth(&self) -> PyResult<(usize, usize)> {
        match &self.inner {
            Inner::Cpu(_) => Err(refuse("queue_depth needs the gpu backend".into())),
            #[cfg(feature = "cuda")]
            Inner::Gpu(b) => Ok((b.queued(), b.ready().map_err(refuse)?)),
        }
    }

    /// Give every slot not playing (in slot order) the next queued game (in queue order), as
    /// `reset` would, on the device alone; slots past the queue's end stay as they are. With
    /// `wait` false, only games already built are used. Returns the slots restarted, in queue
    /// order, a slot whose game was refused included (its status already refused). Read the
    /// finished slots' outcomes before: the device arrays show the new games afterwards; the
    /// other slots are untouched (gpu backend).
    #[pyo3(signature = (wait=true))]
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables))] // `wait` is the gpu's
    fn restart_finished<'py>(
        &mut self,
        py: Python<'py>,
        wait: bool,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let slots: Result<Vec<usize>, String> = match &mut self.inner {
            Inner::Cpu(_) => Err("restart_finished needs the gpu backend".into()),
            #[cfg(feature = "cuda")]
            Inner::Gpu(b) => py.allow_threads(|| b.restart_finished(wait)),
        };
        let slots = slots.map_err(refuse)?;
        Ok(Array1::from_iter(slots.into_iter().map(|k| k as i64)).into_pyarray(py))
    }

    /// Apply one move per slot: an index into the slot's legal moves, or -1 to leave the slot
    /// as it is. Returns per slot 0 (no move given), 1 (taken: read the slot's new status) or
    /// 2 (rejected: the slot is not playing or the index is not in its list; nothing
    /// changed). See `APPLIED`.
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        moves: PyArrayLike1<i32, AllowTypeChange>,
    ) -> PyResult<Bound<'py, PyArray1<u8>>> {
        // copied while the interpreter lock is held: the step runs without it
        let moves = moves.as_array().to_vec();
        self.inner.sync().map_err(refuse)?;
        let mut applied = vec![batch::Applied::Skipped; self.inner.len()];
        let inner = &mut self.inner;
        py.allow_threads(|| inner.step(&moves, &mut applied))
            .map_err(refuse)?;
        Ok(Array1::from_iter(applied.iter().map(|&a| a as u8)).into_pyarray(py))
    }

    /// The legality mask of every slot over the fixed action table (`table_slots(size)` bits,
    /// slot i in bit i % 32 of word i / 32): uint32 `[games, words]`, zero for slots not
    /// playing. The cpu backend.
    fn masks<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<u32>>> {
        let b = self.cpu("masks")?;
        let words = batch::table::slots((self.size * self.size) as usize).div_ceil(32);
        let mut out = Array2::<u32>::zeros((b.len(), words));
        let (mut rows, mut mask) = (Vec::new(), Vec::new());
        for slot in 0..b.len() {
            if b.table(slot, &mut rows, &mut mask).map_err(refuse)? {
                out.row_mut(slot).assign(&Array1::from_vec(mask.clone()));
            }
        }
        Ok(out.into_pyarray(py))
    }

    /// The action-table slot of every legal row, in `moves()` order (int64 `[rows]`; slot i's
    /// rows are `offsets[i]:offsets[i + 1]` of `moves()`). The cpu backend.
    fn table_rows<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let b = self.cpu("table_rows")?;
        let (mut rows, mut mask, mut out) = (Vec::new(), Vec::new(), Vec::new());
        for slot in 0..b.len() {
            b.table(slot, &mut rows, &mut mask).map_err(refuse)?;
            out.extend(rows.iter().map(|&r| i64::from(r)));
        }
        Ok(Array1::from_vec(out).into_pyarray(py))
    }

    /// What `table_encode` and `table_decode` need per slot: int32 `[games, 3]`, the board
    /// side, the player to move and the number of seats; -1 for slots not playing.
    fn table_frames<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<i32>>> {
        let b = self.cpu("table_frames")?;
        let mut out = Array2::from_elem((b.len(), 3), -1i32);
        for slot in 0..b.len() {
            if let (batch::Status::Playing, Some(g)) = (b.status(slot), b.game(slot)) {
                let f = batch::outputs::table_frame(g).map_err(refuse)?;
                out.row_mut(slot)
                    .assign(&Array1::from_vec(vec![f.side, f.mover, f.seats]));
            }
        }
        Ok(out.into_pyarray(py))
    }

    /// `step` with one action-table slot per game (int64, `SKIP` to skip) in place of a row
    /// index; a slot no legal row holds is rejected (2) and changes nothing. The cpu backend.
    fn step_table<'py>(
        &mut self,
        py: Python<'py>,
        slots: PyArrayLike1<i64, AllowTypeChange>,
    ) -> PyResult<Bound<'py, PyArray1<u8>>> {
        let slots = slots.as_array().to_vec();
        let b = self.cpu_mut("step_table")?;
        let mut applied = vec![batch::Applied::Skipped; b.len()];
        py.allow_threads(|| b.step_table(&slots, &mut applied))
            .map_err(refuse)?;
        Ok(Array1::from_iter(applied.iter().map(|&a| a as u8)).into_pyarray(py))
    }

    /// Put a multiplayer game's state in `slot`, for the player whose account id is `account`
    /// (its usual text, dashed or not). `state` is the backend's bytes: the rules version, then
    /// the serialized game. The slot plays (status 1) only while that player is to move, with
    /// that player's view and legal moves; while another player is to move it is empty. Returns
    /// the player's id and the index the next command is sent with. cpu backend only.
    fn load(&mut self, slot: usize, state: &[u8], account: &str) -> PyResult<(i32, usize)> {
        let size = self.size;
        let b = self.cpu_mut("load")?;
        // a real state is some tens of kilobytes
        if state.len() > 4 << 20 {
            return Err(refuse("the state is over 4 MiB".into()));
        }
        let wire = (state.get(4..))
            .filter(|_| state[..4] == RULES_VERSION.to_le_bytes())
            .ok_or_else(|| refuse(format!("the state is not of rules version {RULES_VERSION}")))?;
        let account = engine_fast::wire::account(account.as_bytes()).map_err(refuse)?;
        let loaded = b.load(slot, wire, account).map_err(refuse)?;
        if loaded.width != size {
            b.clear(slot);
            return Err(refuse(format!("the game's board is not {size} by {size}")));
        }
        Ok((loaded.seat, loaded.commands))
    }

    /// The legal move `index` of a loaded slot as the command to send: the rules version, then
    /// the serialized command. cpu backend only.
    fn command<'py>(
        &self,
        py: Python<'py>,
        slot: usize,
        index: usize,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let command = self.cpu("command")?.command(slot, index).map_err(refuse)?;
        Ok(PyBytes::new(
            py,
            &[&RULES_VERSION.to_le_bytes()[..], &command].concat(),
        ))
    }

    /// Empty a slot (cpu backend only).
    fn clear(&mut self, slot: usize) -> PyResult<()> {
        let b = self.cpu_mut("clear")?;
        b.clear(slot);
        Ok(())
    }

    /// Copy slot `src` into every slot index in `dsts` in memory (RAM on the cpu backend, VRAM on
    /// the gpu backend with no host round-trip for game state).
    fn clone_slots(&mut self, py: Python<'_>, src: usize, dsts: Vec<usize>) -> PyResult<()> {
        let inner = &mut self.inner;
        py.allow_threads(|| inner.clone_slots(src, &dsts))
            .map_err(refuse)
    }

    /// Copy each `srcs[k]` into `dsts[k]` in a single batched call (pairwise distinct `dsts`,
    /// disjoint from `srcs`). On the gpu backend, executes all pairs in one CUDA kernel launch
    /// directly in VRAM and optionally SplitMix64-mixes non-zero `rng_salts[k]` into destination
    /// `k`'s `gameplay_seed` and `random_hash` (`has_random_hash = 1`) so counterfactual forks draw
    /// independent RNG. Non-zero `rng_salts` require the gpu backend.
    #[pyo3(signature = (srcs, dsts, rng_salts=None))]
    fn clone_pairs(
        &mut self,
        py: Python<'_>,
        srcs: PyArrayLike1<i64, AllowTypeChange>,
        dsts: PyArrayLike1<i64, AllowTypeChange>,
        rng_salts: Option<PyArrayLike1<u64, AllowTypeChange>>,
    ) -> PyResult<()> {
        let srcs_v: Vec<usize> = srcs
            .as_array()
            .iter()
            .map(|&s| usize::try_from(s).map_err(|_| refuse("src slot out of range".into())))
            .collect::<PyResult<_>>()?;
        let dsts_v: Vec<usize> = dsts
            .as_array()
            .iter()
            .map(|&d| usize::try_from(d).map_err(|_| refuse("dst slot out of range".into())))
            .collect::<PyResult<_>>()?;
        let salts_v: Option<Vec<u64>> = rng_salts.map(|a| a.as_array().iter().copied().collect());
        let inner = &mut self.inner;
        py.allow_threads(|| inner.clone_pairs(&srcs_v, &dsts_v, salts_v.as_deref()))
            .map_err(refuse)
    }

    /// Build a sanitized belief-determinized copy of `src` in `dst` for viewer `seat` (cpu backend
    /// only). Overwrites all hidden tiles, unrevealed resources, invisible units, opponent stars/
    /// techs/score, unit IDs, memory, and RNG seeds strictly from the provided belief arrays.
    #[allow(clippy::too_many_arguments)]
    fn determinize_slot(
        &mut self,
        src: usize,
        dst: usize,
        seat: i32,
        terrain: PyArrayLike1<'_, i16, AllowTypeChange>,
        resource: PyArrayLike1<'_, i16, AllowTypeChange>,
        improvement: PyArrayLike1<'_, i16, AllowTypeChange>,
        owner: PyArrayLike1<'_, i16, AllowTypeChange>,
        unit_kind: PyArrayLike1<'_, i16, AllowTypeChange>,
        unit_owner: PyArrayLike1<'_, i16, AllowTypeChange>,
        unit_health: PyArrayLike1<'_, i16, AllowTypeChange>,
        city_level: PyArrayLike1<'_, i16, AllowTypeChange>,
        opp_tech: PyArrayLike1<'_, u8, AllowTypeChange>,
        opp_stars: i32,
        opp_score: i64,
        rng_seed: i64,
    ) -> PyResult<()> {
        let b = self.cpu_mut("determinize_slot")?;
        let terrain_v: Vec<i16> = terrain.as_array().iter().copied().collect();
        let resource_v: Vec<i16> = resource.as_array().iter().copied().collect();
        let improvement_v: Vec<i16> = improvement.as_array().iter().copied().collect();
        let owner_v: Vec<i16> = owner.as_array().iter().copied().collect();
        let unit_kind_v: Vec<i16> = unit_kind.as_array().iter().copied().collect();
        let unit_owner_v: Vec<i16> = unit_owner.as_array().iter().copied().collect();
        let unit_health_v: Vec<i16> = unit_health.as_array().iter().copied().collect();
        let city_level_v: Vec<i16> = city_level.as_array().iter().copied().collect();
        let opp_tech_v: Vec<u8> = opp_tech.as_array().iter().copied().collect();
        let spec = batch::determinize::DeterminizeSpec {
            terrain: &terrain_v,
            resource: &resource_v,
            improvement: &improvement_v,
            owner: &owner_v,
            unit_kind: &unit_kind_v,
            unit_owner: &unit_owner_v,
            unit_health: &unit_health_v,
            city_level: &city_level_v,
            opp_tech: &opp_tech_v,
            opp_stars,
            opp_score,
            rng_seed,
        };
        b.determinize_slot(src, dst, seat, &spec).map_err(refuse)
    }

    /// Build a fresh, engine-valid game in `dst` purely from public view arrays (matching
    /// `Batch.views()` or Arena `Turn`) plus a belief sample (cpu backend only; never reads any
    /// source `Game`). Supports 2–4 players, naval `water`/`carry` units with passengers,
    /// invisible enemy units on explored or unexplored tiles, and custom opponent explored masks.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        dst,
        seat,
        tiles,
        scalars,
        players,
        tech,
        terrain,
        resource,
        improvement,
        owner,
        unit_kind,
        unit_owner,
        unit_health,
        city_level,
        opp_seats,
        opp_tribes,
        opp_tech,
        opp_stars,
        opp_score,
        rng_seed,
        map_type=2,
        mode=4,
        city_work=None,
        city_units=None,
        city_siege=None,
        border_edges=None,
        hidden_enemy_nearby=None,
        progression=None,
        pending_kind=None,
        pending_tile=None,
        pending_opponent=None,
        hidden_unit_kind=None,
        hidden_unit_owner=None,
        hidden_unit_health=None,
        opp_explored=None,
        action_limit=1200,
        peace_offers=vec![],
    ))]
    fn build_world_from_view(
        &mut self,
        dst: usize,
        seat: i32,
        tiles: PyArrayLikeDyn<'_, i16, AllowTypeChange>,
        scalars: PyArrayLike1<'_, i32, AllowTypeChange>,
        players: PyArrayLikeDyn<'_, i64, AllowTypeChange>,
        tech: &Bound<'_, PyAny>,
        terrain: PyArrayLike1<'_, i16, AllowTypeChange>,
        resource: PyArrayLike1<'_, i16, AllowTypeChange>,
        improvement: PyArrayLike1<'_, i16, AllowTypeChange>,
        owner: PyArrayLike1<'_, i16, AllowTypeChange>,
        unit_kind: PyArrayLike1<'_, i16, AllowTypeChange>,
        unit_owner: PyArrayLike1<'_, i16, AllowTypeChange>,
        unit_health: PyArrayLike1<'_, i16, AllowTypeChange>,
        city_level: PyArrayLike1<'_, i16, AllowTypeChange>,
        opp_seats: PyArrayLike1<'_, i32, AllowTypeChange>,
        opp_tribes: PyArrayLike1<'_, i32, AllowTypeChange>,
        opp_tech: PyArrayLikeDyn<'_, u8, AllowTypeChange>,
        opp_stars: PyArrayLike1<'_, i32, AllowTypeChange>,
        opp_score: PyArrayLike1<'_, i64, AllowTypeChange>,
        rng_seed: i64,
        map_type: i32,
        mode: i32,
        city_work: Option<PyArrayLike1<'_, i16, AllowTypeChange>>,
        city_units: Option<PyArrayLike1<'_, i16, AllowTypeChange>>,
        city_siege: Option<PyArrayLike1<'_, i16, AllowTypeChange>>,
        border_edges: Option<PyArrayLike1<'_, i16, AllowTypeChange>>,
        hidden_enemy_nearby: Option<PyArrayLike1<'_, i16, AllowTypeChange>>,
        progression: Option<PyArrayLike1<'_, i32, AllowTypeChange>>,
        pending_kind: Option<i32>,
        pending_tile: Option<i32>,
        pending_opponent: Option<i32>,
        hidden_unit_kind: Option<PyArrayLike1<'_, i16, AllowTypeChange>>,
        hidden_unit_owner: Option<PyArrayLike1<'_, i16, AllowTypeChange>>,
        hidden_unit_health: Option<PyArrayLike1<'_, i16, AllowTypeChange>>,
        opp_explored: Option<PyArrayLikeDyn<'_, u8, AllowTypeChange>>,
        action_limit: i32,
        peace_offers: Vec<i32>,
    ) -> PyResult<()> {
        let size = self.size;
        if size <= 0 {
            return Err(refuse("invalid board size".into()));
        }
        let cells = (size as usize)
            .checked_mul(size as usize)
            .ok_or_else(|| refuse("board size overflow".into()))?;
        let b = self.cpu_mut("build_world_from_view")?;
        let tech_ids = b.tech_ids();
        let opp_seats_v: Vec<i32> = opp_seats.as_array().iter().copied().collect();
        let num_opps = opp_seats_v.len();

        let tiles_v = flat_vec_checked_2d("tiles", tiles, Some(TILE_PLANES.len()), Some(cells))?;
        let scalars_v: Vec<i32> = scalars.as_array().iter().copied().collect();
        let players_v = flat_vec_checked_2d("players", players, None, Some(PLAYER_FIELDS.len()))?;
        let tech_v = extract_own_tech(tech, tech_ids)?;
        let city_work_v: Option<Vec<i16>> =
            city_work.map(|a| a.as_array().iter().copied().collect());
        let city_units_v: Option<Vec<i16>> =
            city_units.map(|a| a.as_array().iter().copied().collect());
        let city_siege_v: Option<Vec<i16>> =
            city_siege.map(|a| a.as_array().iter().copied().collect());
        let border_edges_v: Option<Vec<i16>> =
            border_edges.map(|a| a.as_array().iter().copied().collect());
        let hidden_enemy_nearby_v: Option<Vec<i16>> =
            hidden_enemy_nearby.map(|a| a.as_array().iter().copied().collect());
        let progression_v: Option<Vec<i32>> =
            progression.map(|a| a.as_array().iter().copied().collect());

        let terrain_v: Vec<i16> = terrain.as_array().iter().copied().collect();
        let resource_v: Vec<i16> = resource.as_array().iter().copied().collect();
        let improvement_v: Vec<i16> = improvement.as_array().iter().copied().collect();
        let owner_v: Vec<i16> = owner.as_array().iter().copied().collect();
        let unit_kind_v: Vec<i16> = unit_kind.as_array().iter().copied().collect();
        let unit_owner_v: Vec<i16> = unit_owner.as_array().iter().copied().collect();
        let unit_health_v: Vec<i16> = unit_health.as_array().iter().copied().collect();
        let city_level_v: Vec<i16> = city_level.as_array().iter().copied().collect();
        let hidden_unit_kind_v: Option<Vec<i16>> =
            hidden_unit_kind.map(|a| a.as_array().iter().copied().collect());
        let hidden_unit_owner_v: Option<Vec<i16>> =
            hidden_unit_owner.map(|a| a.as_array().iter().copied().collect());
        let hidden_unit_health_v: Option<Vec<i16>> =
            hidden_unit_health.map(|a| a.as_array().iter().copied().collect());
        let opp_tribes_v: Vec<i32> = opp_tribes.as_array().iter().copied().collect();
        let opp_tech_v = flat_vec_checked_2d("opp_tech", opp_tech, Some(num_opps), None)?;
        let opp_stars_v: Vec<i32> = opp_stars.as_array().iter().copied().collect();
        let opp_score_v: Vec<i64> = opp_score.as_array().iter().copied().collect();
        let opp_explored_v: Option<Vec<u8>> = opp_explored
            .map(|oe| flat_vec_checked_2d("opp_explored", oe, Some(num_opps), Some(cells)))
            .transpose()?;

        let pub_view = batch::determinize::PublicViewSpec {
            width: size,
            height: size,
            map_type,
            mode,
            seat,
            tiles: &tiles_v,
            scalars: &scalars_v,
            players: &players_v,
            tech: &tech_v,
            city_work: city_work_v.as_deref(),
            city_units: city_units_v.as_deref(),
            city_siege: city_siege_v.as_deref(),
            border_edges: border_edges_v.as_deref(),
            hidden_enemy_nearby: hidden_enemy_nearby_v.as_deref(),
            progression: progression_v.as_deref(),
            pending_kind,
            pending_tile,
            pending_opponent,
            peace_offers: &peace_offers,
        };
        let belief = batch::determinize::WorldBeliefSpec {
            terrain: &terrain_v,
            resource: &resource_v,
            improvement: &improvement_v,
            owner: &owner_v,
            unit_kind: &unit_kind_v,
            unit_owner: &unit_owner_v,
            unit_health: &unit_health_v,
            city_level: &city_level_v,
            hidden_unit_kind: hidden_unit_kind_v.as_deref(),
            hidden_unit_owner: hidden_unit_owner_v.as_deref(),
            hidden_unit_health: hidden_unit_health_v.as_deref(),
            opp_seats: &opp_seats_v,
            opp_tribes: &opp_tribes_v,
            opp_tech: &opp_tech_v,
            opp_stars: &opp_stars_v,
            opp_score: &opp_score_v,
            opp_explored: opp_explored_v.as_deref(),
            rng_seed,
        };
        b.build_world_from_view(dst, &pub_view, &belief, action_limit)
            .map_err(refuse)
    }

    /// Per slot: 0 empty, 1 playing, 2 ended, 3 truncated, 4 refused, 5 failed (`STATUS`).
    fn status<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<u8>>> {
        self.inner.sync().map_err(refuse)?;
        Ok(
            Array1::from_iter((0..self.inner.len()).map(|i| self.inner.status(i) as u8))
                .into_pyarray(py),
        )
    }

    /// Per slot: the winner's player id once the game has ended, else 0.
    fn winner<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i32>>> {
        self.inner.sync().map_err(refuse)?;
        Ok(Array1::from_iter((0..self.inner.len()).map(|i| self.inner.winner(i))).into_pyarray(py))
    }

    /// Why a slot was refused or failed ("" otherwise).
    fn reason(&mut self, slot: usize) -> PyResult<String> {
        self.inner.sync().map_err(refuse)?;
        if slot >= self.inner.len() {
            return Err(refuse("slot out of range".into()));
        }
        Ok(self.inner.reason(slot).to_owned())
    }

    /// The legal moves of every playing slot: `(offsets, moves)`. Slot `i`'s moves are rows
    /// `offsets[i]:offsets[i + 1]` of `moves`, whose columns are `MOVE_FIELDS`; within a slot
    /// they are sorted. The index to pass to `step` is the row's position within its slot.
    #[allow(clippy::type_complexity)]
    fn moves<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray2<i32>>)> {
        self.inner.sync().map_err(refuse)?;
        let n = self.inner.len();
        let mut offsets = Vec::with_capacity(n + 1);
        let mut rows = Vec::new();
        offsets.push(0i64);
        for i in 0..n {
            rows.extend(self.inner.moves(i).iter().flatten().copied());
            offsets.push((rows.len() / batch::MOVE_FIELDS.len()) as i64);
        }
        let shape = (
            rows.len() / batch::MOVE_FIELDS.len(),
            batch::MOVE_FIELDS.len(),
        );
        let moves = Array2::from_shape_vec(shape, rows).map_err(|e| refuse(e.to_string()))?;
        Ok((
            Array1::from(offsets).into_pyarray(py),
            moves.into_pyarray(py),
        ))
    }

    /// What the player to move may know, for every slot: `(tiles, scalars, players, tech)`.
    /// - `tiles`: int16 `[games, len(TILE_PLANES), size * size]`, tile index `y * size + x`;
    /// - `scalars`: int32 `[games, len(SCALAR_FIELDS)]`;
    /// - `players`: int64 `[games, 4, len(PLAYER_FIELDS)]`, the viewer first, then the
    ///   players it has met;
    /// - `tech`: int16 `[games, number of technology ids]`, the viewer's technologies in
    ///   ascending order.
    ///
    /// Rows of a slot that is not playing, and unused entries, are -1.
    fn views<'py>(&mut self, py: Python<'py>) -> PyResult<Views<'py>> {
        self.view_arrays(py, false)
    }

    /// The view of the next seat in turn order after the player to move (the other player in
    /// a 2-seat game; when every other player is dead, the next of them), laid out as `views`;
    /// -1 in slots not playing. For a privileged critic only: it shows what the mover's view
    /// hides, and must never reach an actor's input. Every other output is the same with or
    /// without it. Needs `outputs=("other_view",)`. Raises while any slot holds a loaded live
    /// game, whose other seat is a real opponent.
    fn other_views<'py>(&mut self, py: Python<'py>) -> PyResult<Views<'py>> {
        self.asked("other_view")?;
        self.view_arrays(py, true)
    }
}

fn frame(size: i32, mover: i32, seats: i32) -> PyResult<batch::table::Frame> {
    if !::engine_fast::reset::side_admitted(size)
        || !(2..=4).contains(&seats)
        || !(1..=seats).contains(&mover)
    {
        return Err(refuse(
            "a board side 8 or 11 to 30, 2 to 4 seats, a mover among them".into(),
        ));
    }
    Ok(batch::table::Frame {
        side: size,
        mover,
        seats,
    })
}

/// The number of slots of the action table on a board of side `size`.
#[pyfunction]
fn table_slots(size: i32) -> PyResult<usize> {
    frame(size, 1, 2)?;
    Ok(batch::table::slots((size * size) as usize))
}

/// Where the table's blocks start: (global, unit, attack, tile, move, end).
#[pyfunction]
fn table_blocks(size: i32) -> PyResult<[usize; 6]> {
    frame(size, 1, 2)?;
    Ok(batch::table::blocks((size * size) as usize))
}

/// The action-table slot of each row (int32 `[n, 5]` or `[n, 6]`: kind, source, target, option,
/// opponent, and price, which is not read), for the player `mover` of a game of `seats` seats
/// on side `size`: int64 `[n]`. Raises on a row that does not encode.
#[pyfunction]
fn table_encode<'py>(
    py: Python<'py>,
    rows: numpy::PyReadonlyArray2<'py, i32>,
    size: i32,
    mover: i32,
    seats: i32,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let f = frame(size, mover, seats)?;
    let rows = rows.as_array();
    if !(5..=6).contains(&rows.ncols()) {
        return Err(refuse("rows of 5 or 6 fields".into()));
    }
    let mut out = Vec::with_capacity(rows.nrows());
    for r in rows.rows() {
        let m = [r[0], r[1], r[2], r[3], r[4], -1];
        out.push(batch::table::encode(&m, &f).map_err(refuse)? as i64);
    }
    Ok(Array1::from_vec(out).into_pyarray(py))
}

/// The five identifying fields (kind, source, target, option, opponent) of each slot: int32
/// `[n, 5]`, a row of -1 for a slot no move uses.
#[pyfunction]
fn table_decode<'py>(
    py: Python<'py>,
    slots: PyArrayLike1<i64, AllowTypeChange>,
    size: i32,
    mover: i32,
    seats: i32,
) -> PyResult<Bound<'py, PyArray2<i32>>> {
    let f = frame(size, mover, seats)?;
    let slots = slots.as_array();
    let mut out = Array2::from_elem((slots.len(), 5), -1i32);
    for (k, &s) in slots.iter().enumerate() {
        if let Some(fields) = usize::try_from(s)
            .ok()
            .and_then(|s| batch::table::decode(s, &f))
        {
            out.row_mut(k).assign(&Array1::from_vec(fields.to_vec()));
        }
    }
    Ok(out.into_pyarray(py))
}

#[pymodule(name = "engine_fast")]
fn python_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Batch>()?;
    m.add_function(wrap_pyfunction!(table_slots, m)?)?;
    m.add_function(wrap_pyfunction!(table_blocks, m)?)?;
    m.add_function(wrap_pyfunction!(table_encode, m)?)?;
    m.add_function(wrap_pyfunction!(table_decode, m)?)?;
    m.add("TABLE_SCHEMA", batch::table::SCHEMA)?;
    m.add("RULES", 124)?;
    // what a caller that pins rule data checks the carried rules against
    m.add("RULES_SHA256", sha256(RULES))?;
    m.add("TILE_PLANES", TILE_PLANES.to_vec())?;
    m.add("MOVE_FIELDS", batch::MOVE_FIELDS.to_vec())?;
    m.add("SCALAR_FIELDS", SCALAR_FIELDS.to_vec())?;
    m.add("PLAYER_FIELDS", PLAYER_FIELDS.to_vec())?;
    m.add(
        "STATUS",
        vec![
            "empty",
            "playing",
            "ended",
            "truncated",
            "refused",
            "failed",
        ],
    )?;
    m.add("APPLIED", vec!["skipped", "taken", "rejected"])?;
    m.add(
        "KINDS",
        batch::KINDS
            .into_iter()
            .collect::<std::collections::BTreeMap<_, _>>(),
    )?;
    m.add("SKIP", batch::SKIP)?;
    m.add(
        "DEVICE_ARRAYS",
        vec![
            "status", "winner", "counts", "applied", "moves", "tiles", "scalars", "players", "tech",
        ],
    )?;
    m.add("OUTPUTS", OUTPUTS.to_vec())?;
    m.add(
        "PROGRESSION",
        batch::outputs::PROGRESSION
            .iter()
            .map(|&(name, rows, fields)| (name, rows, fields.to_vec()))
            .collect::<Vec<_>>(),
    )?;
    m.add("PROGRESSION_LEN", PROGRESSION_LEN)?;
    m.add("SCOREBOARD_FIELDS", SCOREBOARD_FIELDS.to_vec())?;
    m.add("PREVIEW_FIELDS", batch::outputs::PREVIEW_FIELDS.to_vec())?;
    #[cfg(feature = "cuda")]
    m.add_class::<device::DeviceArray>()?;
    Ok(())
}
