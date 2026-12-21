//! Writer for RDS files.

use crate::constants::*;
use crate::error::{Error, Result};
use crate::types::{Attributes, Complex, FactorData, Logical, PairlistElement, RObject};
use byteorder::{BigEndian, WriteBytesExt};
use flate2::write::GzEncoder;
use flate2::Compression;
use indexmap::IndexMap;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::io::Write;
use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::{fs, fs::File, io::BufWriter, path::Path};

macro_rules! debug_log {
    ($($arg:tt)*) => {{
        #[cfg(feature = "debug-logging")]
        {
            eprintln!($($arg)*);
        }
        #[cfg(not(feature = "debug-logging"))]
        {
            let _ = format_args!($($arg)*);
        }
    }};
}

// Note: Thread-local state (WRITE_STACK, WRITE_DEPTH, WRITE_CALLS) removed for thread safety.
// These were only used for debugging and cycle detection.
// Cycle detection is now handled by ref_table which already tracks object pointers.
thread_local! {
    static WRITE_DEPTH: Cell<usize> = const { Cell::new(0) };
    static WRITE_STACK: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

struct WriteDepthGuard;

impl WriteDepthGuard {
    fn new(obj: &RObject) -> Self {
        if std::env::var("RDS_DEBUG_DEPTH").is_ok() {
            WRITE_DEPTH.with(|depth| {
                let next = depth.get() + 1;
                depth.set(next);
                if next > 2000 {
                    panic!(
                        "write_rds recursion depth exceeded on {}",
                        obj.variant_name()
                    );
                }
            });
        }
        WriteDepthGuard
    }
}

impl Drop for WriteDepthGuard {
    fn drop(&mut self) {
        if std::env::var("RDS_DEBUG_DEPTH").is_ok() {
            WRITE_DEPTH.with(|depth| {
                let current = depth.get();
                if current > 0 {
                    depth.set(current - 1);
                }
            });
        }
    }
}

fn stack_key(obj: &RObject) -> usize {
    match obj {
        RObject::Shared(inner) => Arc::as_ptr(inner) as usize,
        _ => obj as *const RObject as usize,
    }
}

struct WriteStackGuard {
    key: usize,
}

impl WriteStackGuard {
    fn new(obj: &RObject) -> Option<Self> {
        let key = stack_key(obj);
        let already_in_stack = WRITE_STACK.with(|stack| stack.borrow().contains(&key));
        if already_in_stack {
            return None;
        }
        WRITE_STACK.with(|stack| stack.borrow_mut().push(key));
        Some(WriteStackGuard { key })
    }
}

impl Drop for WriteStackGuard {
    fn drop(&mut self) {
        WRITE_STACK.with(|stack| {
            let mut stack = stack.borrow_mut();
            if let Some(pos) = stack.iter().rposition(|k| *k == self.key) {
                stack.remove(pos);
            }
        });
    }
}

/// Reference table mirroring the one R's reader builds.
///
/// R's unserializer appends an entry to a single reference table for every
/// SYMSXP, ENVSXP, NAMESPACESXP, PACKAGESXP, PERSISTSXP, EXTPTRSXP and
/// WEAKREFSXP it reads, in stream order, and a REFSXP names an entry by its
/// 1-based position. To stay in step, the writer allocates an index at
/// exactly the point it emits one of those items (`allocate`), and nowhere
/// else. The maps below only decide whether a repeat can be emitted as a
/// REFSXP instead:
/// - symbols are interned in R, so they are deduplicated by name;
/// - namespaces and package environments by their name vector;
/// - environments by the identity of their `Shared` wrapper, the only
///   identity the parser preserves. A plain (non-`Shared`) environment is
///   always written in full.
struct RefTable {
    /// Index the next referenceable item will receive.
    next_index: u32,
    /// Namespace / package environment key -> reference index.
    namespace_refs: HashMap<String, u32>,
    /// Symbol name -> reference index.
    symbol_refs: HashMap<Arc<str>, u32>,
    /// `Shared` environment (Arc pointer) -> reference index.
    env_refs: HashMap<usize, u32>,
}

impl RefTable {
    fn new() -> Self {
        RefTable {
            next_index: 1, // R uses 1-based reference indices
            namespace_refs: HashMap::new(),
            symbol_refs: HashMap::new(),
            env_refs: HashMap::new(),
        }
    }

    /// Allocate the index R's reader assigns to the referenceable item about
    /// to be written.
    fn allocate(&mut self) -> u32 {
        let idx = self.next_index;
        self.next_index += 1;
        idx
    }

    /// Index of a namespace / package environment written earlier, if any.
    fn check_namespace(&self, kind: &str, names: &[Arc<str>]) -> Option<u32> {
        self.namespace_refs
            .get(&Self::namespace_key(kind, names))
            .copied()
    }

    /// Dedup key for namespace-like objects; `kind` keeps namespaces and
    /// package environments in separate key spaces.
    fn namespace_key(kind: &str, names: &[Arc<str>]) -> String {
        let joined = names
            .iter()
            .map(|s| s.as_ref())
            .collect::<Vec<_>>()
            .join("::");
        format!("{}::{}", kind, joined)
    }
}

/// Shared object context for tracking identity across unwrapping.
#[derive(Copy, Clone, Debug)]
struct SharedInfo {
    #[allow(dead_code)]
    arc_ptr: usize, // Arc::as_ptr() value for identity tracking
}

/// Where a symbol is being written. Only used for debug logging: R uses the
/// same reference table for symbols in every position.
#[derive(Copy, Clone, Debug)]
enum SymbolContext {
    Tag,
    NonTag,
    NonTagPreferSymbol,
}

/// Kept as a parameter of the write functions; all symbol state now lives in
/// `RefTable::symbol_refs`.
struct SymbolTracker;

impl SymbolTracker {
    fn new() -> Self {
        SymbolTracker
    }
}

/// Write a symbol: a REFSXP if a symbol of this name was written before,
/// otherwise a SYMSXP, which takes the next reference index.
fn write_symbol_with_tracking<W: Write>(
    writer: &mut W,
    name: Arc<str>,
    _shared_ptr: Option<usize>,
    context: SymbolContext,
    ref_table: &mut RefTable,
    _symbol_tracker: &mut SymbolTracker,
) -> Result<u32> {
    if let Some(&idx) = ref_table.symbol_refs.get(&name) {
        if std::env::var("RDS_DEBUG_SYMBOL").is_ok() {
            debug_log!("[SYMBOL] REFSXP '{}' idx={} ctx={:?}", name, idx, context);
        }
        write_refsxp(writer, idx)?;
        return Ok(idx);
    }

    write_flags(writer, SYMSXP, false, false, false)?;
    write_charsxp(writer, Some(name.as_ref()))?;
    let idx = ref_table.allocate();
    if std::env::var("RDS_DEBUG_SYMBOL").is_ok() {
        debug_log!("[SYMBOL] SYMSXP '{}' idx={} ctx={:?}", name, idx, context);
    }
    ref_table.symbol_refs.insert(name, idx);
    Ok(idx)
}

/// Extract symbol name and Shared pointer (if any) from an object.
fn symbol_name_and_ptr(obj: &RObject) -> Option<(Arc<str>, Option<usize>)> {
    match obj {
        RObject::Symbol(name) => Some((name.clone(), None)),
        RObject::Shared(arc) => {
            let inner = arc.read().unwrap();
            match &*inner {
                RObject::Symbol(name) => Some((name.clone(), Some(Arc::as_ptr(arc) as usize))),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Whether an object is serialized as an ENVSXP (and so takes a reference
/// index when written).
fn is_environment(obj: &RObject) -> bool {
    match obj {
        RObject::Environment { .. } => true,
        RObject::WithAttributes { object, .. } => matches!(**object, RObject::Environment { .. }),
        RObject::S3Object(data) => matches!(*data.base, RObject::Environment { .. }),
        _ => false,
    }
}

/// Write an RObject to RDS format.
/// Returns the serialized bytes (gzip compressed).
pub fn write_rds(obj: &RObject) -> Result<Vec<u8>> {
    let mut buffer = Vec::new();
    write_rds_streaming(obj, &mut buffer)?;
    Ok(buffer)
}

/// Write an RObject to a streaming sink (gzip compressed).
pub fn write_rds_streaming<W: Write>(obj: &RObject, sink: W) -> Result<()> {
    write_rds_streaming_with_compression(obj, sink, Compression::default())
}

/// Write an RObject to a streaming sink with an explicit compression level.
pub fn write_rds_streaming_with_compression<W: Write>(
    obj: &RObject,
    sink: W,
    compression: Compression,
) -> Result<()> {
    if !obj.is_fully_loaded() {
        return Err(Error::CannotWriteLazyObject);
    }

    let mut encoder = GzEncoder::new(sink, compression);

    write_header(&mut encoder)?;

    let mut ref_table = RefTable::new();
    let mut symbol_tracker = SymbolTracker::new();

    write_object(&mut encoder, obj, &mut ref_table, &mut symbol_tracker)?;
    encoder.finish()?;

    Ok(())
}

/// Write an RObject to disk atomically (native only).
#[cfg(not(target_arch = "wasm32"))]
pub fn write_rds_atomic<P: AsRef<Path>>(obj: &RObject, path: P) -> Result<()> {
    let path = path.as_ref();
    let temp_path = path.with_extension("tmp");

    {
        let file = File::create(&temp_path)?;
        let writer = BufWriter::new(file);
        write_rds_streaming(obj, writer)?;
    }

    fs::rename(&temp_path, path)?;
    Ok(())
}

/// Write the RDS file header.
fn write_header<W: Write>(writer: &mut W) -> Result<()> {
    // Magic bytes: 'X\n' for XDR format (big-endian)
    writer.write_all(b"X\n")?;

    // Format version: 3 (current version used by R 4.x)
    writer.write_u32::<BigEndian>(3)?;

    // R version that wrote the file: 4.3.3 (0x00040303)
    writer.write_u32::<BigEndian>(0x00040303)?;

    // Minimum R version needed: 3.5.0 (0x00030500)
    writer.write_u32::<BigEndian>(0x00030500)?;

    // Version 3 requires native encoding information
    let encoding = b"UTF-8";
    writer.write_u32::<BigEndian>(encoding.len() as u32)?;
    writer.write_all(encoding)?;

    Ok(())
}

/// Write an R object to the stream.
fn write_object<W: Write>(
    writer: &mut W,
    obj: &RObject,
    ref_table: &mut RefTable,
    symbol_tracker: &mut SymbolTracker,
) -> Result<()> {
    write_object_with_context(
        writer,
        obj,
        ref_table,
        symbol_tracker,
        SymbolContext::NonTag,
    )
}

fn write_object_with_context<W: Write>(
    writer: &mut W,
    obj: &RObject,
    ref_table: &mut RefTable,
    symbol_tracker: &mut SymbolTracker,
    symbol_context: SymbolContext,
) -> Result<()> {
    write_object_inner(
        writer,
        obj,
        ref_table,
        symbol_tracker,
        symbol_context,
        true,
        None,
    )
}

/// Internal helper with toggle to skip ref tracking (used when descending into Shared inner).
fn write_object_inner<W: Write>(
    writer: &mut W,
    obj: &RObject,
    ref_table: &mut RefTable,
    symbol_tracker: &mut SymbolTracker,
    symbol_context: SymbolContext,
    allow_ref_tracking: bool,
    shared_info: Option<SharedInfo>,
) -> Result<()> {
    // A `Shared` environment seen before is a back-reference. Check this
    // before the cycle guard: an environment reachable from its own frame
    // (a closure defined in it, say) must become a REFSXP, as R writes it,
    // not be cut off.
    if let RObject::Shared(inner) = obj {
        let ptr = Arc::as_ptr(inner) as usize;
        if let Some(&idx) = ref_table.env_refs.get(&ptr) {
            write_refsxp(writer, idx)?;
            return Ok(());
        }
    }

    let _depth_guard = WriteDepthGuard::new(obj);
    let _stack_guard = match WriteStackGuard::new(obj) {
        Some(guard) => guard,
        None => {
            if std::env::var("RDS_DEBUG").is_ok() {
                debug_log!(
                    "[WRITE] Cycle detected for type={}, writing NULL",
                    obj.variant_name()
                );
            }
            return write_null(writer);
        }
    };

    // `Shared` marks an object the parser saw more than once. Symbols and
    // namespaces are deduplicated by name further down, so only environments
    // need their identity recorded here; everything else is written as its
    // inner value.
    if let RObject::Shared(inner) = obj {
        let guard = inner.read().unwrap();
        let shared_info = Some(SharedInfo {
            arc_ptr: Arc::as_ptr(inner) as usize,
        });
        let index_allocated = is_environment(&guard);
        if index_allocated {
            let idx = ref_table.allocate();
            ref_table.env_refs.insert(Arc::as_ptr(inner) as usize, idx);
        }
        return write_object_inner(
            writer,
            &guard,
            ref_table,
            symbol_tracker,
            symbol_context,
            !index_allocated,
            shared_info,
        );
    }

    // An environment takes the next reference index when written, unless a
    // `Shared` wrapper already allocated it (`allow_ref_tracking == false`).
    if allow_ref_tracking && is_environment(obj) {
        ref_table.allocate();
    }

    match obj {
        RObject::Null => write_null(writer),
        RObject::Integer(vec) => write_integer_vector(writer, vec),
        RObject::Real(vec) => write_real_vector(writer, vec),
        RObject::Logical(vec) => write_logical_vector(writer, vec),
        RObject::Character(vec) => {
            // Character vectors are always written as STRSXP
            // Symbols (SYMSXP) are only written in specific contexts like pairlist tags
            // or Language function positions, not here
            write_character_vector(writer, vec)
        }
        RObject::Symbol(name) => {
            // Write as SYMSXP - used for R's symbol table and special markers
            // Phase 5: Use write_symbol_with_tracking for non-TAG symbols
            let ptr_opt = shared_info.map(|si| si.arc_ptr);

            if std::env::var("RDS_DEBUG_SYMBOL").is_ok() {
                debug_log!(
                    "[SYMBOL ARM] Reached Symbol arm for '{}' ptr={:?}",
                    name,
                    ptr_opt.map(|p| format!("{:#x}", p))
                );
            }

            write_symbol_with_tracking(
                writer,
                name.clone(),
                ptr_opt,
                symbol_context,
                ref_table,
                symbol_tracker,
            )?;
            Ok(())
        }
        RObject::Raw(vec) => write_raw_vector(writer, vec),
        RObject::Complex(vec) => write_complex_vector(writer, vec),
        RObject::List(elements) => {
            write_list(writer, elements, ref_table, symbol_tracker, symbol_context)
        }
        RObject::Expression(elements) => {
            write_expression(writer, elements, ref_table, symbol_tracker, symbol_context)
        }
        RObject::Pairlist(elements) => {
            write_pairlist(writer, elements, ref_table, symbol_tracker, symbol_context)
        }
        RObject::Language { function, args } => write_language(
            writer,
            function,
            args,
            ref_table,
            symbol_tracker,
            symbol_context,
        ),
        RObject::Closure {
            formals,
            body,
            environment,
        } => write_closure(
            writer,
            formals,
            body,
            environment,
            ref_table,
            symbol_tracker,
        ),
        RObject::Environment {
            enclosing,
            frame,
            hashtab,
        } => write_environment(
            writer,
            enclosing,
            frame,
            hashtab,
            ref_table,
            symbol_tracker,
            symbol_context,
        ),
        RObject::Promise {
            value,
            expression,
            environment,
        } => write_promise(
            writer,
            value,
            expression,
            environment,
            ref_table,
            symbol_tracker,
            symbol_context,
        ),
        RObject::Special { name } => write_special(writer, name.as_ref()),
        RObject::Builtin { name } => write_builtin(writer, name.as_ref()),
        RObject::Bytecode {
            code,
            constants,
            expr,
        } => write_bytecode(
            writer,
            code,
            constants,
            expr,
            ref_table,
            symbol_tracker,
            symbol_context,
        ),
        RObject::DataFrame(data) => write_dataframe(
            writer,
            &data.columns,
            &data.row_names,
            ref_table,
            symbol_tracker,
            symbol_context,
        ),
        RObject::Factor(data) => {
            write_factor(writer, data, ref_table, symbol_tracker, symbol_context)
        }
        RObject::S3Object(data) => write_s3_object(
            writer,
            &data.base,
            &data.class,
            &data.attributes,
            ref_table,
            symbol_tracker,
            symbol_context,
        ),
        RObject::S4Object(data) => write_s4_object(
            writer,
            &data.class,
            data.package.as_ref(),
            &data.slots,
            ref_table,
            symbol_tracker,
            symbol_context,
        ),
        RObject::Namespace(names) => write_namespace(writer, names, ref_table),
        RObject::PackageEnv(names) => write_package_env(writer, names, ref_table),
        RObject::GlobalEnv => write_global_env(writer),
        RObject::BaseEnv => write_base_env(writer),
        RObject::EmptyEnv => write_empty_env(writer),
        RObject::MissingArg => write_missing_arg(writer),
        RObject::UnboundValue => write_unbound_value(writer),
        RObject::WithAttributes { object, attributes } => write_object_with_attributes(
            writer,
            object,
            attributes,
            ref_table,
            symbol_tracker,
            symbol_context,
        ),
        RObject::Shared(_) => {
            // Shared should have been handled in the ref tracking block above.
            // If we reach here, something went wrong.
            Err(Error::InvalidFormat(
                "Unexpected Shared object in match - should have been handled earlier".to_string(),
            ))
        }
    }
}

/// Write NULL.
fn write_null<W: Write>(writer: &mut W) -> Result<()> {
    // Use NILVALUE_SXP (254) for singleton NULL
    write_flags(writer, NILVALUE_SXP, false, false, false)?;
    Ok(())
}

/// Write global environment reference (GLOBALENV_SXP).
fn write_global_env<W: Write>(writer: &mut W) -> Result<()> {
    write_flags(writer, GLOBALENV_SXP, false, false, false)?;
    Ok(())
}

/// Write base environment reference (BASEENV_SXP).
fn write_base_env<W: Write>(writer: &mut W) -> Result<()> {
    write_flags(writer, BASEENV_SXP, false, false, false)?;
    Ok(())
}

/// Write empty environment reference (EMPTYENV_SXP).
fn write_empty_env<W: Write>(writer: &mut W) -> Result<()> {
    write_flags(writer, EMPTYENV_SXP, false, false, false)?;
    Ok(())
}

/// Write missing argument marker (MISSINGARG_SXP).
fn write_missing_arg<W: Write>(writer: &mut W) -> Result<()> {
    write_flags(writer, MISSINGARG_SXP, false, false, false)?;
    Ok(())
}

/// Write unbound value marker (UNBOUNDVALUE_SXP).
fn write_unbound_value<W: Write>(writer: &mut W) -> Result<()> {
    write_flags(writer, UNBOUNDVALUE_SXP, false, false, false)?;
    Ok(())
}

/// Write a namespace reference (NAMESPACESXP).
/// This triggers automatic package loading when the RDS file is read in R.
fn write_namespace<W: Write>(
    writer: &mut W,
    names: &[Arc<str>],
    ref_table: &mut RefTable,
) -> Result<()> {
    write_string_vec_env(writer, names, NAMESPACESXP_SERIAL, "ns", ref_table)
}

/// Write a package environment (PACKAGESXP): same OutStringVec wire shape as
/// a namespace, but R resolves the name via R_FindPackageEnv on load.
fn write_package_env<W: Write>(
    writer: &mut W,
    names: &[Arc<str>],
    ref_table: &mut RefTable,
) -> Result<()> {
    write_string_vec_env(writer, names, PACKAGESXP, "pkg", ref_table)
}

fn write_string_vec_env<W: Write>(
    writer: &mut W,
    names: &[Arc<str>],
    wire_type: u32,
    kind: &str,
    ref_table: &mut RefTable,
) -> Result<()> {
    // A namespace / package environment written before is a back-reference.
    if let Some(ref_idx) = ref_table.check_namespace(kind, names) {
        write_refsxp(writer, ref_idx)?;
        return Ok(());
    }

    // First occurrence: it takes the next reference index. Uses
    // NAMESPACESXP_SERIAL (249), not NAMESPACESXP (123).
    let idx = ref_table.allocate();
    ref_table
        .namespace_refs
        .insert(RefTable::namespace_key(kind, names), idx);

    write_flags(writer, wire_type, false, false, false)?;

    // Write as OutStringVec format: flags, length, then CHARSXP entries
    writer.write_u32::<BigEndian>(0)?; // unused flags
    writer.write_u32::<BigEndian>(names.len() as u32)?;

    for name in names {
        write_charsxp(writer, Some(name.as_ref()))?;
    }

    Ok(())
}

/// Write a reference to a previously written object (REFSXP).
fn write_refsxp<W: Write>(writer: &mut W, ref_index: u32) -> Result<()> {
    // REFSXP encodes the reference index in the flags field
    // The format is: type=255 (REFSXP), with the index in bits 8-31
    let flags = REFSXP | (ref_index << 8);
    writer.write_u32::<BigEndian>(flags)?;
    Ok(())
}

/// Write flags (type + attribute/tag bits).
fn write_flags<W: Write>(
    writer: &mut W,
    sexp_type: u32,
    has_attr: bool,
    has_tag: bool,
    is_s4: bool,
) -> Result<()> {
    write_flags_with_object(writer, sexp_type, has_attr, has_tag, is_s4, false)
}

fn write_flags_with_object<W: Write>(
    writer: &mut W,
    sexp_type: u32,
    has_attr: bool,
    has_tag: bool,
    is_s4: bool,
    is_object: bool,
) -> Result<()> {
    let mut flags = sexp_type;
    if has_attr {
        flags |= HAS_ATTR_BIT;
    }
    if has_tag {
        flags |= HAS_TAG_BIT;
    }
    if is_s4 {
        // S4 objects need both IS_OBJECT_BIT (bit 8) and S4_LEVELS (bit 4 in gp field)
        flags |= IS_OBJECT_BIT;
        flags |= S4_LEVELS;
    } else if is_object {
        // S3 objects (like data.frame) need IS_OBJECT_BIT but not S4_LEVELS
        flags |= IS_OBJECT_BIT;
    }
    writer.write_u32::<BigEndian>(flags)?;
    Ok(())
}

/// Write an integer vector.
fn write_integer_vector<W: Write>(writer: &mut W, vec: &[i32]) -> Result<()> {
    write_flags(writer, INTSXP, false, false, false)?;
    writer.write_u32::<BigEndian>(vec.len() as u32)?;
    for &val in vec {
        writer.write_i32::<BigEndian>(val)?;
    }
    Ok(())
}

/// Write a real (double) vector.
fn write_real_vector<W: Write>(writer: &mut W, vec: &[f64]) -> Result<()> {
    write_flags(writer, REALSXP, false, false, false)?;
    writer.write_u32::<BigEndian>(vec.len() as u32)?;
    for &val in vec {
        writer.write_f64::<BigEndian>(val)?;
    }
    Ok(())
}

/// Write a logical vector.
fn write_logical_vector<W: Write>(writer: &mut W, vec: &[Logical]) -> Result<()> {
    write_flags(writer, LGLSXP, false, false, false)?;
    writer.write_u32::<BigEndian>(vec.len() as u32)?;
    for logical in vec {
        let val = match logical {
            Logical::False => 0i32,
            Logical::True => 1i32,
            Logical::Na => RObject::NA_INTEGER,
        };
        writer.write_i32::<BigEndian>(val)?;
    }
    Ok(())
}

/// Write a character vector.
fn write_character_vector<W: Write>(writer: &mut W, vec: &[Option<Arc<str>>]) -> Result<()> {
    write_flags(writer, STRSXP, false, false, false)?;
    writer.write_u32::<BigEndian>(vec.len() as u32)?;
    for s in vec {
        write_charsxp(writer, s.as_deref())?;
    }
    Ok(())
}

/// Write a CHARSXP (internal string).
fn write_charsxp<W: Write>(writer: &mut W, s: Option<&str>) -> Result<()> {
    let Some(s) = s else {
        // NA_character_: R writes a bare CHARSXP flags word (no encoding
        // level bits) followed by length -1 and no bytes. Verified against
        // R's own output for serialize(c("NA", NA_character_)).
        writer.write_u32::<BigEndian>(CHARSXP)?;
        writer.write_i32::<BigEndian>(-1)?;
        return Ok(());
    };
    let bytes = s.as_bytes();
    // Check if the string is ASCII
    let is_ascii = bytes.iter().all(|&b| b < 128);
    // Build flags with ASCII encoding bit if applicable
    let mut flags = CHARSXP;
    if is_ascii {
        flags |= ASCII_LEVELS;
    }
    writer.write_u32::<BigEndian>(flags)?;
    writer.write_u32::<BigEndian>(bytes.len() as u32)?;
    writer.write_all(bytes)?;
    Ok(())
}

/// Write a raw vector.
fn write_raw_vector<W: Write>(writer: &mut W, vec: &[u8]) -> Result<()> {
    write_flags(writer, RAWSXP, false, false, false)?;
    writer.write_u32::<BigEndian>(vec.len() as u32)?;
    writer.write_all(vec)?;
    Ok(())
}

/// Write a complex vector.
fn write_complex_vector<W: Write>(writer: &mut W, vec: &[Complex]) -> Result<()> {
    write_flags(writer, CPLXSXP, false, false, false)?;
    writer.write_u32::<BigEndian>(vec.len() as u32)?;
    for complex in vec {
        writer.write_f64::<BigEndian>(complex.real)?;
        writer.write_f64::<BigEndian>(complex.imaginary)?;
    }
    Ok(())
}

/// Write a list (VECSXP).
fn write_list<W: Write>(
    writer: &mut W,
    elements: &[RObject],
    ref_table: &mut RefTable,
    symbol_tracker: &mut SymbolTracker,
    symbol_context: SymbolContext,
) -> Result<()> {
    write_flags(writer, VECSXP, false, false, false)?;
    writer.write_u32::<BigEndian>(elements.len() as u32)?;
    for element in elements {
        write_object_with_context(writer, element, ref_table, symbol_tracker, symbol_context)?;
    }
    Ok(())
}

/// Write an expression vector (EXPRSXP).
/// Expression vectors are structurally identical to VECSXP, but semantically represent
/// collections of unevaluated expressions (typically language objects).
fn write_expression<W: Write>(
    writer: &mut W,
    elements: &[RObject],
    ref_table: &mut RefTable,
    symbol_tracker: &mut SymbolTracker,
    symbol_context: SymbolContext,
) -> Result<()> {
    write_flags(writer, EXPRSXP, false, false, false)?;
    writer.write_u32::<BigEndian>(elements.len() as u32)?;
    for element in elements {
        write_object_with_context(writer, element, ref_table, symbol_tracker, symbol_context)?;
    }
    Ok(())
}

/// Write a language object (LANGSXP).
/// Language objects represent unevaluated calls: function + arguments.
fn write_language<W: Write>(
    writer: &mut W,
    function: &RObject,
    args: &[PairlistElement],
    ref_table: &mut RefTable,
    symbol_tracker: &mut SymbolTracker,
    symbol_context: SymbolContext,
) -> Result<()> {
    // Language objects are structured as: CAR (function) + CDR (argument list)
    let has_tag = false; // Language objects typically don't have tags

    if std::env::var("RDS_DEBUG_SYMBOL").is_ok() {
        debug_log!(
            "[LANGUAGE] function type: {:?}",
            std::mem::discriminant(function)
        );
    }

    write_flags(writer, LANGSXP, false, has_tag, false)?;

    // Write the function (CAR)
    // Prefer symbols when possible (closure bodies expect symbol-table REFSXP).
    if let Some((name, ptr)) = symbol_name_and_ptr(function) {
        write_symbol_with_tracking(
            writer,
            name,
            ptr,
            SymbolContext::NonTagPreferSymbol,
            ref_table,
            symbol_tracker,
        )?;
    } else {
        // If it's a single-element non-NA Character, write it as a symbol
        // (function name); an NA cannot be a symbol name.
        match function {
            RObject::Character(vec) if vec.len() == 1 && vec[0].is_some() => {
                let name = vec[0].as_deref().expect("guarded is_some");
                if std::env::var("RDS_DEBUG_SYMBOL").is_ok() {
                    debug_log!("[LANGUAGE] Writing function as symbol: '{}'", name);
                }
                write_symbol_with_tracking(
                    writer,
                    Arc::from(name),
                    None, // Plain string, not Shared
                    SymbolContext::NonTagPreferSymbol,
                    ref_table,
                    symbol_tracker,
                )?;
            }
            _ => {
                if std::env::var("RDS_DEBUG_SYMBOL").is_ok() {
                    debug_log!(
                        "[LANGUAGE] Writing function via write_object: {:?}",
                        std::mem::discriminant(function)
                    );
                }
                // For Shared(Symbol), SharedInfo will be propagated via write_object_inner
                write_object_with_context(
                    writer,
                    function,
                    ref_table,
                    symbol_tracker,
                    symbol_context,
                )?;
            }
        }
    }

    // Write the arguments (CDR) as a pairlist or NULL
    if !args.is_empty() {
        write_pairlist_as_args(writer, args, ref_table, symbol_tracker, symbol_context)?;
    } else {
        // No arguments
        write_null(writer)?;
    }

    Ok(())
}

/// Write a language object (LANGSXP) with attributes.
#[allow(clippy::too_many_arguments)]
fn write_language_with_attrs<W: Write>(
    writer: &mut W,
    function: &RObject,
    args: &[PairlistElement],
    attributes: &Attributes,
    ref_table: &mut RefTable,
    symbol_tracker: &mut SymbolTracker,
    symbol_context: SymbolContext,
    is_object: bool,
) -> Result<()> {
    let has_tag = false;
    write_flags_with_object(writer, LANGSXP, true, has_tag, false, is_object)?;

    if attributes.is_empty() {
        write_null(writer)?;
    } else {
        write_attributes(
            writer,
            attributes,
            ref_table,
            symbol_tracker,
            symbol_context,
        )?;
    }

    // Write the function (CAR)
    if let Some((name, ptr)) = symbol_name_and_ptr(function) {
        write_symbol_with_tracking(
            writer,
            name,
            ptr,
            SymbolContext::NonTagPreferSymbol,
            ref_table,
            symbol_tracker,
        )?;
    } else {
        match function {
            RObject::Character(vec) if vec.len() == 1 && vec[0].is_some() => {
                write_symbol_with_tracking(
                    writer,
                    Arc::from(vec[0].as_deref().expect("guarded is_some")),
                    None,
                    SymbolContext::NonTagPreferSymbol,
                    ref_table,
                    symbol_tracker,
                )?;
            }
            _ => {
                write_object_with_context(
                    writer,
                    function,
                    ref_table,
                    symbol_tracker,
                    symbol_context,
                )?;
            }
        }
    }

    if !args.is_empty() {
        write_pairlist_as_args(writer, args, ref_table, symbol_tracker, symbol_context)?;
    } else {
        write_null(writer)?;
    }

    Ok(())
}

/// Write a pairlist (LISTSXP).
/// When `values_are_symbols` is true, single-element Character values are written as SYMSXP.
/// This is used for Language argument lists where values may be variable references.
#[allow(clippy::too_many_arguments)]
fn write_pairlist_internal<W: Write>(
    writer: &mut W,
    elements: &[PairlistElement],
    ref_table: &mut RefTable,
    symbol_tracker: &mut SymbolTracker,
    symbol_context: SymbolContext,
    values_are_symbols: bool,
    first_has_attr: bool,
    attributes: Option<&Attributes>,
    is_object: bool,
) -> Result<()> {
    let debug_pairlist = std::env::var("RDS_DEBUG_PAIRLIST").is_ok();

    if elements.is_empty() {
        if first_has_attr {
            write_flags_with_object(writer, LISTSXP, true, false, false, is_object)?;
            if let Some(attrs) = attributes {
                if attrs.is_empty() {
                    write_null(writer)?;
                } else {
                    write_attributes(writer, attrs, ref_table, symbol_tracker, symbol_context)?;
                }
            } else {
                write_null(writer)?;
            }
            write_null(writer)?;
            return Ok(());
        }
        write_null(writer)?;
        return Ok(());
    }

    for (i, element) in elements.iter().enumerate() {
        let has_tag = element.tag.is_some();
        let is_last = i == elements.len() - 1;

        let is_first = i == 0;
        let has_attr = first_has_attr && is_first;
        write_flags_with_object(
            writer,
            LISTSXP,
            has_attr,
            has_tag,
            false,
            is_object && is_first,
        )?;

        if has_attr {
            if let Some(attrs) = attributes {
                if attrs.is_empty() {
                    write_null(writer)?;
                } else {
                    write_attributes(writer, attrs, ref_table, symbol_tracker, symbol_context)?;
                }
            } else {
                write_null(writer)?;
            }
        }

        // Write the tag if present
        if let Some(ref tag) = element.tag {
            if debug_pairlist {
                debug_log!(
                    "[PAIRLIST] elem[{}] TAG='{}' (before write: obj_idx={}, sym_idx={})",
                    i,
                    tag,
                    ref_table.next_index,
                    ref_table.next_index
                );
            }

            // Extract SharedInfo from tag_object if it's Shared(Symbol)
            let shared_ptr = element.tag_object.as_ref().and_then(|obj| {
                if let RObject::Shared(arc) = obj.as_ref() {
                    let inner = arc.read().unwrap();
                    if matches!(&*inner, RObject::Symbol(_)) {
                        return Some(Arc::as_ptr(arc) as usize);
                    }
                }
                None
            });

            write_symbol_with_tracking(
                writer,
                tag.clone(),
                shared_ptr,
                SymbolContext::Tag,
                ref_table,
                symbol_tracker,
            )?;

            if debug_pairlist {
                debug_log!(
                    "[PAIRLIST] elem[{}] TAG='{}' (after write: obj_idx={}, sym_idx={})",
                    i,
                    tag,
                    ref_table.next_index,
                    ref_table.next_index
                );
            }
        }

        // Write the value
        if debug_pairlist {
            debug_log!(
                "[PAIRLIST] elem[{}] VALUE type={} (before write: obj_idx={}, sym_idx={})",
                i,
                element.value.variant_name(),
                ref_table.next_index,
                ref_table.next_index
            );
        }

        // If values_are_symbols and value is single-element Character, write as symbol
        if values_are_symbols {
            if let Some((name, ptr)) = symbol_name_and_ptr(&element.value) {
                write_symbol_with_tracking(
                    writer,
                    name,
                    ptr,
                    SymbolContext::NonTagPreferSymbol,
                    ref_table,
                    symbol_tracker,
                )?;
            } else {
                match &element.value {
                    RObject::Character(vec) if vec.len() == 1 && vec[0].is_some() => {
                        write_symbol_with_tracking(
                            writer,
                            Arc::from(vec[0].as_deref().expect("guarded is_some")),
                            None, // Plain string, not Shared
                            SymbolContext::NonTagPreferSymbol,
                            ref_table,
                            symbol_tracker,
                        )?;
                    }
                    _ => {
                        write_object_with_context(
                            writer,
                            &element.value,
                            ref_table,
                            symbol_tracker,
                            symbol_context,
                        )?;
                    }
                }
            }
        } else {
            write_object_with_context(
                writer,
                &element.value,
                ref_table,
                symbol_tracker,
                symbol_context,
            )?;
        }

        if debug_pairlist {
            debug_log!(
                "[PAIRLIST] elem[{}] VALUE type={} (after write: obj_idx={}, sym_idx={})",
                i,
                element.value.variant_name(),
                ref_table.next_index,
                ref_table.next_index
            );
        }

        // Write the CDR (tail)
        if is_last {
            // Last element: tail is NULL
            write_null(writer)?;
        }
        // If not last, the next iteration will write the next node
    }

    Ok(())
}

/// Write a pairlist (LISTSXP) for general use.
fn write_pairlist<W: Write>(
    writer: &mut W,
    elements: &[PairlistElement],
    ref_table: &mut RefTable,
    symbol_tracker: &mut SymbolTracker,
    symbol_context: SymbolContext,
) -> Result<()> {
    // For general pairlists (like formals), don't convert values to symbols
    write_pairlist_internal(
        writer,
        elements,
        ref_table,
        symbol_tracker,
        symbol_context,
        false,
        false,
        None,
        false,
    )
}

/// Write a pairlist for Language arguments where single-element Characters are symbols.
fn write_pairlist_as_args<W: Write>(
    writer: &mut W,
    elements: &[PairlistElement],
    ref_table: &mut RefTable,
    symbol_tracker: &mut SymbolTracker,
    symbol_context: SymbolContext,
) -> Result<()> {
    // For Language arguments, convert single-element Character values to symbols
    // The arguments list is a LISTSXP, but R does not treat it as a reference object.
    write_pairlist_internal(
        writer,
        elements,
        ref_table,
        symbol_tracker,
        symbol_context,
        true,
        false,
        None,
        false,
    )
}

/// Write a pairlist (LISTSXP) with attributes.
fn write_pairlist_with_attrs<W: Write>(
    writer: &mut W,
    elements: &[PairlistElement],
    attributes: &Attributes,
    ref_table: &mut RefTable,
    symbol_tracker: &mut SymbolTracker,
    symbol_context: SymbolContext,
    is_object: bool,
) -> Result<()> {
    write_pairlist_internal(
        writer,
        elements,
        ref_table,
        symbol_tracker,
        symbol_context,
        false,
        true,
        Some(attributes),
        is_object,
    )
}

/// Write a closure (CLOSXP).
fn write_closure<W: Write>(
    writer: &mut W,
    formals: &RObject,
    body: &RObject,
    environment: &RObject,
    ref_table: &mut RefTable,
    symbol_tracker: &mut SymbolTracker,
) -> Result<()> {
    // R sets HAS_TAG for CLOSXP in most cases (for srcref tracking)
    // We match R's behavior by always setting has_tag=true
    write_flags(writer, CLOSXP, false, true, false)?;

    // Write environment (closure environment)
    write_object_with_context(
        writer,
        environment,
        ref_table,
        symbol_tracker,
        SymbolContext::NonTag,
    )?;

    // Write formals (parameter list)
    write_object_with_context(
        writer,
        formals,
        ref_table,
        symbol_tracker,
        SymbolContext::NonTag,
    )?;

    // Write body (function body)
    write_object_with_context(
        writer,
        body,
        ref_table,
        symbol_tracker,
        SymbolContext::NonTag,
    )?;

    Ok(())
}

/// Write a closure (CLOSXP) with attributes.
#[allow(clippy::too_many_arguments)]
fn write_closure_with_attrs<W: Write>(
    writer: &mut W,
    formals: &RObject,
    body: &RObject,
    environment: &RObject,
    attributes: &Attributes,
    ref_table: &mut RefTable,
    symbol_tracker: &mut SymbolTracker,
    is_object: bool,
) -> Result<()> {
    write_flags_with_object(writer, CLOSXP, true, true, false, is_object)?;

    if attributes.is_empty() {
        write_null(writer)?;
    } else {
        write_attributes(
            writer,
            attributes,
            ref_table,
            symbol_tracker,
            SymbolContext::NonTag,
        )?;
    }

    write_object_with_context(
        writer,
        environment,
        ref_table,
        symbol_tracker,
        SymbolContext::NonTag,
    )?;
    write_object_with_context(
        writer,
        formals,
        ref_table,
        symbol_tracker,
        SymbolContext::NonTag,
    )?;
    write_object_with_context(
        writer,
        body,
        ref_table,
        symbol_tracker,
        SymbolContext::NonTag,
    )?;

    Ok(())
}

/// Write an environment (ENVSXP).
fn write_environment<W: Write>(
    writer: &mut W,
    enclosing: &RObject,
    frame: &RObject,
    hashtab: &RObject,
    ref_table: &mut RefTable,
    symbol_tracker: &mut SymbolTracker,
    symbol_context: SymbolContext,
) -> Result<()> {
    write_flags(writer, ENVSXP, false, false, false)?;

    // Write locked flag as a raw integer (0 = unlocked)
    writer.write_i32::<BigEndian>(0)?;

    // Write enclosing environment
    write_object_with_context(writer, enclosing, ref_table, symbol_tracker, symbol_context)?;

    // Write frame (bindings pairlist)
    write_object_with_context(writer, frame, ref_table, symbol_tracker, symbol_context)?;

    // Write hashtab
    write_object_with_context(writer, hashtab, ref_table, symbol_tracker, symbol_context)?;

    // Write attributes (environments always serialize an attribute field)
    write_object_with_context(
        writer,
        &RObject::Null,
        ref_table,
        symbol_tracker,
        symbol_context,
    )?;

    Ok(())
}

/// Write a promise (PROMSXP).
fn write_promise<W: Write>(
    writer: &mut W,
    value: &RObject,
    expression: &RObject,
    environment: &RObject,
    ref_table: &mut RefTable,
    symbol_tracker: &mut SymbolTracker,
    symbol_context: SymbolContext,
) -> Result<()> {
    // PROMSXP is serialized like a dotted pair: TAG (environment), CAR (value), CDR (expression).
    let has_tag = !matches!(environment, RObject::Null);
    write_flags(writer, PROMSXP, false, has_tag, false)?;

    if has_tag {
        write_object_with_context(
            writer,
            environment,
            ref_table,
            symbol_tracker,
            symbol_context,
        )?;
    }

    write_object_with_context(writer, value, ref_table, symbol_tracker, symbol_context)?;
    write_object_with_context(
        writer,
        expression,
        ref_table,
        symbol_tracker,
        symbol_context,
    )?;

    Ok(())
}

/// Write a promise (PROMSXP) with attributes.
#[allow(clippy::too_many_arguments)]
fn write_promise_with_attrs<W: Write>(
    writer: &mut W,
    value: &RObject,
    expression: &RObject,
    environment: &RObject,
    attributes: &Attributes,
    ref_table: &mut RefTable,
    symbol_tracker: &mut SymbolTracker,
    symbol_context: SymbolContext,
    is_object: bool,
) -> Result<()> {
    let has_tag = !matches!(environment, RObject::Null);
    write_flags_with_object(writer, PROMSXP, true, has_tag, false, is_object)?;

    if attributes.is_empty() {
        write_null(writer)?;
    } else {
        write_attributes(
            writer,
            attributes,
            ref_table,
            symbol_tracker,
            symbol_context,
        )?;
    }

    if has_tag {
        write_object_with_context(
            writer,
            environment,
            ref_table,
            symbol_tracker,
            symbol_context,
        )?;
    }

    write_object_with_context(writer, value, ref_table, symbol_tracker, symbol_context)?;
    write_object_with_context(
        writer,
        expression,
        ref_table,
        symbol_tracker,
        symbol_context,
    )?;

    Ok(())
}

/// Write a special primitive function (SPECIALSXP).
/// Format: type flag, then length (i32), then name bytes (no SYMSXP wrapper)
fn write_special<W: Write>(writer: &mut W, name: &str) -> Result<()> {
    write_flags(writer, SPECIALSXP, false, false, false)?;
    // Write the string length
    let bytes = name.as_bytes();
    writer.write_u32::<BigEndian>(bytes.len() as u32)?;
    // Write the string bytes
    writer.write_all(bytes)?;
    Ok(())
}

/// Write a builtin primitive function (BUILTINSXP).
/// Format: type flag, then length (i32), then name bytes (no SYMSXP wrapper)
fn write_builtin<W: Write>(writer: &mut W, name: &str) -> Result<()> {
    write_flags(writer, BUILTINSXP, false, false, false)?;
    // Write the string length
    let bytes = name.as_bytes();
    writer.write_u32::<BigEndian>(bytes.len() as u32)?;
    // Write the string bytes
    writer.write_all(bytes)?;
    Ok(())
}

/// Write bytecode (compiled R function).
fn write_bytecode<W: Write>(
    writer: &mut W,
    code: &RObject,
    constants: &RObject,
    _expr: &RObject,
    ref_table: &mut RefTable,
    symbol_tracker: &mut SymbolTracker,
    symbol_context: SymbolContext,
) -> Result<()> {
    write_flags(writer, BCODESXP, false, false, false)?;
    // For now, we don't emit any bytecode-specific reference table entries.
    writer.write_u32::<BigEndian>(0)?;
    write_bytecode_body(
        writer,
        code,
        constants,
        ref_table,
        symbol_tracker,
        symbol_context,
    )
}

fn write_bytecode_body<W: Write>(
    writer: &mut W,
    code: &RObject,
    constants: &RObject,
    ref_table: &mut RefTable,
    symbol_tracker: &mut SymbolTracker,
    symbol_context: SymbolContext,
) -> Result<()> {
    write_object_with_context(writer, code, ref_table, symbol_tracker, symbol_context)?;

    let const_list = match constants {
        RObject::List(elements) => elements,
        _ => {
            return Err(Error::InvalidFormat(
                "Bytecode constants must be stored as a list".to_string(),
            ));
        }
    };

    writer.write_u32::<BigEndian>(const_list.len() as u32)?;
    for value in const_list {
        match value {
            RObject::Bytecode {
                code, constants, ..
            } => {
                writer.write_i32::<BigEndian>(BCODESXP as i32)?;
                write_bytecode_body(
                    writer,
                    code,
                    constants,
                    ref_table,
                    symbol_tracker,
                    symbol_context,
                )?;
            }
            _ => {
                writer.write_i32::<BigEndian>(0)?;
                write_object_with_context(
                    writer,
                    value,
                    ref_table,
                    symbol_tracker,
                    symbol_context,
                )?;
            }
        }
    }

    Ok(())
}

/// Write a data frame.
fn write_dataframe<W: Write>(
    writer: &mut W,
    columns: &IndexMap<Arc<str>, RObject>,
    row_names: &[Option<Arc<str>>],
    ref_table: &mut RefTable,
    symbol_tracker: &mut SymbolTracker,
    symbol_context: SymbolContext,
) -> Result<()> {
    // IndexMap preserves insertion order, so we can iterate directly
    let cols_vec: Vec<_> = columns.iter().collect();

    let column_names: Vec<Arc<str>> = cols_vec.iter().map(|(name, _)| (*name).clone()).collect();
    let column_values: Vec<&RObject> = cols_vec.iter().map(|(_, obj)| *obj).collect();

    // Write as a list with attributes. The class attribute makes it an S3
    // object, so it needs R's OBJECT bit: without it, internal generics such
    // as dim() skip dim.data.frame and nrow() returns NULL.
    write_flags_with_object(writer, VECSXP, true, false, false, true)?;
    writer.write_u32::<BigEndian>(column_values.len() as u32)?;

    // Write each column
    for col in &column_values {
        write_object_with_context(writer, col, ref_table, symbol_tracker, symbol_context)?;
    }

    // Write attributes in the order `data.frame()` creates them:
    // names, class, row.names.
    let mut attrs = Attributes::new();
    attrs.insert(
        Arc::from("names"),
        RObject::Character(crate::types::wrap_some(&column_names).into()),
    );
    attrs.insert(
        Arc::from("class"),
        RObject::Character(vec![Some(Arc::from("data.frame"))].into()),
    );
    attrs.insert(Arc::from("row.names"), row_names_attribute(row_names));

    write_attributes(writer, &attrs, ref_table, symbol_tracker, symbol_context)?;

    Ok(())
}

/// The `row.names` attribute R would write for these row names.
///
/// R stores automatic row names `1..n` in a compact integer form,
/// `c(NA_integer_, -n)` (or `integer(0)` when there are no rows), and treats
/// a character vector as explicit names. The parser expands the compact form
/// to the strings `"1".."n"`, so those are written back compactly; anything
/// else is written as character row names.
fn row_names_attribute(row_names: &[Option<Arc<str>>]) -> RObject {
    let automatic = row_names
        .iter()
        .enumerate()
        .all(|(i, name)| name.as_deref() == Some((i + 1).to_string().as_str()));
    match i32::try_from(row_names.len()) {
        Ok(0) if automatic => RObject::Integer(Vec::new().into()),
        Ok(n) if automatic => RObject::Integer(vec![RObject::NA_INTEGER, -n].into()),
        _ => RObject::Character(row_names.to_vec().into()),
    }
}

fn merge_factor_attributes(data: &FactorData, attributes: &Attributes) -> Attributes {
    let mut merged = data.base_attributes();
    for (key, value) in attributes.iter() {
        merged.insert(key.clone(), value.clone());
    }
    merged
}

fn validate_factor_attributes(attributes: &Attributes, value_len: usize) -> Result<()> {
    if let Some(names_attr) = attributes.get("names") {
        match names_attr {
            RObject::Character(names) => {
                if names.len() != value_len {
                    return Err(Error::InvalidFormat(format!(
                        "names attribute length ({}) does not match factor values ({})",
                        names.len(),
                        value_len
                    )));
                }
            }
            _ => {
                return Err(Error::Unsupported(
                    "Factor names attribute must be a character vector".to_string(),
                ));
            }
        }
    }
    Ok(())
}

/// Write a factor.
fn write_factor<W: Write>(
    writer: &mut W,
    data: &FactorData,
    ref_table: &mut RefTable,
    symbol_tracker: &mut SymbolTracker,
    symbol_context: SymbolContext,
) -> Result<()> {
    let empty = Attributes::new();
    write_factor_with_attributes(
        writer,
        data,
        &empty,
        ref_table,
        symbol_tracker,
        symbol_context,
    )
}

fn write_factor_with_attributes<W: Write>(
    writer: &mut W,
    data: &FactorData,
    attributes: &Attributes,
    ref_table: &mut RefTable,
    symbol_tracker: &mut SymbolTracker,
    symbol_context: SymbolContext,
) -> Result<()> {
    let merged_attrs = merge_factor_attributes(data, attributes);

    validate_factor_attributes(&merged_attrs, data.values.len())?;

    // A factor always carries a class attribute, so it needs R's OBJECT bit:
    // without it, internal generics such as levels() printing and `[`
    // dispatch skip the factor methods.
    write_flags_with_object(writer, INTSXP, true, false, false, true)?;
    writer.write_u32::<BigEndian>(data.values.len() as u32)?;
    for &val in &data.values {
        writer.write_i32::<BigEndian>(val)?;
    }

    write_attributes(
        writer,
        &merged_attrs,
        ref_table,
        symbol_tracker,
        symbol_context,
    )?;

    Ok(())
}

/// Write an S3 object.
fn write_s3_object<W: Write>(
    writer: &mut W,
    base: &RObject,
    class: &[Arc<str>],
    attributes: &Attributes,
    ref_table: &mut RefTable,
    symbol_tracker: &mut SymbolTracker,
    symbol_context: SymbolContext,
) -> Result<()> {
    let mut attrs = attributes.clone();
    attrs.insert(
        Arc::from("class"),
        RObject::Character(crate::types::wrap_some(class).into()),
    );

    write_object_with_attributes(
        writer,
        base,
        &attrs,
        ref_table,
        symbol_tracker,
        symbol_context,
    )
}

/// Build the standard S4 attribute map (class with package + slots).
/// This is shared between write_s4_object and write_object_with_attributes.
fn build_s4_attributes(
    class: &[Arc<str>],
    package: Option<&Arc<str>>,
    slots: &IndexMap<Arc<str>, RObject>,
) -> Attributes {
    let mut attrs = Attributes::new();

    // For S4 objects, the class attribute must have a package attribute
    // Use the stored package if available, otherwise fall back to ".GlobalEnv" for user-defined classes
    let class_obj = RObject::Character(crate::types::wrap_some(class).into());
    let mut class_attrs = Attributes::new();
    let pkg_value = package.cloned().unwrap_or_else(|| Arc::from(".GlobalEnv"));
    class_attrs.insert(
        Arc::from("package"),
        RObject::Character(vec![Some(pkg_value)].into()),
    );

    let class_with_package = RObject::WithAttributes {
        object: Box::new(class_obj),
        attributes: class_attrs,
    };

    // Add all slots as attributes, then the class. R's `new()` builds the
    // attribute list from the class prototype (slots in definition order) and
    // sets `class` last, so this layout reproduces R's own serialization.
    for (name, value) in slots {
        attrs.insert(name.clone(), value.clone());
    }

    attrs.insert(Arc::from("class"), class_with_package);

    attrs
}

/// Write an S4 object.
fn write_s4_object<W: Write>(
    writer: &mut W,
    class: &[Arc<str>],
    package: Option<&Arc<str>>,
    slots: &IndexMap<Arc<str>, RObject>,
    ref_table: &mut RefTable,
    symbol_tracker: &mut SymbolTracker,
    symbol_context: SymbolContext,
) -> Result<()> {
    // S4 objects are written as S4SXP with attributes and IS_S4_BIT set
    write_flags(writer, S4SXP, true, false, true)?;

    // Build S4 attributes (class + slots)
    let attrs = build_s4_attributes(class, package, slots);

    write_attributes(writer, &attrs, ref_table, symbol_tracker, symbol_context)?;

    Ok(())
}

/// Write an object with attributes.
///
/// Supports writing attributes for the following object types:
/// - Factor (delegates to write_factor_with_attributes)
/// - Integer vectors
/// - Real (double) vectors
/// - Logical vectors
/// - Character vectors
/// - Lists (generic vectors)
/// - S4 objects (merges outer attributes with class and slots)
fn write_object_with_attributes<W: Write>(
    writer: &mut W,
    object: &RObject,
    attributes: &Attributes,
    ref_table: &mut RefTable,
    symbol_tracker: &mut SymbolTracker,
    symbol_context: SymbolContext,
) -> Result<()> {
    let is_s4_object = attributes.get("class").is_some_and(|class_obj| {
        matches!(
            class_obj,
            RObject::WithAttributes { attributes, .. } if attributes.get("package").is_some()
        )
    });

    // Check if this has a class attribute that makes it an S3 object
    let is_s3_object = attributes.attrs.iter().any(|(k, v)| {
        k.as_ref() == "class" && matches!(**v, RObject::Character(ref vec) if !vec.is_empty())
    });

    // Write the base object with HAS_ATTR flag set (and OBJ flag if S3 object)
    match object {
        RObject::Factor(data) => {
            write_factor_with_attributes(
                writer,
                data,
                attributes,
                ref_table,
                symbol_tracker,
                symbol_context,
            )?;
            return Ok(());
        }
        RObject::Raw(vec) => {
            write_flags_with_object(writer, RAWSXP, true, false, is_s4_object, is_s3_object)?;
            writer.write_u32::<BigEndian>(vec.len() as u32)?;
            writer.write_all(vec)?;
        }
        RObject::Complex(vec) => {
            write_flags_with_object(writer, CPLXSXP, true, false, is_s4_object, is_s3_object)?;
            writer.write_u32::<BigEndian>(vec.len() as u32)?;
            for complex in vec {
                writer.write_f64::<BigEndian>(complex.real)?;
                writer.write_f64::<BigEndian>(complex.imaginary)?;
            }
        }
        RObject::Integer(vec) => {
            write_flags_with_object(writer, INTSXP, true, false, is_s4_object, is_s3_object)?;
            writer.write_u32::<BigEndian>(vec.len() as u32)?;
            for val in vec {
                writer.write_i32::<BigEndian>(*val)?;
            }
        }
        RObject::Real(vec) => {
            write_flags_with_object(writer, REALSXP, true, false, is_s4_object, is_s3_object)?;
            writer.write_u32::<BigEndian>(vec.len() as u32)?;
            for val in vec {
                writer.write_f64::<BigEndian>(*val)?;
            }
        }
        RObject::Character(vec) => {
            write_flags_with_object(writer, STRSXP, true, false, is_s4_object, is_s3_object)?;
            writer.write_u32::<BigEndian>(vec.len() as u32)?;
            for s in vec {
                write_charsxp(writer, s.as_deref())?;
            }
        }
        RObject::Logical(vec) => {
            write_flags_with_object(writer, LGLSXP, true, false, is_s4_object, is_s3_object)?;
            writer.write_u32::<BigEndian>(vec.len() as u32)?;
            // NA mapping follows R spec: Logical::Na -> NA_INTEGER (i32::MIN)
            for logical in vec.as_vec() {
                let val = match logical {
                    Logical::False => 0i32,
                    Logical::True => 1i32,
                    Logical::Na => RObject::NA_INTEGER,
                };
                writer.write_i32::<BigEndian>(val)?;
            }
        }
        RObject::List(elements) => {
            write_flags_with_object(writer, VECSXP, true, false, is_s4_object, is_s3_object)?;
            writer.write_u32::<BigEndian>(elements.len() as u32)?;
            for element in elements {
                write_object_with_context(
                    writer,
                    element,
                    ref_table,
                    symbol_tracker,
                    symbol_context,
                )?;
            }
        }
        RObject::Expression(elements) => {
            write_flags_with_object(writer, EXPRSXP, true, false, is_s4_object, is_s3_object)?;
            writer.write_u32::<BigEndian>(elements.len() as u32)?;
            for element in elements {
                write_object_with_context(
                    writer,
                    element,
                    ref_table,
                    symbol_tracker,
                    symbol_context,
                )?;
            }
        }
        RObject::Pairlist(elements) => {
            write_pairlist_with_attrs(
                writer,
                elements,
                attributes,
                ref_table,
                symbol_tracker,
                symbol_context,
                is_s3_object,
            )?;
            return Ok(());
        }
        RObject::Language { function, args } => {
            write_language_with_attrs(
                writer,
                function,
                args,
                attributes,
                ref_table,
                symbol_tracker,
                symbol_context,
                is_s3_object,
            )?;
            return Ok(());
        }
        RObject::Closure {
            formals,
            body,
            environment,
        } => {
            write_closure_with_attrs(
                writer,
                formals,
                body,
                environment,
                attributes,
                ref_table,
                symbol_tracker,
                is_s3_object,
            )?;
            return Ok(());
        }
        RObject::Promise {
            value,
            expression,
            environment,
        } => {
            write_promise_with_attrs(
                writer,
                value,
                expression,
                environment,
                attributes,
                ref_table,
                symbol_tracker,
                symbol_context,
                is_s3_object,
            )?;
            return Ok(());
        }
        RObject::Environment {
            enclosing,
            frame,
            hashtab,
        } => {
            // R writes ENVSXP as a bare type word: no OBJECT/HAS_ATTR bits.
            // The reader re-derives OBJECT from the class attribute.
            write_flags(writer, ENVSXP, false, false, false)?;
            writer.write_i32::<BigEndian>(0)?;
            write_object_with_context(
                writer,
                enclosing,
                ref_table,
                symbol_tracker,
                symbol_context,
            )?;
            write_object_with_context(writer, frame, ref_table, symbol_tracker, symbol_context)?;
            write_object_with_context(writer, hashtab, ref_table, symbol_tracker, symbol_context)?;
            if attributes.is_empty() {
                write_null(writer)?;
            } else {
                write_attributes(
                    writer,
                    attributes,
                    ref_table,
                    symbol_tracker,
                    symbol_context,
                )?;
            }
            return Ok(());
        }
        RObject::Bytecode {
            code,
            constants,
            expr,
        } => {
            write_flags_with_object(writer, BCODESXP, true, false, false, is_s3_object)?;
            let _ = expr;
            writer.write_u32::<BigEndian>(0)?;
            write_bytecode_body(
                writer,
                code,
                constants,
                ref_table,
                symbol_tracker,
                symbol_context,
            )?;
        }
        RObject::Special { name } => {
            write_flags_with_object(writer, SPECIALSXP, true, false, false, is_s3_object)?;
            let bytes = name.as_bytes();
            writer.write_u32::<BigEndian>(bytes.len() as u32)?;
            writer.write_all(bytes)?;
        }
        RObject::Builtin { name } => {
            write_flags_with_object(writer, BUILTINSXP, true, false, false, is_s3_object)?;
            let bytes = name.as_bytes();
            writer.write_u32::<BigEndian>(bytes.len() as u32)?;
            writer.write_all(bytes)?;
        }
        RObject::S4Object(s4_data) => {
            // S4 objects with outer attributes: write S4SXP with HAS_ATTR and IS_S4_BIT
            // Note: OBJ flag is NOT set for S4 objects (only for S3)
            write_flags(writer, S4SXP, true, false, true)?;

            // Build base S4 attributes (class with package + slots)
            let mut merged_attrs =
                build_s4_attributes(&s4_data.class, s4_data.package.as_ref(), &s4_data.slots);

            // Merge outer attributes into S4 attributes
            // Outer attributes can shadow slot names, but NOT the 'class' attribute
            for (key, value) in &attributes.attrs {
                if key.as_ref() != "class" {
                    // Allow outer attributes to override slots (explicit intent)
                    merged_attrs.insert(key.clone(), (**value).clone());
                }
                // If key == "class", silently ignore - S4 class is authoritative
            }

            write_attributes(
                writer,
                &merged_attrs,
                ref_table,
                symbol_tracker,
                symbol_context,
            )?;
            return Ok(());
        }
        _ => {
            return Err(Error::Unsupported(
                "Unsupported type for WithAttributes writing".to_string(),
            ));
        }
    }

    write_attributes(
        writer,
        attributes,
        ref_table,
        symbol_tracker,
        symbol_context,
    )?;

    Ok(())
}

/// Write attributes as a pairlist.
fn write_attributes<W: Write>(
    writer: &mut W,
    attributes: &Attributes,
    ref_table: &mut RefTable,
    symbol_tracker: &mut SymbolTracker,
    symbol_context: SymbolContext,
) -> Result<()> {
    if attributes.is_empty() {
        return Ok(());
    }

    // Convert to pairlist elements
    let mut elements = Vec::new();

    // Preserve insertion order. Readers keep attributes in stream order, so
    // this reproduces the source file's layout on a read-then-write round
    // trip (R itself never reorders attributes when serializing).
    let is_s4_object = attributes
        .attrs
        .iter()
        .any(|(k, v)| k.as_ref() == "class" && matches!(**v, RObject::WithAttributes { .. }));
    let attrs_iter: Vec<_> = attributes.attrs.iter().collect();

    let debug_attrs = std::env::var("RDS_DEBUG_ATTRS").is_ok();
    if debug_attrs {
        debug_log!(
            "[ATTRS] Writing {} attributes, is_s4={}",
            attrs_iter.len(),
            is_s4_object
        );
    }

    for (key, value) in attrs_iter {
        if debug_attrs {
            debug_log!(
                "[ATTRS]   tag='{}' value_type={} next_obj_idx={} next_sym_idx={}",
                key,
                value.variant_name(),
                ref_table.next_index,
                ref_table.next_index
            );
        }
        elements.push(PairlistElement {
            tag: Some(key.clone()),
            value: (**value).clone(), // Unbox the RObject
            tag_object: None,
        });
    }

    // Write the pairlist
    write_pairlist(writer, &elements, ref_table, symbol_tracker, symbol_context)?;

    Ok(())
}
