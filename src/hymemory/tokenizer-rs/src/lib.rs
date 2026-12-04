//! Thin C ABI over the official HF tokenizer and the model's actual Jinja.
//! The only decoder glue is the published ByteLevel byte alphabet, needed
//! because HF's String decode intentionally replaces incomplete UTF-8 while
//! Gufo's constraint vocabulary must consume the underlying bytes.
use minijinja::{Environment, Error as TemplateError, ErrorKind, Value};
use serde_json::Value as Json;
use std::collections::{HashMap, HashSet};
use std::ffi::c_int;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::ptr;
use tokenizers::Tokenizer;

#[repr(C)]
pub struct HyMemoryBytes { pub data: *mut u8, pub len: usize, pub capacity: usize }
#[repr(C)]
pub struct HyMemoryIds { pub data: *mut i32, pub len: usize, pub capacity: usize }
pub struct HyMemoryTokenizerHandle {
    tokenizer: Tokenizer,
    templates: Environment<'static>,
    vocab_size: u32,
    added: HashSet<u32>,
    stops: HashSet<u32>,
    byte_decoder: HashMap<char, u8>,
}
fn bytes(mut v: Vec<u8>) -> HyMemoryBytes {
    let b = HyMemoryBytes { data: v.as_mut_ptr(), len: v.len(), capacity: v.capacity() };
    std::mem::forget(v);
    b
}
fn ids(mut v: Vec<i32>) -> HyMemoryIds {
    let b = HyMemoryIds { data: v.as_mut_ptr(), len: v.len(), capacity: v.capacity() };
    std::mem::forget(v);
    b
}
unsafe fn input<'a>(p: *const u8, len: usize) -> Result<&'a str, String> {
    if len == 0 { return Ok(""); }
    if p.is_null() { return Err("null input".into()); }
    std::str::from_utf8(std::slice::from_raw_parts(p, len)).map_err(|e| e.to_string())
}
unsafe fn handle<'a>(p: *const HyMemoryTokenizerHandle) -> Result<&'a HyMemoryTokenizerHandle, String> {
    p.as_ref().ok_or_else(|| "null tokenizer".into())
}
unsafe fn run(error: *mut HyMemoryBytes, f: impl FnOnce() -> Result<(), String>) -> c_int {
    let result = catch_unwind(AssertUnwindSafe(f));
    let message = match result {
        Ok(Ok(())) => return 0,
        Ok(Err(e)) => e,
        Err(_) => "panic in native tokenizer".into(),
    };
    if !error.is_null() { *error = bytes(message.into_bytes()); }
    -1
}
// Matches tokenizers 0.23.1 pre_tokenizers/byte_level.rs bytes_char() exactly.
fn byte_decoder() -> HashMap<char, u8> {
    let visible = |b: u32| (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
    let mut extra = 0;
    (0..=255).map(|b| {
        let cp = if visible(b) { b } else { let cp = 256 + extra; extra += 1; cp };
        (char::from_u32(cp).unwrap(), b as u8)
    }).collect()
}
// HF overrides Jinja's HTML-oriented tojson with json.dumps(ensure_ascii=False),
// preserving member order and default separators. Do the same for templates.
fn python_float(number: &serde_json::Number) -> String {
    let text = number.to_string();
    let (sign, unsigned) = if let Some(t) = text.strip_prefix('-') { ("-", t) } else { ("", text.as_str()) };
    let (mantissa, power) = match unsigned.split_once('e') {
        Some((m, e)) => (m, e.parse::<i32>().unwrap()),
        None => (unsigned, 0),
    };
    let point = mantissa.find('.').unwrap_or(mantissa.len());
    let all: String = mantissa.chars().filter(|c| *c != '.').collect();
    let Some(first) = all.find(|c| c != '0') else { return format!("{sign}0.0"); };
    let exponent = power + point as i32 - first as i32 - 1;
    let digits = all[first..].trim_end_matches('0');
    if !(-4..16).contains(&exponent) {
        let fraction = if digits.len() > 1 { format!(".{}", &digits[1..]) } else { String::new() };
        return format!("{sign}{}{fraction}e{}{:02}", &digits[..1], if exponent < 0 { "-" } else { "+" }, exponent.abs());
    }
    if exponent < 0 { return format!("{sign}0.{}{}", "0".repeat((-exponent - 1) as usize), digits); }
    let width = exponent as usize + 1;
    if width >= digits.len() { format!("{sign}{digits}{}.0", "0".repeat(width - digits.len())) }
    else { format!("{sign}{}.{}", &digits[..width], &digits[width..]) }
}
fn python_json(value: &Json, indent: Option<usize>, depth: usize) -> String {
    let sep = if indent.is_some() { ",\n" } else { ", " };
    let pad = |d: usize| " ".repeat(indent.unwrap_or(0) * d);
    let container = |open: &str, close: &str, members: Vec<String>| {
        if members.is_empty() { return format!("{open}{close}"); }
        if indent.is_some() {
            format!("{open}\n{}{}\n{}{close}", pad(depth + 1), members.join(&format!("{sep}{}", pad(depth + 1))), pad(depth))
        } else { format!("{open}{}{close}", members.join(sep)) }
    };
    match value {
        Json::Array(a) => container("[", "]", a.iter().map(|v| python_json(v, indent, depth + 1)).collect()),
        Json::Object(o) => container("{", "}", o.iter().map(|(k, v)| format!("{}: {}", serde_json::to_string(k).unwrap(), python_json(v, indent, depth + 1))).collect()),
        Json::Number(n) if n.is_f64() => python_float(n),
        _ => serde_json::to_string(value).unwrap(),
    }
}
fn tojson(value: Value, indent: Option<usize>) -> Result<String, TemplateError> {
    let json: Json = serde_json::to_value(value).map_err(|e| TemplateError::new(ErrorKind::InvalidOperation, e.to_string()))?;
    Ok(python_json(&json, indent, 0))
}

#[no_mangle]
pub unsafe extern "C" fn hymemory_tokenizer_open(p: *const u8, len: usize, error: *mut HyMemoryBytes) -> *mut HyMemoryTokenizerHandle {
    let mut result = ptr::null_mut();
    run(error, || {
        let root = Path::new(input(p, len)?);
        let tokenizer_json = std::fs::read_to_string(root.join("tokenizer.json")).map_err(|e| e.to_string())?;
        let raw: Json = serde_json::from_str(&tokenizer_json).map_err(|e| e.to_string())?;
        if raw["decoder"]["type"] != "ByteLevel" {
            return Err("constraint pieces require the pinned Hy-Memory ByteLevel decoder".into());
        }
        let mut tokenizer = Tokenizer::from_bytes(tokenizer_json.as_bytes()).map_err(|e| e.to_string())?;
        tokenizer.with_padding(None);
        tokenizer.with_truncation(None).map_err(|e| e.to_string())?;
        let vocab_size = tokenizer.get_vocab(true).values().copied().max().ok_or("empty vocabulary")?.checked_add(1).ok_or("vocabulary overflow")?;
        if vocab_size > i32::MAX as u32 { return Err("vocabulary exceeds int32".into()); }
        let added = tokenizer.get_added_tokens_decoder().keys().copied().collect();
        let config: Json = serde_json::from_str(&std::fs::read_to_string(root.join("tokenizer_config.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        // AutoTokenizer applies this map after loading tokenizer.json. These
        // snapshots already contain it; reject a mismatched bundle explicitly.
        if let Some(entries) = config["added_tokens_decoder"].as_object() {
            for (id, value) in entries {
                let expected = id.parse::<u32>().map_err(|e| e.to_string())?;
                if let Some(token) = value["content"].as_str() {
                    if tokenizer.token_to_id(token) != Some(expected) { return Err(format!("tokenizer config/JSON disagree on token {id}")); }
                }
            }
        }
        let mut stops = HashSet::new();
        let model_config: Json = serde_json::from_slice(&std::fs::read(root.join("config.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        let eos = model_config["eos_token_id"].as_u64().ok_or("missing EOS token id")?;
        let eos = u32::try_from(eos).map_err(|e| e.to_string())?;
        let eos_text = config["eos_token"].as_str().ok_or("missing EOS spelling")?;
        if tokenizer.token_to_id(eos_text) != Some(eos) { return Err("model config/tokenizer EOS disagree".into()); }
        stops.insert(eos);
        let source = std::fs::read_to_string(root.join("chat_template.jinja")).map_err(|e| e.to_string())?;
        let mut templates = Environment::new();
        templates.set_trim_blocks(true);
        templates.set_lstrip_blocks(true);
        templates.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        templates.add_filter("tojson", tojson);
        templates.add_function("raise_exception", |message: String| -> Result<String, TemplateError> { Err(TemplateError::new(ErrorKind::InvalidOperation, message)) });
        templates.add_template_owned("chat", source).map_err(|e| e.to_string())?;
        result = Box::into_raw(Box::new(HyMemoryTokenizerHandle { tokenizer, templates, vocab_size, added, stops, byte_decoder: byte_decoder() }));
        Ok(())
    });
    result
}
#[no_mangle]
pub unsafe extern "C" fn hymemory_tokenizer_close(p: *mut HyMemoryTokenizerHandle) { if !p.is_null() { drop(Box::from_raw(p)); } }
#[no_mangle]
pub unsafe extern "C" fn hymemory_bytes_free(b: HyMemoryBytes) { if !b.data.is_null() { drop(Vec::from_raw_parts(b.data, b.len, b.capacity)); } }
#[no_mangle]
pub unsafe extern "C" fn hymemory_ids_free(b: HyMemoryIds) { if !b.data.is_null() { drop(Vec::from_raw_parts(b.data, b.len, b.capacity)); } }
#[no_mangle]
pub unsafe extern "C" fn hymemory_tokenizer_encode(p: *const HyMemoryTokenizerHandle, text: *const u8, len: usize, special: c_int, out: *mut HyMemoryIds, error: *mut HyMemoryBytes) -> c_int {
    run(error, || {
        if out.is_null() { return Err("null output".into()); }
        let t = handle(p)?;
        let encoding = t.tokenizer.encode(input(text, len)?, special != 0).map_err(|e| e.to_string())?;
        *out = ids(encoding.get_ids().iter().map(|id| *id as i32).collect());
        Ok(())
    })
}
#[no_mangle]
pub unsafe extern "C" fn hymemory_tokenizer_decode(p: *const HyMemoryTokenizerHandle, input_ids: *const i32, len: usize, skip: c_int, out: *mut HyMemoryBytes, error: *mut HyMemoryBytes) -> c_int {
    run(error, || {
        if out.is_null() || (len > 0 && input_ids.is_null()) { return Err("null decode buffer".into()); }
        let t = handle(p)?;
        let input_ids = if len == 0 { &[][..] } else { std::slice::from_raw_parts(input_ids, len) };
        let ids: Result<Vec<u32>, _> = input_ids.iter().map(|id| {
            if *id < 0 || *id as u32 >= t.vocab_size { Err(format!("token id {id} out of range")) } else { Ok(*id as u32) }
        }).collect();
        *out = bytes(t.tokenizer.decode(&ids?, skip != 0).map_err(|e| e.to_string())?.into_bytes());
        Ok(())
    })
}
#[no_mangle]
pub unsafe extern "C" fn hymemory_tokenizer_vocab_size(p: *const HyMemoryTokenizerHandle) -> u32 { p.as_ref().map_or(0, |t| t.vocab_size) }
#[no_mangle]
pub unsafe extern "C" fn hymemory_tokenizer_token_id(p: *const HyMemoryTokenizerHandle, text: *const u8, len: usize) -> i32 {
    let Some(t) = p.as_ref() else { return -1; };
    input(text, len).ok().and_then(|s| t.tokenizer.token_to_id(s)).map_or(-1, |id| id as i32)
}
#[no_mangle]
pub unsafe extern "C" fn hymemory_tokenizer_is_stop(p: *const HyMemoryTokenizerHandle, id: i32) -> c_int { p.as_ref().map_or(0, |t| t.stops.contains(&(id as u32)) as c_int) }
#[no_mangle]
pub unsafe extern "C" fn hymemory_tokenizer_piece(p: *const HyMemoryTokenizerHandle, id: u32, out: *mut HyMemoryBytes, error: *mut HyMemoryBytes) -> c_int {
    run(error, || {
        if out.is_null() { return Err("null piece output".into()); }
        let t = handle(p)?;
        if id >= t.vocab_size { return Err("piece id out of range".into()); }
        let token = t.tokenizer.id_to_token(id).unwrap_or_default();
        let piece = if t.added.contains(&id) { token.into_bytes() } else {
            token.chars().map(|c| t.byte_decoder.get(&c).copied().ok_or_else(|| format!("base token {id} is not ByteLevel"))).collect::<Result<Vec<u8>, _>>()?
        };
        *out = bytes(piece);
        Ok(())
    })
}
#[no_mangle]
pub unsafe extern "C" fn hymemory_tokenizer_render(p: *const HyMemoryTokenizerHandle, json: *const u8, len: usize, out: *mut HyMemoryBytes, error: *mut HyMemoryBytes) -> c_int {
    run(error, || {
        if out.is_null() { return Err("null render output".into()); }
        let t = handle(p)?;
        let mut context: Json = serde_json::from_str(input(json, len)?).map_err(|e| e.to_string())?;
        if context["messages"].as_array().is_none_or(|m| m.is_empty()) { return Err("chat messages must be a nonempty array".into()); }
        // HF passes tokenizer special tokens as template kwargs.
        for (name, token) in [("bos_token", "<｜hy_begin▁of▁sentence｜>"), ("eos_token", "<eos:6124c78e>"), ("pad_token", "<｜hy_▁pad▁｜>")] {
            if context.get(name).is_none() { context[name] = Json::String(token.into()); }
        }
        let rendered = t.templates.get_template("chat").map_err(|e| e.to_string())?.render(context).map_err(|e| e.to_string())?;
        *out = bytes(rendered.into_bytes());
        Ok(())
    })
}
