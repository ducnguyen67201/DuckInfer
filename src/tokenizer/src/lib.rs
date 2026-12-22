use std::collections::{BTreeMap, HashSet};
use std::ffi::c_char;
use std::io::{self, Write};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::{ptr, slice, str};

use minijinja::syntax::SyntaxConfig;
use minijinja::value::Serde;
use minijinja::{Environment, ErrorKind, Value, context};
use serde::Deserialize;
use serde_json::Value as JsonValue;
use tokenizers::{AddedToken, Model, Result, Tokenizer, step_decode_stream};

const CHAT_TEMPLATE_NAME: &str = "chat";
const MAX_CHAT_TEMPLATE_BYTES: usize = 64 * 1024;
const MAX_CHAT_MESSAGES_BYTES: usize = 256 * 1024;
const MAX_CHAT_PROMPT_BYTES: usize = 256 * 1024;
const CHAT_RENDER_FUEL: u64 = 100_000;
const CHAT_PROMPT_TOO_LARGE: &str = "Rendered chat prompt exceeds the byte limit";
const SPECIAL_TOKEN_NAMES: [&str; 7] = [
    "bos_token",
    "eos_token",
    "unk_token",
    "sep_token",
    "pad_token",
    "cls_token",
    "mask_token",
];

type ChatTemplate = Environment<'static>;

#[derive(Default)]
struct TokenizerDecodeStream {
    ids: Vec<u32>,
    prefix: String,
    prefix_index: usize,
}

#[derive(Default)]
struct ChatPrompt {
    bytes: Vec<u8>,
}

impl Write for ChatPrompt {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.len() > MAX_CHAT_PROMPT_BYTES - self.bytes.len() {
            return Err(io::Error::other(CHAT_PROMPT_TOO_LARGE));
        }
        self.bytes.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[repr(C)]
struct Buffer<T> {
    data: *mut T,
    size: usize,
}

impl<T> Default for Buffer<T> {
    fn default() -> Self {
        Self {
            data: ptr::null_mut(),
            size: 0,
        }
    }
}

impl<T> Buffer<T> {
    fn from_vec(values: Vec<T>) -> Self {
        if values.is_empty() {
            return Self::default();
        }

        let size = values.len();
        let data = Box::into_raw(values.into_boxed_slice()).cast::<T>();
        Self { data, size }
    }

    unsafe fn release(self) {
        if !self.data.is_null() {
            // The buffer owns this boxed slice from from_vec.
            unsafe {
                drop(Box::from_raw(ptr::slice_from_raw_parts_mut(
                    self.data, self.size,
                )))
            };
        }
    }
}

unsafe fn input_slice<'a, T>(data: *const T, size: usize) -> &'a [T] {
    if size == 0 {
        return &[];
    }

    // The C++ caller guarantees that the input is valid for the duration of the call.
    unsafe { slice::from_raw_parts(data, size) }
}

fn run<T: Default>(error: &mut Buffer<u8>, operation: impl FnOnce() -> Result<T>) -> T {
    let message = match catch_unwind(AssertUnwindSafe(|| {
        operation().map_err(|error| error.to_string())
    })) {
        Ok(Ok(value)) => return value,
        Ok(Err(message)) if !message.is_empty() => message,
        Ok(Err(_)) => "Tokenizer operation failed".to_owned(),
        Err(_) => "Tokenizer operation panicked".to_owned(),
    };
    *error = Buffer::from_vec(message.into_bytes());
    T::default()
}

#[derive(Deserialize)]
struct PipelineTokens {
    first_marker_id: u32,
    markers: Vec<String>,
    config: TokenizerConfig,
}

#[derive(Deserialize)]
struct TokenizerConfig {
    additional_special_tokens: Vec<String>,
    added_tokens_decoder: BTreeMap<u32, AddedToken>,
}

// tokenizers assigns IDs at load time. Read the serialized IDs separately so a
// conflicting declaration cannot silently select a different embedding row.
#[derive(Deserialize)]
struct TokenizerDeclarations {
    #[serde(default)]
    added_tokens: Vec<TokenDeclaration>,
}

#[derive(Deserialize)]
struct TokenDeclaration {
    id: u32,
    #[serde(flatten)]
    token: AddedToken,
}

fn check_token(tokenizer: &Tokenizer, id: u32, token: &AddedToken) -> Result<()> {
    let added = tokenizer.get_added_vocabulary().get_added_tokens_decoder();
    if tokenizer.token_to_id(&token.content) != Some(id)
        || added.get(&id) != Some(token)
        || tokenizer
            .get_model()
            .id_to_token(id)
            .is_some_and(|text| text != token.content)
    {
        return Err(format!(
            "Conflicting tokenizer entry for {} at ID {id}",
            token.content
        )
        .into());
    }
    Ok(())
}

fn configure_pipeline_tokens(
    tokenizer: &mut Tokenizer,
    json: &[u8],
    pipeline: PipelineTokens,
) -> Result<()> {
    let declarations: TokenizerDeclarations = serde_json::from_slice(json)?;
    let mut ids = HashSet::new();
    for entry in declarations.added_tokens {
        if !ids.insert(entry.id) {
            return Err(format!("Duplicate added token ID {}", entry.id).into());
        }
        check_token(tokenizer, entry.id, &entry.token)?;
    }

    let names = &pipeline.config.additional_special_tokens;
    let existing = names
        .strip_suffix(pipeline.markers.as_slice())
        .ok_or("Missing or out-of-order pipeline markers in tokenizer_config.json")?;
    let mut seen = HashSet::new();
    if names.iter().any(|name| !seen.insert(name)) {
        return Err("Duplicate additional special token in tokenizer_config.json".into());
    }
    for name in existing {
        if !tokenizer.get_added_vocabulary().is_special_token(name) {
            return Err(format!("Missing existing special token {name}").into());
        }
    }

    let mut missing = Vec::new();
    for (offset, name) in pipeline.markers.iter().enumerate() {
        let id = pipeline
            .first_marker_id
            .checked_add(u32::try_from(offset)?)
            .ok_or("Pipeline marker ID overflow")?;
        let token = AddedToken::from(name.as_str(), true);
        if tokenizer.token_to_id(name).is_some() || tokenizer.id_to_token(id).is_some() {
            check_token(tokenizer, id, &token)?;
        } else {
            missing.push(token);
        }
    }
    tokenizer.add_special_tokens(&missing);
    for (offset, name) in pipeline.markers.iter().enumerate() {
        let id = pipeline.first_marker_id + u32::try_from(offset)?;
        check_token(tokenizer, id, &AddedToken::from(name.as_str(), true))?;
    }
    for (id, token) in pipeline.config.added_tokens_decoder {
        check_token(tokenizer, id, &token)?;
    }
    tokenizer.with_padding(None);
    tokenizer.with_truncation(None)?;
    Ok(())
}

#[unsafe(no_mangle)]
unsafe extern "C" fn duckinfer_tokenizer_load(
    json: *const c_char,
    size: usize,
    pipeline_tokens: *const c_char,
    pipeline_size: usize,
    error: &mut Buffer<u8>,
) -> *mut Tokenizer {
    run(error, || {
        let json = unsafe { input_slice(json.cast::<u8>(), size) };
        let mut tokenizer = Tokenizer::from_bytes(json)?;
        if pipeline_size != 0 {
            let tokens = unsafe { input_slice(pipeline_tokens.cast::<u8>(), pipeline_size) };
            configure_pipeline_tokens(&mut tokenizer, json, serde_json::from_slice(tokens)?)?;
        }
        Ok(Box::into_raw(Box::new(tokenizer)))
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn duckinfer_tokenizer_encode(
    tokenizer: *const Tokenizer,
    text: *const c_char,
    size: usize,
    error: &mut Buffer<u8>,
) -> Buffer<u32> {
    run(error, || {
        let tokenizer = unsafe { tokenizer.as_ref() }.ok_or("Tokenizer is not initialized")?;
        let text = str::from_utf8(unsafe { input_slice(text.cast::<u8>(), size) })?;
        let encoding = tokenizer.encode(text, false)?;
        Ok(Buffer::from_vec(encoding.get_ids().to_vec()))
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn duckinfer_tokenizer_decode(
    tokenizer: *const Tokenizer,
    ids: *const u32,
    size: usize,
    error: &mut Buffer<u8>,
) -> Buffer<u8> {
    run(error, || {
        let tokenizer = unsafe { tokenizer.as_ref() }.ok_or("Tokenizer is not initialized")?;
        let ids = unsafe { input_slice(ids, size) };
        let text = tokenizer.decode(ids, false)?;
        Ok(Buffer::from_vec(text.into_bytes()))
    })
}

#[unsafe(no_mangle)]
extern "C" fn duckinfer_tokenizer_decode_stream_open() -> *mut TokenizerDecodeStream {
    Box::into_raw(Box::default())
}

#[unsafe(no_mangle)]
unsafe extern "C" fn duckinfer_tokenizer_decode_stream_push(
    tokenizer: *const Tokenizer,
    stream: *mut TokenizerDecodeStream,
    id: u32,
    error: &mut Buffer<u8>,
) -> Buffer<u8> {
    run(error, || {
        let tokenizer = unsafe { tokenizer.as_ref() }.ok_or("Tokenizer is not initialized")?;
        let stream = unsafe { stream.as_mut() }.ok_or("Tokenizer stream is closed")?;
        let text = step_decode_stream(
            tokenizer,
            vec![id],
            false,
            &mut stream.ids,
            &mut stream.prefix,
            &mut stream.prefix_index,
        )?;
        Ok(Buffer::from_vec(text.unwrap_or_default().into_bytes()))
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn duckinfer_tokenizer_decode_stream_finish(
    tokenizer: *const Tokenizer,
    stream: *const TokenizerDecodeStream,
    error: &mut Buffer<u8>,
) -> Buffer<u8> {
    run(error, || {
        let tokenizer = unsafe { tokenizer.as_ref() }.ok_or("Tokenizer is not initialized")?;
        let stream = unsafe { stream.as_ref() }.ok_or("Tokenizer stream is closed")?;
        // The tokenizer may have held back an incomplete UTF-8 sequence.
        let decoded = tokenizer.decode(&stream.ids, false)?;
        let remaining = decoded
            .strip_prefix(&stream.prefix)
            .ok_or("Tokenizer changed previously emitted text")?;
        Ok(Buffer::from_vec(remaining.as_bytes().to_vec()))
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn duckinfer_tokenizer_decode_stream_release(stream: *mut TokenizerDecodeStream) {
    if !stream.is_null() {
        unsafe { drop(Box::from_raw(stream)) };
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn duckinfer_tokenizer_release(tokenizer: *mut Tokenizer) {
    if !tokenizer.is_null() {
        unsafe { drop(Box::from_raw(tokenizer)) };
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn duckinfer_tokenizer_release_bytes(bytes: Buffer<u8>) {
    unsafe { bytes.release() };
}

#[unsafe(no_mangle)]
unsafe extern "C" fn duckinfer_tokenizer_release_ids(ids: Buffer<u32>) {
    unsafe { ids.release() };
}

fn special_token_text(token: &JsonValue) -> Result<&str> {
    token
        .as_str()
        .or_else(|| token.get("content").and_then(JsonValue::as_str))
        .ok_or_else(|| "Expected a string or AddedToken object for a special token".into())
}

fn add_special_tokens(environment: &mut ChatTemplate, config: &JsonValue) -> Result<()> {
    for name in SPECIAL_TOKEN_NAMES {
        if let Some(token) = config.get(name).filter(|token| !token.is_null()) {
            let text = special_token_text(token)?;
            if !text.is_empty() {
                environment.add_global(name, text.to_owned());
            }
        }
    }

    if let Some(tokens) = config
        .get("additional_special_tokens")
        .filter(|tokens| !tokens.is_null())
    {
        let tokens = tokens
            .as_array()
            .ok_or("Expected an array of additional special tokens")?;
        if !tokens.is_empty() {
            let values = tokens
                .iter()
                .map(special_token_text)
                .collect::<Result<Vec<_>>>()?;
            environment.add_global(
                "additional_special_tokens",
                values.into_iter().collect::<Value>(),
            );
        }
    }

    if let Some(tokens) = config
        .get("extra_special_tokens")
        .and_then(JsonValue::as_object)
    {
        for (name, token) in tokens {
            let text = special_token_text(token)?;
            if !text.is_empty() {
                environment.add_global(name.clone(), text.to_owned());
            }
        }
    }

    Ok(())
}

#[unsafe(no_mangle)]
unsafe extern "C" fn duckinfer_chat_template_load(
    config_json: *const c_char,
    size: usize,
    error: &mut Buffer<u8>,
) -> *mut ChatTemplate {
    run(error, || {
        let config_json = unsafe { input_slice(config_json.cast::<u8>(), size) };
        let config: JsonValue = serde_json::from_slice(config_json)?;
        let recipe = config
            .get("chat_template")
            .and_then(JsonValue::as_str)
            .filter(|recipe| !recipe.is_empty())
            .ok_or("Expected a non-empty chat_template string in tokenizer_config.json")?;
        if recipe.len() > MAX_CHAT_TEMPLATE_BYTES {
            return Err("Chat template exceeds the byte limit".into());
        }
        let mut environment = Environment::new();
        environment.set_syntax(
            SyntaxConfig::builder()
                .trim_blocks(true)
                .lstrip_blocks(true)
                .build()?,
        );
        environment.set_fuel(Some(CHAT_RENDER_FUEL));
        add_special_tokens(&mut environment, &config)?;
        environment.add_template_owned(CHAT_TEMPLATE_NAME, recipe.to_owned())?;
        Ok(Box::into_raw(Box::new(environment)))
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn duckinfer_chat_template_render(
    template: *const ChatTemplate,
    messages_json: *const c_char,
    size: usize,
    error: &mut Buffer<u8>,
) -> Buffer<u8> {
    run(error, || {
        let environment = unsafe { template.as_ref() }.ok_or("Chat template is not initialized")?;
        if size > MAX_CHAT_MESSAGES_BYTES {
            return Err("Chat messages exceed the byte limit".into());
        }
        let messages_json = unsafe { input_slice(messages_json.cast::<u8>(), size) };
        let messages: Vec<serde_json::Value> = serde_json::from_slice(messages_json)?;
        let template = environment.get_template(CHAT_TEMPLATE_NAME)?;
        let mut prompt = ChatPrompt::default();
        match template.render_captured_to(
            context!(messages => Serde(&messages), add_generation_prompt => true),
            &mut prompt,
        ) {
            Ok(_) => Ok(Buffer::from_vec(prompt.bytes)),
            Err(error) if error.kind() == ErrorKind::WriteFailure => {
                Err(CHAT_PROMPT_TOO_LARGE.into())
            }
            Err(error) => Err(error.into()),
        }
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn duckinfer_chat_template_release(template: *mut ChatTemplate) {
    if !template.is_null() {
        unsafe { drop(Box::from_raw(template)) };
    }
}
