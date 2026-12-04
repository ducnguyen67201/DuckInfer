use std::ffi::c_char;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::{ptr, slice, str};

use tokenizers::{Result, Tokenizer};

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

#[unsafe(no_mangle)]
unsafe extern "C" fn duckinfer_tokenizer_load(
    json: *const c_char,
    size: usize,
    error: &mut Buffer<u8>,
) -> *mut Tokenizer {
    run(error, || {
        let json = unsafe { input_slice(json.cast::<u8>(), size) };
        let tokenizer = Tokenizer::from_bytes(json)?;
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
