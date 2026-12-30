//! The engine for web pages: one [`Session`] behind five functions. `web/src/engine/wasm.ts`
//! is the other side.
//!
//! The page puts bytes into memory from [`alloc`], and reads answers from [`answer_at`].

use longroad::agents::Library;
use longroad::protocol::Session;
use std::cell::RefCell;
use std::sync::Arc;

thread_local! {
    static SESSION: RefCell<Option<Session>> = const { RefCell::new(None) };
    static ANSWER: RefCell<String> = const { RefCell::new(String::new()) };
}

#[cfg(target_arch = "wasm32")]
#[link(wasm_import_module = "page")]
unsafe extern "C" {
    /// Tells the page why the engine is about to stop.
    fn failed(text: *const u8, len: usize);
}

/// Memory for the page to write into. The function that is called with it takes it back.
#[unsafe(no_mangle)]
pub extern "C" fn alloc(len: usize) -> *mut u8 {
    Box::leak(vec![0u8; len].into_boxed_slice()).as_mut_ptr()
}

/// # Safety
/// `at` and `len` must be those of an [`alloc`], and are used up.
unsafe fn taken(at: *mut u8, len: usize) -> Vec<u8> {
    unsafe { Vec::from_raw_parts(at, len, len) }
}

fn with_session<T>(f: impl FnOnce(&mut Session) -> T) -> T {
    SESSION.with_borrow_mut(|s| {
        f(s.get_or_insert_with(|| {
            #[cfg(target_arch = "wasm32")]
            std::panic::set_hook(Box::new(|info| {
                let text = info.to_string();
                unsafe { failed(text.as_ptr(), text.len()) }
            }));
            let mut library = Library::new();
            library.seal();
            Session::new(Arc::new(library))
        }))
    })
}

fn say(text: String) -> usize {
    let len = text.len();
    ANSWER.set(text);
    len
}

/// Adds a weight file by name. Returns the length of an error, or 0.
///
/// # Safety
/// Both pairs must come from [`alloc`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn add_net(name: *mut u8, name_len: usize, bytes: *mut u8, len: usize) -> usize {
    let (name, bytes) = unsafe { (taken(name, name_len), taken(bytes, len)) };
    let done = with_session(|s| s.add_net(&String::from_utf8_lossy(&name), bytes));
    done.map_or_else(say, |_| 0)
}

/// Answers a request in JSON, see `longroad::protocol::session`. Returns the length of the
/// answer.
///
/// # Safety
/// The pair must come from [`alloc`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn answer(request: *mut u8, len: usize) -> usize {
    let request = unsafe { taken(request, len) };
    say(with_session(|s| s.answer(&String::from_utf8_lossy(&request))))
}

/// Where the last answer or error is. It stays there until the next call.
#[unsafe(no_mangle)]
pub extern "C" fn answer_at() -> *const u8 {
    ANSWER.with_borrow(|a| a.as_ptr())
}
