//! The text the active window shows, read over AT-SPI (the accessibility
//! bus) in a thread of its own, so that fcitx5 never waits for it.
//!
//! Applications expose their text only with accessibility on: GTK and Qt
//! when `org.gnome.desktop.interface toolkit-accessibility` is true,
//! Chrome (and apps built on it, such as Slack) when also started with
//! `--force-renderer-accessibility`. Without it there is no text, and
//! nothing changes.
//!
//! Password fields are skipped. The text stays in memory, is never saved,
//! and is replaced by the next reading.

use std::os::raw::{c_char, c_int, c_void};
use std::sync::mpsc::{channel, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[repr(C)]
struct Opaque {
    _p: [u8; 0],
}

#[link(name = "atspi")]
extern "C" {
    fn atspi_init() -> c_int;
    fn atspi_set_timeout(val: c_int, startup_time: c_int);
    fn atspi_get_desktop(i: c_int) -> *mut Opaque;
    fn atspi_accessible_get_child_count(obj: *mut Opaque, error: *mut *mut c_void) -> c_int;
    fn atspi_accessible_get_child_at_index(obj: *mut Opaque, i: c_int, error: *mut *mut c_void) -> *mut Opaque;
    fn atspi_accessible_get_role(obj: *mut Opaque, error: *mut *mut c_void) -> c_int;
    fn atspi_accessible_get_state_set(obj: *mut Opaque) -> *mut Opaque;
    fn atspi_state_set_contains(set: *mut Opaque, state: c_int) -> c_int;
    fn atspi_accessible_get_text_iface(obj: *mut Opaque) -> *mut Opaque;
    fn atspi_text_get_text(obj: *mut Opaque, start: c_int, end: c_int, error: *mut *mut c_void) -> *mut c_char;
}

#[link(name = "gobject-2.0")]
extern "C" {
    fn g_object_unref(obj: *mut c_void);
}

#[link(name = "glib-2.0")]
extern "C" {
    fn g_free(p: *mut c_void);
    fn g_clear_error(err: *mut *mut c_void);
}

const STATE_ACTIVE: c_int = 1;
const STATE_FOCUSED: c_int = 12;
const ROLE_PASSWORD_TEXT: c_int = 40;

/// Most objects visited in one reading, and how long one may take: a big
/// page has tens of thousands.
const MAX_NODES: usize = 4000;
const MAX_TIME: Duration = Duration::from_millis(1500);
/// Characters kept from before the focused field, and from after it.
const BEFORE: usize = 3000;
const AFTER: usize = 1000;

/// What a window showed: who asked, when it was read, and the text.
#[derive(Clone)]
struct Shown {
    by: u64,
    at: Instant,
    text: String,
}

pub struct WindowText {
    ask: Sender<u64>,
    latest: Arc<Mutex<Option<Shown>>>,
}

impl WindowText {
    pub fn start() -> Option<Self> {
        let (ask, asked) = channel::<u64>();
        let latest = Arc::new(Mutex::new(None));
        let out = latest.clone();
        std::thread::Builder::new()
            .name("dll-window".into())
            .spawn(move || {
                if unsafe { atspi_init() } < 0 {
                    return;
                }
                unsafe { atspi_set_timeout(2000, -1) };
                while let Ok(mut by) = asked.recv() {
                    // Only the latest request matters.
                    while let Ok(b) = asked.try_recv() {
                        by = b;
                    }
                    let text = unsafe { read_active() }.unwrap_or_default();
                    *out.lock().unwrap() = Some(Shown { by, at: Instant::now(), text });
                }
            })
            .ok()?;
        Some(Self { ask, latest })
    }

    /// Read the active window again, for the input context `by`.
    pub fn request(&self, by: u64) {
        let _ = self.ask.send(by);
    }

    /// The last reading, if `by` asked for it and it is not older than
    /// `max_age`: the window it read is the one `by` types in.
    pub fn text_for(&self, by: u64, max_age: Duration) -> Option<String> {
        let latest = self.latest.lock().unwrap();
        latest
            .as_ref()
            .filter(|s| s.by == by && s.at.elapsed() <= max_age)
            .map(|s| s.text.clone())
    }
}

struct Ref(*mut Opaque);

impl Drop for Ref {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { g_object_unref(self.0.cast()) }
        }
    }
}

unsafe fn has_state(obj: *mut Opaque, state: c_int) -> bool {
    let set = Ref(atspi_accessible_get_state_set(obj));
    !set.0.is_null() && atspi_state_set_contains(set.0, state) != 0
}

unsafe fn children(obj: *mut Opaque) -> c_int {
    let mut err = std::ptr::null_mut();
    let n = atspi_accessible_get_child_count(obj, &mut err);
    g_clear_error(&mut err);
    n.max(0)
}

unsafe fn child(obj: *mut Opaque, i: c_int) -> Ref {
    let mut err = std::ptr::null_mut();
    let c = atspi_accessible_get_child_at_index(obj, i, &mut err);
    g_clear_error(&mut err);
    Ref(c)
}

unsafe fn role(obj: *mut Opaque) -> c_int {
    let mut err = std::ptr::null_mut();
    let r = atspi_accessible_get_role(obj, &mut err);
    g_clear_error(&mut err);
    r
}

unsafe fn text_of(obj: *mut Opaque) -> Option<String> {
    let iface = Ref(atspi_accessible_get_text_iface(obj));
    if iface.0.is_null() {
        return None;
    }
    let mut err = std::ptr::null_mut();
    let p = atspi_text_get_text(iface.0, 0, -1, &mut err);
    g_clear_error(&mut err);
    if p.is_null() {
        return None;
    }
    let s = std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned();
    g_free(p.cast());
    Some(s)
}

/// The text of the active window, around its focused object: up to
/// [`BEFORE`] characters before it and [`AFTER`] after, in reading order.
unsafe fn read_active() -> Option<String> {
    let started = Instant::now();
    let desktop = Ref(atspi_get_desktop(0));
    if desktop.0.is_null() {
        return None;
    }
    let mut frame = None;
    'apps: for a in 0..children(desktop.0) {
        let app = child(desktop.0, a);
        if app.0.is_null() {
            continue;
        }
        for w in 0..children(app.0) {
            let win = child(app.0, w);
            if !win.0.is_null() && has_state(win.0, STATE_ACTIVE) {
                frame = Some(win);
                break 'apps;
            }
        }
    }
    let frame = frame?;
    let mut pieces: Vec<String> = Vec::new();
    let mut focus_at = None;
    let mut stack = vec![frame];
    let mut nodes = 0;
    while let Some(node) = stack.pop() {
        nodes += 1;
        if nodes > MAX_NODES || started.elapsed() > MAX_TIME {
            break;
        }
            if role(node.0) == ROLE_PASSWORD_TEXT {
            continue;
        }
        if focus_at.is_none() && has_state(node.0, STATE_FOCUSED) {
            focus_at = Some(pieces.len());
        }
        let n = children(node.0);
        if n == 0 {
            if let Some(t) = text_of(node.0) {
                let t = t.trim();
                if !t.is_empty() && !t.contains('\u{FFFC}') {
                    pieces.push(t.chars().take(2000).collect());
                }
            }
        } else {
            for i in (0..n.min(300)).rev() {
                let c = child(node.0, i);
                if !c.0.is_null() {
                    stack.push(c);
                }
            }
        }
    }
    let at = focus_at.unwrap_or(pieces.len());
    let before = pieces[..at].join("\n");
    let after = pieces[at..].join("\n");
    let n = before.chars().count();
    let mut text: String = before.chars().skip(n.saturating_sub(BEFORE)).collect();
    text.push('\n');
    text.extend(after.chars().take(AFTER));
    Some(text)
}
