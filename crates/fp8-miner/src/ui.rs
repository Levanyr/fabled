//! Fabled console presentation: the synthwave startup banner and the leveled console logger.
//!
//! Everything here is presentation only. Colour is decided once per stream (stdout / stderr):
//!
//! * `--color never`, a non-empty `NO_COLOR`, `TERM=dumb`, or a stream that is not a TTY
//!   (HiveOS `tee` log capture, systemd/journald, `> file`, pipes) gives plain 7-bit ASCII with
//!   zero escape sequences, so log files stay grep-friendly.
//! * `--color always`, `CLICOLOR_FORCE` or `FORCE_COLOR` force colour (e.g. `less -R`).
//! * Truecolor is used when the terminal advertises it (`COLORTERM=truecolor|24bit`, Windows
//!   Terminal, kitty, WezTerm, ...); otherwise colours are downsampled to the xterm 256 palette.
//!
//! The logger keeps the historical stream split (info/ok -> stdout, warn/error/fatal -> stderr)
//! and writes each record with a single locked `write_all`, so lines from GPU worker threads never
//! interleave mid-line.

use std::fmt;
use std::io::{IsTerminal, Write};
use std::sync::atomic::{AtomicU8, Ordering};

/// User-facing colour policy (`--color`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum ColorChoice {
    /// Colour only when the stream is an interactive terminal and `NO_COLOR` is unset.
    #[default]
    Auto,
    /// Always emit ANSI colour, even into pipes and files.
    Always,
    /// Never emit ANSI escape sequences.
    Never,
}

/// Resolved rendering mode for one stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// 7-bit ASCII, no escape sequences.
    Plain,
    /// xterm 256-colour palette.
    Ansi256,
    /// 24-bit RGB.
    TrueColor,
}

impl Mode {
    fn encode(self) -> u8 {
        match self {
            Mode::Plain => 1,
            Mode::Ansi256 => 2,
            Mode::TrueColor => 3,
        }
    }

    fn decode(v: u8) -> Option<Mode> {
        match v {
            1 => Some(Mode::Plain),
            2 => Some(Mode::Ansi256),
            3 => Some(Mode::TrueColor),
            _ => None,
        }
    }

    pub fn is_color(self) -> bool {
        self != Mode::Plain
    }
}

static STDOUT_MODE: AtomicU8 = AtomicU8::new(0);
static STDERR_MODE: AtomicU8 = AtomicU8::new(0);

/// Snapshot of the environment variables that influence colour, so the decision is testable.
#[derive(Clone, Debug, Default)]
pub struct ColorEnv {
    pub no_color: Option<String>,
    pub force_color: Option<String>,
    pub clicolor_force: Option<String>,
    pub term: Option<String>,
    pub colorterm: Option<String>,
    pub term_program: Option<String>,
    pub wt_session: bool,
}

impl ColorEnv {
    pub fn from_process() -> Self {
        let var = |k: &str| std::env::var(k).ok();
        Self {
            no_color: var("NO_COLOR"),
            force_color: var("FORCE_COLOR"),
            clicolor_force: var("CLICOLOR_FORCE"),
            term: var("TERM"),
            colorterm: var("COLORTERM"),
            term_program: var("TERM_PROGRAM"),
            wt_session: std::env::var_os("WT_SESSION").is_some(),
        }
    }
}

fn truthy(v: &Option<String>) -> bool {
    matches!(v.as_deref().map(str::trim), Some(s) if !s.is_empty() && s != "0" && !s.eq_ignore_ascii_case("false"))
}

/// Pure colour decision for one stream.
pub fn resolve_mode(choice: ColorChoice, is_tty: bool, env: &ColorEnv) -> Mode {
    let want_color = match choice {
        ColorChoice::Never => false,
        ColorChoice::Always => true,
        ColorChoice::Auto => {
            if env.no_color.as_deref().is_some_and(|s| !s.is_empty()) {
                false
            } else if truthy(&env.clicolor_force) || truthy(&env.force_color) {
                true
            } else if env.term.as_deref() == Some("dumb") {
                false
            } else {
                is_tty
            }
        }
    };
    if !want_color {
        return Mode::Plain;
    }
    let colorterm = env.colorterm.as_deref().unwrap_or("").to_ascii_lowercase();
    let term = env.term.as_deref().unwrap_or("").to_ascii_lowercase();
    let program = env
        .term_program
        .as_deref()
        .unwrap_or("")
        .to_ascii_lowercase();
    let truecolor = colorterm == "truecolor"
        || colorterm == "24bit"
        || env.wt_session
        || term.contains("direct")
        || term.contains("kitty")
        || term.contains("alacritty")
        || term.contains("foot")
        || term.contains("ghostty")
        || program == "wezterm"
        || program == "iterm.app"
        || program == "vscode"
        || program == "ghostty";
    if truecolor {
        Mode::TrueColor
    } else {
        Mode::Ansi256
    }
}

/// Resolve and latch the colour mode for stdout and stderr. Safe to call more than once
/// (the last call wins); the logger lazily calls it with `Auto` if nobody did.
pub fn init(choice: ColorChoice) {
    let env = ColorEnv::from_process();
    let out = resolve_mode(choice, std::io::stdout().is_terminal(), &env);
    let err = resolve_mode(choice, std::io::stderr().is_terminal(), &env);
    STDOUT_MODE.store(out.encode(), Ordering::Relaxed);
    STDERR_MODE.store(err.encode(), Ordering::Relaxed);
}

fn mode_for(stderr: bool) -> Mode {
    let slot = if stderr { &STDERR_MODE } else { &STDOUT_MODE };
    if let Some(m) = Mode::decode(slot.load(Ordering::Relaxed)) {
        return m;
    }
    init(ColorChoice::Auto);
    Mode::decode(slot.load(Ordering::Relaxed)).unwrap_or(Mode::Plain)
}

pub fn stdout_mode() -> Mode {
    mode_for(false)
}

// ---------------------------------------------------------------------------------------------
// Palette
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rgb(pub u8, pub u8, pub u8);

pub mod palette {
    use super::Rgb;
    pub const SUN_YELLOW: Rgb = Rgb(0xff, 0xd3, 0x19);
    pub const SUN_ORANGE: Rgb = Rgb(0xff, 0x8a, 0x2a);
    pub const HOT_PINK: Rgb = Rgb(0xff, 0x2a, 0x8a);
    pub const MAGENTA: Rgb = Rgb(0xd1, 0x22, 0xd6);
    pub const PURPLE: Rgb = Rgb(0x8a, 0x2b, 0xe2);
    pub const DEEP_VIOLET: Rgb = Rgb(0x4b, 0x1d, 0x8f);
    pub const NEON_CYAN: Rgb = Rgb(0x2d, 0xe2, 0xe6);
    pub const MINT: Rgb = Rgb(0x72, 0xf1, 0xb8);
    pub const AMBER: Rgb = Rgb(0xff, 0xb4, 0x3b);
    pub const NEON_RED: Rgb = Rgb(0xfe, 0x44, 0x50);
    pub const LAVENDER: Rgb = Rgb(0xc9, 0x9b, 0xff);
    pub const DIM: Rgb = Rgb(0x7a, 0x6a, 0x9a);
    pub const TEXT: Rgb = Rgb(0xec, 0xe4, 0xff);
    pub const INK: Rgb = Rgb(0x14, 0x0a, 0x24);
}

fn lerp(a: Rgb, b: Rgb, t: f32) -> Rgb {
    let t = t.clamp(0.0, 1.0);
    let mix = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * t).round() as u8;
    Rgb(mix(a.0, b.0), mix(a.1, b.1), mix(a.2, b.2))
}

/// Sample a multi-stop gradient at `t` in `[0, 1]`.
pub(crate) fn gradient(stops: &[Rgb], t: f32) -> Rgb {
    if stops.len() == 1 {
        return stops[0];
    }
    let t = t.clamp(0.0, 1.0) * (stops.len() - 1) as f32;
    let i = (t.floor() as usize).min(stops.len() - 2);
    lerp(stops[i], stops[i + 1], t - i as f32)
}

fn rgb_to_ansi256(c: Rgb) -> u8 {
    let Rgb(r, g, b) = c;
    // Greyscale ramp when the colour is (nearly) neutral.
    if r.abs_diff(g) < 10 && g.abs_diff(b) < 10 {
        if r < 8 {
            return 16;
        }
        if r > 248 {
            return 231;
        }
        return 232 + ((r as u16 - 8) * 24 / 247) as u8;
    }
    let q = |v: u8| -> u8 {
        if v < 48 {
            0
        } else if v < 115 {
            1
        } else {
            ((v as u16 - 35) / 40) as u8
        }
    };
    16 + 36 * q(r) + 6 * q(g) + q(b)
}

pub(crate) fn fg(mode: Mode, c: Rgb) -> String {
    match mode {
        Mode::Plain => String::new(),
        Mode::Ansi256 => format!("\x1b[38;5;{}m", rgb_to_ansi256(c)),
        Mode::TrueColor => format!("\x1b[38;2;{};{};{}m", c.0, c.1, c.2),
    }
}

fn bg(mode: Mode, c: Rgb) -> String {
    match mode {
        Mode::Plain => String::new(),
        Mode::Ansi256 => format!("\x1b[48;5;{}m", rgb_to_ansi256(c)),
        Mode::TrueColor => format!("\x1b[48;2;{};{};{}m", c.0, c.1, c.2),
    }
}

pub(crate) const RESET: &str = "\x1b[0m";
pub(crate) const BOLD: &str = "\x1b[1m";

/// Wrap `text` in a foreground colour (no-op in plain mode).
pub(crate) fn paint(mode: Mode, c: Rgb, text: &str) -> String {
    if mode.is_color() {
        format!("{}{text}{RESET}", fg(mode, c))
    } else {
        text.to_string()
    }
}

// ---------------------------------------------------------------------------------------------
// Banner
// ---------------------------------------------------------------------------------------------

/// "FABLED" in a block face (colour terminals).
const LOGO_UNICODE: [&str; 6] = [
    "███████╗ █████╗ ██████╗ ██╗     ███████╗██████╗ ",
    "██╔════╝██╔══██╗██╔══██╗██║     ██╔════╝██╔══██╗",
    "█████╗  ███████║██████╔╝██║     █████╗  ██║  ██║",
    "██╔══╝  ██╔══██║██╔══██╗██║     ██╔══╝  ██║  ██║",
    "██║     ██║  ██║██████╔╝███████╗███████╗██████╔╝",
    "╚═╝     ╚═╝  ╚═╝╚═════╝ ╚══════╝╚══════╝╚═════╝ ",
];

/// "FABLED" in 7-bit ASCII (plain mode / log files).
const LOGO_ASCII: [&str; 6] = [
    " _____   _    ____  _     _____ ____  ",
    "|  ___| / \\  | __ )| |   | ____|  _ \\ ",
    "| |_   / _ \\ |  _ \\| |   |  _| | | | |",
    "|  _| / ___ \\| |_) | |___| |___| |_| |",
    "|_|  /_/   \\_\\____/|_____|_____|____/ ",
    "",
];

const LOGO_STOPS: [Rgb; 4] = [
    palette::SUN_YELLOW,
    palette::SUN_ORANGE,
    palette::HOT_PINK,
    palette::MAGENTA,
];
const SHADOW_STOPS: [Rgb; 3] = [palette::MAGENTA, palette::PURPLE, palette::DEEP_VIOLET];

const BANNER_WIDTH: usize = 61;
const GRID_ROWS: usize = 6;

/// Rasterise a perspective "outrun" floor grid: rays converge on a vanishing point at the
/// horizon, horizontal rungs get further apart towards the viewer.
fn grid_rows(width: usize, unicode: bool) -> Vec<String> {
    let cx = (width / 2) as i32;
    let rungs = [1usize, 3, 5];
    let (h_ch, cross, left, right, mid) = if unicode {
        ('─', '┼', '╱', '╲', '│')
    } else {
        ('-', '+', '/', '\\', '|')
    };
    let mut rows = Vec::with_capacity(GRID_ROWS);
    for r in 0..GRID_ROWS {
        let is_rung = rungs.contains(&r);
        let mut line: Vec<char> = vec![if is_rung { h_ch } else { ' ' }; width];
        let spacing = 2 + 2 * r as i32;
        for i in -(width as i32)..=(width as i32) {
            let x = cx + i * spacing;
            if x < 0 || x >= width as i32 {
                continue;
            }
            line[x as usize] = if is_rung {
                cross
            } else if i < 0 {
                left
            } else if i > 0 {
                right
            } else {
                mid
            };
        }
        rows.push(line.into_iter().collect());
    }
    rows
}

fn center(text: &str, width: usize) -> String {
    let len = text.chars().count();
    if len >= width {
        return text.to_string();
    }
    let pad = (width - len) / 2;
    format!("{}{text}", " ".repeat(pad))
}

/// Render the startup banner for `mode`. Plain mode returns pure ASCII with no escapes.
pub fn render_banner(mode: Mode, version: &str) -> String {
    let mut out = String::new();
    let unicode = mode.is_color();
    let logo: &[&str] = if unicode { &LOGO_UNICODE } else { &LOGO_ASCII };
    let logo_w = logo.iter().map(|l| l.chars().count()).max().unwrap_or(0);
    let lpad = " ".repeat(BANNER_WIDTH.saturating_sub(logo_w) / 2);

    out.push('\n');
    let rows = logo.iter().filter(|l| !l.is_empty()).count().max(1);
    for (row, line) in logo.iter().filter(|l| !l.is_empty()).enumerate() {
        out.push_str(&lpad);
        if mode.is_color() {
            // Vertical sunset gradient with a slight diagonal lean, per character.
            let n = line.chars().count().max(1);
            let mut last: Option<Rgb> = None;
            for (col, ch) in line.chars().enumerate() {
                if ch == ' ' {
                    out.push(' ');
                    continue;
                }
                let t =
                    (row as f32 / (rows - 1).max(1) as f32) * 0.85 + (col as f32 / n as f32) * 0.15;
                // Shadow strokes sit deeper in the gradient than the block faces.
                let c = if ch == '█' {
                    gradient(&LOGO_STOPS, t)
                } else {
                    gradient(&SHADOW_STOPS, t * 0.6 + 0.2)
                };
                if last != Some(c) {
                    out.push_str(&fg(mode, c));
                    last = Some(c);
                }
                out.push(ch);
            }
            out.push_str(RESET);
        } else {
            out.push_str(line);
        }
        out.push('\n');
    }

    // Horizon line.
    let horizon_ch = if unicode { "━" } else { "=" };
    if mode.is_color() {
        let mut line = String::new();
        for i in 0..BANNER_WIDTH {
            let t =
                1.0 - ((i as f32 - BANNER_WIDTH as f32 / 2.0).abs() / (BANNER_WIDTH as f32 / 2.0));
            line.push_str(&fg(
                mode,
                gradient(
                    &[palette::PURPLE, palette::HOT_PINK, palette::SUN_ORANGE],
                    t,
                ),
            ));
            line.push_str(horizon_ch);
        }
        line.push_str(RESET);
        out.push_str(&line);
    } else {
        out.push_str(&horizon_ch.repeat(BANNER_WIDTH));
    }
    out.push('\n');

    // Floor grid.
    let grid = grid_rows(BANNER_WIDTH, unicode);
    let grid_n = grid.len();
    for (r, line) in grid.into_iter().enumerate() {
        if mode.is_color() {
            let c = gradient(
                &[palette::HOT_PINK, palette::MAGENTA, palette::PURPLE],
                r as f32 / (grid_n - 1).max(1) as f32,
            );
            out.push_str(&paint(mode, c, &line));
        } else {
            out.push_str(&line);
        }
        out.push('\n');
    }

    // Tagline.
    let sep = if unicode { "  ·  " } else { "  -  " };
    let tagline = format!("v{version}{sep}Pearl PIP-3 FP8{sep}Blackwell sm_120");
    let tagline_c = center(&tagline, BANNER_WIDTH);
    if mode.is_color() {
        let mut s = String::new();
        let n = tagline_c.chars().count().max(1);
        s.push_str(BOLD);
        for (i, ch) in tagline_c.chars().enumerate() {
            s.push_str(&fg(
                mode,
                gradient(
                    &[palette::NEON_CYAN, palette::LAVENDER, palette::HOT_PINK],
                    i as f32 / n as f32,
                ),
            ));
            s.push(ch);
        }
        s.push_str(RESET);
        out.push_str(&s);
    } else {
        out.push_str(&tagline_c);
    }
    out.push_str("\n\n");
    out
}

/// Print the startup banner to stdout.
pub fn print_banner() {
    let s = render_banner(stdout_mode(), env!("CARGO_PKG_VERSION"));
    let mut out = std::io::stdout().lock();
    let _ = out.write_all(s.as_bytes());
    let _ = out.flush();
}

// ---------------------------------------------------------------------------------------------
// Logger
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    Info,
    Ok,
    Warn,
    Error,
    Fatal,
}

impl Level {
    fn label(self) -> &'static str {
        match self {
            Level::Info => "INFO ",
            Level::Ok => " OK  ",
            Level::Warn => "WARN ",
            Level::Error => "ERROR",
            Level::Fatal => "FATAL",
        }
    }

    fn color(self) -> Rgb {
        match self {
            Level::Info => palette::NEON_CYAN,
            Level::Ok => palette::MINT,
            Level::Warn => palette::AMBER,
            Level::Error => palette::NEON_RED,
            Level::Fatal => palette::NEON_RED,
        }
    }

    fn to_stderr(self) -> bool {
        matches!(self, Level::Warn | Level::Error | Level::Fatal)
    }
}

/// Legacy tag aliases: the binary is still `fp8-miner`, the product is Fabled.
fn alias_tag(tag: &str) -> &str {
    match tag {
        "fp8-miner" => "fabled",
        other => other,
    }
}

/// A parsed log message: leading `[tag]` groups split off the body.
#[derive(Debug, PartialEq, Eq)]
pub struct Parsed<'a> {
    pub leading_newlines: usize,
    pub tags: Vec<&'a str>,
    pub body: &'a str,
}

/// Split `"\n[stratum][gpu=0 pci=..] warning: text"` into its parts and drop a redundant
/// level word (`warning:`, `WARNING:`, `error:`, `FATAL:`) that the level badge already shows.
pub fn parse_message(msg: &str) -> Parsed<'_> {
    let trimmed = msg.trim_start_matches('\n');
    let leading_newlines = msg.len() - trimmed.len();
    let mut rest = trimmed;
    let mut tags = Vec::new();
    while let Some(after) = rest.strip_prefix('[') {
        let Some(end) = after.find(']') else { break };
        let tag = &after[..end];
        if tag.is_empty() || tag.contains('\n') {
            break;
        }
        tags.push(tag);
        rest = &after[end + 1..];
    }
    let mut body = rest.trim_start();
    for word in [
        "warning:", "WARNING:", "Warning:", "error:", "ERROR:", "FATAL:",
    ] {
        if let Some(b) = body.strip_prefix(word) {
            body = b.trim_start();
            break;
        }
    }
    Parsed {
        leading_newlines,
        tags,
        body,
    }
}

/// Turn `gpu=0 pci=00000000:01:00.0` into `(Some("gpu0"), Some("01:00.0"))`. Returns `None`
/// unless every word of the tag is a `gpu=` or `pci=` field.
fn gpu_scope(tag: &str) -> Option<(Option<String>, Option<String>)> {
    let mut gpu = None;
    let mut pci = None;
    for part in tag.split_whitespace() {
        if let Some(v) = part.strip_prefix("gpu=") {
            gpu = Some(format!("gpu{v}"));
            continue;
        }
        let v = part.strip_prefix("pci=")?;
        let short = v
            .strip_prefix("00000000:")
            .or_else(|| v.strip_prefix("0000:"))
            .unwrap_or(v);
        pci = Some(short.to_string());
    }
    (gpu.is_some() || pci.is_some()).then_some((gpu, pci))
}

const TAG_WIDTH: usize = 13;

fn local_timestamp(with_date: bool) -> String {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as libc::time_t)
        .unwrap_or(0);
    // SAFETY: localtime_r writes into the caller-owned `tm` and is thread-safe.
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    let ok = unsafe { !libc::localtime_r(&now, &mut tm).is_null() };
    if !ok {
        return "--:--:--".into();
    }
    if with_date {
        format!(
            "{:04}-{:02}-{:02} {:02}:{:02}:{:02}",
            tm.tm_year + 1900,
            tm.tm_mon + 1,
            tm.tm_mday,
            tm.tm_hour,
            tm.tm_min,
            tm.tm_sec
        )
    } else {
        format!("{:02}:{:02}:{:02}", tm.tm_hour, tm.tm_min, tm.tm_sec)
    }
}

const HEADLINE_UNITS: [&str; 5] = ["TH/s", "TFLOP/s", "W", "TH/W", "TF/W"];

/// Colour `key=value` tokens and `|` separators in a message body.
fn highlight_body(mode: Mode, body: &str) -> String {
    let mut out = String::with_capacity(body.len() + 64);
    let text = fg(mode, palette::TEXT);
    let dim = fg(mode, palette::DIM);
    let val = fg(mode, palette::LAVENDER);
    out.push_str(&text);
    let toks: Vec<&str> = body.split(' ').collect();
    for (i, tok) in toks.iter().copied().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        // Emphasise headline figures: a number followed by a throughput/power unit.
        if tok.parse::<f64>().is_ok() && toks.get(i + 1).is_some_and(|u| HEADLINE_UNITS.contains(u))
        {
            out.push_str(BOLD);
            out.push_str(&fg(mode, palette::NEON_CYAN));
            out.push_str(tok);
            out.push_str(RESET);
            out.push_str(&text);
            continue;
        }
        if tok == "|" {
            out.push_str(&dim);
            out.push('│');
            out.push_str(&text);
            continue;
        }
        if let Some(eq) = tok.find('=')
            && eq > 0
            && tok[..eq]
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.')
        {
            out.push_str(&dim);
            out.push_str(&tok[..=eq]);
            out.push_str(&val);
            out.push_str(&tok[eq + 1..]);
            out.push_str(&text);
            continue;
        }
        out.push_str(tok);
    }
    out.push_str(RESET);
    out
}

/// Format one record (without trailing newline). `timestamp` is injected for tests.
pub fn format_record(mode: Mode, level: Level, msg: &str, timestamp: &str) -> String {
    let p = parse_message(msg);
    let mut scope: Vec<String> = Vec::new();
    let mut detail: Vec<String> = Vec::new();
    let mut primary: Option<String> = None;
    for tag in &p.tags {
        if let Some((gpu, pci)) = gpu_scope(tag) {
            scope.extend(gpu);
            detail.extend(pci);
        } else {
            let mut words = tag.split_whitespace();
            let name = alias_tag(words.next().unwrap_or(tag)).to_string();
            if primary.is_none() {
                primary = Some(name);
            } else {
                scope.push(name);
            }
            detail.extend(words.map(str::to_string));
        }
    }
    let primary = primary.unwrap_or_else(|| "fabled".to_string());
    let mut tag_text = primary.clone();
    for s in &scope {
        tag_text.push(if mode.is_color() { '·' } else { '.' });
        tag_text.push_str(s);
    }
    let tag_len = tag_text.chars().count();
    let tag_pad = " ".repeat(TAG_WIDTH.saturating_sub(tag_len));
    let detail_text = if detail.is_empty() {
        String::new()
    } else {
        format!("{} ", detail.join(" "))
    };
    let body = p.body;

    let mut line = String::new();
    for _ in 0..p.leading_newlines {
        line.push('\n');
    }
    if !mode.is_color() {
        line.push_str(&format!(
            "{timestamp} {} {tag_text}{tag_pad} {detail_text}{body}",
            level.label()
        ));
        return line;
    }

    line.push_str(&paint(mode, palette::DIM, timestamp));
    line.push(' ');
    match level {
        Level::Fatal => {
            line.push_str(&format!(
                "{BOLD}{}{}FATAL{RESET} ",
                bg(mode, palette::NEON_RED),
                fg(mode, palette::INK)
            ));
        }
        _ => {
            line.push_str(&format!(
                "{BOLD}{}{}{RESET}",
                fg(mode, level.color()),
                level.label()
            ));
            line.push(' ');
        }
    }
    line.push(' ');
    let tag_color = match level {
        Level::Error | Level::Fatal => palette::NEON_RED,
        _ => palette::HOT_PINK,
    };
    line.push_str(&paint(mode, tag_color, &primary));
    for s in &scope {
        line.push_str(&paint(mode, palette::DIM, "·"));
        line.push_str(&paint(mode, palette::MAGENTA, s));
    }
    line.push_str(&tag_pad);
    line.push(' ');
    if !detail_text.is_empty() {
        line.push_str(&paint(mode, palette::DIM, &detail_text));
    }
    match level {
        Level::Warn => line.push_str(&paint(mode, palette::AMBER, body)),
        Level::Error | Level::Fatal => line.push_str(&format!(
            "{BOLD}{}{RESET}",
            paint(mode, palette::NEON_RED, body)
        )),
        _ => line.push_str(&highlight_body(mode, body)),
    }
    line
}

/// Emit one record. Used through the `info!` / `ok!` / `warn!` / `error!` / `fatal!` macros.
pub fn log(level: Level, args: fmt::Arguments<'_>) {
    let to_stderr = level.to_stderr();
    let mode = mode_for(to_stderr);
    let msg = match args.as_str() {
        Some(s) => s.to_string(),
        None => fmt::format(args),
    };
    // Plain output (files, journald, HiveOS) gets a full date; terminals only need the time.
    let ts = local_timestamp(!mode.is_color());
    let mut line = format_record(mode, level, &msg, &ts);
    line.push('\n');
    if to_stderr {
        let mut e = std::io::stderr().lock();
        let _ = e.write_all(line.as_bytes());
    } else {
        let mut o = std::io::stdout().lock();
        let _ = o.write_all(line.as_bytes());
    }
}

#[macro_export]
macro_rules! info {
    ($($arg:tt)*) => { $crate::ui::log($crate::ui::Level::Info, format_args!($($arg)*)) };
}
#[macro_export]
macro_rules! ok {
    ($($arg:tt)*) => { $crate::ui::log($crate::ui::Level::Ok, format_args!($($arg)*)) };
}
#[macro_export]
macro_rules! warn {
    ($($arg:tt)*) => { $crate::ui::log($crate::ui::Level::Warn, format_args!($($arg)*)) };
}
#[macro_export]
macro_rules! error {
    ($($arg:tt)*) => { $crate::ui::log($crate::ui::Level::Error, format_args!($($arg)*)) };
}
#[macro_export]
macro_rules! fatal {
    ($($arg:tt)*) => { $crate::ui::log($crate::ui::Level::Fatal, format_args!($($arg)*)) };
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env() -> ColorEnv {
        ColorEnv {
            term: Some("xterm-256color".into()),
            ..Default::default()
        }
    }

    #[test]
    fn auto_is_plain_without_tty() {
        assert_eq!(resolve_mode(ColorChoice::Auto, false, &env()), Mode::Plain);
        assert_eq!(resolve_mode(ColorChoice::Auto, true, &env()), Mode::Ansi256);
    }

    #[test]
    fn no_color_wins_over_tty_and_force() {
        let mut e = env();
        e.no_color = Some("1".into());
        e.force_color = Some("1".into());
        assert_eq!(resolve_mode(ColorChoice::Auto, true, &e), Mode::Plain);
        // An explicit --color always still overrides NO_COLOR (user asked on the command line).
        assert!(resolve_mode(ColorChoice::Always, false, &e).is_color());
    }

    #[test]
    fn empty_no_color_is_ignored_and_dumb_term_is_plain() {
        let mut e = env();
        e.no_color = Some(String::new());
        assert!(resolve_mode(ColorChoice::Auto, true, &e).is_color());
        e.term = Some("dumb".into());
        assert_eq!(resolve_mode(ColorChoice::Auto, true, &e), Mode::Plain);
    }

    #[test]
    fn force_color_and_never() {
        let mut e = env();
        e.clicolor_force = Some("1".into());
        assert!(resolve_mode(ColorChoice::Auto, false, &e).is_color());
        e.clicolor_force = Some("0".into());
        assert_eq!(resolve_mode(ColorChoice::Auto, false, &e), Mode::Plain);
        assert_eq!(resolve_mode(ColorChoice::Never, true, &e), Mode::Plain);
    }

    #[test]
    fn truecolor_detection() {
        let mut e = env();
        e.colorterm = Some("truecolor".into());
        assert_eq!(resolve_mode(ColorChoice::Auto, true, &e), Mode::TrueColor);
        let mut w = env();
        w.wt_session = true;
        assert_eq!(resolve_mode(ColorChoice::Auto, true, &w), Mode::TrueColor);
    }

    #[test]
    fn plain_banner_is_pure_ascii() {
        let b = render_banner(Mode::Plain, "1.2.3");
        assert!(b.is_ascii(), "plain banner must be 7-bit ASCII");
        assert!(!b.contains('\x1b'));
        assert!(b.contains("v1.2.3"));
        assert!(b.contains("|_|  /_/"));
    }

    #[test]
    fn color_banner_has_escapes_and_resets() {
        let b = render_banner(Mode::TrueColor, "1.2.3");
        assert!(b.contains("\x1b[38;2;"));
        assert!(b.contains('█'));
        let b256 = render_banner(Mode::Ansi256, "1.2.3");
        assert!(b256.contains("\x1b[38;5;"));
        assert!(!b256.contains("\x1b[38;2;"));
    }

    #[test]
    fn parse_tags_and_level_words() {
        let p = parse_message("\n[fp8-miner][gpu=0 pci=00000000:01:00.0] warning: thing failed");
        assert_eq!(p.leading_newlines, 1);
        assert_eq!(p.tags, vec!["fp8-miner", "gpu=0 pci=00000000:01:00.0"]);
        assert_eq!(p.body, "thing failed");
        let q = parse_message("Fleet summary: uptime=3s");
        assert!(q.tags.is_empty());
        assert_eq!(q.body, "Fleet summary: uptime=3s");
        // `FATAL (Tier-2): x` keeps its qualifier.
        assert_eq!(
            parse_message("[gpu=1] FATAL (Tier-2): x").body,
            "FATAL (Tier-2): x"
        );
    }

    #[test]
    fn plain_record_layout() {
        let line = format_record(
            Mode::Plain,
            Level::Warn,
            "[fp8-miner][gpu=0 pci=00000000:01:00.0] warning: power limit failed",
            "2026-11-27 13:14:42",
        );
        assert_eq!(
            line,
            "2026-11-27 13:14:42 WARN  fabled.gpu0   01:00.0 power limit failed"
        );
        assert!(line.is_ascii());
        let line = format_record(Mode::Plain, Level::Info, "Source: synthetic", "T");
        assert_eq!(line, "T INFO  fabled        Source: synthetic");
        let line = format_record(Mode::Plain, Level::Ok, "[stratum] connected session=1", "T");
        assert_eq!(line, "T  OK   stratum       connected session=1");
    }

    #[test]
    fn pci_only_and_counter_tags() {
        let line = format_record(
            Mode::Plain,
            Level::Warn,
            "[vf-backoff][pci=00000000:41:00.0] warning: failed to persist",
            "T",
        );
        assert_eq!(line, "T WARN  vf-backoff    41:00.0 failed to persist");
        let line = format_record(
            Mode::Plain,
            Level::Info,
            "[fleet u=60s] wall=1.00 TFLOP/s",
            "T",
        );
        assert_eq!(line, "T INFO  fleet         u=60s wall=1.00 TFLOP/s");
    }

    #[test]
    fn color_record_resets() {
        for lvl in [
            Level::Info,
            Level::Ok,
            Level::Warn,
            Level::Error,
            Level::Fatal,
        ] {
            let line = format_record(
                Mode::TrueColor,
                lvl,
                "[watchdog][gpu=2] temp=80C | cap=90%",
                "13:00:00",
            );
            assert!(line.ends_with(RESET), "{lvl:?} must end with a reset");
        }
    }

    #[test]
    fn ansi256_mapping_is_in_range() {
        for c in [
            palette::HOT_PINK,
            palette::NEON_CYAN,
            palette::DIM,
            Rgb(0, 0, 0),
            Rgb(255, 255, 255),
        ] {
            let v = rgb_to_ansi256(c);
            assert!(v >= 16);
        }
        assert_eq!(rgb_to_ansi256(Rgb(255, 0, 0)), 196);
    }
}
