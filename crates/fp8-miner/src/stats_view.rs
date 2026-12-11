//! Periodic console statistics table: a Fabled header bar, one row per GPU, a fleet total,
//! rolling hashrate averages and share counters. Pure formatting over plain data so it can be
//! unit-tested without a GPU; `telemetry::stats_view` builds the input from a live snapshot.

use std::collections::VecDeque;

use crate::ui::{self, BOLD, Mode, RESET, Rgb, palette};

/// One GPU row of the table.
#[derive(Clone, Debug, Default)]
pub struct GpuRow {
    pub id: i32,
    pub name: String,
    pub th_s: f64,
    pub power_w: Option<f64>,
    pub eff_th_w: Option<f64>,
    pub fan_pct: Option<u32>,
    pub temp_c: Option<f64>,
    pub core_mhz: Option<u32>,
    pub mem_mhz: Option<u32>,
    pub accepted: u64,
    pub rejected: u64,
    pub status: String,
}

/// Everything the table shows.
#[derive(Clone, Debug, Default)]
pub struct StatsView {
    pub version: String,
    pub uptime_s: u64,
    pub gpus: Vec<GpuRow>,
    pub total_th_s: f64,
    pub total_power_w: Option<f64>,
    pub total_eff_th_w: Option<f64>,
    pub accepted: u64,
    pub rejected: u64,
    pub stale: u64,
    /// `(label, average TH/s)` rows, e.g. `("1 min", Some(672.1))`.
    pub averages: Vec<(&'static str, Option<f64>)>,
}

/// Rolling fleet hashrate samples (keyed by miner uptime) for the 1 min / 15 min / 1 hr rows.
#[derive(Default)]
pub struct HashrateHistory {
    samples: VecDeque<(u64, f64)>,
}

impl HashrateHistory {
    const KEEP_SECS: u64 = 3600;

    pub fn push(&mut self, uptime_s: u64, th_s: f64) {
        self.samples.push_back((uptime_s, th_s));
        while let Some(&(t, _)) = self.samples.front() {
            if uptime_s.saturating_sub(t) > Self::KEEP_SECS {
                self.samples.pop_front();
            } else {
                break;
            }
        }
    }

    /// Mean of the samples inside the last `window_s` seconds (`None` before the first sample).
    pub fn average(&self, window_s: u64) -> Option<f64> {
        let now = self.samples.back()?.0;
        let (sum, n) = self
            .samples
            .iter()
            .filter(|(t, _)| now.saturating_sub(*t) < window_s)
            .fold((0.0, 0usize), |(s, n), (_, v)| (s + v, n + 1));
        (n > 0).then(|| sum / n as f64)
    }

    pub fn standard_rows(&self) -> Vec<(&'static str, Option<f64>)> {
        vec![
            ("1 min", self.average(60)),
            ("15 min", self.average(15 * 60)),
            ("1 hr", self.average(3600)),
        ]
    }
}

/// `NVIDIA GeForce RTX 5090` -> `RTX 5090`.
pub fn short_gpu_name(name: &str) -> String {
    let mut s = name.trim();
    for prefix in ["NVIDIA ", "GeForce "] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest;
        }
    }
    s.to_string()
}

fn format_uptime_long(secs: u64) -> String {
    format!(
        "{}d {:02}:{:02}:{:02}",
        secs / 86_400,
        secs / 3600 % 24,
        secs / 60 % 60,
        secs % 60
    )
}

const WIDTH: usize = 104;

#[derive(Clone, Copy)]
enum Align {
    Left,
    Right,
}

struct Col {
    title: &'static str,
    width: usize,
    align: Align,
}

const COLS: [Col; 12] = [
    Col {
        title: "ID",
        width: 5,
        align: Align::Left,
    },
    Col {
        title: "Name",
        width: 18,
        align: Align::Left,
    },
    Col {
        title: "Hashrate",
        width: 13,
        align: Align::Right,
    },
    Col {
        title: "Power",
        width: 9,
        align: Align::Right,
    },
    Col {
        title: "Eff",
        width: 8,
        align: Align::Right,
    },
    Col {
        title: "Fan",
        width: 6,
        align: Align::Right,
    },
    Col {
        title: "Temp",
        width: 6,
        align: Align::Right,
    },
    Col {
        title: "CClk",
        width: 7,
        align: Align::Right,
    },
    Col {
        title: "MClk",
        width: 7,
        align: Align::Right,
    },
    Col {
        title: "A",
        width: 7,
        align: Align::Right,
    },
    Col {
        title: "R",
        width: 5,
        align: Align::Right,
    },
    Col {
        title: "Status",
        width: 13,
        align: Align::Left,
    },
];

fn pad(text: &str, width: usize, align: Align) -> String {
    let len = text.chars().count();
    let text: String = if len > width {
        text.chars().take(width).collect()
    } else {
        text.to_string()
    };
    let fill = " ".repeat(width.saturating_sub(text.chars().count()));
    match align {
        Align::Left => format!("{text}{fill}"),
        Align::Right => format!("{fill}{text}"),
    }
}

/// A styled cell: padding is computed on the plain text, colour wraps the padded text.
struct Cell {
    text: String,
    color: Option<Rgb>,
    bold: bool,
}

impl Cell {
    fn plain(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            color: None,
            bold: false,
        }
    }
    fn colored(text: impl Into<String>, c: Rgb) -> Self {
        Self {
            text: text.into(),
            color: Some(c),
            bold: false,
        }
    }
    fn strong(text: impl Into<String>, c: Rgb) -> Self {
        Self {
            text: text.into(),
            color: Some(c),
            bold: true,
        }
    }
}

fn render_row(mode: Mode, cells: &[Cell], default: Rgb) -> String {
    let mut out = String::new();
    for (i, (cell, col)) in cells.iter().zip(COLS.iter()).enumerate() {
        // Two-space gutter before the trailing Status column.
        if i == COLS.len() - 1 {
            out.push_str("  ");
        }
        let padded = pad(&cell.text, col.width, col.align);
        if mode.is_color() {
            if cell.bold {
                out.push_str(BOLD);
            }
            out.push_str(&ui::paint(mode, cell.color.unwrap_or(default), &padded));
        } else {
            out.push_str(&padded);
        }
    }
    out.trim_end().to_string()
}

fn rule(mode: Mode, heavy: bool) -> String {
    if !mode.is_color() {
        return (if heavy { "=" } else { "-" }).repeat(WIDTH);
    }
    let ch = if heavy { "━" } else { "─" };
    if heavy {
        let mut s = String::new();
        for i in 0..WIDTH {
            let t = i as f32 / (WIDTH - 1) as f32;
            s.push_str(&ui::fg(
                mode,
                ui::gradient(
                    &[palette::PURPLE, palette::HOT_PINK, palette::SUN_ORANGE],
                    t,
                ),
            ));
            s.push_str(ch);
        }
        s.push_str(RESET);
        s
    } else {
        ui::paint(mode, palette::DEEP_VIOLET, &ch.repeat(WIDTH))
    }
}

/// `━━━━━┫ F A B L E D  v0.1.0 ┣━━━━━━━━  uptime 0d 01:02:05 ━━`
fn header_bar(mode: Mode, version: &str, uptime_s: u64) -> String {
    let word = "F A B L E D";
    let ver = format!("v{version}");
    let up = format!("uptime {}", format_uptime_long(uptime_s));
    let (fill, open, close) = if mode.is_color() {
        ('━', "┫ ", " ┣")
    } else {
        ('=', "[ ", " ]")
    };
    let title_len = open.chars().count() + word.len() + 2 + ver.len() + close.chars().count();
    let up_seg = format!(" {up} ");
    let left = (WIDTH.saturating_sub(title_len)) / 2;
    let right_fill = WIDTH.saturating_sub(left + title_len + up_seg.len() + 2);
    if !mode.is_color() {
        return format!(
            "{}{open}{word}  {ver}{close}{}{up_seg}{}",
            fill.to_string().repeat(left),
            fill.to_string().repeat(right_fill),
            fill.to_string().repeat(2)
        );
    }
    let bar = |n: usize, t0: f32, t1: f32| -> String {
        let mut s = String::new();
        for i in 0..n {
            let t = t0 + (t1 - t0) * (i as f32 / n.max(1) as f32);
            s.push_str(&ui::fg(
                mode,
                ui::gradient(
                    &[palette::PURPLE, palette::HOT_PINK, palette::SUN_ORANGE],
                    t,
                ),
            ));
            s.push(fill);
        }
        s
    };
    let mut s = String::new();
    s.push_str(&bar(left, 0.0, 0.45));
    s.push_str(&ui::paint(mode, palette::HOT_PINK, open));
    s.push_str(BOLD);
    let letters: Vec<char> = word.chars().collect();
    for (i, ch) in letters.iter().enumerate() {
        let t = i as f32 / (letters.len() - 1) as f32;
        s.push_str(&ui::fg(
            mode,
            ui::gradient(
                &[
                    palette::SUN_YELLOW,
                    palette::SUN_ORANGE,
                    palette::HOT_PINK,
                    palette::MAGENTA,
                ],
                t,
            ),
        ));
        s.push(*ch);
    }
    s.push_str(RESET);
    s.push_str("  ");
    s.push_str(&ui::paint(mode, palette::LAVENDER, &ver));
    s.push_str(&ui::paint(mode, palette::HOT_PINK, close));
    s.push_str(&bar(right_fill, 0.55, 0.9));
    s.push_str(&ui::paint(mode, palette::TEXT, &up_seg));
    s.push_str(&bar(2, 0.9, 1.0));
    s.push_str(RESET);
    s
}

fn temp_color(t: f64) -> Rgb {
    if t < 70.0 {
        palette::MINT
    } else if t < 80.0 {
        palette::AMBER
    } else {
        palette::NEON_RED
    }
}

fn status_color(status: &str) -> Rgb {
    match status {
        "mining" => palette::MINT,
        "faulted" | "fatal_error" | "sdc_fault" => palette::NEON_RED,
        _ => palette::AMBER,
    }
}

fn opt<T>(v: Option<T>, f: impl Fn(T) -> String) -> String {
    v.map(f).unwrap_or_else(|| "-".into())
}

/// Render the whole statistics block (trailing newline included).
pub fn render(mode: Mode, v: &StatsView) -> String {
    let mut lines: Vec<String> = Vec::new();
    lines.push(header_bar(mode, &v.version, v.uptime_s));

    let head: Vec<Cell> = COLS
        .iter()
        .map(|c| Cell::strong(c.title, palette::LAVENDER))
        .collect();
    lines.push(render_row(mode, &head, palette::LAVENDER));
    lines.push(rule(mode, false));

    for g in &v.gpus {
        let cells = vec![
            Cell::strong(format!("#{}", g.id), palette::HOT_PINK),
            Cell::strong(&g.name, palette::NEON_CYAN),
            Cell::strong(format!("{:.2} TH/s", g.th_s), palette::TEXT),
            Cell::plain(opt(g.power_w, |p| format!("{p:.1}W"))),
            Cell::plain(opt(g.eff_th_w, |e| format!("{e:.3}"))),
            Cell::plain(opt(g.fan_pct, |f| format!("{f}%"))),
            match g.temp_c {
                Some(t) => Cell::strong(format!("{t:.0}C"), temp_color(t)),
                None => Cell::plain("-"),
            },
            Cell::plain(opt(g.core_mhz, |c| c.to_string())),
            Cell::plain(opt(g.mem_mhz, |m| m.to_string())),
            Cell::strong(g.accepted.to_string(), palette::MINT),
            if g.rejected > 0 {
                Cell::strong(g.rejected.to_string(), palette::NEON_RED)
            } else {
                Cell::colored("0", palette::DIM)
            },
            Cell::colored(&g.status, status_color(&g.status)),
        ];
        lines.push(render_row(mode, &cells, palette::TEXT));
    }
    lines.push(rule(mode, false));

    let total = vec![
        Cell::plain(""),
        Cell::strong("Total", palette::SUN_ORANGE),
        Cell::strong(format!("{:.2} TH/s", v.total_th_s), palette::SUN_ORANGE),
        Cell::strong(
            opt(v.total_power_w, |p| format!("{p:.1}W")),
            palette::SUN_ORANGE,
        ),
        Cell::strong(
            opt(v.total_eff_th_w, |e| format!("{e:.3}")),
            palette::SUN_ORANGE,
        ),
        Cell::plain(""),
        Cell::plain(""),
        Cell::plain(""),
        Cell::plain(""),
        Cell::strong(v.accepted.to_string(), palette::MINT),
        if v.rejected > 0 {
            Cell::strong(v.rejected.to_string(), palette::NEON_RED)
        } else {
            Cell::colored("0", palette::DIM)
        },
        Cell::plain(""),
    ];
    lines.push(render_row(mode, &total, palette::TEXT));
    lines.push(rule(mode, false));

    // Rolling averages on the left, share counters on the right.
    let submitted = v.accepted + v.rejected;
    let acc_pct = if submitted > 0 {
        v.accepted as f64 * 100.0 / submitted as f64
    } else {
        100.0
    };
    let shares: [(&str, String, Rgb); 3] = [
        (
            "Accepted",
            format!("{} ({acc_pct:.2}%)", v.accepted),
            palette::MINT,
        ),
        (
            "Rejected",
            v.rejected.to_string(),
            if v.rejected > 0 {
                palette::NEON_RED
            } else {
                palette::DIM
            },
        ),
        (
            "Stale",
            v.stale.to_string(),
            if v.stale > 0 {
                palette::AMBER
            } else {
                palette::DIM
            },
        ),
    ];
    let rows = v.averages.len().max(shares.len());
    for i in 0..rows {
        let (label, value) = match v.averages.get(i) {
            Some((l, val)) => (*l, opt(*val, |x| format!("{x:.2} TH/s"))),
            None => ("", String::new()),
        };
        let left_label = pad(label, 18, Align::Left);
        let left_value = pad(&value, 13, Align::Right);
        let (sl, sv, sc) = shares
            .get(i)
            .map(|(l, v, c)| (*l, v.clone(), *c))
            .unwrap_or(("", String::new(), palette::DIM));
        let share_label = pad(sl, 10, Align::Left);
        let share_value = pad(&sv, 18, Align::Right);
        let gap = " ".repeat(WIDTH.saturating_sub(5 + 18 + 13 + 10 + 18));
        if mode.is_color() {
            let mut l = String::from("     ");
            l.push_str(&ui::paint(mode, palette::LAVENDER, &left_label));
            l.push_str(BOLD);
            l.push_str(&ui::paint(mode, palette::NEON_CYAN, &left_value));
            l.push_str(&gap);
            l.push_str(&ui::paint(mode, palette::LAVENDER, &share_label));
            l.push_str(BOLD);
            l.push_str(&ui::paint(mode, sc, &share_value));
            lines.push(l);
        } else {
            lines.push(format!(
                "     {left_label}{left_value}{gap}{share_label}{share_value}"
            ));
        }
        if let Some(last) = lines.last_mut() {
            *last = last.trim_end().to_string();
        }
    }
    lines.push(rule(mode, true));

    let mut out = lines.join("\n");
    out.push('\n');
    out
}

/// Print the table to stdout in one locked write.
pub fn print(v: &StatsView) {
    use std::io::Write;
    // Leading blank line separates the table from the log lines above it.
    let s = format!("\n{}", render(ui::stdout_mode(), v));
    let mut o = std::io::stdout().lock();
    let _ = o.write_all(s.as_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> StatsView {
        StatsView {
            version: "0.1.0".into(),
            uptime_s: 3725,
            gpus: vec![GpuRow {
                id: 0,
                name: short_gpu_name("NVIDIA GeForce RTX 5090"),
                th_s: 365.89,
                power_w: Some(555.4),
                eff_th_w: Some(0.659),
                fan_pct: Some(62),
                temp_c: Some(53.0),
                core_mhz: Some(2294),
                mem_mhz: Some(14001),
                accepted: 14,
                rejected: 0,
                status: "mining".into(),
            }],
            total_th_s: 365.89,
            total_power_w: Some(555.4),
            total_eff_th_w: Some(0.659),
            accepted: 14,
            rejected: 0,
            stale: 1,
            averages: vec![
                ("1 min", Some(366.0)),
                ("15 min", Some(365.5)),
                ("1 hr", None),
            ],
        }
    }

    #[test]
    fn plain_table_is_ascii_and_aligned() {
        let s = render(Mode::Plain, &sample());
        assert!(s.is_ascii());
        assert!(!s.contains('\x1b'));
        let lines: Vec<&str> = s.lines().collect();
        assert!(lines[0].contains("[ F A B L E D  v0.1.0 ]"), "{}", lines[0]);
        assert!(lines[0].contains("uptime 0d 01:02:05"));
        assert_eq!(lines[0].len(), WIDTH);
        assert!(lines.iter().all(|l| l.len() <= WIDTH), "{s}");
        let row = lines.iter().find(|l| l.starts_with("#0")).unwrap();
        assert!(row.contains("RTX 5090"));
        assert!(row.contains("365.89 TH/s"));
        assert!(row.contains("555.4W"));
        assert!(row.contains("53C"));
        assert!(row.contains("62%"));
        assert!(row.ends_with("mining"));
        // Header and row columns line up: "Hashrate" ends where "TH/s" ends.
        let head = lines[1];
        assert_eq!(
            head.find("Hashrate").unwrap() + 8,
            row.find(" TH/s").unwrap() + 5
        );
        let acc = lines.iter().find(|l| l.contains("Accepted")).unwrap();
        assert!(acc.ends_with("Accepted        14 (100.00%)"), "{acc}");
        assert_eq!(acc.len(), WIDTH);
        let hr = lines.iter().find(|l| l.starts_with("     1 hr")).unwrap();
        assert_eq!(hr[5 + 18..5 + 18 + 13].trim(), "-");
    }

    #[test]
    fn color_table_resets_every_line() {
        let s = render(Mode::TrueColor, &sample());
        for l in s.lines() {
            assert!(l.ends_with(RESET), "line without reset: {l:?}");
        }
    }

    #[test]
    fn history_averages_by_window() {
        let mut h = HashrateHistory::default();
        assert_eq!(h.average(60), None);
        for t in 0..=200u64 {
            h.push(t * 30, if t < 190 { 100.0 } else { 200.0 });
        }
        // Last 60 s holds the samples at t=5970 and t=6000 (both 200).
        assert_eq!(h.average(60), Some(200.0));
        assert!(h.average(3600).unwrap() < 200.0);
        // Samples older than one hour are dropped.
        assert_eq!(
            h.samples.front().unwrap().0,
            6000 - HashrateHistory::KEEP_SECS
        );
        assert_eq!(short_gpu_name("NVIDIA GeForce RTX 5070 Ti"), "RTX 5070 Ti");
    }
}
