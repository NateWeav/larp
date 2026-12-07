//! Programs for the tests: nested ifs, loops, breaks out of one or several
//! loops, continues and returns, made as a front end would make them. Every
//! loop has one latch (continues go there), a value is carried by phis
//! where blocks meet, and a value made in a loop is used after it without
//! one where the loop's exit has one predecessor.

use super::super::{Bin, Term, V, pred};
use super::tests::{compute, load, store, thread};
use crate::emit::shader::Shader;

#[derive(Clone, Debug)]
pub(crate) enum Stmt {
    /// The running value is mixed with a constant and stored.
    Work(u32),
    If(Vec<Stmt>, Vec<Stmt>),
    /// A loop; `true`: its latch also tests whether to go round again.
    Loop(Vec<Stmt>, bool),
    /// Leaves this many loops more than the innermost.
    Break(usize),
    /// Goes round again the loop this many loops out from the innermost
    /// (leaving those inside it).
    Continue(usize),
    Return,
}

/// A small deterministic generator (xorshift).
pub(crate) struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// A random program of `depth` levels of nesting at most, inside `loops`
/// loops.
pub(crate) fn random(rng: &mut Rng, depth: u32, loops: usize) -> Vec<Stmt> {
    let n = 1 + rng.below(4);
    let mut out = Vec::new();
    for _ in 0..n {
        let pick = rng.below(if depth == 0 { 3 } else { 10 });
        out.push(match pick {
            0..=2 => Stmt::Work(rng.below(1000) as u32),
            3..=5 => Stmt::If(random(rng, depth - 1, loops), random(rng, depth - 1, loops)),
            6 | 7 => Stmt::Loop(random(rng, depth - 1, loops + 1), rng.below(2) == 0),
            8 if loops > 0 => match rng.below(3) {
                0 => Stmt::Continue(rng.below(loops as u64) as usize),
                _ => Stmt::Break(rng.below(loops as u64) as usize),
            },
            _ if rng.below(4) == 0 => Stmt::Return,
            _ => Stmt::Work(rng.below(1000) as u32),
        });
    }
    out
}

struct Ctx {
    /// Per block: its predecessors, its value at its end, and its value at
    /// its start (a phi where it has several predecessors).
    preds: Vec<Vec<usize>>,
    end: Vec<Option<V>>,
    start: Vec<Option<V>>,
    /// (latch, exit) of the loops around.
    loops: Vec<(usize, usize)>,
    thread: V,
}

impl Ctx {
    fn block(&mut self, s: &mut Shader) -> usize {
        let b = s.m.new_block();
        self.preds.resize(b + 1, Vec::new());
        self.end.resize(b + 1, None);
        self.start.resize(b + 1, None);
        b
    }

    /// Ends `from` (whose value is `v`) with `term`, an edge to each of
    /// `to`.
    fn end_with(&mut self, s: &mut Shader, from: usize, v: V, term: Term, to: &[usize]) {
        s.m.terminate(from, term);
        self.end[from] = Some(v);
        for &t in to {
            self.preds[t].push(from);
        }
    }

    /// The value at the start of `b`: a phi, filled once the program is
    /// made.
    fn phi(&mut self, s: &mut Shader, b: usize) -> V {
        if let Some(v) = self.start[b] {
            return v;
        }
        let v = s.m.phi(b, s.t.i32);
        self.start[b] = Some(v);
        v
    }
}

/// Lowers `stmts` from block `cur` (value `v`); the block and value it
/// falls through with, if it does.
fn lower(
    s: &mut Shader,
    cx: &mut Ctx,
    stmts: &[Stmt],
    mut cur: usize,
    mut v: V,
) -> Option<(usize, V)> {
    for st in stmts {
        match st {
            Stmt::Work(k) => {
                let (three, k) = (s.m.i32(3), s.m.i32(*k));
                let m = s.m.bin(cur, Bin::Mul, v, three);
                v = s.m.bin(cur, Bin::Add, m, k);
                let t = cx.thread;
                store(s, cur, t, v);
            }
            Stmt::If(a, b) => {
                let one = s.m.i32(1);
                let bit = s.m.bin(cur, Bin::And, v, one);
                let zero = s.m.i32(0);
                let c = s.m.cmp(cur, pred::NE, bit, zero);
                let (ta, tb) = (cx.block(s), cx.block(s));
                cx.end_with(s, cur, v, Term::CondBr(c, ta, tb), &[ta, tb]);
                let ra = lower(s, cx, a, ta, v);
                let rb = lower(s, cx, b, tb, v);
                let ends: Vec<(usize, V)> = ra.into_iter().chain(rb).collect();
                if ends.is_empty() {
                    return None;
                }
                let j = cx.block(s);
                for &(e, ev) in &ends {
                    cx.end_with(s, e, ev, Term::Br(j), &[j]);
                }
                cur = j;
                // (one way in: its value as it is, no phi)
                v = if let [(_, ev)] = ends[..] {
                    ev
                } else {
                    cx.phi(s, j)
                };
            }
            Stmt::Loop(body, test) => {
                let (h, latch, exit) = (cx.block(s), cx.block(s), cx.block(s));
                cx.end_with(s, cur, v, Term::Br(h), &[h]);
                let hv = cx.phi(s, h);
                cx.loops.push((latch, exit));
                let r = lower(s, cx, body, h, hv);
                cx.loops.pop();
                if let Some((e, ev)) = r {
                    cx.end_with(s, e, ev, Term::Br(latch), &[latch]);
                }
                let lv = cx.phi(s, latch);
                if *test {
                    let k = s.m.i32(7);
                    let c = s.m.cmp(latch, pred::IULT, lv, k);
                    cx.end_with(s, latch, lv, Term::CondBr(c, h, exit), &[h, exit]);
                } else {
                    cx.end_with(s, latch, lv, Term::Br(h), &[h]);
                }
                cur = exit;
                v = cx.phi(s, exit);
            }
            Stmt::Break(n) => {
                let (_, exit) = cx.loops[cx.loops.len() - 1 - n];
                cx.end_with(s, cur, v, Term::Br(exit), &[exit]);
                return None;
            }
            Stmt::Continue(n) => {
                let (latch, _) = cx.loops[cx.loops.len() - 1 - n];
                cx.end_with(s, cur, v, Term::Br(latch), &[latch]);
                return None;
            }
            Stmt::Return => {
                s.m.terminate(cur, Term::Ret);
                return None;
            }
        }
    }
    Some((cur, v))
}

/// `stmts` as a compute shader: the running value starts as the thread's
/// dword of root view 0, and every step stores it to the thread's dword of
/// root view 1.
pub(crate) fn build(stmts: &[Stmt]) -> Shader {
    let mut s = compute();
    let b = s.entry;
    let t = thread(&mut s);
    let mut cx = Ctx {
        preds: vec![Vec::new()],
        end: vec![None],
        start: vec![None],
        loops: Vec::new(),
        thread: t,
    };
    let v0 = load(&mut s, b, t);
    if let Some((e, ev)) = lower(&mut s, &mut cx, stmts, b, v0) {
        let t = cx.thread;
        store(&mut s, e, t, ev);
        s.m.terminate(e, Term::Ret);
    }
    for blk in 0..cx.preds.len() {
        if s.m.term(blk).is_none() {
            s.m.terminate(blk, Term::Ret);
        }
    }
    // (a phi takes values only over the edges of blocks that are reached, as
    // the lowering's do)
    let mut reached = vec![false; cx.preds.len()];
    let mut work = vec![b];
    while let Some(x) = work.pop() {
        if std::mem::replace(&mut reached[x], true) {
            continue;
        }
        match s.m.term(x) {
            Some(Term::Br(t)) => work.push(t),
            Some(Term::CondBr(_, t, f)) => work.extend([t, f]),
            _ => {}
        }
    }
    for blk in 0..cx.preds.len() {
        if let Some(v) = cx.start[blk] {
            let mut incoming: Vec<(V, usize)> = Vec::new();
            for &p in &cx.preds[blk] {
                if reached[p] && !incoming.iter().any(|x| x.1 == p) {
                    let pv = cx.end[p].unwrap_or_else(|| s.m.i32(0));
                    incoming.push((pv, p));
                }
            }
            s.m.set_phi(v, incoming);
        }
    }
    s
}

/// How a run of statements ends.
enum Flow {
    Normal,
    /// Out of this many loops more than the innermost.
    Break(usize),
    /// Round again, this many loops out.
    Continue(usize),
    Return,
}

/// `stmts` run for one thread from value `v` on the CPU, as the module
/// runs: the last value stored, or `None` where a loop goes round more than
/// `budget` times in all.
pub(crate) fn evaluate(stmts: &[Stmt], v: u32, budget: u32) -> Option<u32> {
    fn run(stmts: &[Stmt], v: &mut u32, out: &mut u32, budget: &mut u32) -> Option<Flow> {
        for st in stmts {
            match st {
                Stmt::Work(k) => {
                    *v = v.wrapping_mul(3).wrapping_add(*k);
                    *out = *v;
                }
                Stmt::If(a, b) => {
                    let arm = if *v & 1 != 0 { a } else { b };
                    match run(arm, v, out, budget)? {
                        Flow::Normal => {}
                        f => return Some(f),
                    }
                }
                Stmt::Loop(body, test) => loop {
                    *budget = budget.checked_sub(1)?;
                    match run(body, v, out, budget)? {
                        Flow::Normal | Flow::Continue(0) => {}
                        Flow::Continue(n) => return Some(Flow::Continue(n - 1)),
                        Flow::Break(0) => break,
                        Flow::Break(n) => return Some(Flow::Break(n - 1)),
                        Flow::Return => return Some(Flow::Return),
                    }
                    if *test && *v >= 7 {
                        break;
                    }
                },
                Stmt::Break(n) => return Some(Flow::Break(*n)),
                Stmt::Continue(n) => return Some(Flow::Continue(*n)),
                Stmt::Return => return Some(Flow::Return),
            }
        }
        Some(Flow::Normal)
    }
    let (mut v, mut out, mut budget) = (v, 0, budget);
    match run(stmts, &mut v, &mut out, &mut budget)? {
        Flow::Return => Some(out),
        _ => Some(v),
    }
}
