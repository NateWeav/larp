//! Structured control flow for SPIR-V.
//!
//! The lowering's module is a reducible graph of blocks in which every
//! loop has one latch (`Module::single_latches`). SPIR-V wants more: every
//! loop names a merge block, where all its exits arrive, and a continue
//! target; every two-way branch that is not a loop's break or continue
//! names the merge block where its arms meet; constructs nest, and a block
//! merges at most one of them. This module rewrites the graph until it says
//! all that, without moving or copying any of the program's code: control
//! flow keeps the shape the lowering gave it, so what lanes run together
//! (derivatives, helper lanes after a demote, wave operations) is the same.
//!
//! The graph changes only by new blocks put on edges ([`Cfg::redirect`]):
//! edges into a block, or edges to several blocks, go into a new block
//! instead, which goes on to where each came from to (by a selector, a phi
//! that numbers the edge that came, where there are several). The phis of
//! the old targets get their values through phis of the new block. A value
//! whose definition no longer dominates a use after that is the writer's to
//! carry (it keeps such values in variables).
//!
//! Loops first, innermost first: each gets a merge block of its own, into
//! which every edge leaving it goes ([`Cfg::structure_loop`]); an exit of
//! several loops at once leaves one loop at a time, through each merge. A
//! loop header whose branch is not the loop's exit test is split, so that
//! the branch can be a selection of its own. Then each two-way branch,
//! outermost first, gets the block where its arms meet
//! ([`Cfg::structure_selection`]): the immediate post-dominator within the
//! innermost loop, a break or a continue counting as the end of a path.
//! That block must be dominated by the branch and merge nothing else; where
//! it is not, or where an arm leaves for a third place, the edges concerned
//! go into a new block that is.

use std::collections::{HashMap, HashSet};

use super::super::{Module, Op, Term, Ty, V};
use crate::ShaderError;

/// A value a phi of the graph takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Val {
    /// A value of the module.
    Orig(V),
    /// A phi the structurisation made ([`Phi::id`]).
    Syn(u32),
    /// Any value: an edge that does not go where the phi's block goes.
    Undef,
    /// A selector's number.
    Const(u32),
}

/// What a phi of the graph is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PhiKind {
    /// A phi of the module.
    Orig(V),
    /// A phi of the structurisation, carrying a value of type `Ty` of the
    /// module over a new block.
    Forward(Ty),
    /// A selector: the number of the edge a new block was entered by.
    Selector,
}

#[derive(Clone, Debug)]
pub(crate) struct Phi {
    pub kind: PhiKind,
    /// The module type of the phi's value (none for a selector).
    pub ty: Option<Ty>,
    /// The id of a phi the structurisation made (for [`Val::Syn`]).
    pub id: u32,
    pub incoming: Vec<(Val, usize)>,
}

/// What a two-way branch tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Test {
    /// A boolean of the module.
    Value(V),
    /// Whether selector `id` is `k`.
    Selector(u32, u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Exit {
    Br(usize),
    Cond(Test, usize, usize),
    Ret,
    /// A merge block no path reaches.
    Unreachable,
}

impl Exit {
    pub fn succs(&self) -> Vec<usize> {
        match *self {
            Exit::Br(t) => vec![t],
            Exit::Cond(_, t, f) if t == f => vec![t],
            Exit::Cond(_, t, f) => vec![t, f],
            Exit::Ret | Exit::Unreachable => Vec::new(),
        }
    }

    fn retarget(&mut self, from: usize, to: usize) {
        match self {
            Exit::Br(t) if *t == from => *t = to,
            Exit::Cond(_, t, f) => {
                if *t == from {
                    *t = to;
                }
                if *f == from {
                    *f = to;
                }
            }
            _ => {}
        }
    }
}

/// The merge instruction a block ends with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Merge {
    None,
    Selection(usize),
    /// Merge block, continue target.
    Loop(usize, usize),
}

#[derive(Clone, Debug)]
pub(crate) struct Node {
    /// The module's block whose code the node holds; `None` for a block the
    /// structurisation made, which holds only phis and a branch.
    pub block: Option<usize>,
    pub phis: Vec<Phi>,
    pub exit: Exit,
    pub merge: Merge,
}

/// A function's blocks as SPIR-V will have them.
#[derive(Clone, Debug)]
pub(crate) struct Cfg {
    pub nodes: Vec<Node>,
    /// The next id of a phi the structurisation makes.
    pub syn: u32,
}

/// The refusal of a function the structurisation cannot take.
fn refuse(what: &'static str) -> ShaderError {
    ShaderError::Unsupported { offset: 0, what }
}

/// Dominators and orders of a graph.
pub(crate) struct Dom {
    /// Reverse postorder of the nodes reached from the root.
    pub rpo: Vec<usize>,
    /// Position in `rpo`; `usize::MAX` for a node not reached.
    pub order: Vec<usize>,
    /// Immediate dominator (the root its own); `usize::MAX` where not
    /// reached.
    pub idom: Vec<usize>,
    pub preds: Vec<Vec<usize>>,
}

impl Dom {
    /// Dominators of `succs` from `root` (Cooper, Harvey and Kennedy).
    pub fn of(n: usize, root: usize, succs: impl Fn(usize) -> Vec<usize>) -> Dom {
        let mut seen = vec![false; n];
        let mut post = Vec::with_capacity(n);
        let mut stack = vec![(root, succs(root), 0usize)];
        seen[root] = true;
        while let Some((b, s, k)) = stack.last_mut() {
            if let Some(&next) = s.get(*k) {
                *k += 1;
                if !seen[next] {
                    seen[next] = true;
                    let ss = succs(next);
                    stack.push((next, ss, 0));
                }
            } else {
                post.push(*b);
                stack.pop();
            }
        }
        post.reverse();
        let rpo = post;
        let mut order = vec![usize::MAX; n];
        for (i, &b) in rpo.iter().enumerate() {
            order[b] = i;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &rpo {
            for s in succs(b) {
                if !preds[s].contains(&b) {
                    preds[s].push(b);
                }
            }
        }
        let mut idom = vec![usize::MAX; n];
        idom[root] = root;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in rpo.iter().skip(1) {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    new = if new == usize::MAX {
                        p
                    } else {
                        let (mut x, mut y) = (p, new);
                        while x != y {
                            while order[x] > order[y] {
                                x = idom[x];
                            }
                            while order[y] > order[x] {
                                y = idom[y];
                            }
                        }
                        x
                    };
                }
                if new != idom[b] {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        Dom {
            rpo,
            order,
            idom,
            preds,
        }
    }

    pub fn reached(&self, b: usize) -> bool {
        self.order[b] != usize::MAX
    }

    /// Whether `a` dominates `b` (false where either is not reached).
    pub fn dominates(&self, a: usize, mut b: usize) -> bool {
        if !self.reached(a) || !self.reached(b) {
            return false;
        }
        loop {
            if a == b {
                return true;
            }
            let up = self.idom[b];
            if up == b {
                return false;
            }
            b = up;
        }
    }
}

/// A loop made structured.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Loop {
    pub header: usize,
    pub latch: usize,
    pub merge: usize,
}

/// How many times the graph may change per node before the structurisation
/// gives up (each change adds a node and settles at least one branch).
const ROUNDS_PER_NODE: usize = 8;

impl Cfg {
    /// The graph of the module's function. Node 0 is an entry block of the
    /// writer's own (it holds the function's variables, and no branch may
    /// target a function's first block); module block `b` is node `b + 1`.
    pub fn of(m: &Module) -> Cfg {
        let mut nodes = Vec::with_capacity(m.blocks.len() + 1);
        nodes.push(Node {
            block: None,
            phis: Vec::new(),
            exit: Exit::Br(1),
            merge: Merge::None,
        });
        for (index, block) in m.blocks.iter().enumerate() {
            let exit = match block.term {
                Some(Term::Br(t)) => Exit::Br(t + 1),
                Some(Term::CondBr(_, t, f)) if t == f => Exit::Br(t + 1),
                Some(Term::CondBr(c, t, f)) => Exit::Cond(Test::Value(c), t + 1, f + 1),
                Some(Term::Ret) => Exit::Ret,
                // (an unfinished block is no reached block of a finished module)
                None => Exit::Unreachable,
            };
            let phis = block
                .phis
                .iter()
                .map(|&p| {
                    let inst = &m.insts[p as usize];
                    let mut incoming = Vec::new();
                    if let Op::Phi(inc) = &inst.op {
                        for &(v, from) in inc {
                            if !incoming.iter().any(|&(_, f)| f == from + 1) {
                                incoming.push((Val::Orig(v), from + 1));
                            }
                        }
                    }
                    Phi {
                        kind: PhiKind::Orig(V::Inst(p)),
                        ty: Some(inst.ty),
                        id: 0,
                        incoming,
                    }
                })
                .collect();
            nodes.push(Node {
                block: Some(index),
                phis,
                exit,
                merge: Merge::None,
            });
        }
        let mut cfg = Cfg { nodes, syn: 0 };
        // Phis keep only the edges of blocks that are reached and branch here.
        let dom = cfg.dom();
        for b in 0..cfg.nodes.len() {
            let preds = dom.preds[b].clone();
            cfg.nodes[b]
                .phis
                .iter_mut()
                .for_each(|p| p.incoming.retain(|&(_, from)| preds.contains(&from)));
        }
        cfg
    }

    pub fn dom(&self) -> Dom {
        Dom::of(self.nodes.len(), 0, |b| self.nodes[b].exit.succs())
    }

    fn add(&mut self, exit: Exit) -> usize {
        self.nodes.push(Node {
            block: None,
            phis: Vec::new(),
            exit,
            merge: Merge::None,
        });
        self.nodes.len() - 1
    }

    fn phi(
        &mut self,
        at: usize,
        kind: PhiKind,
        ty: Option<Ty>,
        incoming: Vec<(Val, usize)>,
    ) -> u32 {
        let id = self.syn;
        self.syn += 1;
        self.nodes[at].phis.push(Phi {
            kind,
            ty,
            id,
            incoming,
        });
        id
    }

    /// Sends the edges `edges` (from, to) into a new block, which goes on to
    /// where each went; its number is returned. The phis of the old targets
    /// take the values of those edges from phis of the new block (a value
    /// for one edge needs none), and, with several targets, the new block
    /// and a chain of blocks after it pick the target by a selector.
    ///
    /// A block with two edges among `edges` keeps one: the other is split
    /// off by a block of its own first, so that each block enters the new
    /// one by one edge, which is what a phi tells apart.
    pub(crate) fn redirect(&mut self, edges: &[(usize, usize)]) -> usize {
        let mut edges: Vec<(usize, usize)> = edges.to_vec();
        edges.sort_unstable();
        edges.dedup();
        if edges.is_empty() {
            return self.add(Exit::Unreachable);
        }
        let mut sources: Vec<usize> = Vec::new();
        for k in 0..edges.len() {
            let (from, to) = edges[k];
            if sources.contains(&from) {
                let split = self.redirect(&[(from, to)]);
                edges[k] = (split, to);
            } else {
                sources.push(from);
            }
        }
        let mut targets: Vec<usize> = Vec::new();
        for &(_, to) in &edges {
            if !targets.contains(&to) {
                targets.push(to);
            }
        }
        let n = self.add(Exit::Unreachable);
        for &(from, to) in &edges {
            self.nodes[from].exit.retarget(to, n);
        }
        // The block of the chain after `n` that enters each target.
        let mut enter = vec![n; targets.len()];
        if let [t] = targets[..] {
            self.nodes[n].exit = Exit::Br(t);
        } else {
            let incoming = edges
                .iter()
                .map(|&(from, to)| {
                    let k = targets.iter().position(|&t| t == to).unwrap_or(0) as u32;
                    (Val::Const(k), from)
                })
                .collect();
            let sel = self.phi(n, PhiKind::Selector, None, incoming);
            let mut at = n;
            for k in 0..targets.len() - 1 {
                let last = k + 2 == targets.len();
                let rest = if last {
                    targets[k + 1]
                } else {
                    self.add(Exit::Unreachable)
                };
                self.nodes[at].exit = Exit::Cond(Test::Selector(sel, k as u32), targets[k], rest);
                enter[k] = at;
                if last {
                    enter[k + 1] = at;
                }
                at = rest;
            }
        }
        for (k, &t) in targets.iter().enumerate() {
            let here: Vec<usize> = edges.iter().filter(|e| e.1 == t).map(|e| e.0).collect();
            for p in 0..self.nodes[t].phis.len() {
                let phi = self.nodes[t].phis[p].clone();
                let (moved, mut kept): (Vec<(Val, usize)>, Vec<(Val, usize)>) =
                    phi.incoming.iter().partition(|(_, f)| here.contains(f));
                let value = if targets.len() == 1 && edges.len() == 1 {
                    moved.first().map_or(Val::Undef, |m| m.0)
                } else {
                    let kind = match phi.kind {
                        PhiKind::Selector => PhiKind::Selector,
                        _ => PhiKind::Forward(phi.ty.expect("a typed phi")),
                    };
                    let incoming = edges
                        .iter()
                        .map(|&(from, to)| {
                            let v = if to == t {
                                moved
                                    .iter()
                                    .find(|m| m.1 == from)
                                    .map_or(Val::Undef, |m| m.0)
                            } else {
                                Val::Undef
                            };
                            (v, from)
                        })
                        .collect();
                    Val::Syn(self.phi(n, kind, phi.ty, incoming))
                };
                kept.push((value, enter[k]));
                self.nodes[t].phis[p].incoming = kept;
            }
        }
        n
    }

    /// Moves block `b`'s branch into a new block after it, so that `b` ends
    /// in a branch to that block. Returns the new block.
    fn split_exit(&mut self, b: usize) -> usize {
        let exit = self.nodes[b].exit;
        let n = self.add(exit);
        self.nodes[b].exit = Exit::Br(n);
        for s in exit.succs() {
            for phi in &mut self.nodes[s].phis {
                for inc in &mut phi.incoming {
                    if inc.1 == b {
                        inc.1 = n;
                    }
                }
            }
        }
        n
    }

    /// Structures the graph: every loop gets its merge block and continue
    /// target, every two-way branch that needs one its merge block. The
    /// loops, as made.
    pub fn structure(&mut self) -> Result<Vec<Loop>, ShaderError> {
        let limit = ROUNDS_PER_NODE * self.nodes.len() + 64;
        let mut loops: Vec<Loop> = Vec::new();
        // The blocks each loop's merge brought (its merge and the chain of
        // blocks that picks the target after it).
        let mut clusters: Vec<Vec<usize>> = Vec::new();
        let mut rounds = 0;
        loop {
            rounds += 1;
            if rounds > limit {
                return Err(refuse("control flow the structurisation does not settle"));
            }
            let dom = self.dom();
            // Back edges, and that every cycle has a header that dominates it.
            let mut back: Vec<(usize, usize)> = Vec::new();
            for &u in &dom.rpo {
                for s in self.nodes[u].exit.succs() {
                    if dom.order[s] <= dom.order[u] {
                        if !dom.dominates(s, u) {
                            return Err(refuse("irreducible control flow"));
                        }
                        back.push((u, s));
                    }
                }
            }
            // The innermost loop not yet structured: no unstructured header in
            // its body but its own.
            let done: HashSet<usize> = loops.iter().map(|l| l.header).collect();
            let mut headers: Vec<usize> = back.iter().map(|e| e.1).collect();
            headers.sort_unstable();
            headers.dedup();
            let mut next = None;
            for &h in headers.iter().filter(|h| !done.contains(h)) {
                let body = self.natural(&dom, h, &back);
                if headers
                    .iter()
                    .all(|&o| o == h || done.contains(&o) || !body.contains(&o))
                {
                    next = Some((h, body));
                    break;
                }
            }
            let Some((h, _)) = next else { break };
            let latches: Vec<usize> = back.iter().filter(|e| e.1 == h).map(|e| e.0).collect();
            if latches.len() > 1 {
                // One latch for all the back edges, then again from the top.
                let edges: Vec<(usize, usize)> = latches.iter().map(|&u| (u, h)).collect();
                self.redirect(&edges);
                continue;
            }
            let latch = latches[0];
            let before = self.nodes.len();
            let l = self.structure_loop(&dom, h, latch, &back, &loops, &clusters);
            loops.push(l);
            clusters.push((before..self.nodes.len()).collect());
        }
        self.structure_selections(&loops, limit)?;
        Ok(loops)
    }

    /// The natural loop of header `h`: the blocks that reach a back edge
    /// into `h` without passing `h`, and `h`.
    fn natural(&self, dom: &Dom, h: usize, back: &[(usize, usize)]) -> HashSet<usize> {
        let mut body: HashSet<usize> = HashSet::from([h]);
        let mut work: Vec<usize> = back.iter().filter(|e| e.1 == h).map(|e| e.0).collect();
        while let Some(b) = work.pop() {
            if body.insert(b) {
                work.extend(dom.preds[b].iter().copied());
            }
        }
        body
    }

    /// Gives the loop of header `h` and latch `latch` a merge block of its
    /// own, and splits its header where its branch is no exit test.
    fn structure_loop(
        &mut self,
        dom: &Dom,
        h: usize,
        latch: usize,
        back: &[(usize, usize)],
        inner: &[Loop],
        clusters: &[Vec<usize>],
    ) -> Loop {
        let mut body = self.natural(dom, h, back);
        // The merges of the loops inside (and the chains after them) are in
        // this loop too, whatever they reach: an exit of several loops leaves
        // the inner one into its merge, and this one from there.
        for (l, cluster) in inner.iter().zip(clusters) {
            if body.contains(&l.header) {
                body.extend(cluster.iter().copied());
            }
        }
        // A latch that also branches into the loop (a block of an inner
        // loop's merge chain that continues this loop on one selector and
        // goes on picking on another): the back edge gets a latch of its
        // own, which branches to the header alone. (A latch may branch back
        // to the header and out of the loop, nowhere else.)
        let mut latch = latch;
        if let Exit::Cond(_, t, f) = self.nodes[latch].exit
            && (t == h || f == h)
            && t != f
            && body.contains(&if t == h { f } else { t })
        {
            latch = self.redirect(&[(latch, h)]);
            body.insert(latch);
        }
        let mut exits: Vec<(usize, usize)> = Vec::new();
        let mut members: Vec<usize> = body.iter().copied().collect();
        members.sort_unstable();
        for &u in &members {
            for s in self.nodes[u].exit.succs() {
                if !body.contains(&s) {
                    exits.push((u, s));
                }
            }
        }
        let merge = if exits.is_empty() {
            self.add(Exit::Unreachable)
        } else {
            self.redirect(&exits)
        };
        // A header that branches on anything but its exit test gets a block
        // for that branch after it.
        if let Exit::Cond(_, t, f) = self.nodes[h].exit
            && t != merge
            && f != merge
            && h != latch
        {
            self.split_exit(h);
        }
        self.nodes[h].merge = Merge::Loop(merge, latch);
        Loop {
            header: h,
            latch,
            merge,
        }
    }

    /// Gives each two-way branch that needs one its merge block.
    fn structure_selections(&mut self, loops: &[Loop], limit: usize) -> Result<(), ShaderError> {
        let mut settled: HashSet<usize> = HashSet::new();
        let headers: HashSet<usize> = loops.iter().map(|l| l.header).collect();
        let mut rounds = 0;
        'again: loop {
            rounds += 1;
            if rounds > limit {
                return Err(refuse("control flow the structurisation does not settle"));
            }
            let dom = self.dom();
            // Merge blocks and continue targets, and the header of each.
            let mut merges: HashMap<usize, usize> = HashMap::new();
            for (h, n) in self.nodes.iter().enumerate() {
                match n.merge {
                    Merge::Selection(m) => {
                        merges.insert(m, h);
                    }
                    Merge::Loop(m, c) => {
                        merges.insert(m, h);
                        merges.insert(c, h);
                    }
                    Merge::None => {}
                }
            }
            for &b in &dom.rpo {
                if settled.contains(&b) || headers.contains(&b) {
                    continue;
                }
                let Exit::Cond(_, t, f) = self.nodes[b].exit else {
                    continue;
                };
                if t == f {
                    continue;
                }
                let inner = innermost(&dom, loops, b);
                if let Some(l) = inner {
                    if b == l.latch {
                        // The back-edge block: back to the header or out.
                        let ok = [t, f].iter().all(|&x| x == l.header || x == l.merge);
                        if !ok {
                            return Err(refuse("a loop latch that branches into its loop"));
                        }
                        settled.insert(b);
                        continue;
                    }
                    // A break or a continue: no merge.
                    if [t, f].iter().any(|&x| x == l.merge || x == l.latch) {
                        settled.insert(b);
                        continue;
                    }
                }
                if self.structure_selection(&dom, b, inner, &merges, &headers) {
                    settled.insert(b);
                    continue 'again;
                }
                if let Merge::Selection(j) = self.nodes[b].merge {
                    merges.insert(j, b);
                }
                settled.insert(b);
            }
            return Ok(());
        }
    }

    /// Gives branch `b` (inside loop `inner`, if any) its merge block.
    /// Whether the graph changed.
    fn structure_selection(
        &mut self,
        dom: &Dom,
        b: usize,
        inner: Option<Loop>,
        merges: &HashMap<usize, usize>,
        headers: &HashSet<usize>,
    ) -> bool {
        // The region: the innermost loop's construct, or the function.
        let in_region = |x: usize| match inner {
            Some(l) => dom.dominates(l.header, x) && !dom.dominates(l.merge, x) && x != l.merge,
            None => dom.reached(x),
        };
        let exit_of_loop = |x: usize| inner.is_some_and(|l| x == l.merge || x == l.latch);
        // Post-dominators within the region, towards a virtual exit `n`: a
        // break, a continue, a return and a block that never reaches the
        // exit all end there.
        let n = self.nodes.len();
        let succs = |x: usize| -> Vec<usize> {
            if x == n {
                return Vec::new();
            }
            if exit_of_loop(x) {
                return vec![n];
            }
            let mut out = Vec::new();
            for s in self.nodes[x].exit.succs() {
                if in_region(s) {
                    out.push(s);
                } else if !out.contains(&n) {
                    out.push(n);
                }
            }
            if out.is_empty() {
                out.push(n);
            }
            out
        };
        let region: Vec<usize> = dom.rpo.iter().copied().filter(|&x| in_region(x)).collect();
        // Reverse graph from the exit; blocks that never reach it (an endless
        // loop) are given an edge to it.
        let mut rev: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
        for &x in &region {
            for s in succs(x) {
                rev[s].push(x);
            }
        }
        // (from the last block in order back: an endless loop's latch gets
        // the edge, and what leads into the loop reaches the exit through it)
        let mut reaches = vec![false; n + 1];
        let mark = |reaches: &mut Vec<bool>, rev: &Vec<Vec<usize>>, from: usize| {
            let mut work = vec![from];
            reaches[from] = true;
            while let Some(x) = work.pop() {
                for &p in &rev[x] {
                    if !reaches[p] {
                        reaches[p] = true;
                        work.push(p);
                    }
                }
            }
        };
        mark(&mut reaches, &rev, n);
        for &x in region.iter().rev() {
            if !reaches[x] {
                rev[n].push(x);
                mark(&mut reaches, &rev, x);
            }
        }
        let post = Dom::of(n + 1, n, |x| rev[x].clone());
        let j = match post.idom.get(b) {
            Some(&j) if j != usize::MAX && j != n => Some(j),
            _ => None,
        };
        // The construct: what `b` dominates and reaches before `j`, short of
        // the merge blocks of the constructs around it (an arm that goes
        // there leaves through `b`'s merge: a selection's only exits are its
        // merge and its loop's break and continue).
        let mut construct: HashSet<usize> = HashSet::new();
        let mut work = vec![b];
        while let Some(x) = work.pop() {
            for s in self.nodes[x].exit.succs() {
                if Some(s) != j
                    && s != b
                    && !exit_of_loop(s)
                    && merges
                        .get(&s)
                        .is_none_or(|&h| h != b && dom.dominates(b, h))
                    && in_region(s)
                    && dom.dominates(b, s)
                    && construct.insert(s)
                {
                    work.push(s);
                }
            }
        }
        // Where the arms meet before `j` (a block `b` immediately dominates
        // that two ways enter, not counting a loop's own back edge): the
        // arms must meet at the merge, so those blocks and `j` are entered
        // from one new block, which picks which by a selector.
        let mut joins: Vec<usize> = construct
            .iter()
            .copied()
            .filter(|&x| {
                dom.idom[x] == b
                    && dom.preds[x]
                        .iter()
                        .filter(|&&p| !dom.dominates(x, p))
                        .count()
                        >= 2
            })
            .collect();
        joins.sort_unstable();
        if !joins.is_empty() {
            let after = |x: usize| joins.iter().any(|&k| dom.dominates(k, x));
            let mut edges: Vec<(usize, usize)> = Vec::new();
            for &x in construct.iter().chain([b].iter()) {
                if after(x) {
                    continue;
                }
                for s in self.nodes[x].exit.succs() {
                    let inside = construct.contains(&s) && !joins.contains(&s);
                    if !inside && !exit_of_loop(s) && s != b {
                        edges.push((x, s));
                    }
                }
            }
            edges.sort_unstable();
            let m = self.redirect(&edges);
            self.nodes[b].merge = Merge::Selection(m);
            return true;
        }
        let mut into_j: Vec<(usize, usize)> = Vec::new();
        let mut bad: Vec<(usize, usize)> = Vec::new();
        for &x in construct.iter().chain([b].iter()) {
            for s in self.nodes[x].exit.succs() {
                if construct.contains(&s) || exit_of_loop(s) {
                    continue;
                }
                if Some(s) == j {
                    into_j.push((x, s));
                } else if s != b {
                    bad.push((x, s));
                }
            }
        }
        let j_fits = j.is_some_and(|j| {
            dom.dominates(b, j) && j != b && !merges.contains_key(&j) && !headers.contains(&j)
        });
        if bad.is_empty() {
            match j {
                Some(j) if j_fits => {
                    self.nodes[b].merge = Merge::Selection(j);
                    return false;
                }
                Some(_) => {
                    let m = self.redirect(&into_j);
                    self.nodes[b].merge = Merge::Selection(m);
                    return true;
                }
                None => {
                    let m = self.add(Exit::Unreachable);
                    self.nodes[b].merge = Merge::Selection(m);
                    return true;
                }
            }
        }
        let mut edges = bad;
        edges.extend(into_j);
        let m = self.redirect(&edges);
        self.nodes[b].merge = Merge::Selection(m);
        true
    }
}

/// The innermost of `loops` whose construct holds `b`.
fn innermost(dom: &Dom, loops: &[Loop], b: usize) -> Option<Loop> {
    loops
        .iter()
        .filter(|l| dom.dominates(l.header, b) && !dom.dominates(l.merge, b) && b != l.merge)
        .max_by_key(|l| dom.order[l.header])
        .copied()
}
