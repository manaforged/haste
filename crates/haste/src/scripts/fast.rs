//! Direct parallel execution and DAG queue for already-cached build script executables.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Result;
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};

use crate::graph::{Targets, Workspace, store};
use crate::image::Script;

use super::{Failure, Outcome, Ran, ScriptDag, Start, binary};

pub(super) struct WaveQueue {
    ready: VecDeque<usize>,
    waiting: Vec<usize>,
    wave_links_rem: HashMap<usize, usize>,
    active_build_rem: HashMap<usize, usize>,
}

impl WaveQueue {
    pub(super) fn new(dag: &ScriptDag, units: &[usize]) -> Self {
        let unit_set: HashSet<usize> = units.iter().copied().collect();
        let mut ready = VecDeque::new();
        let mut waiting = Vec::new();
        let mut wave_links_rem = HashMap::default();
        let mut active_build_rem = HashMap::default();
        for &unit in units {
            let lrem = dag.links_rem[unit];
            let brem = dag.build_deps[unit]
                .iter()
                .filter(|dep| unit_set.contains(dep))
                .count();
            wave_links_rem.insert(unit, lrem);
            active_build_rem.insert(unit, brem);
            if lrem == 0 && brem == 0 {
                ready.push_back(unit);
            } else {
                waiting.push(unit);
            }
        }
        Self {
            ready,
            waiting,
            wave_links_rem,
            active_build_rem,
        }
    }

    pub(super) fn has_pending(&self) -> bool {
        !self.ready.is_empty() || !self.waiting.is_empty()
    }

    pub(super) fn pop_ready(&mut self, running_empty: bool) -> Option<usize> {
        self.ready.pop_front().or_else(|| {
            running_empty
                .then(|| (!self.waiting.is_empty()).then(|| self.waiting.remove(0)))
                .flatten()
        })
    }

    pub(super) fn complete(&mut self, dag: &ScriptDag, unit: usize) {
        for &user in &dag.links_users[unit] {
            if let Some(rem) = self.wave_links_rem.get_mut(&user) {
                *rem = rem.saturating_sub(1);
                self.try_wake(user);
            }
        }
        for &user in &dag.build_users[unit] {
            if let Some(rem) = self.active_build_rem.get_mut(&user) {
                *rem = rem.saturating_sub(1);
                self.try_wake(user);
            }
        }
    }

    fn try_wake(&mut self, user: usize) {
        if self.wave_links_rem.get(&user).copied() == Some(0)
            && self.active_build_rem.get(&user).copied() == Some(0)
            && let Some(pos) = self.waiting.iter().position(|&u| u == user)
        {
            self.waiting.swap_remove(pos);
            self.ready.push_back(user);
        }
    }
}

pub(super) fn run_executables(
    workspace: &Workspace,
    targets: &Targets,
    dag: &ScriptDag,
    units: &[usize],
    executables: &HashMap<usize, PathBuf>,
    locks: &mut HashMap<usize, store::Lock>,
    ran: &mut Ran,
) -> Result<Outcome> {
    let client_env = crate::client_env();
    let mut queue = WaveQueue::new(dag, units);
    let mut outcome = Outcome::new();
    let max_jobs = crate::jobs().max(1);

    while queue.has_pending() {
        let mut batch: Vec<(usize, PathBuf, Script)> = Vec::new();
        while batch.len() < max_jobs {
            let Some(unit) = queue.pop_ready(batch.is_empty()) else {
                break;
            };
            let Some(exe) = executables.get(&unit) else {
                locks.remove(&unit);
                queue.complete(dag, unit);
                outcome.push((
                    unit,
                    Err(Failure::from("missing script executable".to_owned())),
                ));
                continue;
            };
            let start = Start::Executable(exe.clone());
            match job(workspace, targets, unit, &start, ran) {
                Ok(script) => batch.push((unit, exe.clone(), script)),
                Err(failure) => {
                    locks.remove(&unit);
                    queue.complete(dag, unit);
                    outcome.push((unit, Err(failure)));
                }
            }
        }
        if batch.is_empty() {
            continue;
        }
        let client_ref = client_env.as_deref();
        let results: Vec<(usize, Script, Result<(i32, Vec<u8>), String>)> = if batch.len() == 1 {
            batch
                .into_iter()
                .map(|(unit, exe, script)| {
                    let res = binary::exec_capture(&exe, &script, client_ref);
                    (unit, script, res)
                })
                .collect()
        } else {
            crate::sync::scope(|scope| {
                let handles: Vec<_> = batch
                    .into_iter()
                    .map(|(unit, exe, script)| {
                        scope.spawn(move || {
                            let res = binary::exec_capture(&exe, &script, client_ref);
                            (unit, script, res)
                        })
                    })
                    .collect();
                let mut out = Vec::with_capacity(handles.len());
                for handle in handles {
                    match handle.join() {
                        Ok(item) => out.push(item),
                        Err(payload) => std::panic::resume_unwind(payload),
                    }
                }
                out
            })
        };

        for (unit, script, exec_result) in results {
            let res = match exec_result {
                Ok((0, stdout)) => String::from_utf8(stdout)
                    .map_err(|error| {
                        Failure::from(format!("printed output that is not UTF-8: {error}"))
                    })
                    .and_then(|text| finished(workspace, unit, &script, &text)),
                Ok((status, _)) => {
                    binary::distrust(workspace, unit);
                    Err(Failure {
                        interrupted: true,
                        ..Failure::from(format!(
                            "exited with status {status}; its errors are in {}",
                            script.log.display()
                        ))
                    })
                }
                Err(error) => {
                    binary::distrust(workspace, unit);
                    Err(Failure {
                        interrupted: true,
                        ..Failure::from(error)
                    })
                }
            };
            if let Ok(output) = &res {
                ran.insert(unit, Arc::clone(output));
            }
            locks.remove(&unit);
            queue.complete(dag, unit);
            outcome.push((unit, res));
        }
    }
    Ok(outcome)
}

#[cfg(not(unix))]
type AotWaveCtx<'a> = (
    &'a Workspace,
    &'a Targets,
    &'a ScriptDag,
    &'a mut HashMap<usize, store::Lock>,
    &'a mut Ran,
);

#[cfg(not(unix))]
type AotWaveInput<'a> = (
    &'a [usize],
    &'a [usize],
    HashMap<usize, PathBuf>,
    HashMap<usize, PathBuf>,
);

#[cfg(not(unix))]
pub(super) fn run_aot_wave(
    (workspace, targets, dag, locks, ran): AotWaveCtx<'_>,
    (units, slow_units, fast_exec, unit_dirs): AotWaveInput<'_>,
) -> Result<Outcome> {
    let outer_cfg = crate::config();
    let outer_targets = Targets {
        target: targets.target.clone(),
        host: targets.host.clone(),
    };
    let host_targets = Targets {
        target: targets.host.clone(),
        host: targets.host.clone(),
    };
    let (executables, mut compile_failures) = binary::with_script_profile(|| -> Result<_> {
        let mut compilation = crate::macros::load_eager(workspace, &host_targets, slow_units)?;
        let scripts: Vec<(usize, usize)> = compilation
            .outline
            .roots
            .iter()
            .enumerate()
            .filter(|(_, root)| root.role == crate::outline::Role::Script)
            .map(|(krate, root)| (root.unit, krate))
            .collect();
        let binaries = binary::Binaries::new(
            workspace,
            &compilation.outline,
            &scripts,
            unit_dirs,
            Arc::clone(&outer_cfg),
            Targets {
                target: outer_targets.target.clone(),
                host: outer_targets.host.clone(),
            },
        );
        let mut executables = fast_exec;
        let mut failures: Outcome = Vec::new();
        let mut to_build = Vec::new();
        for &(unit, krate) in &scripts {
            match binaries.kept(workspace, unit) {
                binary::Kept::Executable(path) => {
                    executables.insert(unit, path);
                }
                binary::Kept::Missing | binary::Kept::Failed => to_build.push((unit, krate)),
            }
        }
        let user_scripts = to_build
            .iter()
            .filter(|&&(unit, _)| !workspace.packages[workspace.graph.units[unit].package].sysroot)
            .count();
        if user_scripts > 0 {
            eprintln!(
                "haste: building {user_scripts} build script{}...",
                if user_scripts == 1 { "" } else { "s" }
            );
        }
        for (unit, krate) in to_build {
            match binaries.build_locked(workspace, &mut compilation, unit, krate)? {
                Ok(path) => {
                    executables.insert(unit, path);
                }
                Err(error) => failures.push((unit, Err(Failure::from(error)))),
            }
        }
        Ok((executables, failures))
    })?;
    let runnable: Vec<usize> = units
        .iter()
        .copied()
        .filter(|unit| executables.contains_key(unit))
        .collect();
    let mut outcome = if runnable.is_empty() {
        Outcome::new()
    } else {
        run_executables(workspace, &outer_targets, dag, &runnable, &executables, locks, ran)?
    };
    for (unit, _) in &compile_failures {
        locks.remove(unit);
    }
    outcome.append(&mut compile_failures);
    Ok(outcome)
}

/// The output of a script that exited cleanly, kept in the store for later runs.
pub(super) fn finished(
    workspace: &Workspace,
    unit: usize,
    job: &Script,
    text: &str,
) -> Result<Arc<crate::graph::script::Output>, Failure> {
    let output = crate::graph::script::Output::parse(text);
    if !output.errors.is_empty() {
        return Err(Failure {
            error: output.errors.join("\n"),
            broken: None,
            interrupted: false,
            fatal: true,
        });
    }
    if let Err(error) = store::keep(workspace, unit, &job.vars, text) {
        eprintln!(
            "cannot keep the output of {}'s build script: {error}",
            super::package_name(workspace, unit)
        );
    }
    Ok(Arc::new(output))
}

pub(super) fn job(
    workspace: &Workspace,
    targets: &Targets,
    unit: usize,
    start: &Start,
    ran: &Ran,
) -> Result<Script, Failure> {
    let entry = match start {
        #[cfg(unix)]
        Start::Jit([start, main]) => (*start, *main),
        Start::Executable(_) => (0, 0),
    };
    let dir = store::dir(workspace, unit);
    let made =
        store::forget(workspace, unit).and_then(|()| std::fs::create_dir_all(dir.join(super::OUT)));
    made.map_err(|error| Failure::from(format!("cannot make {}: {error}", dir.display())))?;
    let vars = crate::graph::script::script_vars(
        workspace,
        targets,
        unit,
        &super::metadata(workspace, unit, ran),
    );
    let package = &workspace.packages[workspace.graph.units[unit].package].manifest;
    Ok(Script {
        entry,
        vars,
        dir: package.dir.clone(),
        log: dir.join("stderr"),
    })
}
