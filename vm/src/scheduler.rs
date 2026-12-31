//! Pure CPU SIMD Single-Thread & Multi-Core (`Rayon`) Benchmark Scheduler.
//!
//! Coordinates zero-lock multi-core CPU SIMD execution (`AVX-512` / `AVX2` / `ARM64 NEON`)
//! with thread-local scratch buffers to keep the VM core 100% free of graphics-driver
//! coupling while leaving hardware GPU compute exclusively for PyTorch model training.

use std::time::Instant;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::compiler::CompiledRule;
use crate::machine::{new_episode, rollout_to_end};
use crate::simd_ops::{detected_cpu_simd_name, FastRng};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HardwareInventory {
    pub cpu_threads: usize,
    pub cpu_simd: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BackendBenchRecord {
    pub backend_id: String,
    pub backend_label: String,
    pub episodes: u32,
    pub total_steps: u64,
    pub elapsed_ms: f64,
    pub episodes_per_sec: f64,
    pub steps_per_sec: f64,
    pub device_shares: Vec<(String, u32)>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BenchmarkSuiteReport {
    pub rule_title: String,
    pub target_episodes: u32,
    pub hardware: HardwareInventory,
    pub records: Vec<BackendBenchRecord>,
    pub selected_optimal_backend: String,
    pub optimal_steps_per_sec: f64,
    pub speedup_vs_single_core: f64,
}

pub struct HeterogeneousVmScheduler {
    pub cpu_threads: usize,
    pub cpu_simd: &'static str,
}

impl HeterogeneousVmScheduler {
    pub fn discover() -> Self {
        let cpu_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let cpu_simd = detected_cpu_simd_name();
        Self {
            cpu_threads,
            cpu_simd,
        }
    }

    pub fn inventory(&self) -> HardwareInventory {
        HardwareInventory {
            cpu_threads: self.cpu_threads,
            cpu_simd: self.cpu_simd.to_string(),
        }
    }

    /// Single-thread CPU SIMD baseline benchmark.
    pub fn run_cpu_single_thread(
        &self,
        rule: &CompiledRule,
        episodes: u32,
        base_seed: u64,
    ) -> BackendBenchRecord {
        let t0 = Instant::now();
        let mut scratch = Vec::with_capacity(256);
        let mut total_steps = 0u64;

        for i in 0..episodes {
            let seed = base_seed.wrapping_add((i as u64).wrapping_mul(0x9E3779B97F4A7C15));
            let st = new_episode(rule, seed);
            let mut rng = FastRng::from_seed(seed ^ 0xA5A5_5A5A_F0F0_0F0F);
            let (steps, _) = rollout_to_end(rule, st, &mut rng, &mut scratch);
            total_steps += steps as u64;
        }

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        make_record(
            "cpu_1t",
            format!("CPU 1-Thread ({})", self.cpu_simd),
            episodes,
            total_steps,
            elapsed_ms,
            vec![("CPU-1T".to_string(), episodes)],
        )
    }

    /// Multi-core CPU SIMD (`Rayon` across all logical cores, zero lock contention, thread-local scratch).
    pub fn run_cpu_multicore(
        &self,
        rule: &CompiledRule,
        episodes: u32,
        base_seed: u64,
    ) -> BackendBenchRecord {
        let t0 = Instant::now();
        let chunk_size = 32u32;
        let num_chunks = episodes.div_ceil(chunk_size);

        let total_steps: u64 = (0..num_chunks)
            .into_par_iter()
            .map_init(
                || Vec::with_capacity(256),
                |scratch, chunk_idx| {
                    let start = chunk_idx * chunk_size;
                    let end = (start + chunk_size).min(episodes);
                    let mut local_steps = 0u64;
                    for i in start..end {
                        let seed =
                            base_seed.wrapping_add((i as u64).wrapping_mul(0x9E3779B97F4A7C15));
                        let st = new_episode(rule, seed);
                        let mut rng = FastRng::from_seed(seed ^ 0xA5A5_5A5A_F0F0_0F0F);
                        let (s, _) = rollout_to_end(rule, st, &mut rng, scratch);
                        local_steps += s as u64;
                    }
                    local_steps
                },
            )
            .sum();

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        make_record(
            "cpu_mt",
            format!("CPU {}T Parallel ({})", self.cpu_threads, self.cpu_simd),
            episodes,
            total_steps,
            elapsed_ms,
            vec![(format!("CPU-{}T", self.cpu_threads), episodes)],
        )
    }

    /// Runs the CPU SIMD benchmark suite (`1T CPU` vs `Multi-Core CPU SIMD`) and selects the fastest mode.
    pub fn benchmark_suite(&self, rule: &CompiledRule, episodes: u32) -> BenchmarkSuiteReport {
        let mut records = Vec::new();
        let seed = 20261222u64;

        let single_eps = (episodes / 8).clamp(256, 2048);
        let rec_1t = self.run_cpu_single_thread(rule, single_eps, seed);
        let base_1t_sps = rec_1t.steps_per_sec.max(1.0);
        records.push(rec_1t);

        let rec_mt = self.run_cpu_multicore(rule, episodes, seed);
        records.push(rec_mt);

        let best = records
            .iter()
            .max_by(|a, b| {
                a.episodes_per_sec
                    .partial_cmp(&b.episodes_per_sec)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap();

        BenchmarkSuiteReport {
            rule_title: rule.spec.title.clone(),
            target_episodes: episodes,
            hardware: self.inventory(),
            selected_optimal_backend: best.backend_label.clone(),
            optimal_steps_per_sec: best.steps_per_sec,
            speedup_vs_single_core: best.steps_per_sec / base_1t_sps,
            records,
        }
    }
}

fn make_record(
    id: &str,
    label: String,
    episodes: u32,
    total_steps: u64,
    elapsed_ms: f64,
    device_shares: Vec<(String, u32)>,
) -> BackendBenchRecord {
    let secs = (elapsed_ms / 1000.0).max(1e-9);
    BackendBenchRecord {
        backend_id: id.to_string(),
        backend_label: label,
        episodes,
        total_steps,
        elapsed_ms,
        episodes_per_sec: (episodes as f64) / secs,
        steps_per_sec: (total_steps as f64) / secs,
        device_shares,
    }
}
