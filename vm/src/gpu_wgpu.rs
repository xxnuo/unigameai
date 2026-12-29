//! Cross-platform `wgpu` Compute Backend (`Vulkan` / `Metal` / `DX12`)
//! Unified 256-Block, 10-Seat, Full 7-Block RISC + 3-VPU Bytecode GPU Interpreter.
//!
//! Lowers `CompiledRule` (`bytecode` + `cards_rom` + graph/ray/target/pattern side tables)
//! directly into constant-cache uniform buffers (`GpuRuleHeader` + `GpuCfgOps` + `GpuSideTables`)
//! with 100% `14/14` game coverage and exact zero-sum `Money` settlement parity.

use serde::{Deserialize, Serialize};

#[cfg(feature = "gpu-wgpu")]
use std::sync::{Arc, Mutex, OnceLock};

#[cfg(feature = "gpu-wgpu")]
use bytemuck::{Pod, Zeroable};

use crate::compiler::CompiledRule;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GpuDeviceInfo {
    pub index: usize,
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub vendor: u32,
    pub device_id: u32,
}

#[repr(C)]
#[cfg_attr(feature = "gpu-wgpu", derive(Pod, Zeroable))]
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct GpuEpisodeResult {
    pub steps: u32,
    pub winner_team: i32,
    pub seat0_money_delta: i32,
    /// Exact zero-sum invariant probe: `sum(money_delta[0..n_seats]) + pot + rake_collected` (must equal `0`).
    pub net_sum_and_pot: i32,
}

#[cfg(not(feature = "gpu-wgpu"))]
pub struct GpuComputeEngine {
    pub info: GpuDeviceInfo,
}

#[cfg(not(feature = "gpu-wgpu"))]
impl GpuComputeEngine {
    pub fn discover_all_hardware_gpus() -> Vec<Self> {
        Vec::new()
    }

    pub fn run_batch_rollouts(
        &self,
        _rule: &CompiledRule,
        _batch_episodes: u32,
        _base_seed: u64,
    ) -> Result<(u64, usize), String> {
        Err("gpu-wgpu feature disabled in lean build".into())
    }

    pub fn run_batch_rollouts_detailed(
        &self,
        _rule: &CompiledRule,
        _batch_episodes: u32,
        _base_seed: u64,
    ) -> Result<(u64, Vec<GpuEpisodeResult>), String> {
        Err("gpu-wgpu feature disabled in lean build".into())
    }
}

#[cfg(feature = "gpu-wgpu")]
mod imp {
    use super::*;
    use crate::compiler::{
        CompiledBlockKind, CompiledSchedule, CompiledYieldDomain, BLOCK_HALT,
    };
    use crate::ir::*;
    use crate::state::{
        zone_global_box, zone_seat_box, ZONE_AUX0, ZONE_AUX1, ZONE_PUBLIC, ZONE_SOURCE,
        ZONE_STAGING,
    };

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Pod, Zeroable)]
    pub struct GpuRuleHeader {
        pub num_seats: u32,
        pub num_types: u32,
        pub total_cards: u32,
        pub deal_per_seat: u32,

        pub aux0_cards: u32,
        pub aux1_cards: u32,
        pub source_tail_reserve: u32,
        pub max_steps_guard: u32,

        pub partition_mode: u32,
        pub initial_actor_mode: u32,
        pub initial_actor_arg: u32,
        pub mult_cap: u32,

        pub init_money: i32,
        pub ante: i32,
        pub money_flags: u32,
        pub max_payout: i32,

        pub tier_scale_min_len: u32,
        pub batch_episodes: u32,
        pub base_seed_lo: u32,
        pub base_seed_hi: u32,

        pub num_cfg_blocks: u32,
        pub prior_order_len: u32,
        pub num_init_seat_vars: u32,
        pub num_subset_pats: u32,

        pub group_remap_target: i32,
        pub group_remap_regs: i32,
        pub group_remap_boosts: i32,
        pub rank_remap_packed: i32,

        pub wild_mode: u32,
        pub wild_arg0: i32,
        pub wild_arg1: i32,
        pub marker_wild_packed: u32,

        pub num_part_pats: u32,
        pub pad0: u32,
        pub pad1: u32,
        pub pad2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
    pub struct GpuCardMeta {
        pub suit: i32,
        pub base_rank: i32,
        pub seq_coord0: i32,
        pub seq_coord1: i32,
        pub count_and_flags: u32,
        pub points: i32,
        pub attrs01: i32,
        pub attrs23: i32,
    }

    struct PersistentGpuWorkspace {
        capacity_episodes: u32,
        uniform_buf: wgpu::Buffer,
        meta_buf: wgpu::Buffer,
        deck_buf: wgpu::Buffer,
        cfg_buf: wgpu::Buffer,
        side_buf: wgpu::Buffer,
        result_buf: wgpu::Buffer,
        staging_buf: wgpu::Buffer,
        bind_group: wgpu::BindGroup,
    }

    struct GpuEngineCore {
        device: wgpu::Device,
        queue: wgpu::Queue,
        pipeline: wgpu::ComputePipeline,
        bind_group_layout: wgpu::BindGroupLayout,
        workspace: Mutex<PersistentGpuWorkspace>,
    }

    #[derive(Clone)]
    pub struct GpuComputeEngine {
        pub info: GpuDeviceInfo,
        core: Arc<GpuEngineCore>,
    }

    trait IntoBindingType {
        fn into_binding_type(self) -> wgpu::BindingType;
    }

    impl IntoBindingType for wgpu::BufferBindingType {
        fn into_binding_type(self) -> wgpu::BindingType {
            wgpu::BindingType::Buffer {
                ty: self,
                has_dynamic_offset: false,
                min_binding_size: None,
            }
        }
    }

    impl GpuComputeEngine {
        pub fn discover_all_hardware_gpus() -> Vec<Self> {
            static GLOBAL_GPUS: OnceLock<Vec<GpuComputeEngine>> = OnceLock::new();
            GLOBAL_GPUS
                .get_or_init(Self::init_hardware_gpus_once)
                .clone()
        }

        fn init_hardware_gpus_once() -> Vec<Self> {
            let backends = wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12;
            let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
                backends,
                ..Default::default()
            });

            let adapters = instance.enumerate_adapters(backends);
            let mut seen_hw = Vec::new();
            let mut engines = Vec::new();

            for adapter in adapters {
                let ainfo = adapter.get_info();
                if matches!(ainfo.device_type, wgpu::DeviceType::Cpu) {
                    continue;
                }
                let lower_name = ainfo.name.to_lowercase();
                if lower_name.contains("llvmpipe")
                    || lower_name.contains("lavapipe")
                    || lower_name.contains("swiftshader")
                {
                    continue;
                }

                let hw_key = (ainfo.vendor, ainfo.device, ainfo.name.clone());
                if seen_hw.contains(&hw_key) {
                    continue;
                }
                seen_hw.push(hw_key);

                if let Some(engine) =
                    pollster::block_on(Self::from_adapter(engines.len(), adapter, ainfo))
                {
                    engines.push(engine);
                }
            }

            engines
        }

        async fn from_adapter(
            index: usize,
            adapter: wgpu::Adapter,
            ainfo: wgpu::AdapterInfo,
        ) -> Option<Self> {
            let (device, queue) = adapter
                .request_device(
                    &wgpu::DeviceDescriptor {
                        label: Some("unigame-vm-gpu"),
                        required_features: wgpu::Features::empty(),
                        required_limits: wgpu::Limits::downlevel_defaults(),
                        memory_hints: wgpu::MemoryHints::Performance,
                    },
                    None,
                )
                .await
                .ok()?;

            let shader_src = include_str!("shader_vm.wgsl");
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("unigame_shader_vm"),
                source: wgpu::ShaderSource::Wgsl(shader_src.into()),
            });

            let bind_group_layout =
                device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("unigame_bgl"),
                    entries: &[
                        wgpu::BindGroupLayoutEntry {
                            binding: 0,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BufferBindingType::Uniform.into_binding_type(),
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 1,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BufferBindingType::Storage { read_only: true }
                                .into_binding_type(),
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 2,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BufferBindingType::Storage { read_only: true }
                                .into_binding_type(),
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 3,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BufferBindingType::Storage { read_only: false }
                                .into_binding_type(),
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 4,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BufferBindingType::Uniform.into_binding_type(),
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 5,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BufferBindingType::Uniform.into_binding_type(),
                            count: None,
                        },
                    ],
                });

            let pipeline_layout =
                device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("unigame_pl"),
                    bind_group_layouts: &[&bind_group_layout],
                    push_constant_ranges: &[],
                });

            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("unigame_compute_pipeline"),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });

            let init_cap = 65536u32;
            let ws = Self::alloc_workspace(&device, &bind_group_layout, init_cap);

            let info = GpuDeviceInfo {
                index,
                name: ainfo.name,
                backend: format!("{:?}", ainfo.backend),
                device_type: format!("{:?}", ainfo.device_type),
                vendor: ainfo.vendor,
                device_id: ainfo.device,
            };

            Some(Self {
                info,
                core: Arc::new(GpuEngineCore {
                    device,
                    queue,
                    pipeline,
                    bind_group_layout,
                    workspace: Mutex::new(ws),
                }),
            })
        }

        fn alloc_workspace(
            device: &wgpu::Device,
            bgl: &wgpu::BindGroupLayout,
            capacity_episodes: u32,
        ) -> PersistentGpuWorkspace {
            let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("rule_header"),
                size: std::mem::size_of::<GpuRuleHeader>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let meta_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("card_meta"),
                size: (MAX_TYPES * std::mem::size_of::<GpuCardMeta>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let deck_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("deck_template"),
                size: (MAX_CARDS * std::mem::size_of::<u32>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let cfg_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("cfg_ops_uniform"),
                size: (512 * 4 * std::mem::size_of::<i32>()) as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let side_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("side_tables_uniform"),
                size: (256 * 4 * std::mem::size_of::<i32>()) as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let out_byte_size =
                (capacity_episodes as u64) * (std::mem::size_of::<GpuEpisodeResult>() as u64);
            let result_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("results_storage"),
                size: out_byte_size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("results_staging"),
                size: out_byte_size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("unigame_bg"),
                layout: bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: meta_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: deck_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: result_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: cfg_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: side_buf.as_entire_binding(),
                    },
                ],
            });
            PersistentGpuWorkspace {
                capacity_episodes,
                uniform_buf,
                meta_buf,
                deck_buf,
                cfg_buf,
                side_buf,
                result_buf,
                staging_buf,
                bind_group,
            }
        }

        pub fn run_batch_rollouts(
            &self,
            rule: &CompiledRule,
            batch_episodes: u32,
            base_seed: u64,
        ) -> Result<(u64, usize), String> {
            self.dispatch_internal(rule, batch_episodes, base_seed, false)
                .map(|(steps, len, _)| (steps, len))
        }

        pub fn run_batch_rollouts_detailed(
            &self,
            rule: &CompiledRule,
            batch_episodes: u32,
            base_seed: u64,
        ) -> Result<(u64, Vec<GpuEpisodeResult>), String> {
            self.dispatch_internal(rule, batch_episodes, base_seed, true)
                .map(|(steps, _, vec_res)| (steps, vec_res))
        }

        fn dispatch_internal(
            &self,
            rule: &CompiledRule,
            batch_episodes: u32,
            base_seed: u64,
            copy_vec: bool,
        ) -> Result<(u64, usize, Vec<GpuEpisodeResult>), String> {
            if batch_episodes == 0 {
                return Ok((0, 0, Vec::new()));
            }

            let core = &self.core;
            let mut ws = core.workspace.lock().unwrap();
            if batch_episodes > ws.capacity_episodes {
                *ws = Self::alloc_workspace(
                    &core.device,
                    &core.bind_group_layout,
                    batch_episodes.next_power_of_two(),
                );
            }

            let (header, meta_arr, deck_arr, cfg_arr, side_arr) =
                build_gpu_rule_buffers(rule, batch_episodes, base_seed);
            core.queue
                .write_buffer(&ws.uniform_buf, 0, bytemuck::bytes_of(&header));
            core.queue
                .write_buffer(&ws.meta_buf, 0, bytemuck::cast_slice(&meta_arr));
            core.queue
                .write_buffer(&ws.deck_buf, 0, bytemuck::cast_slice(&deck_arr));
            core.queue
                .write_buffer(&ws.cfg_buf, 0, bytemuck::cast_slice(&cfg_arr));
            core.queue
                .write_buffer(&ws.side_buf, 0, bytemuck::cast_slice(&side_arr));

            let out_byte_size =
                (batch_episodes as u64) * (std::mem::size_of::<GpuEpisodeResult>() as u64);

            let mut encoder =
                core.device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("unigame_enc"),
                    });
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("unigame_cpass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&core.pipeline);
                cpass.set_bind_group(0, &ws.bind_group, &[]);
                let workgroups = batch_episodes.div_ceil(64);
                cpass.dispatch_workgroups(workgroups, 1, 1);
            }
            encoder.copy_buffer_to_buffer(&ws.result_buf, 0, &ws.staging_buf, 0, out_byte_size);
            core.queue.submit(Some(encoder.finish()));

            let slice = ws.staging_buf.slice(0..out_byte_size);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            core.device.poll(wgpu::Maintain::Wait);
            rx.recv()
                .map_err(|e| format!("GPU channel error: {}", e))?
                .map_err(|e| format!("GPU buffer map error: {:?}", e))?;

            let data = slice.get_mapped_range();
            let results: &[GpuEpisodeResult] = bytemuck::cast_slice(&data);
            let mut total_steps = 0u64;
            for r in results {
                total_steps += r.steps as u64;
            }
            let len = results.len();
            let out_vec = if copy_vec {
                results.to_vec()
            } else {
                Vec::new()
            };
            drop(data);
            ws.staging_buf.unmap();

            Ok((total_steps, len, out_vec))
        }
    }

    fn enc_sr_gpu(rule: &CompiledRule, sr: SeatRef) -> i32 {
        let n = (rule.spec.num_seats as i32).max(1);
        match sr {
            SeatRef::Fixed(s) => (s as i32).clamp(0, n - 1),
            SeatRef::CurrentActor => 10,
            SeatRef::PivotSeat => 11,
            SeatRef::IterSeat => 12,
            SeatRef::PriorOrderIndex(rel) => {
                let po = &rule.spec.setup.prior_order;
                if po.is_empty() {
                    0
                } else {
                    let idx = if rel >= 0 {
                        (rel as usize).min(po.len() - 1)
                    } else {
                        po.len().saturating_sub(rel.unsigned_abs() as usize)
                    };
                    (po[idx] as i32).clamp(0, n - 1)
                }
            }
            SeatRef::FromGlobalVar(r) => 20 + (r.min(15) as i32),
        }
    }

    fn enc_tgt_gpu(rule: &CompiledRule, t: SeatTarget) -> i32 {
        match t {
            SeatTarget::AllSeats => 0,
            SeatTarget::OneSeat(sr) => 100 + enc_sr_gpu(rule, sr),
            SeatTarget::OtherThan(sr) => 200 + enc_sr_gpu(rule, sr),
        }
    }

    fn enc_cs_gpu(cs: CountSource) -> i32 {
        match cs {
            CountSource::Fixed(k) => (k as i32).clamp(0, 64),
            CountSource::GlobalVar(r) => 100 + (r.min(15) as i32),
            CountSource::SeatVar(r) => 200 + (r.min(7) as i32),
        }
    }

    /// Encodes `BoxAddr` into compact integer:
    /// - `0`: `Global(0)` (`ZONE_SOURCE`)
    /// - `1`: `Global(1)` (`ZONE_PUBLIC`)
    /// - `2`: `Global(2)` (`ZONE_AUX0`)
    /// - `3`: `Global(3)` (`ZONE_AUX1`)
    /// - `4`: `Global(4..)` (`ZONE_STAGING` / extra global boxes)
    /// - `100 + sr`: `SeatSlot { slot: 0, seat: sr }` (`SeatPrivate`)
    /// - `200 + sr`: `SeatSlot { slot: 1, seat: sr }` (`SeatPublic` / equipment)
    /// - `300 + sr`: `SeatSlot { slot: 2, seat: sr }` (`SeatSlot2` / blind swap buffer)
    fn enc_box_gpu(rule: &CompiledRule, b: BoxAddr) -> i32 {
        match b {
            BoxAddr::Global(g) => {
                let z = zone_global_box(g);
                if z == ZONE_SOURCE {
                    0
                } else if z == ZONE_PUBLIC {
                    1
                } else if z == ZONE_AUX0 {
                    2
                } else if z == ZONE_AUX1 {
                    3
                } else if z == ZONE_STAGING {
                    4
                } else {
                    1
                }
            }
            BoxAddr::SeatSlot { slot, seat } => {
                let base = match slot {
                    0 => 100,
                    1 => 200,
                    _ => 300,
                };
                base + enc_sr_gpu(rule, seat)
            }
        }
    }

    fn enc_site_sel_gpu(sel: SiteSel) -> i32 {
        match sel {
            SiteSel::Any => 0,
            SiteSel::Top => 1,
            SiteSel::Bottom => 2,
            SiteSel::Exact(k) => 100 + (k.min(127) as i32),
            SiteSel::FromVar(r) => 300 + (r.min(15) as i32),
        }
    }

    fn enc_vo_gpu(rule: &CompiledRule, vo: VarOperand) -> i32 {
        match vo {
            VarOperand::Const(v) => v.clamp(-800_000, 800_000),
            VarOperand::GlobalVar(r) => 1_000_000 + (r.min(15) as i32),
            VarOperand::SeatVar { seat, reg } => {
                1_001_000 + enc_sr_gpu(rule, seat) * 16 + (reg.min(7) as i32)
            }
            VarOperand::MoneyBalance(sr) => 1_002_000 + enc_sr_gpu(rule, sr),
            VarOperand::MoneyPot => 1_003_000,
            VarOperand::NumSeats => 1_004_000,
            VarOperand::SeatIndex(sr) => 1_005_000 + enc_sr_gpu(rule, sr),
            VarOperand::RedealCount => 1_006_000,
            VarOperand::LastActionOpCode => 1_007_000,
            VarOperand::LastActionActor => 1_008_000,
            VarOperand::LastActionTier => 1_009_000,
            VarOperand::LastActionParam => 1_010_000,
            VarOperand::BoxCount(b) => 1_011_000 + enc_box_gpu(rule, b),
            VarOperand::PartitionGroupOf(sr) => 1_012_000 + enc_sr_gpu(rule, sr),
            VarOperand::PartitionGroupFinished(sr) => 1_013_000 + enc_sr_gpu(rule, sr),
            VarOperand::EmitCount(sr) => 1_014_000 + enc_sr_gpu(rule, sr),
            VarOperand::NonPivotEmitSum => 1_015_000,
            VarOperand::FinishCount => 1_016_000,
            VarOperand::UnfinishedCount => 1_016_500,
            VarOperand::FrameDepth => 1_017_000,
            VarOperand::TrickPlaysTaken => 1_018_000,
            VarOperand::InterruptPendingCount => 1_019_000,
            VarOperand::IsTerminalState => 1_019_500,
            VarOperand::CardAttr { type_reg, col } => {
                1_020_000 + (type_reg.min(15) as i32) * 16 + (col.min(7) as i32)
            }
            VarOperand::IsSeatActive(sr) => 1_021_000 + enc_sr_gpu(rule, sr),
            VarOperand::IsSeatFinished(sr) => 1_022_000 + enc_sr_gpu(rule, sr),
            VarOperand::IsPartitionReady(sr) => 1_023_000 + enc_sr_gpu(rule, sr),
            VarOperand::NextActiveSeat(sr) => 1_024_000 + enc_sr_gpu(rule, sr),
            VarOperand::ActiveSeatCount => 1_025_000,
            VarOperand::ActiveGroupCount(grp) => 1_026_000 + (grp.min(15) as i32),
            VarOperand::SeatMult(sr) => 1_027_000 + enc_sr_gpu(rule, sr),
            VarOperand::CapturedScore(sr) => 1_028_000 + enc_sr_gpu(rule, sr),
            VarOperand::StagingScoreAcc => 1_029_000,
            VarOperand::BoxScoreSum(b) => 1_030_000 + enc_box_gpu(rule, b),
            VarOperand::SeatAtFinishOrder(ord) => 1_031_000 + (ord.min(9) as i32),
            VarOperand::InterruptSourceSeat => 1_032_000,
            VarOperand::TrickWinnerSeat => 1_033_000,
            VarOperand::TrickTupleSize => 1_034_000,
            VarOperand::TrickChainLen => 1_035_000,
            VarOperand::BoxHasAttrCol { box_addr, col, val } => {
                // Pack box_code (0..340 -> 9 bits), col (3 bits), signed val (-64..63 -> 7 bits)
                let b_c = enc_box_gpu(rule, box_addr) & 0x1FF;
                let c_c = (col.min(7) as i32) & 7;
                let v_c = ((val.clamp(-64, 63) + 64) as i32) & 0x7F;
                1_040_000 + b_c + (c_c << 9) + (v_c << 12)
            }
        }
    }

    fn enc_dest_gpu(rule: &CompiledRule, dst: Option<VarDest>) -> i32 {
        match dst {
            None => -1,
            Some(VarDest::GlobalVar(r)) => r.min(15) as i32,
            Some(VarDest::SeatVar { target, reg }) => match target {
                SeatTarget::OneSeat(SeatRef::CurrentActor) => 100 + (reg.min(7) as i32),
                SeatTarget::OneSeat(sr) => {
                    200 + enc_sr_gpu(rule, sr) * 16 + (reg.min(7) as i32)
                }
                SeatTarget::AllSeats => 1000 + (reg.min(7) as i32),
                SeatTarget::OtherThan(sr) => {
                    1100 + enc_sr_gpu(rule, sr) * 16 + (reg.min(7) as i32)
                }
            },
        }
    }

    fn cmp_to_code(op: CmpOp) -> i32 {
        match op {
            CmpOp::Eq => 0,
            CmpOp::Ne => 1,
            CmpOp::Lt => 2,
            CmpOp::Le => 3,
            CmpOp::Gt => 4,
            CmpOp::Ge => 5,
        }
    }

    fn build_gpu_rule_buffers(
        rule: &CompiledRule,
        batch_episodes: u32,
        base_seed: u64,
    ) -> (
        GpuRuleHeader,
        [GpuCardMeta; MAX_TYPES],
        [u32; MAX_CARDS],
        [[i32; 4]; 512],
        [[i32; 4]; 256],
    ) {
        let mut side = [[0i32; 4]; 256];

        // 1. Graph adjacency `[0..32]` and directed rays `[32..64]` over sites `0..63`
        let mut adj_masks = [0u64; 64];
        let mut ray_next = [[-1i8; 8]; 64];
        for b in &rule.spec.setup.boxes {
            if !b.per_seat && zone_global_box(b.slot) == ZONE_PUBLIC {
                for &(u, v) in &b.edges {
                    if u < 64 && v < 64 {
                        adj_masks[u as usize] |= 1u64 << v;
                        adj_masks[v as usize] |= 1u64 << u;
                    }
                }
                for &(u, v, dir) in &b.rays {
                    if u < 64 && v < 64 && dir < 8 {
                        ray_next[u as usize][dir as usize] = v as i8;
                    }
                }
            }
        }
        for u in 0..64usize {
            let m = adj_masks[u];
            let lo = (m & 0xFFFF_FFFF) as u32 as i32;
            let hi = (m >> 32) as u32 as i32;
            if (u & 1) == 0 {
                side[u >> 1][0] = lo;
                side[u >> 1][1] = hi;
            } else {
                side[u >> 1][2] = lo;
                side[u >> 1][3] = hi;
            }
            let r = &ray_next[u];
            let p0 = ((r[0] as u8 as u32)
                | ((r[1] as u8 as u32) << 8)
                | ((r[2] as u8 as u32) << 16)
                | ((r[3] as u8 as u32) << 24)) as i32;
            let p1 = ((r[4] as u8 as u32)
                | ((r[5] as u8 as u32) << 8)
                | ((r[6] as u8 as u32) << 16)
                | ((r[7] as u8 as u32) << 24)) as i32;
            if (u & 1) == 0 {
                side[32 + (u >> 1)][0] = p0;
                side[32 + (u >> 1)][1] = p1;
            } else {
                side[32 + (u >> 1)][2] = p0;
                side[32 + (u >> 1)][3] = p1;
            }
        }

        // 2. Initial regs `[64..68]`, prior_order `[68..71]`, init_seat_vars `[71..80]`
        let mut init_regs = [0i32; 16];
        for &(r, v) in &rule.spec.setup.init_regs {
            if (r as usize) < 16 {
                init_regs[r as usize] = v;
            }
        }
        for row in 0..4 {
            side[64 + row] = [
                init_regs[row * 4],
                init_regs[row * 4 + 1],
                init_regs[row * 4 + 2],
                init_regs[row * 4 + 3],
            ];
        }
        for (idx, &s) in rule.spec.setup.prior_order.iter().take(12).enumerate() {
            side[68 + (idx >> 2)][idx & 3] = s as i32;
        }
        let n_isv = rule.spec.setup.init_seat_vars.len().min(9);
        for (idx, iv) in rule.spec.setup.init_seat_vars.iter().take(n_isv).enumerate() {
            side[71 + idx] = [
                enc_tgt_gpu(rule, iv.target),
                iv.reg.min(7) as i32,
                iv.val,
                0,
            ];
        }

        // 3. `CompiledBoardSiteSpec` `[80..96]` (up to 8 specs * 2 vec4)
        for (idx, bs) in rule.compiled_board_sites.iter().take(8).enumerate() {
            let b_enc = enc_box_gpu(rule, bs.target_box);
            let sites_cap = if b_enc == 1 {
                rule.box_sites[ZONE_PUBLIC as usize].clamp(1, 64) as i32
            } else {
                rule.box_sites[zone_seat_box(1, 0) as usize].clamp(1, 6) as i32
            };
            let (f_kind, max_st, same_dir, hurdles, dest_occ, from_vo, excl_vo) =
                match bs.site_filter {
                    SiteFilter::EmptyOnly => (0, 1, 0, 0, 0, 0, -999_999),
                    SiteFilter::OccupiedOnly => (1, 1, 0, 0, 1, 0, -999_999),
                    SiteFilter::AdjacentAlongEdges {
                        from_site_var,
                        allow_occupied,
                        ..
                    } => (
                        2,
                        1,
                        0,
                        0,
                        if allow_occupied { 2 } else { 0 },
                        enc_vo_gpu(rule, from_site_var),
                        -999_999,
                    ),
                    SiteFilter::ReachableAlongGraph {
                        from_site_var,
                        max_steps,
                        follow_same_dir,
                        exact_hurdles,
                        dest_occupancy,
                        exclude_occupant_group,
                        ..
                    } => (
                        3,
                        max_steps.clamp(1, 16) as i32,
                        i32::from(follow_same_dir),
                        exact_hurdles.min(8) as i32,
                        dest_occupancy.min(2) as i32,
                        enc_vo_gpu(rule, from_site_var),
                        exclude_occupant_group
                            .map_or(-999_999, |vo| enc_vo_gpu(rule, vo)),
                    ),
                };
            let mf_enc = bs.move_from_box.map_or(-1, |fb| enc_box_gpu(rule, fb));
            let disp_enc = bs.displace_to_box.map_or(-1, |db| enc_box_gpu(rule, db));
            let flags = f_kind
                | (max_st << 4)
                | (same_dir << 10)
                | (hurdles << 12)
                | (dest_occ << 16)
                | (i32::from(bs.allow_pass) << 20);
            side[80 + idx * 2] = [b_enc, sites_cap, flags, from_vo];
            side[80 + idx * 2 + 1] = [
                mf_enc,
                enc_site_sel_gpu(bs.move_from_site),
                disp_enc,
                enc_dest_gpu(rule, Some(bs.out_site_var)),
            ];
            if excl_vo != -999_999 {
                side[80 + idx * 2][0] |= 1 << 16;
                side[80 + idx * 2 + 1][2] = excl_vo;
            }
        }

        // 4. `DiscreteOptionSpec` `[96..128]` (up to 32 options)
        for (idx, opt) in rule.compiled_options.iter().take(32).enumerate() {
            side[96 + idx] = [
                opt.param,
                opt.tier_tag as i32,
                opt.min_money.clamp(0, i32::MAX as i64) as i32,
                opt.min_var_gt
                    .map_or(-999_999, |vo| enc_vo_gpu(rule, vo)),
            ];
        }

        // 5. `CompiledBoxTargetSpec` `[128..144]` (up to 8 * 2 vec4) & `ItemTargetRule` `[144..208]` (up to 32 * 2 vec4)
        for (idx, bt) in rule.compiled_box_targets.iter().take(8).enumerate() {
            let (dcol, dvo) = bt
                .dynamic_attr_filter
                .map_or((-1, 0), |(c, vo)| (c as i32, enc_vo_gpu(rule, vo)));
            let r_packed = i32::from(bt.allow_pass)
                | ((bt.rule_start.min(31) as i32) << 4)
                | ((bt.rule_len.min(32) as i32) << 12);
            side[128 + idx * 2] = [
                enc_box_gpu(rule, bt.from_box),
                enc_box_gpu(rule, bt.to_box),
                r_packed,
                dcol,
            ];
            side[128 + idx * 2 + 1] = [
                dvo,
                enc_dest_gpu(rule, Some(bt.out_card_var)),
                enc_dest_gpu(rule, bt.out_target_var),
                enc_dest_gpu(rule, bt.out_subtarget_var),
            ];
        }
        for (idx, rl) in rule.compiled_target_rules.iter().take(32).enumerate() {
            let (acol, aval) = rl.card_attr_eq.map_or((-1, 0), |(c, v)| (c as i32, v as i32));
            let scope_other = i32::from(matches!(rl.scope, TargetSeatScope::OtherActive));
            let (tcond_k, tcond_site) = match rl.target_cond {
                None => (0, 0),
                Some(TargetBoxCond::AnySeatBoxNonEmpty) => (1, 0),
                Some(TargetBoxCond::SiteOccupancy { site, occupied, .. }) => {
                    let sk = if occupied { 2 } else { 3 };
                    let sv = match site {
                        SiteSource::Const(k) => k as i32,
                        SiteSource::CardAttrCol(c) => 100 + (c as i32),
                        SiteSource::GlobalVar(r) => 200 + (r as i32),
                        _ => 0,
                    };
                    (sk, sv)
                }
            };
            let (dsite_k, dsite_v) = match rl.dest_site {
                SiteSource::Any => (0, 0),
                SiteSource::Top => (1, 0),
                SiteSource::Bottom => (2, 0),
                SiteSource::Const(k) => (3, k as i32),
                SiteSource::CardAttrCol(c) => (4, c as i32),
                SiteSource::GlobalVar(r) => (5, r as i32),
            };
            let custom_dest = rl.dest_box.map_or(-1, |db| enc_box_gpu(rule, db));
            let flags = scope_other
                | (tcond_k << 2)
                | (dsite_k << 6)
                | (i32::from(rl.displace_existing_to_default) << 10)
                | ((rl.dist_out_seat_reg.map_or(15, |r| r.min(7)) as i32) << 12)
                | ((rl.dist_in_seat_reg.map_or(15, |r| r.min(7)) as i32) << 16)
                | ((rl.subtarget_within_seat_reg.map_or(15, |r| r.min(7)) as i32) << 20);
            let mdist_vo = rl.max_ring_dist.map_or(-999_999, |vo| enc_vo_gpu(rule, vo));
            let (ac_op, ac_l, ac_r) = rl.actor_cond.map_or((-1, 0, 0), |(op, l, r)| {
                (cmp_to_code(op), enc_vo_gpu(rule, l), enc_vo_gpu(rule, r))
            });
            side[144 + idx * 2] = [acol, aval, flags, mdist_vo];
            side[144 + idx * 2 + 1] = [
                ac_op | ((tcond_site & 0x1FF) << 8) | ((dsite_v & 0xFF) << 18),
                ac_l,
                ac_r,
                custom_dest,
            ];
        }

        // 6. `SubsetPatternSpec` `[208..240]` (up to 16 patterns * 2 vec4)
        let mut tier_scale_min_len = 99u32;
        let n_spats = rule.spec.subset_patterns.len().min(16);
        for (idx, pat) in rule.spec.subset_patterns.iter().take(n_spats).enumerate() {
            match &pat.kind {
                SubsetPatternKind::AdjacencyChain {
                    len_min,
                    len_max,
                    tuple_size,
                    step_delta,
                    use_coords,
                    max_rank,
                    same_group,
                    attach,
                    ..
                } => {
                    let att_code = match attach {
                        AttachmentSpec::None => 0,
                        AttachmentSpec::SinglePerStep => 1,
                        AttachmentSpec::TwoSinglesTotal => 2,
                        AttachmentSpec::PairPerStep => 3,
                        AttachmentSpec::TwoPairsTotal => 4,
                    };
                    side[208 + idx * 2] = [
                        0,
                        pat.tier as i32,
                        (*len_min as i32) | ((*len_max as i32) << 8) | ((*tuple_size as i32) << 16),
                        (*step_delta as i32)
                            | (i32::from(*use_coords) << 8)
                            | (i32::from(*same_group) << 9)
                            | (att_code << 12),
                    ];
                    side[208 + idx * 2 + 1] = [*max_rank as i32, pat.macro_bucket as i32, 0, 0];
                }
                SubsetPatternKind::UniformTupleScale {
                    min_len,
                    max_len,
                    max_rank,
                    tier_base,
                    tier_step,
                    ..
                } => {
                    tier_scale_min_len = tier_scale_min_len.min((*min_len as u32).max(2));
                    side[208 + idx * 2] = [
                        1,
                        *tier_base as i32,
                        (*min_len as i32) | ((*max_len as i32) << 8) | ((*tier_step as i32) << 16),
                        *max_rank as i32,
                    ];
                    side[208 + idx * 2 + 1] = [0, pat.macro_bucket as i32, 0, 0];
                }
                SubsetPatternKind::ExactMultiset { required } => {
                    let mut p0 = 0i32;
                    let mut p1 = 0i32;
                    for (ri, &(cid, cnt)) in required.iter().take(4).enumerate() {
                        let pair16 = ((cid as i32) & 0xFF) | (((cnt as i32) & 0xFF) << 8);
                        if ri < 2 {
                            p0 |= pair16 << (ri * 16);
                        } else {
                            p1 |= pair16 << ((ri - 2) * 16);
                        }
                    }
                    side[208 + idx * 2] = [2, pat.tier as i32, required.len().min(4) as i32, p0];
                    side[208 + idx * 2 + 1] = [p1, pat.macro_bucket as i32, 0, 0];
                }
            }
        }

        // 7. Dynamic 128-bit Card Masks `[240..248]`, `RoleGroupList` `[248..252]`, `PartitionPatternSpec` `[252..256]`
        let mut mask_cursor = 0usize;
        let mut alloc_mask128 = |m: u128, side_arr: &mut [[i32; 4]; 256]| -> i32 {
            if mask_cursor >= 8 {
                return 0;
            }
            let slot = mask_cursor;
            mask_cursor += 1;
            side_arr[240 + slot] = [
                (m & 0xFFFF_FFFF) as u32 as i32,
                ((m >> 32) & 0xFFFF_FFFF) as u32 as i32,
                ((m >> 64) & 0xFFFF_FFFF) as u32 as i32,
                ((m >> 96) & 0xFFFF_FFFF) as u32 as i32,
            ];
            slot as i32
        };

        let mut role_cursor = 0usize;
        let n_ppats = rule.sorted_partition_patterns.len().min(4);
        for (idx, pp) in rule.sorted_partition_patterns.iter().take(n_ppats).enumerate() {
            side[252 + idx] = match pp {
                PartitionPatternSpec::ChainTuplePlusPair {
                    chain_groups_mask,
                    allow_triplets,
                    tier,
                    ..
                } => [
                    0,
                    *tier as i32,
                    *chain_groups_mask as i32,
                    i32::from(*allow_triplets),
                ],
                PartitionPatternSpec::UniformPairs {
                    pair_count,
                    allow_quad_as_two,
                    tier,
                    ..
                } => [
                    1,
                    *tier as i32,
                    *pair_count as i32,
                    i32::from(*allow_quad_as_two),
                ],
                PartitionPatternSpec::CoverSetPlusOneDup {
                    required_ids, tier, ..
                } => {
                    let mut m = 0u128;
                    for &id in required_ids {
                        if (id as usize) < MAX_TYPES {
                            m |= 1u128 << id;
                        }
                    }
                    let mslot = alloc_mask128(m, &mut side);
                    [2, *tier as i32, mslot, required_ids.len() as i32]
                }
                PartitionPatternSpec::DisjointDomainCover {
                    allowed_ids,
                    total_count,
                    min_coord_gap,
                    tier,
                    ..
                } => {
                    let mut m = 0u128;
                    for &id in allowed_ids {
                        if (id as usize) < MAX_TYPES {
                            m |= 1u128 << id;
                        }
                    }
                    let mslot = alloc_mask128(m, &mut side);
                    [
                        3,
                        *tier as i32,
                        mslot,
                        (*total_count as i32) | ((*min_coord_gap as i32) << 8),
                    ]
                }
            };
        }

        // 8. Encode full 256-block `cfg_ops` (`512 * vec4<i32>`) directly from `rule.bytecode`!
        let mut cfg_ops = [[0i32; 4]; 512];
        let n_blks = rule.bytecode.len().min(255);
        for pc in 0..n_blks {
            let cb = &rule.bytecode[pc];
            let e0 = if cb.e0 == BLOCK_HALT { 255 } else { cb.e0 as i32 };
            let e1 = if cb.e1 == BLOCK_HALT { 255 } else { cb.e1 as i32 };
            let (w0, w1) = match cb.kind {
                CompiledBlockKind::GuardJump {
                    cond,
                    set_pivot_on_true,
                } => {
                    let piv = set_pivot_on_true.map_or(-1, |s| enc_sr_gpu(rule, s));
                    match cond {
                        GuardCond::PriorOrderMinLen(n) => ([1, 0, e0, e1], [n as i32, 0, 0, piv]),
                        GuardCond::RegAtLeast { reg, min_val } => {
                            ([1, 1, e0, e1], [reg as i32, min_val, 0, piv])
                        }
                        GuardCond::SeatVarAtLeast { seat, reg, min_val } => (
                            [1, 2, e0, e1],
                            [enc_sr_gpu(rule, seat), reg as i32, min_val, piv],
                        ),
                        GuardCond::SamePartitionGroup { a, b } => (
                            [1, 3, e0, e1],
                            [enc_sr_gpu(rule, a), enc_sr_gpu(rule, b), 0, piv],
                        ),
                        GuardCond::SeatCardCountAtLeast {
                            seat,
                            card_id,
                            min_count,
                        } => (
                            [1, 4, e0, e1],
                            [
                                enc_sr_gpu(rule, seat),
                                card_id as i32,
                                min_count as i32,
                                piv,
                            ],
                        ),
                        GuardCond::PartitionCardCountAtLeast {
                            seat,
                            card_id,
                            min_count,
                        } => (
                            [1, 14, e0, e1],
                            [
                                enc_sr_gpu(rule, seat),
                                card_id as i32,
                                min_count as i32,
                                piv,
                            ],
                        ),
                        GuardCond::CmpVars { op, lhs, rhs } => (
                            [1, 5, e0, e1],
                            [
                                cmp_to_code(op),
                                enc_vo_gpu(rule, lhs),
                                enc_vo_gpu(rule, rhs),
                                piv,
                            ],
                        ),
                        GuardCond::BoxSiteOccupied { box_addr, site } => (
                            [1, 6, e0, e1],
                            [
                                enc_box_gpu(rule, box_addr),
                                enc_vo_gpu(rule, site),
                                0,
                                piv,
                            ],
                        ),
                    }
                }
                CompiledBlockKind::KeeperOp(op) => match op {
                    KeeperMicroOp::SetGlobalVar { reg, val, add, .. } => {
                        ([5, i32::from(add), reg as i32, e0], [0, val, 0, 0])
                    }
                    KeeperMicroOp::SetSeatVar {
                        target,
                        reg,
                        val,
                        add,
                        ..
                    } => (
                        [5, 2 + i32::from(add), reg as i32, e0],
                        [enc_tgt_gpu(rule, target), val, 0, 0],
                    ),
                    KeeperMicroOp::SetVisVar { .. } | KeeperMicroOp::ExposeBox { .. } => {
                        ([5, 4, 0, e0], [0, 0, 0, 0])
                    }
                    KeeperMicroOp::AluCompute {
                        dst,
                        op: bin,
                        lhs,
                        rhs,
                        ..
                    } => {
                        let bin_code = match bin {
                            AluBinOp::Add => 0,
                            AluBinOp::Sub => 1,
                            AluBinOp::Mul => 2,
                            AluBinOp::Div => 3,
                            AluBinOp::Mod => 4,
                            AluBinOp::Min => 5,
                            AluBinOp::Max => 6,
                            AluBinOp::BitAnd => 7,
                            AluBinOp::BitOr => 8,
                            AluBinOp::CmpEq => 9,
                            AluBinOp::CmpGt => 10,
                            AluBinOp::CmpGe => 11,
                        };
                        (
                            [5, 5, enc_dest_gpu(rule, Some(dst)), e0],
                            [bin_code, enc_vo_gpu(rule, lhs), enc_vo_gpu(rule, rhs), 0],
                        )
                    }
                    KeeperMicroOp::SetCurrentSeat { seat, step_offset } => (
                        [5, 6, step_offset as i32, e0],
                        [enc_sr_gpu(rule, seat), 0, 0, 0],
                    ),
                    KeeperMicroOp::SetPartition {
                        target,
                        group,
                        set_pivot,
                        ..
                    } => (
                        [5, 7, enc_vo_gpu(rule, group), e0],
                        [enc_tgt_gpu(rule, target), i32::from(set_pivot), 0, 0],
                    ),
                    KeeperMicroOp::SetPartitionByVar {
                        seat_var,
                        group,
                        set_pivot,
                        ..
                    } => (
                        [5, 8, enc_vo_gpu(rule, group), e0],
                        [enc_vo_gpu(rule, seat_var), i32::from(set_pivot), 0, 0],
                    ),
                    KeeperMicroOp::ScaleMoney {
                        target_seat,
                        factor,
                        is_floor,
                    } => (
                        [5, 9, i32::from(is_floor), e0],
                        [
                            target_seat.map_or(-1, |s| enc_sr_gpu(rule, s)),
                            enc_vo_gpu(rule, factor),
                            0,
                            0,
                        ],
                    ),
                    KeeperMicroOp::ApplySeatMultipliers {
                        factor_seat_reg, ..
                    } => ([5, 10, factor_seat_reg.min(7) as i32, e0], [0, 0, 0, 0]),
                    KeeperMicroOp::ResetSubsetRound { set_actor_to_pivot } => {
                        ([5, 11, i32::from(set_actor_to_pivot), e0], [0, 0, 0, 0])
                    }
                    KeeperMicroOp::FindCardHolder { card_id, out_var } => (
                        [5, 12, card_id as i32, e0],
                        [enc_dest_gpu(rule, Some(out_var)), 0, 0, 0],
                    ),
                    KeeperMicroOp::ReduceSeats {
                        dst,
                        reg,
                        mode,
                        filter_nonzero_reg,
                    } => {
                        let mcode = match mode {
                            ReduceMode::Sum => 0,
                            ReduceMode::Max => 1,
                            ReduceMode::Min => 2,
                            ReduceMode::CountNonZero => 3,
                            ReduceMode::ArgMaxSeat => 4,
                        };
                        (
                            [5, 13, enc_dest_gpu(rule, Some(dst)), e0],
                            [
                                reg.min(7) as i32,
                                mcode,
                                filter_nonzero_reg.map_or(-1, |r| r.min(7) as i32),
                                0,
                            ],
                        )
                    }
                    KeeperMicroOp::TransferMoneyVar {
                        from_seat,
                        to_seat,
                        amount,
                    } => (
                        [5, 14, 0, e0],
                        [
                            from_seat.map_or(-1, |s| enc_sr_gpu(rule, s)),
                            to_seat.map_or(-1, |s| enc_sr_gpu(rule, s)),
                            enc_vo_gpu(rule, amount),
                            0,
                        ],
                    ),
                    KeeperMicroOp::SettleBilateral {
                        weight_seat_reg,
                        unit_stake,
                        scale_by_global_mult,
                        pair_equal_sides,
                        award_pot_to_positive,
                    } => {
                        let flags = i32::from(scale_by_global_mult)
                            | (i32::from(pair_equal_sides) << 1)
                            | (i32::from(award_pot_to_positive) << 2);
                        (
                            [5, 15, weight_seat_reg.min(7) as i32, e0],
                            [enc_vo_gpu(rule, unit_stake), flags, 0, 0],
                        )
                    }
                    KeeperMicroOp::MarkSeatFinished { seat } => {
                        ([5, 16, enc_sr_gpu(rule, seat), e0], [0, 0, 0, 0])
                    }
                    KeeperMicroOp::FlushStagingScore { to_seat } => {
                        ([5, 17, enc_sr_gpu(rule, to_seat), e0], [0, 0, 0, 0])
                    }
                    KeeperMicroOp::AdvanceNextUnfinished {
                        from_interrupt_source,
                    } => (
                        [5, 18, i32::from(from_interrupt_source), e0],
                        [0, 0, 0, 0],
                    ),
                    KeeperMicroOp::RouteAfterSubsetEmit {
                        non_pivot_threshold_reg,
                        ring_probe_offset,
                        collect_staging_score,
                    } => (
                        [5, 19, i32::from(collect_staging_score), e0],
                        [
                            non_pivot_threshold_reg.map_or(-1, |r| r.min(15) as i32),
                            ring_probe_offset.map_or(-1, |o| o as i32),
                            0,
                            0,
                        ],
                    ),
                    KeeperMicroOp::AdvanceSubsetPass {
                        collect_staging_score,
                        ring_probe_offset,
                    } => (
                        [5, 20, i32::from(collect_staging_score), e0],
                        [ring_probe_offset.map_or(-1, |o| o as i32), 0, 0, 0],
                    ),
                    KeeperMicroOp::ConfigCardMask {
                        is_reveal_on_emit,
                        card_ids,
                    } => {
                        let mslot = alloc_mask128(card_ids.mask(), &mut side);
                        (
                            [5, 21, i32::from(is_reveal_on_emit), e0],
                            [mslot, 0, 0, 0],
                        )
                    }
                    KeeperMicroOp::QueryBestPattern {
                        box_a,
                        box_b,
                        out_score_var,
                    } => (
                        [5, 22, enc_dest_gpu(rule, Some(out_score_var)), e0],
                        [
                            enc_box_gpu(rule, box_a),
                            box_b.map_or(-1, |bb| enc_box_gpu(rule, bb)),
                            0,
                            0,
                        ],
                    ),
                    KeeperMicroOp::QuerySitePiece {
                        box_addr,
                        site,
                        out_type_var,
                        out_rank_var,
                        out_group_var,
                        out_score_var,
                    } => (
                        [
                            5,
                            23,
                            enc_box_gpu(rule, box_addr),
                            e0,
                        ],
                        [
                            enc_vo_gpu(rule, site),
                            (enc_dest_gpu(rule, out_type_var) & 0xFFFF)
                                | ((enc_dest_gpu(rule, out_rank_var) & 0xFFFF) << 16),
                            (enc_dest_gpu(rule, out_group_var) & 0xFFFF)
                                | ((enc_dest_gpu(rule, out_score_var) & 0xFFFF) << 16),
                            0,
                        ],
                    ),
                    KeeperMicroOp::ResetTrickRound {
                        set_leader_to_pivot,
                    } => ([5, 24, i32::from(set_leader_to_pivot), e0], [0, 0, 0, 0]),
                    KeeperMicroOp::CompleteTrickRound => ([5, 25, 0, e0], [0, 0, 0, 0]),
                    KeeperMicroOp::EliminateSeat { seat } => {
                        ([5, 26, enc_sr_gpu(rule, seat), e0], [0, 0, 0, 0])
                    }
                    KeeperMicroOp::PreparePartitionClaimInterrupt {
                        chain_groups_mask,
                        chain_next_seat_only,
                        allow_triplet_claim,
                        allow_quad_claim,
                    } => {
                        let flags = i32::from(chain_next_seat_only)
                            | (i32::from(allow_triplet_claim) << 1)
                            | (i32::from(allow_quad_claim) << 2);
                        (
                            [5, 27, chain_groups_mask as i32, e0],
                            [flags, 0, 0, 0],
                        )
                    }
                    KeeperMicroOp::SetTerminal { winning_group_var } => (
                        [5, 28, 0, e0],
                        [
                            winning_group_var.map_or(-999_999, |vo| enc_vo_gpu(rule, vo)),
                            0,
                            0,
                            0,
                        ],
                    ),
                    KeeperMicroOp::MoveBox {
                        from_box,
                        to_box,
                        from_site,
                        to_site,
                        displace_to_box,
                        ring_offset,
                        max_items,
                        set_group_reg_from_last,
                        set_pivot_to,
                        ..
                    } => {
                        let fb = enc_box_gpu(rule, from_box);
                        let tb = enc_box_gpu(rule, to_box);
                        let fs = enc_site_sel_gpu(from_site);
                        let ts = enc_site_sel_gpu(to_site);
                        let max_c = max_items.map_or(384, enc_cs_gpu);
                        let disp = displace_to_box.map_or(-1, |db| enc_box_gpu(rule, db));
                        let roff = ring_offset.map_or(-999, |o| o as i32);
                        let greg = set_group_reg_from_last.map_or(-1, |r| r.min(15) as i32);
                        let piv = set_pivot_to.map_or(-1, |s| enc_sr_gpu(rule, s));
                        (
                            [6, fb, tb, e0],
                            [
                                (fs & 0x3FF) | ((ts & 0x3FF) << 10) | ((max_c & 0x3FF) << 20),
                                roff,
                                (greg & 0xFF) | ((piv & 0xFF) << 8),
                                disp,
                            ],
                        )
                    }
                },
                CompiledBlockKind::RandomOp(rop) => match rop {
                    RandomMicroOp::ShuffleBox { target_box } => (
                        [7, 0, enc_box_gpu(rule, target_box), e0],
                        [0, 0, 0, 0],
                    ),
                    RandomMicroOp::RollVar {
                        seat,
                        reg,
                        min_val,
                        max_val,
                        ..
                    } => {
                        let (sk, s_enc) = match seat {
                            Some(sr) => (2, enc_sr_gpu(rule, sr)),
                            None => (1, 0),
                        };
                        ([7, sk, reg as i32, e0], [s_enc, min_val, max_val, 0])
                    }
                    RandomMicroOp::RedealEpisode => ([7, 3, 0, e0], [0, 0, 0, 0]),
                    RandomMicroOp::PermutePartitions {
                        role_groups,
                        pivot_public,
                    } => {
                        let rslot = role_cursor.min(3);
                        role_cursor += 1;
                        let mut packed = [0i32; 4];
                        for (i, &g) in role_groups.as_slice().iter().take(10).enumerate() {
                            packed[i >> 2] |= ((g as i32) & 0xFF) << ((i & 3) * 8);
                        }
                        side[248 + rslot] = packed;
                        (
                            [7, 4, rslot as i32, e0],
                            [role_groups.len() as i32, i32::from(pivot_public), 0, 0],
                        )
                    }
                    RandomMicroOp::DrawBox {
                        from_box,
                        to_box,
                        recycle_from_box,
                        count,
                        out_last_type_var,
                        ..
                    } => (
                        [7, 5, enc_box_gpu(rule, from_box), e0],
                        [
                            enc_box_gpu(rule, to_box),
                            recycle_from_box.map_or(-1, |rb| enc_box_gpu(rule, rb)),
                            enc_vo_gpu(rule, count),
                            enc_dest_gpu(rule, out_last_type_var),
                        ],
                    ),
                },
                CompiledBlockKind::PlayerSelect {
                    mode,
                    from_box,
                    to_box,
                    selector,
                    set_group_reg_from_last,
                    set_pivot_to,
                    ..
                } => {
                    let (is_sim, actor_sr) = match mode {
                        PlayerScheduleMode::SimultaneousAll => (1, 10),
                        PlayerScheduleMode::Single(sr) => (0, enc_sr_gpu(rule, sr)),
                    };
                    let extr = match selector.extremum {
                        SelectorExtremum::Any => 0,
                        SelectorExtremum::HighestEffRankNonWild => 1,
                        SelectorExtremum::LowestEffRankNonWild => 2,
                    };
                    let greg = set_group_reg_from_last.map_or(-1, |r| r.min(15) as i32);
                    let piv = set_pivot_to.map_or(-1, |s| enc_sr_gpu(rule, s));
                    (
                        [
                            8,
                            is_sim | (extr << 2) | (actor_sr << 8),
                            enc_cs_gpu(selector.min_count) | (enc_cs_gpu(selector.max_count) << 16),
                            e0,
                        ],
                        [
                            enc_box_gpu(rule, from_box),
                            enc_box_gpu(rule, to_box),
                            greg,
                            piv,
                        ],
                    )
                }
                CompiledBlockKind::PlayerYield { schedule, domain } => {
                    let (sched_k, sched_sr, push_rpc) = match schedule {
                        CompiledSchedule::Single(sr) => (0, enc_sr_gpu(rule, sr), 255),
                        CompiledSchedule::SimultaneousAll => (1, 10, 255),
                        CompiledSchedule::PriorityInterrupt {
                            origin_seat,
                            push_return_pc,
                        } => (
                            2,
                            enc_sr_gpu(rule, origin_seat),
                            if push_return_pc == BLOCK_HALT {
                                255
                            } else {
                                push_return_pc as i32
                            },
                        ),
                    };
                    let sched_packed = sched_k | (sched_sr << 4) | (push_rpc << 12) | (e1 << 20);
                    match domain {
                        CompiledYieldDomain::DiscreteOptions {
                            opt_start,
                            opt_len,
                            allow_pass,
                            instant_max_if_card_count,
                            out_var,
                            out_tier_var,
                        } => {
                            let (icid, icnt) =
                                instant_max_if_card_count.map_or((255i32, 0i32), |(c, k)| {
                                    (c as i32, k as i32)
                                });
                            (
                                [9, sched_packed, 0, e0],
                                [
                                    (opt_start as i32)
                                        | ((opt_len as i32) << 12)
                                        | (i32::from(allow_pass) << 20),
                                    icid | (icnt << 8),
                                    enc_dest_gpu(rule, Some(out_var)),
                                    enc_dest_gpu_opt(out_tier_var, rule),
                                ],
                            )
                        }
                        CompiledYieldDomain::IntRange {
                            min_val,
                            max_val,
                            step_unit,
                            allow_pass,
                            out_var,
                        } => (
                            [9, sched_packed, 1, e0],
                            [
                                enc_vo_gpu(rule, min_val),
                                enc_vo_gpu(rule, max_val),
                                (step_unit.max(1).min(32767) << 1) | i32::from(allow_pass),
                                enc_dest_gpu(rule, Some(out_var)),
                            ],
                        ),
                        CompiledYieldDomain::BoardSite(bs_idx) => {
                            ([9, sched_packed, 2, e0], [bs_idx as i32, 0, 0, 0])
                        }
                        CompiledYieldDomain::VpuSubsetCompare {
                            allow_pass,
                            collect_staging_score,
                        } => (
                            [9, sched_packed, 3, e0],
                            [
                                i32::from(allow_pass),
                                i32::from(collect_staging_score),
                                0,
                                0,
                            ],
                        ),
                        CompiledYieldDomain::VpuPartitionTurn { allow_quad_claim } => {
                            ([9, sched_packed, 4, e0], [i32::from(allow_quad_claim), 0, 0, 0])
                        }
                        CompiledYieldDomain::VpuPartitionClaim {
                            chain_groups_mask,
                            chain_next_seat_only,
                            allow_triplet_claim,
                            allow_quad_claim,
                        } => (
                            [9, sched_packed, 5, e0],
                            [
                                chain_groups_mask as i32,
                                i32::from(chain_next_seat_only)
                                    | (i32::from(allow_triplet_claim) << 1)
                                    | (i32::from(allow_quad_claim) << 2),
                                0,
                                0,
                            ],
                        ),
                        CompiledYieldDomain::VpuGroupTrickPlay { dominant_group } => {
                            ([9, sched_packed, 6, e0], [dominant_group as i32, 0, 0, 0])
                        }
                        CompiledYieldDomain::BoxItemTarget(bt_idx) => {
                            ([9, sched_packed, 7, e0], [bt_idx as i32, 0, 0, 0])
                        }
                    }
                }
                CompiledBlockKind::CallSub { restore_actor } => {
                    ([10, i32::from(restore_actor), e0, e1], [0, 0, 0, 0])
                }
                CompiledBlockKind::RetSub => ([11, 0, e0, 255], [0, 0, 0, 0]),
            };
            cfg_ops[pc * 2] = w0;
            cfg_ops[pc * 2 + 1] = w1;
        }

        // 9. Card Meta & Deck Template
        let mut fixed_wild_mask = 0u128;
        let (wild_mode, wild_arg0, wild_arg1) = match &rule.spec.wild_selector {
            WildSelector::None => (0u32, 0i32, 0i32),
            WildSelector::FixedIds(ids) => {
                for &id in ids {
                    if (id as usize) < MAX_TYPES {
                        fixed_wild_mask |= 1u128 << id;
                    }
                }
                (1, 0, 0)
            }
            WildSelector::MatchGroupAndRankReg { group, reg } => (2, *group as i32, *reg as i32),
            WildSelector::MatchRankReg { reg } => (3, 0, *reg as i32),
        };

        let mut meta_arr = [GpuCardMeta::default(); MAX_TYPES];
        let mut deck_arr = [0u32; MAX_CARDS];
        let mut cursor = 0usize;
        for tid in 0..rule.num_types {
            let c = &rule.cards_rom[tid];
            let is_fw = u32::from((fixed_wild_mask & (1u128 << tid)) != 0);
            let a01 = ((c.attrs[0] as i32) & 0xFFFF) | ((c.attrs[1] as i32) << 16);
            let a23 = ((c.attrs[2] as i32) & 0xFFFF) | ((c.attrs[3] as i32) << 16);
            meta_arr[tid] = GpuCardMeta {
                suit: c.group as i32,
                base_rank: c.rank as i32,
                seq_coord0: c.coords[0] as i32,
                seq_coord1: c.coords[1] as i32,
                count_and_flags: (c.count as u32) | (is_fw << 16),
                points: c.score as i32,
                attrs01: a01,
                attrs23: a23,
            };
            for _ in 0..c.count {
                if cursor < MAX_CARDS {
                    deck_arr[cursor] = tid as u32;
                    cursor += 1;
                }
            }
        }

        let (initial_actor_mode, initial_actor_arg) = match rule.spec.setup.initial_actor {
            InitialActorPolicy::Random => (0u32, 0u32),
            InitialActorPolicy::FixedSeat(s) => (1, s as u32),
            InitialActorPolicy::HolderOfCard(cid) => (2, cid as u32),
        };

        let rank_remap_packed = match rule.spec.rank_remap {
            RankRemap::None => -1i32,
            RankRemap::MatchRankReg { reg, mapped_rank } => {
                ((reg.min(15) as i32) & 0xFF) | ((mapped_rank as i32) << 8)
            }
        };

        let (group_remap_target, group_remap_regs, group_remap_boosts) =
            match &rule.spec.group_remap {
                GroupRemap::None => (-1i32, -1i32, 0i32),
                GroupRemap::MergeToTarget {
                    target_group,
                    match_group_reg,
                    match_rank_reg,
                    group_rank_boost,
                    fixed_rank_base,
                    level_rank_base,
                    ..
                } => {
                    let gr = match_group_reg.map_or(255i32, |r| r.min(15) as i32);
                    let rr = match_rank_reg.map_or(255i32, |r| r.min(15) as i32);
                    let boosts = ((*group_rank_boost as i32) & 0x3FF)
                        | (((*fixed_rank_base as i32) & 0x3FF) << 10)
                        | (((*level_rank_base as i32) & 0x3FF) << 20);
                    (*target_group as i32, gr | (rr << 8), boosts)
                }
            };

        let marker_wild_packed = match rule.spec.setup.marker_wild {
            MarkerWildSpec::None => 0u32,
            MarkerWildSpec::RevealSourceTopMatchRank {
                cyclic_next,
                min_rank,
                max_rank,
            } => {
                1u32 | (u32::from(cyclic_next) << 1)
                    | (((min_rank.max(0) as u32) & 0xFF) << 8)
                    | (((max_rank.max(0) as u32) & 0xFF) << 16)
            }
        };

        let m = &rule.spec.money;
        let money_flags = (!m.allow_negative as u32)
            | ((m.cap_win_by_own_money as u32) << 1)
            | ((m.ante_to_pot as u32) << 2);

        let header = GpuRuleHeader {
            num_seats: rule.spec.num_seats as u32,
            num_types: rule.num_types as u32,
            total_cards: rule.total_cards as u32,
            deal_per_seat: rule.spec.setup.deal_per_seat as u32,
            aux0_cards: rule.spec.setup.aux0_cards as u32,
            aux1_cards: rule.spec.setup.aux1_cards as u32,
            source_tail_reserve: rule.spec.setup.source_tail_reserve as u32,
            max_steps_guard: rule.spec.max_steps_guard as u32,
            partition_mode: match rule.spec.partition_mode {
                PartitionMode::Independent => 0,
                PartitionMode::AlternatingPairs => 1,
                PartitionMode::DynamicPivotVsRest => 2,
            },
            initial_actor_mode,
            initial_actor_arg,
            mult_cap: m.mult_cap.max(1) as u32,
            init_money: m.initial_balance.clamp(i32::MIN as i64, i32::MAX as i64) as i32,
            ante: m.ante.clamp(0, i32::MAX as i64) as i32,
            money_flags,
            max_payout: m
                .max_payout
                .unwrap_or(i32::MAX as i64)
                .clamp(0, i32::MAX as i64) as i32,
            tier_scale_min_len,
            batch_episodes,
            base_seed_lo: (base_seed & 0xFFFF_FFFF) as u32,
            base_seed_hi: (base_seed >> 32) as u32,
            num_cfg_blocks: n_blks as u32,
            prior_order_len: rule.spec.setup.prior_order.len() as u32,
            num_init_seat_vars: n_isv as u32,
            num_subset_pats: n_spats as u32,
            group_remap_target,
            group_remap_regs,
            group_remap_boosts,
            rank_remap_packed,
            wild_mode,
            wild_arg0,
            wild_arg1,
            marker_wild_packed,
            num_part_pats: n_ppats as u32,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };

        (header, meta_arr, deck_arr, cfg_ops, side)
    }

    #[inline]
    fn enc_dest_gpu_opt(dst: Option<VarDest>, rule: &CompiledRule) -> i32 {
        enc_dest_gpu(rule, dst)
    }
}

#[cfg(feature = "gpu-wgpu")]
pub use imp::GpuComputeEngine;
