use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

/// Simulation configuration parameters.
struct SimParams {
    l: usize,
    steps: usize,
    n_imp: f64,
    n_w_per_dir: f64,
    p_back: f64,
    p_fwd: f64,
    p_turn: f64,
    p_u: f64,
    seed: u64,
    output_path: &'static str,
}

/// State of an individual walker on the 2D lattice.
#[derive(Clone, Copy)]
struct Walker {
    x: usize,
    y: usize,
    ux: i64,
    uy: i64,
    ux0: i64,
    uy0: i64,
    dir: u8,
    vx0: i64,
    vy0: i64,
}

/// Instantaneous ensemble observables at a given time step.
struct Observables {
    step: usize,
    msd: f64,
    vacf: f64,
    px: i64,
    py: i64,
}

/// Deterministic xorshift64* pseudo-random number generator.
struct Rng {
    state: u64,
}

impl Rng {
    /// Creates a new RNG instance from a seed.
    ///
    /// Inputs:
    /// - `seed`: Initial 64-bit seed value (zero is remapped to a nonzero constant).
    ///
    /// Outputs:
    /// - Returns an initialized `Rng`.
    fn new(seed: u64) -> Self {
        let initial = if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed };
        Self { state: initial }
    }

    /// Generates the next pseudo-random 64-bit unsigned integer.
    ///
    /// Inputs:
    /// - `&mut self`: Mutable reference to the RNG state.
    ///
    /// Outputs:
    /// - Returns a pseudo-random `u64`.
    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Generates a uniform pseudo-random floating-point number in `[0.0, 1.0)`.
    ///
    /// Inputs:
    /// - `&mut self`: Mutable reference to the RNG state.
    ///
    /// Outputs:
    /// - Returns a uniform `f64` in `[0.0, 1.0)`.
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)
    }

    /// Generates a uniform pseudo-random index in `[0, upper)`.
    ///
    /// Inputs:
    /// - `&mut self`: Mutable reference to the RNG state.
    /// - `upper`: Exclusive upper bound (must be greater than 0).
    ///
    /// Outputs:
    /// - Returns a `usize` in `[0, upper)`.
    fn next_usize(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }

    /// Performs an in-place Fisher-Yates shuffle on a slice.
    ///
    /// Inputs:
    /// - `&mut self`: Mutable reference to the RNG state.
    /// - `slice`: Mutable slice to shuffle.
    ///
    /// Outputs:
    /// - Modifies `slice` in place.
    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.next_usize(i + 1);
            slice.swap(i, j);
        }
    }
}

/// Maps a discrete direction index to a 2D unit velocity vector.
///
/// Inputs:
/// - `dir`: Direction code (`0 = N`, `1 = E`, `2 = S`, `3 = W`).
///
/// Outputs:
/// - Returns `(vx, vy)` as `(i64, i64)`.
fn dir_to_vec(dir: u8) -> (i64, i64) {
    match dir {
        0 => (0, 1),
        1 => (1, 0),
        2 => (0, -1),
        3 => (-1, 0),
        _ => unreachable!(),
    }
}

/// Returns the opposite discrete direction.
///
/// Inputs:
/// - `dir`: Direction code (`0..4`).
///
/// Outputs:
/// - Returns the 180-degree reversed direction code.
fn opposite_dir(dir: u8) -> u8 {
    dir ^ 2
}

/// Returns one of the two directions perpendicular to `dir`, chosen uniformly.
///
/// Inputs:
/// - `dir`: Incoming direction code (`0..4`).
/// - `rng`: Mutable RNG reference.
///
/// Outputs:
/// - Returns a perpendicular direction code (`0..4`).
fn random_perpendicular(dir: u8, rng: &mut Rng) -> u8 {
    let base = (dir + 1) & 3;
    if rng.next_f64() < 0.5 {
        base
    } else {
        opposite_dir(base)
    }
}

/// Initializes static point impurities across the `l x l` lattice.
///
/// Inputs:
/// - `l`: Linear lattice size.
/// - `n_imp`: Probability that any given site hosts an impurity.
/// - `rng`: Mutable RNG reference.
///
/// Outputs:
/// - Returns a flat `Vec<bool>` of length `l * l`.
fn initialize_impurities(l: usize, n_imp: f64, rng: &mut Rng) -> Vec<bool> {
    (0..l * l).map(|_| rng.next_f64() < n_imp).collect()
}

/// Initializes walkers uniformly across lattice sites and directions.
///
/// Inputs:
/// - `l`: Linear lattice size.
/// - `n_w_per_dir`: Expected number of walkers per site per direction.
/// - `rng`: Mutable RNG reference.
///
/// Outputs:
/// - Returns a `Vec<Walker>` containing all initialized walkers.
fn initialize_walkers(l: usize, n_w_per_dir: f64, rng: &mut Rng) -> Vec<Walker> {
    let count = (n_w_per_dir * 4.0 * (l * l) as f64).round() as usize;
    let mut walkers = Vec::with_capacity(count);
    for _ in 0..count {
        let x = rng.next_usize(l);
        let y = rng.next_usize(l);
        let dir = rng.next_usize(4) as u8;
        let (vx0, vy0) = dir_to_vec(dir);
        walkers.push(Walker {
            x,
            y,
            ux: x as i64,
            uy: y as i64,
            ux0: x as i64,
            uy0: y as i64,
            dir,
            vx0,
            vy0,
        });
    }
    walkers
}

/// Scatters a single walker off a static impurity site.
///
/// Inputs:
/// - `walker`: Mutable reference to the walker at the impurity site.
/// - `p_back`: Backscattering probability; remaining probability is split equally among the other 3 directions.
/// - `p_fwd`: Forward probability; remaining probability is split equally among the other 2 directions.
/// - `rng`: Mutable RNG reference.
///
/// Outputs:
/// - Updates `walker.dir` in place.
fn scatter_impurity(walker: &mut Walker, p_back: f64, p_fwd: f64, rng: &mut Rng) {
    let r = rng.next_f64();
    let d = walker.dir;

    if r < p_back {
        walker.dir = opposite_dir(d);
    } else if r < p_back + p_fwd {
        walker.dir = d;
    } else {
        let p_other = (1.0 - p_back - p_fwd) / 2.0;
        if r < p_back + p_fwd + p_other {
            walker.dir = (d + 1) & 3;
        } else {
            walker.dir = (d + 3) & 3;
        }
    }
}

/// Applies the pairwise collision rule between two walkers at the same site.
///
/// Inputs:
/// - `w1`: Mutable reference to the first walker.
/// - `w2`: Mutable reference to the second walker.
/// - `p_turn`: Probability that a head-on pair scatters 90 degrees onto the perpendicular axis.
/// - `p_u`: Umklapp probability that a nonzero-momentum pair (90-degree or same-direction) reverses both velocities.
/// - `rng`: Mutable RNG reference.
///
/// Outputs:
/// - Updates `w1.dir` and `w2.dir` in place.
fn collide_pair(w1: &mut Walker, w2: &mut Walker, p_turn: f64, p_u: f64, rng: &mut Rng) {
    let d1 = w1.dir;
    let d2 = w2.dir;
    if opposite_dir(d1) == d2 {
        if rng.next_f64() < p_turn {
            let out1 = random_perpendicular(d1, rng);
            w1.dir = out1;
            w2.dir = opposite_dir(out1);
        }
    } else if rng.next_f64() < p_u {
        w1.dir = opposite_dir(d1);
        w2.dir = opposite_dir(d2);
    }
}

/// Advances all walkers by one lattice step with periodic boundary conditions.
///
/// Inputs:
/// - `walkers`: Mutable slice of all walkers.
/// - `l`: Linear lattice size.
///
/// Outputs:
/// - Updates wrapped `(x, y)` and unwrapped `(ux, uy)` coordinates in place.
fn stream_walkers(walkers: &mut [Walker], l: usize) {
    let l_i64 = l as i64;
    for w in walkers.iter_mut() {
        let (vx, vy) = dir_to_vec(w.dir);
        w.ux += vx;
        w.uy += vy;
        w.x = ((w.x as i64 + vx).rem_euclid(l_i64)) as usize;
        w.y = ((w.y as i64 + vy).rem_euclid(l_i64)) as usize;
    }
}

/// Groups walker indices into flat spatial buckets indexed by `y * l + x`.
///
/// Inputs:
/// - `walkers`: Slice of all walkers.
/// - `l`: Linear lattice size.
/// - `buckets`: Mutable slice of index vectors of length `l * l`.
///
/// Outputs:
/// - Clears and repopulates `buckets` with walker indices for the current step.
fn bin_walkers(walkers: &[Walker], l: usize, buckets: &mut [Vec<usize>]) {
    for bucket in buckets.iter_mut() {
        bucket.clear();
    }
    for (idx, w) in walkers.iter().enumerate() {
        buckets[w.y * l + w.x].push(idx);
    }
}

/// Resolves impurity and pairwise walker-walker collisions across all lattice sites.
///
/// Inputs:
/// - `walkers`: Mutable slice of all walkers.
/// - `is_impurity`: Flat boolean slice indicating impurity sites.
/// - `buckets`: Mutable slice of per-site walker index lists.
/// - `params`: Reference to simulation parameters.
/// - `rng`: Mutable RNG reference.
///
/// Outputs:
/// - Updates walker directions in place.
fn resolve_collisions(
    walkers: &mut [Walker],
    is_impurity: &[bool],
    buckets: &mut [Vec<usize>],
    params: &SimParams,
    rng: &mut Rng,
) {
    for (site, bucket) in buckets.iter_mut().enumerate() {
        if bucket.is_empty() {
            continue;
        }
        if is_impurity[site] {
            for &idx in bucket.iter() {
                scatter_impurity(&mut walkers[idx], params.p_back, params.p_fwd, rng);
            }
        } else if bucket.len() >= 2 {
            rng.shuffle(bucket);
            let mut k = 0;
            while k + 1 < bucket.len() {
                let i = bucket[k];
                let j = bucket[k + 1];
                let (first, second) = if i < j {
                    let (left, right) = walkers.split_at_mut(j);
                    (&mut left[i], &mut right[0])
                } else {
                    let (left, right) = walkers.split_at_mut(i);
                    (&mut left[j], &mut right[0])
                };
                collide_pair(first, second, params.p_turn, params.p_u, rng);
                k += 2;
            }
        }
    }
}

/// Computes mean-squared displacement, velocity autocorrelation, and total momentum.
///
/// Inputs:
/// - `step`: Current simulation time step.
/// - `walkers`: Slice of all walkers.
///
/// Outputs:
/// - Returns an `Observables` struct containing ensemble-averaged quantities.
fn compute_observables(step: usize, walkers: &[Walker]) -> Observables {
    let n = walkers.len() as f64;
    let mut sum_r2 = 0.0;
    let mut sum_vv0 = 0.0;
    let mut px = 0i64;
    let mut py = 0i64;

    for w in walkers {
        let dx = (w.ux - w.ux0) as f64;
        let dy = (w.uy - w.uy0) as f64;
        sum_r2 += dx * dx + dy * dy;

        let (vx, vy) = dir_to_vec(w.dir);
        sum_vv0 += (vx * w.vx0 + vy * w.vy0) as f64;
        px += vx;
        py += vy;
    }

    Observables {
        step,
        msd: sum_r2 / n,
        vacf: sum_vv0 / n,
        px,
        py,
    }
}

/// Validates that simulation parameters are physically and numerically well-defined.
///
/// Inputs:
/// - `params`: Reference to simulation configuration parameters.
///
/// Outputs:
/// - Panics with a descriptive message if any constraint is violated.
fn validate_params(params: &SimParams) {
    assert!(params.l > 0, "Lattice size l must be positive");
    assert!(params.n_w_per_dir > 0.0, "n_w_per_dir must be positive");
    assert!(
        (0.0..=1.0).contains(&params.n_imp),
        "n_imp ({}) must be in [0.0, 1.0]",
        params.n_imp
    );
    assert!(
        params.p_back >= 0.0 && params.p_fwd >= 0.0 && params.p_back + params.p_fwd <= 1.0,
        "p_back ({}) + p_fwd ({}) must be in [0.0, 1.0]",
        params.p_back,
        params.p_fwd
    );
    assert!(
        (0.0..=1.0).contains(&params.p_turn),
        "p_turn ({}) must be in [0.0, 1.0]",
        params.p_turn
    );
    assert!(
        (0.0..=1.0).contains(&params.p_u),
        "p_u ({}) must be in [0.0, 1.0]",
        params.p_u
    );
}

/// Runs the full simulation and writes per-step observables to a CSV file.
///
/// Inputs:
/// - `params`: Reference to simulation configuration parameters.
///
/// Outputs:
/// - Returns `Ok(())` on success or an `std::io::Error` if file writing fails.
fn run_simulation(params: &SimParams) -> std::io::Result<()> {
    validate_params(params);

    let mut rng = Rng::new(params.seed);
    let is_impurity = initialize_impurities(params.l, params.n_imp, &mut rng);
    let mut walkers = initialize_walkers(params.l, params.n_w_per_dir, &mut rng);
    let mut buckets: Vec<Vec<usize>> = (0..params.l * params.l).map(|_| Vec::new()).collect();

    if let Some(parent) = Path::new(params.output_path).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let file = File::create(params.output_path)?;
    let mut writer = BufWriter::new(file);
    writeln!(writer, "step,msd,vacf,px,py")?;

    let obs0 = compute_observables(0, &walkers);
    writeln!(
        writer,
        "{},{:.6},{:.6},{},{}",
        obs0.step, obs0.msd, obs0.vacf, obs0.px, obs0.py
    )?;

    for step in 1..=params.steps {
        stream_walkers(&mut walkers, params.l);
        bin_walkers(&walkers, params.l, &mut buckets);
        resolve_collisions(&mut walkers, &is_impurity, &mut buckets, params, &mut rng);
        let obs = compute_observables(step, &walkers);
        writeln!(
            writer,
            "{},{:.6},{:.6},{},{}",
            obs.step, obs.msd, obs.vacf, obs.px, obs.py
        )?;
    }

    writer.flush()?;
    Ok(())
}

/// Entry point configuring default v1 parameters and invoking the simulation.
///
/// Inputs:
/// - None.
///
/// Outputs:
/// - Executes `run_simulation` and panics if an I/O error occurs.
fn main() {
    let params = SimParams {
        l: 128,
        steps: 5000,
        n_imp: 0.05,
        n_w_per_dir: 0.15,
        p_back: 0.25,
        p_fwd: 0.25,
        p_turn: 0.0,
        p_u: 0.0,
        seed: 42,
        output_path: "data/observables.csv",
    };

    run_simulation(&params).expect("Simulation failed");
}
