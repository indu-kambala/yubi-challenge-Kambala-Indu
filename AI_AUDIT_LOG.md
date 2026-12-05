# AI Assistance Audit Log

## Tools Used
- Antigravity coding assistant (architecture scaffolding, simulator, agent math, test authoring, and diagnostic analysis)

## Real Bug Documented: Symmetric Toxicity Choking & Fair-Value Lag

### 1. What Went Wrong
During Phase 3, the initial `GlassBoxAgent` applied toxicity defense **symmetrically** to both sides of the book:
- When a toxic fill occurred (e.g., the agent bought at \$100.00 and the market moved down to \$99.85, leaving `inventory = +1.0`), `toxicity` spiked.
- The agent then shrank **both** `bid_size` and `ask_size` down toward `0.25` and widened **both** `bid_half` and `ask_half` by the full `tox_spread`.
- Simultaneously, `fv_alpha = 0.60` damped every normal price change by 40%, adding artificial quote lag.

### 2. How It Was Found
Running the exact 4-way PnL decomposition on dev seeds `1000–1099` showed that even after reducing fill-time adverse selection from `-77.59` (Baseline) to `-10.72` (GlassBox), the largest drag in the `harsh` setting was **inventory holding loss (`-13.74`)**, and in `normal` markets inventory holding loss (`-6.30`) erased almost half of the earned spread (`+13.40`). Inspecting the post-fill quote logic revealed why: shrinking and widening the **unwinding** side (`ask` when long, `bid` when short) trapped losing inventory for multiple ticks instead of offloading it.

### 3. Diagnosis & Fix
- **Fix 1 (Asymmetric Unwind Protection):** Toxicity now widens and shrinks **only the inventory-increasing side** (`bid` when `inventory > 0.5`, `ask` when `inventory < -0.5`), while keeping the inventory-reducing side at full `base_size` and `0.25 * tox_spread` widening.
- **Fix 2 (Low-Lag Clipped Fair Value):** Raised `fv_alpha` to `0.95` with `fv_clip_sigma = 2.5` (and `vol_spread_mult = 1.40`, `gamma = 0.70`) so normal diffusion is tracked without lag while extreme spoof spikes remain clipped.
- Verified via `test_glassbox_asymmetric_unwind_preserves_exit_size` and multi-seed evaluation on unseen seeds `5000–5099`.
