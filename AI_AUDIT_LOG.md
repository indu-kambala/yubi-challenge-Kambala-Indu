# AI Assistance Audit Log

## Tools Used
- Antigravity coding assistant (architecture scaffolding, simulator, agent math, risk/explainability modules, dashboard, and tests)

## Real Bugs Documented & Fixed

### Bug 1: Symmetric Toxicity Choking & Fair-Value Lag (Phase 3)
- **What went wrong:** The initial `GlassBoxAgent` applied toxicity widening and `0.25` size shrinking **symmetrically** to both sides after toxic fills, while `fv_alpha = 0.60` damped every normal price move by 40%.
- **How it was found:** Exact 4-way PnL decomposition on dev seeds `1000–1099` showed inventory holding loss (`-13.74` in Harsh, `-6.30` in Normal) was the largest drag because choking the unwinding side trapped losing positions.
- **Fix:** Asymmetric unwind protection (widen/shrink only the risk-increasing side while keeping the unwinding side full-size) and low-lag clipped EWMA (`fv_alpha = 0.95`, `fv_clip_sigma = 2.5`), verified by `test_glassbox_asymmetric_unwind_preserves_exit_size`.

### Bug 2: Conditional RNG Coupling Desynchronizing Dual-Bot Simulators (Phase 6)
- **What went wrong:** In `AdversarialMarketSimulator._simulate_orders`, the background market tape print (`if not fills and rng.random() < 0.35`) only consumed RNG draws when `fills` was empty, sharing one `self._rng` with `_advance_fair_value`.
- **How it was found:** `test_dual_replay_session_sync_and_explanations` failed immediately (`100.01 != 99.95`) because Baseline and GlassBox received different fill counts and therefore drifted onto different latent price paths on the same seed.
- **Fix:** Split `self._price_rng` (exogenous fair value, jumps, spoofs, public mid noise) from `self._flow_rng` and consumed background tape random draws unconditionally so both bots see bit-for-bit identical prices and order streams.
