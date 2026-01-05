"""
Copyright 2011-2023 Dustin Lang (Perimeter Institute) & David W. Hogg (NYU/Flatiron)
Licensed under GPLv2; see LICENSE for details.

Modified by: Xiazhao ZHANG
Modified date: 2026-01-05
Modified content: Added CUDA-based GPU acceleration logic, optimized the original CPU serial computing process.
"""

from __future__ import print_function
from .lsqr_optimizer import LsqrOptimizer
import numpy as np
import cupy as cp

logverb = print
logmsg  = print

class ConstrainedOptimizer(LsqrOptimizer):

    def __init__(self, *args, **kwargs):
        super(ConstrainedOptimizer, self).__init__(*args, **kwargs)
        self.stepLimited = False
    
    def optimize_loop(self, tractor, dchisq=0., steps=50,
                      dchisq_limited=1e-6, **kwargs):
        # print()
        # print('Optimize_loop:')
        # for s in tractor.catalog:
        #     print(s)
        R = {}
        self.hit_limit = False
        self.last_step_hit_limit = False
        for step in range(steps):
            #print('Optimize_loop: step', step)
            self.stepLimited = False
            dlnp,_,_ = self.optimize(tractor, **kwargs)
            #print('Optimize_loop: step', step, 'dlnp', dlnp, 'hit limit:',
            #      self.hit_limit, 'step limit:', self.stepLimited)
            #for s in tractor.catalog:
            #    print(s)

            if not self.stepLimited and dlnp <= dchisq:
                alphas_np = np.concatenate([
                    2.0 ** np.arange(-10, 1),
                    [np.sqrt(2.0), 2.0]
                ])
                alphas = cp.asarray(alphas_np, dtype=cp.float64)
                break
            if self.stepLimited and dlnp <= dchisq_limited:
                break
        R.update(steps=step)
        R.update(hit_limit=self.last_step_hit_limit,
                 ever_hit_limit=self.hit_limit)
        return R

    def tryUpdates(self, tractor, X, alphas=None):
        # 1. Remove global bailout, change to local variable (key: avoid state pollution)
        bailout = False  # Local initialization, independent for each call
        if alphas is None:
            # Keep alpha generation logic unchanged, but ensure consistency with CPU version numerical values
            alphas_np = np.concatenate([
                2.0 ** np.arange(-10, 1),
                [np.sqrt(2.0), 2.0]
            ])
            alphas = cp.asarray(alphas_np, dtype=cp.float64)

        pBefore = tractor.getLogProb()
        pBest = pBefore
        alphaBest = None
        p0 = cp.asarray(tractor.getParams())
        X_gpu = cp.asarray(X, dtype=cp.float64)  # Ensure X has same precision as p0

        # 2. Process boundary arrays (keep original logic, but optimize None replacement method)
        lowers_np = np.array(tractor.getLowerBounds(), dtype=np.float64)
        uppers_np = np.array(tractor.getUpperBounds(), dtype=np.float64)
        maxsteps_np = np.array(tractor.getMaxStep(), dtype=np.float64)
        # Replace None with extreme values (avoid using "== None", use np.isnan for safety)
        lowers_np = np.where(np.isnan(lowers_np) | (lowers_np is None), -np.inf, lowers_np)
        uppers_np = np.where(np.isnan(uppers_np) | (uppers_np is None), np.inf, uppers_np)
        maxsteps_np = np.where(np.isnan(maxsteps_np) | (maxsteps_np is None), np.inf, maxsteps_np)
        # Convert to CuPy arrays
        lowers = cp.asarray(lowers_np, dtype=cp.float64)
        uppers = cp.asarray(uppers_np, dtype=cp.float64)
        maxsteps = cp.asarray(maxsteps_np, dtype=cp.float64)

        for alpha in alphas:
            # 3. Calculate initial pa (consistent with CPU version "pa = [p + alpha*d ...]")
            pa = p0 + alpha * X_gpu
            step_hit_limit = False
            maxalpha = alpha

            # 4. Lower bound check (align with CPU version parameter-by-parameter logic, GPU parallel implementation)
            below_lower = pa < lowers
            if cp.any(below_lower):
                # Only process parameters where X_gpu != 0 (avoid division by zero)
                valid = X_gpu != 0
                if cp.any(valid):
                    a_lower = (lowers[valid] - p0[valid]) / X_gpu[valid]
                    # Only take a_lower corresponding to parameters below lower bound
                    a_lower_valid = a_lower[below_lower[valid]]
                    if len(a_lower_valid) > 0:
                        maxalpha = cp.min(cp.append(maxalpha, a_lower_valid))
                step_hit_limit = True
                self.hit_limit = True  # Consistent with CPU version, trigger hit_limit

            # 5. Upper bound check (symmetric with lower bound logic)
            above_upper = pa > uppers
            if cp.any(above_upper):
                valid = X_gpu != 0
                if cp.any(valid):
                    a_upper = (uppers[valid] - p0[valid]) / X_gpu[valid]
                    a_upper_valid = a_upper[above_upper[valid]]
                    if len(a_upper_valid) > 0:
                        maxalpha = cp.min(cp.append(maxalpha, a_upper_valid))
                step_hit_limit = True
                self.hit_limit = True

            # 6. Step size limit (align with CPU version: only adjust maxalpha, don't directly set bailout)
            step_exceeds = alpha * cp.abs(X_gpu) > maxsteps
            if cp.any(step_exceeds):
                valid = X_gpu != 0
                if cp.any(valid):
                    a_step = maxsteps[valid] / cp.abs(X_gpu[valid])
                    a_step_valid = a_step[step_exceeds[valid]]
                    if len(a_step_valid) > 0:
                        maxalpha = cp.min(cp.append(maxalpha, a_step_valid))
                self.stepLimited = True  # Consistent with CPU version, only set stepLimited

            # 7. Align with CPU version: update alpha and set bailout when maxalpha < alpha
            if maxalpha < alpha:
                alpha = maxalpha  # Key: update alpha to maxalpha (GPU version was previously missing this)
                bailout = True  # Only set bailout at this point, consistent with CPU version
                # Clamp parameters one by one (avoid potential differences with cp.clip, align with CPU version logic)
                pa_clamped = []
                for p, d, l, u in zip(p0.get(), X, lowers.get(), uppers.get()):
                    x = p + alpha * d
                    if l is not None and not np.isinf(l) and x < l:
                        x = l
                    if u is not None and not np.isinf(u) and x > u:
                        x = u
                    pa_clamped.append(x)
                pa_clamped = cp.asarray(pa_clamped, dtype=cp.float64)
            else:
                # No need to clamp, use initial pa directly
                pa_clamped = pa

            # 8. Apply corrected parameters (consistent with CPU version)
            tractor.setParams(cp.asnumpy(pa_clamped))
            pAfter = tractor.getLogProb()

            # 9. Align with CPU version: check if pAfter is valid
            if not np.isfinite(pAfter):
                logmsg('  Got bad log-prob', pAfter)
                break

            # 10. Align with CPU version: break when pAfter gets worse (key: avoid selecting worse alpha)
            if pAfter < (pBest - 1.):
                break

            # 11. Update optimal step (consistent with CPU version)
            if pAfter > pBest:
                alphaBest = alpha  # At this point alpha has been updated to maxalpha, consistent with CPU version
                pBest = pAfter
                self.last_step_hit_limit = step_hit_limit

            # 12. Align with CPU version: break when bailout
            if bailout:
                break

        # 13. Roll back when no optimal step (consistent with CPU version)
        if alphaBest is None:
            tractor.setParams(cp.asnumpy(p0))
            return 0., 0.

        # 14. Apply optimal step (consistent with CPU version)
        pa_final = p0 + alphaBest * X_gpu
        tractor.setParams(cp.asnumpy(pa_final))
        return pBest - pBefore, alphaBest
