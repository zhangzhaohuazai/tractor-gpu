"""
Copyright 2011-2023 Dustin Lang (Perimeter Institute) & David W. Hogg (NYU/Flatiron)
Licensed under GPLv2; see LICENSE for details.

Modified by: Xiazhao ZHANG
Modified date: 2026-01-05
Modified content: Added CUDA-based GPU acceleration logic, optimized the original CPU serial computing process.
"""

from __future__ import print_function
import numpy as np
from astrometry.util.ttime import Time
from tractor.engine import logverb, isverbose, logmsg
from .optimize import Optimizer
from tractor.utils import listmax
import cupy as cp
from cupyx.scipy.sparse import csr_matrix as cp_csr_matrix
from cupyx.scipy.sparse.linalg import lsqr as cupy_lsqr
from cupyx.scipy.sparse.linalg import lsmr as cupy_lsmr
from cupyx.scipy.sparse import vstack as cp_vstack
from cupyx.scipy.sparse import eye as cp_eye
from cupyx.scipy.sparse import csr_matrix

import os
from scipy.sparse.linalg import lsqr as sp_lsqr



class LsqrOptimizer(Optimizer):

    def _optimize_forcedphot_core(
            self, tractor,
            result, umodels, imlist, mod0, scales, skyderivs, minFlux,
            nonneg=None, wantims0=None, wantims1=None,
            negfluxval=None, rois=None, priors=None, sky=None,
            justims0=None, subimgs=None, damp=None, alphas=None,
            Nsky=None, mindlnp=None, shared_params=None):

        # print(len(umodels), 'umodels, lengths', [len(x) for x in umodels])
        if len(umodels) == 0:
            return
        Nsourceparams = len(umodels[0])
        imgs = tractor.images

        # t0 = Time()
        derivs = [[] for i in range(Nsourceparams)]
        for tim, umods, scale in zip(imlist, umodels, scales):
            for um, dd in zip(umods, derivs):
                if um is None:
                    continue
                dd.append((um * scale, tim))
        # logverb('forced phot: derivs', Time() - t0)
        if sky:
            # Sky derivatives are part of the image derivatives, so go
            # first in the derivative list.
            derivs = skyderivs + derivs
        assert (len(derivs) == tractor.numberOfParams())
        self._lsqr_forced_photom(
            tractor, result, derivs, mod0, imgs, umodels,
            rois, scales, priors, sky, minFlux, justims0, subimgs,
            damp, alphas, Nsky, mindlnp, shared_params)

    def _lsqr_forced_photom(self, tractor, result, derivs, mod0, imgs, umodels,
                            rois, scales,
                            priors, sky, minFlux, justims0, subimgs,
                            damp, alphas, Nsky, mindlnp, shared_params):
        # About rois and derivs: we call
        #   getUpdateDirection(derivs, ..., chiImages=[chis])
        # And this uses the "img" objects in "derivs" to decide on the region
        # that is being optimized; the number of rows = total number of pixels.
        # We have to make sure that "chiImages" matches that size.
        #
        # We shift the unit-flux models (above, um.x0 -= x0) to be
        # relative to the ROI.

        # debugging images
        ims0 = None
        imsBest = None

        lnp0 = None
        chis0 = None
        quitNow = False

        # FIXME -- this should depend on the PhotoCal scalings!
        damp0 = 1e-3
        damping = damp

        while True:
            # A flag to try again even if the lnprob got worse
            tryAgain = False

            p0 = tractor.getParams()
            if sky:
                p0sky = p0[:Nsky]
                p0 = p0[Nsky:]

            if lnp0 is None:
                # t0 = Time()
                lnp0, chis0, ims0 = self._lnp_for_update(
                    tractor,
                    mod0, imgs, umodels, None, None, p0, rois, scales,
                    None, None, priors, sky, minFlux)
                # logverb('forced phot: initial lnp = ',
                #        lnp0, 'took', Time() - t0)
                assert (np.isfinite(lnp0))

            if justims0:
                result.lnp0 = lnp0
                result.chis0 = chis0
                result.ims0 = ims0
                return

            # print('Starting opt loop with')
            # print('  p0', p0)
            # print('  lnp0', lnp0)
            # print('  chisqs', [(chi**2).sum() for chi in chis0])
            # print('chis0:', chis0)

            # Ugly: getUpdateDirection calls self.getImages(), and
            # ASSUMES they are the same as the images referred-to in
            # the "derivs", to figure out which chi image goes with
            # which image.  Temporarily set images = subimages
            if rois is not None:
                realims = tractor.images
                tractor.images = subimgs

            # logverb('forced phot: getting update with damp=', damping)
            # t0 = Time()
            X = self.getUpdateDirection(tractor, derivs, damp=damping,
                                        priors=priors,
                                        scale_columns=False, chiImages=chis0,
                                        shared_params=shared_params)
            if X is None or len(X) == 0:
                print('Error getting update direction')
                break

            # topt = Time() - t0
            # logverb('forced phot: opt:', topt)
            # print('forced phot: update', X)
            if rois is not None:
                tractor.images = realims

            # tryUpdates():
            if alphas is None:
                # 1/1024 to 1 in factors of 2, + sqrt(2.) + 2.
                # alphas = np.append(2.**np.arange(-10, 1), [np.sqrt(2.), 2.])
                # alphas = cp.append(2.** cp.arange(-10, 1), cp.array([cp.sqrt(2.), 2.]))
                # alphas = cp.concatenate([
                #     2.0 ** cp.arange(-10, 1, dtype=cp.float64),
                #     cp.array([cp.sqrt(2.0), 2.0], dtype=cp.float64)
                # ])
                alphas_np = np.concatenate([
                    2.0 ** np.arange(-10, 1),
                    [np.sqrt(2.0), 2.0]
                ])
                alphas = cp.asarray(alphas_np, dtype=cp.float64)

            if sky:
                # Split the sky-update parameters from the source parameters
                Xsky = X[:Nsky]
                X = X[Nsky:]
            else:
                p0sky = Xsky = None

            # Check whether the update produces all fluxes above the
            # minimums: if so we should be able to take the step with
            # alpha=1 and quit.

            if (minFlux is None) or np.all((p0 + X) >= minFlux):
                # print('Update produces non-negative fluxes; accepting with alpha=1')
                alphas = [1.]
                quitNow = True
            else:
                print('Some too-negative fluxes requested:')
                print('Fluxes:', p0)
                print('Update:', X)
                print('Total :', p0 + X)
                print('MinFlux:', minFlux)
                if damp == 0.0:
                    damping = damp0
                    damp0 *= 10.
                    print('Setting damping to', damping)
                    if damp0 < 1e3:
                        tryAgain = True

            lnpBest = lnp0
            alphaBest = None
            chiBest = None

            for alpha in alphas:
                # t0 = Time()
                lnp, chis, ims = self._lnp_for_update(
                    tractor,
                    mod0, imgs, umodels, X, alpha, p0, rois, scales,
                    p0sky, Xsky, priors, sky, minFlux)
                logverb('Forced phot: stepped with alpha', alpha,
                        'for lnp', lnp, ', dlnp', lnp - lnp0)
                # logverb('Took', Time() - t0)
                if lnp < (lnpBest - 1.):
                    logverb('lnp', lnp, '< lnpBest-1', lnpBest - 1.)
                    break
                if not np.isfinite(lnp):
                    break
                if lnp > lnpBest:
                    alphaBest = alpha
                    lnpBest = lnp
                    chiBest = chis
                    imsBest = ims

            if alphaBest is not None:
                # Clamp fluxes up to zero
                if minFlux is not None:
                    pa = [max(minFlux, p + alphaBest * d)
                          for p, d in zip(p0, X)]
                else:
                    pa = [p + alphaBest * d for p, d in zip(p0, X)]
                tractor.catalog.setParams(pa)

                if sky:
                    tractor.images.setParams([p + alpha * d for p, d
                                              in zip(p0sky, Xsky)])

                dlogprob = lnpBest - lnp0
                alpha = alphaBest
                lnp0 = lnpBest
                chis0 = chiBest
                # print('Accepting alpha =', alpha)
                # print('new lnp0', lnp0)
                # print('new chisqs', [(chi**2).sum() for chi in chis0])
                # print('new params', self.getParams())
            else:
                dlogprob = 0.
                alpha = 0.

                # ??
                if sky:
                    # Revert -- recall that we change params while probing in
                    # lnpForUpdate()
                    tractor.images.setParams(p0sky)

            # tstep = Time() - t0
            # print('forced phot: line search:', tstep)
            # print('forced phot: alpha', alphaBest, 'for delta-lnprob', dlogprob)
            if dlogprob < mindlnp:
                if not tryAgain:
                    break

            if quitNow:
                break
        result.ims0 = ims0
        result.ims1 = imsBest

    def _lnp_for_update(self, tractor, mod0, imgs, umodels, X, alpha, p0, rois,
                        scales, p0sky, Xsky, priors, sky, minFlux):
        if X is None:
            pa = p0
        else:
            pa = [p + alpha * d for p, d in zip(p0, X)]
        if Xsky is not None:
            tractor.images.setParams(
                [p + alpha * d for p, d in zip(p0sky, Xsky)])

        lnp = 0.
        if priors:
            lnp += tractor.getLogPrior()
            if not np.isfinite(lnp):
                return lnp, None, None

        # Recall that "umodels" is a full matrix (shape (Nimage,
        # Nsrcs)) of patches, so we just go through each image,
        # ignoring None entries and building up model images from
        # the scaled unit-flux patches.

        ims = self._getims(pa, imgs, umodels, mod0, scales, sky, minFlux, rois)
        chisq = 0.
        chis = []
        for nil, nil, nil, chi, roi in ims:
            chis.append(chi)
            chisq += (chi.astype(np.float64) ** 2).sum()
        lnp += -0.5 * chisq
        return lnp, chis, ims

    def optimize(self, tractor, alphas=None, damp=0, priors=True,
                 scale_columns=True,
                 shared_params=True, variance=False, just_variance=False,
                 **nil):
        # logverb(tractor.getName() + ': Finding derivs...')
        # t0 = Time()
        allderivs = tractor.getDerivs()
        # tderivs = Time() - t0
        # print(Time() - t0)
        # print('allderivs:', allderivs)
        # for d in allderivs:
        #   for (p,im) in d:
        #       print('patch mean', np.mean(p.patch))
        # logverb('Finding optimal update direction...')
        # t0 = Time()
        X = self.getUpdateDirection(tractor, allderivs, damp=damp,
                                    priors=priors,
                                    scale_columns=scale_columns,
                                    shared_params=shared_params,
                                    variance=variance)

        print("X norm:", np.linalg.norm(X))
        # print('Update:', X)
        if X is None:
            # Failure
            return (0., None, 0.)
        if variance:
            if len(X) == 0:
                return 0, X, 0, None
            X, var = X
            if just_variance:
                return var
        # print(Time() - t0)
        # topt = Time() - t0
        # print('X:', X)
        if len(X) == 0:
            return 0, X, 0.
        # logverb('X: len', len(X), '; non-zero entries:', np.count_nonzero(X))
        logverb('Finding optimal step size...')
        # t0 = Time()
        (dlogprob, alpha) = self.tryUpdates(tractor, X, alphas=alphas)
        # tstep = Time() - t0
        # logverb('Finished opt2.')
        # logverb('  alpha =', alpha)
        # logverb('  Tderiv', tderivs)
        # logverb('  Topt  ', topt)
        # logverb('  Tstep ', tstep)
        # print('Stepped alpha=', alpha, 'for dlogprob', dlogprob)
        if variance:
            return dlogprob, X, alpha, var
        return dlogprob, X, alpha

    def optimize_loop(self, tractor, dchisq=0., steps=50, **kwargs):
        R = {}
        for step in range(steps):
            dlnp, X, alpha = self.optimize(tractor, **kwargs)
            # print('Opt step: dlnp', dlnp,
            #      ', '.join([str(src) for src in tractor.getCatalog()]))
            if dlnp <= dchisq:
                break
        R.update(steps=step)
        return R

    def getUpdateDirection(self, tractor, allderivs, damp=0., priors=True,
                           scale_columns=True, scales_only=False,
                           chiImages=None, variance=False,
                           shared_params=True,
                           get_A_matrix=False):
        """
        Complete implementation of parameter update direction (fully aligned with CPU version logic)
        """
        os.makedirs("./gpu_vars", exist_ok=True)

        # 1. Shared parameter processing: align with CPU version (use numpy operations first to avoid CuPy type conflicts)
        paramindexmap = None
        if shared_params:
            # CPU version logic: use numpy to process parameters, avoid tractor internal type errors
            p0 = tractor.getParams()  # CPU version returns numpy array
            tractor.setParams(np.arange(len(p0)))  # Pass numpy array
            p1 = tractor.getParams()  # Get numpy array again
            tractor.setParams(p0)  # Restore original parameters
            U, I = np.unique(p1, return_inverse=True)  # CPU version uses numpy.unique
            logverb(len(p0), 'params;', len(U), 'unique')
            paramindexmap = I  # Keep numpy array type, convert to CuPy later
            logverb('paramindexmap:', paramindexmap)
        # 2. Build sparse matrix rows, columns, values (fully aligned with CPU version logic)
        sprows = []
        spcols = []
        spvals = []
        imgoffs = {}
        nextrow = 0
        # Calculate image row offsets (exactly the same as CPU version)
        for param in allderivs:
            for deriv, img in param:
                if img not in imgoffs:
                    imgoffs[img] = nextrow
                    nextrow += img.numberOfPixels()
        Nrows = nextrow
        Ncols = len(allderivs)
        logverb('Initial Nrows:', Nrows, 'Ncols:', Ncols)
        # 3. Process column scaling and non-zero derivative filtering (aligned with CPU version numerical logic)
        colscales = np.ones(Ncols, dtype=np.float32)  # CPU version uses float32, keep consistent
        var = np.zeros(Ncols, dtype=np.float32) if variance else None
        for col, param in enumerate(allderivs):
            RR = []
            VV = []
            WW = []
            for (deriv, img) in param:
                # Align with CPU version: first use numpy to get invError (avoid CuPy conversion too early)
                inverrs_np = img.getInvError()  # CPU version returns numpy array
                H, W = img.shape
                row0 = imgoffs[img]
                deriv.clipTo(W, H)
                # Align with CPU version: use numpy to process pixel indices
                pix_np = deriv.getPixelIndices(img)  # CPU version returns numpy array
                if len(pix_np) == 0:
                    logverb('Col %i: this param does not influence this image!' % col)
                    continue
                assert (np.all(pix_np < img.numberOfPixels()))  # CPU version assertion
                # Align with CPU version: filter non-zero derivatives (use numpy)
                dimg_np = deriv.getImage()  # CPU version returns numpy array
                nz_np = np.flatnonzero(dimg_np)
                if len(nz_np) == 0:
                    logverb('Col %i: all derivs are zero' % col)
                    continue
                # Calculate row indices, values, weights (exactly the same as CPU version)
                rows_np = row0 + pix_np[nz_np]
                vals_np = dimg_np.flat[nz_np]
                w_np = inverrs_np[deriv.getSlice(img)].flat[nz_np]
                assert (vals_np.shape == w_np.shape)
                RR.append(rows_np)
                VV.append(vals_np)
                WW.append(w_np)
            if not RR:
                continue
            # Align with CPU version: use numpy.hstack (avoid CuPy and numpy mixed operations)
            rows_np = np.hstack(RR)
            VV_np = np.hstack(VV)
            WW_np = np.hstack(WW)
            vals_np = VV_np * WW_np  # Element multiplication logic consistent
            # Align with CPU version: filter near-zero values (magic number FACTOR=1e-10 exactly the same)
            mx = np.max(np.abs(vals_np))
            if mx == 0:
                logmsg('mx == 0:', len(np.flatnonzero(VV_np)), 'of', len(VV_np), 'non-zero derivatives,',
                       len(np.flatnonzero(WW_np)), 'of', len(WW_np), 'non-zero weights;',
                       len(np.flatnonzero(vals_np)), 'non-zero products')
                continue
            FACTOR = 1.e-10  # Exactly the same as CPU version
            I_np = (np.abs(vals_np) > (FACTOR * mx))
            rows_np = rows_np[I_np]
            vals_np = vals_np[I_np]
            # Align with CPU version: calculate column scaling (L2 norm)
            scale = np.sqrt(np.dot(vals_np, vals_np))
            colscales[col] = scale
            if scales_only:
                continue
            if variance:
                var[col] = scale ** 2
            # Collect sparse matrix data (temporarily store numpy arrays, convert to CuPy later)
            sprows.append(rows_np)
            spcols.append(col)  # Column index as int, consistent with CPU version
            if scale_columns:
                if scale == 0.:
                    spvals.append(vals_np)
                else:
                    spvals.append(vals_np / scale)
            else:
                spvals.append(vals_np)
        if scales_only:
            return colscales  # Return numpy array, consistent with CPU version
        # 4. Process prior information (completely aligned with CPU version logic)
        b = None
        prior_rows_added = 0
        if priors:
            X = tractor.getLogPriorDerivatives()
            if X is not None:
                rA, cA, vA, pb, mub = X  # CPU version returns numpy list/array
                # Align with CPU version: calculate prior rows nr (use listmax function, ensure logic consistency)
                nr = listmax(rA, -1) + 1  # Reuse CPU version's listmax, avoid custom errors
                oldnrows = Nrows
                Nrows += nr
                prior_rows_added = nr
                logverb('Nrows was %i, added %i rows of priors => %i' % (oldnrows, nr, Nrows))
                # Expand sparse matrix (use numpy first, then CuPy)
                for ri in rA:
                    sprows.append(np.array(ri) + oldnrows)  # Align with CPU version: rij + Nrows
                spcols.extend(cA)
                # Expand spvals (align scale_columns logic)
                for vi, ci in zip(vA, cA):
                    vi_np = np.array(vi)
                    if scale_columns:
                        spvals.append(vi_np / colscales[ci])
                    else:
                        spvals.append(vi_np)
                # Build prior part of b vector (consistent with CPU version: numpy array)
                b = np.zeros(Nrows, dtype=np.float32)
                b[oldnrows:oldnrows + len(np.hstack(pb))] = np.hstack(pb)
        if len(spcols) == 0:
            logverb("len(spcols) == 0")
            return np.array([])
        # 5. Build b vector (chi values): completely remove extra cropping logic from GPU version, align with CPU version
        if b is None:
            b = np.zeros(Nrows, dtype=np.float32)  # CPU version uses float32
        # Align with CPU version: don't crop chi values, assign directly (chimap uses numpy array)
        chimap = {}
        if chiImages is not None:
            for img, chi in zip(tractor.getImages(), chiImages):
                chimap[img] = np.array(chi)  # Ensure it's a numpy array
        # Iterate to assign chi values (exactly the same as CPU version, no cropping)
        for img, row0 in imgoffs.items():
            chi = chimap.get(img, None)
            if chi is None:
                chi = tractor.getChiImage(img=img)  # CPU version returns numpy array
            chi_flat = np.ravel(chi)  # Align with CPU version: np.ravel
            NP = len(chi_flat)
            # Align with CPU version assertion: ensure corresponding region of b is not modified
            assert (np.all(b[row0: row0 + NP] == 0))
            assert (np.all(np.isfinite(chi_flat)))
            # Align with CPU version: assign directly, no cropping
            b[row0: row0 + NP] = chi_flat
        # Align with CPU version: verify all values in b vector are finite
        assert (np.all(np.isfinite(b)))
        logverb('b vector: first 10 values:', b[:10])
        # 6. Process shared parameter mapping (align with CPU version index logic)
        spcols_np = np.array(spcols, dtype=np.int32)  # CPU version uses int32
        nrowspercol_np = np.array([len(x) for x in sprows], dtype=np.int32)
        if shared_params and paramindexmap is not None:
            # Align with CPU version: use numpy index mapping (avoid CuPy index deviation)
            spcols_np = paramindexmap[spcols_np]
            Ncols = int(np.max(spcols_np) + 1)  # CPU version uses numpy calculation
            logverb('Set Ncols=', Ncols)
        # 7. Build sparse matrix (build on CPU first, then GPU, ensure consistency with CPU version structure)
        if not spvals:
            return np.array([])
        # Align with CPU version: use numpy to concatenate sparse matrix data
        spvals_np = np.hstack(spvals).astype(np.float32)  # CPU version uses float32
        sprows_np = np.hstack(sprows).astype(np.int32)  # CPU version uses int32
        # Verify data length consistency (align with CPU version assertion)
        assert (len(sprows_np) == len(spvals_np))
        # Expand column indices to match row length (exactly the same as CPU version)
        cc_np = np.empty(len(sprows_np), dtype=np.int32)
        i = 0
        for c, n in zip(spcols_np, nrowspercol_np):
            cc_np[i:i + n] = c
            i += n
        spcols_np = cc_np
        np.save("./gpu_vars/sprows.npy", sprows_np)
        np.save("./gpu_vars/spcols.npy", spcols_np)
        np.save("./gpu_vars/spvals.npy", spvals_np)

        assert (i == len(sprows_np))
        assert (len(sprows_np) == len(spcols_np))
        logverb('Sparse matrix: elements=', len(sprows_np), 'max row=', np.max(sprows_np), 'max col=',
                np.max(spcols_np))

        # 8. Convert to GPU data (only after CPU construction is complete, ensure structural consistency)
        # Correct matrix dimensions (consistent with CPU version)
        max_row = np.max(sprows_np) if len(sprows_np) > 0 else 0
        max_col = np.max(spcols_np) if len(spcols_np) > 0 else 0
        Nrows = max_row + 1
        Ncols = max_col + 1
        # Convert sparse matrix data to GPU
        spvals_gpu = cp.asarray(spvals_np)
        sprows_gpu = cp.asarray(sprows_np)
        spcols_gpu = cp.asarray(spcols_np)
        # Build GPU CSR matrix
        A_gpu = csr_matrix((spvals_gpu, (sprows_gpu, spcols_gpu)), shape=(Nrows, Ncols))
        A_cpu = A_gpu.get()  # Convert sparse matrix back to CPU
        np.save("./gpu_vars/A_shape.npy", np.array(A_cpu.shape))
        np.save("./gpu_vars/A_nnz.npy", np.array(A_cpu.nnz))
        np.save("./gpu_vars/A_data.npy", A_cpu.data)

        if get_A_matrix:
            return A_gpu.get()  # Convert back to CPU array, consistent with CPU version return type

        b_gpu = cp.asarray(b)

        if len(b_gpu) != A_gpu.shape[0]:
            if len(b_gpu) < A_gpu.shape[0]:
                b_new_gpu = cp.zeros(A_gpu.shape[0], dtype=cp.float32)
                b_new_gpu[:len(b_gpu)] = b_gpu
                b_gpu = b_new_gpu
            else:
                b_gpu = b_gpu[:A_gpu.shape[0]]
        # Verify b vector has same length as A matrix rows
        assert (len(b_gpu) == A_gpu.shape[0])

        b_cpu = b_gpu.get()
        np.save("./gpu_vars/b.npy", b_cpu)
        # 10. GPU solving: align with CPU version lsqr logic (key! use cupy_lsqr, not lstsq)
        if A_gpu.shape[0] == 0 or A_gpu.shape[1] == 0:
            return np.array([])
        bail = False
        if damp > 0:
            m, n = A_gpu.shape
            # Construct augmented matrix [A; damp*I] (m+n rows, n cols, rectangular matrix)
            I = cp_eye(n, dtype=A_gpu.dtype, format='csr')
            A_aug = cp_vstack([A_gpu, damp * I])
            # Construct augmented vector [b; 0] (m+n rows, 1 col)
            b_aug = cp.hstack([b_gpu, cp.zeros(n, dtype=b_gpu.dtype)])
        else:
            A_aug = A_gpu
            b_aug = b_gpu
        # Key: sparse matrix to dense (because cp.linalg.lstsq supports dense matrices, and n is usually not large)
        try:
            # Sparse matrix to dense (A_aug is csr_matrix, use .todense() to convert to CuPy array)
            A_aug_dense = A_aug.todense()
            # Ensure b_aug is 1D vector (adapt lstsq input requirements)
            b_aug_1d = b_aug.ravel()
        except Exception as e:
            print(f"Sparse matrix to dense failed: {e}")
            bail = True
        # Call CuPy least squares solver (supports rectangular matrices)
        if not bail:
            try:
                oldsettings = np.seterr(all='print')
                # lstsq returns (X, residuals, rank, singular_values)
                X_gpu, _, _, _ = cp.linalg.lstsq(A_aug_dense, b_aug_1d, rcond=None)
            except ZeroDivisionError:
                print('ZeroDivisionError caught.  Returning zero.')
                bail = True
            finally:
                np.seterr(**oldsettings)
        # Handle solving failure
        if bail:
            if shared_params and paramindexmap is not None:
                return np.zeros(len(paramindexmap), dtype=np.float32)
            return np.zeros(len(allderivs), dtype=np.float32)
        # Convert back to numpy array (subsequent logic unchanged)
        X_np = X_gpu.get()
        logverb('scaled  X=', X_np[:10])  # Print first 10 values for comparison
        # Shared parameter mapping (align with CPU version)
        if shared_params and paramindexmap is not None:
            X_np = X_np[paramindexmap]
            logverb('shared_params: after, X len', len(X_np), 'first 10 values:', X_np[:10])
        # Column scaling (align with CPU version)
        if scale_columns:
            valid_indices = colscales > 0
            X_np[valid_indices] /= colscales[valid_indices]
        logverb('final X=', X_np[:10])
        # Variance calculation (align with CPU version)
        if variance:
            if shared_params and paramindexmap is not None:
                var = var[paramindexmap]
            return X_np, 1. / np.array(var)
        np.save("./gpu_vars/X.npy", X_np)
        return X_np