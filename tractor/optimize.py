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
from tractor.engine import logverb, OptResult, logmsg
import cupy as cp


class Optimizer(object):
    def optimize(self, tractor, alphas=None, damp=0, priors=True,
                 scale_columns=True, shared_params=True, variance=False,
                 just_variance=False):
        pass

    def optimize_loop(self, tractor, **kwargs):
        pass

    def forced_photometry(self, tractor,
                          alphas=None, damp=0, priors=False,
                          minsb=0.,
                          mindlnp=1.,
                          rois=None,
                          sky=False,
                          minFlux=None,
                          fitstats=False,
                          fitstat_extras=None,
                          justims0=False,
                          variance=False,
                          skyvariance=False,
                          shared_params=True,
                          nonneg=False,
                          nilcounts=-1e30,
                          wantims=True,
                          negfluxval=None,
                          **kwargs
                          ):
        from tractor.basics import LinearPhotoCal, ShiftedWcs

        result = OptResult()

        scales = []
        imgs = tractor.getImages()
        for img in imgs:
            assert(isinstance(img.getPhotoCal(), LinearPhotoCal))
            scales.append(img.getPhotoCal().getScale())

        if rois is not None:
            assert(len(rois) == len(imgs))

        # HACK -- if sky=True, assume we are fitting the sky in ALL images.
        # We could ask which ones are thawed...
        if sky:
            for img in imgs:
                # FIXME -- would be nice to allow multi-param linear sky models
                assert(img.getSky().numberOfParams() == 1)

        Nsourceparams = tractor.catalog.numberOfParams()
        srcs = list(tractor.catalog.getThawedSources())

        # Render unit-flux models for each source.
        #t0 = Time()
        (umodels, umodtosource, umodsforsource
         ) = self._get_umodels(tractor, srcs, imgs, minsb, rois, **kwargs)
        for umods in umodels:
            assert(len(umods) == Nsourceparams)
        #tmods = Time() - t0
        #print('forced phot: getting unit-flux models:', tmods)
        #print('Number of sources:', len(srcs))
        #print('Number of source params:', Nsourceparams)

        subimgs = []
        if rois is not None:
            for i, img in enumerate(imgs):
                from tractor.image import Image
                roi = rois[i]
                y0 = roi[0].start
                x0 = roi[1].start
                y1 = roi[0].stop
                x1 = roi[1].stop
                subimg = img.subimage(x0, x1, y0, y1)
                subimgs.append(subimg)
            imlist = subimgs
        else:
            imlist = imgs

        #t0 = Time()
        fsrcs = list(tractor.catalog.getFrozenSources())
        mod0 = []
        for img in imlist:
            # "sky = not sky": I'm not just being contrary :)
            # If we're fitting sky, we'll do a setParams() and get the
            # sky models to render themselves when evaluating lnProbs,
            # rather than pre-computing the nominal value here and
            # then computing derivatives.
            mod0.append(tractor.getModelImage(
                img, fsrcs, minsb=minsb, sky=not sky))
        #tmod = Time() - t0
        #logverb('forced phot: getting frozen-source model:', tmod)

        skyderivs = None
        if sky:
            #t0 = Time()
            # build the derivative list as required by getUpdateDirection:
            #    (param0) ->  [  (deriv, img), (deriv, img), ...   ], ... ],
            skyderivs = []
            for img in imlist:
                dskys = img.getSky().getParamDerivatives(tractor, img, None)
                for dsky in dskys:
                    skyderivs.append([(dsky, img)])
            Nsky = len(skyderivs)
            assert(Nsky == tractor.images.numberOfParams())
            assert(Nsky + Nsourceparams == tractor.numberOfParams())
            #logverb('forced phot: sky derivs', Time() - t0)
        else:
            Nsky = 0

        wantims0 = wantims1 = wantims
        if fitstats:
            wantims1 = True

        #t0 = Time()
        self._optimize_forcedphot_core(
            tractor, result, umodels, imlist, mod0, scales, skyderivs, minFlux,
            nonneg=nonneg, wantims0=wantims0, wantims1=wantims1,
            negfluxval=negfluxval, rois=rois, priors=priors, sky=sky,
            justims0=justims0, subimgs=subimgs, damp=damp, alphas=alphas,
            Nsky=Nsky, mindlnp=mindlnp, shared_params=shared_params, **kwargs)
        #print('Optimize_forcedphot_core:', Time()-t0)

        if variance:
            # Inverse variance
            #t0 = Time()
            result.IV = self._get_iv(sky, skyvariance, Nsky, skyderivs, Nsourceparams,
                                     imlist, umodels, scales)
            #logverb('forced phot: variance:', Time() - t0)

        imsBest = getattr(result, 'ims1', None)
        if fitstats and imsBest is None:
            print('Warning: fit stats not computed because imsBest is None')
            result.fitstats = None
        elif fitstats:
            #t0 = Time()
            result.fitstats = self._get_fitstats(
                tractor.catalog, imsBest, srcs, imlist, umodsforsource,
                umodels, scales, nilcounts, extras=fitstat_extras)
            #logverb('forced phot: fit stats:', Time() - t0)
        return result

    def _get_umodels(self, tractor, srcs, imgs, minsb, rois, **kwargs):
        # Here we build up the "umodels" nested list, which has shape
        # (if it were a numpy array) of (len(images), len(Nsrcparams))
        # where each element is None, or a Patch with the unit-flux
        # model of that source in that image.
        #
        # For sources that have a single brightness param, Nsrcparams
        # = Nsources.
        #
        umodels = []
        umodtosource = {}
        umodsforsource = [[] for s in srcs]

        for i, img in enumerate(imgs):
            umods = []
            pcal = img.getPhotoCal()
            nvalid = 0
            nallzero = 0
            nzero = 0
            if rois is not None:
                roi = rois[i]
                y0 = roi[0].start
                x0 = roi[1].start
            else:
                x0 = y0 = 0
            for si, src in enumerate(srcs):
                counts = sum([pcal.brightnessToCounts(b)
                              for b in src.getBrightnesses()])
                if counts <= 0:
                    mv = 1e-3
                else:
                    # we will scale the PSF by counts and we want that
                    # scaled min val to be less than minsb
                    mv = minsb / counts
                mask = tractor._getModelMaskFor(img, src)
                ums = src.getUnitFluxModelPatches(
                    img, minval=mv, modelMask=mask, **kwargs)

                isvalid = False
                isallzero = False

                for ui, um in enumerate(ums):
                    if um is None:
                        continue
                    if um.patch is None:
                        continue
                    um.x0 -= x0
                    um.y0 -= y0
                    isvalid = True
                    if um.patch.sum() == 0:
                        nzero += 1
                    else:
                        isallzero = False

                    if not np.all(np.isfinite(um.patch)):
                        print('Non-finite patch for source', src)
                        print('In image', img)
                        assert(False)

                # first image only:
                if i == 0:
                    for ui in range(len(ums)):
                        umodtosource[len(umods) + ui] = si
                        umodsforsource[si].append(len(umods) + ui)

                umods.extend(ums)

                if isvalid:
                    nvalid += 1
                    if isallzero:
                        nallzero += 1
            # print 'Img', i, 'has', nvalid, 'of', len(srcs), 'sources'
            # print '  ', nallzero, 'of which are all zero'
            # print '  ', nzero, 'components are zero'
            umodels.append(umods)
        return umodels, umodtosource, umodsforsource

    def _optimize_forcedphot_core(
            self, tractor,
            result, umodels, imlist, mod0, scales, skyderivs, minFlux,
            nonneg=None, wantims0=None, wantims1=None,
            negfluxval=None, rois=None, priors=None, sky=None,
            justims0=None, subimgs=None, damp=None, alphas=None,
            Nsky=None, mindlnp=None, shared_params=None):
        raise RuntimeError('Unimplemented')


    def _get_fitstats(self, catalog, imsBest, srcs, imlist, umodsforsource,
                      umodels, scales, nilcounts, extras=[]):
        fs = super()._get_fitstats(
            catalog, imsBest, srcs, imlist, umodsforsource,
            umodels, scales, nilcounts, extras
        )
        # GPU-ized statistics arrays
        fs.imchisq = cp.asarray(fs.imchisq)
        fs.imnpix = cp.asarray(fs.imnpix)
        fs.prochi2 = cp.zeros(len(srcs), dtype=cp.float64)
        fs.pronpix = cp.zeros(len(srcs), dtype=cp.float64)

        for si, uis in enumerate(umodsforsource):
            src = catalog[si]
            for imi, (umods, scale, tim, (img, mod, ie, chi, roi)) in enumerate(
                    zip(umodels, scales, imlist, imsBest)):
                mod_gpu = cp.asarray(mod)
                ie_gpu = cp.asarray(ie)
                chi_gpu = cp.asarray(chi)

                srcmod = cp.zeros_like(chi_gpu)
                pcal = tim.getPhotoCal()
                cc = [pcal.brightnessToCounts(b) for b in src.getBrightnesses()]
                sourcecounts = sum(cc)
                if sourcecounts == 0:
                    continue

                xlo, xhi, ylo, yhi = None, None, None, None
                for ui, counts in zip(uis, cc):
                    if counts == 0:
                        continue
                    um = umods[ui]
                    if um is None:
                        continue
                    x0, y0 = um.x0, um.y0
                    uh, uw = um.shape
                    xlo = min(xlo, x0) if xlo is not None else x0
                    xhi = max(xhi, x0 + uw) if xhi is not None else (x0 + uw)
                    ylo = min(ylo, y0) if ylo is not None else y0
                    yhi = max(yhi, y0 + uh) if yhi is not None else (y0 + uh)
                    # Ensure patch is already a CuPy array
                    patch_gpu = cp.asarray(um.patch) * counts
                    # Add to srcmod
                    srcmod[y0:y0 + uh, x0:x0 + uw] += patch_gpu

                if xlo is None:
                    continue
                slc = slice(ylo, yhi), slice(xlo, xhi)
                srcmod[slc] /= cp.float64(sourcecounts)

                # Non-zero & valid weight pixels
                mask = (srcmod[slc] != 0) & (ie_gpu[slc] > 0)
                nz = cp.flatnonzero(mask)
                if len(nz) == 0:
                    continue

                # Accumulate statistics (convert to Python float for accumulation)
                fs.prochi2[si] += cp.sum(
                    cp.abs(srcmod[slc].flat[nz]) * chi_gpu[slc].flat[nz] ** 2,
                    dtype=cp.float64
                ).item()
                fs.pronpix[si] += cp.sum(
                    cp.abs(srcmod[slc].flat[nz]),
                    dtype=cp.float64
                ).item()

        # Convert back to CPU to ensure downstream compatibility
        fs.prochi2 = cp.asnumpy(fs.prochi2)
        fs.pronpix = cp.asnumpy(fs.pronpix)
        return fs

    def _get_iv(self, sky, skyvariance, Nsky, skyderivs, Nsourceparams,
                imlist, umodels, scales):
        if sky and skyvariance:
            pass
        else:
            Nsky = 0

        IV = np.zeros(Nsky + Nsourceparams)
        # sky derivs first
        if sky and skyvariance:
            for di, (dsky, tim) in enumerate(skyderivs):
                ie = tim.getInvError()
                if dsky.shape == tim.shape:
                    dchi2 = np.sum((dsky.patch * ie)**2)
                else:
                    mm = np.zeros(tim.shape)
                    dsky.addTo(mm)
                    dchi2 = np.sum((mm * ie)**2)
                IV[di] = dchi2

        # source params next
        for i, (tim, umods, scale) in enumerate(zip(imlist, umodels, scales)):
            mm = np.zeros(tim.shape)
            ie = tim.getInvError()
            for ui, um in enumerate(umods):
                if um is None:
                    continue
                # print 'deriv: sum', um.patch.sum(), 'scale', scale, 'shape', um.shape,
                um.addTo(mm)
                x0, y0 = um.x0, um.y0
                uh, uw = um.shape
                # If the unit-flux model stars off this image (x0,y0<0),
                # trim the slice.
                # (slice indexing correctly handles when the umod extends off
                # the positive end)
                if x0 < 0:
                    uw += x0
                    x0 = 0
                if y0 < 0:
                    uh += y0
                    y0 = 0
                slc = slice(y0, y0 + uh), slice(x0, x0 + uw)
                dchi2 = np.sum((mm[slc] * scale * ie[slc]) ** 2)
                IV[Nsky + ui] += dchi2
                mm[slc] = 0.
        return IV

    def tryUpdates(self, tractor, X, alphas=None):
        if alphas is None:
            alphas = cp.append(2. ** cp.arange(-10, 1), [cp.sqrt(2.), 2.])  # np -> cp

        pBefore = tractor.getLogProb()
        pBest = pBefore
        alphaBest = None
        p0 = cp.asarray(tractor.getParams())  # GPU-ize parameter array
        X_gpu = cp.asarray(X)  # GPU-ize update direction

        for alpha in alphas:
            pa = p0 + alpha * X_gpu  # Vector operations GPU accelerated
            tractor.setParams(cp.asnumpy(pa))  # Convert back to CPU to pass to tractor
            pAfter = tractor.getLogProb()

            if not np.isfinite(pAfter):
                break
            if pAfter > pBest:
                alphaBest = alpha
                pBest = pAfter
            if pAfter < (pBest - 1.):
                break

        if alphaBest is None:
            tractor.setParams(cp.asnumpy(p0))
            return 0., 0.
        pa = p0 + alphaBest * X_gpu
        tractor.setParams(cp.asnumpy(pa))
        return pBest - pBefore, alphaBest


    def _getims(self, fluxes, imgs, umodels, mod0, scales, sky, minFlux, rois):
        ims = []
        for i, (img, umods, m0, scale) in enumerate(zip(imgs, umodels, mod0, scales)):
            roi = rois[i] if rois else None
            # Convert CPU arrays to GPU arrays (key!)
            mod = cp.asarray(m0.copy())  # Original np.copy -> cp.asarray+copy
            assert cp.all(cp.isfinite(mod))  # np -> cp

            if sky:
                # Assume addTo method has been adapted for CuPy arrays (need to sync with Patch class)
                img.getSky().addTo(mod)  # Internal use cp operations
                assert cp.all(cp.isfinite(mod))

            for f, um in zip(fluxes, umods):
                if um is None or um.patch is None:
                    continue
                if minFlux is not None:
                    f = max(f, minFlux)
                counts = f * scale
                if counts == 0 or not np.isfinite(counts):
                    continue
                # Unit model multiplied by counts (GPU accelerated)
                (um * counts).addTo(mod)  # um.patch should be cp.ndarray

            # Inverse error and image data transferred to GPU
            ie = cp.asarray(img.getInvError())
            im = cp.asarray(img.getImage())
            if roi is not None:
                ie = ie[roi]
                im = im[roi]  # Original ie[roi] corrected to im[roi] (original code may be typo)

            # Residual calculation (GPU parallel acceleration)
            chi = (im - mod) * ie  # Core: large-scale array operations GPU-ized
            assert cp.all(cp.isfinite(chi)), "GPU chi has non-finite values"

            # If need to return CPU data, convert to np.ndarray (as needed downstream)
            ims.append((
                cp.asnumpy(im),
                cp.asnumpy(mod),
                cp.asnumpy(ie),
                cp.asnumpy(chi),
                roi
            ))
        return ims
