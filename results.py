import numpy as np
from numba import cuda
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from sys import stderr

from gtypes import gvar, imgtype, graddir, species
from recon import cudarezero, cudarenorm, cudarecon

KDIST0SQ = 0.2  # cudarecon's gridding kernel exp(-dsq/kdist0sq) (recon.py) -- keep in sync for the rolloff below

# HELPER FUNCTIONS
def rangeoverlap(f1, f2, rg):
    # returns True if the range from (float) f1 to f2 interesects the range rg
    return((f1 > rg.start and f1 < rg.stop) or (f2 > rg.start and f2 < rg.stop) or (f1 < rg.start and f2 > rg.stop))

def bin(val):
    v = val.copy()
    breathdir = np.zeros(len(v))
    if(v[1] < v[0]): breathdir[0] = 1
    for iilv in range(1, len(v)):
        if(v[iilv] < v[iilv - 1]):
            breathdir[iilv] = 1
    iv = np.sort(v[breathdir == 1])
    ev = np.sort(v[breathdir == 0])
    v[breathdir == 1] = max(ev) + max(iv) - v[breathdir == 1]
    vsort = np.sort(v)
    bins = np.zeros(len(v))
    for iilv in range(0, len(v)):
        bins[iilv] = np.searchsorted(vsort, v[iilv])
    bins /= len(v)
    return(bins)

def gas_fill_phase(F, sigmas=(1.0, 3.0, 8.0), tau=5.0):
    """Unit phase map that makes the gas image real before a conjugate fill: conj phase of the all-lines complex image F,
    low-passed by 1 voxel where F is well above its noise and by 3 / 8 voxels where it is not. calcb's own map is not used for this:
    its 4.4 voxel low-pass flattens steep phase and its polynomial replaces weak lung, and the fill then removes signal there.
    The wider filters in weak regions keep the map from following noise, which would make background and defects positive."""
    from scipy.ndimage import gaussian_filter
    q = [gaussian_filter(F.real, s) + 1j * gaussian_filter(F.imag, s) for s in sigmas]
    n = F.shape[0]
    corners = [(slice(a, a + 12), slice(b, b + 12), slice(c, c + 12)) for a in (2, n - 14) for b in (2, n - 14) for c in (2, n - 14)]
    out = q[-1] / np.maximum(np.abs(q[-1]), 1e-12)
    for g in q[-2::-1]:
        sd = np.median([np.sqrt(np.mean(np.abs(g[c])**2)) for c in corners])
        w = np.abs(g)**4 / (np.abs(g)**4 + (tau * sd)**4)
        out = w * g / np.maximum(np.abs(g), 1e-12) + (1 - w) * out
        out = out / np.maximum(np.abs(out), 1e-12)
    return np.conj(out)

def conjugate_fill(rspace, knorm, bfill, crop, fillr2):
    """Conjugate fill of one renormalised gas k-space, with the image phase taken out first.
    rspace: complex image on the full MS^3 grid (no fill). knorm: gridding weights (MS^3, same axes as the k-space array).
    bfill: unit phase map on the crop. A k cell inside sqrt(fillr2) grid cells becomes the knorm-weighted mean of itself and
    the conjugate of its mirror about the grid centre. The mirror relation holds only for a real image, so the image is multiplied
    by bfill before it goes back to k-space. Returns the real image on the crop."""
    MS = rspace.shape[0]
    B = np.ones(rspace.shape, dtype = 'complex64')
    B[crop, crop, crop] = bfill
    k = np.fft.fftshift(np.fft.ifftn(np.fft.ifftshift(rspace * B)))
    mirror = lambda x: np.roll(np.flip(x, (0, 1, 2)), 1, (0, 1, 2))
    n = np.where(knorm < 1E-5, 0, knorm)       # the same floor as the KLUGE in cudarenorm
    nm = mirror(n)
    r = np.arange(MS) - MS // 2
    near = (r[:, None, None]**2 + r[None, :, None]**2 + r[None, None, :]**2 <= fillr2) & (n + nm > 0)
    k = np.where(near, (k * n + np.conj(mirror(k)) * nm) / np.maximum(n + nm, 1e-12), k)
    return np.real(np.fft.fftshift(np.fft.fftn(np.fft.ifftshift(k)))[crop, crop, crop])

class results:
    def __init__(self):
        self.all = [[], [], [], []]
        self.b = []
        self.bmag = []
        self.T1RFimg = []
        self.T1RFimgtime = []
        self.gpdyn_magnitude = None  # |F*b| per gas bin (single-channel only), for videos/QC
        self.rbc_tp_separated = False
        self.rbc_tp_split = None     # basis angle / target / per-bin ph, R of the RBC/TP split
        self.calcb_phase_sigma = 4.4 # vox; low-pass of b's measured phase inside bmask (0 = Steve's raw phase)
        # divide the exported dyn_recon images by the gridding kernel's image-domain rolloff (2steve/03, 09).
        # Applied after the RBC/TP split, so the split's gas mask and phase search are unchanged; not applied
        # to the DIAPHRAGM navigator (dyn_usimg_recon), so the bins are unchanged.
        self.deapod = True
        # allocated memory blocks to keep between calls
        self.kspace = []
        self.kspacenorm = []
        self.d_kspace = []
        self.d_kspacenorm = []

    def rolloff(self, g):
        """Image-domain transfer of cudarecon's normalized convolution with exp(-dsq/KDIST0SQ) on the MS grid,
        on the IS crop: A(r) = exp(-2 pi^2 (KDIST0SQ/2) r^2 / MS^2), r = offset from the grid centre in MS-grid
        pixels. 0.918 at the centre of a crop face, 0.77 at a corner (MS 240, IS 100)."""
        r = np.arange(g.ISLL(), g.ISUL()) - g.get_MScenter()
        r2 = r[:, None, None] ** 2 + r[None, :, None] ** 2 + r[None, None, :] ** 2
        return np.exp(-2 * np.pi ** 2 * (KDIST0SQ / 2.0) * r2 / g.MS ** 2)

    def getimg(self, itype): return(self.all[itype.value])
    def setimg(self, itype, img): self.all[itype.value] = img
    def hasimg(self, itype): return(len(self.all[itype.value]) > 0)

    def check_arrays(self, matsize, nch, usegpu):
        if(matsize == 0):
            self.kspace = []
            self.kspacenorm = []
        elif(not (len(self.kspace) == matsize**3)):
            self.kspace = np.ascontiguousarray(np.zeros(matsize**3), dtype = 'complex64')
            self.kspacenorm = np.ascontiguousarray(np.zeros(matsize**3), dtype = 'float32')
        else:
            return
        self.d_kspace = cuda.to_device(self.kspace) if(usegpu) else self.kspace
        self.d_kspacenorm = cuda.to_device(self.kspacenorm) if(usegpu) else self.kspacenorm

    def calcb(self, g, g_raw, g_traj, usegpu):
        self.check_arrays(g.MS, g_raw.nch, usegpu) 
        g_traj.rescale_to_MS(g.MS, g.IS)
        # params array is MS, MS center idx, numiquesmp, npts, nbins, ibin, idxoff, smoothing
        reconparams = np.array([g.MS, g.get_MScenter(), g_traj.nuniquesmp, g_raw.npts, 1, 0, 0, g.gplb])

        # send arrays to gpu. kspace arrays are already there
        d_reconparams = cuda.to_device(np.ascontiguousarray(reconparams)) if(usegpu) else reconparams
        d_renormparams = cuda.to_device(np.array([g.get_MScenter() * (g.MS**2 + g.MS + 1)], dtype = 'int')) if(usegpu) else np.array([g.get_MScenter() * (g.MS**2 + g.MS + 1)], dtype = 'int')
        d_trajx = cuda.to_device(g_traj.gettraj(imgtype.GPDYN, graddir.X)) if(usegpu) else g_traj.gettraj(imgtype.GPDYN, graddir.X)
        d_trajy = cuda.to_device(g_traj.gettraj(imgtype.GPDYN, graddir.Y)) if(usegpu) else g_traj.gettraj(imgtype.GPDYN, graddir.Y)
        d_trajz = cuda.to_device(g_traj.gettraj(imgtype.GPDYN, graddir.Z)) if(usegpu) else g_traj.gettraj(imgtype.GPDYN, graddir.Z)
        d_binarr = cuda.to_device(np.zeros(1)) if(usegpu) else np.zeros(1)
        d_binnorm = d_binarr
        # mask out excluded points
        mask = np.ones(g_raw.npts * g_raw.ntotalilvs)
        for iilv in range(0, g_raw.ntotalilvs):
            for el in g_raw.excluderanges:
                if(iilv * g_raw.TR >= el.start and iilv * g_raw.TR <= el.stop):
                    mask[(iilv * g_raw.npts):((iilv + 1) * g_raw.npts)] = 0
        # calc b
        threadsperblock = 256
        self.b = np.zeros((g_raw.nch, g.MS, g.MS, g.MS), dtype = 'complex64')
        print(f'calcb: computing coil sensitivity b-matrix over {g_raw.nch} channels (MS={g.MS}, IS={g.IS})', file=stderr)
        for ich in range(0, g_raw.nch):
            print(f'  calcb: channel {ich + 1}/{g_raw.nch}', file=stderr)
            rawdata = np.ascontiguousarray(np.reshape(g_raw.getimg(imgtype.GPDYN)[:, ich, :], \
                (g_raw.npts * g_raw.ntotalilvs), order = 'F').copy() * mask)
            if(usegpu):
                d_rawdata = cuda.to_device(rawdata)
                cudarezero[int(g.MS**3 / threadsperblock) + 1, threadsperblock](self.d_kspace, self.d_kspacenorm)
                cudarecon[int(len(rawdata) / threadsperblock) + 1, threadsperblock](d_reconparams, d_trajx, d_trajy, \
                        d_trajz, d_binarr, d_rawdata, self.d_kspace, self.d_kspacenorm, d_binnorm)
                cudarenorm[int(g.MS**3 / threadsperblock) + 1, threadsperblock](d_renormparams, self.d_kspace, self.d_kspacenorm)
                kspace3d = np.reshape(self.d_kspace.copy_to_host(), (g.MS, g.MS, g.MS), order = 'F')
            else:
                cudarezero(self.kspace, self.kspacenorm)
                cudarecon(params, g_traj.gettraj(imgtype.GPDYN, graddir.X), g_traj.gettraj(imgtype.GPDYN, graddir.Y), \
                        g_traj.gettraj(imgtype.GPDYN, graddir.Z), binarr, rawdata, self.kspace, self.kspacenorm, np.zeros(1, dtype = 'complex64'))
                cudarenorm(self.kspace, self.kspacenorm)
                kspace3d = np.reshape(self.kspace, (g.MS, g.MS, g.MS), order = 'F')
            rspace = np.fft.fftshift(np.fft.fftn(np.fft.ifftshift(kspace3d), axes=(0,1,2)))
            avgnoise = np.mean(np.abs(rspace[0:10,0:10,0:10]), (0,1,2))
            self.b[ich, :, :, :] = rspace / avgnoise
            if(g_raw.nch == 1 and getattr(g, 'confill', 0) > 0):
                cr = slice(g.ISLL(), g.ISUL())
                self.bfill = gas_fill_phase(rspace[cr, cr, cr] / self.rolloff(g))
        # Choose region of image to display
        self.b = np.conj(self.b[:, g.ISLL():g.ISUL(), g.ISLL():g.ISUL(), g.ISLL():g.ISUL()])
        self.bmag = np.sqrt(np.sum(np.abs(self.b)**2, 0))
        # fit to get a reasonable angle where the magnitude of b was low
        x, y, z = np.meshgrid(np.linspace(-1, 1, g.IS), np.linspace(-1, 1, g.IS), np.linspace(-1, 1, g.IS))
        u = np.ones((g.IS, g.IS, g.IS))
        x2 = x * x
        y2 = y * y
        z2 = z * z
        xy = x * y
        xz = x * z
        yz = y * z
        fu = np.reshape(u, -1)
        fx = np.reshape(x, -1)
        fy = np.reshape(y, -1)
        fz = np.reshape(z, -1)
        fx2 = np.reshape(x2, -1)
        fy2 = np.reshape(y2, -1)
        fz2 = np.reshape(z2, -1)
        fxy = np.reshape(xy, -1)
        fxz = np.reshape(xz, -1)
        fyz = np.reshape(yz, -1)
        for ich in range(g_raw.nch):
            bmask = (np.abs(self.b[ich, :, :, :]) > np.mean(np.abs(self.b[ich, 0:10,0:10,0:10]) * 10)).astype('int')
            invbmask = 1 - bmask
            fb = np.reshape(self.b[ich, :, :, :], -1)
            fbmask = np.reshape(bmask, -1)
            fbp = fb[fbmask == 1]
            fup = fu[fbmask == 1]
            fxp = fx[fbmask == 1]
            fyp = fy[fbmask == 1]
            fzp = fz[fbmask == 1]
            fx2p = fx2[fbmask == 1]
            fy2p = fy2[fbmask == 1]
            fz2p = fz2[fbmask == 1]
            fxyp = fxy[fbmask == 1]
            fxzp = fxz[fbmask == 1]
            fyzp = fyz[fbmask == 1]
            # rotate flatb to be centered at an angle of zero so that angle doesn't wrap
            meanbangle = np.mean(fbp) if fbp.size else 1.0 + 0j
            meanbangle = meanbangle / np.abs(meanbangle) if np.abs(meanbangle) > 0 else 1.0 + 0j
            fbp *= np.conj(meanbangle)
            # linear regression
            def fitfun(x, cu, cx, cy, cz, cx2, cy2, cz2, cxy, cyz, cxz):
                return(cu*fup + cx*fxp + cy*fyp + cz*fzp + cx2*fx2p + cy2*fy2p + cz2*fz2p + cxy*fxyp + cyz*fyzp + cxz*fxzp)
            if fbp.size >= 20:
                p, popt = curve_fit(fitfun, fup, np.angle(fbp), np.zeros((10)))
            else:
                # Weak coil (e.g. a near-dead channel on a short scan): fewer mask voxels than a 10-term
                # polynomial can be fitted to (curve_fit raises). Fall back to the flat mean phase outside
                # the mask for this coil; inside the mask the measured b is kept as before.
                print(f'calcb: coil {ich}: only {fbp.size} voxels above 10x noise, flat phase fallback', file=stderr)
                p = np.zeros(10)
            self.b[ich, :, :, :] = bmask * self.b[ich, :, :, :] + invbmask * meanbangle * np.abs(self.b[ich, :, :, :]) * \
                    np.exp(1j*(p[0]*u + p[1]*x + p[2]*y + p[3]*z + p[4]*x2 + p[5]*y2 + p[6]*z2 + p[7]*xy + p[8]*yz + p[9]*xz))
            if self.calcb_phase_sigma > 0:
                # Inside bmask the measured phase is kept voxel by voxel. Its voxel-scale part (~2 deg rms,
                # gas-average noise) costs the gas image nothing (cos) but is multiplied into every bin of
                # the dissolved image and lands in the RBC channel as sin(d)*|z|: a static, lung-shaped
                # speckle in every frame (2026-09-25). Low-pass the phase inside the mask (mask-weighted
                # complex smoothing, magnitude kept); the polynomial region outside is untouched.
                from scipy.ndimage import gaussian_filter
                bb = self.b[ich, :, :, :]
                unit = bb / np.maximum(np.abs(bb), 1e-12)
                wm = bmask.astype('float64')
                sm = gaussian_filter((unit * wm).real, self.calcb_phase_sigma) + \
                     1j * gaussian_filter((unit * wm).imag, self.calcb_phase_sigma)
                sm /= (gaussian_filter(wm, self.calcb_phase_sigma) + 1e-9)
                sm /= np.maximum(np.abs(sm), 1e-12)
                dphase = np.angle(unit * np.conj(sm))[bmask == 1]
                self.b[ich, :, :, :] = bmask * np.abs(bb) * sm + invbmask * bb
                print(f'calcb: phase inside bmask low-passed (sigma {self.calcb_phase_sigma} vox); removed '
                      f'{np.degrees(np.sqrt(np.mean(dphase**2))):.2f} deg rms', file=stderr)
            plt.imshow(np.angle(self.b[ich, :,50,:]))
            plt.show()
        self.b /= np.max(np.abs(self.b), 0)
        print(f'calcb: done, b-matrix shape={self.b.shape}', file=stderr)
   
    def T1RF_recon(self, g, g_raw, g_traj, rawdata, usegpu):
        ### calculation of T1RF map
        reconparams = np.array([g.MS, g.get_MScenter(), g_traj.nuniquesmp, g_raw.npts, 1, 0, 0, 100])
        d_reconparams = cuda.to_device(np.ascontiguousarray(reconparams)) if(usegpu) else reconparams
        d_renormparams = cuda.to_device(np.array([g.get_MScenter() * (g.MS**2 + g.MS + 1)], dtype = 'int')) if(usegpu) else np.array([g.get_MScenter() * (g.MS**2 + g.MS + 1)], dtype = 'int')
        d_binarr = cuda.to_device(np.zeros(1)) if(usegpu) else np.zeros(1)
        d_binnorm = d_binarr
        # send trajectories to gpu if it's available
        trajx = np.array([])
        trajy = np.array([])
        trajz = np.array([])
        while(rawdata.shape[0] * rawdata.shape[2] > len(trajx)):
            trajx = np.append(trajx, g_traj.gettraj(imgtype.GPREF, graddir.X))
            trajy = np.append(trajy, g_traj.gettraj(imgtype.GPREF, graddir.Y))
            trajz = np.append(trajz, g_traj.gettraj(imgtype.GPREF, graddir.Z))
        d_trajx = cuda.to_device(np.ascontiguousarray(trajx[:(rawdata.shape[0] * rawdata.shape[2])])) if(usegpu) else trajx[:(rawdata.shape[0] * rawdata.shape[2])]
        d_trajy = cuda.to_device(np.ascontiguousarray(trajy[:(rawdata.shape[0] * rawdata.shape[2])])) if(usegpu) else trajy[:(rawdata.shape[0] * rawdata.shape[2])]
        d_trajz = cuda.to_device(np.ascontiguousarray(trajz[:(rawdata.shape[0] * rawdata.shape[2])])) if(usegpu) else trajz[:(rawdata.shape[0] * rawdata.shape[2])]
        rspace = np.zeros((g.IS, g.IS, g.IS))
        threadsperblock = 16
        for ich in range(0, g_raw.nch):
            chrawdata = np.ascontiguousarray(np.reshape(rawdata[:, ich, :], rawdata.shape[0] * rawdata.shape[2], order = 'F'))
            if(usegpu):
                d_rawdata = cuda.to_device(chrawdata)
                cudarezero[int(g.MS**3 /  threadsperblock) + 1, threadsperblock](self.d_kspace, self.d_kspacenorm)
                cudarecon[int(len(chrawdata) / threadsperblock) + 1, threadsperblock](d_reconparams, d_trajx, d_trajy, \
                        d_trajz, d_binarr, d_rawdata, self.d_kspace, self.d_kspacenorm, d_binnorm)
                cudarenorm[int(g.MS**3 / threadsperblock) + 1, threadsperblock](d_renormparams, self.d_kspace, self.d_kspacenorm)
                kspace3d = np.reshape(self.d_kspace.copy_to_host(), (g.MS, g.MS, g.MS), order = 'F')
            else:
                barf
            thisrspace = np.fft.fftshift(np.fft.fftn(np.fft.ifftshift(kspace3d), axes=(0, 1, 2)))
            #rspace = np.abs(thisrspace[g.ISLL():g.ISUL(), g.ISLL():g.ISUL(), g.ISLL():g.ISUL()])
            rspace += np.real(thisrspace[g.ISLL():g.ISUL(), g.ISLL():g.ISUL(), g.ISLL():g.ISUL()] * self.b[ich, :, :, :])
        self.setimg(imgtype.GPREF, rspace)
        return(True)

    def dyn_usimg_recon(self, g, g_raw, g_traj, usegpu, iusimg):
        ### recon of undersampled images and extraction of diaphragm position
        if(iusimg == 0):
            self.check_arrays(g.MS, g_raw.nch, usegpu)
        ilvperusimg = int(g_traj.nsmpperusimg / g_raw.npts + .1)
        for el in g_raw.excluderanges:
            if(rangeoverlap(iusimg * ilvperusimg * g_raw.TR, (iusimg + 1) * ilvperusimg * g_raw.TR, el)):
                print(f'dyn_usimg_recon: skipping undersampled image {iusimg} '
                      f'(t={iusimg * ilvperusimg * g_raw.TR:.2f}s falls in exclude range '
                      f'{el.start}-{el.stop}s)', file=stderr)
                return(False)
        # reconparams array is MS, numiquesmp, npts, nbins, ibin, idxoff, smoothing
        reconparams = np.array([g.MS, g.get_MScenter(), g_traj.nuniquesmp, g_raw.npts, 1, 0, 0, 50])
        d_reconparams = cuda.to_device(np.ascontiguousarray(reconparams)) if(usegpu) else reconparams
        d_renormparams = cuda.to_device(np.array([g.get_MScenter() * (g.MS**2 + g.MS + 1)], dtype = 'int')) if(usegpu) else np.array([g.get_MScenter() * (g.MS**2 + g.MS + 1)], dtype = 'int')
        d_binarr = cuda.to_device(np.zeros(1)) if(usegpu) else np.zeros(1)
        d_binnorm = d_binarr

        # send trajectories to gpu if it's available
        trajx = g_traj.gettraj(imgtype.GPDYN, graddir.X)
        trajy = g_traj.gettraj(imgtype.GPDYN, graddir.Y)
        trajz = g_traj.gettraj(imgtype.GPDYN, graddir.Z)
        trajstartpt = (iusimg * g_traj.nsmpperusimg) % g_traj.nuniquesmp
        d_trajx = cuda.to_device(np.ascontiguousarray(trajx[trajstartpt:(trajstartpt + g_traj.nsmpperusimg)])) if(usegpu) \
                else trajx[trajstartpt:(trajstartpt + g_traj.nsmpperusimg)]
        d_trajy = cuda.to_device(np.ascontiguousarray(trajy[trajstartpt:(trajstartpt + g_traj.nsmpperusimg)])) if(usegpu) \
                else trajy[trajstartpt:(trajstartpt + g_traj.nsmpperusimg)]
        d_trajz = cuda.to_device(np.ascontiguousarray(trajz[trajstartpt:(trajstartpt + g_traj.nsmpperusimg)])) if(usegpu) \
                else trajz[trajstartpt:(trajstartpt + g_traj.nsmpperusimg)]
        rspace = np.zeros((g.IS, g.IS, g.IS))
        threadsperblock = 16
        for ich in range(0, g_raw.nch):
            rawdata = np.ascontiguousarray(np.reshape(g_raw.getimg(imgtype.GPDYN)[:, ich, \
                    (iusimg * ilvperusimg):((iusimg + 1) * ilvperusimg)], g_traj.nsmpperusimg, order = 'F'))
            if(np.abs(rawdata[10]) == 0.0):
                print(f'dyn_usimg_recon: skipping channel {ich} of undersampled image {iusimg} (zero raw data)', file=stderr)
                continue
            if(usegpu):
                d_rawdata = cuda.to_device(rawdata)
                cudarezero[int(g.MS**3 /  threadsperblock) + 1, threadsperblock](self.d_kspace, self.d_kspacenorm)
                cudarecon[int(len(rawdata) / threadsperblock) + 1, threadsperblock](d_reconparams, d_trajx, d_trajy, \
                        d_trajz, d_binarr, d_rawdata, self.d_kspace, self.d_kspacenorm, d_binnorm)
                cudarenorm[int(g.MS**3 / threadsperblock) + 1, threadsperblock](d_renormparams, self.d_kspace, self.d_kspacenorm)
                kspace3d = np.reshape(self.d_kspace.copy_to_host(), (g.MS, g.MS, g.MS), order = 'F')
            else:
                barf
            thisrspace = np.fft.fftshift(np.fft.fftn(kspace3d, axes=(0, 1, 2)))
            rspace += np.real(thisrspace[g.ISLL():g.ISUL(), g.ISLL():g.ISUL(), g.ISLL():g.ISUL()] * self.b[ich, :, :, :])
        self.setimg(imgtype.GPDYN, np.flip(rspace, axis=0))
        return(True)

    def dyn_recon(self, g, g_raw, g_traj, bins, usegpu):
        ### Binned reconstruction
        self.check_arrays(g.MS, g_raw.nch, usegpu)
        g_traj.rescale_to_MS(g.MS, g.IS)
        reconparams = np.array([g.MS, g.get_MScenter(), g_traj.nuniquesmp, g_raw.npts, g.nbins, 0, 0, 0])
        binarr = np.ascontiguousarray(bins * g.nbins)
        # soft-bin kernel: width g.binsigma (bins; 1.0 == Steve's bindist0sq 2) and optional partition of unity
        # (g.binpou: each interleave's weights over the nbins bins sum to 1). Header knobs binsigma / binpou.
        bd0sq = 2.0 * float(getattr(g, 'binsigma', 1.0)) ** 2
        pou = int(getattr(g, 'binpou', 0))
        binnorm = np.ones(len(binarr))
        if(pou):
            ibs = np.arange(g.nbins)[None, :]
            bc = binarr[:, None]
            bd = np.minimum(np.minimum(np.abs(ibs - bc), np.abs(ibs + g.nbins - bc)), np.abs(ibs - g.nbins - bc))
            wsum = np.sum(np.exp(-bd * bd / bd0sq), axis=1)
            binnorm = np.where((binarr >= 0) & (wsum > 0), 1.0 / np.maximum(wsum, 1e-12), 1.0)
        binnorm = np.ascontiguousarray(binnorm)
        d_binnorm = cuda.to_device(binnorm) if(usegpu) else binnorm
        print(f'dyn_recon: bin kernel sigma {np.sqrt(bd0sq / 2):.2f} bins (bindist0sq {bd0sq:.2f}), partition of unity {pou}', file=stderr)
        mask = np.ones(g_raw.npts * g_raw.ntotalilvs)
        for iilv in range(0, g_raw.ntotalilvs):
            for el in g_raw.excluderanges:
                if(iilv * g_raw.TR >= el.start and iilv * g_raw.TR <= el.stop):
                    mask[(iilv * g_raw.npts):((iilv + 1) * g_raw.npts)] = 0
        # send arrays to gpu. kspace arrays are already there
        d_renormparams = cuda.to_device(np.array([g.get_MScenter() * (g.MS**2 + g.MS + 1)], dtype = 'int')) if(usegpu) else np.array([g.get_MScenter() * (g.MS**2 + g.MS + 1)], dtype = 'int')
        d_binarr = cuda.to_device(binarr) if(usegpu) else binarr
        # conjugate fill of the gas k-space inside g.confill cells of 1 / FOV (header knob 'confill', 0 = off):
        # conjugate_fill(), after the image phase (gas_fill_phase) is taken out. Only the real gas image carries
        # the fill; the gas magnitude / complex images and the dissolved split's lung mask use the unfilled one.
        # Single channel only (per-channel data are not conjugate symmetric); needs a trajectory that starts at
        # the grid centre (v3: 0.04 cells off).
        confill = float(getattr(g, 'confill', 0))
        if(confill > 0 and g_raw.nch > 1):
            print(f'dyn_recon: confill {confill:g} ignored: {g_raw.nch} channels', file=stderr)
            confill = 0
        if(confill > 0):
            # the mirror is about the grid centre: refuse a trajectory whose leaves start elsewhere (v2: 0.26 cells; v3: 0.04)
            leaf0 = [np.mean(np.asarray(g_traj.gettraj(imgtype.GPDYN, d))[::g_raw.npts]) for d in (graddir.X, graddir.Y, graddir.Z)]
            off = np.sqrt(sum((c - g.get_MScenter())**2 for c in leaf0)) * g.IS / g.MS
            if(off > 0.15):
                print(f'dyn_recon: confill {confill:g} ignored: leaves start {off:.2f} cells off the grid centre', file=stderr)
                confill = 0
        fillr2 = int(round((confill * g.MS / g.IS) ** 2))
        if(fillr2 >= (g.get_MScenter() - 1) ** 2):
            print(f'dyn_recon: confill {confill:g} ignored: radius reaches the grid edge', file=stderr)
            fillr2 = 0
        self.confill = confill if(fillr2 > 0) else 0
        if(fillr2 > 0):
            print(f'dyn_recon: gas conjugate fill inside {confill:g} cells of 1/FOV ({np.sqrt(fillr2):.1f} grid cells)', file=stderr)
        threadsperblock = 256
        for itype in [imgtype.GPDYN, imgtype.DPDYN]:
            if(not g_raw.hasimg(itype)):
                continue
            if(itype==imgtype.GPDYN):
                np.save('trajx', g_traj.gettraj(itype, graddir.X))
                np.save('trajy', g_traj.gettraj(itype, graddir.Y))
                np.save('trajz', g_traj.gettraj(itype, graddir.Z))
                np.save('acq', np.reshape(g_raw.getimg(itype)[:,0,:], g_raw.npts*g_raw.ntotalilvs, order='F')*mask)
                np.save('bins', binarr)
            d_trajx = cuda.to_device(g_traj.gettraj(itype, graddir.X)) if(usegpu) else g_traj.gettraj(itype, graddir.X)
            d_trajy = cuda.to_device(g_traj.gettraj(itype, graddir.Y)) if(usegpu) else g_traj.gettraj(itype, graddir.Y)
            d_trajz = cuda.to_device(g_traj.gettraj(itype, graddir.Z)) if(usegpu) else g_traj.gettraj(itype, graddir.Z)
            # bin
            rspace = np.zeros((g.nbins, g.IS, g.IS, g.IS), dtype = 'complex' if itype == imgtype.DPDYN else 'double')
            # single-channel gas magnitude alongside real(F*b): b is unit-magnitude for nch == 1, so
            # |F*b| = |F| is independent of the cycle-average phase map and keeps the moving lung
            # rim that real() attenuates outside b's fixed mask (2steve/06). Not defined for nch > 1
            # (summing |F*b| over coils would be a different combine).
            rspace_mag = np.zeros((g.nbins, g.IS, g.IS, g.IS), dtype = 'double') \
                    if (itype == imgtype.GPDYN and g_raw.nch == 1) else None
            # single-channel complex gas image F*b per bin: its residual phase (the part of the
            # bin's phase that the cycle-average b does not remove) is a per-bin phase reference
            # for the dissolved image of the same bin (offline test of the static RBC imprint).
            rspace_cplx = np.zeros((g.nbins, g.IS, g.IS, g.IS), dtype = 'complex') \
                    if (itype == imgtype.GPDYN and g_raw.nch == 1) else None
            rspace_nofill = np.zeros((g.nbins, g.IS, g.IS, g.IS), dtype = 'double') \
                    if (itype == imgtype.GPDYN and fillr2 > 0) else None
            print(f'dyn_recon: reconstructing {itype.name} over {g.nbins} bins x {g_raw.nch} channels', file=stderr)
            for ich in range(0, g_raw.nch):
                rawdata = np.ascontiguousarray(np.reshape(g_raw.getimg(itype)[:, ich, :].copy(), \
                        (g_raw.npts * g_raw.ntotalilvs), order = 'F') * mask)
                d_rawdata = cuda.to_device(rawdata) if(usegpu) else rawdata
                print(f'  {itype.name} channel {ich + 1}/{g_raw.nch}: gridding bin 0', end = '', flush = True, file=stderr)
                for ibin in range(0, g.nbins):
                    if(ibin > 0):
                        print(',%d' % ibin, end = '' if(ibin < g.nbins - 1) else '\n', flush = True, file=stderr)
                    reconparams = np.array([g.MS, g.get_MScenter(), g_traj.nuniquesmp, g_raw.npts, g.nbins, ibin, 0, \
                            g.gplb if(itype == imgtype.GPDYN) else g.dplb, int(round(bd0sq * 1e6)), int(pou)])
                    if(usegpu):
                        d_reconparams = cuda.to_device(np.ascontiguousarray(reconparams)) if(usegpu) else reconparams
                        cudarezero[int(g.MS**3 /  threadsperblock) + 1, threadsperblock](self.d_kspace, self.d_kspacenorm)
                        cudarecon[int(len(rawdata) / threadsperblock) + 1, threadsperblock](d_reconparams, d_trajx, d_trajy, \
                                d_trajz, d_binarr, d_rawdata, self.d_kspace, self.d_kspacenorm, d_binnorm)
                        cudarenorm[int(g.MS**3 / threadsperblock) + 1, threadsperblock](d_renormparams, self.d_kspace, self.d_kspacenorm)
                        kspace3d = (np.reshape(self.d_kspace.copy_to_host(), (g.MS, g.MS, g.MS), order = 'F'))
                    else:
                        barf
                    thisrspace = np.fft.fftshift(np.fft.fftn(np.fft.ifftshift(kspace3d), axes=(0, 1, 2)))
                    #plt.imshow(np.angle(thisrspace[g.ISLL():g.ISUL(),120,g.ISLL():g.ISUL()]))
                    #plt.imshow(np.angle(self.b[ich,:,50,:]))
                    #plt.show()
                    # phase such that on-resonance components are all real, and scale by relative channel sensitivity
                    fullrspace = thisrspace
                    thisrspace = thisrspace[g.ISLL():g.ISUL(), g.ISLL():g.ISUL(), g.ISLL():g.ISUL()] * self.b[ich, :, :, :]
                    if(itype == imgtype.GPDYN and fillr2 > 0):
                        # second pass: conjugate fill of the renormalised k-space inside the radius. The unfilled
                        # image is kept for the dissolved split's lung mask and for the magnitude / complex outputs.
                        rspace_nofill[ibin, :, :, :] += np.real(thisrspace)
                        knorm3d = np.reshape(self.d_kspacenorm.copy_to_host(), (g.MS, g.MS, g.MS), order = 'F')
                        rspace[ibin, :, :, :] += conjugate_fill(fullrspace, knorm3d, self.bfill, slice(g.ISLL(), g.ISUL()), fillr2)
                    else:
                        rspace[ibin, :, :, :] += np.real(thisrspace) if itype == imgtype.GPDYN else thisrspace
                    if(rspace_mag is not None):
                        rspace_mag[ibin, :, :, :] = np.abs(thisrspace)
                    if(rspace_cplx is not None):
                        rspace_cplx[ibin, :, :, :] = thisrspace
                    # SAVE IT FOR NOW
                    print(f'  saving debug volume savedbin{ibin}.npy ({itype.name} bin {ibin})', file=stderr)
                    np.save('savedbin'+str(ibin), rspace[ibin, :, :, :])
                    # END SAVE IT
            # The RBC/TP split needs the spectral fit (fRBC/fTP/RBCTPratio/TEeff from
            # raw.load). It is empty when there is no usable spectrum (numspec==0,
            # <5 good spectra, non-converged fit) or for multi-coil data (fit only
            # runs for nch==1). Gridding above does not need it, so keep the complex
            # dissolved image unsplit and tag it (rbc_tp_separated=0) instead of
            # dropping dissolved entirely.
            if(itype == imgtype.DPDYN):
                self.rbc_tp_separated = len(g_raw.fRBC) > 0
                if(not self.rbc_tp_separated):
                    print('dyn_recon: no RBC/TP spectral params (fRBC empty) -- dissolved image '
                          'kept as unsplit complex (magnitude valid; RBC/TP not separated)', file=stderr)
            if(itype == imgtype.DPDYN and self.rbc_tp_separated):
                # Basis angle between the RBC and TP components AT THE IMAGE'S k0 SAMPLE
                # (raw.dphiRBCTP = fitted RBCphase[0] - TPphase[0], moved from the first spectral
                # sample to the first image sample). The previous angles 2*pi*f*TEeff were the
                # phase-vs-TE intercepts (t = 0) and omitted the 2*pi*df*TE evolution (~74 deg at
                # 1.5 T, TE 0.62 ms): the basis vectors sat 6-32 deg apart while the data are near
                # quadrature, so the 2x2 inversion amplified noise by 1/|sin dphi| (x2-x10) and gave
                # anti-correlated aRBC/aTP maps with TP negative in the lung (2steve notes 04, 05).
                # Only the difference matters: the global phase ph absorbs the common term, so the
                # basis is phiTP = 0, phiRBC = dphi.
                dphi = g_raw.dphiRBCTP
                sindphi, cosdphi = np.sin(dphi), np.cos(dphi)
                target = g_raw.RBCTPratio[0]
                self.rbc_tp_split = {'dphi_deg': float(np.degrees(dphi)), 'sin_dphi': float(abs(sindphi)),
                                     'df_hz': float(g_raw.fRBC[0] - g_raw.fTP[0]), 'target': float(target),
                                     'ph': [], 'R': [], 'lung_voxels': []}
                # specfit provenance: model, scalar ratio and the lumping factor (maps are on the lumped scale:
                # RBC/TP map ratio / F_lump = the literature's a_RBC/(a1+a2))
                sfd = getattr(g_raw, 'specfit', {}) or {}
                self.rbc_tp_split.update({k: sfd[k] for k in ('model_used', 'ratio_scalar', 'F_lump', 'snr_diss',
                                                              'dphi_rep_sd_deg', 'stab_dphi_deg', 'rbc_ppm', 'mem1_ppm',
                                                              'mem2_ppm') if k in sfd})
                print(f'dyn_recon: RBC/TP split basis dphi = {np.degrees(dphi):.1f} deg at k0 '
                      f'(noise gain 1/|sin| = {1 / abs(sindphi):.2f}), target RBC/TP = {target:.3f}', file=stderr)
                # with a conjugate fill (confill) the mask comes from the unfilled gas image, so the split does not move
                gasformask = self.gpdyn_nofill if(getattr(self, 'gpdyn_nofill', None) is not None) else self.getimg(imgtype.GPDYN)
                noisethresh = np.mean(np.abs(gasformask[:, 0:5, 0:5, 0:5])) * 5
                for ibin in range(0, g.nbins):
                    # lung mask from the gas image of the same bin
                    mask = gasformask[ibin, :, :, :] > noisethresh
                    nmask = int(np.sum(mask))
                    # The split is linear: with the basis above,
                    #   thisrspace = aRBC * exp(1j * dphi) + aTP
                    #   aRBC = Im(thisrspace) / sin(dphi),   aTP = Re(thisrspace) - aRBC * cos(dphi)
                    # so the masked sums of aRBC and aTP at any global phase ph follow from the
                    # masked complex sum S alone. Sweep ph finely and take the phase whose masked
                    # ratio R is closest to the spectroscopic target among phases where both sums
                    # are positive. (The old first-sign-change test on whole-volume sums fired at
                    # the sum(aTP) = 0 pole, where R jumps from -inf to +inf, in 60 of 86 sessions.)
                    S = np.sum(rspace[ibin, :, :, :][mask]) if nmask else np.sum(rspace[ibin, :, :, :])
                    phs = np.arange(0.0, 2 * np.pi, 0.001)
                    s = S * np.exp(1j * phs)
                    sumRBC = np.imag(s) / sindphi
                    sumTP = np.real(s) - sumRBC * cosdphi
                    ok = (sumRBC > 0.0) & (sumTP > 0.0)
                    if(not np.any(ok)):
                        print(f'  DP bin {ibin}: no global phase gives positive RBC and TP sums -- '
                              f'bin kept unsplit', file=stderr)
                        self.rbc_tp_split['ph'].append(float('nan'))
                        self.rbc_tp_split['R'].append(float('nan'))
                        self.rbc_tp_split['lung_voxels'].append(nmask)
                        continue
                    Rs = np.full(phs.shape, np.inf)
                    Rs[ok] = sumRBC[ok] / sumTP[ok]
                    iph = int(np.argmin(np.abs(Rs - target)))
                    ph, R = float(phs[iph]), float(Rs[iph])
                    thisrspace = rspace[ibin, :, :, :] * np.exp(1j * ph)
                    aRBC = np.imag(thisrspace) / sindphi
                    aTP = np.real(thisrspace) - aRBC * cosdphi
                    print(f'  DP bin {ibin}: RBC/TP phase solved at ph={ph:.3f} rad (masked R={R:.3f}, '
                          f'target {target:.3f}, {nmask} lung voxels); storing aRBC + 1j*aTP', file=stderr)
                    rspace[ibin, :, :, :] = aRBC + 1j * aTP
                    self.rbc_tp_split['ph'].append(ph)
                    self.rbc_tp_split['R'].append(R)
                    self.rbc_tp_split['lung_voxels'].append(nmask)
            if(itype == imgtype.GPDYN):
                self.gpdyn_magnitude = rspace_mag
                self.gpdyn_complex = rspace_cplx
                self.gpdyn_nofill = rspace_nofill
            self.setimg(itype, rspace)
        if(self.deapod):
            # after BOTH image types: the dissolved split above builds its lung mask from the gas image,
            # so the gas image must still be un-deapodised there (its corner noise sets the threshold)
            A = self.rolloff(g)[None, :, :, :]
            for itype in [imgtype.GPDYN, imgtype.DPDYN]:
                if(g_raw.hasimg(itype) and self.hasimg(itype)):
                    self.setimg(itype, self.getimg(itype) / A)
            if(self.gpdyn_magnitude is not None):
                self.gpdyn_magnitude = self.gpdyn_magnitude / A
            if(getattr(self, 'gpdyn_complex', None) is not None):
                self.gpdyn_complex = self.gpdyn_complex / A
            print(f'dyn_recon: deapodised (kernel rolloff, kdist0sq {KDIST0SQ}, MS {g.MS}, IS {g.IS}; '
                  f'min A in crop {float(A.min()):.3f})', file=stderr)

    def register(usegpu):
        usegpu = usegpu

