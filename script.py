"""SIMP topology optimisation (minimum compliance) for the ES101 crane.
2D plane stress in the x-z side view, then extruded to a 3D part.
pip install numpy scipy matplotlib scikit-image shapely cadquery
"""
import numpy as np, scipy.sparse as sp, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.sparse.linalg import spsolve
from skimage import measure
from shapely.geometry import Polygon, LineString
import cadquery as cq

# ---------------- SETTINGS ----------------
H        = 0.5            # element size [mm]
X0, X1   = 6.0, 90.0      # pillar surface -> half-space limit (load axis)
ZH       = 62.0           # pillar height
E0, NU   = 3300.0, 0.35   # printed PLA [MPa] (assumed)
EMIN     = 1e-6 * E0
RMIN     = 1.5            # filter radius [mm] -> controls minimum member size
T_GUESS  = 5.0            # web thickness used to estimate VOLFRAC [mm]
MASS     = 4.8            # target mass [g] (limit 5 g, keep a margin)
RHO      = 1.24e-3        # PLA [g/mm^3]
RINGS    = 1400.0         # volume reserved for collars + hook seat [mm^3]
VOLFRAC  = (MASS/RHO - RINGS) / ((X1-X0)*ZH*T_GUESS)
MAXIT    = 260
HALF_SEAT = False         # True: nothing beyond x = 90 (strict rule)
OUT      = "."

nx, nz = int(round((X1-X0)/H)), int(round(ZH/H))
ne, ndof = nx*nz, 2*(nx+1)*(nz+1)
node = lambda i, j: i*(nz+1) + j          # i: x index, j: z index (up)

# element stiffness (bilinear quad, plane stress, unit E and thickness)
def element_k():
    D = np.array([[1, NU, 0], [NU, 1, 0], [0, 0, (1-NU)/2]]) / (1-NU**2)
    xi_n, et_n = np.array([-1, 1, 1, -1]), np.array([-1, -1, 1, 1])
    K, g = np.zeros((8, 8)), 1/np.sqrt(3)
    for xi in (-g, g):
        for et in (-g, g):
            dx = xi_n*(1+et*et_n)/4 * 2/H
            dz = et_n*(1+xi*xi_n)/4 * 2/H
            B = np.zeros((3, 8))
            B[0, 0::2], B[1, 1::2] = dx, dz
            B[2, 0::2], B[2, 1::2] = dz, dx
            K += B.T @ D @ B * (H*H/4)
    return K
KE = element_k()

I, J = np.meshgrid(np.arange(nx), np.arange(nz), indexing="ij")
n1 = node(I, J).ravel(); n2 = node(I+1, J).ravel()
edof = np.stack([2*n1, 2*n1+1, 2*n2, 2*n2+1, 2*n2+2, 2*n2+3, 2*n1+2, 2*n1+3], 1)
iK = np.repeat(edof, 8, 1).ravel(); jK = np.tile(edof, (1, 8)).ravel()

# element centres and non-design regions
xc = (X0 + (I+0.5)*H).ravel(); zc = ((J+0.5)*H).ravel()
solid = (xc > 80) & (zc > 35.5) & (zc < 40)                      # hook seat
void  = ((xc > 82.75) & (zc <= 35.5)) | ((xc > 80) & (zc >= 40))  # hook + flange
free_el = ~(solid | void)

# load: 100 N downwards on the load axis
F = np.zeros(ndof)
F[2*node(nx, int(round(37.5/H))) + 1] = -100.0

# supports: collar -> ux = 0 on the pillar side; table -> uz = 0 (compression only)
pillar = 2*node(0, np.arange(nz+1))
table  = 2*node(np.arange(0, int(round((40-X0)/H))+1), 0) + 1
active = np.ones(table.size, bool)

def solve(E):
    global active
    K = sp.csc_matrix((np.outer(E, KE.ravel()).ravel(), (iK, jK)), (ndof, ndof))
    for _ in range(6):
        fixed = np.concatenate([pillar, table[active]])
        free = np.setdiff1d(np.arange(ndof), fixed)
        U = np.zeros(ndof)
        U[free] = spsolve(K[free][:, free], F[free])
        R = K @ U - F
        new = np.where(active, R[table] > -1e-8, U[table] < 0)
        if not new.any() or np.array_equal(new, active):
            break
        active = new
    return U

# density filter
r = int(np.ceil(RMIN/H))
rows, cols, vals = [], [], []
idx = np.arange(ne).reshape(nx, nz)
for di in range(-r, r+1):
    for dj in range(-r, r+1):
        w = RMIN - H*np.hypot(di, dj)
        if w <= 0: continue
        a = idx[max(0, -di):nx-max(0, di), max(0, -dj):nz-max(0, dj)].ravel()
        rows.append(a); cols.append(a + di*nz + dj); vals.append(np.full(a.size, w))
W = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), (ne, ne))
W = sp.diags(1/np.asarray(W.sum(1)).ravel()) @ W

def physical(x, beta, eta=0.5):
    xt = W @ x
    den = np.tanh(beta*eta) + np.tanh(beta*(1-eta))
    xp = (np.tanh(beta*eta) + np.tanh(beta*(xt-eta))) / den      # Heaviside
    dxp = beta*(1 - np.tanh(beta*(xt-eta))**2) / den
    xp[solid], xp[void] = 1.0, 0.0
    dxp[~free_el] = 0.0
    return xp, dxp

x = np.full(ne, VOLFRAC)
hist, beta = [], 1.0
for it in range(MAXIT):
    p = min(3.0, 1.0 + it/30)                                  # penalty continuation
    if it >= 120 and it % 40 == 0: beta = min(beta*2, 16)      # sharpening
    xp, dxp = physical(x, beta)
    E = EMIN + xp**p * (E0-EMIN)
    U = solve(E*T_GUESS)
    ce = np.einsum("ij,jk,ik->i", U[edof], KE, U[edof]) * T_GUESS
    c = F @ U
    dc = W.T @ (-p*(E0-EMIN)*xp**(p-1)*ce * dxp)
    dv = W.T @ (free_el*1.0 * dxp)
    lo, hi, move = 0.0, 1e9, 0.2 if beta < 4 else 0.05
    while hi-lo > 1e-9*(hi+lo):                                # OC update
        mid = (lo+hi)/2
        xn = x*np.sqrt(np.maximum(-dc, 0)/(dv*mid + 1e-30))
        xn = np.clip(np.clip(xn, x-move, x+move), 0.001, 1)
        if physical(xn, beta)[0][free_el].sum() > VOLFRAC*ne: lo = mid
        else: hi = mid
    change = np.abs(xn-x).max(); x = xn; hist.append(c)
    if it % 20 == 0:
        print(f"it {it:3d}  C={c:9.2f}  vol={xp[free_el].sum()/ne:.3f}  p={p:.1f} beta={beta:.0f}", flush=True)

xp = physical(x, beta)[0]
gray = np.mean(4*xp*(1-xp))
rho = xp.reshape(nx, nz)

# ---------------- 2D -> 3D ----------------
geom = Polygon()
for cnt in measure.find_contours(np.pad(rho, 1), 0.45):
    pts = [(X0+(a-0.5)*H, (b-0.5)*H) for a, b in cnt]
    if len(pts) > 3:
        geom = geom.symmetric_difference(Polygon(pts).buffer(0))
parts = list(getattr(geom, "geoms", [geom]))
main = max(parts, key=lambda g: g.area).simplify(0.2)
print("pieces:", len(parts), [round(g.area, 1) for g in parts])

def wire(ring):
    return cq.Wire.makePolygon([cq.Vector(a, 0, b) for a, b in ring.coords[:-1]], close=True)
face = cq.Face.makeFromWires(wire(main.exterior), [wire(h) for h in main.interiors])

touch = main.intersection(LineString([(X0+0.3, -1), (X0+0.3, ZH+1)]))
spans = [(s.bounds[1], s.bounds[3]) for s in getattr(touch, "geoms", [touch]) if not s.is_empty]
print("collar heights (z):", [(round(a, 1), round(b, 1)) for a, b in spans])

def cyl(cx, rad, z0, h):
    return cq.Workplane("XY").center(cx, 0).circle(rad).extrude(h).translate((0, 0, z0))

def build(t):
    body = cq.Workplane().add(cq.Solid.extrudeLinear(face, cq.Vector(0, t, 0)).translate((0, -t/2, 0)))
    for a, b in spans:
        h = max(b-a, 4.0); z0 = min(max((a+b-h)/2, 0), ZH-h)
        body = body.union(cyl(0, 8.45, z0, h))
    body = body.union(cyl(90, 10, 35.5, 4.5))
    body = body.cut(cyl(0, 6.15, -5, 80)).cut(cyl(90, 7.25, -5, 80))
    if HALF_SEAT:
        body = body.cut(cq.Workplane("XY").box(30, 40, 80, centered=(False, True, False)).translate((90, 0, -5)))
    return body

lo, hi = 1.5, 12.0
for _ in range(12):
    t = (lo+hi)/2
    if build(t).val().Volume()*RHO < MASS: lo = t
    else: hi = t
part = build(lo)
mass = part.val().Volume()*RHO
print(f"thickness={lo:.2f} mm  mass={mass:.2f} g  grey={gray:.3f}  solids={len(part.solids().vals())}  valid={part.val().isValid()}")
cq.exporters.export(part, f"{OUT}/simp_crane.step")
cq.exporters.export(part.rotate((0, 0, 0), (1, 0, 0), 90), f"{OUT}/simp_crane.stl", tolerance=0.02)

fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
ax[0].imshow(rho.T, origin="lower", cmap="gray_r", extent=[X0, X1, 0, ZH])
ax[0].set_title("SIMP density"); ax[0].set_xlabel("x [mm]"); ax[0].set_ylabel("z [mm]")
ax[1].plot(hist); ax[1].set_yscale("log"); ax[1].set_title("compliance"); ax[1].set_xlabel("iteration")
plt.tight_layout(); plt.savefig(f"{OUT}/simp_result.png", dpi=120)
